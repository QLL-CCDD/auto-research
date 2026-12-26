"""Outer Second-Order & Steelman Solvers for Factored Zero-Sum Markov Games and Coupled r-Rectangular RMDPs.

Incorporates Review #86 P0-2, P0-3, P0-4, P0-5 upgrades:
  - P0-2: Plain-Factored-HK (MG) and Factored-RPI (RMDP) share identical stage IPM & Woodbury BR;
    Mechanism 2 caches fallback anchor (v_anc, pi_anc, mu_anc, g_anc) eliminating 2x redundant stage IPM.
  - P0-3: Full Low-Interaction-Rank CP Bilinear support (zero |S|ABr allocation!).
  - P0-4: Scale-invariant stopping criterion using phi_inf_norm * gamma * ||F(w)||_inf + verified true
    full-|S| Bellman residual ||v - T(v)||_inf <= tol (immune to 1e4*Phi / 1e-4*Psi rescaling!).
  - P0-5: Adds Batched GPU PDHG for both MGs & RMDPs, AA-10-OMWU, AND solve_mg_factored_nash_cpu32
    (warmed 32-core multi-threaded CPU running the EXACT SAME Woodbury + Charnes-IPM algorithm!).
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import torch

from benchmarks import FactoredMarkovGame, FactoredRMDP
from charnes_ipm import (
    charnes_ipm_torch,
    compute_nash_gap_torch,
    omwu_batch_torch,
    solve_charnes_cpu_mt,
)
from rmdp_oracles import dispatch_rmdp_oracle


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_mem(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mem_gib(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    return 0.0


@torch.no_grad()
def certify_mg_solution(
    game: FactoredMarkovGame,
    v: torch.Tensor,
    pi: torch.Tensor,
    mu: torch.Tensor,
    stage_solver: Callable[..., dict[str, Any]],
    stage_tol: float = 1e-11,
) -> dict[str, float]:
    """Certify exact scale-invariant full-|S| Bellman residual ||v - T(v)||_inf and Nash stage gap."""
    w = game.Psi.T @ v
    M = game.synthesize_payoffs(w)
    res = stage_solver(M, tol=stage_tol)
    v_next = res["v"]
    bellman_res = float((v - v_next).abs().max().item())
    gap_policy, _ = compute_nash_gap_torch(M, pi, mu)
    return {
        "full_S_bellman_res": bellman_res,
        "policy_nash_gap_max": float(gap_policy.max().item()),
        "policy_nash_gap_med": float(gap_policy.median().item()),
        "stage_solver_gap_max": float(res["gap"].max().item()),
    }


@torch.no_grad()
def solve_min_mdp_woodbury(
    game: FactoredMarkovGame,
    pi: torch.Tensor,
    w_init: torch.Tensor,
    max_pi_iters: int = 30,
    tol: float = 1e-11,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact Player 2 best response v^pi = min_mu v^{pi, mu} via single-player Woodbury-PI.

    Supports both dense Phi and CP bilinear (Phi_U, Phi_W) without materializing (S, B, r) in CP mode.
    """
    S, B, r = game.S, game.B, game.r
    device = game.R.device
    eye_r = torch.eye(r, dtype=torch.float64, device=device)

    R_pi = torch.bmm(pi.unsqueeze(1), game.R).squeeze(1)  # (S, B)
    if game.is_cp_bilinear:
        assert game.Phi_U is not None and game.Phi_W is not None
        u_bar = torch.einsum("sa,sap->sp", pi, game.Phi_U)  # (S, p)
        zW0 = torch.matmul(game.Phi_W, w_init)  # (S, B, p)
        q0 = R_pi + game.gamma * torch.einsum("sp,sbp->sb", u_bar, zW0)
    else:
        assert game.Phi is not None
        Phi_pi = torch.einsum("sa,sabr->sbr", pi, game.Phi)
        q0 = R_pi + game.gamma * torch.matmul(Phi_pi, w_init)

    b_act = torch.argmin(q0, dim=1)
    s_idx = torch.arange(S, device=device)
    w = w_init
    v = torch.zeros(S, dtype=torch.float64, device=device)
    iters = 0

    for it in range(1, max_pi_iters + 1):
        iters = it
        r_b = R_pi[s_idx, b_act]
        if game.is_cp_bilinear:
            assert game.Phi_W is not None
            # Gather selected b_act from Phi_W: (S, p, r) -> contract with u_bar (S, p) -> (S, r)
            W_b = game.Phi_W[s_idx, b_act, :, :]  # (S, p, r)
            Phi_b = torch.einsum("sp,spr->sr", u_bar, W_b)
        else:
            Phi_b = Phi_pi[s_idx, b_act, :]

        J = eye_r - game.gamma * (game.Psi.T @ Phi_b)
        w = torch.linalg.solve(J, game.Psi.T @ r_b)
        v = r_b + game.gamma * (Phi_b @ w)

        if game.is_cp_bilinear:
            assert game.Phi_W is not None
            zW = torch.matmul(game.Phi_W, w)
            q = R_pi + game.gamma * torch.einsum("sp,sbp->sb", u_bar, zW)
        else:
            q = R_pi + game.gamma * torch.matmul(Phi_pi, w)

        v_min, b_new = torch.min(q, dim=1)
        if torch.equal(b_new, b_act) or float((v - v_min).abs().max().item()) <= tol:
            v = v_min
            w = game.Psi.T @ v
            break
        b_act = b_new

    return v, w, iters


@torch.no_grad()
def solve_mg_factored_nash_gpu(
    game: FactoredMarkovGame,
    stage_solver: Callable[..., dict[str, Any]],
    tol: float = 1e-8,
    stage_tol: float = 1e-11,
    max_iter: int = 100,
    theta: float = 0.90,
    kappa_max: float = 1e12,
    profile_components: bool = True,
    solver_label: str = "FactoredNash-GPU",
) -> dict[str, Any]:
    """FactoredNash-GPU: Dual-Monotone Cached Woodbury-Danskin Newton + Cached-Anchor Factored HK."""
    device = game.R.device
    r = game.r
    eye_r = torch.eye(r, dtype=torch.float64, device=device)
    # P0-4: Scale-invariant bound ||v(w) - T(v(w))||_inf <= gamma * phi_inf_norm * ||F(w)||_inf
    scale_factor = game.gamma * game.phi_inf_norm

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    timings = {
        "dgemv_payoff_s": 0.0,
        "ipm_stage_s": 0.0,
        "dgemm_jac_s": 0.0,
        "woodbury_solve_s": 0.0,
        "hk_br_s": 0.0,
    }

    def eval_stage(w_vec: torch.Tensor):
        if profile_components:
            _sync(device)
            t0 = time.perf_counter()
        M = game.synthesize_payoffs(w_vec)
        if profile_components:
            _sync(device)
            t1 = time.perf_counter()
            timings["dgemv_payoff_s"] += t1 - t0
        res = stage_solver(M, tol=stage_tol)
        if profile_components:
            _sync(device)
            timings["ipm_stage_s"] += time.perf_counter() - t1
        v_s = res["v"]
        pi_s = res["x"]
        mu_s = res["y"]
        g_w = game.Psi.T @ v_s
        F_w = w_vec - g_w
        # Scale-invariant Bellman residual upper bound!
        f_scaled = scale_factor * float(F_w.abs().max().item())
        return v_s, pi_s, mu_s, g_w, F_w, f_scaled

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v, pi, mu, g_w, F_w, f_scaled = eval_stage(w)
    stage_evals = 1
    F_best = f_scaled

    # P0-2: Cached Monotone Hoffman-Karp anchor (caches pi_next so fallback avoids 2x stage IPM!)
    v_hk: torch.Tensor | None = None
    w_hk: torch.Tensor | None = None
    pi_hk_next: torch.Tensor | None = None

    newton_accepted = 0
    hk_fallbacks = 0
    hk_br_inner_iters = 0
    outer_iters = 0
    converged = f_scaled <= tol

    for it in range(1, max_iter + 1):
        if converged:
            break
        outer_iters = it

        if profile_components:
            _sync(device)
            t0 = time.perf_counter()
        Phi_pm = game.expected_phi(pi, mu)
        J = eye_r - game.gamma * (game.Psi.T @ Phi_pm)
        if profile_components:
            _sync(device)
            t1 = time.perf_counter()
            timings["dgemm_jac_s"] += t1 - t0

        newton_ok = False
        try:
            svals = torch.linalg.svdvals(J)
            cond_J = float((svals[0] / svals[-1].clamp(min=1e-30)).item())
            if math.isfinite(cond_J) and cond_J <= kappa_max:
                dw = torch.linalg.solve(J, -F_w)
                if torch.isfinite(dw).all():
                    newton_ok = True
        except RuntimeError:
            newton_ok = False

        if profile_components:
            _sync(device)
            timings["woodbury_solve_s"] += time.perf_counter() - t1

        accepted_trial = False
        if newton_ok:
            w_try = w + dw
            v_try, pi_try, mu_try, g_try, F_try, f_try = eval_stage(w_try)
            stage_evals += 1
            if f_try <= tol or f_try <= theta * F_best:
                w, v, pi, mu, g_w, F_w, f_scaled = w_try, v_try, pi_try, mu_try, g_try, F_try, f_try
                F_best = min(F_best, f_scaled)
                newton_accepted += 1
                accepted_trial = True
                if f_scaled <= tol:
                    converged = True
                    break

        if not accepted_trial:
            hk_fallbacks += 1
            if profile_components:
                _sync(device)
                t0 = time.perf_counter()
            v_br, w_br, inner_it = solve_min_mdp_woodbury(game, pi, w_init=w)
            hk_br_inner_iters += inner_it
            if profile_components:
                _sync(device)
                timings["hk_br_s"] += time.perf_counter() - t0

            if v_hk is None or bool((v_br >= v_hk - 1e-11).all().item()):
                v_hk, w_hk = v_br, w_br
                # Evaluate ONCE at new anchor w_hk and cache pi_hk_next!
                w = w_hk
                v, pi, mu, g_w, F_w, f_scaled = eval_stage(w)
                stage_evals += 1
                pi_hk_next = pi.clone()
            else:
                # Re-use cached pi_hk_next from anchor (ZERO extra stage IPM solve!)
                assert w_hk is not None and pi_hk_next is not None
                if profile_components:
                    _sync(device)
                    t0 = time.perf_counter()
                v_br2, w_br2, inner_it2 = solve_min_mdp_woodbury(game, pi_hk_next, w_init=w_hk)
                hk_br_inner_iters += inner_it2
                if profile_components:
                    _sync(device)
                    timings["hk_br_s"] += time.perf_counter() - t0
                v_hk, w_hk = v_br2, w_br2
                w = w_hk
                v, pi, mu, g_w, F_w, f_scaled = eval_stage(w)
                stage_evals += 1
                pi_hk_next = pi.clone()

            F_best = min(F_best, f_scaled)
            if f_scaled <= tol:
                converged = True
                break

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_mg_solution(game, v, pi, mu, stage_solver, stage_tol=stage_tol)

    return {
        "solver": solver_label,
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "stage_evals": stage_evals,
        "newton_accepted": newton_accepted,
        "hk_fallbacks": hk_fallbacks,
        "hk_br_inner_iters": hk_br_inner_iters,
        "scaled_reduced_res": f_scaled,
        "timings": timings,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_mg_factored_nash_cpu32(
    game_gpu: FactoredMarkovGame,
    tol: float = 1e-8,
    stage_tol: float = 1e-11,
    max_iter: int = 80,
    n_workers: int = 32,
) -> dict[str, Any]:
    """P0-5: Warmed 32-Core Multi-Threaded CPU running the EXACT SAME Woodbury + Charnes-IPM algorithm."""
    game_cpu = game_gpu.to_cpu_copy()

    def cpu_stage_solver(M: torch.Tensor, tol: float = 1e-11) -> dict[str, Any]:
        return solve_charnes_cpu_mt(M, tol=tol, max_iter=55, n_workers=n_workers, warmup=False)

    # Warm up thread pool once before timing
    w0 = torch.zeros(game_cpu.r, dtype=torch.float64)
    _ = solve_charnes_cpu_mt(game_cpu.synthesize_payoffs(w0)[: min(64, game_cpu.S)], tol=1e-10, n_workers=n_workers, warmup=True)

    return solve_mg_factored_nash_gpu(
        game_cpu,
        stage_solver=cpu_stage_solver,
        tol=tol,
        stage_tol=stage_tol,
        max_iter=max_iter,
        profile_components=True,
        solver_label=f"FactoredNash-CPU{n_workers}",
    )


@torch.no_grad()
def solve_mg_naive_simultaneous_pi(
    game: FactoredMarkovGame,
    stage_solver: Callable[..., dict[str, Any]],
    tol: float = 1e-8,
    stage_tol: float = 1e-11,
    max_iter: int = 80,
) -> dict[str, Any]:
    """Unguarded naive simultaneous policy iteration (no HK safeguard; tests FT cycling)."""
    device = game.R.device
    r = game.r
    eye_r = torch.eye(r, dtype=torch.float64, device=device)
    scale_factor = game.gamma * game.phi_inf_norm

    w = torch.zeros(r, dtype=torch.float64, device=device)
    f_scaled = float("inf")
    seen_res: list[float] = []
    for it in range(1, max_iter + 1):
        M = game.synthesize_payoffs(w)
        res = stage_solver(M, tol=stage_tol)
        v, pi, mu = res["v"], res["x"], res["y"]
        F_w = w - (game.Psi.T @ v)
        f_scaled = scale_factor * float(F_w.abs().max().item())
        seen_res.append(f_scaled)
        if f_scaled <= tol:
            return {"converged": True, "outer_iters": it, "scaled_reduced_res": f_scaled, "v": v}
        Phi_pm = game.expected_phi(pi, mu)
        r_pm = game.expected_reward(pi, mu)
        J = eye_r - game.gamma * (game.Psi.T @ Phi_pm)
        w = torch.linalg.solve(J, game.Psi.T @ r_pm)

    return {"converged": False, "outer_iters": max_iter, "scaled_reduced_res": f_scaled, "tail_res": seen_res[-6:]}


@torch.no_grad()
def solve_mg_plain_hk(
    game: FactoredMarkovGame,
    stage_solver: Callable[..., dict[str, Any]],
    tol: float = 1e-8,
    stage_tol: float = 1e-11,
    max_iter: int = 120,
    time_cap_s: float = 60.0,
) -> dict[str, Any]:
    """Veto-1g Killer Steelman (P0-2): Plain Factored Hoffman-Karp with identical IPM + Woodbury BR."""
    device = game.R.device
    r = game.r
    scale_factor = game.gamma * game.phi_inf_norm

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    w = torch.zeros(r, dtype=torch.float64, device=device)
    stage_evals = 0
    br_inner_total = 0
    outer_iters = 0
    f_scaled = float("inf")
    v = torch.zeros(game.S, dtype=torch.float64, device=device)
    pi = torch.full((game.S, game.A), 1.0 / game.A, dtype=torch.float64, device=device)
    mu = torch.full((game.S, game.B), 1.0 / game.B, dtype=torch.float64, device=device)

    for it in range(1, max_iter + 1):
        outer_iters = it
        M = game.synthesize_payoffs(w)
        res = stage_solver(M, tol=stage_tol)
        stage_evals += 1
        v, pi, mu = res["v"], res["x"], res["y"]
        F_w = w - (game.Psi.T @ v)
        f_scaled = scale_factor * float(F_w.abs().max().item())
        if f_scaled <= tol or (time.perf_counter() - t_start) >= time_cap_s:
            break
        _, w_br, inner_it = solve_min_mdp_woodbury(game, pi, w_init=w)
        br_inner_total += inner_it
        w = w_br

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_mg_solution(game, v, pi, mu, stage_solver, stage_tol=stage_tol)

    return {
        "solver": "Plain-Factored-HK",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "stage_evals": stage_evals,
        "hk_br_inner_iters": br_inner_total,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_mg_vi(
    game: FactoredMarkovGame,
    stage_solver: Callable[..., dict[str, Any]],
    tol: float = 1e-8,
    stage_tol: float = 1e-11,
    max_iter: int = 500,
    time_cap_s: float = 45.0,
) -> dict[str, Any]:
    """Veto-1a: Reduced-space Value Iteration in w in R^r."""
    device = game.R.device
    r = game.r
    scale_factor = game.gamma * game.phi_inf_norm

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v = torch.zeros(game.S, dtype=torch.float64, device=device)
    pi = torch.full((game.S, game.A), 1.0 / game.A, dtype=torch.float64, device=device)
    mu = torch.full((game.S, game.B), 1.0 / game.B, dtype=torch.float64, device=device)
    f_scaled = float("inf")
    outer_iters = 0

    for it in range(1, max_iter + 1):
        outer_iters = it
        M = game.synthesize_payoffs(w)
        res = stage_solver(M, tol=stage_tol)
        v, pi, mu = res["v"], res["x"], res["y"]
        g_w = game.Psi.T @ v
        f_scaled = scale_factor * float((g_w - w).abs().max().item())
        w = g_w
        if f_scaled <= tol or (time.perf_counter() - t_start) >= time_cap_s:
            break

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_mg_solution(game, v, pi, mu, stage_solver, stage_tol=stage_tol)
    return {
        "solver": "VI",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "stage_evals": outer_iters,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


def _anderson_step(
    G_hist: list[torch.Tensor],
    F_hist: list[torch.Tensor],
    reg: float = 1e-12,
) -> torch.Tensor:
    """Safeguarded Type-II Anderson Acceleration step with Tikhonov regularization."""
    k = len(F_hist)
    if k == 1:
        return G_hist[-1]
    dF = torch.stack([F_hist[i + 1] - F_hist[i] for i in range(k - 1)], dim=1)
    dG = torch.stack([G_hist[i + 1] - G_hist[i] for i in range(k - 1)], dim=1)
    f_last = F_hist[-1]
    m = dF.shape[1]
    gram = dF.T @ dF
    scale = float(gram.diagonal().abs().max().item())
    eye_m = torch.eye(m, dtype=torch.float64, device=dF.device)
    gram_reg = gram + max(reg, reg * scale) * eye_m
    try:
        gamma = torch.linalg.solve(gram_reg, dF.T @ f_last)
        if not torch.isfinite(gamma).all():
            return G_hist[-1]
        return G_hist[-1] - dG @ gamma
    except RuntimeError:
        return G_hist[-1]


@torch.no_grad()
def solve_mg_anderson(
    game: FactoredMarkovGame,
    stage_solver: Callable[..., dict[str, Any]],
    m: int = 10,
    tol: float = 1e-8,
    stage_tol: float = 1e-11,
    max_iter: int = 400,
    time_cap_s: float = 50.0,
    solver_name: str | None = None,
    stage_kwargs: dict[str, Any] | None = None,
    cert_stage_solver: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Veto-1b / P0-5: Reduced-space Anderson Acceleration AA-m (and AA-m-OMWU)."""
    device = game.R.device
    r = game.r
    skw = stage_kwargs or {"tol": stage_tol}
    scale_factor = game.gamma * game.phi_inf_norm

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v = torch.zeros(game.S, dtype=torch.float64, device=device)
    pi = torch.full((game.S, game.A), 1.0 / game.A, dtype=torch.float64, device=device)
    mu = torch.full((game.S, game.B), 1.0 / game.B, dtype=torch.float64, device=device)

    G_hist: list[torch.Tensor] = []
    F_hist: list[torch.Tensor] = []
    best_f = float("inf")
    f_scaled = float("inf")
    outer_iters = 0

    for it in range(1, max_iter + 1):
        outer_iters = it
        M = game.synthesize_payoffs(w)
        res = stage_solver(M, **skw)
        v, pi, mu = res["v"], res["x"], res["y"]
        g_w = game.Psi.T @ v
        f_w = g_w - w
        f_scaled = scale_factor * float(f_w.abs().max().item())

        if f_scaled <= tol or (time.perf_counter() - t_start) >= time_cap_s:
            break

        if f_scaled > 10.0 * best_f and len(F_hist) > 2:
            G_hist, F_hist = [g_w], [f_w]
            w = g_w
            continue

        best_f = min(best_f, f_scaled)
        G_hist.append(g_w)
        F_hist.append(f_w)
        if len(G_hist) > m + 1:
            G_hist.pop(0)
            F_hist.pop(0)

        w = _anderson_step(G_hist, F_hist)

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    c_solver = cert_stage_solver or charnes_ipm_torch
    cert = certify_mg_solution(game, v, pi, mu, c_solver, stage_tol=1e-11)
    return {
        "solver": solver_name or f"AA-{m}",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "stage_evals": outer_iters,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_mg_extragradient(
    game: FactoredMarkovGame,
    tol: float = 1e-8,
    max_iter: int = 1200,
    time_cap_s: float = 35.0,
    eta_policy: float = 0.5,
    check_every: int = 25,
    cert_stage_solver: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Veto-1c (P0-5): Batched GPU First-Order Optimistic Extragradient / PDHG for Zero-Sum MGs."""
    device = game.R.device
    S, A, B, r = game.S, game.A, game.B, game.r
    scale_factor = game.gamma * game.phi_inf_norm

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    log_pi = torch.full((S, A), -math.log(A), dtype=torch.float64, device=device)
    log_mu = torch.full((S, B), -math.log(B), dtype=torch.float64, device=device)
    pi = torch.full((S, A), 1.0 / A, dtype=torch.float64, device=device)
    mu = torch.full((S, B), 1.0 / B, dtype=torch.float64, device=device)
    w = torch.zeros(r, dtype=torch.float64, device=device)
    w_prev = w.clone()

    M = game.synthesize_payoffs(w)
    span = (M.amax(dim=(1, 2)) - M.amin(dim=(1, 2))).clamp(min=1e-12)
    prev_gx = torch.bmm(M, mu.unsqueeze(-1)).squeeze(-1) / span[:, None]
    prev_gy = torch.bmm(M.transpose(1, 2), pi.unsqueeze(-1)).squeeze(-1) / span[:, None]

    v = torch.zeros(S, dtype=torch.float64, device=device)
    iters_used = 0
    f_scaled = float("inf")

    for it in range(1, max_iter + 1):
        iters_used = it
        # PDHG / Extragradient extrapolated w_bar
        w_bar = w + 0.5 * (w - w_prev)
        M = game.synthesize_payoffs(w_bar)
        span = (M.amax(dim=(1, 2)) - M.amin(dim=(1, 2))).clamp(min=1e-12)
        My = torch.bmm(M, mu.unsqueeze(-1)).squeeze(-1)
        MTx = torch.bmm(M.transpose(1, 2), pi.unsqueeze(-1)).squeeze(-1)
        gx = My / span[:, None]
        gy = MTx / span[:, None]

        log_pi = log_pi + eta_policy * (2.0 * gx - prev_gx)
        log_pi = log_pi - log_pi.amax(dim=1, keepdim=True)
        pi = torch.softmax(log_pi, dim=1)

        log_mu = log_mu - eta_policy * (2.0 * gy - prev_gy)
        log_mu = log_mu - log_mu.amax(dim=1, keepdim=True)
        mu = torch.softmax(log_mu, dim=1)
        prev_gx, prev_gy = gx, gy

        v = (pi * My).sum(dim=1)
        w_prev = w
        w = game.Psi.T @ v

        if it % check_every == 0 or it == max_iter or (time.perf_counter() - t_start) >= time_cap_s:
            gap_cur, v_mid = compute_nash_gap_torch(M, pi, mu)
            f_scaled = scale_factor * float((game.Psi.T @ v_mid - w).abs().max().item())
            max_gap = float(gap_cur.max().item())
            if max(f_scaled, max_gap) <= tol or (time.perf_counter() - t_start) >= time_cap_s:
                v = v_mid
                break

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    c_solver = cert_stage_solver or charnes_ipm_torch
    cert = certify_mg_solution(game, v, pi, mu, c_solver, stage_tol=1e-11)
    return {
        "solver": "GPU-Extragradient-PDHG",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05 and cert["policy_nash_gap_max"] <= tol * 10.0),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": iters_used,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_mg_dense_rcpi(
    game: FactoredMarkovGame,
    stage_solver: Callable[..., dict[str, Any]],
    tol: float = 1e-11,
    max_iter: int = 80,
) -> dict[str, Any]:
    """Veto-1e: Exact Dense |S|x|S| Tabular RCPI / Hoffman-Karp oracle (for |S| <= 512)."""
    assert game.S <= 1024
    device = game.R.device
    S = game.S
    eye_S = torch.eye(S, dtype=torch.float64, device=device)

    _sync(device)
    t0 = time.perf_counter()
    v = torch.zeros(S, dtype=torch.float64, device=device)
    pi = torch.full((S, game.A), 1.0 / game.A, dtype=torch.float64, device=device)
    mu = torch.full((S, game.B), 1.0 / game.B, dtype=torch.float64, device=device)

    for _ in range(1, max_iter + 1):
        w = game.Psi.T @ v
        M = game.synthesize_payoffs(w)
        res = stage_solver(M, tol=1e-12)
        v_stage, pi, mu = res["v"], res["x"], res["y"]
        if float((v - v_stage).abs().max().item()) <= tol:
            v = v_stage
            break

        R_pi, Phi_pi = game.p1_fixed_min_mdp(pi)
        P_pi = torch.einsum("sbr,tr->sbt", Phi_pi, game.Psi)
        q = R_pi + game.gamma * torch.einsum("sbt,t->sb", P_pi, v)
        b_act = torch.argmin(q, dim=1)
        s_idx = torch.arange(S, device=device)
        for _ in range(30):
            P_b = P_pi[s_idx, b_act, :]
            r_b = R_pi[s_idx, b_act]
            v_br = torch.linalg.solve(eye_S - game.gamma * P_b, r_b)
            q_br = R_pi + game.gamma * torch.einsum("sbt,t->sb", P_pi, v_br)
            b_new = torch.argmin(q_br, dim=1)
            if torch.equal(b_new, b_act):
                v = v_br
                break
            b_act = b_new
            v = v_br

    _sync(device)
    return {"v": v, "pi": pi, "mu": mu, "time_s": time.perf_counter() - t0}


# =====================================================================
# Coupled Non-Rectangular r-Rectangular Robust MDP Solvers
# =====================================================================


@torch.no_grad()
def certify_rmdp_solution(rmdp: FactoredRMDP, v: torch.Tensor) -> dict[str, float]:
    """Certify exact true full-|S| robust Bellman residual ||v - T_rob(v)||_inf."""
    _, w_star = dispatch_rmdp_oracle(v, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
    q = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, w_star)
    v_next = q.max(dim=1).values
    return {"full_S_bellman_res": float((v - v_next).abs().max().item())}


@torch.no_grad()
def _rmdp_eval_fixed_policy(
    rmdp: FactoredRMDP,
    a_act: torch.Tensor,
    w_init: torch.Tensor,
    tol: float = 1e-11,
    max_iter: int = 30,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Evaluate fixed deterministic policy a_act in coupled r-rectangular RMDP via Woodbury adversary PI."""
    S, r = rmdp.S, rmdp.r
    device = rmdp.R.device
    s_idx = torch.arange(S, device=device)
    r_a = rmdp.R[s_idx, a_act]
    Phi_a = rmdp.Phi[s_idx, a_act, :]
    eye_r = torch.eye(r, dtype=torch.float64, device=device)

    w = w_init
    v = r_a + rmdp.gamma * (Phi_a @ w)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        Q_star, g_w = dispatch_rmdp_oracle(v, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
        if rmdp.gamma * float((w - g_w).abs().max().item()) <= tol:
            w = g_w
            v = r_a + rmdp.gamma * (Phi_a @ w)
            break
        J = eye_r - rmdp.gamma * (Q_star @ Phi_a)
        w = torch.linalg.solve(J, Q_star @ r_a)
        v = r_a + rmdp.gamma * (Phi_a @ w)
    return v, w, iters


@torch.no_grad()
def solve_rmdp_factored_nash_gpu(
    rmdp: FactoredRMDP,
    tol: float = 1e-8,
    max_iter: int = 100,
    theta: float = 0.90,
    profile_components: bool = True,
) -> dict[str, Any]:
    """FactoredNash-GPU for coupled r-rectangular RMDPs: Dual-Monotone Cached Woodbury-Danskin SSN + Factored-RPI."""
    device = rmdp.R.device
    S, r = rmdp.S, rmdp.r
    s_idx = torch.arange(S, device=device)
    eye_r = torch.eye(r, dtype=torch.float64, device=device)

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    timings = {
        "dgemv_payoff_s": 0.0,
        "rmdp_oracle_s": 0.0,
        "dgemm_jac_s": 0.0,
        "woodbury_solve_s": 0.0,
        "hk_br_s": 0.0,
    }

    def eval_state(w_vec: torch.Tensor):
        if profile_components:
            _sync(device)
            t0 = time.perf_counter()
        q = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, w_vec)
        v_s, a_s = torch.max(q, dim=1)
        if profile_components:
            _sync(device)
            t1 = time.perf_counter()
            timings["dgemv_payoff_s"] += t1 - t0
        Q_s, g_w = dispatch_rmdp_oracle(v_s, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
        if profile_components:
            _sync(device)
            timings["rmdp_oracle_s"] += time.perf_counter() - t1
        F_w = w_vec - g_w
        f_scaled = rmdp.gamma * float(F_w.abs().max().item())
        return v_s, a_s, Q_s, g_w, F_w, f_scaled

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v, a_act, Q_star, g_w, F_w, f_scaled = eval_state(w)
    oracle_evals = 1
    F_best = f_scaled

    v_hk: torch.Tensor | None = None
    w_hk: torch.Tensor | None = None
    a_hk_next: torch.Tensor | None = None
    newton_accepted = 0
    hk_fallbacks = 0
    outer_iters = 0

    for it in range(1, max_iter + 1):
        if f_scaled <= tol:
            break
        outer_iters = it

        if profile_components:
            _sync(device)
            t0 = time.perf_counter()
        Phi_a = rmdp.Phi[s_idx, a_act, :]
        J = eye_r - rmdp.gamma * (Q_star @ Phi_a)
        if profile_components:
            _sync(device)
            t1 = time.perf_counter()
            timings["dgemm_jac_s"] += t1 - t0

        newton_ok = False
        try:
            dw = torch.linalg.solve(J, -F_w)
            if torch.isfinite(dw).all():
                newton_ok = True
        except RuntimeError:
            newton_ok = False

        if profile_components:
            _sync(device)
            timings["woodbury_solve_s"] += time.perf_counter() - t1

        accepted = False
        if newton_ok:
            w_try = w + dw
            v_t, a_t, Q_t, g_t, F_t, f_t = eval_state(w_try)
            oracle_evals += 1
            if f_t <= tol or f_t <= theta * F_best:
                w, v, a_act, Q_star, g_w, F_w, f_scaled = w_try, v_t, a_t, Q_t, g_t, F_t, f_t
                F_best = min(F_best, f_scaled)
                newton_accepted += 1
                accepted = True
                if f_scaled <= tol:
                    break

        if not accepted:
            hk_fallbacks += 1
            if profile_components:
                _sync(device)
                t0 = time.perf_counter()
            v_br, w_br, _ = _rmdp_eval_fixed_policy(rmdp, a_act, w_init=w)
            if profile_components:
                _sync(device)
                timings["hk_br_s"] += time.perf_counter() - t0
            if v_hk is None or bool((v_br >= v_hk - 1e-11).all().item()):
                v_hk, w_hk = v_br, w_br
                w = w_hk
                v, a_act, Q_star, g_w, F_w, f_scaled = eval_state(w)
                oracle_evals += 1
                a_hk_next = a_act.clone()
            else:
                assert w_hk is not None and a_hk_next is not None
                if profile_components:
                    _sync(device)
                    t0 = time.perf_counter()
                v_hk, w_hk, _ = _rmdp_eval_fixed_policy(rmdp, a_hk_next, w_init=w_hk)
                if profile_components:
                    _sync(device)
                    timings["hk_br_s"] += time.perf_counter() - t0
                w = w_hk
                v, a_act, Q_star, g_w, F_w, f_scaled = eval_state(w)
                oracle_evals += 1
                a_hk_next = a_act.clone()

            F_best = min(F_best, f_scaled)
            if f_scaled <= tol:
                break

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_rmdp_solution(rmdp, v)
    return {
        "solver": "FactoredNash-GPU",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "oracle_evals": oracle_evals,
        "newton_accepted": newton_accepted,
        "hk_fallbacks": hk_fallbacks,
        "scaled_reduced_res": f_scaled,
        "timings": timings,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_rmdp_plain_hk(
    rmdp: FactoredRMDP, tol: float = 1e-8, max_iter: int = 80
) -> dict[str, Any]:
    """Veto-1g (P0-2): Plain Factored Robust Policy Iteration (Factored-RPI)."""
    device = rmdp.R.device
    r = rmdp.r

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v = torch.zeros(rmdp.S, dtype=torch.float64, device=device)
    outer_iters = 0
    inner_total = 0
    f_scaled = float("inf")

    for it in range(1, max_iter + 1):
        outer_iters = it
        q = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, w)
        v, a_act = torch.max(q, dim=1)
        _, g_w = dispatch_rmdp_oracle(v, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
        f_scaled = rmdp.gamma * float((w - g_w).abs().max().item())
        if f_scaled <= tol:
            break
        _, w_br, inner_it = _rmdp_eval_fixed_policy(rmdp, a_act, w_init=w)
        inner_total += inner_it
        w = w_br

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_rmdp_solution(rmdp, v)
    return {
        "solver": "Factored-RPI",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "hk_br_inner_iters": inner_total,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_rmdp_vi(
    rmdp: FactoredRMDP, tol: float = 1e-8, max_iter: int = 500, time_cap_s: float = 40.0
) -> dict[str, Any]:
    """Veto-1a: Reduced-space Robust Value Iteration."""
    device = rmdp.R.device
    r = rmdp.r

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v = torch.zeros(rmdp.S, dtype=torch.float64, device=device)
    outer_iters = 0
    f_scaled = float("inf")

    for it in range(1, max_iter + 1):
        outer_iters = it
        q = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, w)
        v = q.max(dim=1).values
        _, g_w = dispatch_rmdp_oracle(v, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
        f_scaled = rmdp.gamma * float((g_w - w).abs().max().item())
        w = g_w
        if f_scaled <= tol or (time.perf_counter() - t_start) >= time_cap_s:
            break

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_rmdp_solution(rmdp, v)
    return {
        "solver": "VI",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_rmdp_anderson(
    rmdp: FactoredRMDP,
    m: int = 10,
    tol: float = 1e-8,
    max_iter: int = 500,
    time_cap_s: float = 40.0,
) -> dict[str, Any]:
    """Veto-1b: Reduced-space Anderson Acceleration AA-m for coupled r-rectangular RMDPs."""
    device = rmdp.R.device
    r = rmdp.r

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v = torch.zeros(rmdp.S, dtype=torch.float64, device=device)
    G_hist: list[torch.Tensor] = []
    F_hist: list[torch.Tensor] = []
    best_f = float("inf")
    f_scaled = float("inf")
    outer_iters = 0

    for it in range(1, max_iter + 1):
        outer_iters = it
        q = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, w)
        v = q.max(dim=1).values
        _, g_w = dispatch_rmdp_oracle(v, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
        f_w = g_w - w
        f_scaled = rmdp.gamma * float(f_w.abs().max().item())
        if f_scaled <= tol or (time.perf_counter() - t_start) >= time_cap_s:
            break
        if f_scaled > 10.0 * best_f and len(F_hist) > 2:
            G_hist, F_hist = [g_w], [f_w]
            w = g_w
            continue
        best_f = min(best_f, f_scaled)
        G_hist.append(g_w)
        F_hist.append(f_w)
        if len(G_hist) > m + 1:
            G_hist.pop(0)
            F_hist.pop(0)
        w = _anderson_step(G_hist, F_hist)

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_rmdp_solution(rmdp, v)
    return {
        "solver": f"AA-{m}",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_rmdp_pdhg(
    rmdp: FactoredRMDP,
    tol: float = 1e-8,
    max_iter: int = 600,
    time_cap_s: float = 35.0,
    theta_extrap: float = 0.7,
) -> dict[str, Any]:
    """Veto-1c (P0-5): Batched GPU First-Order Extrapolated PDHG for coupled r-rectangular RMDPs."""
    device = rmdp.R.device
    r = rmdp.r

    _sync(device)
    _reset_peak_mem(device)
    t_start = time.perf_counter()

    w = torch.zeros(r, dtype=torch.float64, device=device)
    v = torch.zeros(rmdp.S, dtype=torch.float64, device=device)
    v_prev = v.clone()
    outer_iters = 0
    f_scaled = float("inf")

    for it in range(1, max_iter + 1):
        outer_iters = it
        v_bar = v + theta_extrap * (v - v_prev)
        _, g_w = dispatch_rmdp_oracle(v_bar, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
        w = 0.5 * w + 0.5 * g_w
        q = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, w)
        v_next = q.max(dim=1).values
        v_prev = v
        v = v_next
        if it % 10 == 0 or it == max_iter or (time.perf_counter() - t_start) >= time_cap_s:
            _, g_exact = dispatch_rmdp_oracle(v, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
            q_ex = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, g_exact)
            v_ex = q_ex.max(dim=1).values
            f_scaled = float((v - v_ex).abs().max().item())
            if f_scaled <= tol or (time.perf_counter() - t_start) >= time_cap_s:
                break

    _sync(device)
    total_s = time.perf_counter() - t_start
    peak_gib = _peak_mem_gib(device)
    cert = certify_rmdp_solution(rmdp, v)
    return {
        "solver": "GPU-PDHG",
        "converged": bool(cert["full_S_bellman_res"] <= tol * 1.05),
        "time_s": total_s,
        "peak_vram_gib": peak_gib,
        "outer_iters": outer_iters,
        "scaled_reduced_res": f_scaled,
        "v": v,
        **cert,
    }


@torch.no_grad()
def solve_rmdp_dense_oracle(rmdp: FactoredRMDP, tol: float = 1e-11, max_iter: int = 80) -> dict[str, Any]:
    """Dense |S|x|S| Robust Policy Iteration exactness oracle for |S| <= 512."""
    assert rmdp.S <= 1024
    device = rmdp.R.device
    S = rmdp.S
    s_idx = torch.arange(S, device=device)
    eye_S = torch.eye(S, dtype=torch.float64, device=device)

    v = torch.zeros(S, dtype=torch.float64, device=device)
    prev_act: torch.Tensor | None = None
    for _ in range(max_iter):
        _, w_star = dispatch_rmdp_oracle(v, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
        q = rmdp.R + rmdp.gamma * torch.matmul(rmdp.Phi, w_star)
        v_next, a_act = torch.max(q, dim=1)
        if float((v - v_next).abs().max().item()) <= tol:
            v = v_next
            break
        if prev_act is not None and torch.equal(a_act, prev_act) and float((v - v_next).abs().max().item()) <= tol * 100.0:
            v = v_next
            break
        prev_act = a_act
        Phi_a = rmdp.Phi[s_idx, a_act, :]
        r_a = rmdp.R[s_idx, a_act]
        v_cur = v_next
        for _ in range(20):
            Q_cur, _ = dispatch_rmdp_oracle(v_cur, rmdp.Q_bar, rmdp.ball_type, rmdp.radius)
            P_dense = Phi_a @ Q_cur
            v_eval = torch.linalg.solve(eye_S - rmdp.gamma * P_dense, r_a)
            if float((v_eval - v_cur).abs().max().item()) <= max(tol, 1e-10):
                v_cur = v_eval
                break
            v_cur = v_eval
        v = v_cur
    return {"v": v}
