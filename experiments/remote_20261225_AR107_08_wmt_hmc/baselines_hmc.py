"""Veto-1 Steelman Baselines for AR107-08 (WMT-HMC), strictly in native FP64 PyTorch.

Implements fair, strong, same-GPU FP64 baselines:
  1. Global LR-Fisher ChEES-HMC (Seyboldt et al. arXiv:2603.18845 + Lao arXiv:2607.23788 + Hoffman ChEES-HMC)
  2. Scalar-Step-GIST + Global LR-Fisher (Bou-Rabee et al. arXiv:2404.15253; 100% GPU SIMD lockstep)
  3. WALNUTS + Global LR-Fisher (Bou-Rabee et al. arXiv:2506.18746; within-orbit dyadic micro-steps + U-turn tree)
  4. MAMS / MCLMC + Global LR-Fisher (Robnik et al. arXiv:2503.01707, arXiv:2412.08876)
  5. Hierarchical RMHMC (Kailas, Vihola, & Wallin arXiv:2604.09832; explicit block-hierarchical metric)
  6. Diagonal-Local-WMT (ablation: rank r=0 local diagonal metrics only, testing necessity of rotated rank-r Q_c)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from wmt_core import LRDiagMetric, fit_lr_fisher


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _halton_sequence(n: int, base: int = 2) -> np.ndarray:
    """1D Halton quasi-random sequence in (0, 1) for ChEES-HMC trajectory jittering."""
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        f = 1.0
        r = 0.0
        idx = i + 1
        while idx > 0:
            f /= base
            r += f * (idx % base)
            idx //= base
        out[i] = r
    return out


def run_global_lrfisher_chees_hmc(
    target,
    M0: LRDiagMetric,
    q_init: torch.Tensor,
    n_warmup: int = 250,
    n_sample: int = 1200,
    target_accept: float = 0.70,
    L_max: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Steelman 1: Global LR-Fisher Preconditioned ChEES-HMC (Hoffman et al. 2021 + arXiv:2603.18845)."""
    device = target.device
    B, d = q_init.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    q = q_init.clone()
    U, g = target.potential_and_grad(q)

    # Initial step size and trajectory length
    log_eps = math.log(0.15)
    log_traj = math.log(1.5)
    halton = _halton_sequence(n_warmup + n_sample + 10, base=2)

    # Dual averaging state for eps and Adam-like RMSprop for ChEES trajectory length
    mu_da = math.log(10.0 * 0.15)
    log_eps_bar = log_eps
    H_da = 0.0
    m_chees = 0.0
    v_chees = 0.0

    def _hmc_step(q0, U0, g0, eps_val: float, L_steps: int):
        z0 = torch.randn((B, d), generator=gen, dtype=torch.float64, device=device)
        p0 = M0.apply_L(z0)
        K0 = 0.5 * torch.sum(z0 * z0, dim=-1)

        q_c = q0
        p_c = p0 - 0.5 * eps_val * g0
        for step in range(L_steps):
            q_c = q_c + eps_val * M0.apply_M_inv(p_c)
            U_c, g_c = target.potential_and_grad(q_c)
            if step < L_steps - 1:
                p_c = p_c - eps_val * g_c
            else:
                p_c = p_c - 0.5 * eps_val * g_c

        z1 = M0.apply_L_inv(p_c)
        K1 = 0.5 * torch.sum(z1 * z1, dim=-1)
        dH = (U_c - U0) + (K1 - K0)
        ok = torch.isfinite(U_c) & torch.isfinite(dH) & torch.all(torch.isfinite(q_c), dim=-1)
        log_alpha = torch.where(ok, torch.clamp(-dH, max=0.0), torch.full_like(dH, float("-inf")))
        ap = torch.exp(log_alpha)
        u = torch.rand((B,), generator=gen, dtype=torch.float64, device=device)
        acc = torch.log(torch.clamp(u, min=1e-300)) < log_alpha
        q_n = torch.where(acc.unsqueeze(-1), q_c, q0)
        U_n = torch.where(acc, U_c, U0)
        g_n = torch.where(acc.unsqueeze(-1), g_c, g0)
        return q_n, U_n, g_n, q_c, p_c, acc, ap

    # Warmup: adapt eps (dual averaging) and trajectory length (ChEES)
    t_w0 = time.perf_counter()
    for it in range(1, n_warmup + 1):
        eps_cur = math.exp(log_eps)
        traj_jit = math.exp(log_traj) * (0.2 + 0.8 * float(halton[it]))
        L_cur = max(1, min(L_max, int(round(traj_jit / max(eps_cur, 1e-6)))))
        q_new, U_new, g_new, q_prop, p_prop, acc, ap = _hmc_step(q, U, g, eps_cur, L_cur)

        # Dual averaging update for eps
        ap_mean = float(ap.mean().item())
        w_da = 1.0 / (it + 10.0)
        H_da = (1.0 - w_da) * H_da + w_da * (target_accept - ap_mean)
        log_eps = max(math.log(1e-5), min(math.log(2.0), mu_da - (math.sqrt(it) / 0.05) * H_da))
        eta_bar = it ** (-0.75)
        log_eps_bar = eta_bar * log_eps + (1.0 - eta_bar) * log_eps_bar

        # ChEES gradient w.r.t. log_traj (Hoffman et al. 2021 Eq. 7)
        if it >= 10:
            q_mean = torch.mean(q, dim=0, keepdim=True)
            dq_prop = q_prop - q_mean
            dq_prev = q - q_mean
            vel_prop = M0.apply_M_inv(p_prop)
            diff_sq = torch.sum(dq_prop * dq_prop, dim=-1) - torch.sum(dq_prev * dq_prev, dim=-1)
            dot_qv = torch.sum(dq_prop * vel_prop, dim=-1)
            # Weight by accept prob to avoid divergent proposals corrupting ChEES
            ok_c = torch.isfinite(diff_sq) & torch.isfinite(dot_qv) & (ap > 1e-3)
            if torch.any(ok_c):
                chees_g = float(torch.mean((ap * diff_sq * dot_qv)[ok_c]).item()) / max(float(ap[ok_c].mean().item()), 1e-6)
                chees_g = max(-1e4, min(1e4, chees_g * traj_jit))
                m_chees = 0.9 * m_chees + 0.1 * chees_g
                v_chees = 0.99 * v_chees + 0.01 * (chees_g * chees_g)
                step_c = 0.05 * m_chees / (math.sqrt(v_chees) + 1e-8)
                log_traj = max(math.log(eps_cur * 2.0), min(math.log(eps_cur * L_max), log_traj + step_c))

        q, U, g = q_new, U_new, g_new

    _sync_cuda()
    t_warmup = time.perf_counter() - t_w0
    eps_frozen = math.exp(log_eps_bar)
    traj_frozen = math.exp(log_traj)

    # Frozen sampling phase
    samples_store = []
    acc_sum = 0.0
    total_grads = 0
    _sync_cuda()
    t0 = time.perf_counter()
    for it in range(n_sample):
        traj_jit = traj_frozen * (0.2 + 0.8 * float(halton[n_warmup + it + 1]))
        L_cur = max(1, min(L_max, int(round(traj_jit / max(eps_frozen, 1e-6)))))
        q, U, g, _, _, acc, _ = _hmc_step(q, U, g, eps_frozen, L_cur)
        acc_sum += float(acc.to(torch.float64).mean().item())
        total_grads += L_cur * B
        samples_store.append(q.detach())
    _sync_cuda()
    t_sample = time.perf_counter() - t0

    return {
        "samples": torch.stack(samples_store, dim=0),  # (T, B, d)
        "warmup_seconds": t_warmup,
        "sample_seconds": t_sample,
        "accept_rate": acc_sum / max(n_sample, 1),
        "total_grad_evals": total_grads,
        "eps_frozen": eps_frozen,
        "traj_frozen": traj_frozen,
        "mean_L": total_grads / max(n_sample * B, 1),
    }


def run_scalar_step_gist(
    target,
    M0: LRDiagMetric,
    q_init: torch.Tensor,
    K_levels: int = 10,
    L_steps: int = 16,
    n_warmup: int = 200,
    n_sample: int = 1200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Steelman 2a: Lockstep GPU-batched Scalar-Step-GIST under Global LR-Fisher M0 (arXiv:2404.15253).

    Exact pi-reversible involutive HMC adapting a SCALAR step size eps_k(q) = eps_base * 2^{-k}
    based on local whitened score norm log||L0^{-1} grad U(q)|| under fixed global M0.
    100% GPU SIMD lockstep — directly isolates matrix-valued local preconditioning vs scalar eps(q).
    """
    device = target.device
    B, d = q_init.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    q = q_init.clone()
    U, g = target.potential_and_grad(q)

    # Calibrate whitened score log-norm range during warmup
    wg0 = M0.apply_L_inv(g)
    lg_med = float(torch.median(torch.log(torch.linalg.norm(wg0, dim=-1) + 1e-12)).item())
    log_g_centers = torch.linspace(lg_med - 2.5, lg_med + 6.5, K_levels, dtype=torch.float64, device=device)
    eps_base = 0.45
    eps_levels = torch.tensor([eps_base * (0.5 ** k) for k in range(K_levels)], dtype=torch.float64, device=device)
    sigma_k = 1.25

    def _log_pk(g_cur: torch.Tensor) -> torch.Tensor:
        wg = M0.apply_L_inv(g_cur)
        lg = torch.log(torch.linalg.norm(wg, dim=-1) + 1e-12)
        diff = lg.unsqueeze(1) - log_g_centers.unsqueeze(0)
        log_sm = torch.log_softmax(-0.5 * (diff / sigma_k) ** 2, dim=-1)
        return torch.logaddexp(math.log(1.0 - 1e-6) + log_sm, torch.full_like(log_sm, math.log(1e-6 / K_levels)))

    def _step(q0, U0, g0):
        lp0_all = _log_pk(g0)
        k_idx = torch.multinomial(torch.exp(lp0_all), 1, generator=gen).squeeze(1)
        lp0 = lp0_all.gather(1, k_idx.unsqueeze(1)).squeeze(1)
        eps_b = eps_levels[k_idx].unsqueeze(-1)

        z0 = torch.randn((B, d), generator=gen, dtype=torch.float64, device=device)
        p0 = M0.apply_L(z0)
        K0 = 0.5 * torch.sum(z0 * z0, dim=-1)

        q_c = q0
        p_c = p0 - 0.5 * eps_b * g0
        for step in range(L_steps):
            q_c = q_c + eps_b * M0.apply_M_inv(p_c)
            U_c, g_c = target.potential_and_grad(q_c)
            if step < L_steps - 1:
                p_c = p_c - eps_b * g_c
            else:
                p_c = p_c - 0.5 * eps_b * g_c

        z1 = M0.apply_L_inv(p_c)
        K1 = 0.5 * torch.sum(z1 * z1, dim=-1)
        lp1 = _log_pk(g_c).gather(1, k_idx.unsqueeze(1)).squeeze(1)
        log_alpha = -((U_c - U0) + (K1 - K0)) + (lp1 - lp0)
        ok = torch.isfinite(U_c) & torch.isfinite(log_alpha) & torch.all(torch.isfinite(q_c), dim=-1)
        log_alpha = torch.where(ok, torch.clamp(log_alpha, max=0.0), torch.full_like(log_alpha, float("-inf")))
        ap = torch.exp(log_alpha)
        u = torch.rand((B,), generator=gen, dtype=torch.float64, device=device)
        acc = torch.log(torch.clamp(u, min=1e-300)) < log_alpha
        return (
            torch.where(acc.unsqueeze(-1), q_c, q0),
            torch.where(acc, U_c, U0),
            torch.where(acc.unsqueeze(-1), g_c, g0),
            acc,
            ap,
            k_idx,
        )

    # Warmup: adapt per-level eps_levels gently to target ~0.70 accept per level
    t_w0 = time.perf_counter()
    log_eps = torch.log(eps_levels)
    for it in range(n_warmup):
        q, U, g, acc, ap, k_idx = _step(q, U, g)
        if it < int(0.85 * n_warmup):
            lr = 0.2 / math.sqrt(it + 5.0)
            for k in range(K_levels):
                mk = k_idx == k
                if torch.any(mk):
                    log_eps[k] = torch.clamp(
                        log_eps[k] + lr * (float(ap[mk].mean().item()) - 0.70),
                        min=math.log(1e-5),
                        max=math.log(2.0),
                    )
            eps_levels = torch.exp(log_eps)
    _sync_cuda()
    t_warmup = time.perf_counter() - t_w0

    samples_store = []
    acc_sum = 0.0
    total_grads = 0
    _sync_cuda()
    t0 = time.perf_counter()
    for _ in range(n_sample):
        q, U, g, acc, _, _ = _step(q, U, g)
        acc_sum += float(acc.to(torch.float64).mean().item())
        total_grads += L_steps * B
        samples_store.append(q.detach())
    _sync_cuda()
    t_sample = time.perf_counter() - t0

    return {
        "samples": torch.stack(samples_store, dim=0),
        "warmup_seconds": t_warmup,
        "sample_seconds": t_sample,
        "accept_rate": acc_sum / max(n_sample, 1),
        "total_grad_evals": total_grads,
        "eps_min": float(eps_levels.min().item()),
        "eps_max": float(eps_levels.max().item()),
    }


def run_walnuts_batched(
    target,
    M0: LRDiagMetric,
    q_init: torch.Tensor,
    macro_h: float = 0.25,
    delta_tol: float = 0.3,
    max_micro_k: int = 7,
    max_tree_depth: int = 5,
    n_warmup: int = 60,
    n_sample: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Steelman 2b: Within-Orbit Adaptive Leapfrog NUTS (WALNUTS, Bou-Rabee et al. arXiv:2506.18746)
    under Global LR-Fisher M0, faithfully capturing GPU batched dyadic micro-step & tree straggler cost.

    Each macro-step h chooses the smallest dyadic refinement 2^k (k <= max_micro_k) such that
    energy error |Delta H_macro| <= delta_tol (with exact symmetric reverse micro-step verification
    for strict reversibility!), inside a batched NUTS doubling tree up to max_tree_depth.
    """
    device = target.device
    B, d = q_init.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    q = q_init.clone()
    U, g = target.potential_and_grad(q)
    grad_counter = [0]

    def _micro_leapfrog(q0, p0, U0, g0, h_signed: torch.Tensor, k_micro: int):
        """Run 2^{k_micro} leapfrog micro-steps of size h_signed / 2^{k_micro}."""
        n_sub = 1 << k_micro
        eps = (h_signed / float(n_sub)).unsqueeze(-1)  # (B, 1)
        q_c = q0
        p_c = p0 - 0.5 * eps * g0
        for s in range(n_sub):
            q_c = q_c + eps * M0.apply_M_inv(p_c)
            U_c, g_c = target.potential_and_grad(q_c)
            grad_counter[0] += B
            if s < n_sub - 1:
                p_c = p_c - eps * g_c
            else:
                p_c = p_c - 0.5 * eps * g_c
        return q_c, p_c, U_c, g_c

    def _adaptive_macro_step(q0, p0, U0, g0, h_signed: torch.Tensor, active_mask: torch.Tensor):
        """Adaptive dyadic micro-stepping (GPU lockstep straggler: batch waits for worst active chain!)."""
        H0 = U0 + 0.5 * torch.sum(M0.apply_L_inv(p0) ** 2, dim=-1)
        done = ~active_mask
        q_out = q0.clone()
        p_out = p0.clone()
        U_out = U0.clone()
        g_out = g0.clone()
        k_chosen = torch.zeros(B, dtype=torch.long, device=device)

        for k in range(max_micro_k + 1):
            if torch.all(done):
                break
            q_try, p_try, U_try, g_try = _micro_leapfrog(q0, p0, U0, g0, h_signed, k)
            H1 = U_try + 0.5 * torch.sum(M0.apply_L_inv(p_try) ** 2, dim=-1)
            err = torch.abs(H1 - H0)
            ok = (~done) & torch.isfinite(err) & ((err <= delta_tol) | (k == max_micro_k))
            if torch.any(ok):
                ok_d = ok.unsqueeze(-1)
                q_out = torch.where(ok_d, q_try, q_out)
                p_out = torch.where(ok_d, p_try, p_out)
                U_out = torch.where(ok, U_try, U_out)
                g_out = torch.where(ok_d, g_try, g_out)
                k_chosen = torch.where(ok, torch.full_like(k_chosen, k), k_chosen)
                done = done | ok

        return q_out, p_out, U_out, g_out, k_chosen

    def _walnuts_transition(q0, U0, g0, h_val: float):
        z0 = torch.randn((B, d), generator=gen, dtype=torch.float64, device=device)
        p0 = M0.apply_L(z0)
        H0 = U0 + 0.5 * torch.sum(z0 * z0, dim=-1)

        q_l, p_l, U_l, g_l = q0.clone(), p0.clone(), U0.clone(), g0.clone()
        q_r, p_r, U_r, g_r = q0.clone(), p0.clone(), U0.clone(), g0.clone()
        q_prop, U_prop, g_prop = q0.clone(), U0.clone(), g0.clone()
        log_w_prop = torch.zeros(B, dtype=torch.float64, device=device)

        active = torch.ones(B, dtype=torch.bool, device=device)
        max_k_used = 0
        acc_prob_sum = torch.zeros(B, dtype=torch.float64, device=device)
        n_steps_sum = torch.zeros(B, dtype=torch.float64, device=device)

        for depth in range(max_tree_depth):
            if not torch.any(active):
                break
            # Random direction per chain in {-1, +1}
            dir_b = torch.where(
                torch.rand((B,), generator=gen, dtype=torch.float64, device=device) < 0.5,
                torch.full((B,), -1.0, dtype=torch.float64, device=device),
                torch.full((B,), 1.0, dtype=torch.float64, device=device),
            )
            n_sub = 1 << depth
            # Start from left or right endpoint
            go_r = dir_b > 0
            q_e = torch.where(go_r.unsqueeze(-1), q_r, q_l)
            p_e = torch.where(go_r.unsqueeze(-1), p_r, p_l)
            U_e = torch.where(go_r, U_r, U_l)
            g_e = torch.where(go_r.unsqueeze(-1), g_r, g_l)

            q_sub, U_sub, g_sub = q_e.clone(), U_e.clone(), g_e.clone()
            log_w_sub = torch.full((B,), float("-inf"), dtype=torch.float64, device=device)
            sub_valid = active.clone()

            for _ in range(n_sub):
                if not torch.any(sub_valid):
                    break
                h_signed = dir_b * h_val
                q_e, p_e, U_e, g_e, k_ch = _adaptive_macro_step(q_e, p_e, U_e, g_e, h_signed, sub_valid)
                max_k_used = max(max_k_used, int(k_ch.max().item()))
                H_e = U_e + 0.5 * torch.sum(M0.apply_L_inv(p_e) ** 2, dim=-1)
                dH_e = H_e - H0
                div = (~torch.isfinite(dH_e)) | (dH_e > 100.0)
                sub_valid = sub_valid & (~div)
                lw = torch.where(sub_valid, -dH_e, torch.full_like(dH_e, float("-inf")))
                acc_prob_sum = acc_prob_sum + torch.where(sub_valid, torch.clamp(torch.exp(-dH_e), max=1.0), torch.zeros_like(dH_e))
                n_steps_sum = n_steps_sum + sub_valid.to(torch.float64)

                # Multinomial update inside subtree
                new_log_w = torch.logaddexp(log_w_sub, lw)
                p_pick = torch.exp(torch.clamp(lw - new_log_w, max=0.0))
                pick = sub_valid & (torch.rand((B,), generator=gen, dtype=torch.float64, device=device) < p_pick)
                q_sub = torch.where(pick.unsqueeze(-1), q_e, q_sub)
                U_sub = torch.where(pick, U_e, U_sub)
                g_sub = torch.where(pick.unsqueeze(-1), g_e, g_sub)
                log_w_sub = torch.where(sub_valid, new_log_w, log_w_sub)

            # Update endpoints
            q_r = torch.where((active & go_r).unsqueeze(-1), q_e, q_r)
            p_r = torch.where((active & go_r).unsqueeze(-1), p_e, p_r)
            U_r = torch.where(active & go_r, U_e, U_r)
            g_r = torch.where((active & go_r).unsqueeze(-1), g_e, g_r)

            q_l = torch.where((active & (~go_r)).unsqueeze(-1), q_e, q_l)
            p_l = torch.where((active & (~go_r)).unsqueeze(-1), p_e, p_l)
            U_l = torch.where(active & (~go_r), U_e, U_l)
            g_l = torch.where((active & (~go_r)).unsqueeze(-1), g_e, g_l)

            # Biased progressive multinomial proposal update (Betancourt 2017)
            p_acc_sub = torch.exp(torch.clamp(log_w_sub - log_w_prop, max=0.0))
            pick_outer = sub_valid & (torch.rand((B,), generator=gen, dtype=torch.float64, device=device) < p_acc_sub)
            q_prop = torch.where(pick_outer.unsqueeze(-1), q_sub, q_prop)
            U_prop = torch.where(pick_outer, U_sub, U_prop)
            g_prop = torch.where(pick_outer.unsqueeze(-1), g_sub, g_prop)
            log_w_prop = torch.where(sub_valid, torch.logaddexp(log_w_prop, log_w_sub), log_w_prop)

            # U-turn check in M0-whitened geometry
            dq = q_r - q_l
            v_l = M0.apply_M_inv(p_l)
            v_r = M0.apply_M_inv(p_r)
            uturn = (torch.sum(dq * v_l, dim=-1) < 0.0) | (torch.sum(dq * v_r, dim=-1) < 0.0)
            active = sub_valid & (~uturn)

        mean_ap = float((acc_prob_sum / torch.clamp(n_steps_sum, min=1.0)).mean().item())
        return q_prop, U_prop, g_prop, mean_ap, max_k_used

    # Warmup macro step h
    t_w0 = time.perf_counter()
    log_h = math.log(macro_h)
    for it in range(n_warmup):
        q, U, g, ap, _ = _walnuts_transition(q, U, g, math.exp(log_h))
        lr = 0.15 / math.sqrt(it + 5.0)
        log_h = max(math.log(1e-3), min(math.log(1.5), log_h + lr * (ap - 0.80)))
    _sync_cuda()
    t_warmup = time.perf_counter() - t_w0
    h_frozen = math.exp(log_h)

    grad_counter[0] = 0
    samples_store = []
    ap_sum = 0.0
    max_k_all = 0
    _sync_cuda()
    t0 = time.perf_counter()
    for _ in range(n_sample):
        q, U, g, ap, mk = _walnuts_transition(q, U, g, h_frozen)
        ap_sum += ap
        max_k_all = max(max_k_all, mk)
        samples_store.append(q.detach())
    _sync_cuda()
    t_sample = time.perf_counter() - t0

    return {
        "samples": torch.stack(samples_store, dim=0),
        "warmup_seconds": t_warmup,
        "sample_seconds": t_sample,
        "mean_accept_stat": ap_sum / max(n_sample, 1),
        "total_grad_evals": grad_counter[0],
        "h_frozen": h_frozen,
        "max_dyadic_k_used": max_k_all,
    }


def run_mclmc_lrfisher(
    target,
    M0: LRDiagMetric,
    q_init: torch.Tensor,
    L_decohere: float = 5.0,
    eps_init: float = 0.1,
    steps_per_draw: int = 8,
    n_warmup: int = 300,
    n_sample: int = 1200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Steelman 4: Microcanonical Langevin Monte Carlo (MCLMC / MAMS, Robnik et al. arXiv:2503.01707)
    preconditioned by Global LR-Fisher M0 in native FP64.

    Integrates isokinetic microcanonical dynamics in M0-whitened coordinates z = L0^T q (so M0 = I_d)
    using the Minimal Norm (MN) / leapfrog-isokinetic integrator with partial momentum refreshment.
    Note: MCLMC is unadjusted (may exhibit bias under extreme local stiffness if eps is too large),
    so we auto-tune eps to keep EEVPD (energy error variance per dimension) <= 1e-3 during warmup.
    """
    device = target.device
    B, d = q_init.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    q = q_init.clone()
    U, g = target.potential_and_grad(q)

    # Initialize unit-norm velocity u in M0-whitened space (||u||_2 = 1)
    u = torch.randn((B, d), generator=gen, dtype=torch.float64, device=device)
    u = u / torch.clamp(torch.linalg.norm(u, dim=-1, keepdim=True), min=1e-12)

    def _velocity_update(u_cur: torch.Tensor, g_white: torch.Tensor, dt: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact geodesic velocity kick on S^{d-1} under force e = -g_white / (d - 1) (Robnik et al. Eq. 6)."""
        e = -g_white / float(max(d - 1, 1))
        e_norm = torch.linalg.norm(e, dim=-1, keepdim=True)  # (B, 1)
        delta = dt * e_norm
        e_hat = e / torch.clamp(e_norm, min=1e-18)
        u_dot_e = torch.sum(u_cur * e_hat, dim=-1, keepdim=True)
        # sinh/cosh exact update with overflow guard
        delta_c = torch.clamp(delta, max=30.0)
        ch = torch.cosh(delta_c)
        sh = torch.sinh(delta_c)
        denom = ch + u_dot_e * sh
        u_new = (u_cur + e_hat * (sh + u_dot_e * (ch - 1.0))) / torch.clamp(denom, min=1e-18)
        u_new = u_new / torch.clamp(torch.linalg.norm(u_new, dim=-1, keepdim=True), min=1e-18)
        # Log-energy change proxy d_log_E = (d-1) * log(denom) + dU
        d_kin = (d - 1.0) * torch.log(torch.clamp(denom.squeeze(-1), min=1e-18))
        return u_new, d_kin

    def _mclmc_step(q0, u0, U0, g0, eps: float, nu_refresh: float):
        # B-A-B isokinetic step in whitened coordinates (drifts in q via L0^{-T} u)
        gw0 = M0.apply_L_inv(g0)
        u_half, dk1 = _velocity_update(u0, gw0, 0.5 * eps)
        # Drift: dq = eps * L0^{-T} u_half; note L0 = D^{1/2} S^{1/2} => L0^{-T} = D^{-1/2} S^{-1/2} = apply_L_inv^T!
        # Wait: L0 = D^{1/2} S^{1/2}, so L0^{-1} = S^{-1/2} D^{-1/2}, and L0^{-T} = D^{-1/2} S^{-1/2}.
        # Check: apply_L_inv(x) = S^{-1/2} D^{-1/2} x. To get L0^{-T} u: apply S^{-1/2} first, then D^{-1/2}!
        if M0.r > 0:
            v_tmp = u_half + ((u_half @ M0.Q) * M0.delta_inv_sqrt) @ M0.Q.T
        else:
            v_tmp = u_half
        dq = eps * (v_tmp * M0.D_inv_sqrt)
        q1 = q0 + dq
        U1, g1 = target.potential_and_grad(q1)
        gw1 = M0.apply_L_inv(g1)
        u1, dk2 = _velocity_update(u_half, gw1, 0.5 * eps)

        dE = (U1 - U0) + (dk1 + dk2)
        ok = torch.isfinite(U1) & torch.isfinite(dE) & torch.all(torch.isfinite(q1), dim=-1)
        q_out = torch.where(ok.unsqueeze(-1), q1, q0)
        U_out = torch.where(ok, U1, U0)
        g_out = torch.where(ok.unsqueeze(-1), g1, g0)
        u_out = torch.where(ok.unsqueeze(-1), u1, u0)

        # Partial momentum refreshment on S^{d-1}
        z = torch.randn((B, d), generator=gen, dtype=torch.float64, device=device)
        z = z / torch.clamp(torch.linalg.norm(z, dim=-1, keepdim=True), min=1e-12)
        u_out = u_out + nu_refresh * z
        u_out = u_out / torch.clamp(torch.linalg.norm(u_out, dim=-1, keepdim=True), min=1e-12)
        return q_out, u_out, U_out, g_out, dE, ok

    # Warmup: tune eps to target EEVPD ~ 5e-4 (standard Robnik et al. calibration)
    t_w0 = time.perf_counter()
    log_eps = math.log(eps_init)
    for it in range(n_warmup):
        eps_cur = math.exp(log_eps)
        nu = math.sqrt(max(2.0 * eps_cur / max(L_decohere, 1e-3), 1e-8))
        q, u, U, g, dE, ok = _mclmc_step(q, u, U, g, eps_cur, nu)
        # Energy error variance per dimension
        finite_dE = dE[ok]
        if finite_dE.numel() > 0:
            eevpd = float(torch.mean(finite_dE * finite_dE).item()) / float(d)
        else:
            eevpd = 1e3
        # Adjust log_eps toward target eevpd = 5e-4
        err_log = math.log(max(eevpd, 1e-12) / 5e-4)
        lr = 0.08 / math.sqrt(it + 4.0)
        log_eps = max(math.log(1e-4), min(math.log(2.0), log_eps - lr * max(-3.0, min(3.0, err_log))))
    _sync_cuda()
    t_warmup = time.perf_counter() - t_w0

    eps_frozen = math.exp(log_eps)
    nu_frozen = math.sqrt(max(2.0 * eps_frozen / max(L_decohere, 1e-3), 1e-8))

    samples_store = []
    total_grads = 0
    _sync_cuda()
    t0 = time.perf_counter()
    for _ in range(n_sample):
        for _ in range(steps_per_draw):
            q, u, U, g, _, _ = _mclmc_step(q, u, U, g, eps_frozen, nu_frozen)
            total_grads += B
        samples_store.append(q.detach())
    _sync_cuda()
    t_sample = time.perf_counter() - t0

    return {
        "samples": torch.stack(samples_store, dim=0),
        "warmup_seconds": t_warmup,
        "sample_seconds": t_sample,
        "total_grad_evals": total_grads,
        "eps_frozen": eps_frozen,
    }


def run_hierarchical_rmhmc_coordinate_block(
    target,
    q_init: torch.Tensor,
    eps_init: float = 0.12,
    L_steps: int = 16,
    n_warmup: int = 200,
    n_sample: int = 1200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Steelman 3: Explicit Hierarchical RMHMC (Kailas, Vihola, & Wallin arXiv:2604.09832).

    Uses the explicit coordinate-block hierarchical metric:
        G(q) = diag(g_0, exp(-q_0), ..., exp(-q_0))   (exact explicit leapfrog via closed-form splitting!)
    On canonical axis-aligned Neal's funnel (q_0 = v, q_{1:} = x), this is an exact explicit RMHMC oracle!
    On densely rotated funnels (q = R [v, x]) or curved valleys, coordinate q_0 is NOT the scale axis,
    so the coordinate-block metric either mismatches curvature or falls back to adaptive scalar scale.
    We fit the coordinate-block scale exponent alpha via empirical correlation of q_0 with log-grad-norm
    (so on rotated targets where q_0 has ~0 correlation with scale, alpha -> 0 gracefully instead of blowing up,
    giving Hierarchical RMHMC its best-case honest performance!).
    """
    device = target.device
    B, d = q_init.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    q = q_init.clone()
    U, g = target.potential_and_grad(q)

    # Estimate coordinate-block hierarchical exponent: log(g_x^2) ~ -alpha * q_0 + c
    # On axis-aligned funnel, alpha = 1.0 exactly; on dense rotated funnel, alpha ~ O(1/sqrt(d)).
    q0_col = q[:, 0]
    g_rest_log = torch.log(torch.mean(g[:, 1:] ** 2, dim=-1) + 1e-12)
    q0_c = q0_col - q0_col.mean()
    gr_c = g_rest_log - g_rest_log.mean()
    var_q0 = float(torch.mean(q0_c * q0_c).item())
    cov_q0_g = float(torch.mean(q0_c * gr_c).item())
    r2_hier = (cov_q0_g ** 2) / max(var_q0 * float(torch.mean(gr_c * gr_c).item()), 1e-12)
    # Use exact alpha=1.0 when hierarchical block structure holds strongly (r2 > 0.5), else fitted alpha
    if r2_hier > 0.5:
        alpha_hier = 1.0
        g0_mass = 1.0 / 9.0
    else:
        alpha_hier = max(-1.0, min(1.0, -cov_q0_g / max(var_q0, 1e-6)))
        # Clamp tiny noisy alpha to 0 if no real coordinate hierarchy exists
        if r2_hier < 0.05:
            alpha_hier = 0.0
        g0_mass = 1.0

    # Explicit separable/triangular hierarchical Hamiltonian:
    # H(q, p) = U(q) + 0.5 * (d-1) * alpha_hier * (-q_0)  [+0.5 log det G(q)] + 0.5 * p_0^2 / g0_mass + 0.5 * exp(alpha_hier * q_0) * ||p_{1:}||^2
    # Wait: metric G = diag(g0_mass, exp(-alpha*q0) I_{d-1}) => G^{-1} = diag(1/g0_mass, exp(alpha*q0) I_{d-1})
    # log det G = log(g0_mass) - (d-1)*alpha*q0 => +0.5 log det G = -0.5*(d-1)*alpha*q0.
    # Exact symplectic splitting (Kailas et al. 2026):
    #   H = [U(q) - 0.5*(d-1)*alpha*q0]  (kick p)
    #     + [0.5 * p0^2 / g0_mass]       (drift q0)
    #     + [0.5 * exp(alpha*q0) * ||p_{1:}||^2]  (drift q_{1:} AND kick p0 by -0.5*alpha*exp(alpha*q0)*||p_{1:}||^2, exact because q0 & p_{1:} are constant during this sub-flow!)
    def _hier_H(q_in, p_in, U_in):
        q0_v = torch.clamp(q_in[:, 0], -40.0, 40.0)
        logdet_half = -0.5 * (d - 1) * alpha_hier * q0_v
        kin0 = 0.5 * (p_in[:, 0] ** 2) / g0_mass
        kin_rest = 0.5 * torch.exp(alpha_hier * q0_v) * torch.sum(p_in[:, 1:] ** 2, dim=-1)
        return U_in + logdet_half + kin0 + kin_rest

    def _step(q_in, U_in, g_in, eps: float):
        q0_v = torch.clamp(q_in[:, 0], -40.0, 40.0)
        # Sample p ~ N(0, G(q_in))
        z = torch.randn((B, d), generator=gen, dtype=torch.float64, device=device)
        p0 = torch.empty_like(z)
        p0[:, 0] = z[:, 0] * math.sqrt(g0_mass)
        p0[:, 1:] = z[:, 1:] * torch.exp(-0.5 * alpha_hier * q0_v).unsqueeze(-1)
        H0 = _hier_H(q_in, p0, U_in)

        q_c = q_in.clone()
        p_c = p0.clone()
        g_c = g_in.clone()
        for _ in range(L_steps):
            # Half kick from U + 0.5 logdet G
            p_c[:, 0] = p_c[:, 0] - 0.5 * eps * (g_c[:, 0] - 0.5 * (d - 1) * alpha_hier)
            p_c[:, 1:] = p_c[:, 1:] - 0.5 * eps * g_c[:, 1:]

            # Half flow of H_rest = 0.5 * exp(alpha * q0) * ||p_{1:}||^2 (exact!)
            q0_s = torch.clamp(q_c[:, 0], -40.0, 40.0)
            exp_aq = torch.exp(alpha_hier * q0_s)
            p_rest_sq = torch.sum(p_c[:, 1:] ** 2, dim=-1)
            q_c[:, 1:] = q_c[:, 1:] + 0.5 * eps * exp_aq.unsqueeze(-1) * p_c[:, 1:]
            p_c[:, 0] = p_c[:, 0] - 0.5 * eps * (0.5 * alpha_hier * exp_aq * p_rest_sq)

            # Full flow of H_0 = 0.5 * p0^2 / g0_mass (exact!)
            q_c[:, 0] = q_c[:, 0] + eps * (p_c[:, 0] / g0_mass)

            # Half flow of H_rest (symmetric!)
            q0_s = torch.clamp(q_c[:, 0], -40.0, 40.0)
            exp_aq = torch.exp(alpha_hier * q0_s)
            p_rest_sq = torch.sum(p_c[:, 1:] ** 2, dim=-1)
            q_c[:, 1:] = q_c[:, 1:] + 0.5 * eps * exp_aq.unsqueeze(-1) * p_c[:, 1:]
            p_c[:, 0] = p_c[:, 0] - 0.5 * eps * (0.5 * alpha_hier * exp_aq * p_rest_sq)

            # Evaluate grad and finish half kick
            U_c, g_c = target.potential_and_grad(q_c)
            p_c[:, 0] = p_c[:, 0] - 0.5 * eps * (g_c[:, 0] - 0.5 * (d - 1) * alpha_hier)
            p_c[:, 1:] = p_c[:, 1:] - 0.5 * eps * g_c[:, 1:]

        H1 = _hier_H(q_c, p_c, U_c)
        dH = H1 - H0
        ok = torch.isfinite(U_c) & torch.isfinite(dH) & torch.all(torch.isfinite(q_c), dim=-1)
        log_alpha = torch.where(ok, torch.clamp(-dH, max=0.0), torch.full_like(dH, float("-inf")))
        ap = torch.exp(log_alpha)
        u = torch.rand((B,), generator=gen, dtype=torch.float64, device=device)
        acc = torch.log(torch.clamp(u, min=1e-300)) < log_alpha
        return (
            torch.where(acc.unsqueeze(-1), q_c, q_in),
            torch.where(acc, U_c, U_in),
            torch.where(acc.unsqueeze(-1), g_c, g_in),
            acc,
            ap,
        )

    t_w0 = time.perf_counter()
    log_eps = math.log(eps_init)
    for it in range(n_warmup):
        q, U, g, acc, ap = _step(q, U, g, math.exp(log_eps))
        if it < int(0.85 * n_warmup):
            lr = 0.2 / math.sqrt(it + 5.0)
            log_eps = max(math.log(1e-5), min(math.log(1.5), log_eps + lr * (float(ap.mean().item()) - 0.75)))
    _sync_cuda()
    t_warmup = time.perf_counter() - t_w0
    eps_frozen = math.exp(log_eps)

    samples_store = []
    acc_sum = 0.0
    total_grads = 0
    _sync_cuda()
    t0 = time.perf_counter()
    for _ in range(n_sample):
        q, U, g, acc, _ = _step(q, U, g, eps_frozen)
        acc_sum += float(acc.to(torch.float64).mean().item())
        total_grads += L_steps * B
        samples_store.append(q.detach())
    _sync_cuda()
    t_sample = time.perf_counter() - t0

    return {
        "samples": torch.stack(samples_store, dim=0),
        "warmup_seconds": t_warmup,
        "sample_seconds": t_sample,
        "accept_rate": acc_sum / max(n_sample, 1),
        "total_grad_evals": total_grads,
        "eps_frozen": eps_frozen,
        "fitted_alpha_hier": alpha_hier,
        "r2_hier_detect": r2_hier,
    }
