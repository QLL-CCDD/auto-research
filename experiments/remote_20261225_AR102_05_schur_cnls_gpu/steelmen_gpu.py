"""GPU Steelman Baselines (Veto-1c Unreduced Block-Jacobi SSN-CG & Veto-1a Restarted Halpern PDHG).

All steelmen share:
  - Identical pure torch.float64 (allow_tf32=False) precision
  - Identical tiled FP64 cut-pricing & inactive-cut pruning oracle
  - Identical exact global n(n-1) FP64 KKT stopping criterion (1e-6)
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch

from schur_cnls_core import (
    ActiveSet,
    SchurCNLSConfig,
    _exact_linesearch_1d,
    _initial_knn_edges,
    _proxalm_val_grad,
    cone_clarke_Q,
    enforce_fp64_guard,
    pdhg_phase1_warmstart,
    price_cuts_dgemm_fp64,
    price_cuts_triton_fp64,
    project_cone,
    sigma_scaled_inv_tau,
    verify_global_kkt_fp64,
    HAS_TRITON,
)


# ---------------------------------------------------------------------------
# Veto-1c: Unreduced Full n(d+1) Block-Jacobi SSN-CG (NO Xi-Schur, NO Deflation)
# ---------------------------------------------------------------------------

class UnreducedSSNOperator:
    """Full coupled n(d+1) x n(d+1) Hessian operator with strongest Block-Jacobi preconditioner.

    Preconditioner uses exact diag(H_tt)^{-1} on theta AND exact M_j^{-1} (batched d x d Cholesky)
    on Xi, cleanly isolating the exact algebraic gain of Xi-Schur elimination + affine deflation.
    """

    def __init__(
        self,
        X: torch.Tensor,
        act_i: torch.Tensor,
        act_j: torch.Tensor,
        sigma: float,
        rho: float,
        tau_theta: float,
        tau_xi: float,
        Q_cone: Optional[torch.Tensor] = None,
    ):
        self.n, self.d = X.shape
        self.device = X.device
        self.act_i = act_i
        self.act_j = act_j
        self.sigma = float(sigma)
        self.alpha_theta = 1.0 + (1.0 / tau_theta if math.isfinite(tau_theta) else 0.0)
        self.alpha_xi = rho + (1.0 / tau_xi if math.isfinite(tau_xi) else 0.0)
        self.m_act = int(act_i.numel())

        if self.m_act > 0:
            self.d_e = X[act_i] - X[act_j]
        else:
            self.d_e = torch.empty((0, self.d), dtype=torch.float64, device=self.device)

        # Diagonal of H_tt
        diag_tt = torch.full((self.n,), self.alpha_theta, dtype=torch.float64, device=self.device)
        if self.m_act > 0:
            ones = torch.ones(self.m_act, dtype=torch.float64, device=self.device)
            diag_tt.index_add_(0, act_j, ones, alpha=self.sigma)
            diag_tt.index_add_(0, act_i, ones, alpha=self.sigma)
        self.inv_diag_tt = 1.0 / diag_tt

        # Exact d x d diagonal blocks M_j for Block-Jacobi on Xi
        eye = torch.eye(self.d, dtype=torch.float64, device=self.device)
        M = eye.unsqueeze(0).expand(self.n, self.d, self.d).clone() * self.alpha_xi
        if Q_cone is not None:
            M.add_(Q_cone)
        if self.m_act > 0:
            outer = self.d_e.unsqueeze(2) * self.d_e.unsqueeze(1)
            M.index_add_(0, act_j, outer, alpha=self.sigma)
        self.L = torch.linalg.cholesky(M)
        self.Q_cone = Q_cone

    def matvec_pair(self, v_th: torch.Tensor, v_xi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_th = self.alpha_theta * v_th
        w_xi = self.alpha_xi * v_xi
        if self.Q_cone is not None:
            w_xi = w_xi + torch.bmm(self.Q_cone, v_xi.unsqueeze(2)).squeeze(2)
        if self.m_act > 0:
            # Combined residual on active edges: r_e = (v_th[j] - v_th[i]) + d_e^T v_xi[j]
            r_e = (v_th[self.act_j] - v_th[self.act_i]) + (self.d_e * v_xi[self.act_j]).sum(dim=1)
            w_th = w_th.clone()
            w_th.index_add_(0, self.act_j, r_e, alpha=self.sigma)
            w_th.index_add_(0, self.act_i, r_e, alpha=-self.sigma)
            w_xi = w_xi.clone()
            w_xi.index_add_(0, self.act_j, r_e.unsqueeze(1) * self.d_e, alpha=self.sigma)
        return w_th, w_xi

    def precond_pair(self, r_th: torch.Tensor, r_xi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_th = self.inv_diag_tt * r_th
        z_xi = torch.cholesky_solve(r_xi.unsqueeze(2), self.L, upper=False).squeeze(2)
        return z_th, z_xi


@torch.no_grad()
def solve_pcg_pair(
    op: UnreducedSSNOperator,
    b_th: torch.Tensor,
    b_xi: torch.Tensor,
    rtol: float = 1e-6,
    atol: float = 1e-12,
    max_iter: int = 500,
    check_every: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, int, float]:
    """Zero-sync GPU PCG for unreduced (theta, Xi) system (apples-to-apples with solve_pcg)."""
    x_th = torch.zeros_like(b_th)
    x_xi = torch.zeros_like(b_xi)
    r_th = b_th.clone()
    r_xi = b_xi.clone()
    b_norm = math.sqrt(float((b_th * b_th).sum().item() + (b_xi * b_xi).sum().item()))
    if b_norm <= atol:
        return x_th, x_xi, 0, 0.0
    tol = max(atol, rtol * b_norm)
    tol_sq = tol * tol
    eps_t = torch.tensor(1e-30, dtype=torch.float64, device=b_th.device)
    zero_t = torch.zeros((), dtype=torch.float64, device=b_th.device)
    one_t = torch.ones((), dtype=torch.float64, device=b_th.device)

    z_th, z_xi = op.precond_pair(r_th, r_xi)
    p_th, p_xi = z_th.clone(), z_xi.clone()
    rz = (r_th * z_th).sum() + (r_xi * z_xi).sum()
    rel_res = 1.0

    for it in range(1, max_iter + 1):
        Ap_th, Ap_xi = op.matvec_pair(p_th, p_xi)
        pAp = (p_th * Ap_th).sum() + (p_xi * Ap_xi).sum()
        valid = (pAp > eps_t) & (rz > eps_t)
        alpha = torch.where(valid, rz / torch.where(valid, pAp, one_t), zero_t)
        x_th.add_(p_th * alpha)
        x_xi.add_(p_xi * alpha)
        r_th.add_(Ap_th * (-alpha))
        r_xi.add_(Ap_xi * (-alpha))

        if (it % check_every == 0) or (it == max_iter):
            r_sq = float(((r_th * r_th).sum() + (r_xi * r_xi).sum()).item())
            rel_res = math.sqrt(max(r_sq, 0.0)) / b_norm
            if r_sq <= tol_sq or not math.isfinite(r_sq):
                return x_th, x_xi, it, rel_res
            if float(pAp.item()) <= 1e-30:
                return x_th, x_xi, it, rel_res

        z_th, z_xi = op.precond_pair(r_th, r_xi)
        rz_new = (r_th * z_th).sum() + (r_xi * z_xi).sum()
        valid_b = (rz > eps_t) & (rz_new > eps_t)
        beta = torch.where(valid_b, rz_new / torch.where(valid_b, rz, one_t), zero_t)
        p_th.mul_(beta).add_(z_th)
        p_xi.mul_(beta).add_(z_xi)
        rz = rz_new

    return x_th, x_xi, max_iter, rel_res


@torch.no_grad()
def solve_veto1c_unreduced_ssn_gpu(
    X: torch.Tensor,
    y: torch.Tensor,
    cfg: Optional[SchurCNLSConfig] = None,
    time_limit_s: float = 180.0,
) -> Dict:
    """Veto-1c: Identical outer ripALM + pricing/pruning, full n(d+1) Block-Jacobi SSN-CG."""
    enforce_fp64_guard()
    if cfg is None:
        cfg = SchurCNLSConfig()
    n, d = X.shape
    device = X.device
    norm_y = float(torch.linalg.vector_norm(y).item())
    denom = 1.0 + norm_y

    use_triton_price = HAS_TRITON and device.type == "cuda" and d <= 32
    if use_triton_price:
        _w_n = min(n, 128)
        price_cuts_triton_fp64(
            X[:_w_n], y[:_w_n], torch.zeros((_w_n, d), dtype=torch.float64, device=device),
            viol_tol=1e30, top_k=2, symmetric_j=True,
        )
        torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    V_lin = torch.cat([torch.ones((n, 1), dtype=torch.float64, device=device), X], dim=1)
    coef = torch.linalg.lstsq(V_lin, y).solution
    theta = (V_lin @ coef).clone()
    Xi = project_cone(
        coef[1:].unsqueeze(0).expand(n, d).clone(),
        cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
    ).clone()
    mu = torch.zeros((n, d), dtype=torch.float64, device=device)

    aset = ActiveSet(n, device)
    t_p0 = time.perf_counter()
    if cfg.init_knn > 0:
        ei0, ej0 = _initial_knn_edges(X, k=cfg.init_knn, block=cfg.pricing_block)
        aset.add_edges(ei0, ej0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_pricing_total = time.perf_counter() - t_p0
    t_phase1_total = 0.0
    t_pcg_total = 0.0

    total_alm_iters = 0
    total_ssn_iters = 0
    total_pcg_iters = 0
    total_phase1_iters = 0
    max_pcg_per_ssn = 0
    sigma = float(cfg.sigma_init)
    sigma_K = float(cfg.sigma_init * cfg.sigma_K_ratio)
    omega_p1 = 1.0
    timed_out = False
    cp_rounds = 0
    cur_kkt_est = 1.0

    for cp_round in range(1, cfg.max_cp_rounds + 1):
        if time.perf_counter() - t_start > time_limit_s:
            timed_out = True
            break
        cp_rounds = cp_round
        if cp_round > 1 or aset.size == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tp0 = time.perf_counter()
            if use_triton_price:
                max_viol_g, ci, cj, sum_sq_g = price_cuts_triton_fp64(
                    X, theta, Xi, viol_tol=min(cfg.tol * 0.5, 5e-7), top_k=2,
                )
            else:
                max_viol_g, ci, cj, sum_sq_g = price_cuts_dgemm_fp64(
                    X, theta, Xi,
                    top_k_per_i=cfg.top_k_per_i, top_k_per_j=cfg.top_k_per_j,
                    viol_tol=min(cfg.tol * 0.5, 5e-7),
                    block_i=cfg.pricing_block, block_j=cfg.pricing_block,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_pricing_total += time.perf_counter() - tp0
            rel_p_global = math.sqrt(sum_sq_g) / denom

            kkt_check = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            if kkt_check["kkt_active"] <= cfg.tol and max_viol_g <= cfg.tol and rel_p_global <= cfg.tol:
                break
            added = aset.add_edges(ci, cj)
            sub_tol = max(cfg.tol * 0.5, min(2e-3, max_viol_g * 0.1)) if added > 0 else cfg.tol * 0.5
            if added > 0:
                cur_kkt_est = max(cur_kkt_est, max_viol_g)
                if sigma * max_viol_g > 5.0:
                    sigma = max(cfg.sigma_init, min(sigma, 5.0 / max(max_viol_g, 1e-6)))
                    sigma_K = max(cfg.sigma_init * cfg.sigma_K_ratio, min(sigma_K, sigma * cfg.sigma_K_ratio))
        else:
            max_viol_g = float("inf")
            added = aset.size
            sub_tol = 2e-3

        d_e = X[aset.edge_i] - X[aset.edge_j] if aset.size > 0 else torch.empty((0, d), dtype=torch.float64, device=device)

        p1_done = False
        if cfg.use_phase1_warmstart and aset.size > 0 and (cp_round == 1 or max_viol_g > 5e-3 or added > max(10, int(0.05 * n))):
            p1_cap = cfg.phase1_iters_init if (cp_round == 1 or max_viol_g > 1e-1) else cfg.phase1_iters_round
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t10 = time.perf_counter()
            theta, Xi, aset.lam, omega_p1, p1_err, p1_it, p1_done = pdhg_phase1_warmstart(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, d_e, aset.lam,
                cfg, max_iters=p1_cap, sub_tol=sub_tol, omega=omega_p1,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_phase1_total += time.perf_counter() - t10
            total_phase1_iters += p1_it
            cur_kkt_est = p1_err
            if cfg.cone != "unconstrained":
                BT_l = torch.zeros((n, d), dtype=torch.float64, device=device)
                BT_l.index_add_(0, aset.edge_j, aset.lam.unsqueeze(1) * d_e)
                mu = -(cfg.rho * Xi + BT_l)

        kkt_act = verify_global_kkt_fp64(
            X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
            rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
            monotone_mask=cfg.monotone_mask, check_global_n2=False,
        )

        alm_cap = 0 if p1_done else (10 if sub_tol > 1e-4 else cfg.max_alm_iters_per_round)
        prev_primal_act = float("inf")

        for alm_it in range(1, alm_cap + 1):
            if time.perf_counter() - t_start > time_limit_s:
                timed_out = True
                break
            total_alm_iters += 1
            theta_k = theta.clone()
            Xi_k = Xi.clone()
            lam_k = aset.lam.clone()
            mu_k = mu.clone()
            base_inv_t = sigma_scaled_inv_tau(sigma) if cfg.use_sigma_scaled_tau else (1.0 / cfg.tau_theta)
            lm_prox = min(0.25, 0.5 * cur_kkt_est) if cur_kkt_est > 5e-3 else 0.0
            inv_tt = max(base_inv_t, lm_prox)
            inv_tx = max(base_inv_t, lm_prox)
            cur_tau_t = 1.0 / inv_tt
            cur_tau_x = 1.0 / inv_tx
            ssn_grad_tol = max(sub_tol * 0.15 * denom, 1e-9 * denom)
            g_norm = float("inf")
            delta_lm = 0.0

            for ssn_it in range(1, cfg.max_ssn_iters + 1):
                if time.perf_counter() - t_start > time_limit_s:
                    timed_out = True
                    break
                val, r_theta, r_Xi, g_e, z_e, U = _proxalm_val_grad(
                    X, y, theta, Xi, theta_k, Xi_k,
                    aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                    sigma, sigma_K, cfg, inv_tt=inv_tt, inv_tx=inv_tx,
                )
                g_norm = math.sqrt(float((r_theta * r_theta).sum().item() + (r_Xi * r_Xi).sum().item()))
                step_norm = math.sqrt(float(((theta - theta_k) ** 2).sum().item() + ((Xi - Xi_k) ** 2).sum().item()))
                rip_tol = max(ssn_grad_tol, 0.3 * min(inv_tt, inv_tx) * step_norm)
                if g_norm <= ssn_grad_tol or (ssn_it > 1 and g_norm <= rip_tol and g_norm <= 0.15 * sub_tol * denom):
                    break

                total_ssn_iters += 1
                act_mask = z_e > 0.0 if z_e.numel() > 0 else torch.empty(0, dtype=torch.bool, device=device)
                act_i = aset.edge_i[act_mask] if z_e.numel() > 0 else aset.edge_i
                act_j = aset.edge_j[act_mask] if z_e.numel() > 0 else aset.edge_j
                Q_cone = cone_clarke_Q(
                    U, sigma_K, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
                )

                op = UnreducedSSNOperator(
                    X, act_i, act_j,
                    sigma=sigma, rho=cfg.rho,
                    tau_theta=1.0 / (inv_tt + delta_lm),
                    tau_xi=1.0 / (inv_tx + delta_lm),
                    Q_cone=Q_cone,
                )
                cg_rtol = min(1e-3, max(1e-7, 1e-2 * min(1.0, g_norm / denom)))

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tc0 = time.perf_counter()
                d_theta, d_Xi, cg_iters, _ = solve_pcg_pair(
                    op, -r_theta, -r_Xi, rtol=cg_rtol, atol=1e-13 * denom, max_iter=cfg.pcg_max_iter,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_pcg_total += time.perf_counter() - tc0

                total_pcg_iters += cg_iters
                max_pcg_per_ssn = max(max_pcg_per_ssn, cg_iters)

                dir_deriv = float((r_theta * d_theta).sum().item() + (r_Xi * d_Xi).sum().item())
                if dir_deriv >= 0.0:
                    d_theta, d_Xi = -r_theta, -r_Xi

                step = _exact_linesearch_1d(
                    theta, Xi, d_theta, d_Xi, y, theta_k, Xi_k,
                    aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                    sigma, sigma_K, cfg, inv_tt=inv_tt, inv_tx=inv_tx,
                )
                if step <= 1e-12:
                    break
                theta = theta + step * d_theta
                Xi = Xi + step * d_Xi
                if step < 0.25:
                    delta_lm = min(2.0, max(1e-3, delta_lm * 4.0))
                elif step >= 0.9:
                    delta_lm = 0.0 if delta_lm < 1e-6 else delta_lm * 0.2

            if aset.size > 0:
                g_e = theta[aset.edge_j] - theta[aset.edge_i] + (Xi[aset.edge_j] * d_e).sum(dim=1)
                aset.lam = torch.clamp_min(lam_k + sigma * g_e, 0.0)
            if cfg.cone != "unconstrained":
                U = Xi + mu_k / sigma_K
                mu = sigma_K * (
                    U - project_cone(U, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask)
                )

            kkt_act = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            cur_act_err = max(kkt_act["kkt_active"], kkt_act["max_viol_active"])
            cur_kkt_est = cur_act_err
            if cur_act_err <= sub_tol:
                break
            cur_p = max(kkt_act["rel_primal_active"], kkt_act["max_viol_active"], kkt_act["cone_feas"])
            cur_d = max(kkt_act["rel_dual_theta"], kkt_act["rel_dual_xi"])
            ssn_ok = g_norm <= max(sub_tol * denom, 1e-4 * denom)
            should_grow = (
                ssn_ok
                and cur_p > sub_tol
                and (
                    (alm_it == 1 and cur_p > 10.0 * sub_tol and cur_d <= 0.25 * cur_p)
                    or (alm_it >= 2 and cur_p > 0.72 * prev_primal_act and cur_d <= max(5.0 * cur_p, 1e-2))
                )
            )
            if should_grow:
                sigma = min(cfg.sigma_max, sigma * cfg.sigma_growth)
                sigma_K = min(cfg.sigma_max, sigma_K * cfg.sigma_growth)
            prev_primal_act = cur_p

        if cfg.use_pruning and aset.size > max(12 * n, 2 * n * d):
            g_e = theta[aset.edge_j] - theta[aset.edge_i] + (Xi[aset.edge_j] * d_e).sum(dim=1)
            d_res_cur = max(kkt_act["rel_dual_theta"], kkt_act["rel_dual_xi"])
            aset.prune_inactive(
                g_e, eps_prune=cfg.prune_eps, min_age=cfg.prune_min_age,
                dual_res=d_res_cur, dual_res_gate=cfg.prune_dual_gate,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_total = time.perf_counter() - t_start
    final_kkt = verify_global_kkt_fp64(
        X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
        rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
        monotone_mask=cfg.monotone_mask,
        check_global_n2=True, block_size=cfg.pricing_block,
    )
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    return {
        "kkt": final_kkt,
        "wall_time_s": t_total,
        "t_pricing_s": t_pricing_total,
        "t_phase1_s": t_phase1_total,
        "t_pcg_s": t_pcg_total,
        "peak_vram_gb": peak_vram_gb,
        "cp_rounds": cp_rounds,
        "total_phase1_iters": total_phase1_iters,
        "total_alm_iters": total_alm_iters,
        "total_ssn_iters": total_ssn_iters,
        "total_pcg_iters": total_pcg_iters,
        "mean_pcg_per_ssn": total_pcg_iters / max(1, total_ssn_iters),
        "max_pcg_per_ssn": max_pcg_per_ssn,
        "final_active_edges": aset.size,
        "timed_out": timed_out,
    }


# ---------------------------------------------------------------------------
# Veto-1a: Tiled FP64 DGEMM Pricing + GPU Restarted PDHG (cuPDQPx-style)
# ---------------------------------------------------------------------------

def _estimate_operator_norm(
    n: int,
    d: int,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    d_e: torch.Tensor,
    col_scale_th: torch.Tensor,
    col_scale_xi: torch.Tensor,
    row_scale: torch.Tensor,
    n_iters: int = 12,
) -> float:
    """Power iteration for || D_r [A, B] D_c ||_2 on GPU."""
    m = edge_i.numel()
    if m == 0:
        return 1.0
    device = edge_i.device
    v = torch.ones(m, dtype=torch.float64, device=device)
    v /= torch.linalg.vector_norm(v)
    norm_est = 1.0
    for _ in range(n_iters):
        rv = row_scale * v
        at_v = torch.zeros(n, dtype=torch.float64, device=device)
        at_v.index_add_(0, edge_j, rv)
        at_v.index_add_(0, edge_i, -rv)
        at_v.mul_(col_scale_th)

        bt_v = torch.zeros((n, d), dtype=torch.float64, device=device)
        bt_v.index_add_(0, edge_j, rv.unsqueeze(1) * d_e)
        bt_v.mul_(col_scale_xi)

        u_th = col_scale_th * at_v
        u_xi = col_scale_xi * bt_v
        w = row_scale * ((u_th[edge_j] - u_th[edge_i]) + (u_xi[edge_j] * d_e).sum(dim=1))
        norm_est = float(torch.linalg.vector_norm(w).item())
        if norm_est <= 1e-30:
            return 1.0
        v = w / norm_est
    return math.sqrt(norm_est) * 1.05


@torch.no_grad()
def solve_veto1a_pdhg_gpu(
    X: torch.Tensor,
    y: torch.Tensor,
    cfg: Optional[SchurCNLSConfig] = None,
    max_pdhg_iters_per_round: int = 20000,
    time_limit_s: float = 180.0,
) -> Dict:
    """Veto-1a: Tiled FP64 DGEMM Pricing + GPU Adaptive Restarted PDHG (cuPDQPx-style).

    Implements Pock-Chambolle diagonal equilibration + exact closed-form QP primal prox
    + Chambolle-Pock extrapolation + adaptive primal-dual weight balancing + ergodic restarts
    (Applegate et al. / cuPDLPx / cuPDQPx) in pure FP64.
    """
    enforce_fp64_guard()
    if cfg is None:
        cfg = SchurCNLSConfig()
    n, d = X.shape
    device = X.device
    norm_y = float(torch.linalg.vector_norm(y).item())
    denom = 1.0 + norm_y

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    V_lin = torch.cat([torch.ones((n, 1), dtype=torch.float64, device=device), X], dim=1)
    coef = torch.linalg.lstsq(V_lin, y).solution
    theta = (V_lin @ coef).clone()
    Xi = project_cone(
        coef[1:].unsqueeze(0).expand(n, d).clone(),
        cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
    ).clone()

    aset = ActiveSet(n, device)
    tp0 = time.perf_counter()
    if cfg.init_knn > 0:
        ei0, ej0 = _initial_knn_edges(X, k=cfg.init_knn, block=cfg.pricing_block)
        aset.add_edges(ei0, ej0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_pricing_total = time.perf_counter() - tp0

    total_pdhg_iters = 0
    cp_rounds = 0
    timed_out = False
    omega = 1.0  # Primal-dual weight ratio

    for cp_round in range(1, cfg.max_cp_rounds + 1):
        if time.perf_counter() - t_start > time_limit_s:
            timed_out = True
            break
        cp_rounds = cp_round

        if cp_round > 1 or aset.size == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tp0 = time.perf_counter()
            max_viol_g, ci, cj, sum_sq_g = price_cuts_dgemm_fp64(
                X, theta, Xi,
                top_k_per_i=cfg.top_k_per_i, top_k_per_j=cfg.top_k_per_j,
                viol_tol=min(cfg.tol * 0.5, 5e-7),
                block_i=cfg.pricing_block, block_j=cfg.pricing_block,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_pricing_total += time.perf_counter() - tp0
            rel_p_global = math.sqrt(sum_sq_g) / denom

            kkt_check = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            if kkt_check["kkt_active"] <= cfg.tol and max_viol_g <= cfg.tol and rel_p_global <= cfg.tol:
                break
            added = aset.add_edges(ci, cj)
            sub_tol = max(cfg.tol * 0.5, min(2e-3, max_viol_g * 0.08)) if added > 0 else cfg.tol * 0.5
        else:
            sub_tol = 1e-3

        m = aset.size
        if m == 0:
            continue
        ei, ej = aset.edge_i, aset.edge_j
        d_e = X[ei] - X[ej]  # (m, d)

        # Pock-Chambolle diagonal preconditioner for [A, B]:
        # tau_i = 1 / (sum_e |K_{e,i}|), sigma_e = 1 / (sum_i |K_{e,i}|)
        abs_de = d_e.abs()
        row_l1 = 2.0 + abs_de.sum(dim=1)  # (m,)
        col_th_l1 = torch.zeros(n, dtype=torch.float64, device=device)
        ones = torch.ones(m, dtype=torch.float64, device=device)
        col_th_l1.index_add_(0, ej, ones)
        col_th_l1.index_add_(0, ei, ones)
        col_th_l1.clamp_min_(1.0)

        col_xi_l1 = torch.zeros((n, d), dtype=torch.float64, device=device)
        col_xi_l1.index_add_(0, ej, abs_de)
        col_xi_l1.clamp_min_(1.0)

        # Scaled diagonal step sizes (Pock-Chambolle guarantees tau * sigma * ||K||^2 <= 1)
        tau_th_base = 0.99 / col_th_l1  # (n,)
        tau_xi_base = 0.99 / col_xi_l1  # (n, d)
        sig_base = 0.99 / row_l1        # (m,)

        lam = aset.lam.clone()
        th_bar = theta.clone()
        xi_bar = Xi.clone()
        lam_bar = lam.clone()
        avg_cnt = 0
        best_kkt_restart = float("inf")

        check_every = 200
        for it in range(1, max_pdhg_iters_per_round + 1):
            total_pdhg_iters += 1
            tau_th = tau_th_base / omega
            tau_xi = tau_xi_base / omega
            sig_e = sig_base * omega

            # Primal step: theta^+ = argmin 0.5||th-y||^2 + <A^T lam, th> + 0.5/tau_th ||th - theta||^2
            AT_lam = torch.zeros(n, dtype=torch.float64, device=device)
            AT_lam.index_add_(0, ej, lam)
            AT_lam.index_add_(0, ei, -lam)
            th_next = (theta - tau_th * AT_lam + tau_th * y) / (1.0 + tau_th)

            BT_lam = torch.zeros((n, d), dtype=torch.float64, device=device)
            BT_lam.index_add_(0, ej, lam.unsqueeze(1) * d_e)
            if cfg.cone == "unconstrained":
                xi_next = (Xi - tau_xi * BT_lam) / (1.0 + cfg.rho * tau_xi)
            else:
                # For general cone K, use scalar/isotropic step on Xi for exact Euclidean prox
                # Wait: for monotone cone R_+^d, diagonal scaling preserves R_+^d!
                if cfg.cone == "monotone":
                    cand = (Xi - tau_xi * BT_lam) / (1.0 + cfg.rho * tau_xi)
                    xi_next = project_cone(cand, cone="monotone", monotone_mask=cfg.monotone_mask)
                else:
                    # Lipschitz ball requires isotropic step per row j
                    tau_xi_iso = tau_xi.min(dim=1, keepdim=True).values
                    xi_next = project_cone(
                        (Xi - tau_xi_iso * BT_lam) / (1.0 + cfg.rho * tau_xi_iso),
                        cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                    )

            # Extrapolation
            th_ext = 2.0 * th_next - theta
            xi_ext = 2.0 * xi_next - Xi

            # Dual step: lam^+ = max(0, lam + sig * (A th_ext + B xi_ext))
            g_ext = (th_ext[ej] - th_ext[ei]) + (xi_ext[ej] * d_e).sum(dim=1)
            lam_next = torch.clamp_min(lam + sig_e * g_ext, 0.0)

            theta, Xi, lam = th_next, xi_next, lam_next

            # Running ergodic average
            avg_cnt += 1
            w_avg = 1.0 / avg_cnt
            th_bar.lerp_(theta, w_avg)
            xi_bar.lerp_(Xi, w_avg)
            lam_bar.lerp_(lam, w_avg)

            if it % check_every == 0:
                if time.perf_counter() - t_start > time_limit_s:
                    timed_out = True
                    break
                kkt_cur = verify_global_kkt_fp64(
                    X, y, theta, Xi, ei, ej, lam,
                    rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                    monotone_mask=cfg.monotone_mask, check_global_n2=False,
                )
                kkt_avg = verify_global_kkt_fp64(
                    X, y, th_bar, xi_bar, ei, ej, lam_bar,
                    rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                    monotone_mask=cfg.monotone_mask, check_global_n2=False,
                )
                err_cur = max(kkt_cur["kkt_active"], kkt_cur["max_viol_active"])
                err_avg = max(kkt_avg["kkt_active"], kkt_avg["max_viol_active"])
                use_avg = err_avg < err_cur
                best_kkt = kkt_avg if use_avg else kkt_cur
                best_err = err_avg if use_avg else err_cur

                if best_err <= sub_tol:
                    if use_avg:
                        theta, Xi, lam = th_bar.clone(), xi_bar.clone(), lam_bar.clone()
                    break

                # Adaptive restart + primal-dual weight balancing (PDLP/cuPDQPx rule)
                if best_err <= 0.5 * best_kkt_restart or avg_cnt >= 1000:
                    if use_avg:
                        theta, Xi, lam = th_bar.clone(), xi_bar.clone(), lam_bar.clone()
                    else:
                        th_bar, xi_bar, lam_bar = theta.clone(), Xi.clone(), lam.clone()
                    avg_cnt = 0
                    best_kkt_restart = best_err

                    p_res = max(best_kkt["rel_primal_active"], 1e-12)
                    d_res = max(best_kkt["rel_dual_theta"], best_kkt["rel_dual_xi"], 1e-12)
                    ratio = math.sqrt(p_res / d_res)
                    omega = max(1e-3, min(1e3, omega * (ratio ** 0.35)))

        aset.lam = lam
        if cfg.use_pruning and aset.size > max(12 * n, 2 * n * d):
            g_e = theta[ej] - theta[ei] + (Xi[ej] * d_e).sum(dim=1)
            kkt_end = verify_global_kkt_fp64(
                X, y, theta, Xi, ei, ej, lam,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            d_res_cur = max(kkt_end["rel_dual_theta"], kkt_end["rel_dual_xi"])
            aset.prune_inactive(
                g_e, eps_prune=cfg.prune_eps, min_age=cfg.prune_min_age,
                dual_res=d_res_cur, dual_res_gate=cfg.prune_dual_gate,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_total = time.perf_counter() - t_start
    final_kkt = verify_global_kkt_fp64(
        X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
        rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
        monotone_mask=cfg.monotone_mask,
        check_global_n2=True, block_size=cfg.pricing_block,
    )
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    return {
        "kkt": final_kkt,
        "wall_time_s": t_total,
        "t_pricing_s": t_pricing_total,
        "peak_vram_gb": peak_vram_gb,
        "cp_rounds": cp_rounds,
        "total_pdhg_iters": total_pdhg_iters,
        "final_active_edges": aset.size,
        "timed_out": timed_out,
    }


# ---------------------------------------------------------------------------
# Veto-1a (External SOTA): Official CUDA PDHCG-CQP (Lhongpei/PDHCG)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_veto1a_pdhcg_gpu(
    X: torch.Tensor,
    y: torch.Tensor,
    cfg: Optional[SchurCNLSConfig] = None,
    time_limit_s: float = 180.0,
) -> Dict:
    """Veto-1a (P1-4): Official CUDA PDHCG-CQP (`pdhcg`) + identical tiled FP64 pricing.

    Supports unconstrained, monotone, and partial_monotone cones natively via variable
    bounds, with primal+dual warm-start across cutting-plane rounds and exact global
    1e-6 FP64 KKT verification.
    """
    import numpy as np
    import scipy.sparse as sp
    import pdhcg

    enforce_fp64_guard()
    if cfg is None:
        cfg = SchurCNLSConfig()
    if cfg.cone == "lipschitz":
        raise NotImplementedError("PDHCG-CQP wrapper currently covers unconstrained/monotone/partial_monotone.")

    n, d = X.shape
    device = X.device
    norm_y = float(torch.linalg.vector_norm(y).item())
    denom = 1.0 + norm_y
    use_triton_price = HAS_TRITON and device.type == "cuda" and d <= 32
    if use_triton_price:
        _w_n = min(n, 128)
        price_cuts_triton_fp64(
            X[:_w_n], y[:_w_n], torch.zeros((_w_n, d), dtype=torch.float64, device=device),
            viol_tol=1e30, top_k=2, symmetric_j=True,
        )
        torch.cuda.synchronize(device)

    X_np = X.detach().cpu().numpy().astype(np.float64)
    y_np = y.detach().cpu().numpy().astype(np.float64)
    nvars = n * (d + 1)
    q_diag = np.empty(nvars, dtype=np.float64)
    q_diag[:n] = 1.0
    q_diag[n:] = float(cfg.rho)
    Q_sp = sp.diags(q_diag, format="csc")
    c_vec = np.zeros(nvars, dtype=np.float64)
    c_vec[:n] = -y_np
    c0 = 0.5 * float(np.dot(y_np, y_np))

    lb = np.full(nvars, -np.inf, dtype=np.float64)
    ub = np.full(nvars, np.inf, dtype=np.float64)
    if cfg.cone == "monotone":
        if cfg.monotone_mask is None:
            lb[n:] = 0.0
        else:
            mm = cfg.monotone_mask.detach().cpu().numpy().astype(bool)
            for k in range(d):
                if mm[k]:
                    lb[n + k :: d] = 0.0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    V_lin = torch.cat([torch.ones((n, 1), dtype=torch.float64, device=device), X], dim=1)
    coef = torch.linalg.lstsq(V_lin, y).solution
    theta = (V_lin @ coef).clone()
    Xi = project_cone(
        coef[1:].unsqueeze(0).expand(n, d).clone(),
        cone=cfg.cone, lipschitz_L=cfg.lipschitz_L, monotone_mask=cfg.monotone_mask,
    ).clone()

    aset = ActiveSet(n, device)
    tp0 = time.perf_counter()
    if cfg.init_knn > 0:
        ei0, ej0 = _initial_knn_edges(X, k=cfg.init_knn, block=cfg.pricing_block)
        aset.add_edges(ei0, ej0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_pricing_total = time.perf_counter() - tp0
    t_pdhcg_solve = 0.0
    total_pdhcg_iters = 0
    cp_rounds = 0
    timed_out = False
    dual_sign: Optional[float] = None
    last_pi_raw: Optional[np.ndarray] = None

    for cp_round in range(1, cfg.max_cp_rounds + 1):
        rem = time_limit_s - (time.perf_counter() - t_start)
        if rem <= 0.0:
            timed_out = True
            break
        cp_rounds = cp_round

        if cp_round > 1 or aset.size == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tp0 = time.perf_counter()
            if use_triton_price:
                max_viol_g, ci, cj, sum_sq_g = price_cuts_triton_fp64(
                    X, theta, Xi, viol_tol=min(cfg.tol * 0.5, 5e-7), top_k=2,
                )
            else:
                max_viol_g, ci, cj, sum_sq_g = price_cuts_dgemm_fp64(
                    X, theta, Xi,
                    top_k_per_i=cfg.top_k_per_i, top_k_per_j=cfg.top_k_per_j,
                    viol_tol=min(cfg.tol * 0.5, 5e-7),
                    block_i=cfg.pricing_block, block_j=cfg.pricing_block,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_pricing_total += time.perf_counter() - tp0
            rel_p_global = math.sqrt(sum_sq_g) / denom

            kkt_check = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
                monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            if kkt_check["kkt_active"] <= cfg.tol and max_viol_g <= cfg.tol and rel_p_global <= cfg.tol:
                break
            added = aset.add_edges(ci, cj)
            sub_tol = max(cfg.tol * 0.25, min(1e-3, max_viol_g * 0.05)) if added > 0 else cfg.tol * 0.25
        else:
            sub_tol = 1e-3

        m = aset.size
        if m == 0:
            continue
        ei_np = aset.edge_i.detach().cpu().numpy()
        ej_np = aset.edge_j.detach().cpu().numpy()
        diff_np = X_np[ei_np] - X_np[ej_np]  # (m, d)

        # Build sparse constraint matrix A z <= 0 in vectorized CSR/CSC
        row_idx = np.empty(m * (d + 2), dtype=np.int32)
        col_idx = np.empty(m * (d + 2), dtype=np.int32)
        val_arr = np.empty(m * (d + 2), dtype=np.float64)
        er = np.arange(m, dtype=np.int32)
        row_idx[0:m] = er
        col_idx[0:m] = ej_np
        val_arr[0:m] = 1.0
        row_idx[m : 2 * m] = er
        col_idx[m : 2 * m] = ei_np
        val_arr[m : 2 * m] = -1.0
        base_xi = (n + ej_np * d).astype(np.int32)
        for k in range(d):
            s0 = (2 + k) * m
            row_idx[s0 : s0 + m] = er
            col_idx[s0 : s0 + m] = base_xi + k
            val_arr[s0 : s0 + m] = diff_np[:, k]
        A_sp = sp.csc_matrix((val_arr, (row_idx, col_idx)), shape=(m, nvars))

        clb = np.full(m, -np.inf, dtype=np.float64)
        cub = np.zeros(m, dtype=np.float64)

        model = pdhcg.Model(
            objective_vector=c_vec,
            constraint_matrix=A_sp,
            constraint_lower_bound=clb,
            constraint_upper_bound=cub,
            objective_matrix=Q_sp,
            variable_lower_bound=lb,
            variable_upper_bound=ub,
            objective_constant=c0,
        )
        model.Params["LogLevel"] = 0
        model.Params["OptimalityTol"] = float(sub_tol)
        model.Params["FeasibilityTol"] = float(sub_tol)
        model.Params["TimeLimit"] = max(1.0, float(rem))

        # Primal + dual warm-start across cutting-plane rounds
        z_ws = np.concatenate([theta.detach().cpu().numpy(), Xi.detach().cpu().numpy().ravel()])
        if dual_sign is not None:
            pi_ws = (dual_sign * aset.lam.detach().cpu().numpy()).astype(np.float64)
        else:
            pi_ws = None
        model.setWarmStart(primal=z_ws, dual=pi_ws)

        ts0 = time.perf_counter()
        model.optimize(device="cuda")
        t_pdhcg_solve += time.perf_counter() - ts0
        total_pdhcg_iters += int(model.IterCount or 0)

        x_sol = model.X
        pi_sol = model.Pi
        if x_sol is None or pi_sol is None:
            timed_out = True
            break

        theta = torch.from_numpy(np.ascontiguousarray(x_sol[:n], dtype=np.float64)).to(device)
        Xi = torch.from_numpy(np.ascontiguousarray(x_sol[n:].reshape(n, d), dtype=np.float64)).to(device)
        pi_t = torch.from_numpy(np.ascontiguousarray(pi_sol, dtype=np.float64)).to(device)

        # Auto-detect PDHCG dual sign convention once on first solve (100% foolproof)
        if dual_sign is None:
            lam_pos = torch.clamp_min(pi_t, 0.0)
            lam_neg = torch.clamp_min(-pi_t, 0.0)
            k_pos = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, lam_pos,
                rho=cfg.rho, cone=cfg.cone, monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )["rel_dual_theta"]
            k_neg = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, lam_neg,
                rho=cfg.rho, cone=cfg.cone, monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )["rel_dual_theta"]
            dual_sign = 1.0 if k_pos <= k_neg else -1.0
        aset.lam = torch.clamp_min(dual_sign * pi_t, 0.0)

        if cfg.use_pruning and aset.size > max(12 * n, 2 * n * d):
            d_e = X[aset.edge_i] - X[aset.edge_j]
            g_e = theta[aset.edge_j] - theta[aset.edge_i] + (Xi[aset.edge_j] * d_e).sum(dim=1)
            kkt_end = verify_global_kkt_fp64(
                X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg.rho, cone=cfg.cone, monotone_mask=cfg.monotone_mask, check_global_n2=False,
            )
            d_res_cur = max(kkt_end["rel_dual_theta"], kkt_end["rel_dual_xi"])
            aset.prune_inactive(
                g_e, eps_prune=cfg.prune_eps, min_age=cfg.prune_min_age,
                dual_res=d_res_cur, dual_res_gate=cfg.prune_dual_gate,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_total = time.perf_counter() - t_start
    final_kkt = verify_global_kkt_fp64(
        X, y, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
        rho=cfg.rho, cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
        monotone_mask=cfg.monotone_mask,
        check_global_n2=True, block_size=cfg.pricing_block,
    )
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    return {
        "kkt": final_kkt,
        "wall_time_s": t_total,
        "t_pricing_s": t_pricing_total,
        "t_pdhcg_solve_s": t_pdhcg_solve,
        "peak_vram_gb": peak_vram_gb,
        "cp_rounds": cp_rounds,
        "total_pdhg_iters": total_pdhcg_iters,
        "final_active_edges": aset.size,
        "timed_out": timed_out,
    }
