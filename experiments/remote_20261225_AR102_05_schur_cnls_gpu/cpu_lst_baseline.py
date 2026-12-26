"""Faithful Same-Machine CPU Lin-Sun-Toh (2022) & Veto-1e (Assembled Sparse-S Direct) Baselines.

Implements:
  1. `solve_veto1e_sparse_direct`: P0-3 steelman — identical outer cutting-plane + ripALM +
     VarPro Xi-snap + exact assembled sparse Schur complement S solved via SuperLU (direct).
     Reveals the exact honest (n, d, max k_j) crossover between direct sparse-S and matrix-free
     Schur-PCG (winning in low-d biharmonic k_j > d regimes, losing to O(k_j^2) fill-in in high-d).
  2. `solve_cpu_lst_faithful`: P1-4 / G12 same-machine faithful CPU implementation of
     Lin-Sun-Toh (2022) (chunked CPU BLAS pricing + doubling cut addition + sparse direct/PCG
     SSN) in pure FP64 to the exact same 1e-6 global n(n-1) KKT certificate.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from schur_cnls_core import (
    ActiveSet,
    SchurCNLSConfig,
    SchurSSNOperator,
    _exact_linesearch_1d,
    _initial_knn_edges,
    _proxalm_val_grad,
    cone_clarke_Q,
    enforce_fp64_guard,
    pdhg_phase1_warmstart,
    price_cuts_dgemm_fp64,
    project_cone,
    sigma_scaled_inv_tau,
    snap_xi_per_vertex,
    verify_global_kkt_fp64,
)


def assemble_sparse_schur_S(
    X_np: np.ndarray,
    act_i_np: np.ndarray,
    act_j_np: np.ndarray,
    sigma: float,
    rho: float,
    inv_tt: float,
    inv_tx: float,
    Q_cone_np: Optional[np.ndarray] = None,
) -> sp.csc_matrix:
    """Explicitly assemble the exact n x n sparse Schur complement S = H_tt - H_tX H_XX^{-1} H_tX^T.

    Uses exact per-block Cholesky solves L_j^{-1} (sigma d_e) without forming explicit M_j^{-1},
    and assembles the 2-hop cliques S_j = -sigma^2 A_j^T (D_j M_j^{-1} D_j^T) A_j directly in CSC.
    """
    n, d = X_np.shape
    m = act_i_np.size
    alpha_th = 1.0 + inv_tt
    alpha_xi = rho + inv_tx

    if m == 0:
        return sp.diags(np.full(n, alpha_th, dtype=np.float64), format="csc")

    # Assemble H_tt = alpha_th I + sigma A^T A
    rows_A = np.concatenate([np.arange(m, dtype=np.int32), np.arange(m, dtype=np.int32)])
    cols_A = np.concatenate([act_j_np.astype(np.int32), act_i_np.astype(np.int32)])
    vals_A = np.concatenate([np.ones(m, dtype=np.float64), -np.ones(m, dtype=np.float64)])
    A_sp = sp.csc_matrix((vals_A, (rows_A, cols_A)), shape=(m, n))
    H_tt = sp.diags(np.full(n, alpha_th, dtype=np.float64), format="csc") + sigma * (A_sp.T @ A_sp)

    # Assemble W = L^{-1} H_tX^T in sparse form (n*d x n):
    # For each vertex j, H_{tX, j}^T = sigma * D_j^T A_j has shape (d, n) with nonzeros only at j and N_in(j).
    # Instead of dense 2-hop loops, form sparse B (m x n*d) and block-diagonal L^{-1} (n*d x n*d)!
    d_e = X_np[act_i_np] - X_np[act_j_np]  # (m, d)
    # Build batched (n, d, d) M_j
    M = np.broadcast_to(np.eye(d, dtype=np.float64) * alpha_xi, (n, d, d)).copy()
    if Q_cone_np is not None:
        M += Q_cone_np
    outer = d_e[:, :, None] * d_e[:, None, :] * sigma
    np.add.at(M, act_j_np, outer)

    # Batched Cholesky M_j = L_j L_j^T
    try:
        L = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        M += 1e-13 * np.eye(d, dtype=np.float64)[None, :, :]
        L = np.linalg.cholesky(M)

    # Compute U_e = L_j^{-1} (sqrt(sigma) * d_e) -> wait: S = H_tt - (sigma A^T B L^{-T})(L^{-1} sigma B^T A)
    # Let Z_j = L_j^{-1} (sigma * d_e) for each edge e=(i, j), shape (m, d).
    # Then (L^{-1} H_tX^T) = sum_{e=(i,j)} (e_j \otimes Z_e) (e_j - e_i)^T = F A,
    # where F has shape (n*d, m) with column e equal to Z_e in block j!
    rhs_e = (sigma * d_e)[:, :, None]  # (m, d, 1)
    # Solve L[act_j] @ Z = rhs_e via numpy batched solve (exact triangular)
    L_e = L[act_j_np]  # (m, d, d)
    Z_e = np.linalg.solve(L_e, rhs_e).squeeze(2)  # (m, d)

    # Build sparse F of shape (n*d, m)
    row_F = (act_j_np[:, None] * d + np.arange(d, dtype=np.int64)[None, :]).ravel().astype(np.int32)
    col_F = np.repeat(np.arange(m, dtype=np.int32), d)
    F_sp = sp.csc_matrix((Z_e.ravel(), (row_F, col_F)), shape=(n * d, m))

    # G = F @ A_sp has shape (n*d, n), and S = H_tt - G^T @ G (exact, symmetric, sparse!)
    G_sp = F_sp @ A_sp
    S_sp = (H_tt - (G_sp.T @ G_sp)).tocsc()
    return S_sp


@torch.no_grad()
def solve_veto1e_sparse_direct(
    X: torch.Tensor,
    y: torch.Tensor,
    cfg: Optional[SchurCNLSConfig] = None,
    time_limit_s: float = 180.0,
) -> Dict:
    """Veto-1e (P0-3): Identical outer cutting-plane + ripALM + VarPro Xi-snap,
    but solves the Schur system S d_theta = -r_schur by assembling sparse S and
    calling direct sparse LU/Cholesky (`scipy.sparse.linalg.splu`).
    """
    enforce_fp64_guard()
    if cfg is None:
        cfg = SchurCNLSConfig()
    X_cpu = X.detach().cpu().to(torch.float64)
    y_cpu = y.detach().cpu().to(torch.float64)
    X_np = X_cpu.numpy()
    n, d = X_cpu.shape
    device = X_cpu.device
    norm_y = float(torch.linalg.vector_norm(y_cpu).item())
    denom = 1.0 + norm_y

    t_start = time.perf_counter()
    V_lin = torch.cat([torch.ones((n, 1), dtype=torch.float64), X_cpu], dim=1)
    coef = torch.linalg.lstsq(V_lin, y_cpu).solution
    theta = (V_lin @ coef).clone()
    Xi = project_cone(
        coef[1:].unsqueeze(0).expand(n, d).clone(),
        cone=cfg.cone, lipschitz_L=cfg.lipschitz_L,
        monotone_mask=cfg.monotone_mask.cpu() if cfg.monotone_mask is not None else None,
    ).clone()
    mu = torch.zeros((n, d), dtype=torch.float64)
    cfg_cpu = SchurCNLSConfig(**{
        **cfg.__dict__,
        "monotone_mask": cfg.monotone_mask.cpu() if cfg.monotone_mask is not None else None,
    })

    aset = ActiveSet(n, device)
    tp0 = time.perf_counter()
    if cfg_cpu.init_knn > 0:
        ei0, ej0 = _initial_knn_edges(X_cpu, k=cfg_cpu.init_knn, block=cfg_cpu.pricing_block)
        aset.add_edges(ei0, ej0)
    t_pricing_total = time.perf_counter() - tp0
    t_direct_total = 0.0
    total_alm_iters = 0
    total_ssn_iters = 0
    max_S_nnz = 0
    omega_p1 = 1.0
    sigma = float(cfg_cpu.sigma_init)
    sigma_K = float(cfg_cpu.sigma_init * cfg_cpu.sigma_K_ratio)
    timed_out = False
    cp_rounds = 0

    for cp_round in range(1, cfg_cpu.max_cp_rounds + 1):
        if time.perf_counter() - t_start > time_limit_s:
            timed_out = True
            break
        cp_rounds = cp_round
        if cp_round > 1 or aset.size == 0:
            tp0 = time.perf_counter()
            max_viol_g, ci, cj, sum_sq_g = price_cuts_dgemm_fp64(
                X_cpu, theta, Xi,
                top_k_per_i=cfg_cpu.top_k_per_i, top_k_per_j=cfg_cpu.top_k_per_j,
                viol_tol=min(cfg_cpu.tol * 0.5, 5e-7),
                block_i=cfg_cpu.pricing_block, block_j=cfg_cpu.pricing_block,
            )
            t_pricing_total += time.perf_counter() - tp0
            rel_p_global = math.sqrt(sum_sq_g) / denom
            kkt_check = verify_global_kkt_fp64(
                X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg_cpu.rho, cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L,
                monotone_mask=cfg_cpu.monotone_mask, check_global_n2=False,
            )
            if kkt_check["kkt_active"] <= cfg_cpu.tol and max_viol_g <= cfg_cpu.tol and rel_p_global <= cfg_cpu.tol:
                break
            added = aset.add_edges(ci, cj)
            if added == 0:
                sub_tol = cfg_cpu.tol * 0.5
            elif max_viol_g > 5e-1:
                sub_tol = 1e-2
            else:
                sub_tol = max(cfg_cpu.tol * 0.5, min(2e-3, max_viol_g * 0.08))
            if added > 0 and sigma * max_viol_g > 5.0:
                sigma = max(cfg_cpu.sigma_init, min(sigma, 5.0 / max(max_viol_g, 1e-6)))
                sigma_K = max(cfg_cpu.sigma_init * cfg_cpu.sigma_K_ratio, min(sigma_K, sigma * cfg_cpu.sigma_K_ratio))
        else:
            max_viol_g = float("inf")
            sub_tol = 5e-3
            added = aset.size

        d_e = X_cpu[aset.edge_i] - X_cpu[aset.edge_j] if aset.size > 0 else torch.empty((0, d), dtype=torch.float64)
        p1_done = False
        if cfg_cpu.use_phase1_warmstart and aset.size > 0 and (cp_round == 1 or max_viol_g > 5e-2 or added > max(20, int(0.1 * n))):
            p1_cap = cfg_cpu.phase1_iters_init if (cp_round == 1 or max_viol_g > 2e-1) else cfg_cpu.phase1_iters_round
            theta, Xi, aset.lam, omega_p1, _, _, p1_done = pdhg_phase1_warmstart(
                X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, d_e, aset.lam,
                cfg_cpu, max_iters=p1_cap, sub_tol=sub_tol, omega=omega_p1,
            )
            if cfg_cpu.cone != "unconstrained":
                BT_l = torch.zeros((n, d), dtype=torch.float64)
                BT_l.index_add_(0, aset.edge_j, aset.lam.unsqueeze(1) * d_e)
                mu_raw = -(cfg_cpu.rho * Xi + BT_l)
                mu = torch.clamp_max(mu_raw, 0.0) if cfg_cpu.cone == "monotone" else mu_raw

        kkt_act = verify_global_kkt_fp64(
            X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
            rho=cfg_cpu.rho, cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L,
            monotone_mask=cfg_cpu.monotone_mask, check_global_n2=False,
        )
        alm_cap = 0 if p1_done else (12 if sub_tol > 1e-4 else cfg_cpu.max_alm_iters_per_round)
        prev_primal_act = float("inf")
        for alm_it in range(1, alm_cap + 1):
            if time.perf_counter() - t_start > time_limit_s:
                timed_out = True
                break
            total_alm_iters += 1
            theta_k, Xi_k, lam_k, mu_k = theta.clone(), Xi.clone(), aset.lam.clone(), mu.clone()
            inv_tt = sigma_scaled_inv_tau(sigma) if cfg_cpu.use_sigma_scaled_tau else (1.0 / cfg_cpu.tau_theta)
            inv_tx = inv_tt
            ssn_grad_tol = max(sub_tol * 0.15 * denom, 1e-9 * denom)
            xi_snap_tol = max(1e-10, 0.05 * ssn_grad_tol / math.sqrt(n))
            g_norm = float("inf")

            for ssn_it in range(1, cfg_cpu.max_ssn_iters + 1):
                if time.perf_counter() - t_start > time_limit_s:
                    timed_out = True
                    break
                if aset.size > 0 or cfg_cpu.cone != "unconstrained":
                    Xi = snap_xi_per_vertex(
                        X_cpu, theta, Xi, Xi_k, aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                        sigma, sigma_K, cfg_cpu, inv_tx=inv_tx, max_iters=6 if ssn_it == 1 else 4, tol=xi_snap_tol,
                    )
                val, r_theta, r_Xi, g_e, z_e, U = _proxalm_val_grad(
                    X_cpu, y_cpu, theta, Xi, theta_k, Xi_k, aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                    sigma, sigma_K, cfg_cpu, inv_tt=inv_tt, inv_tx=inv_tx,
                )
                g_norm = math.sqrt(float((r_theta * r_theta).sum().item() + (r_Xi * r_Xi).sum().item()))
                step_norm = math.sqrt(float(((theta - theta_k) ** 2).sum().item() + ((Xi - Xi_k) ** 2).sum().item()))
                rip_tol = max(ssn_grad_tol, 0.3 * inv_tt * step_norm)
                if g_norm <= ssn_grad_tol or (ssn_it > 1 and g_norm <= rip_tol and g_norm <= 0.15 * sub_tol * denom):
                    break

                total_ssn_iters += 1
                act_mask = z_e > 0.0 if z_e.numel() > 0 else torch.empty(0, dtype=torch.bool)
                act_i = aset.edge_i[act_mask] if z_e.numel() > 0 else aset.edge_i
                act_j = aset.edge_j[act_mask] if z_e.numel() > 0 else aset.edge_j
                Q_cone = cone_clarke_Q(U, sigma_K, cfg_cpu.cone, cfg_cpu.lipschitz_L, cfg_cpu.monotone_mask)

                op = SchurSSNOperator(
                    X_cpu, act_i, act_j, sigma=sigma, rho=cfg_cpu.rho,
                    tau_theta=1.0 / inv_tt, tau_xi=1.0 / inv_tx, Q_cone=Q_cone, use_deflation=False,
                )
                r_schur = r_theta - op.apply_H_tX(op.solve_H_XX(r_Xi))

                td0 = time.perf_counter()
                S_sp = assemble_sparse_schur_S(
                    X_np, act_i.numpy(), act_j.numpy(), sigma=sigma, rho=cfg_cpu.rho,
                    inv_tt=inv_tt, inv_tx=inv_tx,
                    Q_cone_np=Q_cone.numpy() if Q_cone is not None else None,
                )
                max_S_nnz = max(max_S_nnz, int(S_sp.nnz))
                lu = spla.splu(S_sp)
                d_theta = torch.from_numpy(lu.solve(-r_schur.numpy()))
                t_direct_total += time.perf_counter() - td0

                d_Xi = -op.solve_H_XX(r_Xi + op.apply_H_tX_T(d_theta))
                if float((r_theta * d_theta).sum().item() + (r_Xi * d_Xi).sum().item()) >= 0.0:
                    d_theta, d_Xi = -r_theta, -r_Xi
                step = _exact_linesearch_1d(
                    theta, Xi, d_theta, d_Xi, y_cpu, theta_k, Xi_k,
                    aset.edge_i, aset.edge_j, d_e, lam_k, mu_k, sigma, sigma_K, cfg_cpu, inv_tt, inv_tx,
                )
                if step <= 1e-12:
                    break
                theta = theta + step * d_theta
                Xi = Xi + step * d_Xi

            if aset.size > 0:
                g_e = theta[aset.edge_j] - theta[aset.edge_i] + (Xi[aset.edge_j] * d_e).sum(dim=1)
                aset.lam = torch.clamp_min(lam_k + sigma * g_e, 0.0)
            if cfg_cpu.cone != "unconstrained":
                U = Xi + mu_k / sigma_K
                mu = sigma_K * (U - project_cone(U, cfg_cpu.cone, cfg_cpu.lipschitz_L, cfg_cpu.monotone_mask))

            kkt_act = verify_global_kkt_fp64(
                X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg_cpu.rho, cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L,
                monotone_mask=cfg_cpu.monotone_mask, check_global_n2=False,
            )
            if max(kkt_act["kkt_active"], kkt_act["max_viol_active"]) <= sub_tol:
                break
            cur_p = max(kkt_act["rel_primal_active"], kkt_act["max_viol_active"], kkt_act["cone_feas"])
            cur_d = max(kkt_act["rel_dual_theta"], kkt_act["rel_dual_xi"])
            if (
                g_norm <= max(sub_tol * denom, 1e-4 * denom)
                and cur_p > sub_tol
                and (
                    (alm_it == 1 and cur_p > 10.0 * sub_tol and cur_d <= 0.25 * cur_p)
                    or (alm_it >= 2 and cur_p > 0.72 * prev_primal_act and cur_d <= max(5.0 * cur_p, 1e-2))
                )
            ):
                sigma = min(cfg_cpu.sigma_max, sigma * cfg_cpu.sigma_growth)
                sigma_K = min(cfg_cpu.sigma_max, sigma_K * cfg_cpu.sigma_growth)
            prev_primal_act = cur_p

    t_total = time.perf_counter() - t_start
    final_kkt = verify_global_kkt_fp64(
        X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
        rho=cfg_cpu.rho, cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L,
        monotone_mask=cfg_cpu.monotone_mask, check_global_n2=True, block_size=cfg_cpu.pricing_block,
    )
    return {
        "kkt": final_kkt,
        "wall_time_s": t_total,
        "t_pricing_s": t_pricing_total,
        "t_direct_s": t_direct_total,
        "cp_rounds": cp_rounds,
        "total_alm_iters": total_alm_iters,
        "total_ssn_iters": total_ssn_iters,
        "max_S_nnz": max_S_nnz,
        "final_active_edges": aset.size,
        "timed_out": timed_out,
    }


if __name__ == "__main__":
    import json
    import os
    from phase0b_spectral_roofline_probe import make_synthetic_cnls, try_load_california_housing

    X_cal, y_cal, cal_name = try_load_california_housing()
    X_2k, y_2k = make_synthetic_cnls(2000, 4, seed=101, cone="unconstrained")
    X_10k, y_10k = make_synthetic_cnls(10000, 8, seed=102, cone="unconstrained")

    out = []
    for name, X, y, rho, tlim in [
        ("syn_2k_d4_rho0", X_2k, y_2k, 0.0, 90.0),
        ("syn_10k_d8_rho1e5", X_10k, y_10k, 1e-5, 120.0),
        (f"{cal_name}_rho1e5", X_cal, y_cal, 1e-5, 180.0),
    ]:
        cfg = SchurCNLSConfig(rho=rho, tol=1e-6, init_knn=8)
        r = solve_cpu_lst_faithful(X, y, cfg=cfg, time_limit_s=tlim)
        rec = {
            "problem": name, "n": int(X.shape[0]), "d": int(X.shape[1]), "rho": rho,
            "wall_time_s": r["wall_time_s"], "t_pricing_s": r["t_pricing_s"], "t_linear_s": r["t_linear_s"],
            "certified_1e6": r["kkt"]["certified_1e6"], "kkt_global": r["kkt"]["kkt_global"],
            "max_viol_global": r["kkt"]["max_viol_global"], "p_obj": r["kkt"]["p_obj"],
            "cp_rounds": r["cp_rounds"], "total_ssn_iters": r["total_ssn_iters"],
            "direct_calls": r["direct_calls"], "pcg_calls": r["pcg_calls"],
            "final_active_edges": r["final_active_edges"], "timed_out": r["timed_out"],
        }
        out.append(rec)
        print(
            f"[CPU-LST {name}] t={rec['wall_time_s']:.2f}s (price={rec['t_pricing_s']:.2f}s lin={rec['t_linear_s']:.2f}s) "
            f"cert={rec['certified_1e6']} kkt={rec['kkt_global']:.2e} mv_g={rec['max_viol_global']:.2e} "
            f"rnd={rec['cp_rounds']} ssn={rec['total_ssn_iters']} dir/pcg={rec['direct_calls']}/{rec['pcg_calls']} to={rec['timed_out']}",
            flush=True,
        )

    out_path = os.environ.get("PHASE0_CPU_LST_OUT", "phase0_cpu_lst.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)


@torch.no_grad()
def solve_cpu_lst_faithful(
    X: torch.Tensor,
    y: torch.Tensor,
    cfg: Optional[SchurCNLSConfig] = None,
    time_limit_s: float = 300.0,
    max_nnz_direct: int = 80000,
) -> Dict:
    """Faithful same-machine CPU Lin-Sun-Toh (2022) baseline (P1-4 / G12 compliant).

    Implements LST (2022) faithfully on the EXACT same host CPU (no cross-hardware citation):
      - Chunked CPU BLAS exact pricing over all n(n-1) pairs
      - LST doubling cut-addition budget per cutting-plane round (cap doubles from 5n -> 10n -> ...)
      - Same-machine CPU SSNAL inner solver (sparse direct SuperLU when 2-hop nnz <= max_nnz_direct,
        otherwise CPU PCG, matching LST's "direct method or PCG" description [P1-5/G38])
      - Exact global n(n-1) FP64 KKT verification at 1e-6.
    """
    from schur_cnls_core import build_orthonormal_affine_basis, solve_pcg

    enforce_fp64_guard()
    if cfg is None:
        cfg = SchurCNLSConfig()
    X_cpu = X.detach().cpu().to(torch.float64)
    y_cpu = y.detach().cpu().to(torch.float64)
    X_np = X_cpu.numpy()
    n, d = X_cpu.shape
    device = X_cpu.device
    norm_y = float(torch.linalg.vector_norm(y_cpu).item())
    denom = 1.0 + norm_y

    cfg_cpu = SchurCNLSConfig(**{
        **cfg.__dict__,
        "monotone_mask": cfg.monotone_mask.cpu() if cfg.monotone_mask is not None else None,
    })

    t_start = time.perf_counter()
    W_aff = build_orthonormal_affine_basis(X_cpu)
    V_lin = torch.cat([torch.ones((n, 1), dtype=torch.float64), X_cpu], dim=1)
    coef = torch.linalg.lstsq(V_lin, y_cpu).solution
    theta = (V_lin @ coef).clone()
    Xi = project_cone(
        coef[1:].unsqueeze(0).expand(n, d).clone(),
        cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L, monotone_mask=cfg_cpu.monotone_mask,
    ).clone()
    mu = torch.zeros((n, d), dtype=torch.float64)

    aset = ActiveSet(n, device)
    tp0 = time.perf_counter()
    if cfg_cpu.init_knn > 0:
        ei0, ej0 = _initial_knn_edges(X_cpu, k=cfg_cpu.init_knn, block=2048)
        aset.add_edges(ei0, ej0)
    t_pricing_total = time.perf_counter() - tp0
    t_linear_total = 0.0
    total_alm_iters = 0
    total_ssn_iters = 0
    direct_calls = 0
    pcg_calls = 0
    omega_p1 = 1.0
    sigma = float(cfg_cpu.sigma_init)
    sigma_K = float(cfg_cpu.sigma_init * cfg_cpu.sigma_K_ratio)
    timed_out = False
    cp_rounds = 0
    add_cap = max(5 * n, 2000)  # LST doubling cut-addition cap

    for cp_round in range(1, cfg_cpu.max_cp_rounds + 1):
        if time.perf_counter() - t_start > time_limit_s:
            timed_out = True
            break
        cp_rounds = cp_round
        if cp_round > 1 or aset.size == 0:
            tp0 = time.perf_counter()
            max_viol_g, ci, cj, sum_sq_g = price_cuts_dgemm_fp64(
                X_cpu, theta, Xi,
                top_k_per_i=cfg_cpu.top_k_per_i, top_k_per_j=cfg_cpu.top_k_per_j,
                viol_tol=min(cfg_cpu.tol * 0.5, 5e-7),
                block_i=2048, block_j=2048,
            )
            t_pricing_total += time.perf_counter() - tp0
            rel_p_global = math.sqrt(sum_sq_g) / denom
            kkt_check = verify_global_kkt_fp64(
                X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg_cpu.rho, cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L,
                monotone_mask=cfg_cpu.monotone_mask, check_global_n2=False,
            )
            if kkt_check["kkt_active"] <= cfg_cpu.tol and max_viol_g <= cfg_cpu.tol and rel_p_global <= cfg_cpu.tol:
                break
            # LST doubling cut budget cap
            if ci.numel() > add_cap:
                d_cand = X_cpu[ci] - X_cpu[cj]
                v_cand = theta[cj] - theta[ci] + (Xi[cj] * d_cand).sum(dim=1)
                _, top_idx = torch.topk(v_cand, add_cap)
                ci, cj = ci[top_idx], cj[top_idx]
                add_cap = min(add_cap * 2, 50 * n)
            added = aset.add_edges(ci, cj)
            if added == 0:
                sub_tol = cfg_cpu.tol * 0.5
            elif max_viol_g > 5e-1:
                sub_tol = 1e-2
            else:
                sub_tol = max(cfg_cpu.tol * 0.5, min(2e-3, max_viol_g * 0.08))
            if added > 0 and sigma * max_viol_g > 5.0:
                sigma = max(cfg_cpu.sigma_init, min(sigma, 5.0 / max(max_viol_g, 1e-6)))
                sigma_K = max(cfg_cpu.sigma_init * cfg_cpu.sigma_K_ratio, min(sigma_K, sigma * cfg_cpu.sigma_K_ratio))
        else:
            max_viol_g = float("inf")
            sub_tol = 5e-3
            added = aset.size

        d_e = X_cpu[aset.edge_i] - X_cpu[aset.edge_j] if aset.size > 0 else torch.empty((0, d), dtype=torch.float64)
        p1_done = False
        if cfg_cpu.use_phase1_warmstart and aset.size > 0 and (cp_round == 1 or max_viol_g > 5e-2 or added > max(20, int(0.1 * n))):
            p1_cap = cfg_cpu.phase1_iters_init if (cp_round == 1 or max_viol_g > 2e-1) else cfg_cpu.phase1_iters_round
            theta, Xi, aset.lam, omega_p1, _, _, p1_done = pdhg_phase1_warmstart(
                X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, d_e, aset.lam,
                cfg_cpu, max_iters=p1_cap, sub_tol=sub_tol, omega=omega_p1,
            )
            if cfg_cpu.cone != "unconstrained":
                BT_l = torch.zeros((n, d), dtype=torch.float64)
                BT_l.index_add_(0, aset.edge_j, aset.lam.unsqueeze(1) * d_e)
                mu_raw = -(cfg_cpu.rho * Xi + BT_l)
                mu = torch.clamp_max(mu_raw, 0.0) if cfg_cpu.cone == "monotone" else mu_raw

        alm_cap = 0 if p1_done else (12 if sub_tol > 1e-4 else cfg_cpu.max_alm_iters_per_round)
        prev_primal_act = float("inf")
        for alm_it in range(1, alm_cap + 1):
            if time.perf_counter() - t_start > time_limit_s:
                timed_out = True
                break
            total_alm_iters += 1
            theta_k, Xi_k, lam_k, mu_k = theta.clone(), Xi.clone(), aset.lam.clone(), mu.clone()
            inv_tt = sigma_scaled_inv_tau(sigma) if cfg_cpu.use_sigma_scaled_tau else (1.0 / cfg_cpu.tau_theta)
            inv_tx = inv_tt
            ssn_grad_tol = max(sub_tol * 0.15 * denom, 1e-9 * denom)
            xi_snap_tol = max(1e-10, 0.05 * ssn_grad_tol / math.sqrt(n))
            g_norm = float("inf")

            for ssn_it in range(1, cfg_cpu.max_ssn_iters + 1):
                if time.perf_counter() - t_start > time_limit_s:
                    timed_out = True
                    break
                if aset.size > 0 or cfg_cpu.cone != "unconstrained":
                    Xi = snap_xi_per_vertex(
                        X_cpu, theta, Xi, Xi_k, aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                        sigma, sigma_K, cfg_cpu, inv_tx=inv_tx, max_iters=6 if ssn_it == 1 else 4, tol=xi_snap_tol,
                    )
                val, r_theta, r_Xi, g_e, z_e, U = _proxalm_val_grad(
                    X_cpu, y_cpu, theta, Xi, theta_k, Xi_k, aset.edge_i, aset.edge_j, d_e, lam_k, mu_k,
                    sigma, sigma_K, cfg_cpu, inv_tt=inv_tt, inv_tx=inv_tx,
                )
                g_norm = math.sqrt(float((r_theta * r_theta).sum().item() + (r_Xi * r_Xi).sum().item()))
                step_norm = math.sqrt(float(((theta - theta_k) ** 2).sum().item() + ((Xi - Xi_k) ** 2).sum().item()))
                rip_tol = max(ssn_grad_tol, 0.3 * inv_tt * step_norm)
                if g_norm <= ssn_grad_tol or (ssn_it > 1 and g_norm <= rip_tol and g_norm <= 0.15 * sub_tol * denom):
                    break

                total_ssn_iters += 1
                act_mask = z_e > 0.0 if z_e.numel() > 0 else torch.empty(0, dtype=torch.bool)
                act_i = aset.edge_i[act_mask] if z_e.numel() > 0 else aset.edge_i
                act_j = aset.edge_j[act_mask] if z_e.numel() > 0 else aset.edge_j
                Q_cone = cone_clarke_Q(U, sigma_K, cfg_cpu.cone, cfg_cpu.lipschitz_L, cfg_cpu.monotone_mask)

                # Structural check: 2-hop fill estimate sum_j k_j^2
                deg_j = torch.bincount(act_j, minlength=n) if act_j.numel() > 0 else torch.zeros(n, dtype=torch.int64)
                est_2hop_nnz = int((deg_j * deg_j).sum().item())
                use_direct = (d <= 3 and est_2hop_nnz <= max_nnz_direct) or (est_2hop_nnz <= 25000 and n <= 5000)

                op = SchurSSNOperator(
                    X_cpu, act_i, act_j, sigma=sigma, rho=cfg_cpu.rho,
                    tau_theta=1.0 / inv_tt, tau_xi=1.0 / inv_tx, Q_cone=Q_cone,
                    use_deflation=(not use_direct), W_aff=W_aff,
                )
                r_schur = r_theta - op.apply_H_tX(op.solve_H_XX(r_Xi))

                tl0 = time.perf_counter()
                if use_direct:
                    direct_calls += 1
                    S_sp = assemble_sparse_schur_S(
                        X_np, act_i.numpy(), act_j.numpy(), sigma=sigma, rho=cfg_cpu.rho,
                        inv_tt=inv_tt, inv_tx=inv_tx,
                        Q_cone_np=Q_cone.numpy() if Q_cone is not None else None,
                    )
                    d_theta = torch.from_numpy(spla.splu(S_sp).solve(-r_schur.numpy()))
                else:
                    pcg_calls += 1
                    cg_rtol = min(1e-3, max(1e-7, 1e-2 * min(1.0, g_norm / denom)))
                    d_theta, _, _ = solve_pcg(
                        op.matvec, op.apply_precond, -r_schur,
                        rtol=cg_rtol, atol=1e-13 * denom, max_iter=cfg_cpu.pcg_max_iter,
                    )
                t_linear_total += time.perf_counter() - tl0

                d_Xi = -op.solve_H_XX(r_Xi + op.apply_H_tX_T(d_theta))
                if float((r_theta * d_theta).sum().item() + (r_Xi * d_Xi).sum().item()) >= 0.0:
                    d_theta, d_Xi = -r_theta, -r_Xi
                step = _exact_linesearch_1d(
                    theta, Xi, d_theta, d_Xi, y_cpu, theta_k, Xi_k,
                    aset.edge_i, aset.edge_j, d_e, lam_k, mu_k, sigma, sigma_K, cfg_cpu, inv_tt, inv_tx,
                )
                if step <= 1e-12:
                    break
                theta = theta + step * d_theta
                Xi = Xi + step * d_Xi

            if aset.size > 0:
                g_e = theta[aset.edge_j] - theta[aset.edge_i] + (Xi[aset.edge_j] * d_e).sum(dim=1)
                aset.lam = torch.clamp_min(lam_k + sigma * g_e, 0.0)
            if cfg_cpu.cone != "unconstrained":
                U = Xi + mu_k / sigma_K
                mu = sigma_K * (U - project_cone(U, cfg_cpu.cone, cfg_cpu.lipschitz_L, cfg_cpu.monotone_mask))

            kkt_act = verify_global_kkt_fp64(
                X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
                rho=cfg_cpu.rho, cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L,
                monotone_mask=cfg_cpu.monotone_mask, check_global_n2=False,
            )
            if max(kkt_act["kkt_active"], kkt_act["max_viol_active"]) <= sub_tol:
                break
            cur_p = max(kkt_act["rel_primal_active"], kkt_act["max_viol_active"], kkt_act["cone_feas"])
            cur_d = max(kkt_act["rel_dual_theta"], kkt_act["rel_dual_xi"])
            if (
                g_norm <= max(sub_tol * denom, 1e-4 * denom)
                and cur_p > sub_tol
                and (
                    (alm_it == 1 and cur_p > 10.0 * sub_tol and cur_d <= 0.25 * cur_p)
                    or (alm_it >= 2 and cur_p > 0.72 * prev_primal_act and cur_d <= max(5.0 * cur_p, 1e-2))
                )
            ):
                sigma = min(cfg_cpu.sigma_max, sigma * cfg_cpu.sigma_growth)
                sigma_K = min(cfg_cpu.sigma_max, sigma_K * cfg_cpu.sigma_growth)
            prev_primal_act = cur_p

    t_total = time.perf_counter() - t_start
    final_kkt = verify_global_kkt_fp64(
        X_cpu, y_cpu, theta, Xi, aset.edge_i, aset.edge_j, aset.lam,
        rho=cfg_cpu.rho, cone=cfg_cpu.cone, lipschitz_L=cfg_cpu.lipschitz_L,
        monotone_mask=cfg_cpu.monotone_mask, check_global_n2=True, block_size=2048,
    )
    return {
        "kkt": final_kkt,
        "wall_time_s": t_total,
        "t_pricing_s": t_pricing_total,
        "t_linear_s": t_linear_total,
        "cp_rounds": cp_rounds,
        "total_alm_iters": total_alm_iters,
        "total_ssn_iters": total_ssn_iters,
        "direct_calls": direct_calls,
        "pcg_calls": pcg_calls,
        "final_active_edges": aset.size,
        "timed_out": timed_out,
    }


if __name__ == "__main__":
    import json
    import os
    from phase0b_spectral_roofline_probe import make_synthetic_cnls, try_load_california_housing

    X_cal, y_cal, cal_name = try_load_california_housing()
    X_2k, y_2k = make_synthetic_cnls(2000, 4, seed=101, cone="unconstrained")
    X_10k, y_10k = make_synthetic_cnls(10000, 8, seed=102, cone="unconstrained")

    out = []
    for name, X, y, rho, tlim in [
        ("syn_2k_d4_rho0", X_2k, y_2k, 0.0, 90.0),
        ("syn_10k_d8_rho1e5", X_10k, y_10k, 1e-5, 120.0),
        (f"{cal_name}_rho1e5", X_cal, y_cal, 1e-5, 180.0),
    ]:
        cfg = SchurCNLSConfig(rho=rho, tol=1e-6, init_knn=8)
        r = solve_cpu_lst_faithful(X, y, cfg=cfg, time_limit_s=tlim)
        rec = {
            "problem": name, "n": int(X.shape[0]), "d": int(X.shape[1]), "rho": rho,
            "wall_time_s": r["wall_time_s"], "t_pricing_s": r["t_pricing_s"], "t_linear_s": r["t_linear_s"],
            "certified_1e6": r["kkt"]["certified_1e6"], "kkt_global": r["kkt"]["kkt_global"],
            "max_viol_global": r["kkt"]["max_viol_global"], "p_obj": r["kkt"]["p_obj"],
            "cp_rounds": r["cp_rounds"], "total_ssn_iters": r["total_ssn_iters"],
            "direct_calls": r["direct_calls"], "pcg_calls": r["pcg_calls"],
            "final_active_edges": r["final_active_edges"], "timed_out": r["timed_out"],
        }
        out.append(rec)
        print(
            f"[CPU-LST {name}] t={rec['wall_time_s']:.2f}s (price={rec['t_pricing_s']:.2f}s lin={rec['t_linear_s']:.2f}s) "
            f"cert={rec['certified_1e6']} kkt={rec['kkt_global']:.2e} mv_g={rec['max_viol_global']:.2e} "
            f"rnd={rec['cp_rounds']} ssn={rec['total_ssn_iters']} dir/pcg={rec['direct_calls']}/{rec['pcg_calls']} to={rec['timed_out']}",
            flush=True,
        )

    out_path = os.environ.get("PHASE0_CPU_LST_OUT", "phase0_cpu_lst.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)
