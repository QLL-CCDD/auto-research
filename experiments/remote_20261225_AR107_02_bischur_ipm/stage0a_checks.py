"""Part 1 (5 Zero-Tolerance Algebraic Assertions) & Part 2 (FP32 vs FP64 Precision Ceiling Audit)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import torch

from benchmarks_qp import QPInstance, snapshot_to_saddle_system
from bischur_core import (
    BalancedTwoLevelPrecond,
    BiSchurGNN,
    GershgorinBipartiteSmoother,
    SaddleSystem,
)
from krylov_solvers import (
    build_veto1a_diag,
    build_veto1b_cheb_lanczos,
    preconditioned_minres,
)


def run_part1_algebraic_assertions(qp: QPInstance, snap, device: torch.device, seed: int = 42) -> Dict[str, object]:
    """5 Zero-Tolerance Algebraic Assertions (2-SpMV Gershgorin-SPD + Cached-Z Balanced Galerkin)."""
    torch.manual_seed(seed)
    sys32, _, is_eq = snapshot_to_saddle_system(qp, snap, device, torch.float32)
    sys64, _, _ = snapshot_to_saddle_system(qp, snap, device, torch.float64)

    gnn = BiSchurGNN(hidden_dim=32, n_layers=2, coarse_k=24).to(device)
    gnn.eval()
    with torch.no_grad():
        edge_mod, omega, eta, V_coarse = gnn(sys32, is_eq)

    sm32 = GershgorinBipartiteSmoother(sys32, edge_mod, omega, eta)
    pre32 = BalancedTwoLevelPrecond(sys32, sm32.apply, V_coarse=V_coarse, eps_reg=1e-6)
    sm64 = GershgorinBipartiteSmoother(sys64, edge_mod, omega, eta)
    pre64 = BalancedTwoLevelPrecond(sys64, sm64.apply, V_coarse=V_coarse, eps_reg=1e-12)
    pre64_noreg = BalancedTwoLevelPrecond(sys64, sm64.apply, V_coarse=V_coarse, eps_reg=0.0)

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    Y32 = torch.randn((sys32.M, 1000), generator=g, device=device, dtype=torch.float32)
    quad32 = (Y32 * pre32.apply_S_inv(Y32)).sum(dim=0)
    min_quad32 = float(quad32.min().item())

    Y64 = Y32.to(torch.float64)
    quad64 = (Y64 * pre64.apply_S_inv(Y64)).sum(dim=0)
    min_quad64 = float(quad64.min().item())

    X32 = torch.randn((sys32.M, 200), generator=g, device=device, dtype=torch.float32)
    Z32 = torch.randn((sys32.M, 200), generator=g, device=device, dtype=torch.float32)
    a32 = (X32 * pre32.apply_S_inv(Z32)).sum(dim=0)
    b32 = (Z32 * pre32.apply_S_inv(X32)).sum(dim=0)
    sym_err32 = float(((a32 - b32).abs() / (a32.abs() + b32.abs() + 1e-12)).max().item())

    X64, Z64 = X32.to(torch.float64), Z32.to(torch.float64)
    a64 = (X64 * pre64.apply_S_inv(Z64)).sum(dim=0)
    b64 = (Z64 * pre64.apply_S_inv(X64)).sum(dim=0)
    sym_err64 = float(((a64 - b64).abs() / (a64.abs() + b64.abs() + 1e-30)).max().item())

    Q64 = pre64_noreg.Q
    PQ64 = pre64_noreg.apply_S_tilde_inv(sys64.apply_S_tilde(Q64))
    defl_err64 = float((torch.linalg.norm(PQ64 - Q64) / torch.linalg.norm(Q64)).item())

    pre32_noreg = BalancedTwoLevelPrecond(sys32, sm32.apply, V_coarse=V_coarse, eps_reg=0.0)
    Q32 = pre32_noreg.Q
    PQ32 = pre32_noreg.apply_S_tilde_inv(sys32.apply_S_tilde(Q32))
    defl_err32 = float((torch.linalg.norm(PQ32 - Q32) / torch.linalg.norm(Q32)).item())

    B_sp = sp.vstack([qp.A, qp.G], format="csc")
    inv_w = sp.diags(1.0 / snap.w_diag, format="csc")
    S_exp = (sp.diags(snap.c_diag, format="csc") + B_sp @ (inv_w @ B_sp.T)).toarray()
    dS_np = snap.c_diag + np.asarray((B_sp.multiply(B_sp)).dot(1.0 / snap.w_diag)).ravel()
    inv_sqrt_dS = 1.0 / np.sqrt(dS_np)
    S_tilde_exp = (inv_sqrt_dS[:, None] * S_exp) * inv_sqrt_dS[None, :]
    v_test = torch.randn(sys64.M, generator=g, device=device, dtype=torch.float64)
    mf_out = sys64.apply_S_tilde(v_test).cpu().numpy()
    exp_out = S_tilde_exp @ v_test.cpu().numpy()
    mf_consistency_err = float(np.linalg.norm(mf_out - exp_out) / max(np.linalg.norm(exp_out), 1e-30))

    sr = torch.where(torch.rand(sys32.M, generator=g, device=device) > 0.5, 1.0, -1.0)
    sc = torch.where(torch.rand(sys32.N, generator=g, device=device) > 0.5, 1.0, -1.0)
    pr = torch.randperm(sys32.M, generator=g, device=device)
    pc = torch.randperm(sys32.N, generator=g, device=device)
    inv_pr = torch.argsort(pr)
    inv_pc = torch.argsort(pc)

    new_row = inv_pr[sys32.row]
    new_col = inv_pc[sys32.col]
    new_vals = sys32.B_vals * sr[sys32.row] * sc[sys32.col]
    sys_perm = SaddleSystem(
        torch.stack([new_row, new_col], dim=0),
        new_vals,
        (sys32.M, sys32.N),
        sys32.w_diag[pc],
        sys32.c_diag[pr],
    )
    with torch.no_grad():
        em_p, om_p, et_p, _ = gnn(sys_perm, is_eq[pr])
    sm_perm = GershgorinBipartiteSmoother(sys_perm, em_p, om_p, et_p)
    v32 = torch.randn(sys32.M, generator=g, device=device, dtype=torch.float32)
    out_orig = sm32.apply(v32)
    out_tr = sm_perm.apply((sr * v32)[pr])
    out_back = sr * out_tr[inv_pr]
    equiv_err = float((torch.linalg.vector_norm(out_back - out_orig) / torch.linalg.vector_norm(out_orig)).item())

    gram_chol_fp32_ok = not pre32.chol_jitter_used
    gram_chol_fp64_ok = not pre64.chol_jitter_used

    passed = (
        min_quad32 > 0.0
        and min_quad64 > 0.0
        and sym_err32 < 1e-5
        and sym_err64 < 1e-12
        and defl_err64 < 1e-5
        and mf_consistency_err < 1e-10
        and equiv_err < 1e-5
        and gram_chol_fp64_ok
    )
    return {
        "all_passed": bool(passed),
        "min_quad_fp32_1000probes": min_quad32,
        "min_quad_fp64_1000probes": min_quad64,
        "sym_err_fp32": sym_err32,
        "sym_err_fp64": sym_err64,
        "deflation_1step_err_fp32": defl_err32,
        "deflation_1step_err_fp64": defl_err64,
        "matrix_free_consistency_err_fp64": mf_consistency_err,
        "sign_perm_equivariance_err_fp32": equiv_err,
        "gram_chol_fp32_zero_jitter": bool(gram_chol_fp32_ok),
        "gram_chol_fp64_zero_jitter": bool(gram_chol_fp64_ok),
    }


def run_part2_precision_ceiling(
    qp: QPInstance,
    snaps_by_mu: Dict[str, tuple],
    device: torch.device,
    tol: float = 1e-5,
    max_iters: int = 500,
) -> Dict[str, dict]:
    """Surgical Patch #1: Pure FP32 vs FP32-Setup+FP64-MINRES + 3-iter Exact Schur Oracle across mu."""
    out: Dict[str, dict] = {}
    B_sp = sp.vstack([qp.A, qp.G], format="csc")

    for mu_key, (_, snap) in snaps_by_mu.items():
        sys32, rhs32, _ = snapshot_to_saddle_system(qp, snap, device, torch.float32)
        sys64, rhs64, _ = snapshot_to_saddle_system(qp, snap, device, torch.float64)

        inv_w = sp.diags(1.0 / snap.w_diag, format="csc")
        S_exp = (sp.diags(snap.c_diag, format="csc") + B_sp @ (inv_w @ B_sp.T)).toarray()
        L_S = torch.linalg.cholesky(torch.tensor(S_exp, device=device, dtype=torch.float64))

        def exact_precond64(z):
            x, y = z[: sys64.N], z[sys64.N :]
            return torch.cat([sys64.apply_W_inv(x), torch.cholesky_solve(y.unsqueeze(-1), L_S).squeeze(-1)], dim=0)

        res_oracle = preconditioned_minres(sys64.apply_K, exact_precond64, rhs64, tol=tol, max_iters=30)

        p32_diag = build_veto1a_diag(sys32)
        r32_diag = preconditioned_minres(
            sys32.apply_K, p32_diag.apply_K_precond, rhs32, tol=tol, max_iters=max_iters,
            K_fp64_matvec=sys64.apply_K, b_fp64=rhs64,
        )
        p32_lan = build_veto1b_cheb_lanczos(sys32, k_defl=24, cheb_deg=1, m_steps=48)
        r32_lan = preconditioned_minres(
            sys32.apply_K, p32_lan.apply_K_precond, rhs32, tol=tol, max_iters=max_iters,
            K_fp64_matvec=sys64.apply_K, b_fp64=rhs64,
        )

        p64_diag = build_veto1a_diag(sys64)
        r64_diag = preconditioned_minres(sys64.apply_K, p64_diag.apply_K_precond, rhs64, tol=tol, max_iters=max_iters)
        p64_lan = build_veto1b_cheb_lanczos(sys64, k_defl=24, cheb_deg=1, m_steps=48)
        r64_lan = preconditioned_minres(sys64.apply_K, p64_lan.apply_K_precond, rhs64, tol=tol, max_iters=max_iters)

        dS_np = snap.c_diag + np.asarray((B_sp.multiply(B_sp)).dot(1.0 / snap.w_diag)).ravel()
        inv_s = 1.0 / np.sqrt(dS_np)
        S_tilde_np = (inv_s[:, None] * S_exp) * inv_s[None, :]
        evals = sla.eigvalsh(S_tilde_np)
        kappa_S_tilde = float(evals[-1] / max(evals[0], 1e-30))

        out[mu_key] = {
            "actual_mu": snap.mu,
            "kappa_S_tilde": kappa_S_tilde,
            "exact_oracle_fp64": {
                "iters": res_oracle.iters,
                "converged": res_oracle.converged,
                "true_res_fp64": res_oracle.true_rel_res_fp64,
            },
            "pure_fp32_diag": {
                "iters": r32_diag.iters,
                "converged": r32_diag.converged,
                "precond_res": r32_diag.precond_rel_res,
                "true_res_fp32": r32_diag.true_rel_res,
                "true_res_fp64": r32_diag.true_rel_res_fp64,
                "breakdown": r32_diag.breakdown,
            },
            "pure_fp32_lanczos": {
                "iters": r32_lan.iters,
                "converged": r32_lan.converged,
                "precond_res": r32_lan.precond_rel_res,
                "true_res_fp32": r32_lan.true_rel_res,
                "true_res_fp64": r32_lan.true_rel_res_fp64,
                "breakdown": r32_lan.breakdown,
            },
            "fp64_diag": {
                "iters": r64_diag.iters,
                "converged": r64_diag.converged,
                "true_res_fp64": r64_diag.true_rel_res_fp64,
                "breakdown": r64_diag.breakdown,
            },
            "fp64_lanczos": {
                "iters": r64_lan.iters,
                "converged": r64_lan.converged,
                "true_res_fp64": r64_lan.true_rel_res_fp64,
                "breakdown": r64_lan.breakdown,
            },
        }
    return out
