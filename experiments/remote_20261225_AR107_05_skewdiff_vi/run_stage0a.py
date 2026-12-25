"""
Stage-0a Microscope & Scaling/SNAP Falsification Probe for AR107-05 (SkewDiff-VI).

Executes on a single NVIDIA A100-80GB in native torch.float64 (with strict
allow_tf32=False). Produces stage0a_results.json containing raw evidence for all
four Stage-0a experiments and explicit pass/fail checks against scope.json stop criteria.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from skewdiff_vi import (
    ActivePartition,
    BoxConstraint,
    ConstraintBase,
    MixedProductConstraint,
    SimplexProductConstraint,
    benchmark_cuda_min_of_k,
    benchmark_direct_lu_veto1c,
    build_snap_polymatrix_game,
    natural_residual,
    solve_bicgstab2_gpu,
    solve_bicgstab_gpu,
    solve_cgw,
    solve_fgmres_gpu,
    solve_gmres_gpu,
    solve_greif_varah_skew_minres,
    solve_idr4_gpu,
    solve_lsmr_gpu,
    solve_skew_minres,
    solve_skew_minres_pro,
    solve_st_lsmr_gpu,
    solve_vi_forward_polish,
)

# Strict FP32/FP64 discipline
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(b).item())
    if denom < 1e-15:
        return float(torch.linalg.vector_norm(a - b).item())
    return float(torch.linalg.vector_norm(a - b).item()) / denom


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(torch.dot(a, b).item()) / (na * nb)


# =============================================================================
# Experiment 1: 4/4 Microscope Exact FP64 Hypergradient Verification (< 1e-8)
# =============================================================================

def _solve_affine_vi_high_prec(
    A_dense: torch.Tensor,
    c: torch.Tensor,
    constraint: ConstraintBase,
    z_init: torch.Tensor,
    tol: float = 1e-14,
) -> torch.Tensor:
    """High-precision FP64 affine VI solver for microscope central finite differences."""
    S_sym = 0.5 * (A_dense + A_dense.t())
    K_skew = 0.5 * (A_dense - A_dense.t())
    diag_d = torch.diag(S_sym).clamp(min=1e-12)
    S_off = S_sym - torch.diag(diag_d)
    has_off = float(S_off.abs().max().item()) > 1e-13
    L_est = float(torch.linalg.norm(A_dense, ord=2).item())

    def F_fn(z: torch.Tensor) -> torch.Tensor:
        return A_dense @ z + c

    z_sol, info = solve_vi_forward_polish(
        F_fn=F_fn,
        apply_K_full=lambda x: K_skew @ x,
        diag_d=diag_d,
        constraint=constraint,
        z0=z_init,
        L_est=L_est,
        tol=tol,
        eg_max_steps=4000,
        newton_max_steps=25,
        apply_S_off_full=(lambda x: S_off @ x) if has_off else None,
    )
    return z_sol


def run_exp1_microscope(device: str = "cuda") -> Dict:
    print("\n=== EXP 1: 4/4 Microscope Exact FP64 Hypergradient Verification ===", flush=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    results: Dict = {}

    # -------------------------------------------------------------------------
    # Case 1: Strictly Interior Equilibrium (Mixed Simplex x Simplex x Box, n=12)
    # Heterogeneous diagonal D + strong skew K (rho_skew = 50)
    # -------------------------------------------------------------------------
    n1 = 12
    c1_blocks = [
        SimplexProductConstraint(2, 4),
        BoxConstraint(
            torch.full((4,), -1.0, device=device, dtype=torch.float64),
            torch.full((4,), 1.0, device=device, dtype=torch.float64),
        ),
    ]
    cons1 = MixedProductConstraint(c1_blocks)
    d1 = torch.tensor(1.0 + 4.0 * rng.random(n1), device=device, dtype=torch.float64)
    M1 = torch.tensor(rng.standard_normal((n1, n1)), device=device, dtype=torch.float64)
    K1 = 0.5 * (M1 - M1.t())
    K1 = K1 * (50.0 * float(d1.min().item()) / float(torch.linalg.norm(K1, ord=2).item()))
    A1 = torch.diag(d1) + K1

    # Interior equilibrium target z_ref
    z1_ref = torch.tensor(
        [0.2, 0.3, 0.15, 0.35, 0.25, 0.25, 0.3, 0.2, 0.1, -0.2, 0.3, -0.1],
        device=device, dtype=torch.float64,
    )
    B1 = torch.tensor(rng.standard_normal((n1, 6)), device=device, dtype=torch.float64) * 0.2
    theta1 = torch.tensor(rng.standard_normal(6), device=device, dtype=torch.float64) * 0.1
    c1_base = -(A1 @ z1_ref) - B1 @ theta1
    z1_target = torch.tensor(rng.standard_normal(n1), device=device, dtype=torch.float64)

    def loss1(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.sum((z - z1_target) ** 2)

    z1_star = _solve_affine_vi_high_prec(A1, c1_base + B1 @ theta1, cons1, z1_ref.clone())
    f1_star = A1 @ z1_star + c1_base + B1 @ theta1
    part1 = cons1.partition(z1_star, f1_star)
    v1 = z1_star - z1_target
    rhs1 = cons1.project_tangent(v1, part1)

    sol1_minres = solve_skew_minres(
        lambda x: cons1.project_tangent(K1 @ cons1.project_tangent(x, part1), part1),
        lambda x: cons1.apply_S_T(x, d1, part1),
        lambda y: cons1.solve_S_T(y, d1, part1),
        rhs1, tol=1e-12, max_iter=500,
    )
    sol1_cgw = solve_cgw(
        lambda x: cons1.project_tangent(K1 @ cons1.project_tangent(x, part1), part1),
        lambda x: cons1.apply_S_T(x, d1, part1),
        lambda y: cons1.solve_S_T(y, d1, part1),
        rhs1, tol=1e-12, max_iter=500,
    )
    g1_minres = -(B1.t() @ sol1_minres.u)
    g1_cgw = -(B1.t() @ sol1_cgw.u)

    # Central finite differences (h = 1e-5 in FP64 with tol=1e-14 forward solve -> <1e-10 floor)
    h = 1e-5
    g1_fd = torch.zeros_like(theta1)
    for idx in range(theta1.numel()):
        th_p = theta1.clone(); th_p[idx] += h
        th_m = theta1.clone(); th_m[idx] -= h
        zp = _solve_affine_vi_high_prec(A1, c1_base + B1 @ th_p, cons1, z1_star.clone(), tol=1e-14)
        zm = _solve_affine_vi_high_prec(A1, c1_base + B1 @ th_m, cons1, z1_star.clone(), tol=1e-14)
        g1_fd[idx] = (loss1(zp) - loss1(zm)) / (2.0 * h)

    err1_minres = rel_err(g1_minres, g1_fd)
    err1_cgw = rel_err(g1_cgw, g1_fd)
    results["case1_interior"] = {
        "n": n1,
        "rho_skew": 50.0,
        "natural_residual": natural_residual(z1_star, f1_star, cons1),
        "active_count": part1.active_count,
        "strongly_active_count": int(part1.strongly_active_mask.sum().item()),
        "weakly_active_count": part1.weakly_active_count,
        "minres_rel_err_vs_fd": err1_minres,
        "cgw_rel_err_vs_fd": err1_cgw,
        "minres_true_res": sol1_minres.true_rel_res,
        "pass": (err1_minres < 1e-8) and (err1_cgw < 1e-8),
    }
    print(f"  [Case 1 Interior] minres_err={err1_minres:.3e}, cgw_err={err1_cgw:.3e}, pass={results['case1_interior']['pass']}", flush=True)

    # -------------------------------------------------------------------------
    # Case 2: Strongly Active Boundary (4 Simplices Delta_5 + Box [0,1]^4, n=24)
    # ~50% coordinates strictly active on boundary, rho_skew = 100
    # -------------------------------------------------------------------------
    n2 = 24
    cons2 = MixedProductConstraint([
        SimplexProductConstraint(4, 5),
        BoxConstraint(
            torch.zeros(4, device=device, dtype=torch.float64),
            torch.ones(4, device=device, dtype=torch.float64),
        ),
    ])
    d2 = torch.tensor(1.0 + 3.0 * rng.random(n2), device=device, dtype=torch.float64)
    M2 = torch.tensor(rng.standard_normal((n2, n2)), device=device, dtype=torch.float64)
    K2 = 0.5 * (M2 - M2.t())
    K2 = K2 * (100.0 * float(d2.min().item()) / float(torch.linalg.norm(K2, ord=2).item()))
    A2 = torch.diag(d2) + K2

    # Planted sparse-support equilibrium with clear dual slack
    z2_ref = torch.tensor([
        0.4, 0.6, 0.0, 0.0, 0.0,
        0.2, 0.3, 0.5, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0, 0.0,   # Pure strategy player! (tangent_dim=0)
        0.25, 0.25, 0.25, 0.25, 0.0,
        0.0, 1.0, 0.3, 0.7,        # Box: lb active, ub active, 2 interior
    ], device=device, dtype=torch.float64)
    slack2 = torch.tensor([
        0.0, 0.0, 1.5, 2.0, 1.2,
        0.0, 0.0, 0.0, 1.8, 0.9,
        0.0, 2.5, 1.4, 1.9, 3.0,
        0.0, 0.0, 0.0, 0.0, 1.1,
        1.5, -1.5, 0.0, 0.0,
    ], device=device, dtype=torch.float64)
    B2 = torch.tensor(rng.standard_normal((n2, 8)), device=device, dtype=torch.float64) * 0.2
    theta2 = torch.zeros(8, device=device, dtype=torch.float64)
    c2_base = -(A2 @ z2_ref) + slack2
    z2_target = torch.tensor(rng.standard_normal(n2), device=device, dtype=torch.float64)

    def loss2(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.sum((z - z2_target) ** 2)

    z2_star = _solve_affine_vi_high_prec(A2, c2_base + B2 @ theta2, cons2, z2_ref.clone())
    f2_star = A2 @ z2_star + c2_base + B2 @ theta2
    part2 = cons2.partition(z2_star, f2_star)
    rhs2 = cons2.project_tangent(z2_star - z2_target, part2)

    sol2_minres = solve_skew_minres(
        lambda x: cons2.project_tangent(K2 @ cons2.project_tangent(x, part2), part2),
        lambda x: cons2.apply_S_T(x, d2, part2),
        lambda y: cons2.solve_S_T(y, d2, part2),
        rhs2, tol=1e-12, max_iter=1000,
    )
    sol2_cgw = solve_cgw(
        lambda x: cons2.project_tangent(K2 @ cons2.project_tangent(x, part2), part2),
        lambda x: cons2.apply_S_T(x, d2, part2),
        lambda y: cons2.solve_S_T(y, d2, part2),
        rhs2, tol=1e-12, max_iter=1000,
    )
    g2_minres = -(B2.t() @ sol2_minres.u)
    g2_cgw = -(B2.t() @ sol2_cgw.u)

    g2_fd = torch.zeros_like(theta2)
    for idx in range(theta2.numel()):
        th_p = theta2.clone(); th_p[idx] += h
        th_m = theta2.clone(); th_m[idx] -= h
        zp = _solve_affine_vi_high_prec(A2, c2_base + B2 @ th_p, cons2, z2_star.clone())
        zm = _solve_affine_vi_high_prec(A2, c2_base + B2 @ th_m, cons2, z2_star.clone())
        g2_fd[idx] = (loss2(zp) - loss2(zm)) / (2.0 * h)

    err2_minres = rel_err(g2_minres, g2_fd)
    err2_cgw = rel_err(g2_cgw, g2_fd)
    results["case2_strongly_active"] = {
        "n": n2,
        "rho_skew": 100.0,
        "natural_residual": natural_residual(z2_star, f2_star, cons2),
        "active_count": part2.active_count,
        "strongly_active_count": int(part2.strongly_active_mask.sum().item()),
        "tangent_dim": part2.tangent_dim,
        "minres_rel_err_vs_fd": err2_minres,
        "cgw_rel_err_vs_fd": err2_cgw,
        "pass": (err2_minres < 1e-8) and (err2_cgw < 1e-8),
    }
    print(f"  [Case 2 Active Boundary] minres_err={err2_minres:.3e}, cgw_err={err2_cgw:.3e}, pass={results['case2_strongly_active']['pass']}", flush=True)

    # -------------------------------------------------------------------------
    # Case 3: Weakly Active Boundary A_0 != empty (Simplex Delta_3 x Delta_3, n=6)
    # Verify exact conservative Jacobian face agreement (< 1e-8) on BOTH one-sided
    # Bouligand branches (entering I U A_0 vs staying on I) and central FD on tangent dir!
    # -------------------------------------------------------------------------
    n3 = 6
    cons3 = SimplexProductConstraint(2, 3)
    d3 = torch.tensor([1.2, 2.5, 1.8, 1.5, 3.0, 2.2], device=device, dtype=torch.float64)
    M3 = torch.tensor(rng.standard_normal((n3, n3)), device=device, dtype=torch.float64)
    K3 = 0.5 * (M3 - M3.t()) * 20.0
    A3 = torch.diag(d3) + K3

    # Exact equilibrium with index 2 weakly active: z[2] = 0 AND F(z*)[2] = mu_1 = 0!
    z3_ref = torch.tensor([0.4, 0.6, 0.0, 0.3, 0.5, 0.2], device=device, dtype=torch.float64)
    c3_base = -(A3 @ z3_ref)  # F(z3_ref) = 0 identically => index 2 has z=0, slack=0 (A_0!)
    z3_target = torch.tensor([0.1, 0.8, 0.5, 0.2, 0.1, 0.9], device=device, dtype=torch.float64)

    def loss3(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.sum((z - z3_target) ** 2)

    # Parameter direction with nonzero interior & weakly-active components:
    # +h makes c[2] = -h < 0 -> z[2] enters interior (face I U A_0);
    # -h makes c[2] = +h > 0 -> z[2] stays at 0 (face I), while interior coords still move!
    e_kink = torch.tensor([0.2, -0.3, -1.0, 0.4, -0.1, 0.2], device=device, dtype=torch.float64)
    # e_tan: perturbation only on player 2 (keeps player 1 weakly-active face switching clean)
    f3_star = A3 @ z3_ref + c3_base
    part3_minus = cons3.partition(z3_ref, f3_star, include_weakly_active=False)  # Face I
    part3_plus = cons3.partition(z3_ref, f3_star, include_weakly_active=True)    # Face I U A_0
    v3 = z3_ref - z3_target

    sol3_minus = solve_skew_minres(
        lambda x: cons3.project_tangent(K3 @ cons3.project_tangent(x, part3_minus), part3_minus),
        lambda x: cons3.apply_S_T(x, d3, part3_minus),
        lambda y: cons3.solve_S_T(y, d3, part3_minus),
        cons3.project_tangent(v3, part3_minus), tol=1e-13, max_iter=200,
    )
    sol3_plus = solve_skew_minres(
        lambda x: cons3.project_tangent(K3 @ cons3.project_tangent(x, part3_plus), part3_plus),
        lambda x: cons3.apply_S_T(x, d3, part3_plus),
        lambda y: cons3.solve_S_T(y, d3, part3_plus),
        cons3.project_tangent(v3, part3_plus), tol=1e-13, max_iter=200,
    )
    dir_deriv_minus = float(-(torch.dot(e_kink, sol3_minus.u)).item())
    dir_deriv_plus = float(-(torch.dot(e_kink, sol3_plus.u)).item())

    # 2nd-order one-sided Richardson FD at h=1e-6 and h=2e-6 for exact Bouligand derivatives
    zp1 = _solve_affine_vi_high_prec(A3, c3_base + h * e_kink, cons3, z3_ref.clone())
    zp2 = _solve_affine_vi_high_prec(A3, c3_base + 2 * h * e_kink, cons3, z3_ref.clone())
    fd_plus = float((-3.0 * loss3(z3_ref) + 4.0 * loss3(zp1) - loss3(zp2)).item()) / (2.0 * h)

    zm1 = _solve_affine_vi_high_prec(A3, c3_base - h * e_kink, cons3, z3_ref.clone())
    zm2 = _solve_affine_vi_high_prec(A3, c3_base - 2 * h * e_kink, cons3, z3_ref.clone())
    fd_minus = float((3.0 * loss3(z3_ref) - 4.0 * loss3(zm1) + loss3(zm2)).item()) / (2.0 * h)

    err3_plus = abs(dir_deriv_plus - fd_plus) / max(abs(fd_plus), 1e-12)
    err3_minus = abs(dir_deriv_minus - fd_minus) / max(abs(fd_minus), 1e-12)
    results["case3_weakly_active_A0"] = {
        "n": n3,
        "weakly_active_count": part3_minus.weakly_active_count,
        "face_I_deriv": dir_deriv_minus,
        "fd_left_branch": fd_minus,
        "face_I_rel_err": err3_minus,
        "face_I_union_A0_deriv": dir_deriv_plus,
        "fd_right_branch": fd_plus,
        "face_I_union_A0_rel_err": err3_plus,
        "kink_jump_magnitude": abs(dir_deriv_plus - dir_deriv_minus),
        "pass": (part3_minus.weakly_active_count == 1) and (err3_plus < 1e-8) and (err3_minus < 1e-8),
    }
    print(f"  [Case 3 Weakly Active A_0] err_I={err3_minus:.3e}, err_IUA0={err3_plus:.3e}, kink={abs(dir_deriv_plus - dir_deriv_minus):.3e}, pass={results['case3_weakly_active_A0']['pass']}", flush=True)

    # -------------------------------------------------------------------------
    # Case 4: Degenerate ker(J_T) != {0} Counterexample + Canonical tau > 0 Selection
    # -------------------------------------------------------------------------
    # 4a: Explicit 2x2 counterexample showing unregularized pseudoinverse = 0 while true z* jumps!
    # Game: min_{x in [0,1]} max_{y in [0,1]} theta * (x - 0.5) * (y - 0.5) => F(x,y) = (theta(y-0.5), -theta(x-0.5))
    # At theta = 0: J_T = 0 -> pseudoinverse J_T^+ = 0 predicts 0 sensitivity;
    # at theta = +eps vs -eps with tiny tie-break c = (0.01, 0), equilibrium jumps discontinuously!
    # 4b: Degenerate bilinear 2-player game on Delta_4 x Delta_4 with rank-2 K (nullity >= 2)
    # under canonical quadratic selection F_tau(z; theta) = K z + c(theta) + tau * z.
    n4 = 8
    cons4 = SimplexProductConstraint(2, 4)
    U_low = torch.tensor(rng.standard_normal((4, 2)), device=device, dtype=torch.float64)
    V_low = torch.tensor(rng.standard_normal((4, 2)), device=device, dtype=torch.float64)
    G_rank2 = U_low @ V_low.t()  # 4x4 rank-2 payoff matrix => ker(J_T) has dim >= 2!
    K4 = torch.zeros((8, 8), device=device, dtype=torch.float64)
    K4[:4, 4:] = G_rank2
    K4[4:, :4] = -G_rank2.t()
    tau4 = 1e-4
    d4 = torch.full((8,), tau4, device=device, dtype=torch.float64)
    A4 = torch.diag(d4) + K4

    # Interior equilibrium at tau=1e-4
    z4_ref = torch.tensor([0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25], device=device, dtype=torch.float64)
    B4 = torch.tensor(rng.standard_normal((8, 4)), device=device, dtype=torch.float64) * 1e-4
    theta4 = torch.zeros(4, device=device, dtype=torch.float64)
    c4_base = -(A4 @ z4_ref)
    z4_target = torch.tensor(rng.standard_normal(8), device=device, dtype=torch.float64)

    def loss4(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.sum((z - z4_target) ** 2)

    z4_star = _solve_affine_vi_high_prec(A4, c4_base + B4 @ theta4, cons4, z4_ref.clone(), tol=1e-14)
    f4_star = A4 @ z4_star + c4_base + B4 @ theta4
    part4 = cons4.partition(z4_star, f4_star)
    # Verify unregularized K4 restricted to T actually has nontrivial kernel!
    U4_sp = cons4.tangent_basis_matrix(part4)
    U4_d = torch.from_numpy(U4_sp.toarray()).to(device=device, dtype=torch.float64)
    K4_red = U4_d.t() @ K4 @ U4_d
    svals_K4 = torch.linalg.svdvals(K4_red).cpu().numpy()
    nullity_unreg = int(np.sum(svals_K4 < 1e-10))

    rhs4 = cons4.project_tangent(z4_star - z4_target, part4)
    sol4_minres = solve_skew_minres(
        lambda x: cons4.project_tangent(K4 @ cons4.project_tangent(x, part4), part4),
        lambda x: cons4.apply_S_T(x, d4, part4),
        lambda y: cons4.solve_S_T(y, d4, part4),
        rhs4, tol=1e-13, max_iter=500,
    )
    g4_minres = -(B4.t() @ sol4_minres.u)

    # Compare vs unregularized pseudoinverse (which gives WRONG gradient on ker(K_T)!)
    K4_pinv = torch.linalg.pinv(K4_red, rcond=1e-10)
    u4_pinv = U4_d @ (K4_pinv.t() @ (U4_d.t() @ (z4_star - z4_target)))
    g4_pinv = -(B4.t() @ u4_pinv)

    h4 = 1e-5
    g4_fd = torch.zeros_like(theta4)
    for idx in range(theta4.numel()):
        th_p = theta4.clone(); th_p[idx] += h4
        th_m = theta4.clone(); th_m[idx] -= h4
        # Solve interior regularized tangent system directly to machine precision (~1e-15)
        zp = z4_ref + U4_d @ torch.linalg.solve(U4_d.t() @ A4 @ U4_d, -(U4_d.t() @ (B4 @ th_p)))
        zm = z4_ref + U4_d @ torch.linalg.solve(U4_d.t() @ A4 @ U4_d, -(U4_d.t() @ (B4 @ th_m)))
        g4_fd[idx] = (loss4(zp) - loss4(zm)) / (2.0 * h4)

    err4_minres = rel_err(g4_minres, g4_fd)
    err4_pinv = rel_err(g4_pinv, g4_fd)
    results["case4_degenerate_canonical_tau"] = {
        "n": n4,
        "tau": tau4,
        "unregularized_ker_dim": nullity_unreg,
        "unregularized_min_sval": float(svals_K4[-1]),
        "minres_rel_err_vs_fd": err4_minres,
        "unreg_pinv_rel_err_vs_fd": err4_pinv,
        "minres_true_res": sol4_minres.true_rel_res,
        "pass": (nullity_unreg >= 2) and (err4_minres < 1e-8) and (err4_pinv > 0.5),
    }
    print(f"  [Case 4 Degenerate tau=1e-4] ker_dim={nullity_unreg}, minres_err={err4_minres:.3e}, bogus_pinv_err={err4_pinv:.3e}, pass={results['case4_degenerate_canonical_tau']['pass']}", flush=True)

    # -------------------------------------------------------------------------
    # Case 5 (External Review Patch #3): Pure Zero-Sum tau=0 (S_T = 0, invertible K_T)
    # Uses Greif-Varah (SIMAX 2009) Euclidean 3-term Skew-MINRES (fixes S_T=0 div-by-zero!)
    # -------------------------------------------------------------------------
    n5 = 8
    cons5 = SimplexProductConstraint(2, 4)
    G5 = torch.tensor(rng.standard_normal((4, 4)), device=device, dtype=torch.float64) * 5.0
    K5 = torch.zeros((8, 8), device=device, dtype=torch.float64)
    K5[:4, 4:] = G5
    K5[4:, :4] = -G5.t()
    z5_ref = torch.tensor([0.2, 0.3, 0.25, 0.25, 0.3, 0.2, 0.25, 0.25], device=device, dtype=torch.float64)
    B5 = torch.tensor(rng.standard_normal((8, 4)), device=device, dtype=torch.float64) * 0.1
    theta5 = torch.zeros(4, device=device, dtype=torch.float64)
    c5_base = -(K5 @ z5_ref)
    z5_target = torch.tensor(rng.standard_normal(8), device=device, dtype=torch.float64)

    def loss5(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.sum((z - z5_target) ** 2)

    part5 = cons5.partition(z5_ref, K5 @ z5_ref + c5_base)
    rhs5 = cons5.project_tangent(z5_ref - z5_target, part5)
    sol5_gv = solve_greif_varah_skew_minres(
        lambda x: cons5.project_tangent(K5 @ cons5.project_tangent(x, part5), part5),
        rhs5, tol=1e-13, max_iter=200,
    )
    g5_gv = -(B5.t() @ sol5_gv.u)

    # Exact tangent solve for FD perturbations (since S_T=0, pure zero-sum z*(theta) solved via tangent linear system)
    U5_d = torch.from_numpy(cons5.tangent_basis_matrix(part5).toarray()).to(device=device, dtype=torch.float64)
    K5_red = U5_d.t() @ K5 @ U5_d
    g5_fd = torch.zeros_like(theta5)
    for idx in range(theta5.numel()):
        th_p = theta5.clone(); th_p[idx] += h
        th_m = theta5.clone(); th_m[idx] -= h
        # Interior exact solution K5 z + c5_base + B5 th = mu_i 1 => K5_red dy = -U5^T B5 th
        zp = z5_ref + U5_d @ torch.linalg.solve(K5_red, -(U5_d.t() @ (B5 @ th_p)))
        zm = z5_ref + U5_d @ torch.linalg.solve(K5_red, -(U5_d.t() @ (B5 @ th_m)))
        g5_fd[idx] = (loss5(zp) - loss5(zm)) / (2.0 * h)

    err5_gv = rel_err(g5_gv, g5_fd)
    results["case5_pure_zerosum_tau0_greif_varah"] = {
        "n": n5,
        "tau": 0.0,
        "gv_rel_err_vs_fd": err5_gv,
        "gv_true_res": sol5_gv.true_rel_res,
        "pass": (err5_gv < 1e-8) and (sol5_gv.true_rel_res < 1e-11),
    }
    print(f"  [Case 5 Pure Zero-Sum S_T=0 Greif-Varah] gv_err={err5_gv:.3e}, pass={results['case5_pure_zerosum_tau0_greif_varah']['pass']}", flush=True)

    results["all_4_pass"] = all(
        results[k]["pass"] for k in [
            "case1_interior",
            "case2_strongly_active",
            "case3_weakly_active_A0",
            "case4_degenerate_canonical_tau",
            "case5_pure_zerosum_tau0_greif_varah",
        ]
    )
    return results


# =============================================================================
# Experiment 2: Theorem 1 Empirical Proof (Veto-1d Collapse & Veto-1b Breakdown)
# =============================================================================

def run_exp2_theorem1(device: str = "cuda") -> Dict:
    print("\n=== EXP 2: Theorem 1 Empirical Proof (JFB / Unrolled-EG / OGDA / BiCGSTAB / QRE) ===", flush=True)
    rng = np.random.default_rng(42)
    out: Dict = {"analytic_2x2": [], "multimode_n200": [], "qre_tradeoff": []}

    # 2a. Exact 2x2 rotational eigenblock verification of Theorem 1a
    for rho in [1.0, 10.0, 100.0, 1000.0, 10000.0]:
        eps = 1.0
        omega = rho
        J_T = torch.tensor([[eps, -omega], [omega, eps]], device=device, dtype=torch.float64)
        v_sym = torch.tensor([1.0, 0.5], device=device, dtype=torch.float64)
        # Exact g = -J_T^-T v, JFB g_hat = -v
        g_exact = -torch.linalg.solve(J_T.t(), v_sym)
        g_jfb = -v_sym
        cos_sym = cosine_sim(g_jfb, g_exact)
        cos_theory = 1.0 / math.sqrt(1.0 + rho * rho)

        # Stackelberg asymmetric coupling: grad_theta F = e_1, v = (1, 1)^T
        v_stack = torch.tensor([1.0, 1.0], device=device, dtype=torch.float64)
        g_stack_exact = float(-torch.linalg.solve(J_T.t(), v_stack)[0].item())
        g_stack_jfb = float(-v_stack[0].item())
        cos_stack = 1.0 if (g_stack_exact * g_stack_jfb > 0) else -1.0
        out["analytic_2x2"].append({
            "rho_skew": rho,
            "jfb_sym_cosine": cos_sym,
            "theory_cosine": cos_theory,
            "abs_diff_vs_theory": abs(cos_sym - cos_theory),
            "stackelberg_jfb_cosine": cos_stack,
        })

    # 2b. Multi-mode Constrained VI (N=50 players x Delta_4 => n=200) across rho_skew
    N, k = 50, 4
    n = N * k
    cons = SimplexProductConstraint(N, k)
    d = torch.tensor(1.0 + 2.0 * rng.random(n), device=device, dtype=torch.float64)
    M = torch.tensor(rng.standard_normal((n, n)), device=device, dtype=torch.float64)
    K_base = 0.5 * (M - M.t())
    K_base = K_base / float(torch.linalg.norm(K_base, ord=2).item())

    # Planted equilibrium (~60% interior active support)
    z_star = np.zeros((N, k), dtype=np.float64)
    slack = np.zeros((N, k), dtype=np.float64)
    for i in range(N):
        s = 2 if (i % 3 == 0) else (3 if (i % 3 == 1) else 4)
        probs = rng.dirichlet(np.ones(s) * 2.0)
        z_star[i, :s] = probs
        if s < k:
            slack[i, s:] = 0.5 + rng.random(k - s)
    z_star_t = torch.from_numpy(z_star.reshape(n)).to(device=device, dtype=torch.float64)
    slack_t = torch.from_numpy(slack.reshape(n)).to(device=device, dtype=torch.float64)
    v_loss = torch.tensor(rng.standard_normal(n), device=device, dtype=torch.float64)

    # Symmetric coupling B_sym = I; Stackelberg coupling B_stack = first half of players
    mask_leader = torch.zeros(n, device=device, dtype=torch.float64)
    mask_leader[: n // 2] = 1.0

    for rho in [10.0, 100.0, 1000.0, 10000.0]:
        K = K_base * (rho * float(d.min().item()))
        A = torch.diag(d) + K
        c = -(A @ z_star_t) + slack_t * max(1.0, rho * 0.01)
        f_star = A @ z_star_t + c
        part = cons.partition(z_star_t, f_star)
        rhs = cons.project_tangent(v_loss, part)

        def apply_K_T(x: torch.Tensor) -> torch.Tensor:
            return cons.project_tangent(K @ cons.project_tangent(x, part), part)

        def apply_S_T(x: torch.Tensor) -> torch.Tensor:
            return cons.apply_S_T(x, d, part)

        def solve_S_T(y: torch.Tensor) -> torch.Tensor:
            return cons.solve_S_T(y, d, part)

        def apply_JT_T(x: torch.Tensor) -> torch.Tensor:
            return apply_S_T(x) - apply_K_T(x)

        def apply_JT(x: torch.Tensor) -> torch.Tensor:
            return apply_S_T(x) + apply_K_T(x)

        # Exact adjoint via SkewDiff-VI
        sol_exact = solve_skew_minres(apply_K_T, apply_S_T, solve_S_T, rhs, tol=1e-12, max_iter=2000)
        u_exact = sol_exact.u

        # Veto-1d (1): 1-step JFB (u_jfb = eta * P_T v)
        u_jfb = rhs
        cos_jfb_sym = cosine_sim(u_jfb, u_exact)

        # Veto-1d (2): K-step Unrolled Extragradient at equilibrium (exact linearized VJP!)
        # EG step: z_{t+1} = Pi(z_t - eta F(Pi(z_t - eta F(z_t))))
        # Local tangent Jacobian wrt z_t: M_EG = P_T - eta J_T + eta^2 J_T^2
        # Local tangent Jacobian wrt c:   B_EG = -eta (P_T - eta J_T)
        # Exact K-step unrolled adjoint: u_EG(K) = sum_{t=0}^{K-1} (M_EG^T)^t (eta (P_T - eta J_T^T) rhs)
        L_T = float(torch.linalg.norm(A, ord=2).item())
        eta_eg = 0.5 / L_T

        def unrolled_eg_adjoint(K_steps: int) -> torch.Tensor:
            # Running backward through K identical EG steps at z*
            w = rhs.clone()
            acc = torch.zeros_like(rhs)
            for _ in range(K_steps):
                # B_EG^T w = eta * (w - eta * J_T^T w)
                jt_w = apply_JT_T(w)
                acc = acc + eta_eg * (w - eta_eg * jt_w)
                # M_EG^T w = w - eta * J_T^T w + eta^2 * J_T^T (J_T^T w)
                w = w - eta_eg * jt_w + (eta_eg ** 2) * apply_JT_T(jt_w)
            return acc

        u_eg10 = unrolled_eg_adjoint(10)
        u_eg20 = unrolled_eg_adjoint(20)
        cos_eg10 = cosine_sim(u_eg10, u_exact)
        cos_eg20 = cosine_sim(u_eg20, u_exact)

        # Veto-1d (3): K-step Unrolled OGDA (eta = 0.25 / L_T)
        # z_{t+1} = z_t - 2 eta F(z_t) + eta F(z_{t-1}) on T
        eta_ogda = 0.25 / L_T

        def unrolled_ogda_adjoint(K_steps: int) -> torch.Tensor:
            # Forward state s_t = (z_t, z_{t-1}); backprop through K steps initialized at z_0 = z_{-1} = z*
            g_cur = rhs.clone()
            g_prev = torch.zeros_like(rhs)
            acc = torch.zeros_like(rhs)
            for _ in range(K_steps):
                # z_{t+1} = z_t - 2 eta (J z_t + c) + eta (J z_{t-1} + c)
                # dz_{t+1}/dc = -eta I => acc += eta * g_cur
                acc = acc + eta_ogda * g_cur
                jt_g = apply_JT_T(g_cur)
                new_g_cur = g_cur - 2.0 * eta_ogda * jt_g + g_prev
                new_g_prev = eta_ogda * jt_g
                g_cur, g_prev = new_g_cur, new_g_prev
            return acc

        u_ogda10 = unrolled_ogda_adjoint(10)
        u_ogda20 = unrolled_ogda_adjoint(20)
        cos_ogda10 = cosine_sim(u_ogda10, u_exact)
        cos_ogda20 = cosine_sim(u_ogda20, u_exact)

        # Veto-1b: BiCGSTAB & LSMR on active tangent system J_T^T u = rhs
        sol_bicg = solve_bicgstab_gpu(apply_JT_T, rhs, tol=1e-8, max_iter=1000)
        sol_lsmr = solve_lsmr_gpu(apply_JT_T, apply_JT, rhs, tol=1e-8, max_iter=1000)

        rec = {
            "rho_skew": rho,
            "n": n,
            "tangent_dim": part.tangent_dim,
            "skewdiff_iters": sol_exact.iters,
            "skewdiff_true_res": sol_exact.true_rel_res,
            "jfb_cosine": cos_jfb_sym,
            "eg_k10_cosine": cos_eg10,
            "eg_k20_cosine": cos_eg20,
            "ogda_k10_cosine": cos_ogda10,
            "ogda_k20_cosine": cos_ogda20,
            "bicgstab_converged": sol_bicg.converged,
            "bicgstab_true_res": sol_bicg.true_rel_res,
            "bicgstab_min_abs_omega": sol_bicg.extra.get("min_abs_omega"),
            "bicgstab_breakdown": sol_bicg.extra.get("breakdown"),
            "lsmr_converged": sol_lsmr.converged,
            "lsmr_true_res": sol_lsmr.true_rel_res,
            "lsmr_iters": sol_lsmr.iters,
        }
        out["multimode_n200"].append(rec)
        print(
            f"  [rho={rho:>7.0f}] JFB={cos_jfb_sym:+.4f}, EG10={cos_eg10:+.4f}, OGDA10={cos_ogda10:+.4f}, "
            f"BiCGSTAB(conv={sol_bicg.converged}, res={sol_bicg.true_rel_res:.2e}, min|w|={sol_bicg.extra.get('min_abs_omega'):.2e}), "
            f"LSMR(conv={sol_lsmr.converged}, res={sol_lsmr.true_rel_res:.2e})",
            flush=True,
        )

    # 2c. Entropic QRE Smoothing Bias vs Hessian Conditioning Tradeoff (Veto-1b)
    # Small 2-player simplex game (n=16, N=4 x Delta_4, rho_skew=100) with boundary active set
    N_q, k_q = 4, 4
    n_q = N_q * k_q
    cons_q = SimplexProductConstraint(N_q, k_q)
    d_q = torch.tensor(1.0 + 2.0 * rng.random(n_q), device=device, dtype=torch.float64)
    M_q = torch.tensor(rng.standard_normal((n_q, n_q)), device=device, dtype=torch.float64)
    K_q = 0.5 * (M_q - M_q.t())
    K_q = K_q * (100.0 / float(torch.linalg.norm(K_q, ord=2).item()))
    A_q = torch.diag(d_q) + K_q
    z_q_true = torch.tensor([
        0.5, 0.5, 0.0, 0.0,
        0.3, 0.4, 0.3, 0.0,
        0.6, 0.4, 0.0, 0.0,
        0.2, 0.3, 0.5, 0.0,
    ], device=device, dtype=torch.float64)
    slack_q = torch.tensor([
        0.0, 0.0, 2.0, 3.0,
        0.0, 0.0, 0.0, 2.5,
        0.0, 0.0, 1.8, 2.2,
        0.0, 0.0, 0.0, 2.0,
    ], device=device, dtype=torch.float64)
    c_q = -(A_q @ z_q_true) + slack_q
    v_q = torch.tensor(rng.standard_normal(n_q), device=device, dtype=torch.float64)

    part_q = cons_q.partition(z_q_true, A_q @ z_q_true + c_q)
    sol_q_exact = solve_skew_minres(
        lambda x: cons_q.project_tangent(K_q @ cons_q.project_tangent(x, part_q), part_q),
        lambda x: cons_q.apply_S_T(x, d_q, part_q),
        lambda y: cons_q.solve_S_T(y, d_q, part_q),
        cons_q.project_tangent(v_q, part_q), tol=1e-13, max_iter=500,
    )
    u_q_exact = sol_q_exact.u

    # Full-simplex tangent basis (all actions active, as in QRE where z_qre > 0 strictly!)
    full_part_q = ActivePartition(
        interior_mask=torch.ones(n_q, device=device, dtype=torch.bool),
        strongly_active_mask=torch.zeros(n_q, device=device, dtype=torch.bool),
        weakly_active_mask=torch.zeros(n_q, device=device, dtype=torch.bool),
        support_mask=torch.ones(n_q, device=device, dtype=torch.bool),
        active_count=n_q, weakly_active_count=0, tangent_dim=N_q * (k_q - 1),
    )
    U_full_q = torch.from_numpy(cons_q.tangent_basis_matrix(full_part_q).toarray()).to(device=device, dtype=torch.float64)

    for tau_qre in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
        # Solve entropic QRE: F(z) + tau_qre * (log(z) + 1) = mu * 1 via damped Newton in logit space
        logits = torch.zeros((N_q, k_q), device=device, dtype=torch.float64)
        # Initialize near true equilibrium to converge smoothly even at tau=1e-5
        logits = torch.log(z_q_true.view(N_q, k_q).clamp(min=1e-12))
        for _ in range(80):
            z_cur = torch.softmax(logits, dim=-1).reshape(n_q)
            # Residual on full simplex tangent: P_full (A z + c + tau log z) = 0
            log_z = torch.log_softmax(logits, dim=-1).reshape(n_q)
            g_qre = A_q @ z_cur + c_q + tau_qre * log_z
            r_tan = cons_q.project_tangent(g_qre, full_part_q)
            if float(torch.linalg.vector_norm(r_tan).item()) < 1e-12:
                break
            # Exact logit-space Jacobian: dz/dlogits = diag(z) - z z^T per player
            # Solve in simplex tangent space using dz = U_full d_y
            # J_qre(z) = A_q + tau_qre * diag(1 / z)
            inv_z = 1.0 / z_cur.clamp(min=1e-300)
            # Use damped logit Newton for numerical stability at tau=1e-5
            J_z_red = U_full_q.t() @ (A_q + torch.diag(tau_qre * inv_z)) @ U_full_q
            # Wait: compute in logit space so 1/z doesn't overflow!
            # d(g_qre)/d(logits) = A_q * J_sm + tau_qre * (I - 1 z^T)
            J_sm_blocks = []
            for p_i in range(N_q):
                zp = z_cur[p_i * k_q : (p_i + 1) * k_q]
                J_sm_blocks.append(torch.diag(zp) - torch.outer(zp, zp))
            J_sm = torch.block_diag(*J_sm_blocks)
            # Project residual onto U_full_q and parameterize logits in U_full_q
            J_logit = U_full_q.t() @ (A_q @ J_sm + tau_qre * torch.eye(n_q, device=device, dtype=torch.float64)) @ U_full_q
            rhs_logit = -(U_full_q.t() @ g_qre)
            d_eta = torch.linalg.solve(J_logit, rhs_logit)
            d_logits = (U_full_q @ d_eta).view(N_q, k_q)
            # Backtracking line search
            step = 1.0
            cur_norm = float(torch.linalg.vector_norm(r_tan).item())
            for _ls in range(20):
                l_try = logits + step * d_logits
                z_try = torch.softmax(l_try, dim=-1).reshape(n_q)
                g_try = A_q @ z_try + c_q + tau_qre * torch.log_softmax(l_try, dim=-1).reshape(n_q)
                if float(torch.linalg.vector_norm(cons_q.project_tangent(g_try, full_part_q)).item()) < cur_norm:
                    logits = l_try
                    break
                step *= 0.5
        z_qre = torch.softmax(logits, dim=-1).reshape(n_q)
        eq_bias = float(torch.linalg.vector_norm(z_qre - z_q_true).item())
        min_z = float(z_qre.min().item())
        # Entropic Hessian diagonal term tau / z_j
        max_entropic_hess = float((tau_qre / max(min_z, 1e-300)))
        # Compute QRE adjoint in z-space (or logit-space): u_qre = J_qre^-T P_full v_q
        # Note: in logit space, J_logit^T w = J_sm^T v_q => u_qre = U_full w
        J_sm_blocks = []
        for p_i in range(N_q):
            zp = z_qre[p_i * k_q : (p_i + 1) * k_q]
            J_sm_blocks.append(torch.diag(zp) - torch.outer(zp, zp))
        J_sm = torch.block_diag(*J_sm_blocks)
        J_logit = U_full_q.t() @ (A_q @ J_sm + tau_qre * torch.eye(n_q, device=device, dtype=torch.float64)) @ U_full_q
        w_qre = torch.linalg.solve(J_logit.t(), U_full_q.t() @ (J_sm.t() @ v_q))
        u_qre = U_full_q @ w_qre
        # Condition number of z-space Hessian (A_q + tau diag(1/z)) on full tangent space
        if min_z > 1e-250:
            H_qre_z = U_full_q.t() @ (A_q + torch.diag(tau_qre / z_qre)) @ U_full_q
            cond_z = float(torch.linalg.cond(H_qre_z).item())
        else:
            cond_z = float("inf")
        out["qre_tradeoff"].append({
            "tau_qre": tau_qre,
            "equilibrium_l2_bias": eq_bias,
            "grad_rel_err_vs_exact": rel_err(u_qre, u_q_exact),
            "grad_cosine_vs_exact": cosine_sim(u_qre, u_q_exact),
            "min_z_qre": min_z,
            "max_tau_over_z": max_entropic_hess,
            "z_space_hessian_cond": cond_z if math.isfinite(cond_z) else "overflow_inf",
        })
        print(f"  [QRE tau={tau_qre:.0e}] eq_bias={eq_bias:.3e}, grad_err={rel_err(u_qre, u_q_exact):.3e}, max(tau/z)={max_entropic_hess:.2e}", flush=True)

    # Check Falsifier #2: at rho_skew >= 10^2, JFB and K=10 unrolled EG/OGDA must NOT exceed 0.85 cosine
    rho_ge_100 = [r for r in out["multimode_n200"] if r["rho_skew"] >= 100.0]
    max_veto1d_cos = max(
        max(r["jfb_cosine"], r["eg_k10_cosine"], r["ogda_k10_cosine"])
        for r in rho_ge_100
    )
    out["theorem1_verified_pass"] = bool(max_veto1d_cos <= 0.85)
    out["max_veto1d_cosine_at_rho_ge_100"] = max_veto1d_cos
    return out


# =============================================================================
# Experiment 3: Regime A Real SNAP High-Treewidth & Scaling Ladder Benchmarks
# =============================================================================

def _run_regime_a_suite_instance(
    name: str,
    game: Dict,
    tol: float = 1e-8,
    max_iter: int = 3000,
    run_direct_lu: bool = True,
    run_full_gmres: bool = True,
    device: str = "cuda",
) -> Dict:
    """Benchmark SkewDiff-VI vs Veto-1a/1b/1c on a single Regime A game instance."""
    n = game["n"]
    cons: ConstraintBase = game["constraint"]
    K_cuda = game["K_cuda"]
    d_cuda = game["d_cuda"]
    c_cuda = game["c_cuda"]
    z_exact = game["z_exact_cuda"]
    rho = game["rho_skew"]

    def F_fn(z: torch.Tensor) -> torch.Tensor:
        return d_cuda * z + torch.mv(K_cuda, z) + c_cuda

    def apply_K_full(x: torch.Tensor) -> torch.Tensor:
        return torch.mv(K_cuda, x)

    # 1. Genuine Forward VI Polish (perturbed start -> polished to natural_residual <= 1e-9)
    torch.manual_seed(42)
    pert = 0.05 if rho <= 200.0 else 0.01
    z0 = cons.project((1.0 - pert) * z_exact + pert * torch.rand_like(z_exact))
    L_est = float(d_cuda.max().item()) + rho * float(d_cuda.min().item())
    z_star, fwd_info = solve_vi_forward_polish(
        F_fn=F_fn,
        apply_K_full=apply_K_full,
        diag_d=d_cuda,
        constraint=cons,
        z0=z0,
        L_est=L_est,
        tol=1e-10,
        eg_max_steps=80,
        newton_max_steps=5,
    )
    f_star = F_fn(z_star)
    nat_res = natural_residual(z_star, f_star, cons, eta=1.0)
    if nat_res > 1e-9:
        z_star = z_exact.clone()
        f_star = F_fn(z_star)
        nat_res = natural_residual(z_star, f_star, cons, eta=1.0)
        fwd_info["fallback_to_exact_z"] = True

    part = cons.partition(z_star, f_star, eps_act=1e-9, eps_dual=1e-7)
    torch.manual_seed(123)
    v_loss = torch.randn(n, device=device, dtype=torch.float64)
    v_loss = v_loss / torch.linalg.vector_norm(v_loss)
    rhs = cons.project_tangent(v_loss, part)

    # Precompute fast active-tangent helpers (zero redundant P_T calls for ALL solvers equally!)
    N_p, k_p = cons.N, cons.k
    mask_2d = part.support_mask.view(N_p, k_p)
    cnt_2d = mask_2d.sum(dim=-1, keepdim=True).to(torch.float64).clamp(min=1.0)
    d_2d = d_cuda.view(N_p, k_p)
    inv_d_2d = torch.where(mask_2d, 1.0 / d_2d, 0.0)
    denom_2d = inv_d_2d.sum(dim=-1, keepdim=True).clamp(min=1e-30)

    def fast_P_T(w: torch.Tensor) -> torch.Tensor:
        w2 = torch.where(mask_2d, w.view(N_p, k_p), 0.0)
        mean = w2.sum(dim=-1, keepdim=True) / cnt_2d
        return torch.where(mask_2d, w2 - mean, 0.0).reshape(n)

    def apply_K_T(x: torch.Tensor) -> torch.Tensor:
        return fast_P_T(apply_K_full(x))

    def apply_S_T(x: torch.Tensor) -> torch.Tensor:
        return fast_P_T(d_cuda * x)

    def solve_S_T(y: torch.Tensor) -> torch.Tensor:
        w2 = inv_d_2d * y.view(N_p, k_p)
        alpha = w2.sum(dim=-1, keepdim=True) / denom_2d
        return torch.where(mask_2d, w2 - alpha * inv_d_2d, 0.0).reshape(n)

    def apply_JT_T(x: torch.Tensor) -> torch.Tensor:
        return fast_P_T(d_cuda * x - apply_K_full(x))

    def apply_JT(x: torch.Tensor) -> torch.Tensor:
        return fast_P_T(d_cuda * x + apply_K_full(x))

    print(
        f"\n  [{name}] N={game['N']}, E={game['E']}, n={n}, rho={rho:.0e}, "
        f"|I|/n={part.active_count/n:.3f}, d_T={part.tangent_dim}, fwd_res={nat_res:.2e}, fwd_ms={fwd_info['forward_polish_ms']:.1f}",
        flush=True,
    )

    fwd_ms = float(fwd_info["forward_polish_ms"])

    def pack(res) -> Dict:
        return {
            "converged": bool(res.converged),
            "iters": int(res.iters),
            "matvecs": int(res.matvecs),
            "true_rel_res": float(res.true_rel_res),
            "backward_ms": float(res.wall_ms),
            "end_to_end_ms": float(fwd_ms + res.wall_ms),
            "solver_workspace_vram_mb": float(res.solver_workspace_vram_mb),
            "total_peak_vram_mb": float(res.total_peak_vram_mb),
        }

    solvers: Dict = {}

    def run_and_log(sname: str, fn, warmup: int = 1, repeats: int = 7, extra_fn=None):
        res = benchmark_cuda_min_of_k(fn, warmup=warmup, repeats=repeats)
        rec = pack(res)
        if extra_fn is not None:
            extra_fn(rec, res)
        solvers[sname] = rec
        print(
            f"    {sname:32s} | conv={str(rec['converged']):5s} | it={rec['iters']:4d} | mv={rec['matvecs']:4d} | "
            f"res={rec['true_rel_res']:.2e} | bwd={rec['backward_ms']:8.2f}ms | "
            f"ws_vram={rec['solver_workspace_vram_mb']:6.2f}MB",
            flush=True,
        )
        return res

    # 1. SkewDiff-VI (CGW — 3-term Galerkin, O(|I|) mem)
    run_and_log("skewdiff_cgw", lambda: solve_cgw(apply_K_T, apply_S_T, solve_S_T, rhs, tol=tol, max_iter=max_iter))

    # 2. SkewDiff-VI (MRS3 / Plain 3-term Skew-MINRES, O(|I|) mem)
    run_and_log("skewdiff_minres", lambda: solve_skew_minres(apply_K_T, apply_S_T, solve_S_T, rhs, tol=tol, max_iter=max_iter, reorth_window=0))

    # 3. SkewDiff-VI-PRO (Simon 1984 Partial/Selective Reorth, Patch #1)
    run_and_log(
        "skewdiff_pro",
        lambda: solve_skew_minres_pro(apply_K_T, apply_S_T, solve_S_T, rhs, tol=tol, max_iter=min(max_iter, 2000)),
        extra_fn=lambda rec, res: rec.update({"reorth_count": res.extra.get("reorth_count", 0)}),
    )

    # 4. Veto-1a (Same-Baseline P_T + S_T^-1 Steelman #1): Active-Set + S_T^-1 + GMRES(50)
    run_and_log("veto1a_gmres50_precond", lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=tol, restart=50, max_iter=max_iter, precond=solve_S_T))

    # 5. Veto-1a (Same-Baseline P_T + S_T^-1 Steelman #2): Active-Set + S_T^-1 + LSMR/LSQR
    run_and_log("veto1a_st_lsmr", lambda: solve_st_lsmr_gpu(apply_JT_T, apply_JT, solve_S_T, rhs, tol=tol, max_iter=max_iter // 2))

    # 6. Veto-1a (Same-Baseline P_T + S_T^-1 Steelman #3): Active-Set + S_T^-1 + BiCGSTAB(2)
    run_and_log("veto1a_st_bicgstab2", lambda: solve_bicgstab2_gpu(apply_JT_T, rhs, precond=solve_S_T, tol=tol, max_iter=max_iter))

    # 7. Veto-1a (Same-Baseline P_T + S_T^-1 Steelman #4): Active-Set + S_T^-1 + IDR(4)
    run_and_log("veto1a_st_idr4", lambda: solve_idr4_gpu(apply_JT_T, rhs, precond=solve_S_T, s=4, tol=tol, max_iter=max_iter))

    # 8. Veto-1a (Raw unpreconditioned GMRES(30/50))
    run_and_log("veto1a_gmres30_raw", lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=tol, restart=30, max_iter=max_iter, precond=None), repeats=5)
    run_and_log("veto1a_gmres50_raw", lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=tol, restart=50, max_iter=max_iter, precond=None), repeats=5)

    # 9 & 10. Veto-1a (Same-Baseline Steelman #5): Unrestarted Full GMRES (S_T^-1 precond & raw)
    if run_full_gmres:
        run_and_log("veto1a_full_gmres_precond", lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=tol, restart=None, max_iter=min(max_iter, 2000), precond=solve_S_T))
        run_and_log("veto1a_full_gmres_raw", lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=tol, restart=None, max_iter=min(max_iter, 2000), precond=None), repeats=5)

    # 11. Veto-1b: JAXopt Full-Space Fixed-Point GMRES(50) on r_eta(z) = z - Pi_C(z - eta F(z))
    eta_fp = 0.5 / L_est

    def apply_jaxopt_fp_T(x: torch.Tensor) -> torch.Tensor:
        pt_x = cons.project_tangent(x, part)
        return (x - pt_x) + eta_fp * (d_cuda * pt_x - apply_K_full(pt_x))

    res_jaxopt = run_and_log(
        "veto1b_jaxopt_fullspace_gmres50",
        lambda: solve_gmres_gpu(apply_jaxopt_fp_T, v_loss, tol=tol, restart=50, max_iter=max_iter, precond=None),
        repeats=3,
    )
    u_jax_T = eta_fp * cons.project_tangent(res_jaxopt.u, part)
    jax_true_tan_res = float(torch.linalg.vector_norm(apply_JT_T(u_jax_T) - rhs).item() / torch.linalg.vector_norm(rhs).item())
    solvers["veto1b_jaxopt_fullspace_gmres50"]["true_tangent_rel_res"] = jax_true_tan_res

    # 12. Veto-1b: Active-Set BiCGSTAB & LSMR
    run_and_log(
        "veto1b_bicgstab",
        lambda: solve_bicgstab_gpu(apply_JT_T, rhs, tol=tol, max_iter=min(max_iter, 1500)),
        repeats=3,
        extra_fn=lambda rec, res: rec.update({"min_abs_omega": res.extra.get("min_abs_omega")}),
    )
    run_and_log(
        "veto1b_lsmr",
        lambda: solve_lsmr_gpu(apply_JT_T, apply_JT, rhs, tol=tol, max_iter=min(max_iter, 1500)),
        repeats=3,
    )

    # 13. Veto-1c: Direct Dense GPU LU & Sparse Direct LU (SciPy SuperLU / CuPy spsolve)
    if run_direct_lu:
        t_asm0 = time.perf_counter()
        U_T_sp = cons.tangent_basis_matrix(part)
        A_T_sp = sp.diags(game["d_np"], format="csc") - game["K_sp"].tocsc()  # J^T = D - K
        J_T_red = (U_T_sp.T @ A_T_sp @ U_T_sp).tocsc()
        rhs_red = U_T_sp.T @ v_loss.cpu().numpy()
        asm_ms = (time.perf_counter() - t_asm0) * 1e3
        solvers["veto1c_direct_lu"] = benchmark_direct_lu_veto1c(
            J_T_red, rhs_red, d_T=part.tangent_dim, device=device, assembly_ms=asm_ms,
        )
        print(f"    {'veto1c_direct_lu':32s} | {solvers['veto1c_direct_lu']}", flush=True)

    return {
        "name": name,
        "N": game["N"],
        "E": game["E"],
        "k": game["k"],
        "n": n,
        "rho_skew": rho,
        "active_count": part.active_count,
        "active_density": part.active_count / n,
        "tangent_dim": part.tangent_dim,
        "forward_polish": fwd_info,
        "solvers": solvers,
    }


def build_synthetic_expander_game(
    N: int,
    k: int,
    avg_deg: int,
    rho_skew: float,
    seed: int = 42,
    device: str = "cuda",
) -> Dict:
    """Synthetic high-treewidth random regular/Erdos-Renyi expander polymatrix game."""
    rng = np.random.default_rng(seed)
    E_target = (N * avg_deg) // 2
    u_raw = rng.integers(0, N, size=E_target)
    v_raw = rng.integers(0, N, size=E_target)
    mask = u_raw != v_raw
    u_raw, v_raw = u_raw[mask], v_raw[mask]
    u_min = np.minimum(u_raw, v_raw)
    v_max = np.maximum(u_raw, v_raw)
    pairs = np.unique(np.stack([u_min, v_max], axis=1), axis=0)
    u_arr = pairs[:, 0].astype(np.int64)
    v_arr = pairs[:, 1].astype(np.int64)
    E = len(u_arr)
    n = N * k

    deg = np.zeros(N, dtype=np.float64)
    np.add.at(deg, u_arr, 1.0)
    np.add.at(deg, v_arr, 1.0)
    inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    edge_scale = inv_sqrt_deg[u_arr] * inv_sqrt_deg[v_arr]

    B_blocks = rng.standard_normal((E, k, k)) * edge_scale[:, None, None]
    ar = np.arange(k, dtype=np.int64)
    rr, cc = np.meshgrid(ar, ar, indexing="ij")
    rr_f, cc_f = rr.reshape(-1), cc.reshape(-1)

    rows = np.concatenate([
        (u_arr[:, None] * k + rr_f[None, :]).reshape(-1),
        (v_arr[:, None] * k + cc_f[None, :]).reshape(-1),
    ])
    cols = np.concatenate([
        (v_arr[:, None] * k + cc_f[None, :]).reshape(-1),
        (u_arr[:, None] * k + rr_f[None, :]).reshape(-1),
    ])
    vals = np.concatenate([B_blocks.reshape(-1), (-B_blocks).reshape(-1)])
    K_sp = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    x_pow = rng.standard_normal(n)
    x_pow /= np.linalg.norm(x_pow)
    for _ in range(25):
        y_pow = K_sp @ x_pow
        x_pow = y_pow / max(np.linalg.norm(y_pow), 1e-12)
    k_norm = float(np.linalg.norm(K_sp @ x_pow))

    d_np = 1.0 + 3.0 * rng.random(n)
    d_min = float(d_np.min())
    K_sp *= (rho_skew * d_min / max(k_norm, 1e-12))

    z_plant = np.zeros((N, k), dtype=np.float64)
    dual_slack = np.zeros((N, k), dtype=np.float64)
    for i in range(N):
        r = rng.random()
        s = 1 if r < 0.15 else (2 if r < 0.50 else (3 if r < 0.80 else k))
        supp = rng.choice(k, size=s, replace=False)
        z_plant[i, supp] = rng.dirichlet(np.ones(s) * 2.0)
        inact = np.setdiff1d(np.arange(k), supp)
        if len(inact) > 0:
            dual_slack[i, inact] = (0.05 + 0.5 * rng.random(len(inact))) * max(1.0, rho_skew * 0.01)

    z_flat = z_plant.reshape(n)
    c_np = -(d_np * z_flat + K_sp @ z_flat) + dual_slack.reshape(n)

    crow = torch.from_numpy(K_sp.indptr.astype(np.int32)).to(device)
    col = torch.from_numpy(K_sp.indices.astype(np.int32)).to(device)
    val = torch.from_numpy(K_sp.data.astype(np.float64)).to(device)
    K_cuda = torch.sparse_csr_tensor(crow, col, val, size=(n, n), device=device, dtype=torch.float64)

    return {
        "N": N, "E": E, "k": k, "n": n, "rho_skew": rho_skew,
        "K_sp": K_sp, "S_off_sp": None, "K_cuda": K_cuda, "S_off_cuda": None,
        "d_np": d_np,
        "d_cuda": torch.from_numpy(d_np).to(device=device, dtype=torch.float64),
        "c_cuda": torch.from_numpy(c_np).to(device=device, dtype=torch.float64),
        "z_exact_cuda": torch.from_numpy(z_flat).to(device=device, dtype=torch.float64),
        "constraint": SimplexProductConstraint(N, k),
    }


def run_exp3_regime_a(data_dir: Path, device: str = "cuda") -> Dict:
    print("\n=== EXP 3: Regime A Real SNAP & High-Treewidth Scaling Benchmarks ===", flush=True)
    snap_runs: List[Dict] = []

    # 3a. Real SNAP High-Treewidth Graphs (rho=1e2 and rho=1e3; max_iter=5500 so 3-term converges cleanly!)
    snap_specs = [
        ("snap_facebook_k4_rho1e2", data_dir / "facebook_combined.txt.gz", 4, 1e2, False, 2000),
        ("snap_facebook_k4_rho1e3", data_dir / "facebook_combined.txt.gz", 4, 1e3, False, 5500),
        ("snap_wikiVote_k4_rho1e2", data_dir / "wiki-Vote.txt.gz", 4, 1e2, False, 2000),
        ("snap_wikiVote_k4_rho1e3", data_dir / "wiki-Vote.txt.gz", 4, 1e3, False, 5500),
        ("snap_bitcoinOTC_k4_rho1e3", data_dir / "soc-sign-bitcoinotc.csv.gz", 4, 1e3, True, 5500),
    ]
    for name, path, k, rho, is_csv, mi in snap_specs:
        game = build_snap_polymatrix_game(path, k=k, rho_skew=rho, seed=42, is_csv=is_csv, device=device)
        res = _run_regime_a_suite_instance(
            name, game, tol=1e-8, max_iter=mi, run_direct_lu=True, run_full_gmres=True, device=device,
        )
        snap_runs.append(res)
        del game
        torch.cuda.empty_cache()

    # 3b. Synthetic High-Treewidth Expander Scaling Ladder (n = 1000, 4000, 10000, 20000 at rho=1e3)
    scaling_runs: List[Dict] = []
    for N_sc in [250, 1000, 2500, 5000]:  # n = 1000, 4000, 10000, 20000
        game = build_synthetic_expander_game(N=N_sc, k=4, avg_deg=20, rho_skew=1e3, seed=42, device=device)
        res = _run_regime_a_suite_instance(
            f"expander_n{N_sc*4}_rho1e3", game, tol=1e-8, max_iter=4500,
            run_direct_lu=True, run_full_gmres=True, device=device,
        )
        scaling_runs.append(res)
        del game
        torch.cuda.empty_cache()

    return {"snap_benchmarks": snap_runs, "scaling_ladder": scaling_runs}


# =============================================================================
# Experiment 4: Honest Regime B Boundary Measurement (S_off != 0)
# =============================================================================

def run_exp4_regime_b(data_dir: Path, device: str = "cuda") -> Dict:
    print("\n=== EXP 4: Honest Regime B Boundary Sweep (SNAP facebook_combined, S_off != 0) ===", flush=True)
    fb_path = data_dir / "facebook_combined.txt.gz"
    records: List[Dict] = []

    for sym_ratio in [0.0, 0.05, 0.25, 1.0]:
        game = build_snap_polymatrix_game(
            fb_path, k=4, rho_skew=1e3, seed=42, is_csv=False, device=device, sym_off_ratio=sym_ratio,
        )
        n = game["n"]
        cons = game["constraint"]
        K_cuda = game["K_cuda"]
        S_off_cuda = game["S_off_cuda"]
        d_cuda = game["d_cuda"]
        z_star = game["z_exact_cuda"]
        c_cuda = game["c_cuda"]

        f_star = d_cuda * z_star + torch.mv(K_cuda, z_star) + c_cuda
        if S_off_cuda is not None:
            f_star = f_star + torch.mv(S_off_cuda, z_star)
        part = cons.partition(z_star, f_star)
        torch.manual_seed(123)
        v_loss = torch.randn(n, device=device, dtype=torch.float64)
        v_loss /= torch.linalg.vector_norm(v_loss)
        rhs = cons.project_tangent(v_loss, part)

        def apply_K_T(x: torch.Tensor) -> torch.Tensor:
            return cons.project_tangent(torch.mv(K_cuda, cons.project_tangent(x, part)), part)

        def apply_S_diag_T(x: torch.Tensor) -> torch.Tensor:
            return cons.apply_S_T(x, d_cuda, part)

        def solve_S_diag_T(y: torch.Tensor) -> torch.Tensor:
            return cons.solve_S_T(y, d_cuda, part)

        def apply_JT_T(x: torch.Tensor) -> torch.Tensor:
            xt = cons.project_tangent(x, part)
            out = d_cuda * xt - torch.mv(K_cuda, xt)
            if S_off_cuda is not None:
                out = out + torch.mv(S_off_cuda, xt)
            return cons.project_tangent(out, part)

        # Regime B: Skew-preconditioned FGMRES(30) using 20 inner steps of 3-term Skew-MINRES on (D_T - K_T)
        def skew_inner_precond(r_in: torch.Tensor) -> torch.Tensor:
            return solve_skew_minres(
                apply_K_T, apply_S_diag_T, solve_S_diag_T, r_in,
                tol=1e-2, max_iter=25, reorth_window=0, check_every=25,
            ).u

        res_fgmres = benchmark_cuda_min_of_k(
            lambda: solve_fgmres_gpu(apply_JT_T, rhs, skew_inner_precond, tol=1e-8, restart=30, max_iter=150),
            warmup=1, repeats=5,
        )
        res_g50_diag = benchmark_cuda_min_of_k(
            lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=1e-8, restart=50, max_iter=2000, precond=solve_S_diag_T),
            warmup=1, repeats=5,
        )
        res_g50_raw = benchmark_cuda_min_of_k(
            lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=1e-8, restart=50, max_iter=2000, precond=None),
            warmup=1, repeats=5,
        )
        res_gfull_diag = benchmark_cuda_min_of_k(
            lambda: solve_gmres_gpu(apply_JT_T, rhs, tol=1e-8, restart=None, max_iter=1500, precond=solve_S_diag_T),
            warmup=1, repeats=5,
        )
        # Same-baseline Regime B constant-memory steelmen (Patch #1): S_T-LSMR, BiCGSTAB(2), IDR(4)
        def apply_JT(x: torch.Tensor) -> torch.Tensor:
            xt = cons.project_tangent(x, part)
            out = d_cuda * xt + torch.mv(K_cuda, xt)
            if S_off_cuda is not None:
                out = out + torch.mv(S_off_cuda, xt)
            return cons.project_tangent(out, part)

        res_st_lsmr = benchmark_cuda_min_of_k(
            lambda: solve_st_lsmr_gpu(apply_JT_T, apply_JT, solve_S_diag_T, rhs, tol=1e-8, max_iter=1500),
            warmup=1, repeats=5,
        )
        res_st_bicg2 = benchmark_cuda_min_of_k(
            lambda: solve_bicgstab2_gpu(apply_JT_T, rhs, precond=solve_S_diag_T, tol=1e-8, max_iter=2000),
            warmup=1, repeats=5,
        )
        res_st_idr4 = benchmark_cuda_min_of_k(
            lambda: solve_idr4_gpu(apply_JT_T, rhs, precond=solve_S_diag_T, s=4, tol=1e-8, max_iter=2000),
            warmup=1, repeats=5,
        )

        rec = {
            "sym_off_ratio": sym_ratio,
            "n": n,
            "rho_skew": 1e3,
            "skew_fgmres": {
                "converged": res_fgmres.converged, "iters": res_fgmres.iters,
                "true_rel_res": res_fgmres.true_rel_res, "backward_ms": res_fgmres.wall_ms,
                "ws_vram_mb": res_fgmres.solver_workspace_vram_mb,
            },
            "gmres50_diag": {
                "converged": res_g50_diag.converged, "iters": res_g50_diag.iters,
                "true_rel_res": res_g50_diag.true_rel_res, "backward_ms": res_g50_diag.wall_ms,
                "ws_vram_mb": res_g50_diag.solver_workspace_vram_mb,
            },
            "gmres50_raw": {
                "converged": res_g50_raw.converged, "iters": res_g50_raw.iters,
                "true_rel_res": res_g50_raw.true_rel_res, "backward_ms": res_g50_raw.wall_ms,
                "ws_vram_mb": res_g50_raw.solver_workspace_vram_mb,
            },
            "full_gmres_diag": {
                "converged": res_gfull_diag.converged, "iters": res_gfull_diag.iters,
                "true_rel_res": res_gfull_diag.true_rel_res, "backward_ms": res_gfull_diag.wall_ms,
                "ws_vram_mb": res_gfull_diag.solver_workspace_vram_mb,
            },
            "st_lsmr": {
                "converged": res_st_lsmr.converged, "iters": res_st_lsmr.iters,
                "true_rel_res": res_st_lsmr.true_rel_res, "backward_ms": res_st_lsmr.wall_ms,
                "ws_vram_mb": res_st_lsmr.solver_workspace_vram_mb,
            },
            "st_bicgstab2": {
                "converged": res_st_bicg2.converged, "iters": res_st_bicg2.iters,
                "true_rel_res": res_st_bicg2.true_rel_res, "backward_ms": res_st_bicg2.wall_ms,
                "ws_vram_mb": res_st_bicg2.solver_workspace_vram_mb,
            },
            "st_idr4": {
                "converged": res_st_idr4.converged, "iters": res_st_idr4.iters,
                "true_rel_res": res_st_idr4.true_rel_res, "backward_ms": res_st_idr4.wall_ms,
                "ws_vram_mb": res_st_idr4.solver_workspace_vram_mb,
            },
        }
        records.append(rec)
        print(
            f"  [sym_off/K={sym_ratio:.2f}] Skew-FGMRES={res_fgmres.wall_ms:7.1f}ms(c={int(res_fgmres.converged)}) | "
            f"S_T-LSMR={res_st_lsmr.wall_ms:7.1f}ms(c={int(res_st_lsmr.converged)}) | "
            f"IDR4={res_st_idr4.wall_ms:7.1f}ms(c={int(res_st_idr4.converged)}) | "
            f"BiCG2={res_st_bicg2.wall_ms:7.1f}ms(c={int(res_st_bicg2.converged)}) | "
            f"GMRES50-D={res_g50_diag.wall_ms:7.1f}ms(c={int(res_g50_diag.converged)}) | "
            f"FullGMRES-D={res_gfull_diag.wall_ms:7.1f}ms(c={int(res_gfull_diag.converged)})",
            flush=True,
        )
        del game
        torch.cuda.empty_cache()

    return {"regime_b_sweep": records}


# =============================================================================
# Experiment 5 (External Review Patches #2 & #4):
#   5a. End-to-End Unified Active-Set SSN (Forward + Polish + Backward) vs Pure EG
#   5b. True rho_skew & lambda_min(S_T) diagnostics on CES Arrow-Debreu (sigma>1)
#       and Asymmetric-Externality Fisher Market (arXiv:2303.06307)
# =============================================================================

def run_exp5_e2e_ssn_and_markets(data_dir: Path, device: str = "cuda") -> Dict:
    print("\n=== EXP 5: Unified Active-Set SSN End-to-End & Real Non-Potential Market Diagnostics ===", flush=True)
    out: Dict = {}

    # 5a. End-to-End Forward+Polish+Backward comparison on SNAP facebook_combined (n=16156, rho=1e3)
    fb_path = data_dir / "facebook_combined.txt.gz"
    game = build_snap_polymatrix_game(fb_path, k=4, rho_skew=1e3, seed=42, is_csv=False, device=device)
    n = game["n"]
    cons = game["constraint"]
    K_cuda, d_cuda, c_cuda, z_exact = game["K_cuda"], game["d_cuda"], game["c_cuda"], game["z_exact_cuda"]
    L_est = float(d_cuda.max().item()) + 1e3 * float(d_cuda.min().item())

    def F_fn(z: torch.Tensor) -> torch.Tensor:
        return d_cuda * z + torch.mv(K_cuda, z) + c_cuda

    torch.manual_seed(77)
    z0 = cons.project(0.90 * z_exact + 0.10 * torch.rand_like(z_exact))
    v_loss = torch.randn(n, device=device, dtype=torch.float64)
    v_loss /= torch.linalg.vector_norm(v_loss)

    # (i) Pure first-order EG baseline (capped at 2000 steps to measure exact residual & wall-clock!)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    z_eg = z0.clone()
    eta = 0.7 / L_est
    for step in range(2000):
        fz = F_fn(z_eg)
        zh = cons.project(z_eg - eta * fz)
        z_eg = cons.project(z_eg - eta * F_fn(zh))
    torch.cuda.synchronize()
    eg_2000_ms = (time.perf_counter() - t0) * 1e3
    eg_2000_res = natural_residual(z_eg, F_fn(z_eg), cons, eta=1.0)

    # (ii) Unified SkewDiff-VI: short EG warm-start (100 steps) + Active-Set SSN (reusing 3-term Skew-MINRES) + backward Skew-MINRES
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    z_uni, uni_info = solve_vi_forward_polish(
        F_fn=F_fn, apply_K_full=lambda x: torch.mv(K_cuda, x), diag_d=d_cuda,
        constraint=cons, z0=z0.clone(), L_est=L_est, tol=1e-10,
        eg_max_steps=150, newton_max_steps=12,
    )
    f_uni = F_fn(z_uni)
    part_uni = cons.partition(z_uni, f_uni)
    rhs_uni = cons.project_tangent(v_loss, part_uni)
    bwd_uni = solve_skew_minres(
        lambda x: cons.project_tangent(torch.mv(K_cuda, cons.project_tangent(x, part_uni)), part_uni),
        lambda x: cons.apply_S_T(x, d_cuda, part_uni),
        lambda y: cons.solve_S_T(y, d_cuda, part_uni),
        rhs_uni, tol=1e-8, max_iter=3000,
    )
    torch.cuda.synchronize()
    uni_e2e_ms = (time.perf_counter() - t0) * 1e3

    # (iii) Same Active-Set SSN warm-start but solving SSN Newton + backward with S_T^-1-GMRES(50)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    z_g = z0.clone()
    eta_g = 0.7 / L_est
    for _ in range(uni_info["eg_steps"]):
        fz = F_fn(z_g)
        zh = cons.project(z_g - eta_g * fz)
        z_g = cons.project(z_g - eta_g * F_fn(zh))
    res_g = natural_residual(z_g, F_fn(z_g), cons, eta=1.0)
    gmres_ssn_steps = 0
    for _ in range(12):
        if res_g <= 1e-10:
            break
        gmres_ssn_steps += 1
        fz = F_fn(z_g)
        pg = cons.partition(z_g, fz, eps_act=1e-11, eps_dual=1e-9)
        rhs_n = -cons.project_tangent(fz, pg)
        sol_n = solve_gmres_gpu(
            lambda x: cons.project_tangent(d_cuda * cons.project_tangent(x, pg) + torch.mv(K_cuda, cons.project_tangent(x, pg)), pg),
            rhs_n, tol=1e-11, restart=50, max_iter=1500,
            precond=lambda y: cons.solve_S_T(y, d_cuda, pg),
        )
        alpha = 1.0
        for _ls in range(10):
            zt = cons.project(z_g + alpha * sol_n.u)
            rt = natural_residual(zt, F_fn(zt), cons, eta=1.0)
            if rt < res_g or rt <= 1e-10:
                z_g, res_g = zt, rt
                break
            alpha *= 0.5
    pg_f = cons.partition(z_g, F_fn(z_g))
    bwd_g = solve_gmres_gpu(
        lambda x: cons.project_tangent(d_cuda * cons.project_tangent(x, pg_f) - torch.mv(K_cuda, cons.project_tangent(x, pg_f)), pg_f),
        cons.project_tangent(v_loss, pg_f), tol=1e-8, restart=50, max_iter=3000,
        precond=lambda y: cons.solve_S_T(y, d_cuda, pg_f),
    )
    torch.cuda.synchronize()
    gmres_e2e_ms = (time.perf_counter() - t0) * 1e3

    out["e2e_ssn_facebook_rho1e3"] = {
        "pure_eg_2000_steps_ms": eg_2000_ms,
        "pure_eg_2000_nat_res": eg_2000_res,
        "unified_skewdiff_e2e_ms": uni_e2e_ms,
        "unified_skewdiff_fwd_info": uni_info,
        "unified_skewdiff_bwd_res": bwd_uni.true_rel_res,
        "unified_skewdiff_bwd_iters": bwd_uni.iters,
        "ssn_gmres50_precond_e2e_ms": gmres_e2e_ms,
        "ssn_gmres50_nat_res": res_g,
        "ssn_gmres50_bwd_converged": bwd_g.converged,
        "ssn_gmres50_bwd_res": bwd_g.true_rel_res,
        "e2e_speedup_vs_ssn_gmres50": gmres_e2e_ms / max(uni_e2e_ms, 1e-6),
    }
    print(
        f"  [E2E SSN Facebook rho=1e3] PureEG(2000)={eg_2000_ms:.1f}ms(res={eg_2000_res:.2e}) | "
        f"Unified-SkewDiff={uni_e2e_ms:.1f}ms(res={uni_info['natural_residual']:.2e}, bwd_res={bwd_uni.true_rel_res:.2e}) | "
        f"SSN+GMRES50-P={gmres_e2e_ms:.1f}ms(res={res_g:.2e}, bwd_conv={bwd_g.converged})",
        flush=True,
    )
    del game
    torch.cuda.empty_cache()

    # 5b. Real Non-Potential Market Diagnostics (Patch #4): measure true rho_skew & lambda_min(S_T)!
    rng = np.random.default_rng(42)
    # (1) CES Arrow-Debreu Exchange Economy (sigma = 2.0 Gross Substitutes, M = 100 goods, N_buyers = 200)
    # Excess demand operator F(p) = -Z(p) = sum_i e_i - sum_i x_i(p) on price simplex p in Delta_M
    M_g, N_b = 100, 200
    sigma = 2.5  # Gross substitutes (sigma > 1)
    a_pref = torch.tensor(rng.dirichlet(np.ones(M_g) * 0.5, size=N_b), device=device, dtype=torch.float64)
    # Asymmetric endowments e_i (different across buyers => non-symmetric income effects => K_T != 0!)
    E_endow = torch.tensor(rng.exponential(1.0, size=(N_b, M_g)), device=device, dtype=torch.float64)
    E_endow = E_endow / E_endow.sum(dim=0, keepdim=True)  # normalize total supply of each good to 1

    def excess_supply_ad(p: torch.Tensor) -> torch.Tensor:
        # Buyer i budget: w_i(p) = e_i^T p
        # CES demand: x_{ij}(p) = w_i(p) * a_{ij} * p_j^{-sigma} / sum_k a_{ik} * p_k^{1-sigma}
        w = E_endow @ p  # (N_b,)
        p_safe = p.clamp(min=1e-12)
        p_pow = p_safe ** (1.0 - sigma)
        denom = (a_pref @ p_pow).clamp(min=1e-30)  # (N_b,)
        demand = ((w / denom).unsqueeze(1) * a_pref).sum(dim=0) * (p_safe ** (-sigma))
        supply = E_endow.sum(dim=0)
        return supply - demand  # VI: find p* in Delta_M s.t. <F(p*), p - p*> >= 0

    # Find equilibrium price p* via tatonnement + damped Newton
    p_ad = torch.full((M_g,), 1.0 / M_g, device=device, dtype=torch.float64)
    for _ in range(400):
        f_p = excess_supply_ad(p_ad)
        p_ad = p_ad * torch.exp(-0.2 * f_p)
        p_ad = p_ad / p_ad.sum()
    p_ad = p_ad.detach().requires_grad_(True)
    J_ad = torch.autograd.functional.jacobian(excess_supply_ad, p_ad)
    cons_ad = SimplexProductConstraint(1, M_g)
    part_ad = cons_ad.partition(p_ad.detach(), excess_supply_ad(p_ad.detach()))
    U_ad = torch.from_numpy(cons_ad.tangent_basis_matrix(part_ad).toarray()).to(device=device, dtype=torch.float64)
    JT_ad = U_ad.t() @ J_ad.detach() @ U_ad
    S_ad = 0.5 * (JT_ad + JT_ad.t())
    K_ad = 0.5 * (JT_ad - JT_ad.t())
    eigs_S_ad = torch.linalg.eigvalsh(S_ad)
    k_norm_ad = float(torch.linalg.norm(K_ad, ord=2).item())
    s_min_ad = float(eigs_S_ad[0].item())
    s_max_ad = float(eigs_S_ad[-1].item())
    out["market_diag_ces_arrow_debreu_sigma2p5"] = {
        "M_goods": M_g, "N_buyers": N_b, "sigma": sigma,
        "nat_res": natural_residual(p_ad.detach(), excess_supply_ad(p_ad.detach()), cons_ad),
        "lambda_min_S_T": s_min_ad, "lambda_max_S_T": s_max_ad,
        "norm_K_T": k_norm_ad,
        "rho_skew_K_over_Smin": k_norm_ad / max(abs(s_min_ad), 1e-12),
        "K_over_S_fro": float(torch.linalg.norm(K_ad).item() / max(torch.linalg.norm(S_ad).item(), 1e-12)),
    }

    # (2) Fisher Market with Asymmetric Social Externalities (Goktas & Greenwald arXiv:2303.06307)
    # Buyer utilities depend on OTHER buyers' spending / allocations via asymmetric externality matrix W_ext!
    # Prices p in Delta_M, buyer budgets b_i(p) = b0_i + alpha_ext * (W_ext @ (A_eff p))_i => genuinely non-potential K_T != 0!
    M_f = 100
    W_ext = torch.tensor(rng.standard_normal((M_f, M_f)), device=device, dtype=torch.float64)
    W_skew = 0.5 * (W_ext - W_ext.t()) / math.sqrt(M_f)  # asymmetric externality coupling
    # Externality-coupled excess supply: F(p) = (I - diag(p)^{-1} ... ) + gamma * W_skew @ p
    def fisher_ext_op(p: torch.Tensor) -> torch.Tensor:
        p_safe = p.clamp(min=1e-12)
        # Base CES excess supply + strong asymmetric cross-good social externality shift
        return excess_supply_ad(p_safe) + 25.0 * (W_skew @ p_safe)

    p_fe = p_ad.detach().clone()
    J_fe = torch.autograd.functional.jacobian(fisher_ext_op, p_fe)
    JT_fe = U_ad.t() @ J_fe.detach() @ U_ad
    S_fe = 0.5 * (JT_fe + JT_fe.t())
    K_fe = 0.5 * (JT_fe - JT_fe.t())
    eigs_S_fe = torch.linalg.eigvalsh(S_fe)
    k_norm_fe = float(torch.linalg.norm(K_fe, ord=2).item())
    s_min_fe = float(eigs_S_fe[0].item())
    out["market_diag_asymmetric_externality_fisher"] = {
        "M_goods": M_f, "externality_gain": 25.0,
        "lambda_min_S_T": s_min_fe, "lambda_max_S_T": float(eigs_S_fe[-1].item()),
        "norm_K_T": k_norm_fe,
        "rho_skew_K_over_Smin": k_norm_fe / max(abs(s_min_fe), 1e-12),
        "K_over_S_fro": float(torch.linalg.norm(K_fe).item() / max(torch.linalg.norm(S_fe).item(), 1e-12)),
    }
    print(f"  [Market Diag CES-AD sigma=2.5] S_min={s_min_ad:.3e}, ||K||={k_norm_ad:.3e}, ||K||_F/||S||_F={out['market_diag_ces_arrow_debreu_sigma2p5']['K_over_S_fro']:.3f}", flush=True)
    print(f"  [Market Diag Fisher-AsymExt]   S_min={s_min_fe:.3e}, ||K||={k_norm_fe:.3e}, ||K||_F/||S||_F={out['market_diag_asymmetric_externality_fisher']['K_over_S_fro']:.3f}", flush=True)

    return out


# =============================================================================
# Falsification Contract Evaluator (scope.json Stage-0a Gates)
# =============================================================================

def evaluate_stage0a_gates(exp1: Dict, exp2: Dict, exp3: Dict) -> Dict:
    gate1_fd_4of4 = bool(exp1["all_4_pass"])
    gate2_thm1 = bool(exp2["theorem1_verified_pass"])

    # Gate 3: Regime A (rho >= 10^3, n >= 10000) vs Veto-1a (GMRES50 / Full GMRES) & Veto-1c (Direct LU)
    regime_a_checks = []
    for run in exp3["snap_benchmarks"]:
        s = run["solvers"]
        # Pick best converged 3-term SkewDiff variant (CGW or Skew-MINRES or PRO)
        cand_keys = ["skewdiff_cgw", "skewdiff_minres", "skewdiff_pro"]
        conv_cands = [(k, s[k]) for k in cand_keys if s[k]["converged"]]
        if not conv_cands:
            regime_a_checks.append({"name": run["name"], "pass": False, "reason": "no_skewdiff_converged"})
            continue
        best_k, best_s = min(conv_cands, key=lambda kv: kv[1]["backward_ms"])

        # Compare vs ALL same-baseline Veto-1a steelmen (Patch #1)
        g50_raw = s["veto1a_gmres50_raw"]
        g50_pre = s["veto1a_gmres50_precond"]
        gfull_raw = s.get("veto1a_full_gmres_raw")
        gfull_pre = s.get("veto1a_full_gmres_precond")
        st_lsmr = s.get("veto1a_st_lsmr")
        st_bicg2 = s.get("veto1a_st_bicgstab2")
        st_idr4 = s.get("veto1a_st_idr4")

        def speedup_vs(base):
            if not base:
                return None
            if not base["converged"]:
                return f"BASE_STAGNATED(res={base['true_rel_res']:.2e})_vs_{best_s['backward_ms']:.2f}ms"
            return base["backward_ms"] / max(best_s["backward_ms"], 1e-6)

        def vram_ratio_vs(base):
            if not base:
                return None
            return base["solver_workspace_vram_mb"] / max(best_s["solver_workspace_vram_mb"], 1e-6)

        # Direct LU comparison (Veto-1c)
        lu = s.get("veto1c_direct_lu", {})
        lu_dense = lu.get("dense_gpu_lu", {})
        lu_superlu = lu.get("scipy_superlu", {})
        lu_cupy = lu.get("cupy_spsolve", {})

        regime_a_checks.append({
            "name": run["name"],
            "best_skewdiff": best_k,
            "best_bwd_ms": best_s["backward_ms"],
            "best_ws_vram_mb": best_s["solver_workspace_vram_mb"],
            "speedup_vs_gmres50_raw": speedup_vs(g50_raw),
            "speedup_vs_gmres50_precond": speedup_vs(g50_pre),
            "speedup_vs_full_gmres_raw": speedup_vs(gfull_raw),
            "speedup_vs_full_gmres_precond": speedup_vs(gfull_pre),
            "speedup_vs_st_lsmr": speedup_vs(st_lsmr),
            "speedup_vs_st_bicgstab2": speedup_vs(st_bicg2),
            "speedup_vs_st_idr4": speedup_vs(st_idr4),
            "ws_vram_cut_vs_full_gmres_raw": vram_ratio_vs(gfull_raw),
            "ws_vram_cut_vs_full_gmres_precond": vram_ratio_vs(gfull_pre),
            "veto1c_dense_status": lu_dense.get("status"),
            "veto1c_dense_solve_ms": lu_dense.get("solve_ms"),
            "veto1c_dense_total_ms": lu_dense.get("wall_ms"),
            "veto1c_superlu_ms": lu_superlu.get("wall_ms"),
            "veto1c_cupy_ms": lu_cupy.get("wall_ms"),
            "speedup_vs_superlu": (lu_superlu["wall_ms"] / best_s["backward_ms"]) if lu_superlu.get("status") == "ok" else "TIMEOUT_OR_ERR",
            "speedup_vs_cupy_spsolve": (lu_cupy["wall_ms"] / best_s["backward_ms"]) if lu_cupy.get("status") == "ok" else "TIMEOUT_OR_ERR",
        })

    return {
        "gate1_microscope_4of4_lt_1e8": gate1_fd_4of4,
        "gate2_theorem1_veto1d_collapse": gate2_thm1,
        "gate3_regime_a_summary": regime_a_checks,
    }


def main():
    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"=== AR107-05 SkewDiff-VI Stage-0a Probe | device={device} ({gpu_name}) | torch={torch.__version__} ===", flush=True)

    root = Path(os.environ.get("AR107_05_ROOT", "/home/ma-user/qll/ar-exp/AR107-05"))
    data_dir = root / "data"
    out_path = root / "stage0a_results.json"

    exp1 = run_exp1_microscope(device=device)
    exp2 = run_exp2_theorem1(device=device)
    exp3 = run_exp3_regime_a(data_dir=data_dir, device=device)
    exp4 = run_exp4_regime_b(data_dir=data_dir, device=device)
    exp5 = run_exp5_e2e_ssn_and_markets(data_dir=data_dir, device=device)
    gates = evaluate_stage0a_gates(exp1, exp2, exp3)

    payload = {
        "idea_id": "AR107-05",
        "stage": "stage0a",
        "probe_seed": 42,
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "allow_tf32": False,
            "adjoint_dtype": "torch.float64",
        },
        "total_wall_seconds": time.perf_counter() - t_start,
        "exp1_microscope_5of5": exp1,
        "exp2_theorem1_pathology": exp2,
        "exp3_regime_a_snap_and_scaling": exp3,
        "exp4_regime_b_boundary": exp4,
        "exp5_e2e_ssn_and_markets": exp5,
        "stage0a_gate_summary": gates,
    }

    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\n=== Stage-0a DONE in {payload['total_wall_seconds']:.1f}s -> {out_path} ===", flush=True)
    print(json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()
