"""
AR103-09 (BasePoly-GPU) — Stage-0a Part 0 Verification, Kernel Microbenchmark
and Front-Line Algorithm Steelman Showdown.

Saves raw JSON evidence to results/part0_checks.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import clarabel
import numpy as np
import scipy.optimize
import scipy.sparse as sp
import torch
import torchisotonic
import torchsort

from basepoly_gpu import (
    CUT_LOG_ASYM,
    CUT_SQRT_ASYM,
    CUT_SQRT_SYM,
    CUT_UNIT,
    CSRHypergraph,
    _cut_delta_cpu,
    check_base_polytope_kkt_2k,
    cpu_incidence_rcdm_qdsfm_numba,
    cpu_mnp_single_numba,
    cpu_proj_csr_numba,
    launch_mnp_warp_gpu,
    solve_dual_fista,
    solve_inc_hdrs,
    solve_pdhg_family,
)


# ============================================================================
# Helper: Explicit 2^k Clarabel QP (QDSFM) & HiGHS LP (DSFM) Exact Solvers
# ============================================================================

def _build_explicit_base_polytope_constraints(
    edges: List[np.ndarray],
    weights: np.ndarray,
    cut_type: int,
) -> Tuple[sp.csc_matrix, np.ndarray, int, int]:
    """Build explicit A_eq y = b_eq and A_ub y <= b_ub for all 2^{k_r} subsets (k_r <= 10)."""
    nnz = sum(len(e) for e in edges)
    eq_rows, eq_cols, eq_vals, eq_rhs = [], [], [], []
    ub_rows, ub_cols, ub_vals, ub_rhs = [], [], [], []
    eq_r = 0
    ub_r = 0
    offset = 0
    for r, e in enumerate(edges):
        k = len(e)
        wr = float(weights[r])
        # Precompute g(j) for j=0..k
        g = np.zeros(k + 1, dtype=np.float64)
        for j in range(1, k + 1):
            g[j] = g[j - 1] + _cut_delta_cpu(k, j, cut_type, wr)
        # Equality: sum_{j=0}^{k-1} y_j = g(k)
        for j in range(k):
            eq_rows.append(eq_r)
            eq_cols.append(offset + j)
            eq_vals.append(1.0)
        eq_rhs.append(g[k])
        eq_r += 1
        # Proper nonempty subset inequalities: y(A) <= g(|A|)
        for mask in range(1, (1 << k) - 1):
            cnt = int(mask).bit_count()
            for j in range(k):
                if (mask >> j) & 1:
                    ub_rows.append(ub_r)
                    ub_cols.append(offset + j)
                    ub_vals.append(1.0)
            ub_rhs.append(g[cnt])
            ub_r += 1
        offset += k

    # Stack [A_eq; A_ub]
    n_eq = eq_r
    n_ub = ub_r
    all_rows = eq_rows + [r + n_eq for r in ub_rows]
    all_cols = eq_cols + ub_cols
    all_vals = eq_vals + ub_vals
    A = sp.csc_matrix((all_vals, (all_rows, all_cols)), shape=(n_eq + n_ub, nnz), dtype=np.float64)
    b = np.concatenate([np.array(eq_rhs, dtype=np.float64), np.array(ub_rhs, dtype=np.float64)])
    return A, b, n_eq, n_ub


def solve_qdsfm_clarabel(
    N: int,
    edges: List[np.ndarray],
    weights: np.ndarray,
    cut_type: int,
    c: np.ndarray,
) -> Dict[str, float]:
    """Exact QDSFM via Clarabel on dual min_y 0.5*||c + K^T y||^2 s.t. y in prod B(f_r)."""
    nnz = sum(len(e) for e in edges)
    rows = np.concatenate([e for e in edges])
    cols = np.arange(nnz)
    K_T = sp.csc_matrix((np.ones(nnz), (rows, cols)), shape=(N, nnz), dtype=np.float64)
    P = sp.triu((K_T.T @ K_T).tocsc(), format="csc")
    q = (K_T.T @ c).astype(np.float64)

    A, b, n_eq, n_ub = _build_explicit_base_polytope_constraints(edges, weights, cut_type)
    cones = [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(n_ub)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-13
    settings.tol_gap_rel = 1e-13
    settings.tol_feas = 1e-13
    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()
    y_star = np.array(sol.x, dtype=np.float64)
    x_star = -(c + K_T @ y_star)
    # Dual objective D0(y*) = -0.5 * ||c + K^T y*||^2 = P0(x*)
    obj = -0.5 * float(np.dot(x_star, x_star))
    return {"status": str(sol.status), "obj": obj, "x": x_star, "y": y_star, "n_constraints": n_eq + n_ub}


def solve_dsfm_highs(
    N: int,
    edges: List[np.ndarray],
    weights: np.ndarray,
    cut_type: int,
    c: np.ndarray,
) -> Dict[str, float]:
    """Exact Discrete DSFM via HiGHS dual LP:
      max_{y in B, t <= 0} sum_i t_i  s.t. t_i - (K^T y)_i <= c_i
    Minimization form for linprog: min -sum_i t_i.
    """
    nnz = sum(len(e) for e in edges)
    rows = np.concatenate([e for e in edges])
    cols = np.arange(nnz)
    K_T = sp.csc_matrix((np.ones(nnz), (rows, cols)), shape=(N, nnz), dtype=np.float64)
    A_bp, b_bp, n_eq, n_ub = _build_explicit_base_polytope_constraints(edges, weights, cut_type)

    # Variables: [y (nnz), t (N)]
    c_obj = np.concatenate([np.zeros(nnz), -np.ones(N)])
    A_eq = sp.hstack([A_bp[:n_eq, :], sp.csc_matrix((n_eq, N))], format="csc")
    b_eq = b_bp[:n_eq]

    # Inequalities: (1) A_bp[n_eq:] y <= b_bp[n_eq:]  (2) -K^T y + I t <= c
    A_ub1 = sp.hstack([A_bp[n_eq:, :], sp.csc_matrix((n_ub, N))], format="csc")
    A_ub2 = sp.hstack([-K_T, sp.eye(N, format="csc")], format="csc")
    A_ub = sp.vstack([A_ub1, A_ub2], format="csc")
    b_ub = np.concatenate([b_bp[n_eq:], c])

    bounds = [(None, None)] * nnz + [(None, 0.0)] * N
    res = scipy.optimize.linprog(
        c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs", options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    assert res.success, f"HiGHS failed: {res.message}"
    return {"status": res.message, "obj": float(-res.fun), "n_constraints": n_eq + n_ub + N}


def solve_mnp_clarabel(v: np.ndarray, a: np.ndarray, w_r: float, mnp_type: int) -> np.ndarray:
    """Exact weighted submodular projection min_{y in B(f)} 0.5*||y - v||^2 via Clarabel (k <= 12)."""
    from basepoly_gpu import _psi_cpu
    k = len(v)
    W = float(np.sum(a))
    P = sp.eye(k, format="csc", dtype=np.float64)
    q = -v.astype(np.float64)

    eq_rows, eq_cols, eq_vals = [0] * k, list(range(k)), [1.0] * k
    eq_rhs = [w_r * _psi_cpu(W, W, mnp_type)]
    ub_rows, ub_cols, ub_vals, ub_rhs = [], [], [], []
    ub_r = 0
    for mask in range(1, (1 << k) - 1):
        sa = 0.0
        for i in range(k):
            if (mask >> i) & 1:
                sa += a[i]
                ub_rows.append(ub_r)
                ub_cols.append(i)
                ub_vals.append(1.0)
        ub_rhs.append(w_r * _psi_cpu(sa, W, mnp_type))
        ub_r += 1

    n_eq = 1
    n_ub = ub_r
    all_rows = eq_rows + [r + 1 for r in ub_rows]
    all_cols = eq_cols + ub_cols
    all_vals = eq_vals + ub_vals
    A = sp.csc_matrix((all_vals, (all_rows, all_cols)), shape=(n_eq + n_ub, k), dtype=np.float64)
    b = np.array(eq_rhs + ub_rhs, dtype=np.float64)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-13
    settings.tol_gap_rel = 1e-13
    settings.tol_feas = 1e-13
    solver = clarabel.DefaultSolver(P, q, A, b, [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(n_ub)], settings)
    sol = solver.solve()
    return np.array(sol.x, dtype=np.float64)


# ============================================================================
# Part 0 Check 1: Kernel Exactness (4-Tier CSR PAVA + Warp MNP)
# ============================================================================

def run_check1_kernel_exactness() -> Dict:
    print("\n=== [Part 0 / Check 1] CSR 4-Tier PAVA & Warp-Level MNP Exactness ===", flush=True)
    rng = np.random.default_rng(42)

    # 1a: Multi-tier CSR PAVA across k in {2..8, 9..32, 33..1024, 1025..2000}
    sizes = (
        list(rng.integers(2, 9, size=400))
        + list(rng.integers(9, 33, size=300))
        + list(rng.integers(33, 1025, size=80))
        + [1025, 1300, 1750, 2000]
    )
    N = 4000
    edges = [rng.choice(N, size=int(k), replace=False).astype(np.int32) for k in sizes]
    weights = rng.uniform(0.3, 3.0, size=len(edges))

    pava_results = {}
    for cname, ctype in [("unit", CUT_UNIT), ("sqrt_sym", CUT_SQRT_SYM), ("sqrt_asym", CUT_SQRT_ASYM), ("log_asym", CUT_LOG_ASYM)]:
        hg64 = CSRHypergraph(N, edges, cut_type=ctype, weights=weights, dtype=torch.float64)
        hg32 = CSRHypergraph(N, edges, cut_type=ctype, weights=weights, dtype=torch.float32)

        v_np = rng.standard_normal(hg64.nnz) * 5.0
        v_gpu64 = torch.from_numpy(v_np).cuda()
        v_gpu32 = v_gpu64.float()

        y_gpu64 = hg64.project(v_gpu64).cpu().numpy()
        y_gpu32 = hg32.project(v_gpu32).cpu().numpy().astype(np.float64)
        y_cpu64 = cpu_proj_csr_numba(hg64.ptr_np, v_np, hg64.weights_np, ctype)

        err_f64 = float(np.max(np.abs(y_gpu64 - y_cpu64)))
        err_f32 = float(np.max(np.abs(y_gpu32 - y_cpu64)))

        # Verify tier-wise max error
        tier_errs = {}
        tier_slices = [
            ("t1_le8", 0, hg64.n_t1),
            ("t2_9_32", hg64.off2, hg64.off3),
            ("t3_33_1024", hg64.off3, hg64.off4),
            ("t4_gt1024", hg64.off4, hg64.R),
        ]
        for tname, r0, r1 in tier_slices:
            p0, p1 = hg64.ptr_np[r0], hg64.ptr_np[r1]
            tier_errs[tname] = float(np.max(np.abs(y_gpu64[p0:p1] - y_cpu64[p0:p1]))) if p1 > p0 else 0.0

        # Also test fused projection (y_in + sigma_r * x_bar)
        x_bar_np = rng.standard_normal(N) * 2.0
        sig_np = rng.uniform(0.1, 2.0, size=hg64.R)
        y_fused = hg64.project(
            v_gpu64, x_bar=torch.from_numpy(x_bar_np).cuda(), a_x=torch.from_numpy(sig_np).cuda()
        ).cpu().numpy()
        v_manual = v_np + sig_np[hg64.edge_of_elem_np] * x_bar_np[hg64.node_idx_np]
        y_manual = cpu_proj_csr_numba(hg64.ptr_np, v_manual, hg64.weights_np, ctype)
        err_fused = float(np.max(np.abs(y_fused - y_manual)))

        # Verify zero-atomic K^T y against numpy bincount
        kty_gpu = hg64.kt_mul(torch.from_numpy(y_gpu64).cuda()).cpu().numpy()
        kty_cpu = np.bincount(hg64.node_idx_np, weights=y_gpu64, minlength=N)
        err_kt = float(np.max(np.abs(kty_gpu - kty_cpu)))

        pava_results[cname] = {
            "max_err_f64_vs_cpu": err_f64,
            "max_err_f32_vs_cpu": err_f32,
            "max_err_fused_f64": err_fused,
            "max_err_kt_mul_f64": err_kt,
            "tier_errs_f64": tier_errs,
            "pass_lt_1e12": (err_f64 < 1e-12 and err_fused < 1e-12 and err_kt < 1e-12),
        }
        print(f"  [PAVA {cname:9s}] f64_err={err_f64:.3e}, fused_err={err_fused:.3e}, kt_err={err_kt:.3e}, f32_err={err_f32:.3e}", flush=True)

    # 1b: Batched Warp-Level Fujishige-Wolfe MNP (k_r <= 16)
    mnp_results = {}
    R_mnp = 500
    ks = rng.integers(3, 17, size=R_mnp)
    ks[:14] = np.arange(3, 17)  # Guarantee every k in 3..16 is tested
    ptr_mnp = np.zeros(R_mnp + 1, dtype=np.int64)
    np.cumsum(ks, out=ptr_mnp[1:])
    nnz_mnp = int(ptr_mnp[-1])
    v_mnp = rng.standard_normal(nnz_mnp) * 3.0
    a_mnp = rng.uniform(0.2, 5.0, size=nnz_mnp)
    w_mnp = rng.uniform(0.5, 4.0, size=R_mnp)

    ptr_g = torch.from_numpy(ptr_mnp).cuda()
    v_g = torch.from_numpy(v_mnp).cuda()
    a_g = torch.from_numpy(a_mnp).cuda()
    w_g = torch.from_numpy(w_mnp).cuda()

    for mtype, mname in [(0, "w_sqrt"), (1, "w_log1p"), (2, "w_sqrt_sym"), (3, "w_min_cut")]:
        y_gpu, iters_gpu = launch_mnp_warp_gpu(ptr_g, v_g, a_g, w_g, mnp_type=mtype, max_iters=200, tol_gap=1e-26)
        torch.cuda.synchronize()
        y_gpu_np = y_gpu.cpu().numpy()
        iters_np = iters_gpu.cpu().numpy()

        max_err_cpu = 0.0
        max_sub_v, max_eq_v, max_vi_v = 0.0, 0.0, 0.0
        max_err_clarabel = 0.0
        for r in range(R_mnp):
            s, e = ptr_mnp[r], ptr_mnp[r + 1]
            y_cpu = cpu_mnp_single_numba(v_mnp[s:e], a_mnp[s:e], w_mnp[r], mtype)
            err = float(np.max(np.abs(y_gpu_np[s:e] - y_cpu)))
            if err > max_err_cpu:
                max_err_cpu = err
            # Exhaustive 2^k KKT check on first 40 cliques (includes k=16 => 65,536 subsets!)
            if r < 40:
                sv, ev, vv = check_base_polytope_kkt_2k(y_gpu_np[s:e], v_mnp[s:e], a_mnp[s:e], w_mnp[r], mtype)
                max_sub_v = max(max_sub_v, sv)
                max_eq_v = max(max_eq_v, ev)
                max_vi_v = max(max_vi_v, vv)
            # Explicit 2^k Clarabel QP parity on first 8 cliques with k <= 10
            if r < 8 and (e - s) <= 10:
                y_cl = solve_mnp_clarabel(v_mnp[s:e], a_mnp[s:e], w_mnp[r], mtype)
                max_err_clarabel = max(max_err_clarabel, float(np.max(np.abs(y_gpu_np[s:e] - y_cl))))

        mnp_results[mname] = {
            "max_err_gpu_vs_cpu": max_err_cpu,
            "max_err_gpu_vs_clarabel_k_le10": max_err_clarabel,
            "kkt_2k_max_subset_viol": max_sub_v,
            "kkt_2k_max_eq_viol": max_eq_v,
            "kkt_2k_max_vi_viol": max_vi_v,
            "mean_wolfe_iters": float(np.mean(iters_np)),
            "max_wolfe_iters": int(np.max(iters_np)),
            "pass_lt_1e12": (max_err_cpu < 1e-12 and max_sub_v < 1e-12 and max_eq_v < 1e-12 and max_vi_v < 1e-12),
        }
        print(
            f"  [MNP  {mname:10s}] vs_cpu={max_err_cpu:.3e}, vs_clarabel={max_err_clarabel:.3e}, "
            f"2^k_KKT=({max_sub_v:.2e},{max_eq_v:.2e},{max_vi_v:.2e}), mean_it={np.mean(iters_np):.1f}",
            flush=True,
        )

    # Throughput microbenchmark for R=100,000 cliques (k in [4, 16])
    R_bench = 100_000
    ks_b = rng.integers(4, 17, size=R_bench)
    ptr_b = np.zeros(R_bench + 1, dtype=np.int64)
    np.cumsum(ks_b, out=ptr_b[1:])
    nnz_b = int(ptr_b[-1])
    ptr_bg = torch.from_numpy(ptr_b).cuda()
    v_bg = torch.randn(nnz_b, dtype=torch.float64, device="cuda") * 3.0
    a_bg = torch.rand(nnz_b, dtype=torch.float64, device="cuda") * 4.0 + 0.2
    w_bg = torch.rand(R_bench, dtype=torch.float64, device="cuda") * 2.0 + 0.5
    # Warmup
    launch_mnp_warp_gpu(ptr_bg, v_bg, a_bg, w_bg, mnp_type=2)
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        launch_mnp_warp_gpu(ptr_bg, v_bg, a_bg, w_bg, mnp_type=2)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mnp_results["throughput_100k_cliques_k4_16_fp64_ms"] = float(np.median(times_ms))
    print(f"  [MNP  throughput] 100k cliques (k in 4..16, FP64) = {np.median(times_ms):.2f} ms", flush=True)

    return {"pava_4tier": pava_results, "warp_mnp_k_le16": mnp_results}


# ============================================================================
# Part 0 Check 2: Small-Scale Solver Parity vs Clarabel (QDSFM) & HiGHS (DSFM)
# ============================================================================

def run_check2_solver_parity() -> Dict:
    print("\n=== [Part 0 / Check 2] Exact Solver Parity vs Clarabel (QDSFM) & HiGHS (DSFM) ===", flush=True)
    rng = np.random.default_rng(123)
    N = 24
    R = 26
    edges = [np.sort(rng.choice(N, size=int(rng.integers(2, 9)), replace=False)).astype(np.int32) for _ in range(R)]
    weights = rng.uniform(0.5, 2.5, size=R)
    c_np = rng.standard_normal(N) * 2.0
    c_gpu = torch.from_numpy(c_np).cuda()

    parity = {}
    for cname, ctype in [("sqrt_sym", CUT_SQRT_SYM), ("sqrt_asym", CUT_SQRT_ASYM), ("unit", CUT_UNIT)]:
        hg = CSRHypergraph(N, edges, cut_type=ctype, weights=weights, dtype=torch.float64)

        # 1) QDSFM vs Clarabel + CPU Incidence-RCDM
        cl = solve_qdsfm_clarabel(N, edges, weights, ctype, c_np)
        res_pdhg = solve_pdhg_family(
            hg, c_gpu, problem="qdsfm", precond="isometry", factor_weight_mode="const",
            use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.5,
            max_iters=8000, tol_gap=1e-12, check_every=50,
        )
        res_hdrs = solve_inc_hdrs(
            hg, c_gpu, problem="qdsfm", factor_weight_mode="const",
            use_halpern=True, use_restart=True, use_adaptive_gamma=True, reflection_rho=1.5,
            max_iters=8000, tol_gap=1e-12, check_every=50,
        )
        x_rcdm, y_rcdm = cpu_incidence_rcdm_qdsfm_numba(
            N, hg.ptr_np, hg.node_idx_np, hg.weights_np, ctype, c_np, 2000
        )
        rcdm_cert = hg.qdsfm_certificate(torch.from_numpy(x_rcdm).cuda(), torch.from_numpy(y_rcdm).cuda(), c_gpu)

        pdhg_obj_diff = abs(res_pdhg["cert"]["dual_obj"] - cl["obj"])
        hdrs_obj_diff = abs(res_hdrs["cert"]["dual_obj"] - cl["obj"])
        rcdm_obj_diff = abs(rcdm_cert["dual_obj"] - cl["obj"])
        pdhg_x_diff = float(np.max(np.abs(res_pdhg["x"].cpu().numpy() - cl["x"])))
        hdrs_x_diff = float(np.max(np.abs(res_hdrs["x"].cpu().numpy() - cl["x"])))

        # 2) Discrete DSFM vs HiGHS
        hi = solve_dsfm_highs(N, edges, weights, ctype, c_np)
        dsfm_pdhg = solve_pdhg_family(
            hg, c_gpu, problem="dsfm", precond="isometry", factor_weight_mode="const",
            use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.5,
            max_iters=15000, tol_gap=1e-11, check_every=100,
        )
        dsfm_hdrs = solve_inc_hdrs(
            hg, c_gpu, problem="dsfm", factor_weight_mode="const",
            use_halpern=True, use_restart=True, use_adaptive_gamma=True, reflection_rho=1.5,
            max_iters=15000, tol_gap=1e-11, check_every=100,
        )
        dsfm_pdhg_diff = abs(dsfm_pdhg["cert"]["discrete_obj"] - hi["obj"])
        dsfm_hdrs_diff = abs(dsfm_hdrs["cert"]["discrete_obj"] - hi["obj"])

        parity[cname] = {
            "qdsfm": {
                "clarabel_status": cl["status"],
                "clarabel_n_constraints": cl["n_constraints"],
                "clarabel_obj": cl["obj"],
                "inc_rhpdhg_obj": res_pdhg["cert"]["dual_obj"],
                "inc_rhpdhg_abs_gap": res_pdhg["best_gap"],
                "inc_rhpdhg_obj_diff_vs_clarabel": pdhg_obj_diff,
                "inc_rhpdhg_x_linf_vs_clarabel": pdhg_x_diff,
                "inc_rhpdhg_iters": res_pdhg["iters"],
                "inc_hdrs_obj": res_hdrs["cert"]["dual_obj"],
                "inc_hdrs_abs_gap": res_hdrs["best_gap"],
                "inc_hdrs_obj_diff_vs_clarabel": hdrs_obj_diff,
                "inc_hdrs_x_linf_vs_clarabel": hdrs_x_diff,
                "inc_hdrs_iters": res_hdrs["iters"],
                "cpu_rcdm_obj_diff_vs_clarabel": rcdm_obj_diff,
                "cpu_rcdm_abs_gap": rcdm_cert["abs_gap"],
                "pass_parity_lt_1e9_gap_lt_1e10": (
                    pdhg_obj_diff < 1e-9 and hdrs_obj_diff < 1e-9
                    and res_pdhg["best_gap"] < 1e-10 and res_hdrs["best_gap"] < 1e-10
                ),
            },
            "dsfm": {
                "highs_obj": hi["obj"],
                "highs_n_constraints": hi["n_constraints"],
                "inc_rhpdhg_disc_obj": dsfm_pdhg["cert"]["discrete_obj"],
                "inc_rhpdhg_disc_gap": dsfm_pdhg["best_gap"],
                "inc_rhpdhg_diff_vs_highs": dsfm_pdhg_diff,
                "inc_rhpdhg_iters": dsfm_pdhg["iters"],
                "inc_hdrs_disc_obj": dsfm_hdrs["cert"]["discrete_obj"],
                "inc_hdrs_disc_gap": dsfm_hdrs["best_gap"],
                "inc_hdrs_diff_vs_highs": dsfm_hdrs_diff,
                "inc_hdrs_iters": dsfm_hdrs["iters"],
                "pass_parity_lt_1e9_gap_lt_1e10": (
                    dsfm_pdhg_diff < 1e-9 and dsfm_hdrs_diff < 1e-9
                    and dsfm_pdhg["best_gap"] < 1e-10 and dsfm_hdrs["best_gap"] < 1e-10
                ),
            },
        }
        print(
            f"  [{cname:9s}] QDSFM vs Clarabel: pdhg_diff={pdhg_obj_diff:.2e} (gap={res_pdhg['best_gap']:.2e}, it={res_pdhg['iters']}), "
            f"hdrs_diff={hdrs_obj_diff:.2e} (gap={res_hdrs['best_gap']:.2e}, it={res_hdrs['iters']})",
            flush=True,
        )
        print(
            f"  [{cname:9s}] DSFM  vs HiGHS   : pdhg_diff={dsfm_pdhg_diff:.2e} (gap={dsfm_pdhg['best_gap']:.2e}, it={dsfm_pdhg['iters']}), "
            f"hdrs_diff={dsfm_hdrs_diff:.2e} (gap={dsfm_hdrs['best_gap']:.2e}, it={dsfm_hdrs['iters']})",
            flush=True,
        )
    return parity


# ============================================================================
# Part 0 Check 3: Heterogeneous Ragged Projection Throughput (R=10^5, k in [2,2000])
# ============================================================================

def _time_gpu(fn, warmup: int = 5, repeats: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def run_check3_kernel_throughput() -> Dict:
    print("\n=== [Part 0 / Check 3] Ragged Projection Microbenchmark (R=100k, k in [2, 2000]) ===", flush=True)
    rng = np.random.default_rng(2026)
    R = 100_000
    # Heavy-tailed power-law sizes in [2, 2000] (Pareto alpha=1.7, realistic hypergraph tail)
    raw = rng.pareto(1.7, size=R)
    sizes = np.clip(np.floor(2.0 + raw * 3.0).astype(np.int64), 2, 2000)
    # Ensure genuine tail segments up to 2000 exist
    sizes[:15] = np.linspace(1100, 2000, 15, dtype=np.int64)
    k_max = int(sizes.max())
    N = 50_000
    # Fast vectorized CSR creation (avoid Python list of 100k arrays overhead for random nodes)
    edges = [rng.integers(0, N, size=int(k), dtype=np.int32) for k in sizes]
    weights = rng.uniform(0.5, 2.0, size=R)

    hg64 = CSRHypergraph(N, edges, cut_type=CUT_SQRT_SYM, weights=weights, dtype=torch.float64)
    hg32 = CSRHypergraph(N, edges, cut_type=CUT_SQRT_SYM, weights=weights, dtype=torch.float32)

    v64 = torch.randn(hg64.nnz, dtype=torch.float64, device="cuda") * 3.0
    v32 = v64.float()
    y64_out = torch.empty_like(v64)
    y32_out = torch.empty_like(v32)

    t_csr_f64_ms = _time_gpu(lambda: hg64.project(v64, y_out=y64_out), warmup=5, repeats=25)
    t_csr_f32_ms = _time_gpu(lambda: hg32.project(v32, y_out=y32_out), warmup=5, repeats=25)

    # Exact Numba CPU PAVA baseline
    v_cpu = v64.cpu().numpy()
    _ = cpu_proj_csr_numba(hg64.ptr_np[:101], v_cpu[:hg64.ptr_np[100]], hg64.weights_np[:100], CUT_SQRT_SYM)  # warmup JIT
    t0 = time.perf_counter()
    _ = cpu_proj_csr_numba(hg64.ptr_np, v_cpu, hg64.weights_np, CUT_SQRT_SYM)
    t_cpu_numba_ms = (time.perf_counter() - t0) * 1000.0

    # Padded GPU baselines (chunked to fit VRAM if [100k, 2000] = 1.6GB x buffers; chunk=10,000 => 10 chunks)
    chunk_R = 10_000
    n_chunks = R // chunk_R

    # Prebuild padded chunk on GPU (fair: exclude padding construction, time ONLY sort+isotonic projection!)
    pad_f64 = torch.randn((chunk_R, k_max), dtype=torch.float64, device="cuda")
    pad_f32 = pad_f64.float()
    delta_pad64 = torch.linspace(1.0, -1.0, k_max, dtype=torch.float64, device="cuda").unsqueeze(0)
    delta_pad32 = delta_pad64.float()

    # 1) Padded torchisotonic (2610.24038): torch.sort(descending) + torchisotonic.isotonic(..., increasing=False, exact=True)
    def run_padded_torchisotonic_f64():
        u, idx = torch.sort(pad_f64, dim=-1, descending=True)
        w = u - delta_pad64
        x_iso = torchisotonic.isotonic(w, increasing=False, dim=-1, exact=True)
        z = u - x_iso
        out = torch.empty_like(z)
        out.scatter_(-1, idx, z)
        return out

    def run_padded_torchisotonic_f32():
        u, idx = torch.sort(pad_f32, dim=-1, descending=True)
        w = u - delta_pad32
        x_iso = torchisotonic.isotonic(w, increasing=False, dim=-1, exact=True)
        z = u - x_iso
        out = torch.empty_like(z)
        out.scatter_(-1, idx, z)
        return out

    t_ti_chunk_f64 = _time_gpu(run_padded_torchisotonic_f64, warmup=2, repeats=5)
    t_ti_f64_ms = t_ti_chunk_f64 * n_chunks
    t_ti_chunk_f32 = _time_gpu(run_padded_torchisotonic_f32, warmup=2, repeats=5)
    t_ti_f32_ms = t_ti_chunk_f32 * n_chunks

    # Also test torchisotonic with ONLY isotonic (pre-sorted, no sort overhead!) to be ultra-transparent
    t_ti_only_f64_ms = _time_gpu(
        lambda: torchisotonic.isotonic(pad_f64, increasing=False, dim=-1, exact=True), warmup=2, repeats=5
    ) * n_chunks

    # 2) Padded torchsort (2002.08871) — check if CUDA supported, else measure on CPU or CUDA
    ts_device = "cuda"
    try:
        _ = torchsort.soft_sort(pad_f32[:16, :64])
        # Benchmark padded torchsort on GPU (using chunk_R=2000 x 50 chunks to keep memory/time clean)
        ts_chunk = 2000
        pad_ts32 = pad_f32[:ts_chunk]
        t_ts_f32_ms = _time_gpu(lambda: torchsort.soft_sort(pad_ts32), warmup=1, repeats=3) * (R // ts_chunk)
        try:
            pad_ts64 = pad_f64[:ts_chunk]
            t_ts_f64_ms = _time_gpu(lambda: torchsort.soft_sort(pad_ts64), warmup=1, repeats=3) * (R // ts_chunk)
        except Exception as e:
            t_ts_f64_ms = None
            ts_f64_note = str(e)
        else:
            ts_f64_note = "cuda"
    except Exception as e:
        ts_device = f"cpu_fallback ({e})"
        pad_cpu = pad_f32[:200].cpu()
        t0 = time.perf_counter()
        _ = torchsort.soft_sort(pad_cpu)
        t_ts_f32_ms = (time.perf_counter() - t0) * 1000.0 * (R / 200.0)
        t_ts_f64_ms = None
        ts_f64_note = ts_device

    # 3) Padded GPU Dykstra (2302.01425-style 20-sweep approximate alternating projections onto pairwise monotonicity)
    def run_padded_dykstra_f32():
        u, idx = torch.sort(pad_f32, dim=-1, descending=True)
        x = u - delta_pad32
        p_even = torch.zeros_like(x[:, 0::2])
        p_odd = torch.zeros_like(x[:, 1:-1:2])
        for _ in range(20):
            # Even pairs (2j, 2j+1)
            a, b = x[:, 0::2] + p_even, x[:, 1::2] - p_even
            viol = a < b
            avg = 0.5 * (a + b)
            na = torch.where(viol, avg, a)
            nb = torch.where(viol, avg, b)
            p_even = a - na
            x[:, 0::2], x[:, 1::2] = na, nb
            # Odd pairs (2j+1, 2j+2)
            a2, b2 = x[:, 1:-1:2] + p_odd, x[:, 2::2] - p_odd
            viol2 = a2 < b2
            avg2 = 0.5 * (a2 + b2)
            na2 = torch.where(viol2, avg2, a2)
            nb2 = torch.where(viol2, avg2, b2)
            p_odd = a2 - na2
            x[:, 1:-1:2], x[:, 2::2] = na2, nb2
        return u - x

    t_dykstra_f32_ms = _time_gpu(run_padded_dykstra_f32, warmup=2, repeats=5) * n_chunks

    csr_bytes_f64 = hg64.nnz * 8
    padded_bytes_f64 = R * k_max * 8
    mem_ratio = padded_bytes_f64 / csr_bytes_f64

    res = {
        "R": R,
        "nnz": hg64.nnz,
        "k_min": int(sizes.min()),
        "k_median": float(np.median(sizes)),
        "k_mean": float(np.mean(sizes)),
        "k_max": k_max,
        "tier_counts": {"t1_le8": hg64.n_t1, "t2_9_32": hg64.n_t2, "t3_33_1024": hg64.n_t3, "t4_gt1024": hg64.n_t4},
        "vram_csr_f64_mb": csr_bytes_f64 / (1024 ** 2),
        "vram_padded_f64_mb": padded_bytes_f64 / (1024 ** 2),
        "padding_waste_ratio": mem_ratio,
        "csr_fused_f64_ms": t_csr_f64_ms,
        "csr_fused_f32_ms": t_csr_f32_ms,
        "fp64_to_fp32_latency_ratio": t_csr_f64_ms / t_csr_f32_ms,
        "cpu_numba_f64_ms": t_cpu_numba_ms,
        "padded_torchisotonic_sort_f64_ms": t_ti_f64_ms,
        "padded_torchisotonic_sort_f32_ms": t_ti_f32_ms,
        "padded_torchisotonic_presorted_only_f64_ms": t_ti_only_f64_ms,
        "padded_torchsort_f32_ms": t_ts_f32_ms,
        "padded_torchsort_f64_ms": t_ts_f64_ms,
        "torchsort_device": ts_device,
        "padded_dykstra_20sweeps_f32_ms": t_dykstra_f32_ms,
        "speedup_f64_vs_torchisotonic_f64": t_ti_f64_ms / t_csr_f64_ms,
        "speedup_f32_vs_torchisotonic_f32": t_ti_f32_ms / t_csr_f32_ms,
        "speedup_f64_vs_torchisotonic_presorted_f64": t_ti_only_f64_ms / t_csr_f64_ms,
        "speedup_f32_vs_torchsort_f32": t_ts_f32_ms / t_csr_f32_ms,
        "speedup_f64_vs_torchsort_f64": (t_ts_f64_ms / t_csr_f64_ms) if t_ts_f64_ms else None,
        "speedup_f32_vs_dykstra_f32": t_dykstra_f32_ms / t_csr_f32_ms,
        "speedup_f64_vs_cpu_numba_f64": t_cpu_numba_ms / t_csr_f64_ms,
        "pass_ge_5x": (t_ti_f64_ms / t_csr_f64_ms >= 5.0 and t_ts_f32_ms / t_csr_f32_ms >= 5.0),
    }
    print(
        f"  CSR-Fused FP64={t_csr_f64_ms:.3f} ms, FP32={t_csr_f32_ms:.3f} ms (FP64/FP32={t_csr_f64_ms/t_csr_f32_ms:.2f}x) | "
        f"Padding waste={mem_ratio:.1f}x",
        flush=True,
    )
    print(
        f"  vs torchisotonic(FP64)={t_ti_f64_ms:.1f}ms ({res['speedup_f64_vs_torchisotonic_f64']:.1f}x) | "
        f"vs torchisotonic(FP32)={t_ti_f32_ms:.1f}ms ({res['speedup_f32_vs_torchisotonic_f32']:.1f}x) | "
        f"vs torchsort(FP32)={t_ts_f32_ms:.1f}ms ({res['speedup_f32_vs_torchsort_f32']:.1f}x) | "
        f"vs Dykstra20(FP32)={t_dykstra_f32_ms:.1f}ms ({res['speedup_f32_vs_dykstra_f32']:.1f}x) | "
        f"vs NumbaCPU={t_cpu_numba_ms:.1f}ms ({res['speedup_f64_vs_cpu_numba_f64']:.1f}x)",
        flush=True,
    )
    return res


# ============================================================================
# Part 0 Check 4: Front-Line Algorithm Steelman Showdown on Real Hypergraph
# ============================================================================

def load_xgi_congress_bills(path: str) -> Tuple[int, List[np.ndarray]]:
    with open(path, "r") as f:
        data = json.load(f)
    edge_dict = data["edge-dict"]
    # Map node IDs to contiguous 0..N-1 and keep unique hyperedges with k >= 2
    node_map: Dict[str, int] = {}
    edges: List[np.ndarray] = []
    for _eid, nodes in edge_dict.items():
        if len(nodes) < 2:
            continue
        mapped = []
        seen = set()
        for n in nodes:
            ns = str(n)
            if ns not in node_map:
                node_map[ns] = len(node_map)
            nid = node_map[ns]
            if nid not in seen:
                seen.add(nid)
                mapped.append(nid)
        if len(mapped) >= 2:
            edges.append(np.array(mapped, dtype=np.int32))
    return len(node_map), edges


def _summarize_solver(res: Dict, gap_targets=(1e-4, 1e-6, 1e-8)) -> Dict:
    out = {
        "converged_final": res["converged"],
        "iters": res["iters"],
        "time_s": res["time_s"],
        "best_gap": res["best_gap"],
        "best_rel_gap": res["best_rel_gap"],
        "restarts": res.get("restarts", 0),
        "dual_obj": res["cert"]["dual_obj"] if res.get("cert") and "dual_obj" in res["cert"] else None,
        "time_to_gap": {},
        "iters_to_gap": {},
    }
    for gt in gap_targets:
        hit_t, hit_i = None, None
        for h in res["history"]:
            if h["gap"] <= gt:
                hit_t = h["time_s"]
                hit_i = h["iter"]
                break
        out["time_to_gap"][f"{gt:.0e}"] = hit_t
        out["iters_to_gap"][f"{gt:.0e}"] = hit_i
    return out


def run_check4_real_hypergraph_steelmen(data_path: str) -> Dict:
    print("\n=== [Part 0 / Check 4] Front-Line Algorithm Steelmen on Real congress-bills ===", flush=True)
    N, edges = load_xgi_congress_bills(data_path)
    hg_sqrt = CSRHypergraph(N, edges, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    print(
        f"  Loaded congress-bills: N={hg_sqrt.N}, R={hg_sqrt.R}, nnz={hg_sqrt.nnz}, "
        f"d_max={hg_sqrt.d_max}, d_min_nz={hg_sqrt.d_min_nz}, d_max/d_min={hg_sqrt.d_max/max(1,hg_sqrt.d_min_nz):.1f}, "
        f"k_med={hg_sqrt.k_med:.1f}, k_max={hg_sqrt.k_max}, tiers=({hg_sqrt.n_t1},{hg_sqrt.n_t2},{hg_sqrt.n_t3},{hg_sqrt.n_t4})",
        flush=True,
    )

    rng = np.random.default_rng(777)

    # Two distinct real QDSFM workloads on congress-bills (strictly concave sqrt(j(k-j))):
    # Workload A: H1 Hypergraph Personalized PageRank / Local Diffusion (seed vector)
    c_ppr = np.zeros(N, dtype=np.float64)
    # Pick 5 moderate-degree seed nodes
    deg_order = np.argsort(hg_sqrt.deg_np)
    seeds = deg_order[int(0.4 * N) : int(0.4 * N) + 5]
    c_ppr[seeds] = -50.0  # local diffusion push

    # Workload B: H2 Hypergraph TV Semi-Supervised Learning (5% labeled +/- 1, edge weight scaled)
    c_ssl = np.zeros(N, dtype=np.float64)
    labeled = rng.choice(N, size=max(10, int(0.05 * N)), replace=False)
    c_ssl[labeled[: len(labeled) // 2]] = -10.0
    c_ssl[labeled[len(labeled) // 2 :]] = +10.0

    # Also test unit cut on congress-bills SSL
    hg_unit = CSRHypergraph(N, edges, cut_type=CUT_UNIT, dtype=torch.float64)

    workloads = [
        ("H1_PPR_sqrt_sym", hg_sqrt, c_ppr),
        ("H2_SSL_sqrt_sym", hg_sqrt, c_ssl),
        ("H2_SSL_unit_cut", hg_unit, c_ssl),
    ]

    all_wl_results = {
        "dataset_stats": {
            "name": "congress-bills",
            "N": hg_sqrt.N,
            "R": hg_sqrt.R,
            "nnz": hg_sqrt.nnz,
            "d_max": hg_sqrt.d_max,
            "d_min_nz": hg_sqrt.d_min_nz,
            "d_mean": float(np.mean(hg_sqrt.deg_np)),
            "degree_skew_dmax_over_dmin": float(hg_sqrt.d_max / max(1, hg_sqrt.d_min_nz)),
            "k_median": hg_sqrt.k_med,
            "k_max": hg_sqrt.k_max,
            "tiers": {"t1": hg_sqrt.n_t1, "t2": hg_sqrt.n_t2, "t3": hg_sqrt.n_t3, "t4": hg_sqrt.n_t4},
        },
        "workloads": {},
    }

    max_it = 4000
    tol = 1e-8
    tlim = 12.0

    for wname, hg, c_np in workloads:
        print(f"\n  --- Workload: {wname} (tol={tol}, max_it={max_it}, tlim={tlim}s) ---", flush=True)
        c_gpu = torch.from_numpy(c_np).cuda()
        arms = {}

        # 1. Inc-rHPDHG variants (alpha=0 = PC-2011+rHPDHG, alpha=0.5, alpha=1.0)
        for fw_mode, label in [
            ("const", "Inc_rHPDHG_alpha0_PC2011_rH"),
            ("k_inv_half", "Inc_rHPDHG_alpha05"),
            ("k_inv", "Inc_rHPDHG_alpha10"),
        ]:
            res = solve_pdhg_family(
                hg, c_gpu, problem="qdsfm", precond="isometry", factor_weight_mode=fw_mode,
                use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.5,
                max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
            )
            arms[label] = _summarize_solver(res)

        # 2. Inc-HDRS variants (alpha=0, alpha=0.5)
        for fw_mode, label in [
            ("const", "Inc_HDRS_alpha0"),
            ("k_inv_half", "Inc_HDRS_alpha05"),
        ]:
            res = solve_inc_hdrs(
                hg, c_gpu, problem="qdsfm", factor_weight_mode=fw_mode,
                use_halpern=True, use_restart=True, use_adaptive_gamma=True, reflection_rho=1.5,
                max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
            )
            arms[label] = _summarize_solver(res)

        # 3. PC-2011 Vanilla (tau_i = 1/d_i, sigma_r = 1, standard PDHG, NO Halpern, NO restart, NO adaptive sigma_0)
        res_pc_van = solve_pdhg_family(
            hg, c_gpu, problem="qdsfm", precond="isometry", factor_weight_mode="const",
            use_halpern=False, use_restart=False, use_adaptive_sigma=False,
            max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
        )
        arms["PC2011_Vanilla_DiagPDHG"] = _summarize_solver(res_pc_van)

        # 4. Veto-1A: Same-kernel Unpreconditioned rHPDHG (scalar tau = eta/(sigma0 * d_max), sigma = sigma0)
        res_v1a = solve_pdhg_family(
            hg, c_gpu, problem="qdsfm", precond="unprecond", factor_weight_mode="const",
            use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.5,
            max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
        )
        arms["Veto1A_Unprecond_rHPDHG"] = _summarize_solver(res_v1a)

        # 5. Veto-1B: Unpreconditioned Vanilla PDHG & Unweighted Vanilla DRS
        res_v1b_pdhg = solve_pdhg_family(
            hg, c_gpu, problem="qdsfm", precond="unprecond", factor_weight_mode="const",
            use_halpern=False, use_restart=False, use_adaptive_sigma=False,
            max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
        )
        arms["Veto1B_Unprecond_VanillaPDHG"] = _summarize_solver(res_v1b_pdhg)

        res_v1b_drs = solve_inc_hdrs(
            hg, c_gpu, problem="qdsfm", factor_weight_mode="const",
            use_halpern=False, use_restart=False, use_adaptive_gamma=False, reflection_rho=1.0,
            max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
        )
        arms["Veto1B_Vanilla_DRS"] = _summarize_solver(res_v1b_drs)

        # 6. 5-Line Projected Dual-FISTA (Fixed L=d_max + Restart) & Adaptive-Backtracking Dual-FISTA + Restart
        res_fista_fix = solve_dual_fista(
            hg, c_gpu, backtrack=False, restart=True,
            max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
        )
        arms["Dual_FISTA_FixedL"] = _summarize_solver(res_fista_fix)

        res_fista_bt = solve_dual_fista(
            hg, c_gpu, backtrack=True, restart=True,
            max_iters=max_it, tol_gap=tol, check_every=25, time_limit_s=tlim,
        )
        arms["Dual_FISTA_AdaptiveBacktrack"] = _summarize_solver(res_fista_bt)

        # 7. Compiled CPU Incidence-RCDM (1803.03851) - run timed sweeps
        t0 = time.perf_counter()
        x_rcdm, y_rcdm = cpu_incidence_rcdm_qdsfm_numba(
            N, hg.ptr_np, hg.node_idx_np, hg.weights_np, hg.cut_type, c_np, 15
        )
        t_rcdm_15 = time.perf_counter() - t0
        rcdm_cert = hg.qdsfm_certificate(torch.from_numpy(x_rcdm).cuda(), torch.from_numpy(y_rcdm).cuda(), c_gpu)
        arms["CPU_Incidence_RCDM_15sweeps"] = {
            "sweeps": 15,
            "time_s": t_rcdm_15,
            "best_gap": rcdm_cert["abs_gap"],
            "best_rel_gap": rcdm_cert["rel_gap"],
            "dual_obj": rcdm_cert["dual_obj"],
        }

        # Print concise comparison table
        for aname, ainfo in arms.items():
            if "time_to_gap" in ainfo:
                t6 = ainfo["time_to_gap"].get("1e-06")
                t8 = ainfo["time_to_gap"].get("1e-08")
                i6 = ainfo["iters_to_gap"].get("1e-06")
                i8 = ainfo["iters_to_gap"].get("1e-08")
                t6s = f"{t6:.3f}s({i6})" if t6 is not None else "DNF"
                t8s = f"{t8:.3f}s({i8})" if t8 is not None else "DNF"
                print(
                    f"    {aname:30s} | t@1e-6={t6s:14s} | t@1e-8={t8s:14s} | "
                    f"final_gap={ainfo['best_gap']:.2e} ({ainfo['iters']}it, {ainfo['time_s']:.2f}s)",
                    flush=True,
                )
            else:
                print(
                    f"    {aname:30s} | 15 sweeps in {ainfo['time_s']:.2f}s | gap={ainfo['best_gap']:.2e}",
                    flush=True,
                )

        # FP32 vs FP64 precision audit on H1_PPR_sqrt_sym (Anti-Theorem #45 check)
        fp32_audit = None
        if wname == "H1_PPR_sqrt_sym":
            hg32 = CSRHypergraph(N, edges, cut_type=CUT_SQRT_SYM, dtype=torch.float32)
            res32 = solve_pdhg_family(
                hg32, c_gpu.float(), problem="qdsfm", precond="isometry", factor_weight_mode="const",
                use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.5,
                max_iters=1500, tol_gap=1e-6, check_every=50, time_limit_s=5.0,
            )
            # Re-project y32 in FP64 to ensure strict feasibility and measure exact FP64 gap!
            y32_as64 = hg.project(res32["y"].double())
            cert_fp32_in_fp64 = hg.qdsfm_certificate(res32["x"].double(), y32_as64, c_gpu)
            fp32_audit = {
                "fp32_iters": res32["iters"],
                "fp32_time_s": res32["time_s"],
                "exact_fp64_gap_of_fp32_solution": cert_fp32_in_fp64["abs_gap"],
                "exact_fp64_rel_gap_of_fp32_solution": cert_fp32_in_fp64["rel_gap"],
                "fp32_dual_obj": cert_fp32_in_fp64["dual_obj"],
            }
            print(
                f"  [FP32 vs FP64 Audit] FP32 ({res32['iters']}it, {res32['time_s']:.3f}s) -> exact FP64 gap = {cert_fp32_in_fp64['abs_gap']:.3e}",
                flush=True,
            )

        all_wl_results["workloads"][wname] = {"arms": arms, "fp32_audit": fp32_audit}

    return all_wl_results


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/root/qll/ar-exp/AR103-09/results/part0_checks.json"
    data_path = sys.argv[2] if len(sys.argv) > 2 else "/root/qll/ar-exp/AR103-09/data/congress-bills.json"

    t_global = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"BasePoly-GPU Part 0 starting on {gpu_name} (torch {torch.__version__}, cuda {torch.version.cuda})", flush=True)

    c1 = run_check1_kernel_exactness()
    c2 = run_check2_solver_parity()
    c3 = run_check3_kernel_throughput()
    c4 = run_check4_real_hypergraph_steelmen(data_path)

    total_s = time.perf_counter() - t_global
    report = {
        "meta": {
            "id": "AR103-09",
            "stage": "Stage-0a Part 0",
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "total_wall_s": total_s,
            "total_gpuh": total_s / 3600.0,
        },
        "check1_kernel_exactness": c1,
        "check2_solver_parity": c2,
        "check3_kernel_throughput": c3,
        "check4_real_hypergraph_steelmen": c4,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Part 0 saved to {out_path} in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
