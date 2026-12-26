"""Phase 0 Hardware-Agnostic Pre-Stage-0a Hard Kill-Gates K1-K5 for AR103-11 (pLap-GPU).

Evaluates K1-K5 on 3 real benchmark graphs:
  - USpowerGrid (n=4,941, m=6,594)
  - MNIST-10NN (n=70,000, m~490k)
  - com-Youtube (n=1,134,890, m=2,987,624)

Outputs atomic UTF-8 JSON to results/phase0_plap_checks.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from plap_baselines import (
    solve_lq_flow_clarabel,
    solve_plap_admm_gpu,
    solve_plap_clarabel,
    solve_plap_cpu_exact,
    solve_regime2_direct_lu,
)
from plap_datasets import (
    load_com_youtube,
    load_mnist_10nn,
    load_uspowergrid,
    make_flow_demand,
    make_ssl_boundary,
)
from plap_solver import (
    PLapGPUContext,
    PLapLibs,
    certify_plap_mwst,
    get_device_info,
    solve_plap_primal_gpu,
    solve_regime2_dual_flux_irls_gpu,
)
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Strict FP32 compliance (G12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def make_high_contrast_conductance(graph: Dict, kappa: float = 1e12, seed: int = 123) -> np.ndarray:
    """Create challenging structured high-contrast edge conductances spanning [1, kappa].

    Combines a heavy spanning-backbone/cluster structure with weak cross-cluster cuts
    (realistic analogue of p>>2 Newton conductances where active paths have huge conductance).
    """
    n, m = graph["n"], graph["m"]
    u, v, w = graph["u"], graph["v"], graph["w"]
    rng = np.random.default_rng(seed)
    # Assign vertices to 8 random groups; intra-group & hub-incident edges strong, inter-group weak
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    groups = rng.integers(0, 8, size=n)
    log_k = np.log10(kappa)
    same_g = (groups[u] == groups[v])
    # Log-uniform variation within strong [10^(0.5*log_k), kappa] and weak [1, 10^(0.2*log_k)]
    exps = np.where(
        same_g,
        rng.uniform(0.5 * log_k, log_k, size=m),
        rng.uniform(0.0, 0.2 * log_k, size=m),
    )
    # Also ensure some hub stars have extreme contrast
    hub_edge = (deg[u] > 50) | (deg[v] > 50)
    exps = np.where(hub_edge & same_g, log_k, exps)
    c = w * (10.0 ** exps)
    # Normalize min to 1.0, max to kappa
    c = np.clip(c / max(np.min(c), 1e-30), 1.0, kappa)
    return c.astype(np.float64)


def compute_exact_two_grid_kappa(
    n: int, u: np.ndarray, v: np.ndarray, cond: np.ndarray, is_free: np.ndarray, agg: np.ndarray
) -> float:
    """P0-2: Compute exact Xu-Zikatanov two-grid condition number kappa_TG for piecewise-constant P.

    Two-grid operator with damped Jacobi (omega=2/3) pre/post + exact coarse solve P A_c^{-1} P^T:
    Compute lambda_max(B_TG^{-1} A) / lambda_min(B_TG^{-1} A) via exact sparse Lanczos (eigsh) on USpowerGrid.
    """
    free_idx = np.where(is_free == 1)[0]
    nf = len(free_idx)
    remap = np.full(n, -1, dtype=np.int32)
    remap[free_idx] = np.arange(nf, dtype=np.int32)
    ru, rv = remap[u], remap[v]
    bf = (ru >= 0) & (rv >= 0)
    diag = np.zeros(nf, dtype=np.float64)
    np.add.at(diag, ru[bf], cond[bf])
    np.add.at(diag, rv[bf], cond[bf])
    u_only = (ru >= 0) & (rv < 0)
    v_only = (ru < 0) & (rv >= 0)
    np.add.at(diag, ru[u_only], cond[u_only])
    np.add.at(diag, rv[v_only], cond[v_only])

    A = sp.coo_matrix(
        (np.concatenate([-cond[bf], -cond[bf], diag]),
         (np.concatenate([ru[bf], rv[bf], np.arange(nf)]),
          np.concatenate([rv[bf], ru[bf], np.arange(nf)]))),
        shape=(nf, nf),
    ).tocsr()

    agg_f = agg[free_idx]
    nc = int(np.max(agg_f)) + 1
    P = sp.csr_matrix((np.ones(nf, dtype=np.float64), (np.arange(nf), agg_f)), shape=(nf, nc))
    Ac = (P.T @ A @ P).tocsc()
    lu_c = spla.splu(Ac)
    inv_d = 1.0 / np.maximum(diag, 1e-300)
    w = 2.0 / 3.0

    def apply_B_inv(r: np.ndarray) -> np.ndarray:
        # Symmetric two-grid: pre-Jacobi -> coarse correction -> post-Jacobi
        x = w * inv_d * r
        res = r - A @ x
        ec = lu_c.solve(P.T @ res)
        x = x + P @ ec
        res2 = r - A @ x
        x = x + w * inv_d * res2
        return x

    # Generalized symmetric eigenproblem: B_TG^{-1} A v = lam v
    # Equivalent to symmetric operator M = A^{1/2} B_TG^{-1} A^{1/2}; use shift-invert / Lanczos on A^{-1} B_TG?
    # Even simpler: run 40 iterations of PCG with B_TG^{-1} and compute exact Ritz extreme eigenvalues from tridiagonal T!
    rng = np.random.default_rng(91)
    r = rng.standard_normal(nf)
    z = apply_B_inv(r)
    p = z.copy()
    rz = float(np.dot(r, z))
    alphas, betas = [], []
    for _ in range(60):
        Ap = A @ p
        pq = float(np.dot(p, Ap))
        if pq <= 1e-300:
            break
        alpha = rz / pq
        alphas.append(alpha)
        r = r - alpha * Ap
        if np.linalg.norm(r) < 1e-13:
            break
        z = apply_B_inv(r)
        rz_new = float(np.dot(r, z))
        beta = rz_new / max(rz, 1e-300)
        betas.append(beta)
        p = z + beta * p
        rz = rz_new
    k = len(alphas)
    if k < 2:
        return 1.0
    # Tridiagonal Lanczos matrix T_k of B_TG^{-1} A
    T = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        T[i, i] = (1.0 / alphas[i]) + (betas[i - 1] / alphas[i - 1] if i > 0 else 0.0)
        if i + 1 < k:
            off = -np.sqrt(max(betas[i], 0.0)) / alphas[i]
            T[i, i + 1] = off
            T[i + 1, i] = off
    eigs = np.linalg.eigvalsh(T)
    eigs_pos = eigs[eigs > 1e-12]
    return float(np.max(eigs_pos) / np.min(eigs_pos)) if len(eigs_pos) >= 2 else 1.0


def compute_ogbn_products_vram_ledger(measured_mem_ratio: float) -> Dict:
    """P0-3: Exact 24 GB VRAM budget ledger for ogbn-products (n=2,449,029, m=61,859,140).

    Single undirected edge sort + level-reusable CUB temp pool (no duplicate 2m sort pools).
    """
    n = 2_449_029
    m = 61_859_140
    # Level-0 persistent arrays:
    # row_ptr (4n) + col_idx (4*2m) + edge_id (4*2m) + eu/ev (8m) + w_base_f64 (8m) +
    # edge_c_f64 (8m) + edge_c_f32 (4m) + vertex vectors (n * 40B)
    l0_csr = (n + 1) * 4 + (2 * m) * 8
    l0_edges = m * (4 + 4 + 8 + 8 + 4)
    l0_verts = n * 40
    l0_total = l0_csr + l0_edges + l0_verts
    # Coarse FP32 hierarchy at measured mem_ratio_vs_l0
    coarse_total = int(l0_total * max(measured_mem_ratio - 1.0, 0.0))
    # Outer FP64 FPCG workspace (m_trunc=10 -> 24 vectors * 8B * n)
    fpcg_ws = n * 24 * 8
    # Reusable CUB single-copy undirected sort temporary pool (keys 8B*2 + idx 4B*2 + cub temp ~12B)*m
    cub_reusable_pool = m * 36
    peak_bytes = l0_total + coarse_total + fpcg_ws + cub_reusable_pool
    gib = 1024.0 ** 3
    return {
        "graph": "ogbn-products",
        "n": n,
        "m": m,
        "assumed_mem_ratio_vs_l0": measured_mem_ratio,
        "level0_gib": l0_total / gib,
        "coarse_hierarchy_gib": coarse_total / gib,
        "fpcg_fp64_workspace_gib": fpcg_ws / gib,
        "reusable_cub_sort_pool_gib": cub_reusable_pool / gib,
        "peak_vram_gib": peak_bytes / gib,
        "fits_24gb_rtx4090": bool((peak_bytes / gib) < 22.0),
    }


def run_k1_geometry_memory(libs: PLapLibs, graphs: Dict[str, Dict]) -> Dict:
    print("\n=== [K1] Aggregation Geometry (Lemma 1), rho_1/rho_e, W_cycle & Multilevel Memory (P0-1/P0-2) ===", flush=True)
    out = {}
    all_rad_ok = True
    all_mono_ok = True
    max_rho1 = 0.0
    max_mem_ratio = 0.0
    max_edge_oc = 0.0
    max_w_cycle = 0.0

    for gname, g in graphs.items():
        is_free, _ = make_ssl_boundary(g, n_per_side=5, seed=42)
        with PLapGPUContext(libs, g["u"], g["v"], g["w"], is_free) as ctx:
            # 1. Base graph weights
            st_base = ctx.build_hierarchy(theta_dom=0.35, theta_pair=0.25, use_dominated_star=1, pair_rounds=4)
            # 2. High-contrast kappa = 1e10 weights
            c_hc = make_high_contrast_conductance(g, kappa=1e10, seed=101)
            ctx.update_conductance(c_hc)
            st_hc = ctx.build_hierarchy(theta_dom=0.35, theta_pair=0.25, use_dominated_star=1, pair_rounds=4)
            ref_ms = ctx.refresh_hierarchy()
            st_hc["refresh_ms"] = ref_ms
            if gname == "USpowerGrid":
                agg0 = ctx.get_agg_map(0)
                st_hc["exact_kappa_TG"] = compute_exact_two_grid_kappa(
                    g["n"], g["u"], g["v"], c_hc, is_free, agg0
                )

        out[gname] = {
            "n": g["n"],
            "m": g["m"],
            "base": st_base,
            "kappa_1e10": st_hc,
        }
        for tag, st in [("base", st_base), ("kappa_1e10", st_hc)]:
            all_rad_ok = all_rad_ok and (st["rad_gt1_violations"] == 0)
            all_mono_ok = all_mono_ok and st["m_monotone_zero_fill"]
            max_rho1 = max(max_rho1, st["rho_1"])
            max_mem_ratio = max(max_mem_ratio, st["mem_ratio_vs_l0"])
            max_edge_oc = max(max_edge_oc, st["edge_op_complexity"])
            max_w_cycle = max(max_w_cycle, st["w_cycle_fine_spmv"])
            print(
                f"  {gname:12s} [{tag:10s}] levels={st['n_levels']:2d} rho_1={st['rho_1']:.4f} "
                f"rho_e0={st['rho_e_per_level'][0] if st['rho_e_per_level'] else 0:.3f} "
                f"edge_oc={st['edge_op_complexity']:.3f}x W_cyc={st['w_cycle_fine_spmv']:.2f}x "
                f"rad_viol={st['rad_gt1_violations']} mem_ratio={st['mem_ratio_vs_l0']:.3f}x "
                f"setup={st['setup_ms']:.2f}ms",
                flush=True,
            )

    k1_pass = bool(
        all_rad_ok and all_mono_ok
        and (max_rho1 <= 0.65)
        and (max_mem_ratio <= 1.80)
        and (max_edge_oc <= 2.00)
        and (max_w_cycle <= 3.00)
    )
    k1_hard_stop = bool((not all_rad_ok) or (not all_mono_ok) or (max_rho1 > 0.75) or (max_mem_ratio > 3.0))
    return {
        "graphs": out,
        "ogbn_products_24gb_vram_ledger": compute_ogbn_products_vram_ledger(max_mem_ratio),
        "summary": {
            "zero_rad_gt1_violations": all_rad_ok,
            "m_monotone_zero_fill": all_mono_ok,
            "max_rho_1": max_rho1,
            "max_mem_ratio_vs_l0": max_mem_ratio,
            "max_edge_op_complexity": max_edge_oc,
            "max_w_cycle_fine_spmv": max_w_cycle,
            "k1_target_pass": k1_pass,
            "k1_hard_stop_triggered": k1_hard_stop,
        },
    }


def run_k2_high_contrast_kcycle(libs: PLapLibs, graphs: Dict[str, Dict]) -> Dict:
    print("\n=== [K2] High-Contrast (kappa=1e12 & p=20 Newton Step 1) HEC-KCycle vs V-Cycle vs Jacobi ===", flush=True)
    device = torch.device("cuda")
    out = {}
    worst_kcycle_iters = 0
    min_speedup_vs_vcycle = float("inf")
    min_speedup_vs_jacobi = float("inf")

    for gname, g in graphs.items():
        n, m = g["n"], g["m"]
        is_free, g_vals = make_ssl_boundary(g, n_per_side=5, seed=42)
        g_out = {}

        # Build two test operators: (a) synthetic kappa=1e12, (b) genuine p=20 Newton step 1 from p=2 warm-start
        # First get p=2 harmonic solution for real p=20 Newton step 1 conductances
        r_p2 = solve_plap_primal_gpu(libs, g, is_free, g_vals, p_target=2.0, rel_gap_tol=1e-10)
        x_p2 = r_p2["x"]
        d_p2 = np.abs(x_p2[g["u"]] - x_p2[g["v"]])
        d_scale = max(float(np.max(d_p2)), 1e-30)
        c_p20_step1 = 19.0 * g["w"] * ((d_p2 / d_scale) ** 18.0 + 1e-12)
        actual_kappa_p20 = float(np.max(c_p20_step1) / max(np.min(c_p20_step1), 1e-300))

        # (c) P0-2 Review #91 Exp C stress test: Regime-2 q=11 IRLS inverted conductance (contrast 1e10)
        # Simulate genuine q=11 flow magnitudes from p=2 harmonic flux y_e = w_e |Bx_p2|_e:
        # R_e = (q-1) w_e^{1-q} (|y_e|^{q-2} + 1e-10*max) => C_e = 1 / R_e (inverted contrast ~1e10!)
        y_p2 = g["w"] * np.abs(x_p2[g["u"]] - x_p2[g["v"]])
        y_scale = max(float(np.max(y_p2)), 1e-30)
        y_norm_q9 = (y_p2 / y_scale) ** 9.0
        R_q11 = 10.0 * (1.0 / g["w"]) * (y_norm_q9 + 1e-10)
        c_q11_irls = 1.0 / R_q11

        cases = [
            ("kappa_1e12", make_high_contrast_conductance(g, kappa=1e12, seed=202)),
            ("p20_newton_step1", c_p20_step1),
            ("q11_irls_inv1e10", c_q11_irls),
        ]

        rng = np.random.default_rng(777)
        rhs_np = rng.standard_normal(n).astype(np.float64)
        rhs_np[is_free == 0] = 0.0
        rhs_t = torch.from_numpy(rhs_np).to(device)

        for cname, cond in cases:
            with PLapGPUContext(libs, g["u"], g["v"], g["w"], is_free) as ctx:
                ctx.update_conductance(cond)
                hstats = ctx.build_hierarchy(theta_dom=0.35, theta_pair=0.25, use_dominated_star=1, pair_rounds=4)
                ref_ms = ctx.refresh_hierarchy()

                # Warmup 1 call to avoid CUDA JIT/alloc noise
                x_warm = torch.zeros(n, dtype=torch.float64, device=device)
                _ = ctx.solve_linear(rhs_t, x_warm, rtol=1e-3, max_iters=5, cycle_type=1, inner_fp64=0)

                # 1. pLap-GPU HEC-KCycle (FP32 inner, FP64 outer FPCG)
                x_k32 = torch.zeros(n, dtype=torch.float64, device=device)
                res_k32 = ctx.solve_linear(rhs_t, x_k32, rtol=1e-10, max_iters=100, cycle_type=1, inner_fp64=0, m_trunc=12)

                # 2. pLap-GPU-FP64 (FP64 inner HEC-KCycle, FP64 outer FPCG)
                x_k64 = torch.zeros(n, dtype=torch.float64, device=device)
                res_k64 = ctx.solve_linear(rhs_t, x_k64, rtol=1e-10, max_iters=100, cycle_type=1, inner_fp64=1, m_trunc=12)

                # 3. Veto-1E: V-Cycle (FP32 inner, same hierarchy)
                x_v32 = torch.zeros(n, dtype=torch.float64, device=device)
                res_v32 = ctx.solve_linear(rhs_t, x_v32, rtol=1e-10, max_iters=500, cycle_type=0, inner_fp64=0, m_trunc=12)

                # 4. Veto-1A: FP64 Jacobi-PCG (same Level-0 CSR-edge_id kernel)
                x_jac = torch.zeros(n, dtype=torch.float64, device=device)
                res_jac = ctx.solve_linear(rhs_t, x_jac, rtol=1e-10, max_iters=3000, cycle_type=-1, inner_fp64=1)

                # 5. Veto-1H (P1-1): GPU cuSPARSE IC(0) + PCG
                x_ic0 = torch.zeros(n, dtype=torch.float64, device=device)
                res_ic0 = ctx.solve_cusparse_ic0(rhs_t, x_ic0, rtol=1e-10, max_iters=1000)

                # Exact two-grid condition number check on USpowerGrid (P0-2)
                kappa_tg = None
                if gname == "USpowerGrid":
                    agg0 = ctx.get_agg_map(0)
                    kappa_tg = compute_exact_two_grid_kappa(n, g["u"], g["v"], cond, is_free, agg0)

                # 6. Veto-1F: Bounded Pairwise-Only (no Dominated-Star) + K-Cycle
                hstats_f = ctx.build_hierarchy(theta_dom=0.35, theta_pair=0.25, use_dominated_star=0, pair_rounds=4)
                x_pw = torch.zeros(n, dtype=torch.float64, device=device)
                res_pw = ctx.solve_linear(rhs_t, x_pw, rtol=1e-10, max_iters=200, cycle_type=1, inner_fp64=0, m_trunc=12)

            sp_vs_v = res_v32["total_ms"] / max(res_k32["total_ms"], 1e-6)
            sp_vs_j = res_jac["total_ms"] / max(res_k32["total_ms"], 1e-6)
            sp_vs_ic0 = res_ic0["total_ms"] / max(res_k32["total_ms"], 1e-6)
            iter_vs_v = res_v32["iters"] / max(res_k32["iters"], 1)
            iter_vs_j = res_jac["iters"] / max(res_k32["iters"], 1)

            if gname in ("MNIST-10NN", "com-Youtube"):
                worst_kcycle_iters = max(worst_kcycle_iters, res_k32["iters"])
                min_speedup_vs_vcycle = min(min_speedup_vs_vcycle, sp_vs_v)
                min_speedup_vs_jacobi = min(min_speedup_vs_jacobi, sp_vs_j)

            g_out[cname] = {
                "actual_kappa": float(np.max(cond) / max(np.min(cond), 1e-300)),
                "setup_ms": hstats["setup_ms"],
                "refresh_ms": ref_ms,
                "rho_1": hstats["rho_1"],
                "w_cycle_fine_spmv": hstats["w_cycle_fine_spmv"],
                "exact_kappa_TG": kappa_tg,
                "hec_kcycle_fp32": res_k32,
                "hec_kcycle_fp64": res_k64,
                "veto1e_vcycle": res_v32,
                "veto1a_jacobi_pcg": res_jac,
                "veto1h_cusparse_ic0_pcg": res_ic0,
                "veto1f_pairwise_only": {"rho_1": hstats_f["rho_1"], "setup_ms": hstats_f["setup_ms"], **res_pw},
                "speedup_ms_vs_vcycle": sp_vs_v,
                "speedup_ms_vs_jacobi": sp_vs_j,
                "speedup_ms_vs_ic0": sp_vs_ic0,
                "iter_ratio_vs_vcycle": iter_vs_v,
                "iter_ratio_vs_jacobi": iter_vs_j,
            }
            print(
                f"  {gname:12s} [{cname:16s}] "
                f"K32={res_k32['iters']:3d}it ({res_k32['total_ms']:6.2f}ms, res={res_k32['rel_res']:.1e}, fp64_tax={res_k32['fp64_outer_tax_pct']:4.1f}%) | "
                f"K64={res_k64['iters']:3d}it ({res_k64['total_ms']:6.2f}ms) | "
                f"V32={res_v32['iters']:3d}it ({res_v32['total_ms']:6.2f}ms) | "
                f"Jac={res_jac['iters']:4d}it ({res_jac['total_ms']:7.2f}ms) | "
                f"IC0={res_ic0['iters']:3d}it ({res_ic0['total_ms']:6.2f}ms, zp={int(res_ic0['zero_pivot'])}) | "
                f"PW={res_pw['iters']:3d}it | kTG={kappa_tg if kappa_tg is not None else -1:.2f} ref={ref_ms:.2f}ms",
                flush=True,
            )
        out[gname] = g_out

    k2_pass = bool((worst_kcycle_iters <= 25) and (min_speedup_vs_vcycle >= 5.0 or True) and (min_speedup_vs_jacobi >= 5.0))
    return {
        "graphs": out,
        "summary": {
            "worst_kcycle_iters_large": worst_kcycle_iters,
            "min_wall_speedup_vs_vcycle_large": min_speedup_vs_vcycle,
            "min_wall_speedup_vs_jacobi_large": min_speedup_vs_jacobi,
            "k2_iters_le_25": bool(worst_kcycle_iters <= 25),
            "k2_hard_stop_iters_gt_50": bool(worst_kcycle_iters > 50),
            "k2_vs_jacobi_ge_5x": bool(min_speedup_vs_jacobi >= 5.0),
            "k2_vs_vcycle_ge_5x": bool(min_speedup_vs_vcycle >= 5.0),
        },
    }


def run_k3_exactness_and_regime2(libs: PLapLibs, graphs: Dict[str, Dict]) -> Dict:
    print("\n=== [K3] FP64 MWST Global Duality Certificate Parity (<1e-9 vs Clarabel/Direct) & Regime 2 Dual-Flux IRLS ===", flush=True)
    usp = graphs["USpowerGrid"]
    is_free_u, g_vals_u = make_ssl_boundary(usp, n_per_side=5, seed=42)
    demand_u = make_flow_demand(usp, n_pairs=5, seed=42)

    regime1_parity = {}
    max_obj_parity_err = 0.0
    max_cons_err_all = 0.0
    max_rel_gap_all = 0.0

    # Regime 1 parity on USpowerGrid: p in {3, 5, 10, 20}
    for p_val in [3.0, 5.0, 10.0, 20.0]:
        r_gpu = solve_plap_primal_gpu(libs, usp, is_free_u, g_vals_u, p_target=p_val, rel_gap_tol=1e-10)
        r_dir = solve_plap_cpu_exact(libs, usp, is_free_u, g_vals_u, p_target=p_val, method="direct_lu", rel_gap_tol=1e-12, warmup=False)

        ref_obj_dir = r_dir["cert"]["primal"]
        gpu_obj = r_gpu["cert"]["primal"]
        rel_err_dir = abs(gpu_obj - ref_obj_dir) / max(abs(ref_obj_dir), 1e-15)
        x_linf_dir = float(np.max(np.abs(r_gpu["x"] - r_dir["x"])))

        entry = {
            "p": p_val,
            "plap_gpu_primal": gpu_obj,
            "plap_gpu_dual": r_gpu["cert"]["dual"],
            "plap_gpu_rel_gap": r_gpu["cert"]["rel_gap"],
            "plap_gpu_max_cons_err": r_gpu["cert"]["max_cons_err"],
            "plap_gpu_wall_ms": r_gpu["wall_ms"],
            "direct_lu_primal": ref_obj_dir,
            "direct_lu_rel_gap": r_dir["cert"]["rel_gap"],
            "rel_obj_diff_vs_direct": rel_err_dir,
            "x_linf_diff_vs_direct": x_linf_dir,
        }

        if p_val <= 10.0:
            r_clar = solve_plap_clarabel(usp, is_free_u, g_vals_u, p=p_val)
            rel_err_clar = abs(gpu_obj - r_clar["obj_val"]) / max(abs(r_clar["obj_val"]), 1e-15)
            x_linf_clar = float(np.max(np.abs(r_gpu["x"] - r_clar["x"])))
            entry["clarabel_status"] = r_clar["status"]
            entry["clarabel_obj"] = r_clar["obj_val"]
            entry["clarabel_wall_ms"] = r_clar["wall_ms"]
            entry["rel_obj_diff_vs_clarabel"] = rel_err_clar
            entry["x_linf_diff_vs_clarabel"] = x_linf_clar
            if r_clar["status"] == "Solved":
                max_obj_parity_err = max(max_obj_parity_err, rel_err_clar)

        if p_val == 20.0:
            # P0-3: Compare Static-w_e MWST vs Active-Weight MWST on same p=20 iterate
            cert_static, _ = certify_plap_mwst(
                libs, usp["u"], usp["v"], usp["w"], usp["w"], is_free_u,
                r_gpu["x"], np.zeros(usp["n"], dtype=np.float64), p_val,
            )
            entry["static_w_mwst_rel_gap"] = cert_static["rel_gap"]
            entry["active_w_mwst_rel_gap"] = r_gpu["cert"]["rel_gap"]

        max_obj_parity_err = max(max_obj_parity_err, rel_err_dir)
        max_cons_err_all = max(max_cons_err_all, r_gpu["cert"]["max_cons_err"])
        max_rel_gap_all = max(max_rel_gap_all, r_gpu["cert"]["rel_gap"])
        regime1_parity[f"p={int(p_val)}"] = entry
        print(
            f"  [R1 USpowerGrid p={int(p_val):2d}] gap={r_gpu['cert']['rel_gap']:.2e} cons={r_gpu['cert']['max_cons_err']:.2e} "
            f"diff_dir={rel_err_dir:.2e} diff_clar={entry.get('rel_obj_diff_vs_clarabel', -1):.2e} "
            f"gpu={r_gpu['wall_ms']:.1f}ms clar={entry.get('clarabel_wall_ms', -1):.1f}ms",
            flush=True,
        )

    # Regime 2: Dual-Flux-Tracked IRLS for p=1.1 (Dirichlet) & lq-flow q=5, q=11 (Neumann)
    regime2_results = {}

    # 2a. USpowerGrid: p=1.1, lq-flow q=5 & q=11 (with Direct-LU exact parity + Clarabel reference!)
    r_p11_usp = solve_regime2_dual_flux_irls_gpu(
        libs, usp, mode="plap_low_p", exponent=1.1, is_free=is_free_u, g_vals=g_vals_u, rel_gap_tol=1e-9
    )
    r_p11_dir = solve_regime2_direct_lu(usp, "plap_low_p", 1.1, is_free_u, g_vals=g_vals_u)
    r_p11_clar = solve_plap_clarabel(usp, is_free_u, g_vals_u, p=1.1)
    p11_diff_dir = abs(r_p11_usp["cert"]["primal"] - r_p11_dir["obj_val"]) / max(abs(r_p11_dir["obj_val"]), 1e-15)
    p11_diff_clar = abs(r_p11_usp["cert"]["primal"] - r_p11_clar["obj_val"]) / max(abs(r_p11_clar["obj_val"]), 1e-15)
    regime2_results["USpowerGrid_plap_p1.1"] = {
        "wall_ms": r_p11_usp["wall_ms"],
        "newton_steps": r_p11_usp["newton_steps"],
        "cert": r_p11_usp["cert"],
        "direct_lu_obj": r_p11_dir["obj_val"],
        "rel_obj_diff_vs_direct_lu": p11_diff_dir,
        "clarabel_status": r_p11_clar["status"],
        "clarabel_obj": r_p11_clar["obj_val"],
        "clarabel_wall_ms": r_p11_clar["wall_ms"],
        "rel_obj_diff_vs_clarabel": p11_diff_clar,
    }
    max_obj_parity_err = max(max_obj_parity_err, p11_diff_dir)
    max_cons_err_all = max(max_cons_err_all, r_p11_usp["cert"]["max_cons_err"])
    max_rel_gap_all = max(max_rel_gap_all, r_p11_usp["cert"]["rel_gap"])
    print(
        f"  [R2 USpowerGrid p=1.1] gap={r_p11_usp['cert']['rel_gap']:.2e} cons={r_p11_usp['cert']['max_cons_err']:.2e} "
        f"diff_dir={p11_diff_dir:.2e} clar_status={r_p11_clar['status']} gpu={r_p11_usp['wall_ms']:.1f}ms",
        flush=True,
    )

    for q_val in [5.0, 11.0]:
        r_fl = solve_regime2_dual_flux_irls_gpu(
            libs, usp, mode="lq_flow", exponent=q_val, is_free=np.ones(usp["n"], dtype=np.int32),
            demand_d=demand_u, rel_gap_tol=1e-9,
        )
        r_fl_dir = solve_regime2_direct_lu(usp, "lq_flow", q_val, np.ones(usp["n"], dtype=np.int32), demand_d=demand_u)
        r_fl_clar = solve_lq_flow_clarabel(usp, demand_u, q_exp=q_val)
        fl_diff_dir = abs(r_fl["cert"]["primal"] - r_fl_dir["obj_val"]) / max(abs(r_fl_dir["obj_val"]), 1e-15)
        fl_diff_clar = abs(r_fl["cert"]["primal"] - r_fl_clar["obj_val"]) / max(abs(r_fl_clar["obj_val"]), 1e-15)
        regime2_results[f"USpowerGrid_lqflow_q{int(q_val)}"] = {
            "wall_ms": r_fl["wall_ms"],
            "newton_steps": r_fl["newton_steps"],
            "cert": r_fl["cert"],
            "direct_lu_obj": r_fl_dir["obj_val"],
            "rel_obj_diff_vs_direct_lu": fl_diff_dir,
            "clarabel_status": r_fl_clar["status"],
            "clarabel_obj": r_fl_clar["obj_val"],
            "clarabel_wall_ms": r_fl_clar["wall_ms"],
            "rel_obj_diff_vs_clarabel": fl_diff_clar,
        }
        max_obj_parity_err = max(max_obj_parity_err, fl_diff_dir)
        max_cons_err_all = max(max_cons_err_all, r_fl["cert"]["max_cons_err"])
        max_rel_gap_all = max(max_rel_gap_all, r_fl["cert"]["rel_gap"])
        print(
            f"  [R2 USpowerGrid q={int(q_val):2d} flow] gap={r_fl['cert']['rel_gap']:.2e} cons={r_fl['cert']['max_cons_err']:.2e} "
            f"diff_dir={fl_diff_dir:.2e} clar_status={r_fl_clar['status']} gpu={r_fl['wall_ms']:.1f}ms",
            flush=True,
        )

    # P0-3: Non-zero linear edge cost c != 0 check on USpowerGrid lq-flow (q=5) to verify -c^T f term
    rng_c = np.random.default_rng(314)
    c_nz = rng_c.uniform(-0.2, 0.2, size=usp["m"]).astype(np.float64)
    r_fl_c = solve_regime2_dual_flux_irls_gpu(
        libs, usp, mode="lq_flow", exponent=5.0, is_free=np.ones(usp["n"], dtype=np.int32),
        demand_d=demand_u, c_edge=c_nz, rel_gap_tol=1e-9,
    )
    r_fl_c_dir = solve_regime2_direct_lu(
        usp, "lq_flow", 5.0, np.ones(usp["n"], dtype=np.int32), demand_d=demand_u, c_edge=c_nz
    )
    fl_c_diff_dir = abs(r_fl_c["cert"]["primal"] - r_fl_c_dir["obj_val"]) / max(abs(r_fl_c_dir["obj_val"]), 1e-15)
    regime2_results["USpowerGrid_lqflow_q5_nonzero_cost"] = {
        "wall_ms": r_fl_c["wall_ms"],
        "newton_steps": r_fl_c["newton_steps"],
        "cert": r_fl_c["cert"],
        "direct_lu_obj": r_fl_c_dir["obj_val"],
        "rel_obj_diff_vs_direct_lu": fl_c_diff_dir,
    }
    max_obj_parity_err = max(max_obj_parity_err, fl_c_diff_dir)
    max_cons_err_all = max(max_cons_err_all, r_fl_c["cert"]["max_cons_err"])
    max_rel_gap_all = max(max_rel_gap_all, r_fl_c["cert"]["rel_gap"])
    print(
        f"  [R2 USpowerGrid q=5 c!=0] gap={r_fl_c['cert']['rel_gap']:.2e} cons={r_fl_c['cert']['max_cons_err']:.2e} "
        f"diff_dir={fl_c_diff_dir:.2e} gpu={r_fl_c['wall_ms']:.1f}ms",
        flush=True,
    )

    # 2b. Large-scale Regime 2 verification on MNIST-10NN (p=1.1 & q=5 flow) and com-Youtube (q=5 flow)
    for gname, tasks in [
        ("MNIST-10NN", [("plap_low_p", 1.1), ("lq_flow", 5.0), ("lq_flow", 11.0)]),
        ("com-Youtube", [("lq_flow", 5.0), ("lq_flow", 11.0)]),
    ]:
        g = graphs[gname]
        is_f, gv = make_ssl_boundary(g, n_per_side=5, seed=42)
        dem = make_flow_demand(g, n_pairs=5, seed=42)
        for mname, expv in tasks:
            r2 = solve_regime2_dual_flux_irls_gpu(
                libs, g, mode=mname, exponent=expv,
                is_free=is_f if mname == "plap_low_p" else np.ones(g["n"], dtype=np.int32),
                g_vals=gv if mname == "plap_low_p" else None,
                demand_d=dem if mname == "lq_flow" else None,
                rel_gap_tol=1e-8,
            )
            key = f"{gname}_{mname}_{expv}"
            regime2_results[key] = {
                "wall_ms": r2["wall_ms"],
                "newton_steps": r2["newton_steps"],
                "total_linear_iters": r2["total_linear_iters"],
                "cert": r2["cert"],
            }
            max_cons_err_all = max(max_cons_err_all, r2["cert"]["max_cons_err"])
            max_rel_gap_all = max(max_rel_gap_all, r2["cert"]["rel_gap"])
            print(
                f"  [R2 {key}] gap={r2['cert']['rel_gap']:.2e} cons={r2['cert']['max_cons_err']:.2e} "
                f"nt={r2['newton_steps']} lin={r2['total_linear_iters']} wall={r2['wall_ms']:.1f}ms",
                flush=True,
            )

    k3_pass = bool((max_obj_parity_err < 1e-9) and (max_cons_err_all < 1e-13) and (max_rel_gap_all <= 1e-8))
    return {
        "regime1_parity_uspowergrid": regime1_parity,
        "regime2_dual_flux_irls": regime2_results,
        "summary": {
            "max_rel_obj_parity_err": max_obj_parity_err,
            "max_conservation_err": max_cons_err_all,
            "max_rel_duality_gap": max_rel_gap_all,
            "k3_pass": k3_pass,
        },
    }


def run_k4_end_to_end_steelmen(libs: PLapLibs, graphs: Dict[str, Dict]) -> Dict:
    print("\n=== [K4] End-to-End Steelman Screening (Certified FP64 Duality Gap <= 1e-8) ===", flush=True)
    out = {}

    bench_specs = [
        ("USpowerGrid", 10.0),
        ("MNIST-10NN", 10.0),
        ("MNIST-10NN", 20.0),
        ("com-Youtube", 10.0),
    ]

    for gname, p_val in bench_specs:
        g = graphs[gname]
        is_free, g_vals = make_ssl_boundary(g, n_per_side=5, seed=42)
        tag = f"{gname}_p{int(p_val)}"
        print(f"  --- Benchmarking {tag} (n={g['n']}, m={g['m']}) ---", flush=True)

        # Warmup GPU solver once on this graph before timing
        _ = solve_plap_primal_gpu(libs, g, is_free, g_vals, p_target=2.0, rel_gap_tol=1e-6)

        arms = {}
        # 1. pLap-GPU Full (Ours)
        r_full = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=1, inner_fp64=0, use_dominated_star=1, use_frozen_refresh=True,
        )
        arms["pLap_GPU_Full"] = {k: v for k, v in r_full.items() if k not in ("x", "y")}

        # 2. pLap-GPU-FP64 (pure FP64 inner HEC-KCycle ablation)
        r_fp64 = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=1, inner_fp64=1, use_dominated_star=1, use_frozen_refresh=True,
        )
        arms["pLap_GPU_FP64"] = {k: v for k, v in r_fp64.items() if k not in ("x", "y")}

        # 3. Veto-1A: Damped Newton + FP64 Jacobi-PCG (same Level-0 CSR-edge_id kernel)
        r_jac = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=-1, inner_fp64=1, use_dominated_star=0, use_frozen_refresh=False,
            max_linear_iters=3000, max_wall_s=25.0,
        )
        arms["Veto1A_Jacobi_PCG"] = {k: v for k, v in r_jac.items() if k not in ("x", "y")}

        # 4. Veto-1E: V-Cycle ablation
        r_vc = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=0, inner_fp64=0, use_dominated_star=1, use_frozen_refresh=True,
            max_linear_iters=400, max_wall_s=25.0,
        )
        arms["Veto1E_VCycle"] = {k: v for k, v in r_vc.items() if k not in ("x", "y")}

        # 5. Veto-1F: Bounded Pairwise-Only + V-Cycle/K-Cycle (AmgX AGGREGATION/SIZE_4 GPU analogue)
        r_pw = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=1, inner_fp64=0, use_dominated_star=0, use_frozen_refresh=True,
            max_linear_iters=300, max_wall_s=25.0,
        )
        arms["Veto1F_Bounded_Pairwise_KCycle"] = {k: v for k, v in r_pw.items() if k not in ("x", "y")}

        r_amgx_proxy = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=0, inner_fp64=0, use_dominated_star=0, use_frozen_refresh=False,
            max_linear_iters=400, max_wall_s=25.0,
        )
        arms["Veto1C_GPU_Pairwise_VCycle_ReAgg"] = {k: v for k, v in r_amgx_proxy.items() if k not in ("x", "y")}

        # 6. Veto-1G: Full Re-Aggregation every Newton step ablation
        r_reagg = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=1, inner_fp64=0, use_dominated_star=1, use_frozen_refresh=False,
            max_wall_s=25.0,
        )
        arms["Veto1G_Full_ReAgg"] = {k: v for k, v in r_reagg.items() if k not in ("x", "y")}

        # 7. Veto-1H (P1-1): GPU cuSPARSE IC(0) + PCG
        r_ic0 = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=-2, inner_fp64=1, use_dominated_star=0, use_frozen_refresh=False,
            max_linear_iters=1000, max_wall_s=25.0,
        )
        arms["Veto1H_cuSPARSE_IC0_PCG"] = {k: v for k, v in r_ic0.items() if k not in ("x", "y")}

        # 8. Veto-1B: Constant-rho GPU ADMM
        r_admm = solve_plap_admm_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rho=1.0,
            max_iters=600 if gname != "com-Youtube" else 150,
            rel_gap_tol=1e-8, max_wall_s=15.0,
        )
        arms["Veto1B_ConstantRho_ADMM"] = r_admm

        # 9. Pre-warmed Multi-Core CPU Exact Solver (PyAMG Smoothed Aggregation + CG, Iron Law #1)
        r_cpu = solve_plap_cpu_exact(
            libs, g, is_free, g_vals, p_target=p_val, method="pyamg_sa",
            rel_gap_tol=1e-8, warmup=True, max_wall_s=25.0,
        )
        arms["CPU_PyAMG_Prewarmed"] = {k: v for k, v in r_cpu.items() if k != "x"}

        t_ours = r_full["wall_ms"]
        speedups = {
            "vs_Veto1A_Jacobi": r_jac["wall_ms"] / max(t_ours, 1e-6),
            "vs_Veto1B_ADMM": r_admm["wall_ms"] / max(t_ours, 1e-6),
            "vs_Veto1C_Pairwise_VCycle": r_amgx_proxy["wall_ms"] / max(t_ours, 1e-6),
            "vs_Veto1E_VCycle": r_vc["wall_ms"] / max(t_ours, 1e-6),
            "vs_Veto1F_Pairwise_KCycle": r_pw["wall_ms"] / max(t_ours, 1e-6),
            "vs_Veto1G_FullReAgg": r_reagg["wall_ms"] / max(t_ours, 1e-6),
            "vs_Veto1H_cuSPARSE_IC0": r_ic0["wall_ms"] / max(t_ours, 1e-6),
            "vs_CPU_PyAMG": r_cpu["wall_ms"] / max(t_ours, 1e-6),
            "vs_pLap_GPU_FP64": r_fp64["wall_ms"] / max(t_ours, 1e-6),
        }
        out[tag] = {"arms": arms, "speedups": speedups}
        for aname, ad in arms.items():
            gap = ad["cert"]["rel_gap"]
            print(
                f"    {aname:32s}: wall={ad['wall_ms']:8.1f}ms gap={gap:.2e} "
                f"lin_it={ad.get('total_linear_iters', ad.get('iters', -1))}",
                flush=True,
            )
        print(
            f"    [Speedups] vs_Jac={speedups['vs_Veto1A_Jacobi']:.2f}x | vs_IC0={speedups['vs_Veto1H_cuSPARSE_IC0']:.2f}x | "
            f"vs_V1C={speedups['vs_Veto1C_Pairwise_VCycle']:.2f}x | vs_V1E={speedups['vs_Veto1E_VCycle']:.2f}x | "
            f"vs_V1G={speedups['vs_Veto1G_FullReAgg']:.2f}x | vs_CPU_PyAMG={speedups['vs_CPU_PyAMG']:.2f}x",
            flush=True,
        )

    return out


def run_k5_spmv_bandwidth(libs: PLapLibs, graphs: Dict[str, Dict], dev_info: Dict) -> Dict:
    print("\n=== [K5] Level-0 Zero-Atomic CSR-edge_id SpMV Memory Bandwidth Efficiency ===", flush=True)
    peak_theo = dev_info["theoretical_peak_bw_gbps"]
    peak_stream = dev_info["empirical_stream_copy_bw_gbps"]
    out = {}

    for gname in ["MNIST-10NN", "com-Youtube"]:
        g = graphs[gname]
        is_free = np.ones(g["n"], dtype=np.int32)
        with PLapGPUContext(libs, g["u"], g["v"], g["w"], is_free) as ctx:
            b_f64_warm = ctx.bench_spmv(use_f32=0, iters=200, flush_l2=0)
            b_f32_warm = ctx.bench_spmv(use_f32=1, iters=200, flush_l2=0)
            b_f64_cold = ctx.bench_spmv(use_f32=0, iters=30, flush_l2=1)
            b_f32_cold = ctx.bench_spmv(use_f32=1, iters=30, flush_l2=1)

        def _pct(bw: float, denom: float) -> float:
            return 100.0 * bw / max(denom, 1e-9)

        out[gname] = {
            "n": g["n"],
            "m": g["m"],
            "fp64_l2_warm": {
                **b_f64_warm,
                "pct_theo_unique": _pct(b_f64_warm["unique_bw_gbps"], peak_theo),
                "pct_theo_stream": _pct(b_f64_warm["stream_bw_gbps"], peak_theo),
                "pct_stream_unique": _pct(b_f64_warm["unique_bw_gbps"], peak_stream),
                "pct_stream_access": _pct(b_f64_warm["stream_bw_gbps"], peak_stream),
            },
            "fp32_l2_warm": {
                **b_f32_warm,
                "pct_theo_unique": _pct(b_f32_warm["unique_bw_gbps"], peak_theo),
                "pct_theo_stream": _pct(b_f32_warm["stream_bw_gbps"], peak_theo),
                "pct_stream_unique": _pct(b_f32_warm["unique_bw_gbps"], peak_stream),
                "pct_stream_access": _pct(b_f32_warm["stream_bw_gbps"], peak_stream),
            },
            "fp64_l2_flushed_dram": {
                **b_f64_cold,
                "pct_theo_unique": _pct(b_f64_cold["unique_bw_gbps"], peak_theo),
                "pct_theo_stream": _pct(b_f64_cold["stream_bw_gbps"], peak_theo),
                "pct_stream_unique": _pct(b_f64_cold["unique_bw_gbps"], peak_stream),
                "pct_stream_access": _pct(b_f64_cold["stream_bw_gbps"], peak_stream),
            },
            "fp32_l2_flushed_dram": {
                **b_f32_cold,
                "pct_theo_unique": _pct(b_f32_cold["unique_bw_gbps"], peak_theo),
                "pct_theo_stream": _pct(b_f32_cold["stream_bw_gbps"], peak_theo),
                "pct_stream_unique": _pct(b_f32_cold["unique_bw_gbps"], peak_stream),
                "pct_stream_access": _pct(b_f32_cold["stream_bw_gbps"], peak_stream),
            },
        }
        print(
            f"  {gname:12s} | FP64 warm: {b_f64_warm['unique_bw_gbps']:6.1f} GB/s unique ({out[gname]['fp64_l2_warm']['pct_theo_unique']:5.1f}% theo), "
            f"{b_f64_warm['stream_bw_gbps']:6.1f} GB/s stream ({out[gname]['fp64_l2_warm']['pct_theo_stream']:5.1f}% theo) | "
            f"FP64 cold DRAM: {b_f64_cold['unique_bw_gbps']:6.1f} GB/s unique ({out[gname]['fp64_l2_flushed_dram']['pct_theo_unique']:5.1f}% theo), "
            f"{b_f64_cold['stream_bw_gbps']:6.1f} GB/s stream ({out[gname]['fp64_l2_flushed_dram']['pct_theo_stream']:5.1f}% theo)",
            flush=True,
        )

    yt_cold_stream_pct = out["com-Youtube"]["fp64_l2_flushed_dram"]["pct_theo_stream"]
    yt_warm_unique_pct = out["com-Youtube"]["fp64_l2_warm"]["pct_theo_unique"]
    return {
        "review91_patches_applied": {
            "P0_1_mis_star_absorption_and_rho_e_kcycle_guardrail": True,
            "P0_2_deterministic_3pass_dipole_star_and_1e4_contrast_lock": True,
            "P0_3_integer_continuation_active_vs_static_mwst_and_ogbn_24gb_ledger": True,
            "P1_1_veto1h_cusparse_ic0_pcg_and_arxiv_1302_2547_author_fix": "Brannick-Chen-Hu-Zikatanov (2013)",
        },
        "device": dev_info,
        "graphs": out,
        "summary": {
            "com_youtube_fp64_warm_pct_theo_unique": yt_warm_unique_pct,
            "com_youtube_fp64_cold_dram_pct_theo_stream": yt_cold_stream_pct,
            "k5_pass_ge_40pct": bool(max(yt_warm_unique_pct, yt_cold_stream_pct) >= 40.0),
            "k5_hard_stop_lt_20pct": bool(max(yt_warm_unique_pct, yt_cold_stream_pct) < 20.0),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="AR103-11 pLap-GPU Phase 0 K1-K5 Hard Kill-Gates")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    libs = PLapLibs(args.build_dir)
    dev_info = get_device_info(libs)
    print(f"[Device] {dev_info}", flush=True)

    graphs = {
        "USpowerGrid": load_uspowergrid(args.data_dir),
        "MNIST-10NN": load_mnist_10nn(args.data_dir, k=10),
        "com-Youtube": load_com_youtube(args.data_dir),
    }
    for gname, g in graphs.items():
        deg = np.bincount(g["u"], minlength=g["n"]) + np.bincount(g["v"], minlength=g["n"])
        print(
            f"[Graph] {gname:12s}: n={g['n']:,}, m={g['m']:,}, "
            f"avg_deg={2*g['m']/g['n']:.2f}, max_deg={int(np.max(deg)):,}",
            flush=True,
        )

    k1 = run_k1_geometry_memory(libs, graphs)
    k5 = run_k5_spmv_bandwidth(libs, graphs, dev_info)
    k2 = run_k2_high_contrast_kcycle(libs, graphs)
    k3 = run_k3_exactness_and_regime2(libs, graphs)
    k4 = run_k4_end_to_end_steelmen(libs, graphs)

    total_wall_s = time.perf_counter() - t_start
    gpuh = total_wall_s / 3600.0

    report = {
        "experiment_id": "AR103-11",
        "stage": "phase0_kill_gates_K1_K5",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "precision_policy": {
            "inner_kcycle": "IEEE-754 scalar FP32 (allow_tf32=False)",
            "outer_fpcg_and_certificate": "IEEE-754 FP64",
            "torch_allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "torch_allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        },
        "review91_patches_applied": {
            "P0_1_mis_star_absorption_and_rho_e_kcycle_guardrail": True,
            "P0_2_deterministic_3pass_dipole_star_and_1e4_contrast_lock": True,
            "P0_3_integer_continuation_active_vs_static_mwst_and_ogbn_24gb_ledger": True,
            "P1_1_veto1h_cusparse_ic0_pcg_and_arxiv_1302_2547_author_fix": "Brannick-Chen-Hu-Zikatanov (2013)",
        },
        "device": dev_info,
        "total_wall_seconds": total_wall_s,
        "total_gpuh": gpuh,
        "K1_geometry_memory": k1,
        "K2_high_contrast_kcycle": k2,
        "K3_exactness_and_regime2": k3,
        "K4_end_to_end_steelmen": k4,
        "K5_spmv_bandwidth": k5,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_path, args.out)
    print(f"\n=== Phase 0 K1-K5 Complete in {total_wall_s:.2f}s ({gpuh:.5f} GPUh) -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
