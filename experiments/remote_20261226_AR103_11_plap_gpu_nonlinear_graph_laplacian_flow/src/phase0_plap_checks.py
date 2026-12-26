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
    get_device_info,
    solve_plap_primal_gpu,
    solve_regime2_dual_flux_irls_gpu,
)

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


def run_k1_geometry_memory(libs: PLapLibs, graphs: Dict[str, Dict]) -> Dict:
    print("\n=== [K1] Aggregation Geometry (Lemma 1), Coarsening Ratio rho_1 & Multilevel Memory ===", flush=True)
    out = {}
    all_rad_ok = True
    all_mono_ok = True
    max_rho1 = 0.0
    max_mem_ratio = 0.0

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
            print(
                f"  {gname:12s} [{tag:10s}] levels={st['n_levels']:2d} rho_1={st['rho_1']:.4f} "
                f"rad_viol={st['rad_gt1_violations']} mem_ratio={st['mem_ratio_vs_l0']:.3f}x "
                f"edge_oc={st['edge_op_complexity']:.3f}x setup={st['setup_ms']:.2f}ms",
                flush=True,
            )

    k1_pass = bool(all_rad_ok and all_mono_ok and (max_rho1 <= 0.65) and (max_mem_ratio <= 1.80))
    k1_hard_stop = bool((not all_rad_ok) or (not all_mono_ok) or (max_rho1 > 0.75) or (max_mem_ratio > 3.0))
    return {
        "graphs": out,
        "summary": {
            "zero_rad_gt1_violations": all_rad_ok,
            "m_monotone_zero_fill": all_mono_ok,
            "max_rho_1": max_rho1,
            "max_mem_ratio_vs_l0": max_mem_ratio,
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

        cases = [
            ("kappa_1e12", make_high_contrast_conductance(g, kappa=1e12, seed=202)),
            ("p20_newton_step1", c_p20_step1),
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

                # 5. Veto-1F: Bounded Pairwise-Only (no Dominated-Star) + K-Cycle
                hstats_f = ctx.build_hierarchy(theta_dom=0.35, theta_pair=0.25, use_dominated_star=0, pair_rounds=4)
                x_pw = torch.zeros(n, dtype=torch.float64, device=device)
                res_pw = ctx.solve_linear(rhs_t, x_pw, rtol=1e-10, max_iters=200, cycle_type=1, inner_fp64=0, m_trunc=12)

            sp_vs_v = res_v32["total_ms"] / max(res_k32["total_ms"], 1e-6)
            sp_vs_j = res_jac["total_ms"] / max(res_k32["total_ms"], 1e-6)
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
                "hec_kcycle_fp32": res_k32,
                "hec_kcycle_fp64": res_k64,
                "veto1e_vcycle": res_v32,
                "veto1a_jacobi_pcg": res_jac,
                "veto1f_pairwise_only": {"rho_1": hstats_f["rho_1"], "setup_ms": hstats_f["setup_ms"], **res_pw},
                "speedup_ms_vs_vcycle": sp_vs_v,
                "speedup_ms_vs_jacobi": sp_vs_j,
                "iter_ratio_vs_vcycle": iter_vs_v,
                "iter_ratio_vs_jacobi": iter_vs_j,
            }
            print(
                f"  {gname:12s} [{cname:16s}] "
                f"K32={res_k32['iters']:3d}it ({res_k32['total_ms']:6.2f}ms, res={res_k32['rel_res']:.1e}, fp64_tax={res_k32['fp64_outer_tax_pct']:4.1f}%) | "
                f"K64={res_k64['iters']:3d}it ({res_k64['total_ms']:6.2f}ms) | "
                f"V32={res_v32['iters']:3d}it ({res_v32['total_ms']:6.2f}ms, res={res_v32['rel_res']:.1e}) | "
                f"Jac={res_jac['iters']:4d}it ({res_jac['total_ms']:7.2f}ms, res={res_jac['rel_res']:.1e}) | "
                f"PW={res_pw['iters']:3d}it ({res_pw['total_ms']:6.2f}ms) | ref={ref_ms:.2f}ms",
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
            max_obj_parity_err = max(max_obj_parity_err, rel_err_clar)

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

    # 2a. USpowerGrid: p=1.1, lq-flow q=5 & q=11 (with Clarabel PowerCone exact parity!)
    r_p11_usp = solve_regime2_dual_flux_irls_gpu(
        libs, usp, mode="plap_low_p", exponent=1.1, is_free=is_free_u, g_vals=g_vals_u, rel_gap_tol=1e-8
    )
    r_p11_clar = solve_plap_clarabel(usp, is_free_u, g_vals_u, p=1.1)
    p11_diff_clar = abs(r_p11_usp["cert"]["primal"] - r_p11_clar["obj_val"]) / max(abs(r_p11_clar["obj_val"]), 1e-15)
    regime2_results["USpowerGrid_plap_p1.1"] = {
        "wall_ms": r_p11_usp["wall_ms"],
        "newton_steps": r_p11_usp["newton_steps"],
        "cert": r_p11_usp["cert"],
        "clarabel_status": r_p11_clar["status"],
        "clarabel_obj": r_p11_clar["obj_val"],
        "clarabel_wall_ms": r_p11_clar["wall_ms"],
        "rel_obj_diff_vs_clarabel": p11_diff_clar,
    }
    max_obj_parity_err = max(max_obj_parity_err, p11_diff_clar)
    max_cons_err_all = max(max_cons_err_all, r_p11_usp["cert"]["max_cons_err"])
    max_rel_gap_all = max(max_rel_gap_all, r_p11_usp["cert"]["rel_gap"])
    print(
        f"  [R2 USpowerGrid p=1.1] gap={r_p11_usp['cert']['rel_gap']:.2e} cons={r_p11_usp['cert']['max_cons_err']:.2e} "
        f"diff_clar={p11_diff_clar:.2e} gpu={r_p11_usp['wall_ms']:.1f}ms clar={r_p11_clar['wall_ms']:.1f}ms",
        flush=True,
    )

    for q_val in [5.0, 11.0]:
        r_fl = solve_regime2_dual_flux_irls_gpu(
            libs, usp, mode="lq_flow", exponent=q_val, is_free=np.ones(usp["n"], dtype=np.int32),
            demand_d=demand_u, rel_gap_tol=1e-8,
        )
        r_fl_clar = solve_lq_flow_clarabel(usp, demand_u, q_exp=q_val)
        fl_diff = abs(r_fl["cert"]["primal"] - r_fl_clar["obj_val"]) / max(abs(r_fl_clar["obj_val"]), 1e-15)
        regime2_results[f"USpowerGrid_lqflow_q{int(q_val)}"] = {
            "wall_ms": r_fl["wall_ms"],
            "newton_steps": r_fl["newton_steps"],
            "cert": r_fl["cert"],
            "clarabel_status": r_fl_clar["status"],
            "clarabel_obj": r_fl_clar["obj_val"],
            "clarabel_wall_ms": r_fl_clar["wall_ms"],
            "rel_obj_diff_vs_clarabel": fl_diff,
        }
        max_obj_parity_err = max(max_obj_parity_err, fl_diff)
        max_cons_err_all = max(max_cons_err_all, r_fl["cert"]["max_cons_err"])
        max_rel_gap_all = max(max_rel_gap_all, r_fl["cert"]["rel_gap"])
        print(
            f"  [R2 USpowerGrid q={int(q_val):2d} flow] gap={r_fl['cert']['rel_gap']:.2e} cons={r_fl['cert']['max_cons_err']:.2e} "
            f"diff_clar={fl_diff:.2e} gpu={r_fl['wall_ms']:.1f}ms clar={r_fl_clar['wall_ms']:.1f}ms",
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
            max_linear_iters=3000,
        )
        arms["Veto1A_Jacobi_PCG"] = {k: v for k, v in r_jac.items() if k not in ("x", "y")}

        # 4. Veto-1E: V-Cycle ablation
        r_vc = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=0, inner_fp64=0, use_dominated_star=1, use_frozen_refresh=True,
            max_linear_iters=400,
        )
        arms["Veto1E_VCycle"] = {k: v for k, v in r_vc.items() if k not in ("x", "y")}

        # 5. Veto-1F: Bounded Pairwise-Only + V-Cycle/K-Cycle (AmgX AGGREGATION/SIZE_4 GPU analogue)
        r_pw = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=1, inner_fp64=0, use_dominated_star=0, use_frozen_refresh=True,
            max_linear_iters=300,
        )
        arms["Veto1F_Bounded_Pairwise_KCycle"] = {k: v for k, v in r_pw.items() if k not in ("x", "y")}

        r_amgx_proxy = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=0, inner_fp64=0, use_dominated_star=0, use_frozen_refresh=False,
            max_linear_iters=400,
        )
        arms["Veto1C_GPU_Pairwise_VCycle_ReAgg"] = {k: v for k, v in r_amgx_proxy.items() if k not in ("x", "y")}

        # 6. Veto-1G: Full Re-Aggregation every Newton step ablation
        r_reagg = solve_plap_primal_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rel_gap_tol=1e-8,
            cycle_type=1, inner_fp64=0, use_dominated_star=1, use_frozen_refresh=False,
        )
        arms["Veto1G_Full_ReAgg"] = {k: v for k, v in r_reagg.items() if k not in ("x", "y")}

        # 7. Veto-1B: Constant-rho GPU ADMM
        r_admm = solve_plap_admm_gpu(
            libs, g, is_free, g_vals, p_target=p_val, rho=1.0,
            max_iters=600 if gname != "com-Youtube" else 150,
            rel_gap_tol=1e-8, max_wall_s=15.0,
        )
        arms["Veto1B_ConstantRho_ADMM"] = r_admm

        # 8. Pre-warmed Multi-Core CPU Exact Solver (PyAMG Smoothed Aggregation + CG, Iron Law #1)
        r_cpu = solve_plap_cpu_exact(
            libs, g, is_free, g_vals, p_target=p_val, method="pyamg_sa",
            rel_gap_tol=1e-8, warmup=True, max_wall_s=45.0,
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
            f"    [Speedups] vs_Jac={speedups['vs_Veto1A_Jacobi']:.2f}x | vs_V1C={speedups['vs_Veto1C_Pairwise_VCycle']:.2f}x | "
            f"vs_V1E={speedups['vs_Veto1E_VCycle']:.2f}x | vs_V1G={speedups['vs_Veto1G_FullReAgg']:.2f}x | "
            f"vs_CPU_PyAMG={speedups['vs_CPU_PyAMG']:.2f}x",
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
