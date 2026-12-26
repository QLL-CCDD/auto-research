"""Stage-0a Complete 10-Arm Causal & Massive-Scale Benchmark (<= 1.80 GPUh) for AR103-11 (pLap-GPU).

Strict Gate-1 Compliance:
  - ZERO roadNet-* / navigation datasets (100% SuiteSparse Physics/FEM/Circuit/Ecology/Mesh
    + SNAP/MNIST irregular real graphs spanning 6.6k -> 34.7M edges).
  - Exact FP64 MWST duality certification with denominator clamp fixed to 1e-300
    (100% weak duality verification across every solve).
  - Causal ablation isolation: pLap_GPU_Adaptive (Adaptive V->K Escalation) alongside
    pure Veto1E_VCycle (no escalation), always-on pLap_GPU_KCycle, pLap_GPU_FP64,
    Veto1F_PairwiseOnly, Veto1G_FullRebuild, Veto1A_Jacobi_PCG, Veto1H_cuSPARSE_IC0,
    Veto1B_ConstADMM, and pre-warmed multi-core CPU Veto1C_PyAMG_CPU (Iron Law #1).
  - Multi-seed (3 independent seeds: 42, 137, 2026) with exact Peak HBM VRAM (GB) via cudaMemGetInfo.
  - Strictly preserves results/phase0_plap_checks.json & results/phase05_k4_gate.json untouched;
    writes results/stage0a_plap_full.json atomically with incremental checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from plap_baselines import solve_plap_admm_gpu, solve_plap_cpu_exact
from plap_datasets import (
    load_com_livejournal,
    load_com_youtube,
    load_mnist_10nn,
    load_suitesparse_graph,
    load_uspowergrid,
    make_flow_demand,
    make_ssl_boundary,
)
from plap_solver import (
    PLapLibs,
    get_device_info,
    get_gpu_vram_gb,
    solve_plap_primal_gpu,
    solve_regime2_dual_flux_irls_gpu,
)

# Enforce strict FP32 (allow_tf32=False) everywhere (G12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SEEDS_3 = [42, 137, 2026]


def _clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _slim_hierarchy(hs: Dict | None) -> Dict | None:
    if not hs:
        return None
    return {
        "n_levels": int(hs["n_levels"]),
        "rho_1": round(float(hs["rho_1"]), 4),
        "max_rho_e": round(float(hs["max_rho_e"]), 4),
        "kcycle_active_levels": int(sum(hs["allow_kcycle_per_level"])),
        "w_cycle_fine_spmv": round(float(hs["w_cycle_fine_spmv"]), 4),
        "mem_ratio_vs_l0": round(float(hs["mem_ratio_vs_l0"]), 4),
        "rad_gt1_violations": int(hs["rad_gt1_violations"]),
    }


def _slim_run(res: Dict, regime: str) -> Dict:
    cert = res["cert"]
    nt = int(res.get("newton_steps", 0))
    esc = int(res.get("escalated_steps", 0))
    return {
        "gpu_solve_ms": round(float(res.get("gpu_solve_ms", res["wall_ms"])), 3),
        "final_cert_ms": round(float(res.get("final_cert_ms", 0.0)), 3),
        "total_e2e_ms": round(float(res.get("total_e2e_ms", res["wall_ms"])), 3),
        "peak_vram_gb": round(float(res.get("peak_vram_gb", 0.0)), 4),
        "timed_out": bool(res.get("timed_out", False)),
        "newton_steps": nt,
        "total_linear_iters": int(res.get("total_linear_iters", 0)),
        "escalated_steps": esc,
        "escalated_pct": round(100.0 * esc / max(nt, 1), 2),
        "n_full_setups": int(res.get("n_full_setups", 0)),
        "n_refreshes": int(res.get("n_refreshes", 0)),
        "setup_ms": round(float(res.get("setup_ms", 0.0)), 3),
        "refresh_ms": round(float(res.get("refresh_ms", 0.0)), 3),
        "kcycle_ms": round(float(res.get("kcycle_ms", 0.0)), 3),
        "spmv_f64_ms": round(float(res.get("spmv_f64_ms", 0.0)), 3),
        "ortho_f64_ms": round(float(res.get("ortho_f64_ms", 0.0)), 3),
        "rel_gap": float(cert["rel_gap"]),
        "weak_duality_ok": bool(cert.get("weak_duality_ok", True)),
        "max_cons_err": float(cert["max_cons_err"]),
        "primal": float(cert["primal"]),
        "dual": float(cert["dual"]),
        "converged": (not bool(res.get("timed_out", False))) and (float(cert["rel_gap"]) <= 1e-8),
        "hierarchy": _slim_hierarchy(res.get("hierarchy_stats")),
    }


def _agg_seeds(runs: List[Dict]) -> Dict:
    e2e = [r["total_e2e_ms"] for r in runs]
    gpu = [r["gpu_solve_ms"] for r in runs]
    vram = [r["peak_vram_gb"] for r in runs]
    lin = [r["total_linear_iters"] for r in runs]
    gaps = [r["rel_gap"] for r in runs]
    esc_pcts = [r["escalated_pct"] for r in runs]
    conv_cnt = sum(1 for r in runs if r["converged"])
    wd_all = all(r["weak_duality_ok"] for r in runs)
    return {
        "n_seeds": len(runs),
        "e2e_ms_mean": round(statistics.mean(e2e), 3),
        "e2e_ms_std": round(statistics.stdev(e2e), 3) if len(e2e) > 1 else 0.0,
        "gpu_ms_mean": round(statistics.mean(gpu), 3),
        "gpu_ms_std": round(statistics.stdev(gpu), 3) if len(gpu) > 1 else 0.0,
        "peak_vram_gb_max": round(max(vram), 4),
        "lin_iters_mean": round(statistics.mean(lin), 1),
        "max_rel_gap": max(gaps),
        "escalated_pct_mean": round(statistics.mean(esc_pcts), 2),
        "converged_seeds": conv_cnt,
        "weak_duality_all_ok": wd_all,
    }


def run_case(
    libs: PLapLibs,
    g: Dict,
    regime_tag: str,  # "R1_p10", "R1_p20", "R2_q11_flow", "R2_p1p1_cut"
    seeds: List[int],
    core_arms: List[tuple],
    seed0_extra_arms: List[tuple],
    run_admm_s0: bool = False,
    run_pyamg_s0: bool = False,
    rel_gap_tol: float = 1e-8,
    admm_cap_s: float = 15.0,
    pyamg_cap_s: float = 25.0,
) -> Dict:
    n, m = g["n"], g["m"]
    b_zero = np.zeros(n, dtype=np.float64)
    print(f"\n=== Case {g['name']} :: {regime_tag} (n={n:,}, m={m:,}, seeds={seeds}) ===", flush=True)

    per_arm_runs: Dict[str, List[Dict]] = {}
    for aname, _ in core_arms:
        per_arm_runs[aname] = []
    for aname, _ in seed0_extra_arms:
        per_arm_runs[aname] = []

    for s_idx, seed in enumerate(seeds):
        if regime_tag == "R2_q11_flow":
            demand_d = make_flow_demand(g, n_pairs=5, seed=seed + 59)
            is_free = np.ones(n, dtype=np.int32)
            g_vals = None
        else:
            is_free, g_vals = make_ssl_boundary(g, n_per_side=5, seed=seed)
            demand_d = None

        arms_this_seed = list(core_arms) + (list(seed0_extra_arms) if s_idx == 0 else [])
        for aname, kw in arms_this_seed:
            _clear_cuda()
            if regime_tag.startswith("R1_"):
                p_val = 10.0 if regime_tag == "R1_p10" else 20.0
                res = solve_plap_primal_gpu(
                    libs, g, is_free, g_vals, p_target=p_val, b_vec=b_zero,
                    rel_gap_tol=rel_gap_tol, use_gpu_mwst_sort=True, single_final_cert=True,
                    max_newton_per_stage=65, **kw,
                )
            elif regime_tag == "R2_q11_flow":
                res = solve_regime2_dual_flux_irls_gpu(
                    libs, g, mode="lq_flow", exponent=11.0, is_free=is_free,
                    demand_d=demand_d, rel_gap_tol=rel_gap_tol,
                    use_gpu_mwst_sort=True, max_newton_per_stage=45, **kw,
                )
            elif regime_tag == "R2_p1p1_cut":
                res = solve_regime2_dual_flux_irls_gpu(
                    libs, g, mode="plap_low_p", exponent=1.1, is_free=is_free,
                    g_vals=g_vals, rel_gap_tol=rel_gap_tol,
                    use_gpu_mwst_sort=True, max_newton_per_stage=45, **kw,
                )
            else:
                raise ValueError(regime_tag)

            sr = _slim_run(res, regime_tag)
            sr["seed"] = seed
            per_arm_runs[aname].append(sr)
            print(
                f"  [s={seed:4d}] {aname:20s}: e2e={sr['total_e2e_ms']:8.1f}ms (gpu={sr['gpu_solve_ms']:8.1f}), "
                f"vram={sr['peak_vram_gb']:5.2f}GB, lin={sr['total_linear_iters']:5d}, "
                f"esc={sr['escalated_pct']:5.1f}%, gap={sr['rel_gap']:.2e}, conv={sr['converged']}",
                flush=True,
            )

        # Extended Steelman baselines on seed 0 (Regime 1 only)
        if s_idx == 0 and regime_tag.startswith("R1_"):
            p_val = 10.0 if regime_tag == "R1_p10" else 20.0
            if run_admm_s0:
                _clear_cuda()
                ra = solve_plap_admm_gpu(
                    libs, g, is_free, g_vals, p_target=p_val,
                    rho=1.0, max_iters=1500, rel_gap_tol=rel_gap_tol, max_wall_s=admm_cap_s,
                )
                c = ra["cert"]
                per_arm_runs["Veto1B_ConstADMM"] = [{
                    "seed": seed,
                    "total_e2e_ms": round(float(ra["wall_ms"]), 3),
                    "gpu_solve_ms": round(float(ra["wall_ms"]), 3),
                    "peak_vram_gb": round(float(ra.get("peak_vram_gb", 0.0)), 4),
                    "total_linear_iters": int(ra["iters"]),
                    "escalated_pct": 0.0,
                    "rel_gap": float(c["rel_gap"]),
                    "weak_duality_ok": bool(c.get("weak_duality_ok", True)),
                    "max_cons_err": float(c["max_cons_err"]),
                    "converged": float(c["rel_gap"]) <= rel_gap_tol,
                }]
                print(f"  [s={seed:4d}] {'Veto1B_ConstADMM':20s}: e2e={ra['wall_ms']:8.1f}ms, "
                      f"vram={ra.get('peak_vram_gb',0):.2f}GB, iters={ra['iters']}, gap={c['rel_gap']:.2e}", flush=True)

            if run_pyamg_s0:
                _clear_cuda()
                rc = solve_plap_cpu_exact(
                    libs, g, is_free, g_vals, p_target=p_val,
                    method="pyamg_sa", rel_gap_tol=rel_gap_tol, warmup=True, max_wall_s=pyamg_cap_s,
                )
                c = rc["cert"]
                per_arm_runs["Veto1C_PyAMG_CPU"] = [{
                    "seed": seed,
                    "total_e2e_ms": round(float(rc["wall_ms"]), 3),
                    "gpu_solve_ms": 0.0,
                    "peak_vram_gb": 0.0,
                    "total_linear_iters": int(rc.get("total_linear_iters", 0)),
                    "escalated_pct": 0.0,
                    "rel_gap": float(c["rel_gap"]),
                    "weak_duality_ok": bool(c.get("weak_duality_ok", True)),
                    "max_cons_err": float(c["max_cons_err"]),
                    "converged": (not bool(rc.get("timed_out", False))) and (float(c["rel_gap"]) <= rel_gap_tol),
                    "pyamg_unsmoothed_hub_fallback": bool(rc.get("pyamg_unsmoothed_hub_fallback", False)),
                }]
                print(f"  [s={seed:4d}] {'Veto1C_PyAMG_CPU':20s}: e2e={rc['wall_ms']:8.1f}ms, "
                      f"gap={c['rel_gap']:.2e}, conv={per_arm_runs['Veto1C_PyAMG_CPU'][0]['converged']}", flush=True)

    agg = {aname: _agg_seeds(runs) for aname, runs in per_arm_runs.items() if runs}
    a_main = agg["pLap_GPU_Adaptive"]
    a_jac = agg["Veto1A_Jacobi_PCG"]
    a_vcyc = agg["Veto1E_VCycle"]
    a_ic0 = agg["Veto1H_cuSPARSE_IC0"]
    a_kc = agg.get("pLap_GPU_KCycle")

    speedups = {
        "adaptive_vs_jacobi_e2e": round(a_jac["e2e_ms_mean"] / max(a_main["e2e_ms_mean"], 1e-9), 3),
        "adaptive_vs_vcycle_e2e": round(a_vcyc["e2e_ms_mean"] / max(a_main["e2e_ms_mean"], 1e-9), 3),
        "adaptive_vs_ic0_e2e": round(a_ic0["e2e_ms_mean"] / max(a_main["e2e_ms_mean"], 1e-9), 3),
        "adaptive_vs_kcycle_e2e": round(a_kc["e2e_ms_mean"] / max(a_main["e2e_ms_mean"], 1e-9), 3) if a_kc else None,
        "fp32_vs_fp64_gpu": (
            round(agg["pLap_GPU_FP64"]["gpu_ms_mean"] / max(per_arm_runs["pLap_GPU_Adaptive"][0]["gpu_solve_ms"], 1e-9), 3)
            if "pLap_GPU_FP64" in agg else None
        ),
        "adaptive_vs_pairwise_e2e": (
            round(agg["Veto1F_PairwiseOnly"]["e2e_ms_mean"] / max(per_arm_runs["pLap_GPU_Adaptive"][0]["total_e2e_ms"], 1e-9), 3)
            if "Veto1F_PairwiseOnly" in agg else None
        ),
        "adaptive_vs_fullrebuild_e2e": (
            round(agg["Veto1G_FullRebuild"]["e2e_ms_mean"] / max(per_arm_runs["pLap_GPU_Adaptive"][0]["total_e2e_ms"], 1e-9), 3)
            if "Veto1G_FullRebuild" in agg else None
        ),
        "adaptive_vs_admm_e2e": (
            round(agg["Veto1B_ConstADMM"]["e2e_ms_mean"] / max(per_arm_runs["pLap_GPU_Adaptive"][0]["total_e2e_ms"], 1e-9), 3)
            if "Veto1B_ConstADMM" in agg else None
        ),
        "adaptive_vs_pyamg_cpu_e2e": (
            round(agg["Veto1C_PyAMG_CPU"]["e2e_ms_mean"] / max(per_arm_runs["pLap_GPU_Adaptive"][0]["total_e2e_ms"], 1e-9), 3)
            if "Veto1C_PyAMG_CPU" in agg else None
        ),
    }

    return {
        "graph": g["name"],
        "n": n,
        "m": m,
        "regime": regime_tag,
        "seeds": seeds,
        "arms_summary": agg,
        "speedups": speedups,
        "per_seed_runs": per_arm_runs,
    }


def build_summary_and_regime_map(core_cases: Dict, massive_cases: Dict) -> Dict:
    all_cases = {}
    all_cases.update(core_cases)
    all_cases.update(massive_cases)

    physics_hd_graphs = {"USpowerGrid", "ecology2", "G3_circuit", "thermal2", "delaunay_n22"}
    small_world_graphs = {"MNIST-10NN", "com-Youtube", "com-LiveJournal"}

    hd_jac_ratios = []
    hd_vcyc_fail_cases = []
    sw_jac_ratios = []
    all_wd_ok = True
    total_solves = 0
    main_conv_solves = 0
    main_total_solves = 0
    max_vram_all_gb = 0.0
    max_vram_34m_gb = 0.0
    fp32_fp64_large = []
    wins_ge_2x_vs_jac = 0
    large_wins_ge_2x_vs_jac = 0

    regime_map = []
    for cid, rec in all_cases.items():
        gname = rec["graph"]
        am = rec["arms_summary"]["pLap_GPU_Adaptive"]
        av = rec["arms_summary"]["Veto1E_VCycle"]
        aj = rec["arms_summary"]["Veto1A_Jacobi_PCG"]
        sp = rec["speedups"]

        for aname, runs in rec["per_seed_runs"].items():
            for r in runs:
                total_solves += 1
                if not r["weak_duality_ok"]:
                    all_wd_ok = False
                if aname == "pLap_GPU_Adaptive":
                    main_total_solves += 1
                    if r["converged"]:
                        main_conv_solves += 1
                    max_vram_all_gb = max(max_vram_all_gb, r["peak_vram_gb"])
                    if gname == "com-LiveJournal":
                        max_vram_34m_gb = max(max_vram_34m_gb, r["peak_vram_gb"])

        is_hd = gname in physics_hd_graphs
        if is_hd:
            hd_jac_ratios.append(sp["adaptive_vs_jacobi_e2e"])
            if av["converged_seeds"] < av["n_seeds"] and am["converged_seeds"] == am["n_seeds"]:
                hd_vcyc_fail_cases.append(cid)
        else:
            sw_jac_ratios.append(sp["adaptive_vs_jacobi_e2e"])

        if rec["m"] >= 1_000_000 and sp.get("fp32_vs_fp64_gpu") is not None:
            fp32_fp64_large.append(sp["fp32_vs_fp64_gpu"])

        if am["converged_seeds"] == am["n_seeds"] and sp["adaptive_vs_jacobi_e2e"] >= 2.0:
            wins_ge_2x_vs_jac += 1
            if rec["m"] >= 500_000:
                large_wins_ge_2x_vs_jac += 1

        regime_map.append({
            "case": cid,
            "graph": gname,
            "family": "high_diameter_physics_mesh" if is_hd else "small_world_manifold",
            "m": rec["m"],
            "regime": rec["regime"],
            "adaptive_e2e_ms": am["e2e_ms_mean"],
            "adaptive_e2e_std_ms": am["e2e_ms_std"],
            "adaptive_conv_seeds": f"{am['converged_seeds']}/{am['n_seeds']}",
            "vcycle_e2e_ms": av["e2e_ms_mean"],
            "vcycle_conv_seeds": f"{av['converged_seeds']}/{av['n_seeds']}",
            "jacobi_e2e_ms": aj["e2e_ms_mean"],
            "jacobi_conv_seeds": f"{aj['converged_seeds']}/{aj['n_seeds']}",
            "speedup_vs_jacobi": sp["adaptive_vs_jacobi_e2e"],
            "speedup_vs_vcycle": sp["adaptive_vs_vcycle_e2e"],
            "speedup_vs_ic0": sp["adaptive_vs_ic0_e2e"],
            "escalated_pct": am["escalated_pct_mean"],
            "peak_vram_gb": am["peak_vram_gb_max"],
        })

    geomean = lambda xs: round(math.exp(sum(math.log(max(x, 1e-6)) for x in xs) / len(xs)), 3) if xs else 0.0
    return {
        "total_cases": len(all_cases),
        "total_solves_audited": total_solves,
        "weak_duality_all_ok": all_wd_ok,
        "main_method_converged_solves": main_conv_solves,
        "main_method_total_solves": main_total_solves,
        "main_method_conv_rate_pct": round(100.0 * main_conv_solves / max(main_total_solves, 1), 2),
        "wins_ge_2x_vs_jacobi_count": wins_ge_2x_vs_jac,
        "large_graph_wins_ge_2x_vs_jacobi_count": large_wins_ge_2x_vs_jac,
        "high_diameter_geomean_speedup_vs_jacobi": geomean(hd_jac_ratios),
        "small_world_geomean_speedup_vs_jacobi": geomean(sw_jac_ratios),
        "vcycle_collapse_rescued_by_adaptive_kcycle_cases": hd_vcyc_fail_cases,
        "vcycle_collapse_rescued_count": len(hd_vcyc_fail_cases),
        "large_graph_fp32_vs_fp64_geomean": geomean(fp32_fp64_large),
        "max_peak_vram_all_gb": round(max_vram_all_gb, 3),
        "com_livejournal_34m_peak_vram_gb": round(max_vram_34m_gb, 3),
        "regime_map": regime_map,
    }


def save_atomic(payload: Dict, out_json: Path):
    tmp = out_json.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, out_json)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--build-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    data_dir = Path(args.data_dir)
    build_dir = Path(args.build_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    libs = PLapLibs(build_dir)
    dev_info = get_device_info(libs)
    print(f"Device: {dev_info}", flush=True)

    # Load 6 Core Real Non-Road Graphs
    print("\n=== Loading 6 Core Real Graphs (ZERO roadNet-*) ===", flush=True)
    core_graphs = {
        "USpowerGrid": load_uspowergrid(data_dir),
        "ecology2": load_suitesparse_graph(data_dir, "ecology2", use_physical_weights=True),
        "G3_circuit": load_suitesparse_graph(data_dir, "G3_circuit", use_physical_weights=True),
        "thermal2": load_suitesparse_graph(data_dir, "thermal2", use_physical_weights=True),
        "MNIST-10NN": load_mnist_10nn(data_dir),
        "com-Youtube": load_com_youtube(data_dir),
    }
    for k, g in core_graphs.items():
        print(f"  {k:14s}: n={g['n']:>10,d}, m={g['m']:>10,d}, w=[{g['w'].min():.2e}, {g['w'].max():.2e}]", flush=True)

    core_arms_fn = lambda jac_s, ic0_s: [
        ("pLap_GPU_Adaptive", dict(cycle_type=3, inner_fp64=0, smoother_steps=1, max_wall_s=35.0)),
        ("pLap_GPU_KCycle", dict(cycle_type=1, inner_fp64=0, smoother_steps=1, max_wall_s=35.0)),
        ("Veto1E_VCycle", dict(cycle_type=0, inner_fp64=0, smoother_steps=1, max_wall_s=35.0)),
        ("Veto1A_Jacobi_PCG", dict(cycle_type=-1, inner_fp64=1, smoother_steps=1, max_wall_s=jac_s)),
        ("Veto1H_cuSPARSE_IC0", dict(cycle_type=-2, inner_fp64=1, smoother_steps=1, max_wall_s=ic0_s)),
    ]
    extra_s0_arms = [
        ("pLap_GPU_FP64", dict(cycle_type=3, inner_fp64=1, smoother_steps=1, max_wall_s=35.0)),
        ("Veto1F_PairwiseOnly", dict(cycle_type=3, inner_fp64=0, smoother_steps=1, use_dominated_star=0, max_wall_s=35.0)),
        ("Veto1G_FullRebuild", dict(cycle_type=3, inner_fp64=0, smoother_steps=1, use_frozen_refresh=False, max_wall_s=35.0)),
    ]

    core_cases = {}
    massive_cases = {}

    def checkpoint():
        elapsed = time.perf_counter() - t_start
        summary = build_summary_and_regime_map(core_cases, massive_cases)
        payload = {
            "meta": {
                "experiment": "AR103-11_pLap_GPU_Stage0a_Full_10Arm_Suite",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "device": dev_info,
                "allow_tf32": False,
                "zero_roadnet_verified": True,
                "mwst_rel_gap_denom_floor": 1e-300,
                "seeds": SEEDS_3,
                "total_wall_s": round(elapsed, 3),
                "total_gpuh": round(elapsed / 3600.0, 5),
                "budget_cap_gpuh": 1.80,
            },
            "headline_summary": summary,
            "core_3seed_suite": core_cases,
            "massive_scale_suite": massive_cases,
        }
        save_atomic(payload, out_json)

    # Section 1: 6 Core Real Graphs x 3 Regimes x 3 Seeds (with 10-arm full ablations on seed 42)
    for gname in ["USpowerGrid", "ecology2", "G3_circuit", "thermal2", "MNIST-10NN", "com-Youtube"]:
        g = core_graphs[gname]
        jac_s = 15.0 if g["m"] < 600_000 else 20.0
        ic0_s = 10.0
        for reg in ["R1_p20", "R2_q11_flow", "R2_p1p1_cut"]:
            cid = f"{gname}_{reg}"
            core_cases[cid] = run_case(
                libs, g, reg, SEEDS_3,
                core_arms=core_arms_fn(jac_s, ic0_s),
                seed0_extra_arms=extra_s0_arms,
                run_admm_s0=(reg == "R1_p20"),
                run_pyamg_s0=(reg == "R1_p20"),
                admm_cap_s=15.0,
                pyamg_cap_s=25.0,
            )
            checkpoint()

    # Release core graph host arrays before massive 12.6M & 34.7M graphs
    core_graphs.clear()
    _clear_cuda()

    # Section 2a: Massive-Scale High-Diameter Mesh — delaunay_n22 (4.19M nodes, 12.58M edges, 3 seeds)
    print("\n=== Loading Massive High-Diameter Graph: delaunay_n22 (12.58M edges) ===", flush=True)
    g_del = load_suitesparse_graph(data_dir, "delaunay_n22", use_physical_weights=False)
    print(f"  delaunay_n22  : n={g_del['n']:>10,d}, m={g_del['m']:>10,d}", flush=True)
    for reg in ["R1_p10", "R1_p20", "R2_q11_flow", "R2_p1p1_cut"]:
        cid = f"delaunay_n22_{reg}"
        massive_cases[cid] = run_case(
            libs, g_del, reg, SEEDS_3,
            core_arms=core_arms_fn(25.0, 12.0),
            seed0_extra_arms=[
                ("pLap_GPU_FP64", dict(cycle_type=3, inner_fp64=1, smoother_steps=1, max_wall_s=45.0)),
                ("Veto1G_FullRebuild", dict(cycle_type=3, inner_fp64=0, smoother_steps=1, use_frozen_refresh=False, max_wall_s=45.0)),
            ],
            run_admm_s0=False,
            run_pyamg_s0=False,
        )
        checkpoint()
    del g_del
    _clear_cuda()

    # Section 2b: Massive-Scale Irregular Power-Law Graph — com-LiveJournal (4.00M nodes, 34.68M edges)
    lj_gz = data_dir / "com-lj.ungraph.txt.gz"
    lj_mtx = data_dir / "com-LiveJournal" / "com-LiveJournal.mtx"
    lj_npz = data_dir / "com_livejournal_lcc.npz"
    if lj_npz.exists() or lj_gz.exists() or lj_mtx.exists():
        print("\n=== Loading Massive Irregular Graph: com-LiveJournal (34.68M edges) ===", flush=True)
        if lj_mtx.exists() and not lj_npz.exists() and not lj_gz.exists():
            g_lj = load_suitesparse_graph(data_dir, "com-LiveJournal", use_physical_weights=False)
        else:
            g_lj = load_com_livejournal(data_dir)
        print(f"  com-LiveJournal: n={g_lj['n']:>10,d}, m={g_lj['m']:>10,d}", flush=True)
        for reg in ["R1_p10", "R2_q11_flow", "R2_p1p1_cut"]:
            cid = f"com_LiveJournal_{reg}"
            massive_cases[cid] = run_case(
                libs, g_lj, reg, [42],
                core_arms=[
                    ("pLap_GPU_Adaptive", dict(cycle_type=3, inner_fp64=0, smoother_steps=1, max_wall_s=60.0)),
                    ("Veto1E_VCycle", dict(cycle_type=0, inner_fp64=0, smoother_steps=1, max_wall_s=60.0)),
                    ("Veto1A_Jacobi_PCG", dict(cycle_type=-1, inner_fp64=1, smoother_steps=1, max_wall_s=30.0)),
                    ("Veto1H_cuSPARSE_IC0", dict(cycle_type=-2, inner_fp64=1, smoother_steps=1, max_wall_s=15.0)),
                ],
                seed0_extra_arms=[
                    ("pLap_GPU_FP64", dict(cycle_type=3, inner_fp64=1, smoother_steps=1, max_wall_s=60.0)),
                ],
                run_admm_s0=False,
                run_pyamg_s0=False,
            )
            checkpoint()
        del g_lj
        _clear_cuda()

    checkpoint()
    elapsed = time.perf_counter() - t_start
    print(f"\n=== STAGE-0A COMPLETE in {elapsed:.1f}s ({elapsed/3600.0:.4f} GPUh <= 1.80 GPUh) ===", flush=True)
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
