"""Phase 0.5 Binary Hard-Gate Benchmark (<= 0.12 GPUh) for AR103-11 (pLap-GPU).

Directly answers the two decisive Gate-1 go/no-go questions:
  1. Eliminates the 7.8s CPU std::sort MWST confound via GPU cub::DeviceRadixSort +
     single final certification, cleanly reporting gpu_solve_ms, final_cert_ms,
     total_e2e_ms, and exact FP32 vs FP64 inner GPU speedup.
  2. Matched single-GPU head-to-head (pLap_GPU_Full vs pLap_GPU_FP64 vs Veto1E_VCycle
     vs Veto1A_Jacobi_PCG vs Veto1H_cuSPARSE_IC0) on high-contrast, high-diameter,
     and Regime-2 dual-flux IRLS real problems:
       - Regime 1: USpowerGrid p=20, MNIST-10NN p=20 (pushed to rel_gap <= 1e-8),
         com-Youtube p=20, roadNet-CA p=10 & p=20 (n=1.96M, m=2.76M, high-diameter
         irregular real graph for pure graph p-Laplacian optimization).
       - Regime 2: USpowerGrid, MNIST-10NN, com-Youtube, roadNet-CA x {q=11 congestion,
         p=1.1 near-l1 cut}.
  3. Evaluates the unconditional binary gate:
       PASS -> >= 3 real end-to-end problems (incl. >= 1 graph with >= 500k edges on
               high-p or Regime-2 q=11/p=1.1) where pLap_GPU_Full >= 2.0x faster than
               Veto1A_Jacobi_PCG end-to-end (after removing CPU MWST confound), plus
               explicit K-Cycle vs V-Cycle win-region characterization.
       FAIL -> Recommend honest STOP_FALSIFIED without burning Stage-0a.

Outputs: results/phase05_k4_gate.json (results/phase0_plap_checks.json is NEVER modified).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from plap_datasets import (
    load_com_youtube,
    load_mnist_10nn,
    load_roadnet_ca,
    load_uspowergrid,
    make_flow_demand,
    make_ssl_boundary,
)
from plap_solver import (
    PLapLibs,
    build_mwst_handle,
    get_device_info,
    solve_plap_primal_gpu,
    solve_regime2_dual_flux_irls_gpu,
)

# Enforce strict FP32 (allow_tf32=False) everywhere (G12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def slim_hierarchy(hs: Dict | None) -> Dict | None:
    if not hs:
        return None
    return {
        "n_levels": hs["n_levels"],
        "rho_1": round(hs["rho_1"], 4),
        "rho_e_per_level": [round(x, 4) for x in hs["rho_e_per_level"]],
        "allow_kcycle_per_level": hs["allow_kcycle_per_level"],
        "kcycle_active_levels": int(sum(hs["allow_kcycle_per_level"])),
        "w_cycle_fine_spmv": round(hs["w_cycle_fine_spmv"], 4),
        "mem_ratio_vs_l0": round(hs["mem_ratio_vs_l0"], 4),
    }


def slim_r1(res: Dict) -> Dict:
    return {
        "gpu_solve_ms": round(res["gpu_solve_ms"], 3),
        "final_cert_ms": round(res["final_cert_ms"], 3),
        "total_e2e_ms": round(res["total_e2e_ms"], 3),
        "n_mwst_builds": int(res["n_mwst_builds"]),
        "timed_out": bool(res["timed_out"]),
        "newton_steps": int(res["newton_steps"]),
        "total_linear_iters": int(res["total_linear_iters"]),
        "n_full_setups": int(res["n_full_setups"]),
        "n_refreshes": int(res["n_refreshes"]),
        "setup_ms": round(res["setup_ms"], 3),
        "refresh_ms": round(res["refresh_ms"], 3),
        "kcycle_ms": round(res["kcycle_ms"], 3),
        "spmv_f64_ms": round(res["spmv_f64_ms"], 3),
        "ortho_f64_ms": round(res["ortho_f64_ms"], 3),
        "rel_gap": float(res["cert"]["rel_gap"]),
        "max_cons_err": float(res["cert"]["max_cons_err"]),
        "primal": float(res["cert"]["primal"]),
        "dual": float(res["cert"]["dual"]),
        "mwst_sort_ms": res["cert"].get("mwst_sort_ms"),
        "mwst_dsu_ms": res["cert"].get("mwst_dsu_ms"),
        "mwst_proj_ms": res["cert"].get("mwst_proj_ms"),
        "hierarchy": slim_hierarchy(res.get("hierarchy_stats")),
    }


def slim_r2(res: Dict) -> Dict:
    return {
        "gpu_solve_ms": round(res["gpu_solve_ms"], 3),
        "init_mwst_ms": round(res["init_mwst_ms"], 3),
        "final_cert_ms": round(res["final_cert_ms"], 3),
        "total_e2e_ms": round(res["total_e2e_ms"], 3),
        "timed_out": bool(res["timed_out"]),
        "newton_steps": int(res["newton_steps"]),
        "total_linear_iters": int(res["total_linear_iters"]),
        "n_full_setups": int(res["n_full_setups"]),
        "n_refreshes": int(res["n_refreshes"]),
        "setup_ms": round(res["setup_ms"], 3),
        "refresh_ms": round(res["refresh_ms"], 3),
        "kcycle_ms": round(res["kcycle_ms"], 3),
        "spmv_f64_ms": round(res["spmv_f64_ms"], 3),
        "ortho_f64_ms": round(res["ortho_f64_ms"], 3),
        "rel_gap": float(res["cert"]["rel_gap"]),
        "max_cons_err": float(res["cert"]["max_cons_err"]),
        "primal": float(res["cert"]["primal"]),
        "dual": float(res["cert"]["dual"]),
        "hierarchy": slim_hierarchy(res.get("hierarchy_stats")),
    }


def bench_mwst_sort_speedup(libs: PLapLibs, graphs: Dict[str, Dict]) -> Dict:
    print("\n=== Section A1: GPU CUB RadixSort vs CPU std::sort MWST Micro-Bench ===", flush=True)
    out = {}
    rng = np.random.default_rng(42)
    for gname in ["com-Youtube", "roadNet-CA"]:
        g = graphs[gname]
        is_free, _ = make_ssl_boundary(g, n_per_side=5, seed=42)
        cond = np.power(10.0, rng.uniform(-6.0, 6.0, size=g["m"])).astype(np.float64)
        cond_t = torch.from_numpy(cond).cuda()
        # Warmup GPU CUB RadixSort
        h_w, _ = build_mwst_handle(libs, g["u"], g["v"], g["w"], cond_t, is_free, use_gpu_sort=True)
        libs.mwst.mwst_destroy(h_w)

        h_gpu, info_gpu = build_mwst_handle(libs, g["u"], g["v"], g["w"], cond_t, is_free, use_gpu_sort=True)
        libs.mwst.mwst_destroy(h_gpu)
        h_cpu, info_cpu = build_mwst_handle(libs, g["u"], g["v"], g["w"], cond, is_free, use_gpu_sort=False)
        libs.mwst.mwst_destroy(h_cpu)
        speedup = info_cpu["total_ms"] / max(info_gpu["total_ms"], 1e-9)
        out[gname] = {
            "n": g["n"],
            "m": g["m"],
            "cpu_std_sort_mwst_ms": round(info_cpu["total_ms"], 3),
            "gpu_cub_sort_ms": round(info_gpu["sort_ms"], 3),
            "cpu_dsu_bfs_ms": round(info_gpu["dsu_ms"], 3),
            "gpu_sorted_mwst_total_ms": round(info_gpu["total_ms"], 3),
            "speedup_vs_cpu_mwst": round(speedup, 3),
        }
        print(f"  {gname}: CPU MWST={info_cpu['total_ms']:.1f}ms -> GPU-sorted MWST={info_gpu['total_ms']:.1f}ms "
              f"(CUB sort={info_gpu['sort_ms']:.1f}ms, DSU+BFS={info_gpu['dsu_ms']:.1f}ms, {speedup:.2f}x)", flush=True)
    return out


def run_regime1_suite(libs: PLapLibs, graphs: Dict[str, Dict], rel_gap_tol: float = 1e-8) -> Dict:
    print("\n=== Section B: Regime 1 End-to-End Head-to-Head (High-p & High-Diameter) ===", flush=True)
    cases = [
        ("USpowerGrid_p20", "USpowerGrid", 20.0, 20.0, 12.0),
        ("MNIST_10NN_p20", "MNIST-10NN", 20.0, 20.0, 12.0),
        ("com_Youtube_p20", "com-Youtube", 20.0, 20.0, 12.0),
        ("roadNet_CA_p10", "roadNet-CA", 10.0, 25.0, 12.0),
        ("roadNet_CA_p20", "roadNet-CA", 20.0, 25.0, 12.0),
    ]
    out = {}
    for cname, gname, p_val, jac_cap_s, ic0_cap_s in cases:
        g = graphs[gname]
        is_free, g_vals = make_ssl_boundary(g, n_per_side=5, seed=42)
        b_vec = np.zeros(g["n"], dtype=np.float64)
        print(f"\n--- Regime 1 Case: {cname} (n={g['n']:,}, m={g['m']:,}, p={p_val}) ---", flush=True)

        # Warmup CUDA context on small call if first case
        arms_cfg = [
            ("pLap_GPU_Full_S1", dict(cycle_type=1, inner_fp64=0, smoother_steps=1, max_wall_s=30.0)),
            ("pLap_GPU_Full_S2", dict(cycle_type=1, inner_fp64=0, smoother_steps=2, max_wall_s=30.0)),
            ("pLap_GPU_KAll_S1", dict(cycle_type=2, inner_fp64=0, smoother_steps=1, max_wall_s=30.0)),
            ("pLap_GPU_FP64_S1", dict(cycle_type=1, inner_fp64=1, smoother_steps=1, max_wall_s=30.0)),
            ("Veto1E_VCycle_S1", dict(cycle_type=0, inner_fp64=0, smoother_steps=1, max_wall_s=30.0)),
            ("Veto1A_Jacobi_PCG", dict(cycle_type=-1, inner_fp64=1, smoother_steps=1, max_wall_s=jac_cap_s)),
            ("Veto1H_cuSPARSE_IC0", dict(cycle_type=-2, inner_fp64=1, smoother_steps=1, max_wall_s=ic0_cap_s)),
        ]
        # Only run KAll on roadNet-CA & USpowerGrid & com-Youtube p20 (skip redundant on MNIST if desired; actually fast enough to run all!)
        rec = {"graph": gname, "n": g["n"], "m": g["m"], "p": p_val, "arms": {}}
        for aname, kw in arms_cfg:
            res = solve_plap_primal_gpu(
                libs, g, is_free, g_vals, p_target=p_val, b_vec=b_vec,
                rel_gap_tol=rel_gap_tol, use_gpu_mwst_sort=True, single_final_cert=True,
                max_newton_per_stage=65, **kw,
            )
            s = slim_r1(res)
            rec["arms"][aname] = s
            print(f"  {aname:20s}: gpu={s['gpu_solve_ms']:8.1f}ms, cert={s['final_cert_ms']:6.1f}ms, "
                  f"e2e={s['total_e2e_ms']:8.1f}ms, nt={s['newton_steps']:3d}, lin={s['total_linear_iters']:5d}, "
                  f"gap={s['rel_gap']:.2e}, to={s['timed_out']}", flush=True)

        # Pick canonical pLap_GPU_Full = S1 (1-step Jacobi smoother, matched with Veto1E_VCycle_S1 & pLap_GPU_FP64_S1)
        a_full = rec["arms"]["pLap_GPU_Full_S1"]
        a_fp64 = rec["arms"]["pLap_GPU_FP64_S1"]
        a_vcyc = rec["arms"]["Veto1E_VCycle_S1"]
        a_jac = rec["arms"]["Veto1A_Jacobi_PCG"]
        a_ic0 = rec["arms"]["Veto1H_cuSPARSE_IC0"]
        rec["summary"] = {
            "full_converged": (not a_full["timed_out"]) and (a_full["rel_gap"] <= rel_gap_tol),
            "jacobi_converged": (not a_jac["timed_out"]) and (a_jac["rel_gap"] <= rel_gap_tol),
            "speedup_e2e_vs_jacobi": round(a_jac["total_e2e_ms"] / max(a_full["total_e2e_ms"], 1e-9), 3),
            "speedup_gpu_vs_jacobi": round(a_jac["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
            "speedup_e2e_vs_vcycle": round(a_vcyc["total_e2e_ms"] / max(a_full["total_e2e_ms"], 1e-9), 3),
            "speedup_gpu_vs_vcycle": round(a_vcyc["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
            "speedup_e2e_vs_ic0": round(a_ic0["total_e2e_ms"] / max(a_full["total_e2e_ms"], 1e-9), 3),
            "fp32_vs_fp64_gpu_speedup": round(a_fp64["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
            "s1_vs_s2_gpu_speedup": round(rec["arms"]["pLap_GPU_Full_S2"]["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
        }
        out[cname] = rec
    return out


def run_regime2_suite(libs: PLapLibs, graphs: Dict[str, Dict], rel_gap_tol: float = 1e-8) -> Dict:
    print("\n=== Section C: Regime 2 End-to-End Dual-Flux IRLS Head-to-Head (q=11 & p=1.1) ===", flush=True)
    cases = [
        ("USpowerGrid_q11_flow", "USpowerGrid", "lq_flow", 11.0, 15.0, 10.0),
        ("USpowerGrid_p1p1_cut", "USpowerGrid", "plap_low_p", 1.1, 15.0, 10.0),
        ("MNIST_10NN_q11_flow", "MNIST-10NN", "lq_flow", 11.0, 20.0, 10.0),
        ("MNIST_10NN_p1p1_cut", "MNIST-10NN", "plap_low_p", 1.1, 20.0, 10.0),
        ("com_Youtube_q11_flow", "com-Youtube", "lq_flow", 11.0, 20.0, 10.0),
        ("com_Youtube_p1p1_cut", "com-Youtube", "plap_low_p", 1.1, 20.0, 10.0),
        ("roadNet_CA_q11_flow", "roadNet-CA", "lq_flow", 11.0, 25.0, 10.0),
        ("roadNet_CA_p1p1_cut", "roadNet-CA", "plap_low_p", 1.1, 25.0, 10.0),
    ]
    out = {}
    for cname, gname, mode, exp_val, jac_cap_s, ic0_cap_s in cases:
        g = graphs[gname]
        if mode == "lq_flow":
            demand_d = make_flow_demand(g, n_pairs=5, seed=101)
            r_edge, c_edge = None, None
            is_free = np.ones(g["n"], dtype=np.int32)
            g_vals = None
        else:
            is_free, g_vals = make_ssl_boundary(g, n_per_side=5, seed=42)
            demand_d, r_edge, c_edge = None, None, None

        print(f"\n--- Regime 2 Case: {cname} (n={g['n']:,}, m={g['m']:,}, mode={mode}, exp={exp_val}) ---", flush=True)
        arms_cfg = [
            ("pLap_GPU_Full_S1", dict(cycle_type=1, inner_fp64=0, smoother_steps=1, max_wall_s=30.0)),
            ("pLap_GPU_KAll_S1", dict(cycle_type=2, inner_fp64=0, smoother_steps=1, max_wall_s=30.0)),
            ("pLap_GPU_FP64_S1", dict(cycle_type=1, inner_fp64=1, smoother_steps=1, max_wall_s=30.0)),
            ("Veto1E_VCycle_S1", dict(cycle_type=0, inner_fp64=0, smoother_steps=1, max_wall_s=30.0)),
            ("Veto1A_Jacobi_PCG", dict(cycle_type=-1, inner_fp64=1, smoother_steps=1, max_wall_s=jac_cap_s)),
            ("Veto1H_cuSPARSE_IC0", dict(cycle_type=-2, inner_fp64=1, smoother_steps=1, max_wall_s=ic0_cap_s)),
        ]
        rec = {"graph": gname, "n": g["n"], "m": g["m"], "mode": mode, "exponent": exp_val, "arms": {}}
        for aname, kw in arms_cfg:
            res = solve_regime2_dual_flux_irls_gpu(
                libs, g, mode=mode, exponent=exp_val, is_free=is_free,
                g_vals=g_vals, demand_d=demand_d, r_edge=r_edge, c_edge=c_edge,
                rel_gap_tol=rel_gap_tol, use_gpu_mwst_sort=True, max_newton_per_stage=45, **kw,
            )
            s = slim_r2(res)
            rec["arms"][aname] = s
            print(f"  {aname:20s}: gpu={s['gpu_solve_ms']:8.1f}ms, cert={s['final_cert_ms']:6.1f}ms, "
                  f"e2e={s['total_e2e_ms']:8.1f}ms, nt={s['newton_steps']:3d}, lin={s['total_linear_iters']:5d}, "
                  f"gap={s['rel_gap']:.2e}, to={s['timed_out']}", flush=True)

        a_full = rec["arms"]["pLap_GPU_Full_S1"]
        a_fp64 = rec["arms"]["pLap_GPU_FP64_S1"]
        a_vcyc = rec["arms"]["Veto1E_VCycle_S1"]
        a_jac = rec["arms"]["Veto1A_Jacobi_PCG"]
        a_ic0 = rec["arms"]["Veto1H_cuSPARSE_IC0"]
        rec["summary"] = {
            "full_converged": (not a_full["timed_out"]) and (a_full["rel_gap"] <= rel_gap_tol),
            "jacobi_converged": (not a_jac["timed_out"]) and (a_jac["rel_gap"] <= rel_gap_tol),
            "speedup_e2e_vs_jacobi": round(a_jac["total_e2e_ms"] / max(a_full["total_e2e_ms"], 1e-9), 3),
            "speedup_gpu_vs_jacobi": round(a_jac["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
            "speedup_e2e_vs_vcycle": round(a_vcyc["total_e2e_ms"] / max(a_full["total_e2e_ms"], 1e-9), 3),
            "speedup_gpu_vs_vcycle": round(a_vcyc["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
            "speedup_e2e_vs_ic0": round(a_ic0["total_e2e_ms"] / max(a_full["total_e2e_ms"], 1e-9), 3),
            "fp32_vs_fp64_gpu_speedup": round(a_fp64["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
        }
        out[cname] = rec
    return out


def evaluate_binary_gate(r1: Dict, r2: Dict) -> Dict:
    all_cases = {}
    all_cases.update({f"R1:{k}": v for k, v in r1.items()})
    all_cases.update({f"R2:{k}": v for k, v in r2.items()})

    wins_ge_2x = []
    large_wins_ge_2x = []
    kcycle_vs_vcycle_summary = []

    for cid, rec in all_cases.items():
        sm = rec["summary"]
        a_full = rec["arms"]["pLap_GPU_Full_S1"]
        a_vcyc = rec["arms"]["Veto1E_VCycle_S1"]
        a_kall = rec["arms"].get("pLap_GPU_KAll_S1")
        if sm["full_converged"] and (sm["speedup_e2e_vs_jacobi"] >= 2.0 or (not sm["jacobi_converged"] and sm["speedup_e2e_vs_jacobi"] >= 2.0)):
            wins_ge_2x.append({
                "case": cid,
                "m": rec["m"],
                "full_e2e_ms": a_full["total_e2e_ms"],
                "jacobi_e2e_ms": rec["arms"]["Veto1A_Jacobi_PCG"]["total_e2e_ms"],
                "jacobi_timed_out": rec["arms"]["Veto1A_Jacobi_PCG"]["timed_out"],
                "speedup_e2e_vs_jacobi": sm["speedup_e2e_vs_jacobi"],
            })
            if rec["m"] >= 500_000:
                large_wins_ge_2x.append(cid)

        kcycle_vs_vcycle_summary.append({
            "case": cid,
            "m": rec["m"],
            "full_lin_iters": a_full["total_linear_iters"],
            "vcycle_lin_iters": a_vcyc["total_linear_iters"],
            "kall_lin_iters": a_kall["total_linear_iters"] if a_kall else None,
            "full_gpu_ms": a_full["gpu_solve_ms"],
            "vcycle_gpu_ms": a_vcyc["gpu_solve_ms"],
            "kall_gpu_ms": a_kall["gpu_solve_ms"] if a_kall else None,
            "speedup_gpu_vs_vcycle": sm["speedup_gpu_vs_vcycle"],
            "kcycle_active_levels": (a_full["hierarchy"]["kcycle_active_levels"] if a_full.get("hierarchy") else 0),
        })

    passed = (len(wins_ge_2x) >= 3) and (len(large_wins_ge_2x) >= 1)
    return {
        "rule": "PASS iff >=3 real end-to-end problems (incl. >=1 graph with >=500k edges) achieve >=2.0x e2e speedup over Veto1A_Jacobi_PCG with full_converged=True",
        "pass_count_ge_2x_vs_jacobi": len(wins_ge_2x),
        "large_graph_ge_500k_pass_count": len(large_wins_ge_2x),
        "wins_ge_2x_vs_jacobi": wins_ge_2x,
        "large_graph_wins": large_wins_ge_2x,
        "kcycle_vs_vcycle_table": kcycle_vs_vcycle_summary,
        "binary_gate_verdict": "PASS_UNLOCK_STAGE0A" if passed else "FAIL_STOP_FALSIFIED",
    }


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

    print("Loading 4 real graphs (USpowerGrid, MNIST-10NN, com-Youtube, roadNet-CA)...", flush=True)
    graphs = {
        "USpowerGrid": load_uspowergrid(data_dir),
        "MNIST-10NN": load_mnist_10nn(data_dir),
        "com-Youtube": load_com_youtube(data_dir),
        "roadNet-CA": load_roadnet_ca(data_dir),
    }
    for k, g in graphs.items():
        print(f"  {k:12s}: n={g['n']:>10,d}, m={g['m']:>10,d}", flush=True)

    mwst_bench = bench_mwst_sort_speedup(libs, graphs)
    r1 = run_regime1_suite(libs, graphs, rel_gap_tol=1e-8)
    r2 = run_regime2_suite(libs, graphs, rel_gap_tol=1e-8)
    gate = evaluate_binary_gate(r1, r2)

    elapsed_s = time.perf_counter() - t_start
    payload = {
        "meta": {
            "experiment": "AR103-11_pLap_GPU_Phase05_Binary_K4_Gate",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": dev_info,
            "allow_tf32": False,
            "total_wall_s": round(elapsed_s, 3),
            "total_gpuh": round(elapsed_s / 3600.0, 5),
            "budget_cap_gpuh": 0.12,
        },
        "mwst_gpu_sort_bench": mwst_bench,
        "regime1_end_to_end": r1,
        "regime2_end_to_end": r2,
        "binary_gate_evaluation": gate,
    }

    tmp_path = out_json.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, out_json)

    print(f"\n=== PHASE 0.5 COMPLETE in {elapsed_s:.1f}s ({elapsed_s/3600.0:.4f} GPUh) ===", flush=True)
    print(f"Binary Gate Verdict: {gate['binary_gate_verdict']} "
          f"(wins>=2x={gate['pass_count_ge_2x_vs_jacobi']}, large>=500k={gate['large_graph_ge_500k_pass_count']})", flush=True)
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
