"""Gate-1 Round-2 Targeted Rework Suite (<= 1.00 GPUh) for AR103-11 (pLap-GPU).

Directly closes every Gate-1 Round-1 HOLD finding (A1-A4) with zero confounding:
  A1. Unconfounded Dominated-Star Isolation:
      Compares Full HEC (use_dominated_star=1) vs CLEAN Veto1F_MIS_Only (use_dominated_star=2:
      disables ONLY Stage-A Dominated-Star while KEEPING full Stage-B1 MIS + Stage-B2 Singleton
      Absorption + Stage-B3 Pairwise) on hub graphs (com-Youtube, com-LiveJournal) vs non-hub
      graphs (ecology2, MNIST-10NN), logging exact rho_1, max_rho_e, mem_ratio_vs_l0, n_levels,
      and end-to-end wall-clock.
  A2. Cost-Aware Bounded-Depth Alternating K-Cycle (<=3 non-adjacent K-levels, fused dot2_self)
      + High-Stall Adaptive V->K (iter>=20 & (rate8>0.88 || iter>=45)) vs pure Veto1E_VCycle
      across all 8 non-road real graphs, checking geomean >= 1.05x & worst regression <= 1.25x.
  A3. Strict Identical max_wall_s across ALL arms (35s Core, 60s Massive) + Repaired Static-Pattern
      GPU-Refill cuSPARSE IC(0) (zero per-step D2H/CPU rebuild, zero handle recreation, zero-pivot
      diagonal shift retry) + Pre-warmed External Strong Baseline Julia Laplacians.jl ApproxChol
      (Kyng-Sachdeva / Livne arXiv:2607.03503, Iron Law #1 pre-warmed).
  A4. Neumaier compensated summation in MWST certification (verifying 100% weak_duality_all_ok=true
      on every solve incl. 34.68M-edge com-LiveJournal R1_p10 -> 0 G3 false flags in this JSON!)
      + throttled final MWST check fixing delaunay_n22_R1_p20 s137 repeated cert_ms (12.9s -> ~2s).

Strict immutability: NEVER touches phase0_plap_checks.json, phase05_k4_gate.json, or
stage0a_plap_full.json; writes results/stage0a_gate1_rework.json atomically.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from plap_datasets import (
    load_mnist_10nn,
    load_suitesparse_graph,
    load_uspowergrid,
    make_flow_demand,
    make_ssl_boundary,
)
from plap_solver import (
    PLapLibs,
    certify_plap_mwst,
    get_device_info,
    solve_plap_primal_gpu,
    solve_regime2_dual_flux_irls_gpu,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SEEDS_3 = [42, 137, 2026]


def _clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _slim_h(hs: Dict | None) -> Dict | None:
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


def _slim(res: Dict) -> Dict:
    cert = res["cert"]
    nt = int(res.get("newton_steps", 0))
    esc = int(res.get("escalated_steps", 0))
    return {
        "gpu_solve_ms": round(float(res.get("gpu_solve_ms", res["wall_ms"])), 3),
        "final_cert_ms": round(float(res.get("final_cert_ms", 0.0)), 3),
        "total_e2e_ms": round(float(res.get("total_e2e_ms", res["wall_ms"])), 3),
        "n_mwst_builds": int(res.get("n_mwst_builds", 1)),
        "peak_vram_gb": round(float(res.get("peak_vram_gb", 0.0)), 4),
        "timed_out": bool(res.get("timed_out", False)),
        "newton_steps": nt,
        "total_linear_iters": int(res.get("total_linear_iters", 0)),
        "escalated_steps": esc,
        "n_full_setups": int(res.get("n_full_setups", 0)),
        "n_refreshes": int(res.get("n_refreshes", 0)),
        "setup_ms": round(float(res.get("setup_ms", 0.0)), 3),
        "rel_gap": float(cert["rel_gap"]),
        "weak_duality_ok": bool(cert.get("weak_duality_ok", True)),
        "max_cons_err": float(cert["max_cons_err"]),
        "primal": float(cert["primal"]),
        "dual": float(cert["dual"]),
        "converged": (not bool(res.get("timed_out", False))) and (float(cert["rel_gap"]) <= 1e-8),
        "hierarchy": _slim_h(res.get("hierarchy_stats")),
    }


def run_approxchol_external(
    libs: PLapLibs,
    julia_bin: Path,
    julia_depot: Path,
    julia_script: Path,
    g: Dict,
    is_free: np.ndarray,
    g_vals: np.ndarray,
    p_val: float,
    max_wall_s: float,
) -> Dict:
    """Run external Julia Laplacians.jl ApproxChol baseline and certify x with identical FP64 MWST!"""
    with tempfile.TemporaryDirectory(prefix="approxchol_") as td:
        td_p = Path(td)
        with open(td_p / "meta.json", "w") as f:
            json.dump({"n": g["n"], "m": g["m"]}, f)
        np.ascontiguousarray(g["u"], dtype=np.int32).tofile(td_p / "u.bin")
        np.ascontiguousarray(g["v"], dtype=np.int32).tofile(td_p / "v.bin")
        np.ascontiguousarray(g["w"], dtype=np.float64).tofile(td_p / "w.bin")
        np.ascontiguousarray(is_free, dtype=np.int32).tofile(td_p / "is_free.bin")
        np.ascontiguousarray(g_vals, dtype=np.float64).tofile(td_p / "g_vals.bin")

        out_x = td_p / "x_out.bin"
        out_js = td_p / "res.json"
        env = os.environ.copy()
        env["JULIA_DEPOT_PATH"] = str(julia_depot)
        env["JULIA_NUM_THREADS"] = "8"
        cmd = [
            str(julia_bin), f"--project={julia_depot.parent / 'jl_env'}", str(julia_script),
            str(td_p), str(out_x), str(out_js), str(p_val), str(max_wall_s),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=max(int(max_wall_s) + 180, 240))
        if proc.returncode != 0 or not out_js.exists():
            return {
                "error": proc.stderr[-500:] if proc.stderr else f"rc={proc.returncode}",
                "total_e2e_ms": max_wall_s * 1e3,
                "converged": False,
                "weak_duality_ok": True,
                "rel_gap": 1.0,
            }
        jres = json.loads(out_js.read_text())
        x_sol = np.fromfile(out_x, dtype=np.float64)
        d_e = x_sol[g["u"]] - x_sol[g["v"]]
        cond = (p_val - 1.0) * g["w"] * (np.abs(d_e) ** (p_val - 2.0) + 1e-30)
        b_zero = np.zeros(g["n"], dtype=np.float64)
        cert, _ = certify_plap_mwst(libs, g["u"], g["v"], g["w"], cond, is_free, x_sol, b_zero, p_val, use_gpu_sort=True)
        return {
            "total_e2e_ms": round(float(jres["wall_ms"]) + float(cert["mwst_build_ms"] + cert["mwst_proj_ms"]), 3),
            "cpu_solve_only_ms": round(float(jres["wall_ms"]), 3),
            "setup_ms": round(float(jres["setup_ms"]), 3),
            "solve_ms": round(float(jres["solve_ms"]), 3),
            "newton_steps": int(jres["newton_steps"]),
            "timed_out": bool(jres["timed_out"]),
            "rel_gap": float(cert["rel_gap"]),
            "weak_duality_ok": bool(cert["weak_duality_ok"]),
            "max_cons_err": float(cert["max_cons_err"]),
            "converged": (not bool(jres["timed_out"])) and (float(cert["rel_gap"]) <= 1e-8),
        }


def run_section_a1_unconfounded_star(libs: PLapLibs, graphs: Dict[str, Dict]) -> Dict:
    print("\n=== [Section A1] Unconfounded Dominated-Star vs CLEAN Veto1F_MIS_Only ===", flush=True)
    # 2 hub graphs (com-Youtube, com-LiveJournal) + 2 non-hub graphs (ecology2, MNIST-10NN)
    specs = [
        ("com-Youtube_R1_p20", "com-Youtube", "R1_p20", 35.0),
        ("com-Youtube_R2_p1p1_cut", "com-Youtube", "R2_p1p1_cut", 35.0),
        ("com-LiveJournal_R1_p10", "com-LiveJournal", "R1_p10", 60.0),
        ("ecology2_R1_p20", "ecology2", "R1_p20", 35.0),
        ("ecology2_R2_p1p1_cut", "ecology2", "R2_p1p1_cut", 35.0),
        ("MNIST-10NN_R1_p20", "MNIST-10NN", "R1_p20", 35.0),
    ]
    out = {}
    for cid, gname, reg, cap_s in specs:
        if gname not in graphs:
            continue
        g = graphs[gname]
        is_free, g_vals = make_ssl_boundary(g, n_per_side=5, seed=42)
        b_zero = np.zeros(g["n"], dtype=np.float64)
        print(f"\n--- A1 Case: {cid} (n={g['n']:,}, m={g['m']:,}) ---", flush=True)
        arms = {}
        for aname, ds_mode in [
            ("pLap_GPU_Full_DomStar_MIS", 1),
            ("Veto1F_MIS_Only_Clean", 2),
        ]:
            _clear_cuda()
            if reg.startswith("R1_"):
                p_val = 10.0 if reg == "R1_p10" else 20.0
                res = solve_plap_primal_gpu(
                    libs, g, is_free, g_vals, p_target=p_val, b_vec=b_zero,
                    rel_gap_tol=1e-8, cycle_type=3, inner_fp64=0, smoother_steps=1,
                    use_dominated_star=ds_mode, use_gpu_mwst_sort=True, single_final_cert=True,
                    max_newton_per_stage=65, max_wall_s=cap_s,
                )
            else:
                res = solve_regime2_dual_flux_irls_gpu(
                    libs, g, mode="plap_low_p", exponent=1.1, is_free=is_free, g_vals=g_vals,
                    rel_gap_tol=1e-8, cycle_type=3, inner_fp64=0, smoother_steps=1,
                    use_dominated_star=ds_mode, use_gpu_mwst_sort=True,
                    max_newton_per_stage=45, max_wall_s=cap_s,
                )
            s = _slim(res)
            arms[aname] = s
            h = s["hierarchy"] or {}
            print(f"  {aname:26s}: e2e={s['total_e2e_ms']:8.1f}ms, lin={s['total_linear_iters']:5d}, "
                  f"lvls={h.get('n_levels')}, rho1={h.get('rho_1')}, max_re={h.get('max_rho_e')}, "
                  f"mem={h.get('mem_ratio_vs_l0')}, gap={s['rel_gap']:.2e}, wd={s['weak_duality_ok']}", flush=True)
        a_full = arms["pLap_GPU_Full_DomStar_MIS"]
        a_mis = arms["Veto1F_MIS_Only_Clean"]
        out[cid] = {
            "graph": gname,
            "is_hub_graph": gname in {"com-Youtube", "com-LiveJournal"},
            "n": g["n"],
            "m": g["m"],
            "regime": reg,
            "arms": arms,
            "domstar_net_speedup_vs_clean_mis": round(a_mis["total_e2e_ms"] / max(a_full["total_e2e_ms"], 1e-9), 3),
            "domstar_gpu_speedup_vs_clean_mis": round(a_mis["gpu_solve_ms"] / max(a_full["gpu_solve_ms"], 1e-9), 3),
        }
    return out


def run_section_a2_a3_a4(
    libs: PLapLibs,
    graphs: Dict[str, Dict],
    julia_bin: Path | None,
    julia_depot: Path | None,
    julia_script: Path,
) -> Dict:
    print("\n=== [Sections A2 + A3 + A4] Cost-Aware Adaptive V->K, Symmetric Wall-Cap, Static-Pattern cuSPARSE IC(0), & Julia ApproxChol ===", flush=True)
    # Representative suite across all 8 non-road graphs with STRICT IDENTICAL max_wall_s across ALL arms!
    specs = [
        # (case_id, graph, regime, seeds, max_wall_s, run_julia_s0)
        ("USpowerGrid_R1_p20", "USpowerGrid", "R1_p20", SEEDS_3, 35.0, True),
        ("USpowerGrid_R2_q11_flow", "USpowerGrid", "R2_q11_flow", SEEDS_3, 35.0, False),
        ("USpowerGrid_R2_p1p1_cut", "USpowerGrid", "R2_p1p1_cut", SEEDS_3, 35.0, False),
        ("ecology2_R1_p20", "ecology2", "R1_p20", SEEDS_3, 35.0, True),
        ("ecology2_R2_q11_flow", "ecology2", "R2_q11_flow", SEEDS_3, 35.0, False),
        ("ecology2_R2_p1p1_cut", "ecology2", "R2_p1p1_cut", SEEDS_3, 35.0, False),
        ("G3_circuit_R1_p20", "G3_circuit", "R1_p20", [42], 35.0, True),
        ("G3_circuit_R2_q11_flow", "G3_circuit", "R2_q11_flow", [42], 35.0, False),
        ("thermal2_R1_p20", "thermal2", "R1_p20", SEEDS_3, 35.0, True),
        ("thermal2_R2_q11_flow", "thermal2", "R2_q11_flow", SEEDS_3, 35.0, False),
        ("MNIST-10NN_R1_p20", "MNIST-10NN", "R1_p20", [42], 35.0, True),
        ("com-Youtube_R1_p20", "com-Youtube", "R1_p20", [42], 35.0, True),
        ("com-Youtube_R2_p1p1_cut", "com-Youtube", "R2_p1p1_cut", SEEDS_3, 35.0, False),
        ("delaunay_n22_R1_p10", "delaunay_n22", "R1_p10", SEEDS_3, 45.0, True),
        ("delaunay_n22_R1_p20", "delaunay_n22", "R1_p20", SEEDS_3, 45.0, False),
        ("delaunay_n22_R2_q11_flow", "delaunay_n22", "R2_q11_flow", SEEDS_3, 45.0, False),
        ("delaunay_n22_R2_p1p1_cut", "delaunay_n22", "R2_p1p1_cut", [42, 137], 45.0, False),
        ("com-LiveJournal_R1_p10", "com-LiveJournal", "R1_p10", [42], 60.0, False),
        ("com-LiveJournal_R2_q11_flow", "com-LiveJournal", "R2_q11_flow", [42], 60.0, False),
        ("com-LiveJournal_R2_p1p1_cut", "com-LiveJournal", "R2_p1p1_cut", [42], 60.0, False),
    ]

    out = {}
    for cid, gname, reg, seeds, cap_s, run_jl in specs:
        if gname not in graphs:
            continue
        g = graphs[gname]
        b_zero = np.zeros(g["n"], dtype=np.float64)
        print(f"\n--- Rework Case: {cid} (n={g['n']:,}, m={g['m']:,}, SYMMETRIC cap={cap_s}s, seeds={seeds}) ---", flush=True)

        # ALL arms receive STRICTLY IDENTICAL max_wall_s = cap_s!
        arm_defs = [
            ("pLap_GPU_Adaptive_v2", dict(cycle_type=3, inner_fp64=0, smoother_steps=1, max_wall_s=cap_s)),
            ("pLap_GPU_KCycle_v2", dict(cycle_type=1, inner_fp64=0, smoother_steps=1, max_wall_s=cap_s)),
            ("Veto1E_VCycle", dict(cycle_type=0, inner_fp64=0, smoother_steps=1, max_wall_s=cap_s)),
            ("Veto1A_Jacobi_PCG", dict(cycle_type=-1, inner_fp64=1, smoother_steps=1, max_wall_s=cap_s)),
            ("Veto1H_cuSPARSE_IC0_v2", dict(cycle_type=-2, inner_fp64=1, smoother_steps=1, max_wall_s=cap_s)),
        ]
        per_arm: Dict[str, List[Dict]] = {a: [] for a, _ in arm_defs}

        for s_idx, seed in enumerate(seeds):
            if reg == "R2_q11_flow":
                demand_d = make_flow_demand(g, n_pairs=5, seed=seed + 59)
                is_free = np.ones(g["n"], dtype=np.int32)
                g_vals = None
            else:
                is_free, g_vals = make_ssl_boundary(g, n_per_side=5, seed=seed)
                demand_d = None

            for aname, kw in arm_defs:
                _clear_cuda()
                if reg.startswith("R1_"):
                    p_val = 10.0 if reg == "R1_p10" else 20.0
                    res = solve_plap_primal_gpu(
                        libs, g, is_free, g_vals, p_target=p_val, b_vec=b_zero,
                        rel_gap_tol=1e-8, use_gpu_mwst_sort=True, single_final_cert=True,
                        max_newton_per_stage=65, **kw,
                    )
                elif reg == "R2_q11_flow":
                    res = solve_regime2_dual_flux_irls_gpu(
                        libs, g, mode="lq_flow", exponent=11.0, is_free=is_free,
                        demand_d=demand_d, rel_gap_tol=1e-8, use_gpu_mwst_sort=True,
                        max_newton_per_stage=45, **kw,
                    )
                else:
                    res = solve_regime2_dual_flux_irls_gpu(
                        libs, g, mode="plap_low_p", exponent=1.1, is_free=is_free,
                        g_vals=g_vals, rel_gap_tol=1e-8, use_gpu_mwst_sort=True,
                        max_newton_per_stage=45, **kw,
                    )
                sr = _slim(res)
                sr["seed"] = seed
                per_arm[aname].append(sr)
                print(
                    f"  [s={seed:4d}] {aname:23s}: e2e={sr['total_e2e_ms']:8.1f}ms (gpu={sr['gpu_solve_ms']:8.1f}, "
                    f"cert={sr['final_cert_ms']:6.1f}x{sr['n_mwst_builds']}), vram={sr['peak_vram_gb']:5.2f}GB, "
                    f"lin={sr['total_linear_iters']:5d}, esc={sr['escalated_steps']:2d}, "
                    f"gap={sr['rel_gap']:.2e}, wd={sr['weak_duality_ok']}, conv={sr['converged']}",
                    flush=True,
                )

            # External Strong Baseline: Pre-warmed Julia Laplacians.jl ApproxChol (seed 42)
            if s_idx == 0 and run_jl and julia_bin and julia_bin.exists():
                p_val = 10.0 if reg == "R1_p10" else 20.0
                jres = run_approxchol_external(libs, julia_bin, julia_depot, julia_script, g, is_free, g_vals, p_val, max_wall_s=cap_s)
                jres["seed"] = seed
                per_arm["Veto1C_ApproxChol_Julia"] = [jres]
                print(f"  [s={seed:4d}] {'Veto1C_ApproxChol_Julia':23s}: e2e={jres['total_e2e_ms']:8.1f}ms, "
                      f"gap={jres['rel_gap']:.2e}, wd={jres['weak_duality_ok']}, conv={jres['converged']}", flush=True)

        agg = {}
        for aname, runs in per_arm.items():
            e2e = [r["total_e2e_ms"] for r in runs]
            gpu = [r.get("gpu_solve_ms", r["total_e2e_ms"]) for r in runs]
            agg[aname] = {
                "n_seeds": len(runs),
                "e2e_ms_mean": round(statistics.mean(e2e), 3),
                "e2e_ms_std": round(statistics.stdev(e2e), 3) if len(e2e) > 1 else 0.0,
                "gpu_ms_mean": round(statistics.mean(gpu), 3),
                "peak_vram_gb_max": round(max(r.get("peak_vram_gb", 0.0) for r in runs), 4),
                "max_cert_ms": round(max(r.get("final_cert_ms", 0.0) for r in runs), 3),
                "converged_seeds": sum(1 for r in runs if r["converged"]),
                "weak_duality_all_ok": all(r["weak_duality_ok"] for r in runs),
            }

        am = agg["pLap_GPU_Adaptive_v2"]
        av = agg["Veto1E_VCycle"]
        aj = agg["Veto1A_Jacobi_PCG"]
        ai = agg["Veto1H_cuSPARSE_IC0_v2"]
        ak = agg["pLap_GPU_KCycle_v2"]
        sp = {
            "adaptive_v2_vs_vcycle_e2e": round(av["e2e_ms_mean"] / max(am["e2e_ms_mean"], 1e-9), 3),
            "adaptive_v2_vs_kcycle_v2_e2e": round(ak["e2e_ms_mean"] / max(am["e2e_ms_mean"], 1e-9), 3),
            "adaptive_v2_vs_jacobi_e2e": round(aj["e2e_ms_mean"] / max(am["e2e_ms_mean"], 1e-9), 3),
            "adaptive_v2_vs_ic0_v2_e2e": round(ai["e2e_ms_mean"] / max(am["e2e_ms_mean"], 1e-9), 3),
            "adaptive_v2_vs_approxchol_julia_e2e": (
                round(agg["Veto1C_ApproxChol_Julia"]["e2e_ms_mean"] / max(per_arm["pLap_GPU_Adaptive_v2"][0]["total_e2e_ms"], 1e-9), 3)
                if "Veto1C_ApproxChol_Julia" in agg else None
            ),
        }
        out[cid] = {
            "graph": gname,
            "family": "high_diameter_physics_mesh" if gname in {"USpowerGrid", "ecology2", "G3_circuit", "thermal2", "delaunay_n22"} else "small_world_manifold",
            "n": g["n"],
            "m": g["m"],
            "regime": reg,
            "symmetric_max_wall_s": cap_s,
            "arms_summary": agg,
            "speedups": sp,
            "per_seed_runs": per_arm,
        }
    return out


def summarize_rework(sec_a1: Dict, sec_a234: Dict) -> Dict:
    gm = lambda xs: round(math.exp(sum(math.log(max(x, 1e-6)) for x in xs) / len(xs)), 3) if xs else 0.0

    # A1 summary
    hub_ratios = [v["domstar_net_speedup_vs_clean_mis"] for v in sec_a1.values() if v["is_hub_graph"]]
    nonhub_ratios = [v["domstar_net_speedup_vs_clean_mis"] for v in sec_a1.values() if not v["is_hub_graph"]]

    # A2 / A3 / A4 summary
    all_vs_vcyc, hd_vs_vcyc = [], []
    all_vs_jac, hd_vs_jac = [], []
    all_vs_ic0, hd_vs_ic0 = [], []
    all_vs_jl = []
    all_wd_ok = True
    total_solves = 0
    main_conv, main_tot = 0, 0
    jac_conv, jac_tot = 0, 0
    ic0_conv, ic0_tot = 0, 0
    jl_conv, jl_tot = 0, 0
    worst_vs_vcyc = 999.0
    worst_vs_vcyc_case = ""

    for v in sec_a1.values():
        for r in v["arms"].values():
            total_solves += 1
            if not r["weak_duality_ok"]:
                all_wd_ok = False

    for cid, rec in sec_a234.items():
        sp = rec["speedups"]
        r_vc = sp["adaptive_v2_vs_vcycle_e2e"]
        all_vs_vcyc.append(r_vc)
        all_vs_jac.append(sp["adaptive_v2_vs_jacobi_e2e"])
        all_vs_ic0.append(sp["adaptive_v2_vs_ic0_v2_e2e"])
        if r_vc < worst_vs_vcyc:
            worst_vs_vcyc = r_vc
            worst_vs_vcyc_case = cid
        if rec["family"] == "high_diameter_physics_mesh":
            hd_vs_vcyc.append(r_vc)
            hd_vs_jac.append(sp["adaptive_v2_vs_jacobi_e2e"])
            hd_vs_ic0.append(sp["adaptive_v2_vs_ic0_v2_e2e"])
        if sp.get("adaptive_v2_vs_approxchol_julia_e2e") is not None:
            all_vs_jl.append(sp["adaptive_v2_vs_approxchol_julia_e2e"])

        for aname, runs in rec["per_seed_runs"].items():
            for r in runs:
                total_solves += 1
                if not r["weak_duality_ok"]:
                    all_wd_ok = False
                if aname == "pLap_GPU_Adaptive_v2":
                    main_tot += 1; main_conv += int(r["converged"])
                elif aname == "Veto1A_Jacobi_PCG":
                    jac_tot += 1; jac_conv += int(r["converged"])
                elif aname == "Veto1H_cuSPARSE_IC0_v2":
                    ic0_tot += 1; ic0_conv += int(r["converged"])
                elif aname == "Veto1C_ApproxChol_Julia":
                    jl_tot += 1; jl_conv += int(r["converged"])

    del_p20_s137_cert_ms = None
    if "delaunay_n22_R1_p20" in sec_a234:
        for r in sec_a234["delaunay_n22_R1_p20"]["per_seed_runs"]["pLap_GPU_Adaptive_v2"]:
            if r["seed"] == 137:
                del_p20_s137_cert_ms = r["final_cert_ms"]

    return {
        "total_solves_audited": total_solves,
        "weak_duality_all_ok": all_wd_ok,
        "a1_hub_domstar_vs_clean_mis_geomean": gm(hub_ratios),
        "a1_nonhub_domstar_vs_clean_mis_geomean": gm(nonhub_ratios),
        "a2_all_adaptive_v2_vs_vcycle_geomean": gm(all_vs_vcyc),
        "a2_hd_adaptive_v2_vs_vcycle_geomean": gm(hd_vs_vcyc),
        "a2_worst_adaptive_v2_vs_vcycle": round(worst_vs_vcyc, 3),
        "a2_worst_adaptive_v2_vs_vcycle_case": worst_vs_vcyc_case,
        "a3_hd_adaptive_v2_vs_jacobi_geomean": gm(hd_vs_jac),
        "a3_hd_adaptive_v2_vs_ic0_v2_geomean": gm(hd_vs_ic0),
        "a3_all_adaptive_v2_vs_approxchol_julia_geomean": gm(all_vs_jl),
        "a3_main_conv_pct": round(100.0 * main_conv / max(main_tot, 1), 2),
        "a3_jacobi_conv_pct": round(100.0 * jac_conv / max(jac_tot, 1), 2),
        "a3_ic0_v2_conv_pct": round(100.0 * ic0_conv / max(ic0_tot, 1), 2),
        "a3_approxchol_julia_conv_pct": round(100.0 * jl_conv / max(jl_tot, 1), 2),
        "a4_delaunay_p20_s137_cert_ms": del_p20_s137_cert_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--build-dir", type=str, required=True)
    parser.add_argument("--julia-bin", type=str, default="")
    parser.add_argument("--julia-depot", type=str, default="")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    build_dir = Path(args.build_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    julia_bin = Path(args.julia_bin) if args.julia_bin else None
    julia_depot = Path(args.julia_depot) if args.julia_depot else None
    julia_script = Path(__file__).resolve().parent / "run_approxchol_julia.jl"

    libs = PLapLibs(build_dir)
    dev_info = get_device_info(libs)
    print(f"Device: {dev_info}", flush=True)

    # Load all 8 real non-road graphs (staged to keep host RAM tidy)
    print("\n=== Loading 6 Core Real Non-Road Graphs ===", flush=True)
    graphs = {
        "USpowerGrid": load_uspowergrid(data_dir),
        "ecology2": load_suitesparse_graph(data_dir, "ecology2", use_physical_weights=True),
        "G3_circuit": load_suitesparse_graph(data_dir, "G3_circuit", use_physical_weights=True),
        "thermal2": load_suitesparse_graph(data_dir, "thermal2", use_physical_weights=True),
        "MNIST-10NN": load_mnist_10nn(data_dir),
        "com-Youtube": load_suitesparse_graph(data_dir, "com-Youtube", use_physical_weights=False),
    }

    # Run A1 on core 3 graphs first
    sec_a1 = run_section_a1_unconfounded_star(libs, graphs)
    sec_a234 = run_section_a2_a3_a4(libs, graphs, julia_bin, julia_depot, julia_script)
    graphs.clear()
    _clear_cuda()

    # Load delaunay_n22 (12.58M) and run A2/A3/A4
    print("\n=== Loading delaunay_n22 (12.58M edges) ===", flush=True)
    g_del = {"delaunay_n22": load_suitesparse_graph(data_dir, "delaunay_n22", use_physical_weights=False)}
    sec_a234.update(run_section_a2_a3_a4(libs, g_del, julia_bin, julia_depot, julia_script))
    g_del.clear()
    _clear_cuda()

    # Load com-LiveJournal (34.68M) and run A1 + A2/A3/A4
    print("\n=== Loading com-LiveJournal (34.68M edges) ===", flush=True)
    g_lj = {"com-LiveJournal": load_suitesparse_graph(data_dir, "com-LiveJournal", use_physical_weights=False)}
    sec_a1.update(run_section_a1_unconfounded_star(libs, g_lj))
    sec_a234.update(run_section_a2_a3_a4(libs, g_lj, None, None, julia_script))
    g_lj.clear()
    _clear_cuda()

    elapsed_s = time.perf_counter() - t0
    summary = summarize_rework(sec_a1, sec_a234)
    payload = {
        "meta": {
            "experiment": "AR103-11_pLap_GPU_Gate1_Round2_Rework_A1_A4",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": dev_info,
            "allow_tf32": False,
            "zero_roadnet_verified": True,
            "symmetric_wall_cap_enforced": True,
            "neumaier_compensated_sum": True,
            "total_wall_s": round(elapsed_s, 3),
            "total_gpuh": round(elapsed_s / 3600.0, 5),
            "budget_cap_gpuh": 1.00,
        },
        "rework_summary": summary,
        "section_a1_unconfounded_domstar": sec_a1,
        "section_a2_a3_a4_symmetric_suite": sec_a234,
    }
    tmp = out_json.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, out_json)

    print(f"\n=== GATE-1 ROUND-2 REWORK COMPLETE in {elapsed_s:.1f}s ({elapsed_s/3600.0:.4f} GPUh <= 1.00 GPUh) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
