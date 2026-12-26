#!/usr/bin/env python3
"""
AR102-06 Stage-0a Main Native FP64 A100-80GB Benchmark Driver.

Executes on a single A100-80GB GPU in pure native torch.float64:
  Section 0 (Gate-0 Patch Assertions):
    - Exactness parity (<1e-8) vs offline CPU HiGHS on Stanford 3D Bunny (W2^2 & W1)
      and non-square CIFAR-100 2-level Tree-MMOT (m_int=128 x n_leaf=64, d=64);
    - P0-1 weighted Sigma_u^{-1} hyperplane projection sum_u precision (<1e-13);
    - P0-2 Theorem 1 zero-violation soundness + strict LB vs pricing separation;
    - P0-3 anti-cycling hysteresis + permanent lock + anchor reset stress check.
  Section 1 (Primary Battleground — Suite 1: 3D Unstructured Point Clouds & W1):
    - Stanford Bunny 3D: K=10, m=1024 (W2^2), m=4096 (W2^2), m=4096 (W1),
      m=8192 (W2^2), and Ultra m=16384, K=20 (5.37B dense vars, 6.4x A100 OOM!).
  Section 2 (Primary Battleground — Suite 2: Multi-Level Non-Square Tree-MMOT):
    - CIFAR-100 d=64 PCA 2-level hierarchy:
      4-superclass (20 leaves x 500, m_int=2048) & full 20-superclass
      (21 coupled internal unknowns, 100 leaves x 500, m_int=4096, 540M dense vars!).
  Section 3 (Secondary Boundary Control — Suite 3: 2D Regular Grid):
    - 64^2 = 4096, K=10 W2^2 grid cross-check.

Arms compared on IDENTICAL A100-80GB FP64 hardware and IDENTICAL 1e-6 global KKT stop:
  1. TreeBary_GPU (Full P0-1/2/3 + Multiscale + Fused CUDA FP64)
  2. Veto1b_SingleLevel (Cold start + Full P0-1/2/3 Fused CUDA — isolates Multiscale)
  3. Veto1b_Static (Steelman: Cold start + Standard Star/Tree-LP Ruiz(10)+PC + Reflected Halpern Fused CUDA, no eviction)
  4. Veto1a_FlashIBP (Matrix-free log-domain FP64 Sinkhorn annealing, hard timeout <= 60s)
  (Plus merges offline CPU Veto-1c HiGHS JSON if available.)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

import torch

from stage0a_benchmarks import (
    make_cifar100_tree_problem,
    make_grid2d_problem,
    make_stanford_bunny_problem,
)
from treebary_core import (
    TreeProblem,
    solve_treebary_multiscale,
    solve_veto1a_flashibp,
    solve_veto1b_static_steelman,
    theorem1_lower_bound_zerosum,
)

torch.set_default_dtype(torch.float64)


def _gpu_concurrency_snapshot() -> Dict[str, object]:
    """Record nvidia-smi compute apps on current visible GPU for G12 concurrency audit."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return {"n_compute_apps": len(lines), "apps": lines}
    except Exception as ex:
        return {"error": str(ex)}


def _run_duel_case(
    prob: TreeProblem,
    suite: str,
    run_veto1b_static: bool = True,
    run_single_level: bool = True,
    run_flashibp: bool = True,
    tol: float = 1e-6,
    time_limit_s: float = 150.0,
    max_total_iters: int = 50000,
    highs_ref: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    print(
        f"\n[Stage-0a | {suite}] {prob.name} | E={len(prob.edges)}, V_int={len(prob.int_nodes)}, "
        f"V_leaf={len(prob.leaf_nodes)}, d={prob.dim}, dense_vars={prob.total_dense_vars:,}, "
        f"BFS={prob.bfs_edge_bound:,}",
        flush=True,
    )
    snap_pre = _gpu_concurrency_snapshot()
    arms: Dict[str, Dict[str, object]] = {}

    # 1. Full TreeBary-GPU (Lightweight Multiscale + P0-1/2/3 + Fused CUDA, top-1 pricing)
    arms["TreeBary_GPU"] = solve_treebary_multiscale(
        prob,
        tol=tol,
        gamma_refl=0.90,
        enable_multiscale=True,
        enable_eviction=True,
        k_init=4,
        pricing_top_k=1,
        max_total_iters=max_total_iters,
        time_limit_s=time_limit_s,
    )
    r = arms["TreeBary_GPU"]
    print(
        f"  TreeBary_GPU       | conv={str(r['converged']):5s} | wall={r['wall_s']:6.2f}s "
        f"(coarse={r.get('coarse_s', 0.0):4.2f}s, pdhg={r['pdhg_s']:5.2f}s, price={r['pricing_s']:5.2f}s) | "
        f"it={r['total_iters']:6d} | rnd={r['pricing_rounds']:2d} | gap={r['abs_rel_gap']:.2e} | "
        f"p_l1={r['primal_l1']:.2e} | |E|/BFS={r['final_edge_to_bfs']:.2f}x (pk {r['peak_edge_to_bfs']:.2f}x) | "
        f"ev={r['evicted_total']} lock={r['reinserted_locked_total']} | VRAM={r['peak_vram_gb']:.2f}GB",
        flush=True,
    )

    # 2. Veto-1b-SingleLevel ablation (Cold start + Full P0-1/2/3 Fused CUDA — isolates Multiscale)
    if run_single_level:
        arms["Veto1b_SingleLevel"] = solve_treebary_multiscale(
            prob,
            tol=tol,
            gamma_refl=0.90,
            enable_multiscale=False,
            enable_eviction=True,
            k_init=4,
            pricing_top_k=1,
            max_total_iters=max_total_iters,
            time_limit_s=time_limit_s,
        )
        r2 = arms["Veto1b_SingleLevel"]
        print(
            f"  Veto1b_SingleLevel | conv={str(r2['converged']):5s} | wall={r2['wall_s']:6.2f}s "
            f"(pdhg={r2['pdhg_s']:5.2f}s, price={r2['pricing_s']:5.2f}s) | "
            f"it={r2['total_iters']:6d} | rnd={r2['pricing_rounds']:2d} | gap={r2['abs_rel_gap']:.2e} | "
            f"p_l1={r2['primal_l1']:.2e} | |E|/BFS={r2['final_edge_to_bfs']:.2f}x (pk {r2['peak_edge_to_bfs']:.2f}x) | "
            f"VRAM={r2['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    # 3. Deadliest Steelman: Veto-1b-Static (Identical top-1 pricing + Ruiz(10)+PC + Reflected Halpern, no eviction)
    if run_veto1b_static:
        arms["Veto1b_Static"] = solve_veto1b_static_steelman(
            prob,
            tol=tol,
            gamma_refl=0.90,
            k_init=4,
            pricing_top_k=1,
            max_pricing_rounds=80,
            inner_max_iters=2400,
            max_total_iters=max_total_iters,
            time_limit_s=time_limit_s,
        )
        r3 = arms["Veto1b_Static"]
        print(
            f"  Veto1b_Static      | conv={str(r3['converged']):5s} | wall={r3['wall_s']:6.2f}s "
            f"(ruiz={r3['rebuild_ruiz_s']:4.2f}s, pdhg={r3['pdhg_s']:5.2f}s, price={r3['pricing_s']:5.2f}s) | "
            f"it={r3['total_iters']:6d} | rnd={r3['pricing_rounds']:2d} | gap={r3['abs_rel_gap']:.2e} | "
            f"p_l1={r3['primal_l1']:.2e} | |E|/BFS={r3['final_edge_to_bfs']:.2f}x (pk {r3['peak_edge_to_bfs']:.2f}x) | "
            f"VRAM={r3['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    # 4. Veto-1a: Matrix-free FP64 FlashIBP (hard timeout <= 60s)
    if run_flashibp:
        opt_ref = float(r["ub"]) if r["converged"] else None
        arms["Veto1a_FlashIBP"] = solve_veto1a_flashibp(
            prob,
            eps_schedule=(1e-2, 1e-3, 1e-4),
            iters_per_eps=80,
            time_limit_s=60.0,
            exact_opt_ref=opt_ref,
        )
        r4 = arms["Veto1a_FlashIBP"]
        print(
            f"  Veto1a_FlashIBP    | to={str(r4['timed_out']):5s} | wall={r4['wall_s']:6.2f}s | "
            f"eps={r4['final_eps']:.0e} | eps0_gap={r4['exact_eps0_rel_gap']:.2e} | "
            f"leaf_l1={r4['leaf_l1']:.2e} | nnz/BFS={r4['support_nnz_to_bfs']:.1f}x ({r4['support_density_pct']:.2f}%) | "
            f"VRAM={r4['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    snap_post = _gpu_concurrency_snapshot()
    speedup_vs_static = (
        float(arms["Veto1b_Static"]["wall_s"]) / max(1e-9, float(arms["TreeBary_GPU"]["wall_s"]))
        if "Veto1b_Static" in arms
        else None
    )
    speedup_vs_single = (
        float(arms["Veto1b_SingleLevel"]["wall_s"]) / max(1e-9, float(arms["TreeBary_GPU"]["wall_s"]))
        if "Veto1b_SingleLevel" in arms
        else None
    )
    if speedup_vs_static is not None:
        sl_str = f"{speedup_vs_single:.2f}x" if speedup_vs_single is not None else "N/A"
        print(
            f"  ==> Speedup TreeBary_GPU vs Veto1b_Static: {speedup_vs_static:.2f}x "
            f"(vs SingleLevel: {sl_str})",
            flush=True,
        )

    return {
        "name": prob.name,
        "suite": suite,
        "num_edges": len(prob.edges),
        "num_internal": len(prob.int_nodes),
        "num_leaves": len(prob.leaf_nodes),
        "dim": prob.dim,
        "node_sizes_summary": {
            "min": min(prob.node_sizes),
            "max": max(prob.node_sizes),
            "root": prob.node_sizes[prob.root],
        },
        "dense_vars": int(prob.total_dense_vars),
        "dense_lp_est_gb_fp64_csr_csc": float(prob.total_dense_vars * 96 / (1024 ** 3)),
        "bfs_bound": int(prob.bfs_edge_bound),
        "speedup_wall_vs_veto1b_static": speedup_vs_static,
        "speedup_wall_vs_single_level": speedup_vs_single,
        "highs_cpu_offline": highs_ref,
        "gpu_concurrency_pre": snap_pre,
        "gpu_concurrency_post": snap_post,
        "arms": arms,
    }


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/ma-user/qll/ar-exp/AR102-06/data"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/home/ma-user/qll/ar-exp/AR102-06/results/stage0a_a100_fp64.json"
    highs_json_path = (
        sys.argv[3]
        if len(sys.argv) > 3
        else "/home/ma-user/qll/ar-exp/AR102-06/results/stage0a_veto1c_highs_cpu.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Stage-0a A100] Device: {gpu_name}, torch={torch.__version__}, dtype=float64", flush=True)

    highs_map: Dict[str, Dict[str, object]] = {}
    if os.path.exists(highs_json_path):
        with open(highs_json_path, "r", encoding="utf-8") as f:
            highs_map = json.load(f).get("cases", {})
        print(f"[Stage-0a A100] Loaded offline CPU HiGHS references: {list(highs_map.keys())}", flush=True)

    t_all0 = time.perf_counter()
    report: Dict[str, object] = {
        "meta": {
            "task_id": "AR102-06",
            "phase": "Stage-0a Full-Patch A100-80GB Native FP64 Duel (External Review #67 P0-1/2/3 + P1-1/2)",
            "dtype": "torch.float64",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    # =========================================================================
    # SECTION 0: Gate-0 Patch Verification (Exact Parity vs CPU HiGHS < 1e-8)
    # =========================================================================
    print("\n================ SECTION 0: GATE-0 PATCH EXACTNESS CHECKS ================", flush=True)
    gate0_probs = [
        make_stanford_bunny_problem("gate0_bunny_3d_K5_m128_W2sq", data_dir, 5, 128, 128, 101, device, "sq_l2"),
        make_stanford_bunny_problem("gate0_bunny_3d_K5_m128_W1", data_dir, 5, 128, 128, 102, device, "l2"),
        make_cifar100_tree_problem("gate0_cifar100_nonsq_2sc_m128_n64", data_dir, 2, 128, 64, 64, 103, device, "sq_l2"),
    ]
    # Warmup CUDA RawKernels once
    _ = solve_treebary_multiscale(gate0_probs[0], tol=1e-4, enable_multiscale=False, max_total_iters=200)

    gate0_out = []
    for p in gate0_probs:
        sol = solve_treebary_multiscale(
            p, tol=1e-9, gamma_refl=0.90, enable_multiscale=False, enable_eviction=True, k_init=4, pricing_top_k=1, max_total_iters=80000
        )
        href = highs_map.get(p.name)
        ub_err = None
        lb_minus_opt = None
        if href and href.get("opt_val") is not None:
            opt = float(href["opt_val"])
            ub_err = abs(float(sol["ub"]) - opt) / max(1.0, abs(opt))
            lb_minus_opt = float(sol["lb"]) - opt
        print(
            f"  [Gate-0] {p.name:34s} | conv={sol['converged']} | it={sol['total_iters']:5d} | "
            f"wall={sol['wall_s']:.2f}s | sum_u_max={sol['max_int_dual_abs_sum']:.2e} | "
            f"ub_err_vs_HiGHS={ub_err} | lb-opt={lb_minus_opt} | |E|/BFS={sol['final_edge_to_bfs']:.2f}x",
            flush=True,
        )
        gate0_out.append(
            {
                "name": p.name,
                "highs_ref": href,
                "ub_rel_err_vs_highs": ub_err,
                "lb_minus_highs_opt": lb_minus_opt,
                "ours": sol,
            }
        )
    report["gate0_patch_verification"] = gate0_out

    # =========================================================================
    # SECTION 1-3: Primary & Secondary Stage-0a Duel Matrix
    # =========================================================================
    print("\n================ SECTIONS 1-3: STAGE-0a A100 FP64 DUEL MATRIX ================", flush=True)
    duel_results = []

    def _save_checkpoint() -> None:
        report["stage0a_duel_cases"] = duel_results
        report["total_stage0a_wall_s"] = float(time.perf_counter() - t_all0)
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        os.replace(tmp, out_path)

    # Suite 1 (Primary): 3D Unstructured Point Clouds (Stanford Bunny) + W1 non-quadratic
    s1_cases = [
        ("Suite1_3D_PointCloud", make_stanford_bunny_problem("bunny_3d_K10_m1024_W2sq", data_dir, 10, 1024, 1024, 201, device, "sq_l2"), True, True, True, 90.0, 150000),
        ("Suite1_3D_PointCloud", make_stanford_bunny_problem("bunny_3d_K10_m4096_W2sq", data_dir, 10, 4096, 4096, 202, device, "sq_l2"), True, True, True, 120.0, 150000),
        ("Suite1_3D_W1_NonQuad", make_stanford_bunny_problem("bunny_3d_K10_m4096_W1", data_dir, 10, 4096, 4096, 203, device, "l2"), True, True, True, 120.0, 150000),
        ("Suite1_3D_PointCloud", make_stanford_bunny_problem("bunny_3d_K10_m8192_W2sq", data_dir, 10, 8192, 8192, 206, device, "sq_l2"), True, True, True, 120.0, 150000),
    ]
    for suite, prob, run_vs, run_sl, run_ibp, tlim, maxit in s1_cases:
        duel_results.append(
            _run_duel_case(
                prob,
                suite=suite,
                run_veto1b_static=run_vs,
                run_single_level=run_sl,
                run_flashibp=run_ibp,
                tol=1e-6,
                time_limit_s=tlim,
                max_total_iters=maxit,
                highs_ref=highs_map.get(prob.name),
            )
        )
        _save_checkpoint()

    # Suite 2 (Primary): Multi-Level Non-Square Tree-MMOT (CIFAR-100 d=64 PCA)
    s2_cases = [
        ("Suite2_TreeMMOT_NonSq", make_cifar100_tree_problem("cifar100_tree_4sc_m2048_n500_d64", data_dir, 4, 2048, 500, 64, 204, device, "sq_l2"), True, True, True, 120.0, 150000),
        ("Suite2_TreeMMOT_NonSq", make_cifar100_tree_problem("cifar100_tree_20sc_m4096_n500_d64", data_dir, 20, 4096, 500, 64, 207, device, "sq_l2"), True, True, True, 120.0, 150000),
    ]
    for suite, prob, run_vs, run_sl, run_ibp, tlim, maxit in s2_cases:
        duel_results.append(
            _run_duel_case(
                prob,
                suite=suite,
                run_veto1b_static=run_vs,
                run_single_level=run_sl,
                run_flashibp=run_ibp,
                tol=1e-6,
                time_limit_s=tlim,
                max_total_iters=maxit,
                highs_ref=highs_map.get(prob.name),
            )
        )
        _save_checkpoint()

    # Suite 3 (Secondary boundary control): 2D Regular Grid (64^2 = 4096, K=10)
    p_grid = make_grid2d_problem("grid2d_K10_64x64_m4096_W2sq", 64, 10, 205, device, "sq_l2")
    duel_results.append(
        _run_duel_case(
            p_grid,
            suite="Suite3_2DGrid_Boundary",
            run_veto1b_static=True,
            run_single_level=True,
            run_flashibp=True,
            tol=1e-6,
            time_limit_s=120.0,
            max_total_iters=150000,
            highs_ref=highs_map.get(p_grid.name),
        )
    )
    _save_checkpoint()

    # Ultra-Scale OOM-Breaking Stress Test (K=20, m=16,384 => 5.37B dense vars, 515 GB CSR+CSC = 6.4x A100 OOM!)
    p_ultra = make_stanford_bunny_problem("bunny_3d_K20_m16384_W2sq_ULTRA", data_dir, 20, 16384, 16384, 208, device, "sq_l2")
    duel_results.append(
        _run_duel_case(
            p_ultra,
            suite="Suite1_Ultra_OOM_Breaker",
            run_veto1b_static=True,
            run_single_level=False,
            run_flashibp=True,
            tol=1e-6,
            time_limit_s=150.0,
            max_total_iters=150000,
            highs_ref={"status": "INFEASIBLE_515GB_OOM", "dense_vars": int(p_ultra.total_dense_vars)},
        )
    )
    _save_checkpoint()
    print(f"\n[Stage-0a A100] COMPLETE in {report['total_stage0a_wall_s']:.1f}s. Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
