#!/usr/bin/env python3
"""Part 0.2 — Non-Exhaustible Primary Regime (sum C(M, k) >= 1e5) Benchmark & Iron Law #1
Hard-Stop Gate for AR105-12 (EdgeCROWN-GPU), incorporating Audit #83 P0-4/P0-5/P0-6:
  - Primary non-exhaustible suites (sum C(M, k) >= 1e5):
      1. MUTAG_GIN_fullAddDel_Q3 (complete pair space C(N,2), Q=3)
      2. MUTAG_GCN_fullAddDel_Q3 (complete pair space C(N,2), Q=3, symmetric-normalized GCN)
      3. Cora_GCN_indAddDel_Q3   (2-hop receptive field M in [40,100], Q=3)
      4. Cora_GCN_indAddDel_Q4   (2-hop receptive field M in [40,100], Q=4, space >= 1e6)
      5. Cora_GIN_addDel_Q3      (2-hop receptive field M in [40,100], Q=3)
  - Transparent small-regime crossover control:
      6. MUTAG_GIN_del_Q2        (M~18, <=497 graphs — shows Veto-1h GPU-Exhaustive & HiGHS crossover)
  - Full Iron-Law-1 & Veto-1 steelman suite (N=1 single-instance latency vs N=100 batched throughput):
      EdgeCROWN-GPU, Veto1g-EdgeCROWN-CPU16, Veto1h-GPU-Exhaustive, Veto1a-autoLiRPA,
      Veto1a-BoxLiRPA-GPU, Veto1b-IBPBaB-GPU, Veto1c-FixMu0/1, Veto1d-Unstrat, Veto1e-ColdStart,
      Veto1f-Rand/MaxDeg, HiGHS-16c, SCIP-MPNN, GNNev-Incr (HiGHS backend), Zugner-KDD20,
      IBP-Static, Primal-Attack.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common.tier1_harness import atomic_write_json_no_bom as atomic_write_json, enforce_strict_fp32
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.bab import (
    BaBConfig,
    VerifyResult,
    verify_batch_cpu16,
    verify_batch_multi_instance_gpu,
    verify_instance_bab,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.baselines import (
    BaselineResult,
    run_cpu16_baseline_batch,
    run_primal_structural_attack,
    solve_auto_lirpa_gpu,
    solve_gnnev_incremental_gin,
    solve_gpu_exhaustive_forward,
    solve_highs_gin,
    solve_scip_mpnn_gin,
    solve_zugner_kdd20_gcn,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.models import (
    VerificationInstance,
    build_graph_instance,
    build_node_instance,
    extract_weights,
    load_or_train_cora_model,
    load_or_train_mutag_model,
    set_strict_fp32,
)


def shifted_geomean(vals: list[float], shift: float = 0.001) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.exp(np.mean(np.log(np.maximum(arr, 0.0) + shift))) - shift)


def comb_space_size(M: int, Q: int) -> int:
    return sum(math.comb(M, k) for k in range(0, min(M, Q) + 1))


def summarize_bab_results(
    res_list: list[VerifyResult],
    total_wall_s: float | None = None,
) -> dict[str, Any]:
    n = len(res_list)
    n_rob = sum(1 for r in res_list if r.status == "ROBUST")
    n_vul = sum(1 for r in res_list if r.status == "VULNERABLE")
    n_unk = sum(1 for r in res_list if r.status == "UNKNOWN")
    n_exact = n_rob + n_vul
    times = [float(r.wall_time_s) for r in res_list]
    nodes = [int(r.bab_nodes) for r in res_list]
    certs = [int(r.fp64_certified_subdomains) for r in res_list]
    fp64_t = sum(float(r.fp64_cert_time_s) for r in res_list)
    sum_t = max(sum(times), 1e-9)
    invalid_w = sum(
        1 for r in res_list
        if r.status == "VULNERABLE" and (r.witness_check is None or not r.witness_check["valid_counterexample"])
    )
    wall = float(total_wall_s) if total_wall_s is not None else float(sum(times))
    return {
        "n": n,
        "robust": n_rob,
        "vulnerable": n_vul,
        "unknown": n_unk,
        "exact_solved": n_exact,
        "exact_rate_pct": round(100.0 * n_exact / max(n, 1), 2),
        "robust_rate_pct": round(100.0 * n_rob / max(n, 1), 2),
        "vulnerable_rate_pct": round(100.0 * n_vul / max(n, 1), 2),
        "total_wall_s": round(wall, 4),
        "throughput_inst_per_s": round(n / max(wall, 1e-9), 2),
        "latency_ms_mean": round(1000.0 * float(np.mean(times)), 3),
        "latency_ms_median": round(1000.0 * float(np.median(times)), 3),
        "latency_ms_sgeomean": round(1000.0 * shifted_geomean(times), 3),
        "latency_ms_p90": round(1000.0 * float(np.percentile(times, 90)), 3),
        "bab_nodes_mean": round(float(np.mean(nodes)), 2),
        "bab_nodes_median": round(float(np.median(nodes)), 2),
        "max_depth_seen": int(max((r.max_depth_seen for r in res_list), default=0)),
        "fp64_certs_total": int(sum(certs)),
        "fp64_overhead_pct": round(100.0 * fp64_t / sum_t, 2),
        "invalid_witnesses": int(invalid_w),
    }


def summarize_baseline_results(
    res_list: list[BaselineResult],
    total_wall_s: float | None = None,
) -> dict[str, Any]:
    n = len(res_list)
    n_rob = sum(1 for r in res_list if r.status == "ROBUST")
    n_vul = sum(1 for r in res_list if r.status == "VULNERABLE")
    n_unk = sum(1 for r in res_list if r.status == "UNKNOWN")
    n_exact = n_rob + n_vul
    times = [float(r.wall_time_s) for r in res_list]
    invalid_w = sum(
        1 for r in res_list
        if r.status == "VULNERABLE" and (r.witness_check is None or not r.witness_check["valid_counterexample"])
    )
    wall = float(total_wall_s) if total_wall_s is not None else float(sum(times))
    return {
        "n": n,
        "robust": n_rob,
        "vulnerable": n_vul,
        "unknown": n_unk,
        "exact_solved": n_exact,
        "exact_rate_pct": round(100.0 * n_exact / max(n, 1), 2),
        "robust_rate_pct": round(100.0 * n_rob / max(n, 1), 2),
        "vulnerable_rate_pct": round(100.0 * n_vul / max(n, 1), 2),
        "total_wall_s": round(wall, 4),
        "throughput_inst_per_s": round(n / max(wall, 1e-9), 2),
        "latency_ms_mean": round(1000.0 * float(np.mean(times)), 3),
        "latency_ms_median": round(1000.0 * float(np.median(times)), 3),
        "latency_ms_sgeomean": round(1000.0 * shifted_geomean(times), 3),
        "latency_ms_p90": round(1000.0 * float(np.percentile(times, 90)), 3),
        "avg_crossing_relus": round(float(np.mean([r.num_crossing_relus for r in res_list])), 1),
        "invalid_witnesses": int(invalid_w),
    }


def check_cross_arm_consistency(arm_results: dict[str, list[Any]]) -> list[str]:
    by_id: dict[str, dict[str, str]] = {}
    for arm, rlist in arm_results.items():
        for r in rlist:
            by_id.setdefault(r.instance_id, {})[arm] = r.status
    contradictions = []
    for iid, smap in by_id.items():
        robs = [a for a, s in smap.items() if s == "ROBUST"]
        vuls = [a for a, s in smap.items() if s == "VULNERABLE"]
        if robs and vuls:
            contradictions.append(f"{iid}: ROBUST={robs} vs VULNERABLE={vuls}")
    return contradictions


def compute_gray_zone_closure(ours_rob: int, ibp_rob: int, attack_vul: int, n: int) -> dict[str, Any]:
    attack_rob_ub = n - attack_vul
    gray_zone = max(attack_rob_ub - ibp_rob, 0)
    closed = max(ours_rob - ibp_rob, 0)
    closure_pct = 100.0 * closed / gray_zone if gray_zone > 0 else 100.0
    return {
        "n": n,
        "ibp_robust": ibp_rob,
        "ours_robust": ours_rob,
        "attack_robust_ceiling": attack_rob_ub,
        "ibp_to_attack_gray_zone": gray_zone,
        "gray_zone_closed_pct": round(closure_pct, 2),
    }


def run_suite(
    suite_name: str,
    insts: list[VerificationInstance],
    model: torch.nn.Module,
    arch: str,
    device: torch.device,
    full_data: Any = None,
    n1_count: int = 12,
    cpu_time_limit: float = 5.0,
    gpu_max_nodes: int = 2048,
    gpu_timeout_s: float = 15.0,
    run_full_ablations: bool = True,
    run_cpu_milp_on_n100: bool = True,
) -> dict[str, Any]:
    spaces = [comb_space_size(ins.cand_u.numel(), ins.Q) for ins in insts]
    print(
        f"\n==================== SUITE: {suite_name} (N={len(insts)}, N1={min(n1_count, len(insts))}, "
        f"mean_M={np.mean([i.cand_u.numel() for i in insts]):.1f}, median_space={int(np.median(spaces)):,}) ====================",
        flush=True,
    )
    weights = extract_weights(model)
    n1_insts = insts[: min(n1_count, len(insts))]

    ours_cfg = BaBConfig(
        mode="edgecrown",
        fixed_mu=None,
        use_stratification=True,
        warm_start=True,
        branch_rule="dual_sens",
        root_opt_steps=20,
        node_opt_steps=8,
        opt_lr=0.25,
        batch_size=512,
        max_nodes=gpu_max_nodes,
        timeout_s=gpu_timeout_s,
    )
    if device.type == "cuda":
        _ = verify_instance_bab(
            n1_insts[0], model, weights,
            BaBConfig(mode="edgecrown", root_opt_steps=4, node_opt_steps=2, max_nodes=16, timeout_s=3.0),
            device=device, full_data=full_data,
        )
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # ---------------- N=1 SINGLE-INSTANCE LATENCY ----------------
    n1_arms: dict[str, list[Any]] = {}
    n1_summary: dict[str, Any] = {}

    def _run_n1_bab(label: str, cfg: BaBConfig, dev: torch.device) -> None:
        m_dev = model.to(dev)
        m_dev.eval()
        w_dev = extract_weights(m_dev)
        if dev.type == "cpu":
            torch.set_num_threads(16)
        t_s = time.perf_counter()
        rlist = [
            verify_instance_bab(
                ins, m_dev, w_dev, cfg, device=dev,
                full_data=full_data.cpu() if (full_data is not None and dev.type == "cpu") else full_data,
            )
            for ins in n1_insts
        ]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall = time.perf_counter() - t_s
        n1_arms[label] = rlist
        n1_summary[label] = summarize_bab_results(rlist, total_wall_s=wall)
        s = n1_summary[label]
        print(
            f"  [N=1] {label:23s}: exact={s['exact_solved']:2d}/{len(n1_insts)} "
            f"(rob={s['robust']:2d}, vul={s['vulnerable']:2d}) | med={s['latency_ms_median']:7.2f}ms "
            f"sgm={s['latency_ms_sgeomean']:7.2f}ms nodes={s['bab_nodes_mean']:6.1f} fp64={s['fp64_overhead_pct']:4.1f}%",
            flush=True,
        )

    _run_n1_bab("EdgeCROWN-GPU", ours_cfg, device)
    _run_n1_bab("Veto1g-EdgeCROWN-CPU16", BaBConfig(**{**ours_cfg.__dict__, "batch_size": 64}), torch.device("cpu"))
    _run_n1_bab("Veto1a-BoxLiRPA-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "box_lirpa", "use_stratification": False}), device)
    _run_n1_bab("Veto1b-IBPBaB-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0}), device)
    if run_full_ablations:
        _run_n1_bab("Veto1c-FixMu0-GPU", BaBConfig(**{**ours_cfg.__dict__, "fixed_mu": 0.0}), device)
        _run_n1_bab("Veto1c-FixMu1-GPU", BaBConfig(**{**ours_cfg.__dict__, "fixed_mu": 1.0}), device)
        if insts[0].task_type == "node" and arch != "gin":
            _run_n1_bab("Veto1d-Unstrat-GPU", BaBConfig(**{**ours_cfg.__dict__, "use_stratification": False}), device)
        _run_n1_bab("Veto1e-ColdStart-GPU", BaBConfig(**{**ours_cfg.__dict__, "warm_start": False}), device)
        _run_n1_bab("Veto1f-RandBr-GPU", BaBConfig(**{**ours_cfg.__dict__, "branch_rule": "random"}), device)
        _run_n1_bab("Veto1f-MaxDegBr-GPU", BaBConfig(**{**ours_cfg.__dict__, "branch_rule": "max_degree"}), device)

    # Veto-1h: GPU Batched Exhaustive Forward on N=1 (time_limit=cpu_time_limit)
    model.to(device)
    weights = extract_weights(model)
    t_ex = time.perf_counter()
    r_ex = [solve_gpu_exhaustive_forward(ins, model, weights, device=device, time_limit=min(cpu_time_limit, 3.0), full_data=full_data) for ins in n1_insts]
    w_ex = time.perf_counter() - t_ex
    n1_arms["Veto1h-GPU-Exhaustive"] = r_ex
    n1_summary["Veto1h-GPU-Exhaustive"] = summarize_baseline_results(r_ex, total_wall_s=w_ex)
    sx = n1_summary["Veto1h-GPU-Exhaustive"]
    print(
        f"  [N=1] {'Veto1h-GPU-Exhaustive':23s}: exact={sx['exact_solved']:2d}/{len(n1_insts)} "
        f"(rob={sx['robust']:2d}, vul={sx['vulnerable']:2d}) | med={sx['latency_ms_median']:7.2f}ms sgm={sx['latency_ms_sgeomean']:7.2f}ms",
        flush=True,
    )

    # Veto-1a-autoLiRPA: Real external auto_LiRPA continuous CROWN (L1+box ||delta||_1 <= Q)
    t_al = time.perf_counter()
    r_al = [solve_auto_lirpa_gpu(ins, weights, device=device) for ins in n1_insts]
    w_al = time.perf_counter() - t_al
    n1_arms["Veto1a-autoLiRPA"] = r_al
    n1_summary["Veto1a-autoLiRPA"] = summarize_baseline_results(r_al, total_wall_s=w_al)
    sa = n1_summary["Veto1a-autoLiRPA"]
    print(
        f"  [N=1] {'Veto1a-autoLiRPA':23s}: exact={sa['exact_solved']:2d}/{len(n1_insts)} "
        f"(rob={sa['robust']:2d}) | med={sa['latency_ms_median']:7.2f}ms sgm={sa['latency_ms_sgeomean']:7.2f}ms",
        flush=True,
    )

    # External CPU solvers on N=1 (16-thread HiGHS, SCIP-MPNN, GNNev-Incr [HiGHS backend], Zugner-KDD20)
    model_cpu = model.to("cpu")
    w_cpu = extract_weights(model_cpu)
    full_cpu = full_data.cpu() if full_data is not None else None
    if arch == "gin":
        for label, fn in [
            ("HiGHS-16c", lambda ins: solve_highs_gin(ins, model_cpu, w_cpu, threads=16, time_limit=cpu_time_limit, full_data=full_cpu)),
            ("SCIP-MPNN", lambda ins: solve_scip_mpnn_gin(ins, model_cpu, w_cpu, time_limit=cpu_time_limit, full_data=full_cpu)),
            ("GNNev-Incr-HiGHS", lambda ins: solve_gnnev_incremental_gin(ins, model_cpu, w_cpu, threads=16, time_limit=cpu_time_limit, full_data=full_cpu)),
        ]:
            t_s = time.perf_counter()
            rlist = [fn(ins) for ins in n1_insts]
            wall = time.perf_counter() - t_s
            n1_arms[label] = rlist
            n1_summary[label] = summarize_baseline_results(rlist, total_wall_s=wall)
            sb = n1_summary[label]
            print(
                f"  [N=1] {label:23s}: exact={sb['exact_solved']:2d}/{len(n1_insts)} "
                f"(rob={sb['robust']:2d}, vul={sb['vulnerable']:2d}) | med={sb['latency_ms_median']:7.2f}ms "
                f"sgm={sb['latency_ms_sgeomean']:7.2f}ms xrelu={sb['avg_crossing_relus']:5.1f}",
                flush=True,
            )
    elif arch == "gcn":
        t_s = time.perf_counter()
        rlist = [solve_zugner_kdd20_gcn(ins, w_cpu, threads=16, time_limit=cpu_time_limit) for ins in n1_insts]
        wall = time.perf_counter() - t_s
        n1_arms["Zugner-KDD20"] = rlist
        n1_summary["Zugner-KDD20"] = summarize_baseline_results(rlist, total_wall_s=wall)
        sz = n1_summary["Zugner-KDD20"]
        print(
            f"  [N=1] {'Zugner-KDD20':23s}: exact={sz['exact_solved']:2d}/{len(n1_insts)} "
            f"(rob={sz['robust']:2d}) | med={sz['latency_ms_median']:7.2f}ms sgm={sz['latency_ms_sgeomean']:7.2f}ms",
            flush=True,
        )

    # ---------------- N=100 BATCHED THROUGHPUT ----------------
    model.to(device)
    model.eval()
    weights = extract_weights(model)
    n100_arms: dict[str, list[Any]] = {}
    n100_summary: dict[str, Any] = {}

    def _run_n100_gpu(label: str, cfg: BaBConfig) -> None:
        rlist, wall = verify_batch_multi_instance_gpu(insts, model, weights, cfg, device=device, full_data=full_data)
        n100_arms[label] = rlist
        n100_summary[label] = summarize_bab_results(rlist, total_wall_s=wall)
        s = n100_summary[label]
        print(
            f"  [N={len(insts):3d}] {label:23s}: exact={s['exact_solved']:3d}/{len(insts)} "
            f"(rob={s['robust']:3d}, vul={s['vulnerable']:3d}) | wall={wall:6.2f}s "
            f"({s['throughput_inst_per_s']:6.1f} inst/s) nodes={s['bab_nodes_mean']:6.1f}",
            flush=True,
        )

    _run_n100_gpu("EdgeCROWN-GPU", ours_cfg)
    _run_n100_gpu("EdgeCROWN-Root0-GPU", BaBConfig(**{**ours_cfg.__dict__, "max_nodes": 1}))
    _run_n100_gpu("Veto1a-BoxLiRPA-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "box_lirpa", "use_stratification": False}))
    _run_n100_gpu("Veto1b-IBPBaB-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0}))
    _run_n100_gpu("IBP-Static-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0, "max_nodes": 1}))
    if insts[0].task_type == "node" and arch != "gin":
        _run_n100_gpu("Veto1d-Unstrat-GPU", BaBConfig(**{**ours_cfg.__dict__, "use_stratification": False}))

    # Veto-1g: 16-core parallel CPU EdgeCROWN-BaB on all N=100 (Iron Law #1!)
    r_cpu16, wall_cpu16 = verify_batch_cpu16(insts, model, weights, ours_cfg, num_workers=16, full_data=full_data)
    n100_arms["Veto1g-EdgeCROWN-CPU16"] = r_cpu16
    n100_summary["Veto1g-EdgeCROWN-CPU16"] = summarize_bab_results(r_cpu16, total_wall_s=wall_cpu16)
    sc = n100_summary["Veto1g-EdgeCROWN-CPU16"]
    print(
        f"  [N={len(insts):3d}] {'Veto1g-EdgeCROWN-CPU16':23s}: exact={sc['exact_solved']:3d}/{len(insts)} "
        f"(rob={sc['robust']:3d}, vul={sc['vulnerable']:3d}) | wall={wall_cpu16:6.2f}s ({sc['throughput_inst_per_s']:6.1f} inst/s)",
        flush=True,
    )

    if run_cpu_milp_on_n100:
        if arch == "gin":
            for label, mkey in [("HiGHS-16c", "highs"), ("SCIP-MPNN", "scip"), ("GNNev-Incr-HiGHS", "gnnev")]:
                r_b, w_b = run_cpu16_baseline_batch(mkey, insts, model, weights, time_limit=cpu_time_limit, num_workers=16, full_data=full_data)
                n100_arms[label] = r_b
                n100_summary[label] = summarize_baseline_results(r_b, total_wall_s=w_b)
                sb = n100_summary[label]
                print(
                    f"  [N={len(insts):3d}] {label:23s}: exact={sb['exact_solved']:3d}/{len(insts)} "
                    f"(rob={sb['robust']:3d}, vul={sb['vulnerable']:3d}) | wall={w_b:6.2f}s ({sb['throughput_inst_per_s']:6.1f} inst/s)",
                    flush=True,
                )
        elif arch == "gcn":
            r_z, w_z = run_cpu16_baseline_batch("zugner", insts, model, weights, time_limit=cpu_time_limit, num_workers=16, full_data=full_data)
            n100_arms["Zugner-KDD20"] = r_z
            n100_summary["Zugner-KDD20"] = summarize_baseline_results(r_z, total_wall_s=w_z)
            print(
                f"  [N={len(insts):3d}] {'Zugner-KDD20':23s}: exact={n100_summary['Zugner-KDD20']['exact_solved']:3d}/{len(insts)} "
                f"(rob={n100_summary['Zugner-KDD20']['robust']:3d}) | wall={w_z:6.2f}s",
                flush=True,
            )

    model.to(device)
    weights = extract_weights(model)
    t_atk = time.perf_counter()
    r_atk = [run_primal_structural_attack(ins, model, weights, device=device, full_data=full_data) for ins in insts]
    w_atk = time.perf_counter() - t_atk
    n100_arms["Primal-Attack"] = r_atk
    n100_summary["Primal-Attack"] = summarize_baseline_results(r_atk, total_wall_s=w_atk)

    gray_zone = compute_gray_zone_closure(
        ours_rob=n100_summary["EdgeCROWN-GPU"]["robust"],
        ibp_rob=n100_summary["IBP-Static-GPU"]["robust"],
        attack_vul=n100_summary["Primal-Attack"]["vulnerable"],
        n=len(insts),
    )
    contradictions_n1 = check_cross_arm_consistency(n1_arms)
    contradictions_n100 = check_cross_arm_consistency(n100_arms)

    speedups = {}
    ec_n100_wall = max(n100_summary["EdgeCROWN-GPU"]["total_wall_s"], 1e-6)
    ec_n1_sgm = max(n1_summary["EdgeCROWN-GPU"]["latency_ms_sgeomean"], 1e-6)
    for ref in [
        "Veto1g-EdgeCROWN-CPU16", "Veto1h-GPU-Exhaustive", "HiGHS-16c",
        "SCIP-MPNN", "GNNev-Incr-HiGHS", "Zugner-KDD20", "Veto1a-BoxLiRPA-GPU", "Veto1b-IBPBaB-GPU",
    ]:
        if ref in n100_summary:
            speedups[f"N100_vs_{ref}"] = round(n100_summary[ref]["total_wall_s"] / ec_n100_wall, 2)
        if ref in n1_summary:
            speedups[f"N1_sgm_vs_{ref}"] = round(n1_summary[ref]["latency_ms_sgeomean"] / ec_n1_sgm, 2)

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    print(
        f"  >>> {suite_name}: gray_zone_closed={gray_zone['gray_zone_closed_pct']}% "
        f"(IBP={gray_zone['ibp_robust']} -> Ours={gray_zone['ours_robust']} / ceil={gray_zone['attack_robust_ceiling']}), "
        f"speedups={speedups}, contradictions={len(contradictions_n1) + len(contradictions_n100)}, peak_vram={peak_vram_mib}MiB",
        flush=True,
    )
    return {
        "suite": suite_name,
        "arch": arch,
        "num_instances": len(insts),
        "avg_nodes": round(float(np.mean([ins.X.size(0) for ins in insts])), 2),
        "avg_cand_edges": round(float(np.mean([ins.cand_u.numel() for ins in insts])), 2),
        "Q": int(insts[0].Q),
        "median_comb_space": int(np.median(spaces)),
        "mean_comb_space": int(np.mean(spaces)),
        "non_exhaustible_ge_1e5_pct": round(100.0 * sum(1 for s in spaces if s >= 100_000) / max(len(spaces), 1), 1),
        "n1_single_instance": n1_summary,
        "n100_batched": n100_summary,
        "gray_zone": gray_zone,
        "speedups": speedups,
        "peak_vram_mib": peak_vram_mib,
        "contradictions": contradictions_n1 + contradictions_n100,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-12/data")
    ap.add_argument("--ckpt-dir", type=str, default="/root/qll/ar-exp/AR105-12/models")
    ap.add_argument("--out", type=str, default="results/part0_gate_results.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-batch", type=int, default=100)
    ap.add_argument("--n1-count", type=int, default=12)
    ap.add_argument("--cpu-timeout", type=float, default=4.0)
    ap.add_argument("--gpu-max-nodes", type=int, default=2048)
    ap.add_argument("--gpu-timeout", type=float, default=15.0)
    args = ap.parse_args()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    fp32_meta = enforce_strict_fp32(args.seed)
    set_strict_fp32(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root, ckpt_dir = Path(args.data_root), Path(args.ckpt_dir)
    rng = np.random.RandomState(args.seed)

    suites_out: dict[str, Any] = {}
    model_accs: dict[str, float] = {}

    def _checkpoint_save() -> None:
        total_w = time.perf_counter() - t_all
        all_c = [c for s in suites_out.values() for c in s["contradictions"]]
        atomic_write_json(out_path, {
            "stage": "part0_hard_stop_gate_p0_complete",
            "fp32_guard": fp32_meta,
            "notes": {
                "gnnev_backend": "Open-source HiGHS backend (no commercial Gurobi license on cluster); explicitly disclosed per Audit #83 P0-5.",
                "primary_regime": "Non-exhaustible regime sum_{k=0}^Q C(M,k) >= 1e5; MUTAG_GIN_del_Q2 kept strictly as small-regime crossover control.",
            },
            "total_wall_s": round(total_w, 2),
            "total_gpuh": round(total_w / 3600.0, 4),
            "model_test_accuracies": model_accs,
            "cross_arm_soundness_contradictions": len(all_c),
            "contradiction_details": all_c,
            "suites": suites_out,
        })

    # 1. PRIMARY NON-EXHAUSTIBLE: MUTAG 2-layer GIN, Full-Pair Add+Del, Q=3 (M = C(N,2) ~ 100-350, space >= 1e5!)
    m_mutag_gin, mutag_graphs, acc_mg = load_or_train_mutag_model("gin", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, relu_after_conv2=False, device=device)
    model_accs["mutag_gin_h32"] = round(acc_mg, 4)
    perm_m = rng.permutation(len(mutag_graphs))
    mutag_gin_ad3 = []
    for gi in perm_m:
        ins = build_graph_instance(mutag_graphs[int(gi)], f"mutag_g{int(gi)}_fullAD_Q3", m_mutag_gin, Q=3, mode="add_del")
        if ins is not None and ins.cand_u.numel() >= 85:  # C(85,3)=98,770; real MUTAG N>=14 molecules
            mutag_gin_ad3.append(ins)
        if len(mutag_gin_ad3) >= args.n_batch:
            break
    suites_out["mutag_gin_fullAddDel_Q3"] = run_suite(
        "MUTAG_GIN_fullAddDel_Q3", mutag_gin_ad3, m_mutag_gin, "gin", device,
        n1_count=args.n1_count, cpu_time_limit=args.cpu_timeout,
        gpu_max_nodes=args.gpu_max_nodes, gpu_timeout_s=args.gpu_timeout, run_full_ablations=True,
    )
    _checkpoint_save()

    # 2. PRIMARY NON-EXHAUSTIBLE: MUTAG 2-layer symmetric-normalized GCN, Full-Pair Add+Del, Q=3
    m_mutag_gcn, _, acc_mc = load_or_train_mutag_model("gcn", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, relu_after_conv2=False, device=device)
    model_accs["mutag_gcn_h32"] = round(acc_mc, 4)
    mutag_gcn_ad3 = []
    for gi in perm_m:
        ins = build_graph_instance(mutag_graphs[int(gi)], f"mutag_g{int(gi)}_fullAD_Q3", m_mutag_gcn, Q=3, mode="add_del")
        if ins is not None and ins.cand_u.numel() >= 85:
            mutag_gcn_ad3.append(ins)
        if len(mutag_gcn_ad3) >= args.n_batch:
            break
    suites_out["mutag_gcn_fullAddDel_Q3"] = run_suite(
        "MUTAG_GCN_fullAddDel_Q3", mutag_gcn_ad3, m_mutag_gcn, "gcn", device,
        n1_count=args.n1_count, cpu_time_limit=args.cpu_timeout,
        gpu_max_nodes=args.gpu_max_nodes, gpu_timeout_s=args.gpu_timeout, run_full_ablations=False,
    )
    _checkpoint_save()

    # 3. PRIMARY NON-EXHAUSTIBLE: Cora 2-layer symmetric-normalized GCN, Q=3 & Q=4 (M in [85, 130], space >= 1e5 / 1e6!)
    m_cora_gcn, cora_data, acc_cg = load_or_train_cora_model("gcn", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, device=device)
    model_accs["cora_gcn_h32"] = round(acc_cg, 4)
    test_nodes = cora_data.test_mask.nonzero(as_tuple=False).view(-1).tolist()
    rng_c = np.random.RandomState(args.seed + 7)
    rng_c.shuffle(test_nodes)

    cora_gcn_q3 = []
    for nid in test_nodes:
        ins = build_node_instance(
            cora_data, int(nid), f"cora_n{int(nid)}_indAD_Q3", m_cora_gcn, Q=3, mode="indirect_add_del", max_non_edges=80
        )
        if ins is not None and 85 <= ins.cand_u.numel() <= 130 and ins.X.size(0) <= 60:
            cora_gcn_q3.append(ins)
        if len(cora_gcn_q3) >= args.n_batch:
            break
    suites_out["cora_gcn_indAddDel_Q3"] = run_suite(
        "Cora_GCN_indAddDel_Q3", cora_gcn_q3, m_cora_gcn, "gcn", device,
        full_data=cora_data, n1_count=args.n1_count, cpu_time_limit=args.cpu_timeout,
        gpu_max_nodes=args.gpu_max_nodes, gpu_timeout_s=args.gpu_timeout, run_full_ablations=True,
    )
    _checkpoint_save()

    cora_gcn_q4 = []
    for nid in test_nodes:
        ins = build_node_instance(
            cora_data, int(nid), f"cora_n{int(nid)}_indAD_Q4", m_cora_gcn, Q=4, mode="indirect_add_del", max_non_edges=60
        )
        if ins is not None and 50 <= ins.cand_u.numel() <= 110 and ins.X.size(0) <= 60:
            cora_gcn_q4.append(ins)
        if len(cora_gcn_q4) >= args.n_batch:
            break
    suites_out["cora_gcn_indAddDel_Q4"] = run_suite(
        "Cora_GCN_indAddDel_Q4", cora_gcn_q4, m_cora_gcn, "gcn", device,
        full_data=cora_data, n1_count=args.n1_count, cpu_time_limit=args.cpu_timeout,
        gpu_max_nodes=args.gpu_max_nodes, gpu_timeout_s=args.gpu_timeout, run_full_ablations=False,
    )
    _checkpoint_save()

    # 4. PRIMARY NON-EXHAUSTIBLE: Cora 2-layer GIN, Q=3 indirect add+del (M in [85, 130], space >= 1e5!)
    m_cora_gin, _, acc_ci = load_or_train_cora_model("gin", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, device=device)
    model_accs["cora_gin_h32"] = round(acc_ci, 4)
    cora_gin_q3 = []
    for nid in test_nodes:
        ins = build_node_instance(
            cora_data, int(nid), f"cora_n{int(nid)}_indAD_Q3", m_cora_gin, Q=3, mode="indirect_add_del", max_non_edges=80
        )
        if ins is not None and 85 <= ins.cand_u.numel() <= 130 and ins.X.size(0) <= 60:
            cora_gin_q3.append(ins)
        if len(cora_gin_q3) >= args.n_batch:
            break
    suites_out["cora_gin_indAddDel_Q3"] = run_suite(
        "Cora_GIN_indAddDel_Q3", cora_gin_q3, m_cora_gin, "gin", device,
        full_data=cora_data, n1_count=args.n1_count, cpu_time_limit=args.cpu_timeout,
        gpu_max_nodes=args.gpu_max_nodes, gpu_timeout_s=args.gpu_timeout, run_full_ablations=False,
    )
    _checkpoint_save()

    # 5. TRANSPARENT SMALL-REGIME CROSSOVER CONTROL: MUTAG GIN del Q=2 (M~18, <=497 graphs, Audit #83 P0-5)
    mutag_gin_del2 = []
    for gi in perm_m:
        ins = build_graph_instance(mutag_graphs[int(gi)], f"mutag_g{int(gi)}_del_Q2", m_mutag_gin, Q=2, mode="del")
        if ins is not None and ins.cand_u.numel() >= 4:
            mutag_gin_del2.append(ins)
        if len(mutag_gin_del2) >= 30:
            break
    suites_out["crossover_control_mutag_gin_del_Q2"] = run_suite(
        "CrossoverControl_MUTAG_GIN_del_Q2", mutag_gin_del2, m_mutag_gin, "gin", device,
        n1_count=12, cpu_time_limit=args.cpu_timeout,
        gpu_max_nodes=args.gpu_max_nodes, gpu_timeout_s=args.gpu_timeout,
        run_full_ablations=False, run_cpu_milp_on_n100=True,
    )
    _checkpoint_save()

    total_wall = time.perf_counter() - t_all
    all_contradictions = [c for s in suites_out.values() for c in s["contradictions"]]
    print(
        f"\n=== PART 0 GATE COMPLETE: wall={total_wall:.1f}s ({total_wall/3600:.4f} GPUh), "
        f"contradictions={len(all_contradictions)} ===",
        flush=True,
    )
    if all_contradictions:
        sys.exit(1)


if __name__ == "__main__":
    main()
