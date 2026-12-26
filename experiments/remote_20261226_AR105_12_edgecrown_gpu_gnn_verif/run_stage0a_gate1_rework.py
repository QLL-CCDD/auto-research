#!/usr/bin/env python3
"""AR105-12 Gate-1 Round-1 Surgical Rework (<= 0.85 GPUh, Appends ONLY to results/stage0a_gate1_rework.json).

Closes ALL Gate-1 Cold Review Round-1 items cleanly without touching any of the 6 immutable historical JSONs:
  - A3 (Fair Sparse IBP Kernel): Verifies 0 soundness violations on upgraded sparse active-node Veto1b-IBPBaB-GPU
    and re-benchmarks Veto1b alongside EdgeCROWN-GPU & Veto1a-BoxLiRPA across 6 representative 3-seed suites,
    explicitly logging ms_per_bab_node to confirm 0-step IBP has zero artificial slowdown.
  - A1 (Complete 18/18 Stage-0a Coverage): Completes PROTEINS_GIN s44, PROTEINS_SAGE (3 seeds),
    ENZYMES_GIN (3 seeds), ENZYMES_SAGE (3 seeds), Cora_GCN3L_del2hop_Q3 (3 seeds, hops=3),
    and CiteSeer_GCN3L_del2hop_Q3 (3 seeds, hops=3).
  - A2 (Symmetric Shared-Primal-Prescreen + Non-Degenerate ROBUST>=20% TU Suites + ROBUST-only Breakdown):
    Adds 3-seed MUTAG_GIN_del_Q3 and MUTAG_GIN_fullAddDel_Q1 (substantial ROBUST fraction) and evaluates
    EdgeCROWN-GPU, Veto1g-CPU16-Warm, HiGHS-16c-Warm, SCIP-MPNN-Warm, and GNNev-Incr-Warm under BOTH
    cold-start AND identical shared-primal-prescreen protocols, explicitly separating ROBUST-only certification
    rate and ROBUST-only wall time.
  - B2 (CPU16 FP64% Normalization): Normalizes 16-worker CPU FP64% by total worker CPU-seconds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from experiments.common.tier1_harness import atomic_write_json_no_bom as atomic_write_json, enforce_strict_fp32
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.models import (
    VerificationInstance,
    set_strict_fp32,
    extract_weights,
    load_or_train_tu_model,
    load_or_train_planetoid_model,
    build_graph_instance,
    build_node_instance,
    exact_margin_batch_gpu,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.bab import (
    BaBConfig,
    verify_instance_bab,
    verify_batch_multi_instance_gpu,
    verify_batch_cpu16,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.baselines import (
    run_cpu16_baseline_batch,
    run_primal_structural_attack,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0b_ironlaw1_opt import (
    comb_space_size,
    summarize_bab,
    summarize_bl,
    check_contradictions,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0_p0_audit import (
    _make_p01_random_instance,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0_soundness import (
    enumerate_all_feasible_deltas,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_stage0a_benchmark import (
    SEEDS,
    _locked_2l_cfg,
    _locked_3l_cfg,
    _build_tu_instances,
    _build_planetoid_instances,
    _extract_compact_per_instance,
    aggregate_suite_across_seeds,
)


def run_a3_sparse_ibp_soundness_audit(device: torch.device, seed: int = 42) -> dict[str, Any]:
    """Exhaustive 100-instance soundness audit specifically verifying upgraded sparse IBP (A3) + EdgeCROWN."""
    print("=== [A3-Soundness] Exhaustive Audit of Sparse Active-Node IBP (Veto1b) & EdgeCROWN (100 instances) ===", flush=True)
    t0 = time.perf_counter()
    rng = np.random.RandomState(seed + 777)
    violations = 0
    exact_ec = 0
    exact_ibp = 0
    cfg_ec = BaBConfig(mode="edgecrown", root_opt_steps=12, node_opt_steps=4, batch_size=256, max_nodes=1024, timeout_s=5.0)
    cfg_ibp = BaBConfig(mode="ibp_knapsack", root_opt_steps=0, node_opt_steps=0, batch_size=256, max_nodes=1024, timeout_s=5.0)
    for i in range(100):
        var = ("gcn", "sage", "sage_d0", "gin")[i % 4]
        tt = "node" if (i % 2 == 0) else "graph"
        md = "del" if (i % 3 == 0) else "add_del"
        m, ins = _make_p01_random_instance(rng, 12000 + i, var, tt, md, Q=2 if i % 3 != 2 else 3, q_local=2, device=device)
        if hasattr(m, "relu_after_conv2"):
            m.relu_after_conv2 = False
        w = extract_weights(m)
        deltas = enumerate_all_feasible_deltas(ins)
        ex_min = float(exact_margin_batch_gpu(w, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
        ex_st = "ROBUST" if ex_min > 1e-5 else "VULNERABLE"
        rb_ec, _ = verify_batch_multi_instance_gpu([ins], m, w, cfg_ec, device=device)
        rb_ibp, _ = verify_batch_multi_instance_gpu([ins], m, w, cfg_ibp, device=device)
        for r in (rb_ec[0], rb_ibp[0]):
            if r.root_lb_fp64 > ex_min + 0.0:
                violations += 1
            if r.status == "ROBUST" and ex_min <= 0.0:
                violations += 1
            if r.status == "VULNERABLE" and (r.witness_check is None or not r.witness_check["valid_counterexample"]):
                violations += 1
        exact_ec += int(rb_ec[0].status == ex_st)
        exact_ibp += int(rb_ibp[0].status == ex_st)
    dt = time.perf_counter() - t0
    res = {
        "total_instances": 100,
        "edgecrown_exact_matches": exact_ec,
        "sparse_ibp_exact_matches": exact_ibp,
        "soundness_violations": violations,
        "wall_time_s": round(dt, 2),
        "passed": bool(violations == 0 and exact_ec == 100),
    }
    print(f"  [A3-Soundness] DONE: {res}", flush=True)
    if violations > 0:
        raise RuntimeError(f"A3 sparse IBP soundness failed: {res}")
    return res


def run_suite_with_b2_fix(
    suite_name: str,
    seed: int,
    insts: list[VerificationInstance],
    model: torch.nn.Module,
    arch: str,
    num_layers: int,
    device: torch.device,
    full_data: Any = None,
    model_test_acc: float = 0.0,
    run_n1_split: bool = False,
    cpu_timeout: float = 4.0,
) -> dict[str, Any]:
    """Run a full suite with upgraded sparse Veto1b-IBPBaB-GPU and fixed B2 CPU16 FP64%."""
    spaces = [comb_space_size(ins.cand_u.numel(), ins.Q) for ins in insts]
    mean_m = float(np.mean([i.cand_u.numel() for i in insts])) if insts else 0.0
    med_space = int(np.median(spaces)) if spaces else 0
    print(f"\n--- [A1 {suite_name} | seed={seed}] N={len(insts)}, acc={model_test_acc:.3f}, mean_M={mean_m:.1f}, median_space={med_space:,} ---", flush=True)
    model.to(device); model.eval()
    weights = extract_weights(model)
    base_cfg = _locked_3l_cfg() if num_layers == 3 else _locked_2l_cfg()

    _ = verify_instance_bab(
        insts[0], model, weights,
        BaBConfig(**{**base_cfg.__dict__, "root_opt_steps": 3, "node_opt_steps": 1, "max_nodes": 8, "timeout_s": 3.0}),
        device=device, full_data=full_data,
    )
    torch.cuda.synchronize(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    n1_sum: dict[str, Any] = {}
    n1_arms: dict[str, list[Any]] = {}
    if run_n1_split and len(insts) >= 6:
        n1_insts = insts[: min(12, len(insts))]
        for label, cfg_d, dev in [
            ("EdgeCROWN-GPU", base_cfg, device),
            ("Veto1g-EdgeCROWN-CPU16", BaBConfig(**{**base_cfg.__dict__, "batch_size": 64}), torch.device("cpu")),
        ]:
            m_d = model.to(dev); m_d.eval()
            w_d = extract_weights(m_d)
            fd = full_data.cpu() if (full_data is not None and dev.type == "cpu") else full_data
            if dev.type == "cpu":
                torch.set_num_threads(16)
                _ = verify_instance_bab(n1_insts[0], m_d, w_d, BaBConfig(**{**cfg_d.__dict__, "root_opt_steps": 2, "node_opt_steps": 1, "max_nodes": 4, "timeout_s": 2.0}), device=dev, full_data=fd)
            ts = time.perf_counter()
            rl = [verify_instance_bab(ins, m_d, w_d, cfg_d, device=dev, full_data=fd) for ins in n1_insts]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            n1_arms[label] = rl
            n1_sum[label] = summarize_bab(rl, time.perf_counter() - ts)

    model.to(device); model.eval()
    weights = extract_weights(model)
    arms: dict[str, list[Any]] = {}
    summ: dict[str, Any] = {}
    compact: dict[str, dict[str, list[Any]]] = {}
    ec_vram = 0.0

    def _run_gpu(label: str, cfg_g: BaBConfig, capture_vram: bool = False) -> None:
        nonlocal ec_vram
        if capture_vram:
            torch.cuda.synchronize(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        rl, wall = verify_batch_multi_instance_gpu(insts, model, weights, cfg_g, device=device, full_data=full_data)
        if capture_vram and device.type == "cuda":
            ec_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        arms[label] = rl
        summ[label] = summarize_bab(rl, wall)
        compact[label] = _extract_compact_per_instance(rl)
        s = summ[label]
        print(
            f"  [N={len(insts):3d}] {label:25s}: exact={s['exact_solved']:3d}/{len(insts)} (rob={s['robust']:3d}, vul={s['vulnerable']:3d}) | "
            f"wall={wall:6.3f}s nodes={s['bab_nodes_mean']:6.1f} ms/nd={s['ms_per_bab_node']:6.3f} fp64={s['fp64_overhead_pct']:4.1f}%",
            flush=True,
        )

    _run_gpu("EdgeCROWN-GPU", base_cfg, capture_vram=True)
    if num_layers == 3:
        _run_gpu("EdgeCROWN-3L-IBPInterm", BaBConfig(**{**base_cfg.__dict__, "use_l2_crown": False}))
        _run_gpu("Veto1b-IBPBaB-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0}))
        _run_gpu("IBP-Static-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0, "max_nodes": 1}))
    else:
        _run_gpu("Veto1a-BoxLiRPA-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "box_lirpa", "use_stratification": False}))
        _run_gpu("Veto1b-IBPBaB-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0}))
        _run_gpu("IBP-Static-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0, "max_nodes": 1}))

    r_c16, w_c16 = verify_batch_cpu16(insts, model, weights, base_cfg, num_workers=16, full_data=full_data)
    arms["Veto1g-EdgeCROWN-CPU16-Warm"] = r_c16
    summ["Veto1g-EdgeCROWN-CPU16-Warm"] = summarize_bab(r_c16, w_c16, is_parallel_cpu=True)
    compact["Veto1g-EdgeCROWN-CPU16-Warm"] = _extract_compact_per_instance(r_c16)
    sc = summ["Veto1g-EdgeCROWN-CPU16-Warm"]
    print(f"  [N={len(insts):3d}] {'Veto1g-CPU16-Warm':25s}: exact={sc['exact_solved']:3d}/{len(insts)} (rob={sc['robust']:3d}, vul={sc['vulnerable']:3d}) | wall={w_c16:6.3f}s fp64={sc['fp64_overhead_pct']:4.1f}%", flush=True)

    if num_layers == 2 and arch == "gin":
        for label, mkey in [("HiGHS-16c-Warm", "highs"), ("SCIP-MPNN-Warm", "scip"), ("GNNev-Incr-Warm", "gnnev")]:
            rb, wb = run_cpu16_baseline_batch(mkey, insts, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
            arms[label] = rb
            summ[label] = summarize_bl(rb, wb)
            compact[label] = _extract_compact_per_instance(rb)
            sb = summ[label]
            print(f"  [N={len(insts):3d}] {label:25s}: exact={sb['exact_solved']:3d}/{len(insts)} (rob={sb['robust']:3d}, vul={sb['vulnerable']:3d}) | wall={wb:6.3f}s", flush=True)

    model.to(device); weights = extract_weights(model)
    t_a = time.perf_counter()
    r_atk = [run_primal_structural_attack(ins, model, weights, device=device, full_data=full_data) for ins in insts]
    arms["Primal-Attack"] = r_atk
    summ["Primal-Attack"] = summarize_bl(r_atk, time.perf_counter() - t_a)
    compact["Primal-Attack"] = _extract_compact_per_instance(r_atk)

    atk_rob_ub = len(insts) - summ["Primal-Attack"]["vulnerable"]
    ibp_rob = summ["IBP-Static-GPU"]["robust"]
    ours_rob = summ["EdgeCROWN-GPU"]["robust"]
    gz = max(atk_rob_ub - ibp_rob, 0)
    gz_pct = round(100.0 * max(ours_rob - ibp_rob, 0) / gz, 2) if gz > 0 else 100.0

    ec_wall = max(summ["EdgeCROWN-GPU"]["total_wall_s"], 1e-6)
    speedups = {f"N100_vs_{k}": round(summ[k]["total_wall_s"] / ec_wall, 2) for k in summ if k not in ("EdgeCROWN-GPU", "Primal-Attack", "IBP-Static-GPU")}
    if n1_sum:
        speedups["N1_sgm_vs_Veto1g-CPU16"] = round(n1_sum["Veto1g-EdgeCROWN-CPU16"]["latency_ms_sgeomean"] / max(n1_sum["EdgeCROWN-GPU"]["latency_ms_sgeomean"], 1e-6), 2)

    contradictions = check_contradictions(n1_arms) + check_contradictions(arms)
    invalid_w = sum(int(summ[k].get("invalid_witnesses", 0)) for k in summ)
    if contradictions or invalid_w > 0:
        raise RuntimeError(f"CONTRADICTION in {suite_name} s{seed}: {contradictions[:5]}, inv_w={invalid_w}")
    print(f"  >>> [A1 {suite_name}|s{seed}] gz={gz_pct}% ({ibp_rob}->{ours_rob}/{atk_rob_ub}) | vram={ec_vram}MiB | sp={speedups} | contr=0", flush=True)
    return {
        "suite": suite_name, "seed": seed, "arch": arch, "num_layers": num_layers,
        "model_test_acc": round(float(model_test_acc), 4),
        "num_instances": len(insts), "avg_cand_edges": round(mean_m, 2), "median_comb_space": med_space,
        "n1_single_instance": n1_sum, "n100_batched": summ,
        "gray_zone_closed_pct": gz_pct,
        "gray_zone_detail": {"ibp_rob": ibp_rob, "ours_rob": ours_rob, "attack_rob_ub": atk_rob_ub},
        "speedups": speedups, "edgecrown_peak_vram_mib": ec_vram,
        "contradictions": len(contradictions), "invalid_witnesses": invalid_w,
        "_per_instance": compact,
    }


def run_a2_symmetric_shared_primal_suite(
    suite_name: str,
    seed: int,
    insts: list[VerificationInstance],
    model: torch.nn.Module,
    device: torch.device,
    full_data: Any = None,
    cpu_timeout: float = 4.0,
) -> dict[str, Any]:
    """A2: Symmetric Shared Primal Prescreen + Cold-Start vs Shared-Primal + ROBUST-only breakdown."""
    print(f"\n=== [A2-SymPrimal {suite_name} | seed={seed}] N={len(insts)} ===", flush=True)
    model.to(device); model.eval()
    weights = extract_weights(model)
    cfg = _locked_2l_cfg()

    # Warmup GPU
    _ = verify_instance_bab(insts[0], model, weights, BaBConfig(**{**cfg.__dict__, "root_opt_steps": 3, "node_opt_steps": 1, "max_nodes": 8, "timeout_s": 3.0}), device=device, full_data=full_data)
    torch.cuda.synchronize(device)

    # Step 1: Shared primal prescreen (identical for ALL solvers!)
    t_p0 = time.perf_counter()
    primal_res = [run_primal_structural_attack(ins, model, weights, device=device, full_data=full_data) for ins in insts]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_primal = time.perf_counter() - t_p0
    survivors = [ins for ins, pr in zip(insts, primal_res) if pr.status != "VULNERABLE"]
    n_primal_vul = len(insts) - len(survivors)
    print(f"  Shared primal screen: refuted={n_primal_vul}/{len(insts)}, survivors={len(survivors)} in {t_primal:.3f}s", flush=True)

    arms_surv: dict[str, list[Any]] = {}
    out_arms: dict[str, dict[str, Any]] = {}

    if survivors:
        # Run EVERY exact solver on IDENTICAL survivor set (pure ROBUST / hard-instance verification!)
        rl_ec, w_ec_s = verify_batch_multi_instance_gpu(survivors, model, weights, cfg, device=device, full_data=full_data)
        arms_surv["EdgeCROWN-GPU"] = rl_ec
        out_arms["EdgeCROWN-GPU"] = {
            "survivors_n": len(survivors),
            "robust_certified": sum(1 for r in rl_ec if r.status == "ROBUST"),
            "additional_vul": sum(1 for r in rl_ec if r.status == "VULNERABLE"),
            "unknown": sum(1 for r in rl_ec if r.status == "UNKNOWN"),
            "robust_rate_pct_of_all": round(100.0 * sum(1 for r in rl_ec if r.status == "ROBUST") / max(len(insts), 1), 2),
            "exact_rate_pct_of_all": round(100.0 * (n_primal_vul + sum(1 for r in rl_ec if r.status in ("ROBUST", "VULNERABLE"))) / max(len(insts), 1), 2),
            "robust_only_wall_s": round(w_ec_s, 4),
            "shared_primal_total_wall_s": round(t_primal + w_ec_s, 4),
            "bab_nodes_mean_surv": round(float(np.mean([r.bab_nodes for r in rl_ec])), 2),
        }

        rl_c16, w_c16_s = verify_batch_cpu16(survivors, model, weights, cfg, num_workers=16, full_data=full_data)
        arms_surv["Veto1g-EdgeCROWN-CPU16-Warm"] = rl_c16
        out_arms["Veto1g-EdgeCROWN-CPU16-Warm"] = {
            "survivors_n": len(survivors),
            "robust_certified": sum(1 for r in rl_c16 if r.status == "ROBUST"),
            "additional_vul": sum(1 for r in rl_c16 if r.status == "VULNERABLE"),
            "unknown": sum(1 for r in rl_c16 if r.status == "UNKNOWN"),
            "robust_rate_pct_of_all": round(100.0 * sum(1 for r in rl_c16 if r.status == "ROBUST") / max(len(insts), 1), 2),
            "exact_rate_pct_of_all": round(100.0 * (n_primal_vul + sum(1 for r in rl_c16 if r.status in ("ROBUST", "VULNERABLE"))) / max(len(insts), 1), 2),
            "robust_only_wall_s": round(w_c16_s, 4),
            "shared_primal_total_wall_s": round(t_primal + w_c16_s, 4),
        }

        for label, mkey in [("HiGHS-16c-Warm", "highs"), ("SCIP-MPNN-Warm", "scip"), ("GNNev-Incr-Warm", "gnnev")]:
            rb, wb = run_cpu16_baseline_batch(mkey, survivors, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
            arms_surv[label] = rb
            out_arms[label] = {
                "survivors_n": len(survivors),
                "robust_certified": sum(1 for r in rb if r.status == "ROBUST"),
                "additional_vul": sum(1 for r in rb if r.status == "VULNERABLE"),
                "unknown": sum(1 for r in rb if r.status == "UNKNOWN"),
                "robust_rate_pct_of_all": round(100.0 * sum(1 for r in rb if r.status == "ROBUST") / max(len(insts), 1), 2),
                "exact_rate_pct_of_all": round(100.0 * (n_primal_vul + sum(1 for r in rb if r.status in ("ROBUST", "VULNERABLE"))) / max(len(insts), 1), 2),
                "robust_only_wall_s": round(wb, 4),
                "shared_primal_total_wall_s": round(t_primal + wb, 4),
            }
    else:
        for label in ("EdgeCROWN-GPU", "Veto1g-EdgeCROWN-CPU16-Warm", "HiGHS-16c-Warm", "SCIP-MPNN-Warm", "GNNev-Incr-Warm"):
            out_arms[label] = {
                "survivors_n": 0, "robust_certified": 0, "additional_vul": 0, "unknown": 0,
                "robust_rate_pct_of_all": 0.0, "exact_rate_pct_of_all": 100.0,
                "robust_only_wall_s": 0.0, "shared_primal_total_wall_s": round(t_primal, 4),
            }

    contr = check_contradictions(arms_surv) if arms_surv else []
    if contr:
        raise RuntimeError(f"A2 CONTRADICTION in {suite_name} s{seed}: {contr[:5]}")

    ec_rob_w = max(out_arms["EdgeCROWN-GPU"]["robust_only_wall_s"], 1e-6)
    ec_tot_w = max(out_arms["EdgeCROWN-GPU"]["shared_primal_total_wall_s"], 1e-6)
    for k, v in out_arms.items():
        if k != "EdgeCROWN-GPU":
            v["robust_only_speedup_x"] = round(v["robust_only_wall_s"] / ec_rob_w, 2) if len(survivors) > 0 else 1.0
            v["shared_primal_speedup_x"] = round(v["shared_primal_total_wall_s"] / ec_tot_w, 2)
        print(
            f"  [A2-Surv] {k:25s}: rob={v['robust_certified']:3d}/{len(survivors)} ({v['robust_rate_pct_of_all']:5.1f}% all) | "
            f"rob_wall={v['robust_only_wall_s']:6.3f}s tot_wall={v['shared_primal_total_wall_s']:6.3f}s",
            flush=True,
        )

    return {
        "suite": suite_name, "seed": seed, "num_instances": len(insts),
        "primal_refuted": n_primal_vul, "survivors_n": len(survivors),
        "shared_primal_wall_s": round(t_primal, 4),
        "arms": out_arms, "contradictions": len(contr),
    }


def run_a3_fair_ibp_suite(
    suite_name: str,
    seed: int,
    insts: list[VerificationInstance],
    model: torch.nn.Module,
    device: torch.device,
    full_data: Any = None,
) -> dict[str, Any]:
    """A3: Fair Sparse-IBP vs Veto1a vs EdgeCROWN ms/node parity audit (zero artificial IBP slowdown)."""
    print(f"\n=== [A3-FairIBP {suite_name} | seed={seed}] N={len(insts)} ===", flush=True)
    model.to(device); model.eval()
    weights = extract_weights(model)
    cfg_ec = _locked_2l_cfg()
    cfg_v1a = BaBConfig(**{**cfg_ec.__dict__, "mode": "box_lirpa", "use_stratification": False})
    cfg_v1b = BaBConfig(**{**cfg_ec.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0})

    _ = verify_instance_bab(insts[0], model, weights, BaBConfig(**{**cfg_ec.__dict__, "root_opt_steps": 3, "node_opt_steps": 1, "max_nodes": 8, "timeout_s": 3.0}), device=device, full_data=full_data)
    torch.cuda.synchronize(device)

    arms_r: dict[str, list[Any]] = {}
    summ: dict[str, dict[str, Any]] = {}
    for label, c in [("EdgeCROWN-GPU", cfg_ec), ("Veto1a-BoxLiRPA-GPU", cfg_v1a), ("Veto1b-IBPBaB-SparseFair-GPU", cfg_v1b)]:
        rl, wall = verify_batch_multi_instance_gpu(insts, model, weights, c, device=device, full_data=full_data)
        arms_r[label] = rl
        summ[label] = summarize_bab(rl, wall)
        s = summ[label]
        print(
            f"  [A3] {label:28s}: exact={s['exact_solved']:3d}/{len(insts)} (rob={s['robust']:3d}) | "
            f"wall={wall:6.3f}s nodes={s['bab_nodes_mean']:6.1f} ms/node={s['ms_per_bab_node']:6.4f} fp64={s['fp64_overhead_pct']:4.1f}%",
            flush=True,
        )
    contr = check_contradictions(arms_r)
    if contr:
        raise RuntimeError(f"A3 CONTRADICTION in {suite_name} s{seed}: {contr[:5]}")
    ec_m = summ["EdgeCROWN-GPU"]
    ibp_m = summ["Veto1b-IBPBaB-SparseFair-GPU"]
    return {
        "suite": suite_name, "seed": seed, "num_instances": len(insts),
        "arms": summ,
        "fair_ibp_speedup_x": round(ibp_m["total_wall_s"] / max(ec_m["total_wall_s"], 1e-6), 2),
        "fair_ibp_exact_gain_pp": round(ec_m["exact_rate_pct"] - ibp_m["exact_rate_pct"], 2),
        "fair_ibp_robust_gain_pp": round(ec_m["robust_rate_pct"] - ibp_m["robust_rate_pct"], 2),
        "fair_ibp_node_reduction_x": round(ibp_m["bab_nodes_mean"] / max(ec_m["bab_nodes_mean"], 1e-6), 2),
        "ibp_ms_per_node_faster_than_edgecrown": bool(ibp_m["ms_per_bab_node"] < ec_m["ms_per_bab_node"]),
        "contradictions": len(contr),
    }


def _agg_a2(runs: list[dict[str, Any]]) -> dict[str, Any]:
    arm_names = list(runs[0]["arms"].keys())
    out_arms = {}
    for a in arm_names:
        out_arms[a] = {
            "robust_rate_pct_mean": round(float(np.mean([r["arms"][a]["robust_rate_pct_of_all"] for r in runs])), 2),
            "exact_rate_pct_mean": round(float(np.mean([r["arms"][a]["exact_rate_pct_of_all"] for r in runs])), 2),
            "robust_only_wall_s_mean": round(float(np.mean([r["arms"][a]["robust_only_wall_s"] for r in runs])), 3),
            "shared_primal_total_wall_s_mean": round(float(np.mean([r["arms"][a]["shared_primal_total_wall_s"] for r in runs])), 3),
            "robust_only_speedup_mean_x": round(float(np.mean([r["arms"][a].get("robust_only_speedup_x", 1.0) for r in runs])), 2),
            "shared_primal_speedup_mean_x": round(float(np.mean([r["arms"][a].get("shared_primal_speedup_x", 1.0) for r in runs])), 2),
        }
    return {
        "suite": runs[0]["suite"], "seeds": [r["seed"] for r in runs],
        "num_instances_mean": round(float(np.mean([r["num_instances"] for r in runs])), 1),
        "primal_refuted_mean": round(float(np.mean([r["primal_refuted"] for r in runs])), 1),
        "survivors_mean": round(float(np.mean([r["survivors_n"] for r in runs])), 1),
        "shared_primal_wall_s_mean": round(float(np.mean([r["shared_primal_wall_s"] for r in runs])), 3),
        "arms_3seed": out_arms,
        "total_contradictions": int(sum(r["contradictions"] for r in runs)),
    }


def _agg_a3(runs: list[dict[str, Any]]) -> dict[str, Any]:
    arm_names = list(runs[0]["arms"].keys())
    out_arms = {}
    for a in arm_names:
        out_arms[a] = {
            "exact_rate_pct_mean": round(float(np.mean([r["arms"][a]["exact_rate_pct"] for r in runs])), 2),
            "robust_rate_pct_mean": round(float(np.mean([r["arms"][a]["robust_rate_pct"] for r in runs])), 2),
            "total_wall_s_mean": round(float(np.mean([r["arms"][a]["total_wall_s"] for r in runs])), 3),
            "bab_nodes_mean": round(float(np.mean([r["arms"][a]["bab_nodes_mean"] for r in runs])), 2),
            "ms_per_bab_node_mean": round(float(np.mean([r["arms"][a]["ms_per_bab_node"] for r in runs])), 4),
            "fp64_overhead_pct_mean": round(float(np.mean([r["arms"][a]["fp64_overhead_pct"] for r in runs])), 2),
        }
    return {
        "suite": runs[0]["suite"], "seeds": [r["seed"] for r in runs],
        "arms_3seed": out_arms,
        "fair_ibp_speedup_mean_x": round(float(np.mean([r["fair_ibp_speedup_x"] for r in runs])), 2),
        "fair_ibp_exact_gain_mean_pp": round(float(np.mean([r["fair_ibp_exact_gain_pp"] for r in runs])), 2),
        "fair_ibp_robust_gain_mean_pp": round(float(np.mean([r["fair_ibp_robust_gain_pp"] for r in runs])), 2),
        "fair_ibp_node_reduction_mean_x": round(float(np.mean([r["fair_ibp_node_reduction_x"] for r in runs])), 2),
        "ibp_ms_per_node_faster_all_seeds": all(r["ibp_ms_per_node_faster_than_edgecrown"] for r in runs),
        "total_contradictions": int(sum(r["contradictions"] for r in runs)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-12/data")
    ap.add_argument("--ckpt-dir", type=str, default="/root/qll/ar-exp/AR105-12/models")
    ap.add_argument("--stage0a-ckpt", type=str, default="/root/qll/ar-exp/AR105-12/stage0a_edgecrown_results.ckpt.json")
    ap.add_argument("--out", type=str, default="results/stage0a_gate1_rework.json")
    ap.add_argument("--max-gpuh", type=float, default=0.82)
    ap.add_argument("--skip-a2", action="store_true", default=False)
    ap.add_argument("--a3-seeds", type=str, default="42,43,44")
    args = ap.parse_args()
    a3_seed_list = [int(x) for x in args.a3_seeds.split(",") if x.strip()]

    t_all = time.perf_counter()
    fp32_meta = enforce_strict_fp32(42)
    set_strict_fp32(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root, ckpt_dir = Path(args.data_root), Path(args.ckpt_dir)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _SCRIPT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rework_ckpt = out_path.with_suffix(".ckpt.json")

    state: dict[str, Any] = {
        "a3_soundness": None,
        "a1_runs": {},
        "a2_runs": {},
        "a3_runs": {},
        "elapsed_prev_s": 0.0,
    }
    if rework_ckpt.exists():
        state = json.loads(rework_ckpt.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded rework ckpt: a1={len(state['a1_runs'])}, a2={len(state['a2_runs'])}, a3={len(state['a3_runs'])}", flush=True)

    # Load previous Stage-0a checkpoint so PROTEINS_GIN s42 & s43 can be cleanly combined with s44 for 3-seed G37!
    prev_runs: dict[str, Any] = {}
    if Path(args.stage0a_ckpt).exists():
        prev_runs = json.loads(Path(args.stage0a_ckpt).read_text(encoding="utf-8")).get("runs", {})

    def _save_state() -> float:
        nonlocal t_all
        state["elapsed_prev_s"] = round(state["elapsed_prev_s"] + (time.perf_counter() - t_all), 2)
        t_all = time.perf_counter()
        atomic_write_json(rework_ckpt, state)
        return state["elapsed_prev_s"] / 3600.0

    # 1. A3 Soundness Re-Audit (100 exhaustive instances)
    if state["a3_soundness"] is None:
        state["a3_soundness"] = run_a3_sparse_ibp_soundness_audit(device, seed=42)
        _save_state()

    model_cache: dict[tuple, Any] = {}

    def _get_model(kind: str, ds: str, arch: str, L: int, sd: int):
        k = (kind, ds, arch, L, sd)
        if k not in model_cache:
            if kind == "tu":
                model_cache[k] = load_or_train_tu_model(ds, arch, data_root, ckpt_dir, hidden_dim=32, seed=sd, relu_after_conv2=False, device=device)
            else:
                model_cache[k] = load_or_train_planetoid_model(ds, arch, data_root, ckpt_dir, hidden_dim=32, seed=sd, num_layers=L, device=device)
        return model_cache[k]

    # 2. A1: Complete remaining 6 Stage-0a suites (16 runs total!)
    a1_specs = [
        {"name": "PROTEINS_GIN_fullAddDel_Q3", "kind": "tu", "ds": "PROTEINS", "arch": "gin",  "L": 2, "seeds": [44],       "n_lo": 14, "n_hi": 22, "m_min": 85, "max_insts": 100},
        {"name": "PROTEINS_SAGE_fullAddDel_Q3","kind": "tu", "ds": "PROTEINS", "arch": "sage", "L": 2, "seeds": SEEDS,      "n_lo": 14, "n_hi": 22, "m_min": 85, "max_insts": 100},
        {"name": "ENZYMES_GIN_fullAddDel_Q3",  "kind": "tu", "ds": "ENZYMES",  "arch": "gin",  "L": 2, "seeds": SEEDS,      "n_lo": 14, "n_hi": 26, "m_min": 85, "max_insts": 100},
        {"name": "ENZYMES_SAGE_fullAddDel_Q3", "kind": "tu", "ds": "ENZYMES",  "arch": "sage", "L": 2, "seeds": SEEDS,      "n_lo": 14, "n_hi": 26, "m_min": 85, "max_insts": 100},
        {"name": "Cora_GCN3L_del2hop_Q3",      "kind": "planetoid", "ds": "Cora",     "arch": "gcn", "L": 3, "seeds": SEEDS, "Q": 3, "mode": "del_2hop", "max_ne": 0, "m_lo": 8, "m_hi": 120, "n_max": 75, "max_insts": 50},
        {"name": "CiteSeer_GCN3L_del2hop_Q3",  "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn", "L": 3, "seeds": SEEDS, "Q": 3, "mode": "del_2hop", "max_ne": 0, "m_lo": 6, "m_hi": 120, "n_max": 75, "max_insts": 50},
        # Non-degenerate ROBUST>=20% MUTAG suites (A2!)
        {"name": "MUTAG_GIN_del_Q3",           "kind": "tu", "ds": "MUTAG",    "arch": "gin",  "L": 2, "seeds": SEEDS,      "n_lo": 10, "n_hi": 28, "m_min": 12, "max_insts": 100, "tu_mode": "del", "tu_Q": 3},
        {"name": "MUTAG_GIN_fullAddDel_Q1",    "kind": "tu", "ds": "MUTAG",    "arch": "gin",  "L": 2, "seeds": SEEDS,      "n_lo": 14, "n_hi": 28, "m_min": 85, "max_insts": 100, "tu_mode": "add_del", "tu_Q": 1},
    ]

    budget_hit = False
    for sp in a1_specs:
        sname = sp["name"]
        for sd in sp["seeds"]:
            rkey = f"{sname}__s{sd}"
            if rkey in state["a1_runs"]:
                continue
            if (state["elapsed_prev_s"] + (time.perf_counter() - t_all)) / 3600.0 >= args.max_gpuh:
                budget_hit = True; break
            if sp["kind"] == "tu":
                mod, graphs, acc = _get_model("tu", sp["ds"], sp["arch"], 2, sd)
                tu_mode = sp.get("tu_mode", "add_del")
                tu_Q = sp.get("tu_Q", 3)
                rng = np.random.RandomState(sd); perm = rng.permutation(len(graphs))
                insts = []
                for gi in perm:
                    g = graphs[int(gi)]
                    if not (sp["n_lo"] <= g.num_nodes <= sp["n_hi"]):
                        continue
                    ins = build_graph_instance(g, f"{sp['ds'].lower()}_g{int(gi)}_{tu_mode}_Q{tu_Q}", mod, Q=tu_Q, mode=tu_mode)
                    if ins is not None and ins.cand_u.numel() >= sp["m_min"]:
                        insts.append(ins)
                    if len(insts) >= sp["max_insts"]:
                        break
                full_d = None
            else:
                mod, pdata, acc = _get_model("planetoid", sp["ds"], sp["arch"], sp["L"], sd)
                insts = _build_planetoid_instances(
                    pdata, mod, sp["ds"], sd, sp["Q"], sp["mode"], sp["max_ne"],
                    sp["m_lo"], sp["m_hi"], sp["n_max"], sname, max_insts=sp["max_insts"], hops=sp["L"],
                )
                full_d = pdata
            if len(insts) < 5:
                continue
            state["a1_runs"][rkey] = run_suite_with_b2_fix(
                sname, sd, insts, mod, sp["arch"], sp["L"], device,
                full_data=full_d, model_test_acc=acc, run_n1_split=(sd == 42), cpu_timeout=4.0,
            )
            _save_state()
        if budget_hit:
            break

    # 3. A2: Symmetric Shared Primal Prescreen + ROBUST-only Breakdown across 5 GIN suites x 3 seeds!
    a2_specs = [
        {"name": "MUTAG_GIN_del_Q3",           "kind": "tu", "ds": "MUTAG",    "n_lo": 10, "n_hi": 28, "m_min": 12, "tu_mode": "del",     "tu_Q": 3},
        {"name": "MUTAG_GIN_fullAddDel_Q1",    "kind": "tu", "ds": "MUTAG",    "n_lo": 14, "n_hi": 28, "m_min": 85, "tu_mode": "add_del", "tu_Q": 1},
        {"name": "PROTEINS_GIN_fullAddDel_Q3", "kind": "tu", "ds": "PROTEINS", "n_lo": 14, "n_hi": 22, "m_min": 85, "tu_mode": "add_del", "tu_Q": 3},
        {"name": "ENZYMES_GIN_fullAddDel_Q3",  "kind": "tu", "ds": "ENZYMES",  "n_lo": 14, "n_hi": 26, "m_min": 85, "tu_mode": "add_del", "tu_Q": 3},
        {"name": "Cora_GIN_indAddDel_Q3",      "kind": "planetoid", "ds": "Cora", "Q": 3, "mode": "indirect_add_del", "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60},
    ]
    for sp in a2_specs:
        if budget_hit or args.skip_a2:
            break
        sname = sp["name"]
        for sd in SEEDS:
            rkey = f"{sname}__s{sd}"
            if rkey in state["a2_runs"]:
                continue
            if (state["elapsed_prev_s"] + (time.perf_counter() - t_all)) / 3600.0 >= args.max_gpuh:
                budget_hit = True; break
            if sp["kind"] == "tu":
                mod, graphs, _ = _get_model("tu", sp["ds"], "gin", 2, sd)
                rng = np.random.RandomState(sd); perm = rng.permutation(len(graphs))
                insts = []
                for gi in perm:
                    g = graphs[int(gi)]
                    if not (sp["n_lo"] <= g.num_nodes <= sp["n_hi"]):
                        continue
                    ins = build_graph_instance(g, f"{sp['ds'].lower()}_g{int(gi)}_{sp['tu_mode']}_Q{sp['tu_Q']}", mod, Q=sp["tu_Q"], mode=sp["tu_mode"])
                    if ins is not None and ins.cand_u.numel() >= sp["m_min"]:
                        insts.append(ins)
                    if len(insts) >= 100:
                        break
                full_d = None
            else:
                mod, pdata, _ = _get_model("planetoid", sp["ds"], "gin", 2, sd)
                insts = _build_planetoid_instances(pdata, mod, sp["ds"], sd, sp["Q"], sp["mode"], sp["max_ne"], sp["m_lo"], sp["m_hi"], sp["n_max"], sname, max_insts=100, hops=2)
                full_d = pdata
            if len(insts) < 5:
                continue
            state["a2_runs"][rkey] = run_a2_symmetric_shared_primal_suite(sname, sd, insts, mod, device, full_data=full_d, cpu_timeout=4.0)
            _save_state()

    # 4. A3: Fair Sparse-IBP ms/node Parity Re-Benchmark across 6 Representative 3-Seed Suites!
    a3_specs = [
        {"name": "Cora_GCN_indAddDel_Q3",      "kind": "planetoid", "ds": "Cora",     "arch": "gcn", "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60},
        {"name": "Cora_GCN_direct2hop_Q3",     "kind": "planetoid", "ds": "Cora",     "arch": "gcn", "Q": 3, "mode": "direct_and_2hop_add_del", "max_ne": 70, "m_lo": 70, "m_hi": 130, "n_max": 60},
        {"name": "CiteSeer_GCN_indAddDel_Q3",  "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn", "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60},
        {"name": "CiteSeer_GCN_direct2hop_Q3", "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn", "Q": 3, "mode": "direct_and_2hop_add_del", "max_ne": 70, "m_lo": 45, "m_hi": 130, "n_max": 60},
        {"name": "Cora_GIN_indAddDel_Q3",      "kind": "planetoid", "ds": "Cora",     "arch": "gin", "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60},
        {"name": "PROTEINS_GIN_fullAddDel_Q3", "kind": "tu",        "ds": "PROTEINS", "arch": "gin", "n_lo": 14, "n_hi": 22, "m_min": 85},
    ]
    for sp in a3_specs:
        if budget_hit:
            break
        sname = sp["name"]
        for sd in a3_seed_list:
            rkey = f"{sname}__s{sd}"
            if rkey in state["a3_runs"]:
                continue
            if (state["elapsed_prev_s"] + (time.perf_counter() - t_all)) / 3600.0 >= args.max_gpuh:
                budget_hit = True; break
            if sp["kind"] == "tu":
                mod, graphs, _ = _get_model("tu", sp["ds"], sp["arch"], 2, sd)
                insts = _build_tu_instances(graphs, mod, sp["ds"], sd, sp["n_lo"], sp["n_hi"], sp["m_min"], max_n=100)
                full_d = None
            else:
                mod, pdata, _ = _get_model("planetoid", sp["ds"], sp["arch"], 2, sd)
                insts = _build_planetoid_instances(pdata, mod, sp["ds"], sd, sp["Q"], sp["mode"], sp["max_ne"], sp["m_lo"], sp["m_hi"], sp["n_max"], sname, max_insts=100, hops=2)
                full_d = pdata
            state["a3_runs"][rkey] = run_a3_fair_ibp_suite(sname, sd, insts, mod, device, full_data=full_d)
            _save_state()

    # Aggregate A1 (merging PROTEINS_GIN s42+s43 from prev_runs with s44 for full 3-seed G37!), A2, A3
    a1_agg: dict[str, Any] = {}
    a1_per_seed: dict[str, dict[str, Any]] = {}
    for sp in a1_specs:
        sn = sp["name"]
        sruns = []
        for sd in SEEDS:
            rk = f"{sn}__s{sd}"
            if rk in state["a1_runs"]:
                sruns.append(state["a1_runs"][rk])
            elif rk in prev_runs:
                sruns.append(prev_runs[rk])
        if sruns:
            a1_agg[sn] = aggregate_suite_across_seeds(sruns)
            a1_per_seed[sn] = {f"s{r['seed']}": {k: v for k, v in r.items() if k != "_per_instance"} for r in sruns}

    a2_agg = {}
    for sp in a2_specs:
        sn = sp["name"]
        rs = [state["a2_runs"][f"{sn}__s{sd}"] for sd in SEEDS if f"{sn}__s{sd}" in state["a2_runs"]]
        if rs:
            a2_agg[sn] = _agg_a2(rs)

    a3_agg = {}
    for sp in a3_specs:
        sn = sp["name"]
        rs = [state["a3_runs"][f"{sn}__s{sd}"] for sd in SEEDS if f"{sn}__s{sd}" in state["a3_runs"]]
        if rs:
            a3_agg[sn] = _agg_a3(rs)

    total_s = state["elapsed_prev_s"] + (time.perf_counter() - t_all)
    tot_contr = (
        sum(v["total_contradictions"] for v in a1_agg.values())
        + sum(v["total_contradictions"] for v in a2_agg.values())
        + sum(v["total_contradictions"] for v in a3_agg.values())
    )

    rework_checks = {
        "a3_sparse_ibp_soundness_zero_violations": bool(state["a3_soundness"]["passed"]),
        "zero_contradictions_all_rework": bool(tot_contr == 0),
        "a1_all_remaining_suites_3seed_completed": bool(
            all(sn in a1_agg and len(a1_agg[sn]["seeds"]) == 3 for sn in [
                "PROTEINS_GIN_fullAddDel_Q3", "PROTEINS_SAGE_fullAddDel_Q3",
                "ENZYMES_GIN_fullAddDel_Q3", "ENZYMES_SAGE_fullAddDel_Q3",
                "Cora_GCN3L_del2hop_Q3", "CiteSeer_GCN3L_del2hop_Q3",
                "MUTAG_GIN_del_Q3", "MUTAG_GIN_fullAddDel_Q1",
            ])
        ),
        "a2_symmetric_shared_primal_completed": bool(len(a2_agg) == len(a2_specs)),
        "a3_fair_ibp_parity_completed": bool(len(a3_agg) == len(a3_specs)),
        "a3_ibp_ms_per_node_faster_on_all_suites": bool(all(v["ibp_ms_per_node_faster_all_seeds"] for v in a3_agg.values())),
        "rework_budget_under_085_gpuh": bool(total_s / 3600.0 <= 0.85),
    }

    payload = {
        "stage": "stage0a_gate1_round1_rework",
        "fp32_guard": fp32_meta,
        "seeds": SEEDS,
        "total_wall_s": round(total_s, 2),
        "total_gpuh": round(total_s / 3600.0, 4),
        "budget_hit_early": budget_hit,
        "a3_sparse_ibp_soundness_audit": state["a3_soundness"],
        "a1_completed_suites_3seed": a1_agg,
        "a1_completed_suites_per_seed": a1_per_seed,
        "a2_symmetric_shared_primal_3seed": a2_agg,
        "a2_symmetric_shared_primal_per_seed": state["a2_runs"],
        "a3_fair_ibp_parity_3seed": a3_agg,
        "a3_fair_ibp_parity_per_seed": state["a3_runs"],
        "rework_checks": rework_checks,
    }
    atomic_write_json(out_path, payload)
    print(f"\n=== GATE-1 REWORK COMPLETE in {total_s:.1f}s ({total_s/3600:.4f} GPUh) | checks={json.dumps(rework_checks, indent=2)} ===", flush=True)


if __name__ == "__main__":
    main()
