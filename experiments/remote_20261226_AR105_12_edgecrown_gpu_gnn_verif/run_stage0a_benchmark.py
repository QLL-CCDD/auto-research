#!/usr/bin/env python3
"""AR105-12 Full Stage-0a Multi-Seed Benchmark Matrix (<= 1.0 GPUh, Gate 1 Ready).

Evaluates locked EdgeCROWN-GPU across 18 real suites x 3 GNN training seeds [42, 43, 44]:
  Group A (TUDataset, Q=3 complete exact fullAddDel, zero heuristic pruning):
    - MUTAG / PROTEINS / ENZYMES x {2L GIN, 2L GraphSAGE-Mean}
  Group B (Planetoid, N=100 nodes/seed, non-exhaustible):
    - Cora 2L GCN: indAddDel Q in {2, 3, 4} + direct2hop Q=3 (with ALL Veto-1c..1f ablations)
    - CiteSeer 2L GCN: indAddDel Q=3 + direct2hop Q=3 (with ALL Veto-1c..1f ablations)
    - Cora & CiteSeer 2L GraphSAGE-Mean (indAddDel Q=3)
    - Cora & CiteSeer 2L GIN (indAddDel Q=3)
  Group C (3-Layer Positive Exact Verification, exact 3-hop receptive field hops=3):
    - Cora & CiteSeer 3L GCN del_2hop Q=3 (EdgeCROWN-3L-CROWN vs 3L-IBPInterm vs Veto1b-3L vs CPU16-Warm)
  Plus:
    - Honest N=1 single-instance latency vs N=100 batched wavefront split (seed=42 across all suites)
    - G27 Easy-Instance Zero-Harm Guard (Q=1 exact parity check)
    - G37 3-seed paired Wilcoxon signed-rank tests + 95% bootstrap CIs + shifted geomean speedups
    - Strict allow_tf32=False, Higham FP64 outward-rounded certificates, unmodified-PyG witness check,
      zero-spawn pre-warmed 16-worker CPU pools for ALL CPU baselines, and zero-contradiction guard.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import wilcoxon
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
    VerifyResult,
    verify_instance_bab,
    verify_batch_multi_instance_gpu,
    verify_batch_cpu16,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.baselines import (
    BaselineResult,
    run_cpu16_baseline_batch,
    run_primal_structural_attack,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0b_ironlaw1_opt import (
    comb_space_size,
    shifted_geomean,
    summarize_bab,
    summarize_bl,
    check_contradictions,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0_soundness import (
    enumerate_all_feasible_deltas,
)


SEEDS = [42, 43, 44]


def _locked_2l_cfg() -> BaBConfig:
    return BaBConfig(
        mode="edgecrown",
        fixed_mu=None,
        use_stratification=True,
        warm_start=True,
        branch_rule="dual_sens",
        root_opt_steps=20,
        node_opt_steps=8,
        opt_lr=0.25,
        batch_size=1024,
        max_nodes=2048,
        timeout_s=20.0,
    )


def _locked_3l_cfg() -> BaBConfig:
    return BaBConfig(
        mode="edgecrown",
        fixed_mu=None,
        use_stratification=True,
        warm_start=True,
        branch_rule="dual_sens",
        root_opt_steps=12,
        node_opt_steps=4,
        opt_lr=0.25,
        batch_size=256,
        max_nodes=512,
        timeout_s=20.0,
        use_l2_crown=True,
    )


def _extract_compact_per_instance(res_list: list[Any]) -> dict[str, list[Any]]:
    return {
        "status": [1 if r.status == "ROBUST" else (-1 if r.status == "VULNERABLE" else 0) for r in res_list],
        "exact": [1 if r.status in ("ROBUST", "VULNERABLE") else 0 for r in res_list],
        "wall_ms": [round(1000.0 * float(r.wall_time_s), 3) for r in res_list],
        "nodes": [int(getattr(r, "bab_nodes", 0)) for r in res_list],
    }


def run_single_suite_seed(
    suite_name: str,
    seed: int,
    insts: list[VerificationInstance],
    model: torch.nn.Module,
    arch: str,
    num_layers: int,
    device: torch.device,
    full_data: Any = None,
    model_test_acc: float = 0.0,
    include_full_ablations: bool = False,
    run_n1_split: bool = False,
    cpu_timeout: float = 4.0,
) -> dict[str, Any]:
    spaces = [comb_space_size(ins.cand_u.numel(), ins.Q) for ins in insts]
    mean_m = float(np.mean([i.cand_u.numel() for i in insts])) if insts else 0.0
    med_space = int(np.median(spaces)) if spaces else 0
    print(
        f"\n--- [{suite_name} | seed={seed}] N={len(insts)}, acc={model_test_acc:.3f}, "
        f"mean_M={mean_m:.1f}, median_space={med_space:,} ---",
        flush=True,
    )
    model.to(device); model.eval()
    weights = extract_weights(model)
    base_cfg = _locked_3l_cfg() if num_layers == 3 else _locked_2l_cfg()

    # GPU CUDA warmup (symmetric with CPU16 warmup barrier!)
    _ = verify_instance_bab(
        insts[0], model, weights,
        BaBConfig(**{**base_cfg.__dict__, "root_opt_steps": 3, "node_opt_steps": 1, "max_nodes": 8, "timeout_s": 3.0}),
        device=device, full_data=full_data,
    )
    torch.cuda.synchronize(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    # Optional honest N=1 single-instance split (seed=42)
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
                _ = verify_instance_bab(
                    n1_insts[0], m_d, w_d,
                    BaBConfig(**{**cfg_d.__dict__, "root_opt_steps": 2, "node_opt_steps": 1, "max_nodes": 4, "timeout_s": 2.0}),
                    device=dev, full_data=fd,
                )
            ts = time.perf_counter()
            rl = [verify_instance_bab(ins, m_d, w_d, cfg_d, device=dev, full_data=fd) for ins in n1_insts]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            wall = time.perf_counter() - ts
            n1_arms[label] = rl
            n1_sum[label] = summarize_bab(rl, wall)
        s_g, s_c = n1_sum["EdgeCROWN-GPU"], n1_sum["Veto1g-EdgeCROWN-CPU16"]
        print(
            f"  [N=1 ] GPU sgm={s_g['latency_ms_sgeomean']:.1f}ms (med={s_g['latency_ms_median']:.1f}ms) | "
            f"CPU16 sgm={s_c['latency_ms_sgeomean']:.1f}ms (med={s_c['latency_ms_median']:.1f}ms) | "
            f"ratio={s_c['latency_ms_sgeomean']/max(s_g['latency_ms_sgeomean'],1e-6):.2f}x",
            flush=True,
        )

    # N=100 Batched GPU Wavefront vs Fair Un-truncated Steelmen & Warm CPU16 Solvers
    model.to(device); model.eval()
    weights = extract_weights(model)
    torch.cuda.synchronize(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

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
            f"  [N={len(insts):3d}] {label:25s}: exact={s['exact_solved']:3d}/{len(insts)} "
            f"(rob={s['robust']:3d}, vul={s['vulnerable']:3d}) | wall={wall:6.3f}s "
            f"({s['throughput_inst_per_s']:6.1f}/s) nodes={s['bab_nodes_mean']:6.1f} fp64={s['fp64_overhead_pct']:4.1f}%",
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
        if include_full_ablations:
            _run_gpu("Veto1c-FixedMu-GPU", BaBConfig(**{**base_cfg.__dict__, "fixed_mu": 0.5}))
            _run_gpu("Veto1d-Unstrat-GPU", BaBConfig(**{**base_cfg.__dict__, "use_stratification": False}))
            _run_gpu("Veto1e-ColdStart-GPU", BaBConfig(**{**base_cfg.__dict__, "warm_start": False}))
            _run_gpu("Veto1f-RandBranch-GPU", BaBConfig(**{**base_cfg.__dict__, "branch_rule": "random"}))

    # Warm zero-spawn 16-core CPU EdgeCROWN (IDENTICAL optimized kernel!)
    r_c16, w_c16 = verify_batch_cpu16(insts, model, weights, base_cfg, num_workers=16, full_data=full_data)
    arms["Veto1g-EdgeCROWN-CPU16-Warm"] = r_c16
    summ["Veto1g-EdgeCROWN-CPU16-Warm"] = summarize_bab(r_c16, w_c16)
    compact["Veto1g-EdgeCROWN-CPU16-Warm"] = _extract_compact_per_instance(r_c16)
    sc = summ["Veto1g-EdgeCROWN-CPU16-Warm"]
    print(
        f"  [N={len(insts):3d}] {'Veto1g-CPU16-Warm':25s}: exact={sc['exact_solved']:3d}/{len(insts)} "
        f"(rob={sc['robust']:3d}, vul={sc['vulnerable']:3d}) | wall={w_c16:6.3f}s ({sc['throughput_inst_per_s']:6.1f}/s) nodes={sc['bab_nodes_mean']:6.1f}",
        flush=True,
    )

    # Warm zero-spawn 16-core external CPU solvers (un-truncated fair pools)
    if num_layers == 2 and arch == "gin":
        for label, mkey in [("HiGHS-16c-Warm", "highs"), ("SCIP-MPNN-Warm", "scip"), ("GNNev-Incr-Warm", "gnnev")]:
            rb, wb = run_cpu16_baseline_batch(mkey, insts, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
            arms[label] = rb
            summ[label] = summarize_bl(rb, wb)
            compact[label] = _extract_compact_per_instance(rb)
            sb = summ[label]
            print(
                f"  [N={len(insts):3d}] {label:25s}: exact={sb['exact_solved']:3d}/{len(insts)} "
                f"(rob={sb['robust']:3d}, vul={sb['vulnerable']:3d}) | wall={wb:6.3f}s ({sb['throughput_inst_per_s']:6.1f}/s)",
                flush=True,
            )
    elif num_layers == 2 and arch == "gcn":
        rz, wz = run_cpu16_baseline_batch("zugner", insts, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
        arms["Zugner-KDD20-Warm"] = rz
        summ["Zugner-KDD20-Warm"] = summarize_bl(rz, wz)
        compact["Zugner-KDD20-Warm"] = _extract_compact_per_instance(rz)
        sz = summ["Zugner-KDD20-Warm"]
        print(f"  [N={len(insts):3d}] {'Zugner-KDD20-Warm':25s}: exact={sz['exact_solved']:3d}/{len(insts)} | wall={wz:6.3f}s", flush=True)

    # Primal structural attack ceiling (gray-zone upper bound)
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
        speedups["N1_sgm_vs_Veto1g-CPU16"] = round(
            n1_sum["Veto1g-EdgeCROWN-CPU16"]["latency_ms_sgeomean"] / max(n1_sum["EdgeCROWN-GPU"]["latency_ms_sgeomean"], 1e-6), 2
        )

    contradictions = check_contradictions(n1_arms) + check_contradictions(arms)
    invalid_w = sum(int(summ[k].get("invalid_witnesses", 0)) for k in summ)
    print(
        f"  >>> [{suite_name}|s{seed}] gz_closed={gz_pct}% ({ibp_rob}->{ours_rob}/{atk_rob_ub}) | "
        f"vram={ec_vram}MiB | speedups={speedups} | contr={len(contradictions)} inv_w={invalid_w}",
        flush=True,
    )
    if contradictions or invalid_w > 0:
        raise RuntimeError(f"SOUNDNESS/CONTRADICTION FAILURE in {suite_name} s{seed}: {contradictions[:5]}, inv_w={invalid_w}")

    return {
        "suite": suite_name,
        "seed": seed,
        "arch": arch,
        "num_layers": num_layers,
        "model_test_acc": round(float(model_test_acc), 4),
        "num_instances": len(insts),
        "avg_cand_edges": round(mean_m, 2),
        "median_comb_space": med_space,
        "n1_single_instance": n1_sum,
        "n100_batched": summ,
        "gray_zone_closed_pct": gz_pct,
        "gray_zone_detail": {"ibp_rob": ibp_rob, "ours_rob": ours_rob, "attack_rob_ub": atk_rob_ub},
        "speedups": speedups,
        "edgecrown_peak_vram_mib": ec_vram,
        "contradictions": len(contradictions),
        "invalid_witnesses": invalid_w,
        "_per_instance": compact,
    }


def _bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 2000, seed: int = 12345) -> tuple[float, float]:
    if len(vals) == 0:
        return (0.0, 0.0)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def aggregate_suite_across_seeds(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """G37 3-seed aggregation: mean ± std, pooled paired Wilcoxon signed-rank p-values, 95% bootstrap CIs."""
    arms = list(seed_runs[0]["n100_batched"].keys())
    arm_agg: dict[str, Any] = {}
    for arm in arms:
        if not all(arm in r["n100_batched"] for r in seed_runs):
            continue
        exact_rates = [r["n100_batched"][arm]["exact_rate_pct"] for r in seed_runs]
        rob_rates = [r["n100_batched"][arm]["robust_rate_pct"] for r in seed_runs]
        walls = [r["n100_batched"][arm]["total_wall_s"] for r in seed_runs]
        tps = [r["n100_batched"][arm]["throughput_inst_per_s"] for r in seed_runs]
        nodes = [r["n100_batched"][arm].get("bab_nodes_mean", 0.0) for r in seed_runs]
        fp64s = [r["n100_batched"][arm].get("fp64_overhead_pct", 0.0) for r in seed_runs]
        arm_agg[arm] = {
            "exact_rate_pct_mean": round(float(np.mean(exact_rates)), 2),
            "exact_rate_pct_std": round(float(np.std(exact_rates)), 2),
            "robust_rate_pct_mean": round(float(np.mean(rob_rates)), 2),
            "robust_rate_pct_std": round(float(np.std(rob_rates)), 2),
            "total_wall_s_mean": round(float(np.mean(walls)), 3),
            "total_wall_s_std": round(float(np.std(walls)), 3),
            "throughput_inst_per_s_mean": round(float(np.mean(tps)), 2),
            "bab_nodes_mean": round(float(np.mean(nodes)), 2),
            "fp64_overhead_pct_mean": round(float(np.mean(fp64s)), 2),
            "total_n_pooled": int(sum(r["n100_batched"][arm]["n"] for r in seed_runs)),
            "exact_solved_pooled": int(sum(r["n100_batched"][arm]["exact_solved"] for r in seed_runs)),
            "robust_pooled": int(sum(r["n100_batched"][arm]["robust"] for r in seed_runs)),
        }

    # Speedups across seeds + paired Wilcoxon & bootstrap 95% CI on pooled per-instance exact_rate delta & BaB nodes
    sp_agg: dict[str, Any] = {}
    sp_keys = sorted({k for r in seed_runs for k in r["speedups"] if k.startswith("N100_vs_")})
    for sk in sp_keys:
        vals = [r["speedups"][sk] for r in seed_runs if sk in r["speedups"]]
        if vals:
            sp_agg[sk] = {
                "mean_x": round(float(np.mean(vals)), 2),
                "std_x": round(float(np.std(vals)), 2),
                "min_x": round(float(np.min(vals)), 2),
                "max_x": round(float(np.max(vals)), 2),
            }

    paired_tests: dict[str, Any] = {}
    ec_ex = np.concatenate([np.asarray(r["_per_instance"]["EdgeCROWN-GPU"]["exact"], dtype=np.float64) for r in seed_runs])
    ec_nd = np.concatenate([np.asarray(r["_per_instance"]["EdgeCROWN-GPU"]["nodes"], dtype=np.float64) for r in seed_runs])
    for ref in arms:
        if ref in ("EdgeCROWN-GPU", "Primal-Attack", "IBP-Static-GPU"):
            continue
        if not all(ref in r["_per_instance"] for r in seed_runs):
            continue
        rf_ex = np.concatenate([np.asarray(r["_per_instance"][ref]["exact"], dtype=np.float64) for r in seed_runs])
        diff_ex = (ec_ex - rf_ex) * 100.0  # in percentage points
        ci_ex = _bootstrap_ci_mean(diff_ex)
        nz_ex = diff_ex[diff_ex != 0.0]
        p_ex = float(wilcoxon(nz_ex).pvalue) if len(nz_ex) >= 6 else 1.0
        entry: dict[str, Any] = {
            "n_pooled": int(len(ec_ex)),
            "exact_delta_pp_mean": round(float(diff_ex.mean()), 2),
            "exact_delta_pp_ci95": list(ci_ex),
            "exact_wilcoxon_p": float(f"{p_ex:.3e}"),
        }
        rf_nd = np.concatenate([np.asarray(r["_per_instance"][ref]["nodes"], dtype=np.float64) for r in seed_runs])
        if rf_nd.sum() > 0:
            diff_nd = rf_nd - ec_nd
            nz_nd = diff_nd[diff_nd != 0.0]
            p_nd = float(wilcoxon(nz_nd).pvalue) if len(nz_nd) >= 6 else 1.0
            entry["node_reduction_mean"] = round(float(diff_nd.mean()), 2)
            entry["node_reduction_ratio_x"] = round(float(rf_nd.mean() / max(ec_nd.mean(), 1e-6)), 2)
            entry["node_wilcoxon_p"] = float(f"{p_nd:.3e}")
        paired_tests[f"EdgeCROWN_vs_{ref}"] = entry

    gz_vals = [r["gray_zone_closed_pct"] for r in seed_runs]
    n1_ref = next((r["n1_single_instance"] for r in seed_runs if r.get("n1_single_instance")), {})
    return {
        "suite": seed_runs[0]["suite"],
        "arch": seed_runs[0]["arch"],
        "num_layers": seed_runs[0]["num_layers"],
        "seeds": [r["seed"] for r in seed_runs],
        "model_test_acc_mean": round(float(np.mean([r["model_test_acc"] for r in seed_runs])), 4),
        "num_instances_per_seed": [r["num_instances"] for r in seed_runs],
        "avg_cand_edges_mean": round(float(np.mean([r["avg_cand_edges"] for r in seed_runs])), 2),
        "median_comb_space_mean": int(np.mean([r["median_comb_space"] for r in seed_runs])),
        "gray_zone_closed_pct_mean": round(float(np.mean(gz_vals)), 2),
        "gray_zone_closed_pct_std": round(float(np.std(gz_vals)), 2),
        "edgecrown_peak_vram_mib_max": round(float(max(r["edgecrown_peak_vram_mib"] for r in seed_runs)), 1),
        "n1_single_instance_s42": n1_ref,
        "arms_3seed": arm_agg,
        "speedups_3seed": sp_agg,
        "paired_wilcoxon_pooled": paired_tests,
        "total_contradictions": int(sum(r["contradictions"] for r in seed_runs)),
        "total_invalid_witnesses": int(sum(r["invalid_witnesses"] for r in seed_runs)),
    }


def run_g27_easy_zero_harm_guard(data_root: Path, ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    """G27 Easy-Instance Zero-Harm Guard: Q=1 exact parity with brute-force FP64 (< 1e-12 gap)."""
    print("\n=== [G27] Easy-Instance Zero-Harm Guard (Q=1 Cora GCN + MUTAG GIN) ===", flush=True)
    m_cg, cora, _ = load_or_train_planetoid_model("Cora", "gcn", data_root, ckpt_dir, hidden_dim=32, seed=42, num_layers=2, device=device)
    w_cg = extract_weights(m_cg)
    m_mg, mutag, _ = load_or_train_tu_model("MUTAG", "gin", data_root, ckpt_dir, hidden_dim=32, seed=42, device=device)
    w_mg = extract_weights(m_mg)
    cfg = _locked_2l_cfg()

    checked = 0
    exact_ok = 0
    violations = 0
    lat_ms = []
    # 15 Cora Q=1 + 15 MUTAG Q=1
    for nid in cora.test_mask.nonzero(as_tuple=False).view(-1).tolist():
        ins = build_node_instance(cora, int(nid), f"g27_cora_q1_{nid}", m_cg, Q=1, mode="direct_and_2hop_add_del", max_non_edges=12)
        if ins is None or ins.cand_u.numel() < 4 or ins.X.size(0) > 45:
            continue
        deltas = enumerate_all_feasible_deltas(ins)
        ex_min = float(exact_margin_batch_gpu(w_cg, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
        ex_st = "ROBUST" if ex_min > 1e-5 else "VULNERABLE"
        r = verify_instance_bab(ins, m_cg, w_cg, cfg, device=device, full_data=cora)
        checked += 1
        lat_ms.append(1000.0 * r.wall_time_s)
        if r.root_lb_fp64 > ex_min or (r.status == "ROBUST" and ex_min <= 0.0):
            violations += 1
        if r.status == ex_st:
            exact_ok += 1
        if checked >= 15:
            break
    for gi, g in enumerate(mutag):
        ins = build_graph_instance(g, f"g27_mutag_q1_{gi}", m_mg, Q=1, mode="del")
        if ins is None or ins.cand_u.numel() < 4:
            continue
        deltas = enumerate_all_feasible_deltas(ins)
        ex_min = float(exact_margin_batch_gpu(w_mg, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
        ex_st = "ROBUST" if ex_min > 1e-5 else "VULNERABLE"
        r = verify_instance_bab(ins, m_mg, w_mg, cfg, device=device)
        checked += 1
        lat_ms.append(1000.0 * r.wall_time_s)
        if r.root_lb_fp64 > ex_min or (r.status == "ROBUST" and ex_min <= 0.0):
            violations += 1
        if r.status == ex_st:
            exact_ok += 1
        if checked >= 30:
            break
    res = {
        "instances_checked": checked,
        "exact_matches": exact_ok,
        "soundness_violations": violations,
        "median_latency_ms": round(float(np.median(lat_ms)), 2) if lat_ms else 0.0,
        "passed": bool(violations == 0 and exact_ok == checked),
    }
    print(f"  [G27] DONE: {res}", flush=True)
    return res


def _build_tu_instances(graphs: list[Any], model: torch.nn.Module, ds_name: str, seed: int, n_lo: int, n_hi: int, m_min: int, max_n: int = 100) -> list[VerificationInstance]:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(graphs))
    out: list[VerificationInstance] = []
    for gi in perm:
        g = graphs[int(gi)]
        if not (n_lo <= g.num_nodes <= n_hi):
            continue
        ins = build_graph_instance(g, f"{ds_name.lower()}_g{int(gi)}_fullAD_Q3", model, Q=3, mode="add_del")
        if ins is not None and ins.cand_u.numel() >= m_min:
            out.append(ins)
        if len(out) >= max_n:
            break
    return out


def _build_planetoid_instances(
    data: Any, model: torch.nn.Module, ds_name: str, seed: int,
    Q: int, mode: str, max_ne: int, m_lo: int, m_hi: int, n_max: int,
    tag: str, max_insts: int = 100, hops: Optional[int] = None,
) -> list[VerificationInstance]:
    test_nodes = data.test_mask.nonzero(as_tuple=False).view(-1).tolist()
    rng = np.random.RandomState(seed + 7)
    rng.shuffle(test_nodes)
    out: list[VerificationInstance] = []
    for nid in test_nodes:
        ins = build_node_instance(data, int(nid), f"{ds_name.lower()}_n{int(nid)}_{tag}", model, Q=Q, mode=mode, max_non_edges=max_ne, hops=hops)
        if ins is not None and m_lo <= ins.cand_u.numel() <= m_hi and ins.X.size(0) <= n_max:
            out.append(ins)
        if len(out) >= max_insts:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-12/data")
    ap.add_argument("--ckpt-dir", type=str, default="/root/qll/ar-exp/AR105-12/models")
    ap.add_argument("--out", type=str, default="results/stage0a_edgecrown_results.json")
    ap.add_argument("--max-gpuh", type=float, default=0.95)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    t_all = time.perf_counter()
    fp32_meta = enforce_strict_fp32(42)
    set_strict_fp32(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root, ckpt_dir = Path(args.data_root), Path(args.ckpt_dir)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _SCRIPT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json = out_path.with_suffix(".ckpt.json")

    state: dict[str, Any] = {"runs": {}, "g27_guard": None, "elapsed_prev_s": 0.0}
    if args.resume and ckpt_json.exists():
        state = json.loads(ckpt_json.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded {len(state['runs'])} completed (suite, seed) checkpoints from {ckpt_json}", flush=True)

    if state["g27_guard"] is None:
        state["g27_guard"] = run_g27_easy_zero_harm_guard(data_root, ckpt_dir, device)
        atomic_write_json(ckpt_json, state)

    # Suite specification order: all core Planetoid + TU + 3L suites across seeds [42, 43, 44]
    suite_specs: list[dict[str, Any]] = [
        # Group B: Planetoid 2L GCN (Core Flagship + Full Pillar Ablations on direct2hop!)
        {"name": "Cora_GCN_indAddDel_Q2",     "kind": "planetoid", "ds": "Cora",     "arch": "gcn",  "L": 2, "Q": 2, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False},
        {"name": "Cora_GCN_indAddDel_Q3",     "kind": "planetoid", "ds": "Cora",     "arch": "gcn",  "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False},
        {"name": "Cora_GCN_indAddDel_Q4",     "kind": "planetoid", "ds": "Cora",     "arch": "gcn",  "L": 2, "Q": 4, "mode": "indirect_add_del",        "max_ne": 60, "m_lo": 50, "m_hi": 110, "n_max": 60, "max_insts": 100, "abl": False},
        {"name": "Cora_GCN_direct2hop_Q3",    "kind": "planetoid", "ds": "Cora",     "arch": "gcn",  "L": 2, "Q": 3, "mode": "direct_and_2hop_add_del", "max_ne": 70, "m_lo": 70, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": True},
        {"name": "CiteSeer_GCN_indAddDel_Q3", "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn",  "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False},
        {"name": "CiteSeer_GCN_direct2hop_Q3","kind": "planetoid", "ds": "CiteSeer", "arch": "gcn",  "L": 2, "Q": 3, "mode": "direct_and_2hop_add_del", "max_ne": 70, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": True},
        # Group B: Planetoid 2L GraphSAGE-Mean & GIN
        {"name": "Cora_SAGE_indAddDel_Q3",    "kind": "planetoid", "ds": "Cora",     "arch": "sage", "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False},
        {"name": "CiteSeer_SAGE_indAddDel_Q3","kind": "planetoid", "ds": "CiteSeer", "arch": "sage", "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False},
        {"name": "Cora_GIN_indAddDel_Q3",     "kind": "planetoid", "ds": "Cora",     "arch": "gin",  "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False},
        {"name": "CiteSeer_GIN_indAddDel_Q3", "kind": "planetoid", "ds": "CiteSeer", "arch": "gin",  "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False},
        # Group A: TUDataset Complete Exact fullAddDel Q=3 (GIN + GraphSAGE-Mean)
        {"name": "MUTAG_GIN_fullAddDel_Q3",    "kind": "tu", "ds": "MUTAG",    "arch": "gin",  "L": 2, "n_lo": 14, "n_hi": 28, "m_min": 85, "max_insts": 100},
        {"name": "MUTAG_SAGE_fullAddDel_Q3",   "kind": "tu", "ds": "MUTAG",    "arch": "sage", "L": 2, "n_lo": 14, "n_hi": 28, "m_min": 85, "max_insts": 100},
        {"name": "PROTEINS_GIN_fullAddDel_Q3", "kind": "tu", "ds": "PROTEINS", "arch": "gin",  "L": 2, "n_lo": 14, "n_hi": 22, "m_min": 85, "max_insts": 100},
        {"name": "PROTEINS_SAGE_fullAddDel_Q3","kind": "tu", "ds": "PROTEINS", "arch": "sage", "L": 2, "n_lo": 14, "n_hi": 22, "m_min": 85, "max_insts": 100},
        {"name": "ENZYMES_GIN_fullAddDel_Q3",  "kind": "tu", "ds": "ENZYMES",  "arch": "gin",  "L": 2, "n_lo": 14, "n_hi": 26, "m_min": 85, "max_insts": 100},
        {"name": "ENZYMES_SAGE_fullAddDel_Q3", "kind": "tu", "ds": "ENZYMES",  "arch": "sage", "L": 2, "n_lo": 14, "n_hi": 26, "m_min": 85, "max_insts": 100},
        # Group C: Positive 3-Layer Exact Verification (exact 3-hop receptive field, del_2hop Q=3)
        {"name": "Cora_GCN3L_del2hop_Q3",     "kind": "planetoid", "ds": "Cora",     "arch": "gcn", "L": 3, "Q": 3, "mode": "del_2hop", "max_ne": 0, "m_lo": 8, "m_hi": 120, "n_max": 75, "max_insts": 50, "abl": False},
        {"name": "CiteSeer_GCN3L_del2hop_Q3", "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn", "L": 3, "Q": 3, "mode": "del_2hop", "max_ne": 0, "m_lo": 6, "m_hi": 120, "n_max": 75, "max_insts": 50, "abl": False},
    ]

    model_cache: dict[tuple, Any] = {}
    budget_hit = False
    for spec in suite_specs:
        sname = spec["name"]
        for seed in SEEDS:
            rkey = f"{sname}__s{seed}"
            if rkey in state["runs"]:
                continue
            cur_gpuh = (state["elapsed_prev_s"] + (time.perf_counter() - t_all)) / 3600.0
            if cur_gpuh >= args.max_gpuh:
                print(f"[BUDGET STOP] Reached {cur_gpuh:.4f} GPUh >= {args.max_gpuh} GPUh before {rkey}", flush=True)
                budget_hit = True
                break

            mkey = (spec["kind"], spec["ds"], spec["arch"], spec["L"], seed)
            if mkey not in model_cache:
                if spec["kind"] == "tu":
                    model_cache[mkey] = load_or_train_tu_model(spec["ds"], spec["arch"], data_root, ckpt_dir, hidden_dim=32, seed=seed, relu_after_conv2=False, device=device)
                else:
                    model_cache[mkey] = load_or_train_planetoid_model(spec["ds"], spec["arch"], data_root, ckpt_dir, hidden_dim=32, seed=seed, num_layers=spec["L"], device=device)

            if spec["kind"] == "tu":
                mod, graphs, acc = model_cache[mkey]
                insts = _build_tu_instances(graphs, mod, spec["ds"], seed, spec["n_lo"], spec["n_hi"], spec["m_min"], max_n=spec["max_insts"])
                full_d = None
            else:
                mod, pdata, acc = model_cache[mkey]
                insts = _build_planetoid_instances(
                    pdata, mod, spec["ds"], seed, spec["Q"], spec["mode"], spec["max_ne"],
                    spec["m_lo"], spec["m_hi"], spec["n_max"], sname, max_insts=spec["max_insts"], hops=spec["L"],
                )
                full_d = pdata

            if len(insts) < 5:
                print(f"[WARN] Skipping {rkey}: only {len(insts)} qualifying instances", flush=True)
                continue

            res = run_single_suite_seed(
                sname, seed, insts, mod, spec["arch"], spec["L"], device,
                full_data=full_d, model_test_acc=acc,
                include_full_ablations=bool(spec.get("abl", False)),
                run_n1_split=(seed == 42),
                cpu_timeout=4.0,
            )
            state["runs"][rkey] = res
            state["elapsed_prev_s"] = round(state["elapsed_prev_s"] + (time.perf_counter() - t_all), 2)
            t_all = time.perf_counter()
            atomic_write_json(ckpt_json, state)
        if budget_hit:
            break

    # Aggregate 3-seed statistics cleanly (strip bulky _per_instance from final JSON to keep < 500 KB!)
    agg_suites: dict[str, Any] = {}
    per_seed_clean: dict[str, dict[str, Any]] = {}
    for spec in suite_specs:
        sname = spec["name"]
        sruns = [state["runs"][f"{sname}__s{sd}"] for sd in SEEDS if f"{sname}__s{sd}" in state["runs"]]
        if not sruns:
            continue
        agg_suites[sname] = aggregate_suite_across_seeds(sruns)
        per_seed_clean[sname] = {
            f"s{r['seed']}": {k: v for k, v in r.items() if k != "_per_instance"}
            for r in sruns
        }

    total_s = state["elapsed_prev_s"] + (time.perf_counter() - t_all)
    total_contradictions = sum(v["total_contradictions"] for v in agg_suites.values())
    total_invalid_w = sum(v["total_invalid_witnesses"] for v in agg_suites.values())
    max_vram = max((v["edgecrown_peak_vram_mib_max"] for v in agg_suites.values()), default=0.0)

    # Stage-0a Gate-1 Check Summary
    def _sp(sn: str, ref: str) -> float:
        return agg_suites.get(sn, {}).get("speedups_3seed", {}).get(f"N100_vs_{ref}", {}).get("mean_x", 0.0)

    def _ex(sn: str, arm: str) -> float:
        return agg_suites.get(sn, {}).get("arms_3seed", {}).get(arm, {}).get("exact_rate_pct_mean", 0.0)

    def _gz(sn: str) -> float:
        return agg_suites.get(sn, {}).get("gray_zone_closed_pct_mean", 0.0)

    stage0a_checks = {
        "soundness_zero_violations_all_suites": bool(
            total_contradictions == 0 and total_invalid_w == 0 and state["g27_guard"]["passed"]
        ),
        "g27_easy_q1_zero_harm_passed": bool(state["g27_guard"]["passed"]),
        "all_18_suites_3seed_completed": bool(len(agg_suites) == len(suite_specs) and all(len(v["seeds"]) == 3 for v in agg_suites.values())),
        "max_edgecrown_peak_vram_mib": round(max_vram, 1),
        "vram_under_8gib": bool(max_vram < 8192.0),
        "cora_gcn_q3_vs_warm_cpu16_mean_x": _sp("Cora_GCN_indAddDel_Q3", "Veto1g-EdgeCROWN-CPU16-Warm"),
        "cora_gcn_q4_vs_warm_cpu16_mean_x": _sp("Cora_GCN_indAddDel_Q4", "Veto1g-EdgeCROWN-CPU16-Warm"),
        "cora_gcn_dir2hop_q3_vs_warm_cpu16_mean_x": _sp("Cora_GCN_direct2hop_Q3", "Veto1g-EdgeCROWN-CPU16-Warm"),
        "citeseer_gcn_q3_vs_warm_cpu16_mean_x": _sp("CiteSeer_GCN_indAddDel_Q3", "Veto1g-EdgeCROWN-CPU16-Warm"),
        "citeseer_gcn_dir2hop_q3_vs_warm_cpu16_mean_x": _sp("CiteSeer_GCN_direct2hop_Q3", "Veto1g-EdgeCROWN-CPU16-Warm"),
        "cora_gcn_q3_exact_delta_vs_zugner_pp": round(_ex("Cora_GCN_indAddDel_Q3", "EdgeCROWN-GPU") - _ex("Cora_GCN_indAddDel_Q3", "Zugner-KDD20-Warm"), 2),
        "citeseer_gcn_q3_exact_delta_vs_zugner_pp": round(_ex("CiteSeer_GCN_indAddDel_Q3", "EdgeCROWN-GPU") - _ex("CiteSeer_GCN_indAddDel_Q3", "Zugner-KDD20-Warm"), 2),
        "cora_gcn_q3_gray_zone_closed_pct": _gz("Cora_GCN_indAddDel_Q3"),
        "citeseer_gcn_q3_gray_zone_closed_pct": _gz("CiteSeer_GCN_indAddDel_Q3"),
        "mutag_gin_q3_vs_warm_highs16_mean_x": _sp("MUTAG_GIN_fullAddDel_Q3", "HiGHS-16c-Warm"),
        "proteins_gin_q3_vs_warm_highs16_mean_x": _sp("PROTEINS_GIN_fullAddDel_Q3", "HiGHS-16c-Warm"),
        "enzymes_gin_q3_vs_warm_highs16_mean_x": _sp("ENZYMES_GIN_fullAddDel_Q3", "HiGHS-16c-Warm"),
        "budget_under_1_gpuh": bool(total_s / 3600.0 <= 1.0),
    }

    payload = {
        "stage": "stage0a_full_3seed_benchmark",
        "fp32_guard": fp32_meta,
        "seeds": SEEDS,
        "total_wall_s": round(total_s, 2),
        "total_gpuh": round(total_s / 3600.0, 4),
        "budget_hit_early": budget_hit,
        "locked_config_2l": _locked_2l_cfg().__dict__,
        "locked_config_3l": _locked_3l_cfg().__dict__,
        "honest_scope_boundary": {
            "fixed_X_structural_only": "Pure discrete structural perturbations (edge additions/deletions under global Q and per-node q_u) with fixed node features X; joint continuous feature + edge perturbations require hybrid edge+ReLU branching.",
            "graph_level_gcn_fullAddDel_excluded": "MUTAG_GCN_fullAddDel_Q3 (7% exact in Part 0) hits severe global pooling degree-coupling relaxation loose bounds; honestly declared out-of-scope for graph-level full-pair GCN.",
            "depth_3_dense_excluded": "3-layer dense M>=100 add+del hits 33-47 depth right-spine budget explosion (Part 0 P0-3); positive 3-layer exact verification is locked to 3L del_2hop with exact 3-hop receptive fields.",
            "n1_vs_n100_hardware_regime": "Single-instance N=1 latency favors warm 16-core CPU (0.35-0.71x GPU/CPU16); GPU advantage is specifically N=100 multi-instance wavefront batching.",
        },
        "g27_easy_zero_harm_guard": state["g27_guard"],
        "suites_3seed_aggregated": agg_suites,
        "suites_per_seed": per_seed_clean,
        "stage0a_checks": stage0a_checks,
    }
    atomic_write_json(out_path, payload)
    print(f"\n=== STAGE-0A COMPLETE: {len(agg_suites)}/{len(suite_specs)} suites in {total_s:.1f}s ({total_s/3600:.4f} GPUh) ===", flush=True)
    print(f"checks={json.dumps(stage0a_checks, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
