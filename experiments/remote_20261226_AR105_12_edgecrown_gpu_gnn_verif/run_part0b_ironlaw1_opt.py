#!/usr/bin/env python3
"""Part 0b (Step 1) — Iron Law #1 GPU Kernel Optimization + Warm Zero-Spawn 16-Core CPU
Fair Parity Binary Gate for AR105-12 (EdgeCROWN-GPU).

Verifies:
  1. Zero soundness violations (0/200 exhaustive instances, both N=1 & batched GPU wavefront)
     after upgrading to zero-autograd analytic Danskin dual ascent, active-1-hop masking,
     topk knapsack, global wavefront (bucket=128, B=1024), and deferred batched FP64 certificates.
  2. Warm zero-spawn 16-core CPU parity (pre-warming persistent 16-worker pool BEFORE t0,
     running the IDENTICAL optimized analytic kernel on CPU16 & GPU) + accurate fp64_overhead_pct.
  3. New `Cora_GCN_direct2hop_Q3` (N=100) suite isolating Pillar 2 target-degree stratification
     against `Veto1d-Unstrat-GPU`.
  4. Hard binary PASS gate: >= 3.0x wall-clock speedup over warm zero-spawn 16-core CPU on
     Cora_GCN Q=3, Cora_GCN Q=4, and Cora_GCN_direct2hop_Q3 (N=100), >= 10x vs warm HiGHS/SCIP
     on MUTAG_GIN Q=3, 0 soundness violations, 0 cross-arm contradictions.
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
    solve_gnnev_incremental_gin,
    solve_highs_gin,
    solve_scip_mpnn_gin,
    solve_zugner_kdd20_gcn,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.models import (
    VerificationInstance,
    build_graph_instance,
    build_node_instance,
    exact_margin_batch_gpu,
    extract_weights,
    load_or_train_cora_model,
    load_or_train_mutag_model,
    set_strict_fp32,
    verify_witness_unmodified_pyg,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0_p0_audit import (
    _make_p01_random_instance,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0_soundness import (
    enumerate_all_feasible_deltas,
)


def shifted_geomean(vals: list[float], shift: float = 0.001) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.exp(np.mean(np.log(np.maximum(arr, 0.0) + shift))) - shift)


def comb_space_size(M: int, Q: int) -> int:
    return sum(math.comb(M, k) for k in range(0, min(M, Q) + 1))


def summarize_bab(res_list: list[VerifyResult], total_wall_s: float, is_parallel_cpu: bool = False) -> dict[str, Any]:
    n = len(res_list)
    n_rob = sum(1 for r in res_list if r.status == "ROBUST")
    n_vul = sum(1 for r in res_list if r.status == "VULNERABLE")
    n_unk = sum(1 for r in res_list if r.status == "UNKNOWN")
    n_exact = n_rob + n_vul
    times = [float(r.wall_time_s) for r in res_list]
    nodes = [int(r.bab_nodes) for r in res_list]
    certs = [int(r.fp64_certified_subdomains) for r in res_list]
    fp64_wall = sum(float(r.fp64_cert_time_s) for r in res_list)
    # B2 fix: for 16-worker parallel CPU pools, normalize FP64 worker-CPU-seconds by total worker-CPU-seconds!
    fp64_denom = max(sum(times), 1e-9) if is_parallel_cpu else max(total_wall_s, 1e-9)
    tot_nodes = max(sum(nodes), 1)
    invalid_w = sum(
        1 for r in res_list
        if r.status == "VULNERABLE" and (r.witness_check is None or not r.witness_check["valid_counterexample"])
    )
    return {
        "n": n,
        "robust": n_rob,
        "vulnerable": n_vul,
        "unknown": n_unk,
        "exact_solved": n_exact,
        "exact_rate_pct": round(100.0 * n_exact / max(n, 1), 2),
        "robust_rate_pct": round(100.0 * n_rob / max(n, 1), 2),
        "vulnerable_rate_pct": round(100.0 * n_vul / max(n, 1), 2),
        "total_wall_s": round(float(total_wall_s), 4),
        "throughput_inst_per_s": round(n / max(total_wall_s, 1e-9), 2),
        "latency_ms_mean": round(1000.0 * float(np.mean(times)), 3),
        "latency_ms_median": round(1000.0 * float(np.median(times)), 3),
        "latency_ms_sgeomean": round(1000.0 * shifted_geomean(times), 3),
        "bab_nodes_mean": round(float(np.mean(nodes)), 2),
        "bab_nodes_total": int(sum(nodes)),
        "ms_per_bab_node": round(1000.0 * float(total_wall_s) / tot_nodes, 4),
        "fp64_certs_total": int(sum(certs)),
        "fp64_wall_s": round(fp64_wall, 4),
        "fp64_overhead_pct": round(100.0 * fp64_wall / fp64_denom, 2),
        "invalid_witnesses": int(invalid_w),
    }


def summarize_bl(res_list: list[BaselineResult], total_wall_s: float) -> dict[str, Any]:
    n = len(res_list)
    n_rob = sum(1 for r in res_list if r.status == "ROBUST")
    n_vul = sum(1 for r in res_list if r.status == "VULNERABLE")
    n_exact = n_rob + n_vul
    times = [float(r.wall_time_s) for r in res_list]
    return {
        "n": n,
        "robust": n_rob,
        "vulnerable": n_vul,
        "unknown": n - n_exact,
        "exact_solved": n_exact,
        "exact_rate_pct": round(100.0 * n_exact / max(n, 1), 2),
        "robust_rate_pct": round(100.0 * n_rob / max(n, 1), 2),
        "total_wall_s": round(float(total_wall_s), 4),
        "throughput_inst_per_s": round(n / max(total_wall_s, 1e-9), 2),
        "latency_ms_median": round(1000.0 * float(np.median(times)), 3),
        "latency_ms_sgeomean": round(1000.0 * shifted_geomean(times), 3),
    }


def check_contradictions(arm_results: dict[str, list[Any]]) -> list[str]:
    by_id: dict[str, dict[str, str]] = {}
    for arm, rlist in arm_results.items():
        for r in rlist:
            by_id.setdefault(r.instance_id, {})[arm] = r.status
    out = []
    for iid, smap in by_id.items():
        robs = [a for a, s in smap.items() if s == "ROBUST"]
        vuls = [a for a, s in smap.items() if s == "VULNERABLE"]
        if robs and vuls:
            out.append(f"{iid}: ROBUST={robs} vs VULNERABLE={vuls}")
    return out


def verify_optimized_kernel_soundness(data_root: Path, ckpt_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    """Re-verify 0 soundness violations on the new analytic dual + deferred FP64 wavefront kernel."""
    print("=== [Step 1a] Optimized Kernel Exhaustive Soundness Re-Audit (200 instances, N=1 + Batched Wavefront) ===", flush=True)
    t0 = time.perf_counter()
    rng = np.random.RandomState(seed + 101)
    violations = 0
    viol_list: list[str] = []
    total = 0
    exact_ok = 0

    cfg = BaBConfig(mode="edgecrown", use_stratification=True, root_opt_steps=15, node_opt_steps=6, batch_size=512, max_nodes=1024, timeout_s=6.0)

    # (a) 100 random small graphs across GCN, SAGE, SAGE_d0, GIN
    for i in range(100):
        var = ("gcn", "sage", "sage_d0", "gin")[i % 4]
        tt = "node" if (i % 2 == 0) else "graph"
        md = "del" if (i % 3 == 0) else "add_del"
        m, ins = _make_p01_random_instance(rng, 9000 + i, var, tt, md, Q=2 if i % 3 != 2 else 3, q_local=2, device=device)
        if hasattr(m, "relu_after_conv2"):
            m.relu_after_conv2 = False
        w = extract_weights(m)
        deltas = enumerate_all_feasible_deltas(ins)
        exact_min = float(exact_margin_batch_gpu(w, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
        exact_st = "ROBUST" if exact_min > 1e-5 else "VULNERABLE"
        r1 = verify_instance_bab(ins, m, w, cfg, device=device)
        rb, _ = verify_batch_multi_instance_gpu([ins], m, w, cfg, device=device)
        r_b = rb[0]
        total += 1
        for tag, r in (("n1", r1), ("batch", r_b)):
            if r.root_lb_fp64 > exact_min + 0.0:
                violations += 1; viol_list.append(f"{ins.instance_id}_{tag}: root_lb>{exact_min}")
            if r.status == "ROBUST" and exact_min <= 0.0:
                violations += 1; viol_list.append(f"{ins.instance_id}_{tag}: false_robust")
            if r.status == "VULNERABLE" and (r.witness_check is None or not r.witness_check["valid_counterexample"]):
                violations += 1; viol_list.append(f"{ins.instance_id}_{tag}: bad_witness")
        if r1.status == exact_st and r_b.status == exact_st:
            exact_ok += 1

    # (b) 50 real MUTAG + 50 real Cora (including direct2hop!) tested BOTH single & batched!
    m_mg, graphs, _ = load_or_train_mutag_model("gcn", data_root, ckpt_dir, hidden_dim=32, seed=seed, device=device)
    w_mg = extract_weights(m_mg)
    mutag_list = []
    for gi, g in enumerate(graphs):
        if g.num_nodes > 16:
            continue
        ins = build_graph_instance(g, f"s1a_mutag_gcn_{gi}", m_mg, Q=2, mode="del")
        if ins is not None and 4 <= ins.cand_u.numel() <= 24:
            mutag_list.append(ins)
        if len(mutag_list) >= 50:
            break
    rb_m, _ = verify_batch_multi_instance_gpu(mutag_list, m_mg, w_mg, cfg, device=device)
    for ins, r_b in zip(mutag_list, rb_m):
        deltas = enumerate_all_feasible_deltas(ins)
        exact_min = float(exact_margin_batch_gpu(w_mg, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
        exact_st = "ROBUST" if exact_min > 1e-5 else "VULNERABLE"
        total += 1
        if r_b.root_lb_fp64 > exact_min + 0.0 or (r_b.status == "ROBUST" and exact_min <= 0.0):
            violations += 1; viol_list.append(f"{ins.instance_id}: violation")
        if r_b.status == "VULNERABLE" and (r_b.witness_check is None or not r_b.witness_check["valid_counterexample"]):
            violations += 1; viol_list.append(f"{ins.instance_id}: bad_witness")
        if r_b.status == exact_st:
            exact_ok += 1

    m_cg, cora, _ = load_or_train_cora_model("gcn", data_root, ckpt_dir, hidden_dim=32, seed=seed, device=device)
    w_cg = extract_weights(m_cg)
    cora_list = []
    for nid in cora.test_mask.nonzero(as_tuple=False).view(-1).tolist():
        ins = build_node_instance(cora, nid, f"s1a_cora_dir_{nid}", m_cg, Q=2, mode="direct_and_2hop_add_del", max_non_edges=6)
        if ins is not None and 3 <= ins.cand_u.numel() <= 24 and ins.X.size(0) <= 40:
            cora_list.append(ins)
        if len(cora_list) >= 50:
            break
    rb_c, _ = verify_batch_multi_instance_gpu(cora_list, m_cg, w_cg, cfg, device=device, full_data=cora)
    for ins, r_b in zip(cora_list, rb_c):
        deltas = enumerate_all_feasible_deltas(ins)
        exact_min = float(exact_margin_batch_gpu(w_cg, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
        exact_st = "ROBUST" if exact_min > 1e-5 else "VULNERABLE"
        total += 1
        if r_b.root_lb_fp64 > exact_min + 0.0 or (r_b.status == "ROBUST" and exact_min <= 0.0):
            violations += 1; viol_list.append(f"{ins.instance_id}: violation")
        if r_b.status == "VULNERABLE" and (r_b.witness_check is None or not r_b.witness_check["valid_counterexample"]):
            violations += 1; viol_list.append(f"{ins.instance_id}: bad_witness")
        if r_b.status == exact_st:
            exact_ok += 1

    dt = time.perf_counter() - t0
    print(f"  [Step 1a] DONE: total={total}, exact_matches={exact_ok}/{total}, violations={violations}, wall={dt:.1f}s", flush=True)
    return {
        "total_instances": total,
        "exact_matches": exact_ok,
        "soundness_violations": violations,
        "violation_examples": viol_list[:10],
        "wall_time_s": round(dt, 2),
        "passed": bool(violations == 0 and exact_ok == total),
    }


def run_step1_suite(
    suite_name: str,
    insts: list[VerificationInstance],
    model: torch.nn.Module,
    arch: str,
    device: torch.device,
    full_data: Any = None,
    n1_count: int = 12,
    cpu_timeout: float = 4.0,
    gpu_max_nodes: int = 2048,
    gpu_timeout_s: float = 20.0,
    include_unstrat: bool = False,
) -> dict[str, Any]:
    spaces = [comb_space_size(ins.cand_u.numel(), ins.Q) for ins in insts]
    print(
        f"\n==================== STEP 1 SUITE: {suite_name} (N={len(insts)}, mean_M={np.mean([i.cand_u.numel() for i in insts]):.1f}, "
        f"median_space={int(np.median(spaces)):,}) ====================",
        flush=True,
    )
    model.to(device)
    model.eval()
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
        batch_size=1024,
        max_nodes=gpu_max_nodes,
        timeout_s=gpu_timeout_s,
    )
    # GPU CUDA warmup
    _ = verify_instance_bab(n1_insts[0], model, weights, BaBConfig(mode="edgecrown", root_opt_steps=4, node_opt_steps=2, max_nodes=16, timeout_s=3.0), device=device, full_data=full_data)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # --- N=1 single-instance latency (GPU vs warm CPU16) ---
    n1_arms: dict[str, list[Any]] = {}
    n1_sum: dict[str, Any] = {}
    for label, cfg, dev in [
        ("EdgeCROWN-GPU", ours_cfg, device),
        ("Veto1g-EdgeCROWN-CPU16", BaBConfig(**{**ours_cfg.__dict__, "batch_size": 64}), torch.device("cpu")),
    ]:
        m_d = model.to(dev); m_d.eval()
        w_d = extract_weights(m_d)
        if dev.type == "cpu":
            torch.set_num_threads(16)
            # Warmup 1 CPU call before timing
            _ = verify_instance_bab(n1_insts[0], m_d, w_d, BaBConfig(mode="edgecrown", root_opt_steps=2, node_opt_steps=1, max_nodes=4, timeout_s=2.0), device=dev, full_data=full_data.cpu() if full_data is not None else None)
        t_s = time.perf_counter()
        rl = [verify_instance_bab(ins, m_d, w_d, cfg, device=dev, full_data=full_data.cpu() if (full_data is not None and dev.type == "cpu") else full_data) for ins in n1_insts]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall = time.perf_counter() - t_s
        n1_arms[label] = rl
        n1_sum[label] = summarize_bab(rl, wall)
        s = n1_sum[label]
        print(
            f"  [N=1]   {label:24s}: exact={s['exact_solved']:2d}/{len(n1_insts)} (rob={s['robust']:2d}, vul={s['vulnerable']:2d}) | "
            f"med={s['latency_ms_median']:7.2f}ms sgm={s['latency_ms_sgeomean']:7.2f}ms nodes={s['bab_nodes_mean']:6.1f} fp64={s['fp64_overhead_pct']:4.1f}%",
            flush=True,
        )

    # --- N=100 Global Wavefront GPU vs Warm Zero-Spawn 16-Core CPU ---
    model.to(device); model.eval()
    weights = extract_weights(model)
    n100_arms: dict[str, list[Any]] = {}
    n100_sum: dict[str, Any] = {}

    def _run_gpu_n100(label: str, cfg: BaBConfig) -> None:
        rl, wall = verify_batch_multi_instance_gpu(insts, model, weights, cfg, device=device, full_data=full_data)
        n100_arms[label] = rl
        n100_sum[label] = summarize_bab(rl, wall)
        s = n100_sum[label]
        print(
            f"  [N={len(insts):3d}] {label:24s}: exact={s['exact_solved']:3d}/{len(insts)} (rob={s['robust']:3d}, vul={s['vulnerable']:3d}) | "
            f"wall={wall:6.3f}s ({s['throughput_inst_per_s']:6.1f} inst/s) nodes={s['bab_nodes_mean']:6.1f} fp64={s['fp64_overhead_pct']:4.1f}% ({s['fp64_wall_s']:.3f}s)",
            flush=True,
        )

    _run_gpu_n100("EdgeCROWN-GPU", ours_cfg)
    if include_unstrat:
        _run_gpu_n100("Veto1d-Unstrat-GPU", BaBConfig(**{**ours_cfg.__dict__, "use_stratification": False}))
    _run_gpu_n100("Veto1a-BoxLiRPA-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "box_lirpa", "use_stratification": False}))
    _run_gpu_n100("Veto1b-IBPBaB-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0}))
    _run_gpu_n100("IBP-Static-GPU", BaBConfig(**{**ours_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0, "max_nodes": 1}))

    # Warm zero-spawn 16-core CPU EdgeCROWN (IDENTICAL optimized analytic kernel!)
    r_c16, w_c16 = verify_batch_cpu16(insts, model, weights, ours_cfg, num_workers=16, full_data=full_data)
    n100_arms["Veto1g-EdgeCROWN-CPU16-Warm"] = r_c16
    n100_sum["Veto1g-EdgeCROWN-CPU16-Warm"] = summarize_bab(r_c16, w_c16)
    sc = n100_sum["Veto1g-EdgeCROWN-CPU16-Warm"]
    print(
        f"  [N={len(insts):3d}] {'Veto1g-CPU16-Warm':24s}: exact={sc['exact_solved']:3d}/{len(insts)} (rob={sc['robust']:3d}, vul={sc['vulnerable']:3d}) | "
        f"wall={w_c16:6.3f}s ({sc['throughput_inst_per_s']:6.1f} inst/s) nodes={sc['bab_nodes_mean']:6.1f}",
        flush=True,
    )

    # Warm zero-spawn 16-core external CPU solvers
    if arch == "gin":
        for label, mkey in [("HiGHS-16c-Warm", "highs"), ("SCIP-MPNN-Warm", "scip"), ("GNNev-Incr-Warm", "gnnev")]:
            rb, wb = run_cpu16_baseline_batch(mkey, insts, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
            n100_arms[label] = rb
            n100_sum[label] = summarize_bl(rb, wb)
            sb = n100_sum[label]
            print(
                f"  [N={len(insts):3d}] {label:24s}: exact={sb['exact_solved']:3d}/{len(insts)} (rob={sb['robust']:3d}, vul={sb['vulnerable']:3d}) | "
                f"wall={wb:6.3f}s ({sb['throughput_inst_per_s']:6.1f} inst/s)",
                flush=True,
            )
    elif arch == "gcn":
        rz, wz = run_cpu16_baseline_batch("zugner", insts, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
        n100_arms["Zugner-KDD20-Warm"] = rz
        n100_sum["Zugner-KDD20-Warm"] = summarize_bl(rz, wz)
        print(
            f"  [N={len(insts):3d}] {'Zugner-KDD20-Warm':24s}: exact={n100_sum['Zugner-KDD20-Warm']['exact_solved']:3d}/{len(insts)} | wall={wz:6.3f}s",
            flush=True,
        )

    # Primal attack upper bound for gray-zone closure
    model.to(device); weights = extract_weights(model)
    t_a = time.perf_counter()
    r_atk = [run_primal_structural_attack(ins, model, weights, device=device, full_data=full_data) for ins in insts]
    n100_arms["Primal-Attack"] = r_atk
    n100_sum["Primal-Attack"] = summarize_bl(r_atk, time.perf_counter() - t_a)

    atk_rob_ub = len(insts) - n100_sum["Primal-Attack"]["vulnerable"]
    ibp_rob = n100_sum["IBP-Static-GPU"]["robust"]
    ours_rob = n100_sum["EdgeCROWN-GPU"]["robust"]
    gz = max(atk_rob_ub - ibp_rob, 0)
    gz_pct = round(100.0 * max(ours_rob - ibp_rob, 0) / gz, 2) if gz > 0 else 100.0

    ec_wall = max(n100_sum["EdgeCROWN-GPU"]["total_wall_s"], 1e-6)
    speedups = {}
    for ref in [
        "Veto1g-EdgeCROWN-CPU16-Warm", "Veto1d-Unstrat-GPU", "Veto1a-BoxLiRPA-GPU",
        "Veto1b-IBPBaB-GPU", "HiGHS-16c-Warm", "SCIP-MPNN-Warm", "GNNev-Incr-Warm", "Zugner-KDD20-Warm",
    ]:
        if ref in n100_sum:
            speedups[f"N100_vs_{ref}"] = round(n100_sum[ref]["total_wall_s"] / ec_wall, 2)
    speedups["N1_sgm_vs_Veto1g-CPU16"] = round(
        n1_sum["Veto1g-EdgeCROWN-CPU16"]["latency_ms_sgeomean"] / max(n1_sum["EdgeCROWN-GPU"]["latency_ms_sgeomean"], 1e-6), 2
    )

    contradictions = check_contradictions(n1_arms) + check_contradictions(n100_arms)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    print(
        f"  >>> {suite_name}: gz_closed={gz_pct}% (IBP={ibp_rob}->Ours={ours_rob}/ceil={atk_rob_ub}), "
        f"speedups={speedups}, contradictions={len(contradictions)}, peak_vram={peak_vram}MiB",
        flush=True,
    )
    return {
        "suite": suite_name,
        "arch": arch,
        "num_instances": len(insts),
        "avg_cand_edges": round(float(np.mean([i.cand_u.numel() for i in insts])), 2),
        "median_comb_space": int(np.median(spaces)),
        "n1_single_instance": n1_sum,
        "n100_batched": n100_sum,
        "gray_zone_closed_pct": gz_pct,
        "speedups": speedups,
        "peak_vram_mib": peak_vram,
        "contradictions": contradictions,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-12/data")
    ap.add_argument("--ckpt-dir", type=str, default="/root/qll/ar-exp/AR105-12/models")
    ap.add_argument("--out", type=str, default="results/part0b_ironlaw1_opt.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.perf_counter()
    fp32_meta = enforce_strict_fp32(args.seed)
    set_strict_fp32(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root, ckpt_dir = Path(args.data_root), Path(args.ckpt_dir)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 1a: Re-verify 0 soundness violations on optimized kernel
    s1a = verify_optimized_kernel_soundness(data_root, ckpt_dir, device, args.seed)
    if not s1a["passed"]:
        atomic_write_json(out_path, {"step1a_soundness": s1a, "gate_passed": False})
        sys.exit(1)

    # Step 1b: Build exact suites (identical seed=42 selection!)
    m_cora_gcn, cora_data, acc_cg = load_or_train_cora_model("gcn", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, device=device)
    m_cora_gin, _, acc_ci = load_or_train_cora_model("gin", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, device=device)
    m_mutag_gin, mutag_graphs, acc_mg = load_or_train_mutag_model("gin", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, relu_after_conv2=False, device=device)

    test_nodes = cora_data.test_mask.nonzero(as_tuple=False).view(-1).tolist()
    rng_c = np.random.RandomState(args.seed + 7)
    rng_c.shuffle(test_nodes)

    suites: dict[str, Any] = {}

    # 1. Cora_GCN_indAddDel_Q3 (N=100)
    cora_gcn_q3 = []
    for nid in test_nodes:
        ins = build_node_instance(cora_data, int(nid), f"cora_n{int(nid)}_indAD_Q3", m_cora_gcn, Q=3, mode="indirect_add_del", max_non_edges=80)
        if ins is not None and 85 <= ins.cand_u.numel() <= 130 and ins.X.size(0) <= 60:
            cora_gcn_q3.append(ins)
        if len(cora_gcn_q3) >= 100:
            break
    suites["cora_gcn_indAddDel_Q3"] = run_step1_suite(
        "Cora_GCN_indAddDel_Q3", cora_gcn_q3, m_cora_gcn, "gcn", device, full_data=cora_data, include_unstrat=False
    )

    # 2. Cora_GCN_indAddDel_Q4 (N=100)
    cora_gcn_q4 = []
    for nid in test_nodes:
        ins = build_node_instance(cora_data, int(nid), f"cora_n{int(nid)}_indAD_Q4", m_cora_gcn, Q=4, mode="indirect_add_del", max_non_edges=60)
        if ins is not None and 50 <= ins.cand_u.numel() <= 110 and ins.X.size(0) <= 60:
            cora_gcn_q4.append(ins)
        if len(cora_gcn_q4) >= 100:
            break
    suites["cora_gcn_indAddDel_Q4"] = run_step1_suite(
        "Cora_GCN_indAddDel_Q4", cora_gcn_q4, m_cora_gcn, "gcn", device, full_data=cora_data, include_unstrat=False
    )

    # 3. NEW Cora_GCN_direct2hop_Q3 (N=100 — includes direct edges incident to v0 to isolate Pillar 2 stratification!)
    cora_gcn_dir3 = []
    for nid in test_nodes:
        ins = build_node_instance(cora_data, int(nid), f"cora_n{int(nid)}_dir2hop_Q3", m_cora_gcn, Q=3, mode="direct_and_2hop_add_del", max_non_edges=70)
        if ins is not None and 70 <= ins.cand_u.numel() <= 130 and ins.X.size(0) <= 60:
            cora_gcn_dir3.append(ins)
        if len(cora_gcn_dir3) >= 100:
            break
    suites["cora_gcn_direct2hop_Q3"] = run_step1_suite(
        "Cora_GCN_direct2hop_Q3", cora_gcn_dir3, m_cora_gcn, "gcn", device, full_data=cora_data, include_unstrat=True
    )

    # 4. Cora_GIN_indAddDel_Q3 (N=100)
    cora_gin_q3 = []
    for nid in test_nodes:
        ins = build_node_instance(cora_data, int(nid), f"cora_n{int(nid)}_indAD_Q3", m_cora_gin, Q=3, mode="indirect_add_del", max_non_edges=80)
        if ins is not None and 85 <= ins.cand_u.numel() <= 130 and ins.X.size(0) <= 60:
            cora_gin_q3.append(ins)
        if len(cora_gin_q3) >= 100:
            break
    suites["cora_gin_indAddDel_Q3"] = run_step1_suite(
        "Cora_GIN_indAddDel_Q3", cora_gin_q3, m_cora_gin, "gin", device, full_data=cora_data, include_unstrat=False
    )

    # 5. MUTAG_GIN_fullAddDel_Q3 (N=79)
    rng_m = np.random.RandomState(args.seed)
    perm_m = rng_m.permutation(len(mutag_graphs))
    mutag_gin_ad3 = []
    for gi in perm_m:
        ins = build_graph_instance(mutag_graphs[int(gi)], f"mutag_g{int(gi)}_fullAD_Q3", m_mutag_gin, Q=3, mode="add_del")
        if ins is not None and ins.cand_u.numel() >= 85:
            mutag_gin_ad3.append(ins)
        if len(mutag_gin_ad3) >= 100:
            break
    suites["mutag_gin_fullAddDel_Q3"] = run_step1_suite(
        "MUTAG_GIN_fullAddDel_Q3", mutag_gin_ad3, m_mutag_gin, "gin", device, include_unstrat=False
    )

    total_wall = time.perf_counter() - t_all
    all_c = [c for s in suites.values() for c in s["contradictions"]]

    # Evaluate leader's binary PASS gate explicitly!
    g_q3 = suites["cora_gcn_indAddDel_Q3"]["speedups"]["N100_vs_Veto1g-EdgeCROWN-CPU16-Warm"]
    g_q4 = suites["cora_gcn_indAddDel_Q4"]["speedups"]["N100_vs_Veto1g-EdgeCROWN-CPU16-Warm"]
    g_dir = suites["cora_gcn_direct2hop_Q3"]["speedups"]["N100_vs_Veto1g-EdgeCROWN-CPU16-Warm"]
    g_mg_h = suites["mutag_gin_fullAddDel_Q3"]["speedups"]["N100_vs_HiGHS-16c-Warm"]
    g_mg_s = suites["mutag_gin_fullAddDel_Q3"]["speedups"]["N100_vs_SCIP-MPNN-Warm"]

    gate_eval = {
        "soundness_zero_violations": bool(s1a["soundness_violations"] == 0 and len(all_c) == 0),
        "cora_gcn_Q3_vs_warm_cpu16_x": g_q3,
        "cora_gcn_Q4_vs_warm_cpu16_x": g_q4,
        "cora_gcn_direct2hop_Q3_vs_warm_cpu16_x": g_dir,
        "mutag_gin_Q3_vs_warm_highs16_x": g_mg_h,
        "mutag_gin_Q3_vs_warm_scip_x": g_mg_s,
        "all_cora_gcn_ge_3x": bool(g_q3 >= 3.0 and g_q4 >= 3.0 and g_dir >= 3.0),
        "mutag_gin_ge_10x_milp": bool(g_mg_h >= 10.0 and g_mg_s >= 10.0),
        "step1_binary_gate_passed": bool(
            s1a["soundness_violations"] == 0 and len(all_c) == 0
            and g_q3 >= 3.0 and g_q4 >= 3.0 and g_dir >= 3.0
            and g_mg_h >= 10.0 and g_mg_s >= 10.0
        ),
    }

    payload = {
        "stage": "part0b_step1_ironlaw1_opt",
        "fp32_guard": fp32_meta,
        "total_wall_s": round(total_wall, 2),
        "total_gpuh": round(total_wall / 3600.0, 4),
        "optimizations": [
            "Zero-autograd exact Danskin analytic dual ascent (_optimize_dual_analytic_2l, @torch.no_grad)",
            "Sparse 2-endpoint active-1-hop Layer-1 pre-activation gather kernel (replaces O(N^2 H M) dense GEMM, 100% algebraically identical)",
            "O(M*Q) torch.topk knapsack replacing O(M log M) full sort",
            "Size-homogeneous adaptive wavefront bucketing (batch_size=1024) + batched FP32 primal screen",
            "Deferred batched FP64 outward-rounded certificate queue (prunable-only root + flush>=512) with exact fp64_cert_time_s telemetry",
            "Warm zero-spawn persistent 16-core CPU pools (warmup barrier before t0) for ALL CPU baselines",
        ],
        "step1a_soundness": s1a,
        "suites": suites,
        "cross_arm_contradictions": len(all_c),
        "gate_evaluation": gate_eval,
    }
    atomic_write_json(out_path, payload)
    print(f"\n=== STEP 1 COMPLETE in {total_wall:.1f}s ({total_wall/3600:.4f} GPUh) | gate={gate_eval} ===", flush=True)
    if all_c:
        sys.exit(1)


if __name__ == "__main__":
    main()
