#!/usr/bin/env python3
"""AR105-12 Step 1 v3: Combined Global Wavefront (bucket_size=128) + Sparse 2-Endpoint L1 Gate.

Tests the exact combined optimal kernel (zero-autograd analytic dual + sparse 2-endpoint active-1-hop L1
+ single global wavefront bucket_size=128 + prunable-only root FP64 + deferred FP64 queue flush>=512)
against IDENTICAL-kernel warm zero-spawn 16-core CPU EdgeCROWN-BaB, Veto1d-Unstrat-GPU, and warm
16-core HiGHS / SCIP-MPNN on MUTAG_GIN_Q3, plus 200-instance exhaustive soundness re-audit.
"""
from __future__ import annotations

import argparse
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
    set_strict_fp32,
    extract_weights,
    load_or_train_mutag_model,
    load_or_train_cora_model,
    build_graph_instance,
    build_node_instance,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.bab import (
    BaBConfig,
    verify_instance_bab,
    verify_batch_multi_instance_gpu,
    verify_batch_cpu16,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.baselines import run_cpu16_baseline_batch
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0b_ironlaw1_opt import (
    comb_space_size,
    summarize_bab,
    summarize_bl,
    check_contradictions,
    verify_optimized_kernel_soundness,
)


def run_v3_suite(
    suite_name: str,
    insts: list[Any],
    model: torch.nn.Module,
    arch: str,
    device: torch.device,
    full_data: Any = None,
    include_unstrat: bool = False,
    include_milp: bool = False,
) -> dict[str, Any]:
    spaces = [comb_space_size(ins.cand_u.numel(), ins.Q) for ins in insts]
    print(f"\n=== V3 SUITE: {suite_name} (N={len(insts)}, mean_M={np.mean([i.cand_u.numel() for i in insts]):.1f}, median_space={int(np.median(spaces)):,}) ===", flush=True)
    model.to(device); model.eval()
    weights = extract_weights(model)
    ours_cfg = BaBConfig(
        mode="edgecrown", fixed_mu=None, use_stratification=True, warm_start=True,
        branch_rule="dual_sens", root_opt_steps=20, node_opt_steps=8, opt_lr=0.25,
        batch_size=1024, max_nodes=2048, timeout_s=20.0,
    )
    # GPU warmup
    _ = verify_instance_bab(insts[0], model, weights, BaBConfig(mode="edgecrown", root_opt_steps=4, node_opt_steps=2, max_nodes=16, timeout_s=3.0), device=device, full_data=full_data)
    torch.cuda.synchronize(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    arms: dict[str, list[Any]] = {}
    summ: dict[str, Any] = {}

    rl, wall = verify_batch_multi_instance_gpu(insts, model, weights, ours_cfg, device=device, full_data=full_data)
    ec_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    arms["EdgeCROWN-GPU"] = rl
    summ["EdgeCROWN-GPU"] = summarize_bab(rl, wall)
    s = summ["EdgeCROWN-GPU"]
    print(f"  [N={len(insts):3d}] EdgeCROWN-GPU           : exact={s['exact_solved']:3d}/{len(insts)} (rob={s['robust']:3d}, vul={s['vulnerable']:3d}) | wall={wall:6.3f}s ({s['throughput_inst_per_s']:6.1f} inst/s) nodes={s['bab_nodes_mean']:6.1f} fp64={s['fp64_overhead_pct']:4.1f}% ({s['fp64_wall_s']:.3f}s) vram={ec_vram}MiB", flush=True)

    if include_unstrat:
        rl_u, w_u = verify_batch_multi_instance_gpu(insts, model, weights, BaBConfig(**{**ours_cfg.__dict__, "use_stratification": False}), device=device, full_data=full_data)
        arms["Veto1d-Unstrat-GPU"] = rl_u
        summ["Veto1d-Unstrat-GPU"] = summarize_bab(rl_u, w_u)
        su = summ["Veto1d-Unstrat-GPU"]
        print(f"  [N={len(insts):3d}] Veto1d-Unstrat-GPU      : exact={su['exact_solved']:3d}/{len(insts)} (rob={su['robust']:3d}, vul={su['vulnerable']:3d}) | wall={w_u:6.3f}s ({su['throughput_inst_per_s']:6.1f} inst/s) nodes={su['bab_nodes_mean']:6.1f} fp64={su['fp64_overhead_pct']:4.1f}% ({su['fp64_wall_s']:.3f}s)", flush=True)

    r_c16, w_c16 = verify_batch_cpu16(insts, model, weights, ours_cfg, num_workers=16, full_data=full_data)
    arms["Veto1g-EdgeCROWN-CPU16-Warm"] = r_c16
    summ["Veto1g-EdgeCROWN-CPU16-Warm"] = summarize_bab(r_c16, w_c16)
    sc = summ["Veto1g-EdgeCROWN-CPU16-Warm"]
    print(f"  [N={len(insts):3d}] Veto1g-CPU16-Warm       : exact={sc['exact_solved']:3d}/{len(insts)} (rob={sc['robust']:3d}, vul={sc['vulnerable']:3d}) | wall={w_c16:6.3f}s ({sc['throughput_inst_per_s']:6.1f} inst/s) nodes={sc['bab_nodes_mean']:6.1f}", flush=True)

    if include_milp:
        for label, mkey in [("HiGHS-16c-Warm", "highs"), ("SCIP-MPNN-Warm", "scip")]:
            rb, wb = run_cpu16_baseline_batch(mkey, insts, model, weights, time_limit=4.0, num_workers=16, full_data=full_data)
            arms[label] = rb
            summ[label] = summarize_bl(rb, wb)
            sb = summ[label]
            print(f"  [N={len(insts):3d}] {label:24s}: exact={sb['exact_solved']:3d}/{len(insts)} (rob={sb['robust']:3d}, vul={sb['vulnerable']:3d}) | wall={wb:6.3f}s ({sb['throughput_inst_per_s']:6.1f} inst/s)", flush=True)

    ec_wall = max(summ["EdgeCROWN-GPU"]["total_wall_s"], 1e-6)
    speedups = {f"N100_vs_{k}": round(summ[k]["total_wall_s"] / ec_wall, 2) for k in summ if k != "EdgeCROWN-GPU"}
    contradictions = check_contradictions(arms)
    print(f"  >>> {suite_name}: speedups={speedups}, ec_vram={ec_vram}MiB, contradictions={len(contradictions)}", flush=True)
    return {
        "suite": suite_name, "arch": arch, "num_instances": len(insts),
        "avg_cand_edges": round(float(np.mean([i.cand_u.numel() for i in insts])), 2),
        "median_comb_space": int(np.median(spaces)),
        "n100_batched": summ, "speedups": speedups,
        "edgecrown_peak_vram_mib": ec_vram, "contradictions": contradictions,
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

    s1a = verify_optimized_kernel_soundness(data_root, ckpt_dir, device, args.seed)
    if not s1a["passed"]:
        sys.exit(1)

    m_cg, cora_data, _ = load_or_train_cora_model("gcn", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, device=device)
    m_ci, _, _ = load_or_train_cora_model("gin", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, device=device)
    m_mg, mutag_graphs, _ = load_or_train_mutag_model("gin", data_root, ckpt_dir, hidden_dim=32, seed=args.seed, relu_after_conv2=False, device=device)

    test_nodes = cora_data.test_mask.nonzero(as_tuple=False).view(-1).tolist()
    rng_c = np.random.RandomState(args.seed + 7); rng_c.shuffle(test_nodes)

    def _build_cora(m, Q, mode, max_ne, m_lo, m_hi, tag):
        out = []
        for nid in test_nodes:
            ins = build_node_instance(cora_data, int(nid), f"cora_n{int(nid)}_{tag}", m, Q=Q, mode=mode, max_non_edges=max_ne)
            if ins is not None and m_lo <= ins.cand_u.numel() <= m_hi and ins.X.size(0) <= 60:
                out.append(ins)
            if len(out) >= 100:
                break
        return out

    rng_m = np.random.RandomState(args.seed); perm_m = rng_m.permutation(len(mutag_graphs))
    mutag_gin_ad3 = []
    for gi in perm_m:
        ins = build_graph_instance(mutag_graphs[int(gi)], f"mutag_g{int(gi)}_fullAD_Q3", m_mg, Q=3, mode="add_del")
        if ins is not None and ins.cand_u.numel() >= 85:
            mutag_gin_ad3.append(ins)
        if len(mutag_gin_ad3) >= 100:
            break

    suites = {
        "cora_gcn_indAddDel_Q3": run_v3_suite("Cora_GCN_indAddDel_Q3", _build_cora(m_cg, 3, "indirect_add_del", 80, 85, 130, "indAD_Q3"), m_cg, "gcn", device, full_data=cora_data),
        "cora_gcn_indAddDel_Q4": run_v3_suite("Cora_GCN_indAddDel_Q4", _build_cora(m_cg, 4, "indirect_add_del", 60, 50, 110, "indAD_Q4"), m_cg, "gcn", device, full_data=cora_data),
        "cora_gcn_direct2hop_Q3": run_v3_suite("Cora_GCN_direct2hop_Q3", _build_cora(m_cg, 3, "direct_and_2hop_add_del", 70, 70, 130, "dir2hop_Q3"), m_cg, "gcn", device, full_data=cora_data, include_unstrat=True),
        "cora_gin_indAddDel_Q3": run_v3_suite("Cora_GIN_indAddDel_Q3", _build_cora(m_ci, 3, "indirect_add_del", 80, 85, 130, "indAD_Q3"), m_ci, "gin", device, full_data=cora_data),
        "mutag_gin_fullAddDel_Q3": run_v3_suite("MUTAG_GIN_fullAddDel_Q3", mutag_gin_ad3, m_mg, "gin", device, include_milp=True),
    }

    total_wall = time.perf_counter() - t_all
    all_c = [c for s in suites.values() for c in s["contradictions"]]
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
        "stage": "part0b_step1_v3_global_wavefront_sparse_l1",
        "fp32_guard": fp32_meta,
        "total_wall_s": round(total_wall, 2),
        "total_gpuh": round(total_wall / 3600.0, 4),
        "optimizations": [
            "Zero-autograd exact Danskin analytic dual ascent (_optimize_dual_analytic_2l, @torch.no_grad)",
            "Sparse 2-endpoint active-1-hop Layer-1 pre-activation gather kernel (replaces O(N^2 H M) dense GEMM, 3.5x faster FP64)",
            "O(M*Q) torch.topk knapsack replacing O(M log M) full sort",
            "Global single-wavefront packing (bucket_size=128 when N_max<=80, adaptive bucketing only for N_max>80)",
            "Prunable-only root FP64 + deferred batched FP64 outward-rounded certificate queue (flush>=512) with exact fp64_cert_time_s telemetry",
            "Warm zero-spawn persistent 16-core CPU pools (warmup barrier before t0) running IDENTICAL optimized kernel",
        ],
        "step1a_soundness": s1a,
        "suites": suites,
        "cross_arm_contradictions": len(all_c),
        "gate_evaluation": gate_eval,
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _SCRIPT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, payload)
    print(f"\n=== STEP 1 V3 COMPLETE in {total_wall:.1f}s ({total_wall/3600:.4f} GPUh) | gate={gate_eval} ===", flush=True)


if __name__ == "__main__":
    main()
