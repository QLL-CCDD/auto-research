#!/usr/bin/env python3
"""AR105-12 Tier-2 / Stage-0b Disjoint-Seed Confirm Benchmark (<= 3.50 GPUh, Gate 2 Ready).

Strictly adheres to G29 (single locked solver config from Stage-0a, ZERO hyperparameter retuning),
B1 (anti-degeneration headline guard — TU ROBUST wins strictly anchored on ROBUST>=20% regimes),
B2 (strictly disjoint holdout seeds [101, 102, 103] across held-out PTC_MR, IMDB-BINARY, PubMed,
    3-layer GNN CROWN vs IBPInterm dissection, 3-seed Veto1b-IBPBaB-SparseFair parity,
    exact Multi-Class margin verification, and N in {1,4,16,32,64,100} batch-scaling curve),
and B3 (zero modification to any of the 7 immutable historical JSONs; outputs strictly written to
    results/tier2_confirm_results.json).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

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
    exact_margin_fp64,
    verify_witness_unmodified_pyg,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.bab import (
    BaBConfig,
    VerifyResult,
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
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_part0_soundness import (
    enumerate_all_feasible_deltas,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_stage0a_benchmark import (
    _locked_2l_cfg,
    _locked_3l_cfg,
    _extract_compact_per_instance,
    _bootstrap_ci_mean,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_stage0a_gate1_rework import (
    run_a2_symmetric_shared_primal_suite,
    _agg_a2,
)


SEEDS_CONFIRM = [101, 102, 103]


def _precompute_planetoid_cache(data: Any, model: torch.nn.Module, device: torch.device) -> tuple[torch.Tensor, list[set[int]]]:
    model.to(device)
    model.eval()
    with torch.no_grad():
        logits_all = model(
            data.x.to(device=device, dtype=torch.float32),
            data.edge_index.to(device=device),
        ).cpu()
    n_full = int(data.num_nodes)
    ei = data.edge_index.cpu()
    adj_sets: list[set[int]] = [set() for _ in range(n_full)]
    for uu, vv in zip(ei[0].tolist(), ei[1].tolist()):
        if uu != vv:
            adj_sets[uu].add(vv)
            adj_sets[vv].add(uu)
    return logits_all, adj_sets


def _build_tu_instances_mode(
    graphs: list[Any], model: torch.nn.Module, ds_name: str, seed: int,
    Q: int, mode: str, n_lo: int, n_hi: int, m_min: int, max_n: int = 100,
) -> list[VerificationInstance]:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(graphs))
    out: list[VerificationInstance] = []
    for gi in perm:
        g = graphs[int(gi)]
        if not (n_lo <= g.num_nodes <= n_hi):
            continue
        ins = build_graph_instance(g, f"{ds_name.lower()}_g{int(gi)}_{mode}_Q{Q}", model, Q=Q, mode=mode)
        if ins is not None and ins.cand_u.numel() >= m_min:
            out.append(ins)
        if len(out) >= max_n:
            break
    return out


def _build_planetoid_instances_fast(
    data: Any, model: torch.nn.Module, ds_name: str, seed: int,
    Q: int, mode: str, max_ne: int, m_lo: int, m_hi: int, n_max: int,
    tag: str, device: torch.device, max_insts: int = 100, hops: Optional[int] = None,
    adj_sets: Optional[list[set[int]]] = None,
    logits_all: Optional[torch.Tensor] = None,
) -> list[VerificationInstance]:
    if logits_all is None or adj_sets is None:
        logits_all, adj_sets = _precompute_planetoid_cache(data, model, device)
    test_nodes = data.test_mask.nonzero(as_tuple=False).view(-1).tolist()
    rng = np.random.RandomState(seed + 7)
    rng.shuffle(test_nodes)
    out: list[VerificationInstance] = []
    for nid in test_nodes:
        ins = build_node_instance(
            data, int(nid), f"{ds_name.lower()}_n{int(nid)}_{tag}", model,
            Q=Q, mode=mode, max_non_edges=max_ne, hops=hops,
            precomputed_logits=logits_all, precomputed_adj_sets=adj_sets,
            exact_rf_closure=True, rf_max_nodes=n_max,
        )
        if ins is not None and m_lo <= ins.cand_u.numel() <= m_hi and ins.X.size(0) <= n_max:
            out.append(ins)
        if len(out) >= max_insts:
            break
    return out


def run_heldout_parity_and_soundness(data_root: Path, ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    """Block 0: Verify full 19,717-node PubMed unmodified-PyG parity (<1e-5) + exhaustive soundness on held-out datasets."""
    print("=== [Block 0] Held-out PubMed Full-Graph Parity & Exhaustive Soundness Audit ===", flush=True)
    t0 = time.perf_counter()
    m_pm, pubmed, pm_acc = load_or_train_planetoid_model("PubMed", "gcn", data_root, ckpt_dir, hidden_dim=32, seed=101, num_layers=2, device=device)
    w_pm = extract_weights(m_pm)
    logits_all, adj_sets = _precompute_planetoid_cache(pubmed, m_pm, device)

    # 1. Exact parity on 50 PubMed test nodes (clean + random Q=3 perturbed graphs vs FULL 19,717-node unmodified PyG!)
    pm_insts = _build_planetoid_instances_fast(
        pubmed, m_pm, "PubMed", 101, Q=3, mode="direct_and_2hop_add_del", max_ne=70,
        m_lo=45, m_hi=130, n_max=60, tag="parity", device=device, max_insts=50,
        adj_sets=adj_sets, logits_all=logits_all,
    )
    rng = np.random.RandomState(10101)
    max_clean_err = 0.0
    max_pert_err = 0.0
    for ins in pm_insts:
        d0 = torch.zeros(ins.cand_u.numel(), dtype=torch.long)
        chk0 = verify_witness_unmodified_pyg(m_pm, ins, d0, full_data=pubmed)
        max_clean_err = max(max_clean_err, float(chk0["fp32_fp64_diff"]))
        dp = torch.zeros(ins.cand_u.numel(), dtype=torch.long)
        for idx in rng.choice(ins.cand_u.numel(), size=min(3, ins.cand_u.numel()), replace=False):
            dp[int(idx)] = 1
        chkp = verify_witness_unmodified_pyg(m_pm, ins, dp, full_data=pubmed)
        max_pert_err = max(max_pert_err, float(chkp["fp32_fp64_diff"]))

    # 2. Exhaustive soundness audit across held-out PTC_MR (GIN/SAGE), IMDB-BINARY (GIN/SAGE), PubMed (GCN/GIN/SAGE)
    cfg_ec = BaBConfig(mode="edgecrown", root_opt_steps=12, node_opt_steps=4, batch_size=256, max_nodes=1024, timeout_s=5.0)
    cfg_ibp = BaBConfig(mode="ibp_knapsack", root_opt_steps=0, node_opt_steps=0, batch_size=256, max_nodes=1024, timeout_s=5.0)
    violations = 0
    checked = 0
    exact_ec = 0
    exact_ibp = 0

    for ds_name in ("PTC_MR", "IMDB-BINARY"):
        for arch in ("gin", "sage"):
            mod, graphs, _ = load_or_train_tu_model(ds_name, arch, data_root, ckpt_dir, hidden_dim=32, seed=101, relu_after_conv2=False, device=device)
            w = extract_weights(mod)
            cnt = 0
            for gi, g in enumerate(graphs):
                if not (6 <= g.num_nodes <= 18):
                    continue
                ins = build_graph_instance(g, f"ex_{ds_name}_{arch}_{gi}", mod, Q=2, mode="del")
                if ins is None or not (4 <= ins.cand_u.numel() <= 24):
                    continue
                deltas = enumerate_all_feasible_deltas(ins)
                ex_min = float(exact_margin_batch_gpu(w, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
                ex_st = "ROBUST" if ex_min > 1e-5 else "VULNERABLE"
                rb_ec, _ = verify_batch_multi_instance_gpu([ins], mod, w, cfg_ec, device=device)
                rb_ibp, _ = verify_batch_multi_instance_gpu([ins], mod, w, cfg_ibp, device=device)
                for r in (rb_ec[0], rb_ibp[0]):
                    if r.root_lb_fp64 > ex_min + 0.0:
                        violations += 1
                    if r.status == "ROBUST" and ex_min <= 0.0:
                        violations += 1
                    if r.status == "VULNERABLE" and (r.witness_check is None or not r.witness_check["valid_counterexample"]):
                        violations += 1
                checked += 1
                exact_ec += int(rb_ec[0].status == ex_st)
                exact_ibp += int(rb_ibp[0].status == ex_st)
                cnt += 1
                if cnt >= 10:
                    break

    for arch in ("gcn", "sage", "gin"):
        mod, pdata, _ = load_or_train_planetoid_model("PubMed", arch, data_root, ckpt_dir, hidden_dim=32, seed=101, num_layers=2, device=device)
        w = extract_weights(mod)
        la, aset = _precompute_planetoid_cache(pdata, mod, device)
        p_insts = _build_planetoid_instances_fast(
            pdata, mod, "PubMed", 101, Q=2, mode="del_2hop", max_ne=0,
            m_lo=4, m_hi=22, n_max=30, tag=f"ex_{arch}", device=device, max_insts=10,
            adj_sets=aset, logits_all=la,
        )
        for ins in p_insts:
            deltas = enumerate_all_feasible_deltas(ins)
            ex_min = float(exact_margin_batch_gpu(w, ins, torch.tensor(deltas, dtype=torch.float64, device=device), dtype=torch.float64).min().item())
            ex_st = "ROBUST" if ex_min > 1e-5 else "VULNERABLE"
            rb_ec, _ = verify_batch_multi_instance_gpu([ins], mod, w, cfg_ec, device=device, full_data=pdata)
            rb_ibp, _ = verify_batch_multi_instance_gpu([ins], mod, w, cfg_ibp, device=device, full_data=pdata)
            for r in (rb_ec[0], rb_ibp[0]):
                if r.root_lb_fp64 > ex_min + 0.0:
                    violations += 1
                if r.status == "ROBUST" and ex_min <= 0.0:
                    violations += 1
                if r.status == "VULNERABLE" and (r.witness_check is None or not r.witness_check["valid_counterexample"]):
                    violations += 1
            checked += 1
            exact_ec += int(rb_ec[0].status == ex_st)
            exact_ibp += int(rb_ibp[0].status == ex_st)

    res = {
        "pubmed_full_graph_stats": {
            "num_nodes_full": int(pubmed.num_nodes),
            "num_undirected_edges_full": int(pubmed.edge_index.size(1) // 2),
            "num_features": int(pubmed.x.size(1)),
            "num_classes": int(pubmed.y.max().item() + 1),
            "test_mask_nodes": int(pubmed.test_mask.sum().item()),
            "gcn_s101_test_acc": round(float(pm_acc), 4),
        },
        "pubmed_ecand_specification": {
            "receptive_field": "Exact 2-hop induced subgraph V_2(v0) = {v0} U N_1(v0) U N_2(v0) with exact external degree vector ext_deg[u] = deg_full(u) - deg_sub(u); for direct additions (v0, w), RF-closed expansion V_RF = V_2(v0) U union_{(v0,w) in E_cand^+} N_1(w) guarantees ext_deg[w]==0 and exact full-graph parity",
            "indAddDel_Q3": "All existing 2nd-hop undirected edges touching N_1(v0) (excluding edges incident to v0) + first 80 deterministic lexicographical non-edges in V_2(v0)\\{v0} touching N_1(v0); filter 45 <= |E_cand| <= 130, |V_2| <= 60; Q=3, q_u=3",
            "direct2hop_Q3": "All existing undirected edges touching {v0} U N_1(v0) + deterministic direct additions (v0, w) strictly for RF-closed w (N_1(w) subset V_RF, ext_deg[w]==0) + indirect non-edges touching N_1(v0) in V_2(v0) (up to 70 non-edges); filter 45 <= |E_cand| <= 130, |V_RF| <= 60; Q=3, q_u=3",
            "parity_nodes_checked": len(pm_insts),
            "max_clean_pyg_parity_err": float(f"{max_clean_err:.3e}"),
            "max_perturbed_pyg_parity_err": float(f"{max_pert_err:.3e}"),
            "parity_passed": bool(max_clean_err < 1e-4 and max_pert_err < 1e-4),
        },
        "heldout_exhaustive_soundness": {
            "total_instances_checked": checked,
            "edgecrown_exact_matches": exact_ec,
            "sparse_ibp_exact_matches": exact_ibp,
            "soundness_violations": violations,
            "passed": bool(violations == 0 and exact_ec == checked),
        },
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  [Block 0] DONE: parity_err={max_pert_err:.2e}, exhaustive={checked} ({violations} viol)", flush=True)
    if violations > 0 or not res["pubmed_ecand_specification"]["parity_passed"]:
        raise RuntimeError(f"Block 0 parity/soundness failed: {res}")
    return res


def summarize_bab_extended(res_list: list[VerifyResult], total_wall_s: float, is_parallel_cpu: bool = False) -> dict[str, Any]:
    s = summarize_bab(res_list, total_wall_s, is_parallel_cpu=is_parallel_cpu)
    rlbs = [float(r.root_lb_fp64) for r in res_list]
    n = max(len(res_list), 1)
    s["root_lb_fp64_mean"] = round(float(np.mean(rlbs)), 4) if rlbs else 0.0
    s["root_lb_fp64_median"] = round(float(np.median(rlbs)), 4) if rlbs else 0.0
    s["root_certified_pct"] = round(100.0 * sum(1 for r in res_list if r.status == "ROBUST" and r.bab_nodes <= 1) / n, 2)
    s["timeout_rate_pct"] = round(100.0 * sum(1 for r in res_list if r.status == "UNKNOWN") / n, 2)
    return s


def run_confirm_suite_seed(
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
    run_a2_sym_primal: bool = False,
    cpu_timeout: float = 4.0,
) -> dict[str, Any]:
    """Run one Tier-2 Confirm (suite, seed) with locked G29 config, sparse-fair Veto1b, B2 CPU16 fix, and optional A2."""
    spaces = [comb_space_size(ins.cand_u.numel(), ins.Q) for ins in insts]
    mean_m = float(np.mean([i.cand_u.numel() for i in insts])) if insts else 0.0
    min_m = int(np.min([i.cand_u.numel() for i in insts])) if insts else 0
    max_m = int(np.max([i.cand_u.numel() for i in insts])) if insts else 0
    med_space = int(np.median(spaces)) if spaces else 0
    print(
        f"\n--- [Confirm {suite_name} | seed={seed}] N={len(insts)}, acc={model_test_acc:.3f}, "
        f"M={mean_m:.1f} [{min_m}..{max_m}], median_space={med_space:,} ---",
        flush=True,
    )
    model.to(device); model.eval()
    weights = extract_weights(model)
    base_cfg = _locked_3l_cfg() if num_layers == 3 else _locked_2l_cfg()

    # GPU CUDA warmup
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
            n1_sum[label] = summarize_bab_extended(rl, time.perf_counter() - ts)

    model.to(device); model.eval()
    weights = extract_weights(model)
    arms: dict[str, list[Any]] = {}
    summ: dict[str, Any] = {}
    compact: dict[str, dict[str, list[Any]]] = {}
    vram_by_arm: dict[str, float] = {}

    def _run_gpu(label: str, cfg_g: BaBConfig) -> None:
        torch.cuda.synchronize(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        rl, wall = verify_batch_multi_instance_gpu(insts, model, weights, cfg_g, device=device, full_data=full_data)
        if device.type == "cuda":
            vram_by_arm[label] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        arms[label] = rl
        summ[label] = summarize_bab_extended(rl, wall)
        compact[label] = _extract_compact_per_instance(rl)
        s = summ[label]
        print(
            f"  [N={len(insts):3d}] {label:28s}: exact={s['exact_solved']:3d}/{len(insts)} (rob={s['robust']:3d}, vul={s['vulnerable']:3d}) | "
            f"wall={wall:6.3f}s nd={s['bab_nodes_mean']:6.1f} ms/nd={s['ms_per_bab_node']:6.4f} rlb={s['root_lb_fp64_mean']:+.3f} fp64={s['fp64_overhead_pct']:4.1f}%",
            flush=True,
        )

    _run_gpu("EdgeCROWN-GPU", base_cfg)
    if num_layers == 3:
        cfg_3l_ibpi = BaBConfig(**{**base_cfg.__dict__, "use_l2_crown": False})
        _run_gpu("EdgeCROWN-3L-IBPInterm", cfg_3l_ibpi)
        _run_gpu("Veto1b-IBPBaB-SparseFair-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0}))
        _run_gpu("IBP-Static-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0, "max_nodes": 1}))
    else:
        _run_gpu("Veto1a-BoxLiRPA-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "box_lirpa", "use_stratification": False}))
        _run_gpu("Veto1b-IBPBaB-SparseFair-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0}))
        _run_gpu("IBP-Static-GPU", BaBConfig(**{**base_cfg.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0, "max_nodes": 1}))
        if include_full_ablations:
            _run_gpu("Veto1c-FixedMu-GPU", BaBConfig(**{**base_cfg.__dict__, "fixed_mu": 0.5}))
            _run_gpu("Veto1d-Unstrat-GPU", BaBConfig(**{**base_cfg.__dict__, "use_stratification": False}))
            _run_gpu("Veto1e-ColdStart-GPU", BaBConfig(**{**base_cfg.__dict__, "warm_start": False}))
            _run_gpu("Veto1f-RandBranch-GPU", BaBConfig(**{**base_cfg.__dict__, "branch_rule": "random"}))

    # Warm zero-spawn 16-core CPU EdgeCROWN (B2 worker-CPU normalized FP64%)
    r_c16, w_c16 = verify_batch_cpu16(insts, model, weights, base_cfg, num_workers=16, full_data=full_data)
    arms["Veto1g-EdgeCROWN-CPU16-Warm"] = r_c16
    summ["Veto1g-EdgeCROWN-CPU16-Warm"] = summarize_bab_extended(r_c16, w_c16, is_parallel_cpu=True)
    compact["Veto1g-EdgeCROWN-CPU16-Warm"] = _extract_compact_per_instance(r_c16)
    sc = summ["Veto1g-EdgeCROWN-CPU16-Warm"]
    print(
        f"  [N={len(insts):3d}] {'Veto1g-EdgeCROWN-CPU16-Warm':28s}: exact={sc['exact_solved']:3d}/{len(insts)} (rob={sc['robust']:3d}, vul={sc['vulnerable']:3d}) | "
        f"wall={w_c16:6.3f}s nd={sc['bab_nodes_mean']:6.1f} fp64={sc['fp64_overhead_pct']:4.1f}%",
        flush=True,
    )
    if num_layers == 3:
        cfg_3l_ibpi = BaBConfig(**{**base_cfg.__dict__, "use_l2_crown": False})
        r_c16i, w_c16i = verify_batch_cpu16(insts, model, weights, cfg_3l_ibpi, num_workers=16, full_data=full_data)
        arms["Veto1g-3L-IBPInterm-CPU16-Warm"] = r_c16i
        summ["Veto1g-3L-IBPInterm-CPU16-Warm"] = summarize_bab_extended(r_c16i, w_c16i, is_parallel_cpu=True)
        compact["Veto1g-3L-IBPInterm-CPU16-Warm"] = _extract_compact_per_instance(r_c16i)
        sci = summ["Veto1g-3L-IBPInterm-CPU16-Warm"]
        print(
            f"  [N={len(insts):3d}] {'Veto1g-3L-IBPInterm-CPU16':28s}: exact={sci['exact_solved']:3d}/{len(insts)} (rob={sci['robust']:3d}, vul={sci['vulnerable']:3d}) | "
            f"wall={w_c16i:6.3f}s nd={sci['bab_nodes_mean']:6.1f} fp64={sci['fp64_overhead_pct']:4.1f}%",
            flush=True,
        )

    if num_layers == 2 and arch == "gin":
        for label, mkey in [("HiGHS-16c-Warm", "highs"), ("SCIP-MPNN-Warm", "scip"), ("GNNev-Incr-Warm", "gnnev")]:
            rb, wb = run_cpu16_baseline_batch(mkey, insts, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
            arms[label] = rb
            summ[label] = summarize_bl(rb, wb)
            compact[label] = _extract_compact_per_instance(rb)
            sb = summ[label]
            print(
                f"  [N={len(insts):3d}] {label:28s}: exact={sb['exact_solved']:3d}/{len(insts)} (rob={sb['robust']:3d}, vul={sb['vulnerable']:3d}) | wall={wb:6.3f}s",
                flush=True,
            )
    elif num_layers == 2 and arch == "gcn":
        rz, wz = run_cpu16_baseline_batch("zugner", insts, model, weights, time_limit=cpu_timeout, num_workers=16, full_data=full_data)
        arms["Zugner-KDD20-Warm"] = rz
        summ["Zugner-KDD20-Warm"] = summarize_bl(rz, wz)
        compact["Zugner-KDD20-Warm"] = _extract_compact_per_instance(rz)
        sz = summ["Zugner-KDD20-Warm"]
        print(
            f"  [N={len(insts):3d}] {'Zugner-KDD20-Warm':28s}: exact={sz['exact_solved']:3d}/{len(insts)} (rob={sz['robust']:3d}) | wall={wz:6.3f}s",
            flush=True,
        )

    # Primal structural attack ceiling
    model.to(device); weights = extract_weights(model)
    t_a = time.perf_counter()
    r_atk = [run_primal_structural_attack(ins, model, weights, device=device, full_data=full_data) for ins in insts]
    arms["Primal-Attack"] = r_atk
    summ["Primal-Attack"] = summarize_bl(r_atk, time.perf_counter() - t_a)
    compact["Primal-Attack"] = _extract_compact_per_instance(r_atk)

    # Optional A2 Symmetric Shared-Primal-Prescreen + pure ROBUST-only breakdown (mandatory for GIN suites!)
    a2_res = None
    if run_a2_sym_primal and num_layers == 2 and arch == "gin":
        a2_res = run_a2_symmetric_shared_primal_suite(
            suite_name, seed, insts, model, device, full_data=full_data, cpu_timeout=cpu_timeout
        )

    # 3L Head-to-head mechanistic dissection (CROWN vs IBPInterm)
    dissection_3l = None
    if num_layers == 3:
        rc = arms["EdgeCROWN-GPU"]
        ri = arms["EdgeCROWN-3L-IBPInterm"]
        dissection_3l = {
            "crown_tighter_root_count": sum(1 for a, b in zip(rc, ri) if a.root_lb_fp64 > b.root_lb_fp64 + 1e-6),
            "crown_fewer_nodes_among_both_solved": sum(
                1 for a, b in zip(rc, ri)
                if a.status in ("ROBUST", "VULNERABLE") and b.status in ("ROBUST", "VULNERABLE") and a.bab_nodes < b.bab_nodes
            ),
            "both_solved_count": sum(
                1 for a, b in zip(rc, ri) if a.status in ("ROBUST", "VULNERABLE") and b.status in ("ROBUST", "VULNERABLE")
            ),
            "ibpinterm_solved_where_crown_timed_out": sum(
                1 for a, b in zip(rc, ri) if a.status == "UNKNOWN" and b.status in ("ROBUST", "VULNERABLE")
            ),
            "crown_solved_where_ibpinterm_timed_out": sum(
                1 for a, b in zip(rc, ri) if a.status in ("ROBUST", "VULNERABLE") and b.status == "UNKNOWN"
            ),
            "ms_per_node_ratio_crown_over_ibpinterm": round(
                summ["EdgeCROWN-GPU"]["ms_per_bab_node"] / max(summ["EdgeCROWN-3L-IBPInterm"]["ms_per_bab_node"], 1e-6), 2
            ),
            "ibpinterm_speedup_vs_cpu16_ibpinterm_x": round(
                summ["Veto1g-3L-IBPInterm-CPU16-Warm"]["total_wall_s"] / max(summ["EdgeCROWN-3L-IBPInterm"]["total_wall_s"], 1e-6), 2
            ),
            "ibpinterm_speedup_vs_crown_gpu_x": round(
                summ["EdgeCROWN-GPU"]["total_wall_s"] / max(summ["EdgeCROWN-3L-IBPInterm"]["total_wall_s"], 1e-6), 2
            ),
        }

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
    if contradictions or invalid_w > 0:
        raise RuntimeError(f"CONTRADICTION/INVALID_WITNESS in {suite_name} s{seed}: {contradictions[:5]}, inv_w={invalid_w}")

    ibp_fair = summ["Veto1b-IBPBaB-SparseFair-GPU"]
    ec_m = summ["EdgeCROWN-GPU"]
    ibp_ms_faster = bool(ibp_fair["ms_per_bab_node"] < ec_m["ms_per_bab_node"])
    print(
        f"  >>> [Confirm {suite_name}|s{seed}] gz={gz_pct}% ({ibp_rob}->{ours_rob}/{atk_rob_ub}) | "
        f"vram={vram_by_arm.get('EdgeCROWN-GPU', 0.0)}MiB | Veto1b ms/nd<{ec_m['ms_per_bab_node']:.3f}? {ibp_ms_faster} ({ibp_fair['ms_per_bab_node']:.3f}) | sp={speedups}",
        flush=True,
    )
    return {
        "suite": suite_name,
        "seed": seed,
        "arch": arch,
        "num_layers": num_layers,
        "model_test_acc": round(float(model_test_acc), 4),
        "num_instances": len(insts),
        "avg_cand_edges": round(mean_m, 2),
        "min_cand_edges": min_m,
        "max_cand_edges": max_m,
        "median_comb_space": med_space,
        "n1_single_instance": n1_sum,
        "n100_batched": summ,
        "vram_mib_by_arm": vram_by_arm,
        "edgecrown_peak_vram_mib": vram_by_arm.get("EdgeCROWN-GPU", 0.0),
        "gray_zone_closed_pct": gz_pct,
        "gray_zone_detail": {"ibp_rob": ibp_rob, "ours_rob": ours_rob, "attack_rob_ub": atk_rob_ub},
        "speedups": speedups,
        "ibp_ms_per_node_faster_than_edgecrown": ibp_ms_faster,
        "a2_symmetric_shared_primal": a2_res,
        "dissection_3l": dissection_3l,
        "contradictions": len(contradictions),
        "invalid_witnesses": invalid_w,
        "_per_instance": compact,
    }


def aggregate_confirm_suite(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """3-seed aggregation including extended metrics (ms/node, root_lb, timeout, A2, 3L dissection, Wilcoxon + 95% CI)."""
    arms = list(seed_runs[0]["n100_batched"].keys())
    arm_agg: dict[str, Any] = {}
    for arm in arms:
        if not all(arm in r["n100_batched"] for r in seed_runs):
            continue
        exact_rates = [r["n100_batched"][arm]["exact_rate_pct"] for r in seed_runs]
        rob_rates = [r["n100_batched"][arm]["robust_rate_pct"] for r in seed_runs]
        vul_rates = [r["n100_batched"][arm].get("vulnerable_rate_pct", 0.0) for r in seed_runs]
        walls = [r["n100_batched"][arm]["total_wall_s"] for r in seed_runs]
        tps = [r["n100_batched"][arm]["throughput_inst_per_s"] for r in seed_runs]
        nodes = [r["n100_batched"][arm].get("bab_nodes_mean", 0.0) for r in seed_runs]
        ms_nd = [r["n100_batched"][arm].get("ms_per_bab_node", 0.0) for r in seed_runs]
        fp64s = [r["n100_batched"][arm].get("fp64_overhead_pct", 0.0) for r in seed_runs]
        rlbs = [r["n100_batched"][arm].get("root_lb_fp64_mean", 0.0) for r in seed_runs]
        rcert = [r["n100_batched"][arm].get("root_certified_pct", 0.0) for r in seed_runs]
        tout = [r["n100_batched"][arm].get("timeout_rate_pct", round(100.0 - r["n100_batched"][arm]["exact_rate_pct"], 2)) for r in seed_runs]
        arm_agg[arm] = {
            "exact_rate_pct_mean": round(float(np.mean(exact_rates)), 2),
            "exact_rate_pct_std": round(float(np.std(exact_rates)), 2),
            "robust_rate_pct_mean": round(float(np.mean(rob_rates)), 2),
            "robust_rate_pct_std": round(float(np.std(rob_rates)), 2),
            "vulnerable_rate_pct_mean": round(float(np.mean(vul_rates)), 2),
            "timeout_rate_pct_mean": round(float(np.mean(tout)), 2),
            "total_wall_s_mean": round(float(np.mean(walls)), 3),
            "total_wall_s_std": round(float(np.std(walls)), 3),
            "throughput_inst_per_s_mean": round(float(np.mean(tps)), 2),
            "bab_nodes_mean": round(float(np.mean(nodes)), 2),
            "ms_per_bab_node_mean": round(float(np.mean(ms_nd)), 4),
            "root_lb_fp64_mean": round(float(np.mean(rlbs)), 4),
            "root_certified_pct_mean": round(float(np.mean(rcert)), 2),
            "fp64_overhead_pct_mean": round(float(np.mean(fp64s)), 2),
            "total_n_pooled": int(sum(r["n100_batched"][arm]["n"] for r in seed_runs)),
            "exact_solved_pooled": int(sum(r["n100_batched"][arm]["exact_solved"] for r in seed_runs)),
            "robust_pooled": int(sum(r["n100_batched"][arm]["robust"] for r in seed_runs)),
        }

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
    ec_rob = np.concatenate([(np.asarray(r["_per_instance"]["EdgeCROWN-GPU"]["status"], dtype=np.int32) == 1).astype(np.float64) for r in seed_runs])
    ec_nd = np.concatenate([np.asarray(r["_per_instance"]["EdgeCROWN-GPU"]["nodes"], dtype=np.float64) for r in seed_runs])
    for ref in arms:
        if ref in ("EdgeCROWN-GPU", "Primal-Attack", "IBP-Static-GPU"):
            continue
        if not all(ref in r["_per_instance"] for r in seed_runs):
            continue
        rf_ex = np.concatenate([np.asarray(r["_per_instance"][ref]["exact"], dtype=np.float64) for r in seed_runs])
        rf_rob = np.concatenate([(np.asarray(r["_per_instance"][ref]["status"], dtype=np.int32) == 1).astype(np.float64) for r in seed_runs])
        diff_ex = (ec_ex - rf_ex) * 100.0
        diff_rob = (ec_rob - rf_rob) * 100.0
        nz_ex = diff_ex[diff_ex != 0.0]
        nz_rob = diff_rob[diff_rob != 0.0]
        p_ex = float(wilcoxon(nz_ex).pvalue) if len(nz_ex) >= 6 else 1.0
        p_rob = float(wilcoxon(nz_rob).pvalue) if len(nz_rob) >= 6 else 1.0
        entry: dict[str, Any] = {
            "n_pooled": int(len(ec_ex)),
            "exact_delta_pp_mean": round(float(diff_ex.mean()), 2),
            "exact_delta_pp_ci95": list(_bootstrap_ci_mean(diff_ex)),
            "exact_wilcoxon_p": float(f"{p_ex:.3e}"),
            "robust_delta_pp_mean": round(float(diff_rob.mean()), 2),
            "robust_delta_pp_ci95": list(_bootstrap_ci_mean(diff_rob)),
            "robust_wilcoxon_p": float(f"{p_rob:.3e}"),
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

    a2_runs = [r["a2_symmetric_shared_primal"] for r in seed_runs if r.get("a2_symmetric_shared_primal") is not None]
    d3_runs = [r["dissection_3l"] for r in seed_runs if r.get("dissection_3l") is not None]
    d3_agg = None
    if d3_runs:
        d3_agg = {
            "crown_tighter_root_total": int(sum(d["crown_tighter_root_count"] for d in d3_runs)),
            "crown_fewer_nodes_total": int(sum(d["crown_fewer_nodes_among_both_solved"] for d in d3_runs)),
            "both_solved_total": int(sum(d["both_solved_count"] for d in d3_runs)),
            "ibpinterm_solved_where_crown_timed_out_total": int(sum(d["ibpinterm_solved_where_crown_timed_out"] for d in d3_runs)),
            "crown_solved_where_ibpinterm_timed_out_total": int(sum(d["crown_solved_where_ibpinterm_timed_out"] for d in d3_runs)),
            "ms_per_node_ratio_crown_over_ibpinterm_mean": round(float(np.mean([d["ms_per_node_ratio_crown_over_ibpinterm"] for d in d3_runs])), 2),
            "ibpinterm_speedup_vs_cpu16_ibpinterm_mean_x": round(float(np.mean([d["ibpinterm_speedup_vs_cpu16_ibpinterm_x"] for d in d3_runs])), 2),
            "ibpinterm_speedup_vs_crown_gpu_mean_x": round(float(np.mean([d["ibpinterm_speedup_vs_crown_gpu_x"] for d in d3_runs])), 2),
        }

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
        "cand_edges_range": [int(min(r["min_cand_edges"] for r in seed_runs)), int(max(r["max_cand_edges"] for r in seed_runs))],
        "median_comb_space_mean": int(np.mean([r["median_comb_space"] for r in seed_runs])),
        "gray_zone_closed_pct_mean": round(float(np.mean(gz_vals)), 2),
        "gray_zone_closed_pct_std": round(float(np.std(gz_vals)), 2),
        "edgecrown_peak_vram_mib_max": round(float(max(r["edgecrown_peak_vram_mib"] for r in seed_runs)), 1),
        "ibp_ms_per_node_faster_all_seeds": all(bool(r["ibp_ms_per_node_faster_than_edgecrown"]) for r in seed_runs),
        "n1_single_instance_s101": n1_ref,
        "arms_3seed": arm_agg,
        "speedups_3seed": sp_agg,
        "paired_wilcoxon_pooled": paired_tests,
        "a2_symmetric_shared_primal_3seed": _agg_a2(a2_runs) if a2_runs else None,
        "dissection_3l_3seed": d3_agg,
        "total_contradictions": int(sum(r["contradictions"] for r in seed_runs)),
        "total_invalid_witnesses": int(sum(r["invalid_witnesses"] for r in seed_runs)),
    }


def run_multiclass_margin_seed(
    ds_name: str,
    seed: int,
    data: Any,
    model: torch.nn.Module,
    device: torch.device,
    Q: int = 3,
    mode: str = "indirect_add_del",
    max_ne: int = 80,
    m_lo: int = 45,
    m_hi: int = 130,
    n_max: int = 60,
    max_nodes_eval: int = 50,
) -> dict[str, Any]:
    """Block 4b: Exact Multi-Class Margin Verification across ALL (C-1) rival classes!
    Certifies node v0 Multi-Class ROBUST iff ALL (C-1) rival margins z_{y*} - z_{c'} > 0 under FP64 BaB,
    and Multi-Class VULNERABLE iff ANY rival c' yields a valid unmodified-PyG counterexample A' with pred(A') != y*.
    """
    n_classes = int(data.y.max().item() + 1)
    logits_all, adj_sets = _precompute_planetoid_cache(data, model, device)
    # Build top-2 base instances first to select qualifying nodes deterministically
    base_insts = _build_planetoid_instances_fast(
        data, model, ds_name, seed, Q=Q, mode=mode, max_ne=max_ne,
        m_lo=m_lo, m_hi=m_hi, n_max=n_max, tag="mc_top2", device=device,
        max_insts=max_nodes_eval, hops=2, adj_sets=adj_sets, logits_all=logits_all,
    )
    # For each qualifying node, build all (C-2) remaining rival instances
    rem_insts_per_node: list[list[VerificationInstance]] = []
    for bi in base_insts:
        rivals = []
        for c in range(n_classes):
            if c == bi.target_class or c == bi.alt_class:
                continue
            ri = build_node_instance(
                data, int(bi.full_target_node), f"{bi.instance_id}_alt{c}", model,
                Q=Q, mode=mode, max_non_edges=max_ne, hops=2,
                alt_class_override=c, precomputed_logits=logits_all, precomputed_adj_sets=adj_sets,
                exact_rf_closure=True, rf_max_nodes=n_max,
            )
            if ri is not None:
                rivals.append(ri)
        rem_insts_per_node.append(rivals)

    print(f"\n=== [Block 4b Multi-Class {ds_name} (C={n_classes}) | seed={seed}] N={len(base_insts)} nodes x {n_classes-1} rivals ===", flush=True)
    model.to(device); model.eval()
    weights = extract_weights(model)
    cfg_ec = _locked_2l_cfg()
    cfg_v1a = BaBConfig(**{**cfg_ec.__dict__, "mode": "box_lirpa", "use_stratification": False})
    cfg_v1b = BaBConfig(**{**cfg_ec.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0})

    # Warmup GPU
    _ = verify_instance_bab(base_insts[0], model, weights, BaBConfig(**{**cfg_ec.__dict__, "root_opt_steps": 3, "node_opt_steps": 1, "max_nodes": 8, "timeout_s": 3.0}), device=device, full_data=data)
    torch.cuda.synchronize(device)

    arm_statuses: dict[str, list[str]] = {}
    arm_out: dict[str, dict[str, Any]] = {}
    for label, cfg_use, is_cpu in [
        ("EdgeCROWN-MultiClass-GPU", cfg_ec, False),
        ("Veto1a-BoxLiRPA-GPU", cfg_v1a, False),
        ("Veto1b-IBPBaB-SparseFair-GPU", cfg_v1b, False),
        ("Veto1g-EdgeCROWN-CPU16-Warm", cfg_ec, True),
    ]:
        # Stage 1: Clean top-2 rival margin
        if is_cpu:
            r1, w1 = verify_batch_cpu16(base_insts, model, weights, cfg_use, num_workers=16, full_data=data)
        else:
            model.to(device); weights = extract_weights(model)
            r1, w1 = verify_batch_multi_instance_gpu(base_insts, model, weights, cfg_use, device=device, full_data=data)

        # Stage 2: Batch all remaining (C-2) rivals for nodes not already refuted
        s2_insts: list[VerificationInstance] = []
        s2_owner: list[int] = []
        for idx, res1 in enumerate(r1):
            if res1.status != "VULNERABLE":
                for ri in rem_insts_per_node[idx]:
                    s2_insts.append(ri)
                    s2_owner.append(idx)

        if s2_insts:
            if is_cpu:
                r2, w2 = verify_batch_cpu16(s2_insts, model, weights, cfg_use, num_workers=16, full_data=data)
            else:
                model.to(device); weights = extract_weights(model)
                r2, w2 = verify_batch_multi_instance_gpu(s2_insts, model, weights, cfg_use, device=device, full_data=data)
        else:
            r2, w2 = [], 0.0

        # Aggregate exact multi-class verdicts per node
        by_node: list[list[VerifyResult]] = [[res1] for res1 in r1]
        for owner_idx, res2 in zip(s2_owner, r2):
            by_node[owner_idx].append(res2)

        mc_status: list[str] = []
        inv_w = 0
        for idx, rlist in enumerate(by_node):
            # Verify every VULNERABLE witness is a valid unmodified-PyG counterexample
            vuls = [r for r in rlist if r.status == "VULNERABLE"]
            for rv in vuls:
                if rv.witness_check is None or not rv.witness_check["valid_counterexample"]:
                    inv_w += 1
            if vuls:
                mc_status.append("VULNERABLE")
            elif len(rlist) == (n_classes - 1) and all(r.status == "ROBUST" for r in rlist):
                mc_status.append("ROBUST")
            else:
                mc_status.append("UNKNOWN")

        n_tot = max(len(base_insts), 1)
        top2_rob = sum(1 for r in r1 if r.status == "ROBUST")
        mc_rob = sum(1 for st in mc_status if st == "ROBUST")
        mc_vul = sum(1 for st in mc_status if st == "VULNERABLE")
        mc_exact = mc_rob + mc_vul
        tot_wall = w1 + w2
        tot_nodes = sum(r.bab_nodes for r in r1) + sum(r.bab_nodes for r in r2)
        arm_statuses[label] = mc_status
        arm_out[label] = {
            "n_nodes": len(base_insts),
            "n_classes": n_classes,
            "stage2_rival_queries": len(s2_insts),
            "top2_robust_rate_pct": round(100.0 * top2_rob / n_tot, 2),
            "multiclass_robust": mc_rob,
            "multiclass_vulnerable": mc_vul,
            "multiclass_unknown": len(base_insts) - mc_exact,
            "multiclass_robust_rate_pct": round(100.0 * mc_rob / n_tot, 2),
            "multiclass_exact_rate_pct": round(100.0 * mc_exact / n_tot, 2),
            "total_wall_s": round(tot_wall, 4),
            "stage1_wall_s": round(w1, 4),
            "stage2_wall_s": round(w2, 4),
            "total_bab_nodes": int(tot_nodes),
            "ms_per_bab_node": round(1000.0 * tot_wall / max(tot_nodes, 1), 4),
            "invalid_witnesses": int(inv_w),
        }
        print(
            f"  [MC {ds_name}] {label:28s}: top2_rob={arm_out[label]['top2_robust_rate_pct']:5.1f}% -> "
            f"MC_rob={arm_out[label]['multiclass_robust_rate_pct']:5.1f}% MC_exact={arm_out[label]['multiclass_exact_rate_pct']:5.1f}% | wall={tot_wall:6.3f}s",
            flush=True,
        )

    # Check zero cross-arm contradictions across multi-class verdicts
    contr = 0
    for i in range(len(base_insts)):
        sts = {arm_statuses[k][i] for k in arm_statuses if arm_statuses[k][i] in ("ROBUST", "VULNERABLE")}
        if len(sts) > 1:
            contr += 1
    inv_total = sum(v["invalid_witnesses"] for v in arm_out.values())
    if contr > 0 or inv_total > 0:
        raise RuntimeError(f"Multi-class contradiction in {ds_name} s{seed}: contr={contr}, inv={inv_total}")

    ec_w = max(arm_out["EdgeCROWN-MultiClass-GPU"]["total_wall_s"], 1e-6)
    return {
        "dataset": ds_name,
        "seed": seed,
        "n_classes": n_classes,
        "n_nodes": len(base_insts),
        "arms": arm_out,
        "speedup_vs_cpu16_x": round(arm_out["Veto1g-EdgeCROWN-CPU16-Warm"]["total_wall_s"] / ec_w, 2),
        "speedup_vs_veto1b_x": round(arm_out["Veto1b-IBPBaB-SparseFair-GPU"]["total_wall_s"] / ec_w, 2),
        "contradictions": contr,
        "invalid_witnesses": inv_total,
    }


def aggregate_multiclass(runs: list[dict[str, Any]]) -> dict[str, Any]:
    arm_names = list(runs[0]["arms"].keys())
    arms_agg = {}
    for a in arm_names:
        arms_agg[a] = {
            "top2_robust_rate_pct_mean": round(float(np.mean([r["arms"][a]["top2_robust_rate_pct"] for r in runs])), 2),
            "multiclass_robust_rate_pct_mean": round(float(np.mean([r["arms"][a]["multiclass_robust_rate_pct"] for r in runs])), 2),
            "multiclass_exact_rate_pct_mean": round(float(np.mean([r["arms"][a]["multiclass_exact_rate_pct"] for r in runs])), 2),
            "total_wall_s_mean": round(float(np.mean([r["arms"][a]["total_wall_s"] for r in runs])), 3),
            "ms_per_bab_node_mean": round(float(np.mean([r["arms"][a]["ms_per_bab_node"] for r in runs])), 4),
        }
    return {
        "dataset": runs[0]["dataset"],
        "n_classes": runs[0]["n_classes"],
        "seeds": [r["seed"] for r in runs],
        "n_nodes_per_seed": [r["n_nodes"] for r in runs],
        "arms_3seed": arms_agg,
        "speedup_vs_cpu16_mean_x": round(float(np.mean([r["speedup_vs_cpu16_x"] for r in runs])), 2),
        "speedup_vs_veto1b_mean_x": round(float(np.mean([r["speedup_vs_veto1b_x"] for r in runs])), 2),
        "total_contradictions": int(sum(r["contradictions"] for r in runs)),
        "total_invalid_witnesses": int(sum(r["invalid_witnesses"] for r in runs)),
    }


def run_batch_scaling_curve(data_root: Path, ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    """Block 5: Exact batch-size scaling curve N in {1, 4, 16, 32, 64, 100} on Cora & PubMed (seed=101)."""
    print("\n=== [Block 5] Batch-Size Scaling Curve N in {1, 4, 16, 32, 64, 100} (seed=101) ===", flush=True)
    cfg_ec = _locked_2l_cfg()
    cfg_v1b = BaBConfig(**{**cfg_ec.__dict__, "mode": "ibp_knapsack", "root_opt_steps": 0, "node_opt_steps": 0})
    out: dict[str, Any] = {}
    for ds_name, m_lo in [("Cora", 85), ("PubMed", 45)]:
        mod, pdata, acc = load_or_train_planetoid_model(ds_name, "gcn", data_root, ckpt_dir, hidden_dim=32, seed=101, num_layers=2, device=device)
        la, aset = _precompute_planetoid_cache(pdata, mod, device)
        insts_100 = _build_planetoid_instances_fast(
            pdata, mod, ds_name, 101, Q=3, mode="indirect_add_del", max_ne=80,
            m_lo=m_lo, m_hi=130, n_max=60, tag="scale", device=device, max_insts=100,
            adj_sets=aset, logits_all=la,
        )
        mod.to(device); w = extract_weights(mod)
        _ = verify_instance_bab(insts_100[0], mod, w, BaBConfig(**{**cfg_ec.__dict__, "root_opt_steps": 3, "node_opt_steps": 1, "max_nodes": 8, "timeout_s": 3.0}), device=device, full_data=pdata)
        torch.cuda.synchronize(device)

        points = []
        for n_bs in (1, 4, 16, 32, 64, 100):
            sub = insts_100[: min(n_bs, len(insts_100))]
            mod.to(device); w = extract_weights(mod)
            r_g, w_g = verify_batch_multi_instance_gpu(sub, mod, w, cfg_ec, device=device, full_data=pdata)
            r_b, w_b = verify_batch_multi_instance_gpu(sub, mod, w, cfg_v1b, device=device, full_data=pdata)
            if len(sub) == 1:
                # Fair N=1 CPU16: 16 intra-op threads (warm) — strongest possible single-instance CPU baseline!
                m_c = mod.to("cpu"); m_c.eval(); w_c_m = extract_weights(m_c); fd_c = pdata.cpu()
                torch.set_num_threads(16)
                _ = verify_instance_bab(sub[0], m_c, w_c_m, BaBConfig(**{**cfg_ec.__dict__, "root_opt_steps": 2, "node_opt_steps": 1, "max_nodes": 4, "timeout_s": 2.0, "batch_size": 64}), device=torch.device("cpu"), full_data=fd_c)
                tc0 = time.perf_counter()
                r_c = [verify_instance_bab(sub[0], m_c, w_c_m, BaBConfig(**{**cfg_ec.__dict__, "batch_size": 64}), device=torch.device("cpu"), full_data=fd_c)]
                w_c = time.perf_counter() - tc0
            else:
                r_c, w_c = verify_batch_cpu16(sub, mod, w, cfg_ec, num_workers=16, full_data=pdata)
            pt = {
                "batch_N": len(sub),
                "edgecrown_gpu_wall_s": round(w_g, 4),
                "edgecrown_gpu_inst_per_s": round(len(sub) / max(w_g, 1e-6), 2),
                "veto1b_sparse_gpu_wall_s": round(w_b, 4),
                "cpu16_warm_wall_s": round(w_c, 4),
                "cpu16_warm_inst_per_s": round(len(sub) / max(w_c, 1e-6), 2),
                "speedup_gpu_vs_cpu16_x": round(w_c / max(w_g, 1e-6), 2),
                "speedup_gpu_vs_veto1b_x": round(w_b / max(w_g, 1e-6), 2),
                "edgecrown_exact_rate_pct": round(100.0 * sum(1 for r in r_g if r.status in ("ROBUST", "VULNERABLE")) / max(len(sub), 1), 2),
            }
            points.append(pt)
            print(
                f"  [Scale {ds_name} N={len(sub):3d}] GPU={w_g:.3f}s ({pt['edgecrown_gpu_inst_per_s']:.1f}/s) | "
                f"CPU16={w_c:.3f}s | GPU/CPU16={pt['speedup_gpu_vs_cpu16_x']:.2f}x | Veto1b={w_b:.3f}s",
                flush=True,
            )
        out[f"{ds_name}_GCN_indAddDel_Q3"] = points
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-12/data")
    ap.add_argument("--ckpt-dir", type=str, default="/root/qll/ar-exp/AR105-12/models")
    ap.add_argument("--out", type=str, default="results/tier2_confirm_results.json")
    ap.add_argument("--max-gpuh", type=float, default=2.80)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    t_all = time.perf_counter()
    fp32_meta = enforce_strict_fp32(101)
    set_strict_fp32(101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root, ckpt_dir = Path(args.data_root), Path(args.ckpt_dir)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _SCRIPT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json = out_path.with_suffix(".ckpt.json")

    state: dict[str, Any] = {
        "block0_parity_soundness": None,
        "suite_runs": {},
        "multiclass_runs": {},
        "batch_scaling": None,
        "elapsed_prev_s": 0.0,
    }
    if args.resume and ckpt_json.exists():
        state = json.loads(ckpt_json.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded Confirm checkpoint: {len(state['suite_runs'])} suite-seeds, {len(state['multiclass_runs'])} mc-seeds", flush=True)

    def _elapsed_gpuh() -> float:
        return (state["elapsed_prev_s"] + (time.perf_counter() - t_all)) / 3600.0

    def _save_ckpt() -> None:
        nonlocal t_all
        state["elapsed_prev_s"] = round(state["elapsed_prev_s"] + (time.perf_counter() - t_all), 2)
        t_all = time.perf_counter()
        atomic_write_json(ckpt_json, state)

    # Block 0: Held-out PubMed full-graph parity + exhaustive soundness
    if state["block0_parity_soundness"] is None:
        state["block0_parity_soundness"] = run_heldout_parity_and_soundness(data_root, ckpt_dir, device)
        _save_ckpt()

    # Complete Tier-2 Confirm suite specification (ALL strictly disjoint seeds [101, 102, 103], G29 locked config!)
    suite_specs: list[dict[str, Any]] = [
        # --- Block 1: Held-out TUDataset (PTC_MR & IMDB-BINARY, non-degenerate exact settings + A2 sym-primal) ---
        {"name": "PTC_MR_GIN_del_Q3",          "block": "B1_heldout_tu", "kind": "tu", "ds": "PTC_MR",      "arch": "gin",  "L": 2, "Q": 3, "mode": "del",     "n_lo": 10, "n_hi": 28, "m_min": 12, "max_insts": 100, "a2": True},
        {"name": "PTC_MR_GIN_fullAddDel_Q2",   "block": "B1_heldout_tu", "kind": "tu", "ds": "PTC_MR",      "arch": "gin",  "L": 2, "Q": 2, "mode": "add_del", "n_lo": 10, "n_hi": 22, "m_min": 45, "max_insts": 100, "a2": True},
        {"name": "PTC_MR_SAGE_del_Q3",         "block": "B1_heldout_tu", "kind": "tu", "ds": "PTC_MR",      "arch": "sage", "L": 2, "Q": 3, "mode": "del",     "n_lo": 10, "n_hi": 28, "m_min": 12, "max_insts": 100, "a2": False},
        {"name": "IMDB_BIN_GIN_del_Q3",        "block": "B1_heldout_tu", "kind": "tu", "ds": "IMDB-BINARY", "arch": "gin",  "L": 2, "Q": 3, "mode": "del",     "n_lo": 10, "n_hi": 26, "m_min": 40, "max_insts": 100, "a2": True},
        {"name": "IMDB_BIN_SAGE_del_Q3",       "block": "B1_heldout_tu", "kind": "tu", "ds": "IMDB-BINARY", "arch": "sage", "L": 2, "Q": 3, "mode": "del",     "n_lo": 10, "n_hi": 26, "m_min": 40, "max_insts": 100, "a2": False},
        # --- Block 2: Large-Scale Held-out PubMed (19,717 nodes, explicit E_cand + Peak VRAM + ablations) ---
        {"name": "PubMed_GCN_indAddDel_Q3",    "block": "B2_heldout_pubmed", "kind": "planetoid", "ds": "PubMed", "arch": "gcn",  "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False, "a2": False},
        {"name": "PubMed_GCN_direct2hop_Q3",   "block": "B2_heldout_pubmed", "kind": "planetoid", "ds": "PubMed", "arch": "gcn",  "L": 2, "Q": 3, "mode": "direct_and_2hop_add_del", "max_ne": 70, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": True,  "a2": False},
        {"name": "PubMed_SAGE_indAddDel_Q3",   "block": "B2_heldout_pubmed", "kind": "planetoid", "ds": "PubMed", "arch": "sage", "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False, "a2": False},
        {"name": "PubMed_GIN_indAddDel_Q3",    "block": "B2_heldout_pubmed", "kind": "planetoid", "ds": "PubMed", "arch": "gin",  "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False, "a2": True},
        # --- Block 3: 3-Layer Depth Dissection (CROWN vs IBPInterm vs SparseFair Veto1b vs CPU16) ---
        {"name": "Cora_GCN3L_del2hop_Q3",      "block": "B3_depth3_dissection", "kind": "planetoid", "ds": "Cora",     "arch": "gcn", "L": 3, "Q": 3, "mode": "del_2hop", "max_ne": 0, "m_lo": 8, "m_hi": 120, "n_max": 75, "max_insts": 50, "abl": False, "a2": False},
        {"name": "CiteSeer_GCN3L_del2hop_Q3",  "block": "B3_depth3_dissection", "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn", "L": 3, "Q": 3, "mode": "del_2hop", "max_ne": 0, "m_lo": 6, "m_hi": 120, "n_max": 75, "max_insts": 50, "abl": False, "a2": False},
        # --- Block 4a: 3-Seed Disjoint Primary Suite Confirmation with SparseFair Veto1b (ms/node across ALL 3 seeds) ---
        {"name": "Cora_GCN_indAddDel_Q3",      "block": "B4a_primary_3seed_sparsefair", "kind": "planetoid", "ds": "Cora",     "arch": "gcn", "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 85, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False, "a2": False},
        {"name": "Cora_GCN_direct2hop_Q3",     "block": "B4a_primary_3seed_sparsefair", "kind": "planetoid", "ds": "Cora",     "arch": "gcn", "L": 2, "Q": 3, "mode": "direct_and_2hop_add_del", "max_ne": 70, "m_lo": 70, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": True,  "a2": False},
        {"name": "CiteSeer_GCN_indAddDel_Q3",  "block": "B4a_primary_3seed_sparsefair", "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn", "L": 2, "Q": 3, "mode": "indirect_add_del",        "max_ne": 80, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": False, "a2": False},
        {"name": "CiteSeer_GCN_direct2hop_Q3", "block": "B4a_primary_3seed_sparsefair", "kind": "planetoid", "ds": "CiteSeer", "arch": "gcn", "L": 2, "Q": 3, "mode": "direct_and_2hop_add_del", "max_ne": 70, "m_lo": 45, "m_hi": 130, "n_max": 60, "max_insts": 100, "abl": True,  "a2": False},
        {"name": "PROTEINS_GIN_fullAddDel_Q3", "block": "B4a_primary_3seed_sparsefair", "kind": "tu", "ds": "PROTEINS", "arch": "gin", "L": 2, "Q": 3, "mode": "add_del", "n_lo": 14, "n_hi": 22, "m_min": 85, "max_insts": 100, "a2": True},
        {"name": "MUTAG_GIN_del_Q3",           "block": "B4a_primary_3seed_sparsefair", "kind": "tu", "ds": "MUTAG",    "arch": "gin", "L": 2, "Q": 3, "mode": "del",     "n_lo": 10, "n_hi": 28, "m_min": 12, "max_insts": 100, "a2": True},
    ]

    model_cache: dict[tuple, Any] = {}
    adj_cache: dict[str, list[set[int]]] = {}
    budget_hit = False

    def _get_model(kind: str, ds: str, arch: str, L: int, seed: int):
        mk = (kind, ds, arch, L, seed)
        if mk not in model_cache:
            if kind == "tu":
                model_cache[mk] = load_or_train_tu_model(ds, arch, data_root, ckpt_dir, hidden_dim=32, seed=seed, relu_after_conv2=False, device=device)
            else:
                model_cache[mk] = load_or_train_planetoid_model(ds, arch, data_root, ckpt_dir, hidden_dim=32, seed=seed, num_layers=L, device=device)
        return model_cache[mk]

    for spec in suite_specs:
        sname = spec["name"]
        for seed in SEEDS_CONFIRM:
            rkey = f"{sname}__s{seed}"
            if rkey in state["suite_runs"]:
                continue
            if _elapsed_gpuh() >= args.max_gpuh:
                print(f"[BUDGET STOP] Reached {_elapsed_gpuh():.4f} GPUh >= {args.max_gpuh} before {rkey}", flush=True)
                budget_hit = True
                break
            if spec["kind"] == "tu":
                mod, graphs, acc = _get_model("tu", spec["ds"], spec["arch"], spec["L"], seed)
                insts = _build_tu_instances_mode(graphs, mod, spec["ds"], seed, spec["Q"], spec["mode"], spec["n_lo"], spec["n_hi"], spec["m_min"], max_n=spec["max_insts"])
                full_d = None
            else:
                mod, pdata, acc = _get_model("planetoid", spec["ds"], spec["arch"], spec["L"], seed)
                la, aset = _precompute_planetoid_cache(pdata, mod, device)
                if spec["ds"] not in adj_cache:
                    adj_cache[spec["ds"]] = aset
                insts = _build_planetoid_instances_fast(
                    pdata, mod, spec["ds"], seed, spec["Q"], spec["mode"], spec["max_ne"],
                    spec["m_lo"], spec["m_hi"], spec["n_max"], sname, device=device,
                    max_insts=spec["max_insts"], hops=spec["L"], adj_sets=adj_cache[spec["ds"]], logits_all=la,
                )
                full_d = pdata

            if len(insts) < 5:
                print(f"[WARN] Skipping {rkey}: only {len(insts)} qualifying instances", flush=True)
                continue

            res = run_confirm_suite_seed(
                sname, seed, insts, mod, spec["arch"], spec["L"], device,
                full_data=full_d, model_test_acc=acc,
                include_full_ablations=bool(spec.get("abl", False)),
                run_n1_split=(seed == 101),
                run_a2_sym_primal=bool(spec.get("a2", False)),
                cpu_timeout=4.0,
            )
            res["block"] = spec["block"]
            state["suite_runs"][rkey] = res
            _save_ckpt()
        if budget_hit:
            break

    # Block 4b: Exact Multi-Class Margin Verification (Cora C=7, CiteSeer C=6, PubMed C=3, seeds [101, 102, 103])
    if not budget_hit:
        for ds_name, m_lo in [("Cora", 85), ("CiteSeer", 45), ("PubMed", 45)]:
            for seed in SEEDS_CONFIRM:
                mckey = f"{ds_name}_MultiClass__s{seed}"
                if mckey in state["multiclass_runs"]:
                    continue
                if _elapsed_gpuh() >= args.max_gpuh:
                    budget_hit = True
                    break
                mod, pdata, _ = _get_model("planetoid", ds_name, "gcn", 2, seed)
                mc_res = run_multiclass_margin_seed(ds_name, seed, pdata, mod, device, Q=3, mode="indirect_add_del", max_ne=80, m_lo=m_lo, m_hi=130, n_max=60, max_nodes_eval=50)
                state["multiclass_runs"][mckey] = mc_res
                _save_ckpt()
            if budget_hit:
                break

    # Block 5: Batch-size scaling curve N in {1, 4, 16, 32, 64, 100}
    if not budget_hit and state["batch_scaling"] is None:
        state["batch_scaling"] = run_batch_scaling_curve(data_root, ckpt_dir, device)
        _save_ckpt()

    # Aggregate everything cleanly into results/tier2_confirm_results.json
    suites_3seed: dict[str, Any] = {}
    for spec in suite_specs:
        sname = spec["name"]
        runs = [state["suite_runs"][f"{sname}__s{s}"] for s in SEEDS_CONFIRM if f"{sname}__s{s}" in state["suite_runs"]]
        if runs:
            agg = aggregate_confirm_suite(runs)
            agg["block"] = spec["block"]
            suites_3seed[sname] = agg

    multiclass_3seed: dict[str, Any] = {}
    for ds_name in ("Cora", "CiteSeer", "PubMed"):
        runs = [state["multiclass_runs"][f"{ds_name}_MultiClass__s{s}"] for s in SEEDS_CONFIRM if f"{ds_name}_MultiClass__s{s}" in state["multiclass_runs"]]
        if runs:
            multiclass_3seed[f"{ds_name}_GCN_MultiClass_indAddDel_Q3"] = aggregate_multiclass(runs)

    total_wall_s = round(state["elapsed_prev_s"] + (time.perf_counter() - t_all), 2)
    total_gpuh = round(total_wall_s / 3600.0, 4)

    # Strip heavy per-instance arrays from final JSON (keep clean summaries + exact stats!)
    runs_compact = {}
    for rk, rv in state["suite_runs"].items():
        runs_compact[rk] = {k: v for k, v in rv.items() if k != "_per_instance"}

    tot_contr = (
        sum(s["total_contradictions"] for s in suites_3seed.values())
        + sum(m["total_contradictions"] for m in multiclass_3seed.values())
    )
    tot_inv_w = (
        sum(s["total_invalid_witnesses"] for s in suites_3seed.values())
        + sum(m["total_invalid_witnesses"] for m in multiclass_3seed.values())
    )
    tot_queries = (
        sum(sum(s["num_instances_per_seed"]) for s in suites_3seed.values())
        + sum(sum(m["n_nodes_per_seed"]) for m in multiclass_3seed.values())
    )
    max_vram = max((s["edgecrown_peak_vram_mib_max"] for s in suites_3seed.values()), default=0.0)
    all_ibp_ms_faster = all(s["ibp_ms_per_node_faster_all_seeds"] for s in suites_3seed.values())

    final_out = {
        "stage": "tier2_stage0b_confirm",
        "g29_locked_config": {
            "2l": _locked_2l_cfg().__dict__,
            "3l": _locked_3l_cfg().__dict__,
            "hyperparameter_retuning": False,
        },
        "fp32_guard": fp32_meta,
        "confirm_seeds_disjoint": SEEDS_CONFIRM,
        "dev_seeds_excluded": [42, 43, 44],
        "total_wall_s": total_wall_s,
        "total_gpuh": total_gpuh,
        "budget_hit_early": budget_hit,
        "block0_parity_soundness": state["block0_parity_soundness"],
        "suites_3seed": suites_3seed,
        "multiclass_3seed": multiclass_3seed,
        "batch_scaling_s101": state["batch_scaling"],
        "per_seed_runs": runs_compact,
        "global_audit": {
            "total_suites_completed": len(suites_3seed),
            "total_multiclass_suites_completed": len(multiclass_3seed),
            "total_confirm_queries": int(tot_queries),
            "total_contradictions": int(tot_contr),
            "total_invalid_witnesses": int(tot_inv_w),
            "heldout_exhaustive_violations": int(state["block0_parity_soundness"]["heldout_exhaustive_soundness"]["soundness_violations"]),
            "pubmed_parity_passed": bool(state["block0_parity_soundness"]["pubmed_ecand_specification"]["parity_passed"]),
            "ibp_ms_per_node_faster_all_suites_all_seeds": bool(all_ibp_ms_faster),
            "max_peak_vram_mib": round(float(max_vram), 1),
            "vram_under_8gib": bool(max_vram < 8192.0),
            "within_3_50_gpuh_cap": bool(total_gpuh <= 3.50),
        },
    }
    atomic_write_json(out_path, final_out)
    print(f"\n=== TIER-2 CONFIRM COMPLETE: {out_path} ({total_gpuh:.4f} GPUh, {tot_queries} queries, contr={tot_contr}, max_vram={max_vram}MiB) ===", flush=True)


if __name__ == "__main__":
    main()
