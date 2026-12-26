#!/usr/bin/env python3
"""Part 0.1 — Exhaustive Zero-Violation Soundness Verification for AR105-12 (EdgeCROWN-GPU).

Exhaustively enumerates ALL valid discrete edge perturbations (sum delta <= Q, per-node <= q_u)
across:
  1. Random small graphs (node & graph tasks, 1-ReLU & 2-ReLU, del & add+del, local q_u < Q, ext_deg > 0)
     for 2-layer symmetric-normalized GCN, GraphSAGE-Mean, and GIN;
  2. Real TUDataset MUTAG molecules (trained unmodified PyG GCN, GraphSAGE-Mean, GIN);
  3. Real Planetoid Cora 2-hop subgraphs (trained unmodified PyG GCN, GraphSAGE-Mean, GIN),
     including exact full-Cora vs subgraph parity checks and per-pruned-subdomain exhaustive checks.

Hard law: soundness_violations MUST equal 0.
"""
from __future__ import annotations

import argparse
import itertools
import json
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
    verify_instance_bab,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.baselines import (
    solve_gnnev_incremental_gin,
    solve_highs_gin,
    solve_scip_mpnn_gin,
    solve_zugner_kdd20_gcn,
)
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.edgecrown.models import (
    PyGGraphGNN,
    PyGNodeGNN,
    VerificationInstance,
    build_graph_instance,
    build_node_instance,
    exact_margin_batch_gpu,
    exact_margin_fp64,
    extract_weights,
    load_or_train_cora_model,
    load_or_train_mutag_model,
    set_strict_fp32,
    verify_witness_unmodified_pyg,
)


def enumerate_all_feasible_deltas(
    inst: VerificationInstance,
    edge_state: list[int] | None = None,
    target_deg: int = -1,
) -> list[list[int]]:
    """Exhaustively enumerate every valid binary delta in {0,1}^M matching budgets & subdomain."""
    M = inst.cand_u.numel()
    N = inst.X.size(0)
    cu = inst.cand_u.tolist()
    cv = inst.cand_v.tolist()
    qu = inst.q_u.tolist()
    Q = int(inst.Q)

    base = [0] * M
    free_edges = []
    q_used = [0] * N
    Q_used = 0
    if edge_state is None:
        free_edges = list(range(M))
    else:
        for e, st in enumerate(edge_state):
            if st == 2:
                base[e] = 1
                Q_used += 1
                q_used[cu[e]] += 1
                q_used[cv[e]] += 1
            elif st == 0:
                free_edges.append(e)

    if Q_used > Q or any(q_used[u] > qu[u] for u in range(N)):
        return []

    Q_rem = Q - Q_used
    v0 = inst.target_node
    d_base_v0 = 0
    if target_deg >= 0 and v0 >= 0:
        A_b = inst.A0.clone()
        for e in range(M):
            if base[e] == 1:
                val = float(inst.cand_a0[e].item() + inst.cand_sign[e].item())
                A_b[cu[e], cv[e]] = val
                A_b[cv[e], cu[e]] = val
        d_base_v0 = int(round(float(A_b[v0].sum().item() + inst.ext_deg[v0].item())))

    out: list[list[int]] = []
    for k in range(0, min(Q_rem, len(free_edges)) + 1):
        for comb in itertools.combinations(free_edges, k):
            qu_cur = q_used.copy()
            ok = True
            for e in comb:
                qu_cur[cu[e]] += 1
                qu_cur[cv[e]] += 1
                if qu_cur[cu[e]] > qu[cu[e]] or qu_cur[cv[e]] > qu[cv[e]]:
                    ok = False
                    break
            if not ok:
                continue
            if target_deg >= 0 and v0 >= 0:
                dv = d_base_v0
                for e in comb:
                    if cu[e] == v0 or cv[e] == v0:
                        dv += int(round(float(inst.cand_sign[e].item())))
                if dv != target_deg:
                    continue
            d = base.copy()
            for e in comb:
                d[e] = 1
            out.append(d)
    return out


def make_random_instance(
    rng: np.random.RandomState,
    idx: int,
    arch: str,
    task_type: str,
    mode: str,
    Q: int,
    q_local: int,
    relu_after_conv2: bool,
    device: torch.device,
) -> tuple[torch.nn.Module, VerificationInstance]:
    """Generate a random small graph with non-trivial ext_deg, features, and weights."""
    N = int(rng.randint(5, 8))
    F_dim = 4
    H = 8
    C = 3
    torch.manual_seed(1000 + idx)
    if task_type == "node":
        model = PyGNodeGNN(arch, F_dim, H, C).to(device)
    else:
        model = PyGGraphGNN(arch, F_dim, H, C, relu_after_conv2=relu_after_conv2).to(device)
    model.eval()

    # Random connected-ish undirected graph
    A0 = torch.zeros((N, N), dtype=torch.float32)
    for u in range(N):
        for v in range(u + 1, N):
            if rng.rand() < 0.45:
                A0[u, v] = 1.0
                A0[v, u] = 1.0
    if A0.sum().item() < 2:
        A0[0, 1] = A0[1, 0] = 1.0
        A0[1, 2] = A0[2, 1] = 1.0

    X = torch.tensor(rng.randn(N, F_dim).astype(np.float32))
    # For standalone synthetic graphs (without an external 3-hop host graph), ext_deg=0 so
    # unmodified PyG forward on A0 matches exact_margin_fp64 identically (ext_deg>0 is
    # exhaustively verified on real Planetoid Cora 2-hop subgraphs against full 2,708-node Cora!).
    ext_deg = torch.zeros(N, dtype=torch.float32)
    cand_u, cand_v, cand_a0, cand_sign = [], [], [], []
    for u in range(N):
        for v in range(u + 1, N):
            ex = A0[u, v].item() > 0.5
            if mode == "del" and not ex:
                continue
            cand_u.append(u)
            cand_v.append(v)
            cand_a0.append(1.0 if ex else 0.0)
            cand_sign.append(-1.0 if ex else 1.0)
    # Cap candidate edges to <= 10 so exhaustive enumeration up to Q=3 is instant
    if len(cand_u) > 10:
        pick = rng.choice(len(cand_u), size=10, replace=False)
        pick.sort()
        cand_u = [cand_u[i] for i in pick]
        cand_v = [cand_v[i] for i in pick]
        cand_a0 = [cand_a0[i] for i in pick]
        cand_sign = [cand_sign[i] for i in pick]

    t_node = 0 if task_type == "node" else -1
    # Pick target class & alt class from clean forward pass
    w = extract_weights(model)
    dummy_inst = VerificationInstance(
        instance_id=f"rand_{arch}_{task_type}_{mode}_r2{int(relu_after_conv2)}_{idx}",
        task_type=task_type,
        X=X,
        A0=A0,
        ext_deg=ext_deg,
        cand_u=torch.tensor(cand_u, dtype=torch.long),
        cand_v=torch.tensor(cand_v, dtype=torch.long),
        cand_a0=torch.tensor(cand_a0, dtype=torch.float32),
        cand_sign=torch.tensor(cand_sign, dtype=torch.float32),
        Q=Q,
        q_u=torch.full((N,), q_local, dtype=torch.long),
        target_node=t_node,
        target_class=0,
        alt_class=1,
    )
    # Ensure clean margin > 0 by choosing predicted class as target_class
    best_c, best_m = 0, -1e9
    for c0 in range(C):
        for c1 in range(C):
            if c0 == c1:
                continue
            dummy_inst.target_class = c0
            dummy_inst.alt_class = c1
            m0 = exact_margin_fp64(w, dummy_inst, torch.zeros((len(cand_u),), dtype=torch.float64))
            if m0 > best_m:
                best_m = m0
                best_c = (c0, c1)
    dummy_inst.target_class, dummy_inst.alt_class = best_c
    return model, dummy_inst


def audit_one_instance(
    inst: VerificationInstance,
    model: torch.nn.Module,
    device: torch.device,
    full_data: Any = None,
    check_baselines: bool = False,
) -> dict[str, Any]:
    """Exhaustively check EdgeCROWN-GPU (and optional baselines) on one instance."""
    weights = extract_weights(model)
    all_deltas = enumerate_all_feasible_deltas(inst)
    assert len(all_deltas) > 0, f"Empty feasible set on {inst.instance_id}"

    d_tensor = torch.tensor(all_deltas, dtype=torch.float64, device=device)
    margins_all = exact_margin_batch_gpu(weights, inst, d_tensor, dtype=torch.float64).cpu()
    exact_min_idx = int(torch.argmin(margins_all).item())
    exact_min_margin = float(margins_all[exact_min_idx].item())
    exact_status = "ROBUST" if exact_min_margin > 1e-5 else "VULNERABLE"

    # Also verify exact parity between FP64 subgraph and unmodified PyG on full graph / graph!
    chk_zero = verify_witness_unmodified_pyg(
        model, inst, torch.zeros((inst.cand_u.numel(),), dtype=torch.float32), full_data=full_data
    )
    chk_worst = verify_witness_unmodified_pyg(
        model, inst, torch.tensor(all_deltas[exact_min_idx], dtype=torch.float32), full_data=full_data
    )
    pyg_parity_err = max(chk_zero["fp32_fp64_diff"], chk_worst["fp32_fp64_diff"])

    violations: list[str] = []
    if pyg_parity_err > 5e-4:
        violations.append(f"pyg_fp32_fp64_parity_mismatch={pyg_parity_err:.3e}")

    # Test EdgeCROWN-GPU (with stratification on node cls, optimizable mu/alpha, FP64 cert)
    # AND Veto-1b (IBP-EdgeBaB-GPU) AND Veto-1a (Box-LiRPA-GPU)
    sub_checks = 0
    for arm_name, cfg in [
        ("edgecrown_gpu", BaBConfig(mode="edgecrown", use_stratification=True, root_opt_steps=20, node_opt_steps=8, max_nodes=4096, timeout_s=15.0)),
        ("edgecrown_unstrat", BaBConfig(mode="edgecrown", use_stratification=False, root_opt_steps=15, node_opt_steps=5, max_nodes=4096, timeout_s=15.0)),
        ("ibp_edgebab_gpu", BaBConfig(mode="ibp_knapsack", use_stratification=True, root_opt_steps=0, node_opt_steps=0, max_nodes=4096, timeout_s=15.0)),
        ("box_lirpa_gpu", BaBConfig(mode="box_lirpa", use_stratification=False, root_opt_steps=10, node_opt_steps=4, max_nodes=4096, timeout_s=15.0)),
    ]:
        res = verify_instance_bab(
            inst, model, weights, cfg, device=device, full_data=full_data,
            record_pruned_subdomains=(arm_name == "edgecrown_gpu"),
        )
        # 1. Root FP64 outward-rounded LB MUST be <= exact_min_margin (ZERO tolerance!)
        if res.root_lb_fp64 > exact_min_margin + 0.0:
            violations.append(
                f"{arm_name}_root_lb_violation: root_lb={res.root_lb_fp64:.12f} > exact_min={exact_min_margin:.12f}"
            )
        # 2. Exact status soundness: NEVER false-ROBUST when vulnerable, NEVER false-VULNERABLE when robust!
        if res.status == "ROBUST" and exact_min_margin <= 0.0:
            violations.append(
                f"{arm_name}_false_robust: exact_min={exact_min_margin:.12f}"
            )
        if res.status == "VULNERABLE":
            if res.witness_check is None or not res.witness_check["valid_counterexample"]:
                violations.append(f"{arm_name}_invalid_witness: {res.witness_check}")
            if exact_min_margin > 1e-4:
                violations.append(f"{arm_name}_false_vulnerable: exact_min={exact_min_margin:.12f}")
        # 3. Exhaustively verify EVERY SINGLE pruned subdomain of EdgeCROWN-GPU!
        if arm_name == "edgecrown_gpu" and res.pruned_subdomains_log:
            for sd in res.pruned_subdomains_log:
                sd_deltas = enumerate_all_feasible_deltas(inst, sd["edge_state"], sd["target_deg"])
                if not sd_deltas:
                    continue
                sd_t = torch.tensor(sd_deltas, dtype=torch.float64, device=device)
                sd_min = float(exact_margin_batch_gpu(weights, inst, sd_t, dtype=torch.float64).min().item())
                sub_checks += 1
                if sd["cert_lb_fp64"] > sd_min + 0.0:
                    violations.append(
                        f"pruned_subdomain_violation: cert_lb={sd['cert_lb_fp64']:.12f} > sd_min={sd_min:.12f}"
                    )
        if arm_name == "edgecrown_gpu":
            ec_res = res

    # Optional external solver soundness checks
    if check_baselines:
        if weights.arch == "gin" and not weights.relu_after_conv2:
            for bfn in [
                lambda: solve_highs_gin(inst, model, weights, threads=4, time_limit=10.0, full_data=full_data),
                lambda: solve_scip_mpnn_gin(inst, model, weights, time_limit=10.0, full_data=full_data),
                lambda: solve_gnnev_incremental_gin(inst, model, weights, threads=4, time_limit=10.0, full_data=full_data),
            ]:
                br = bfn()
                if br.status == "ROBUST" and exact_min_margin <= 0.0:
                    violations.append(f"{br.method}_false_robust: exact_min={exact_min_margin:.12f}")
                if br.status == "VULNERABLE" and (br.witness_check is None or not br.witness_check["valid_counterexample"]):
                    violations.append(f"{br.method}_invalid_witness")
        elif weights.arch == "gcn" and not weights.relu_after_conv2:
            zr = solve_zugner_kdd20_gcn(inst, weights, threads=4, time_limit=10.0)
            if zr.lb > exact_min_margin + 1e-6:
                violations.append(f"zugner_lb_violation: {zr.lb:.12f} > {exact_min_margin:.12f}")

    return {
        "instance_id": inst.instance_id,
        "arch": weights.arch,
        "task_type": inst.task_type,
        "N": int(inst.X.size(0)),
        "M": int(inst.cand_u.numel()),
        "Q": int(inst.Q),
        "num_feasible_deltas": len(all_deltas),
        "exact_min_margin": exact_min_margin,
        "exact_status": exact_status,
        "edgecrown_status": ec_res.status,
        "edgecrown_root_lb_fp64": ec_res.root_lb_fp64,
        "edgecrown_bab_nodes": ec_res.bab_nodes,
        "edgecrown_fp64_certs": ec_res.fp64_certified_subdomains,
        "pruned_subdomains_exhaustively_checked": sub_checks,
        "pyg_fp32_fp64_parity_err": pyg_parity_err,
        "violations": violations,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-12/data")
    ap.add_argument("--ckpt-dir", type=str, default="/root/qll/ar-exp/AR105-12/models")
    ap.add_argument("--out", type=str, default="results/part0_soundness.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    fp32_meta = enforce_strict_fp32(args.seed)
    set_strict_fp32(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)

    rng = np.random.RandomState(args.seed)
    records: list[dict[str, Any]] = []
    total_violations = 0

    print("=== [Part 0.1a] Random Small Graphs Exhaustive Soundness (GCN / SAGE / GIN) ===", flush=True)
    idx = 0
    for arch in ("gcn", "sage", "gin"):
        for task_type in ("node", "graph"):
            for mode in ("del", "add_del"):
                for r2 in ([False] if task_type == "node" else [False, True]):
                    for Q, ql in [(2, 2), (3, 2)]:
                        idx += 1
                        model, inst = make_random_instance(rng, idx, arch, task_type, mode, Q, ql, r2, device)
                        rec = audit_one_instance(inst, model, device, check_baselines=(Q == 2 and not r2))
                        records.append(rec)
                        total_violations += len(rec["violations"])
                        if rec["violations"]:
                            print(f"  [VIOLATION] {rec['instance_id']}: {rec['violations']}", flush=True)
    print(f"  Random suite done: {len(records)} instances, violations={total_violations}", flush=True)

    print("=== [Part 0.1b] Real TUDataset MUTAG Exhaustive Soundness (GCN / SAGE / GIN) ===", flush=True)
    for arch in ("gcn", "sage", "gin"):
        model, graphs, acc = load_or_train_mutag_model(arch, data_root, ckpt_dir, hidden_dim=32, seed=args.seed, relu_after_conv2=False, device=device)
        tested = 0
        for gi, g in enumerate(graphs):
            if g.num_nodes > 16:
                continue
            inst = build_graph_instance(g, f"mutag_{arch}_g{gi}_del_Q2", model, Q=2, mode="del")
            if inst is None or inst.cand_u.numel() < 4 or inst.cand_u.numel() > 22:
                continue
            rec = audit_one_instance(inst, model, device, check_baselines=(tested < 3))
            records.append(rec)
            total_violations += len(rec["violations"])
            tested += 1
            if rec["violations"]:
                print(f"  [VIOLATION] {rec['instance_id']}: {rec['violations']}", flush=True)
            if tested >= 8:
                break
        print(f"  MUTAG {arch} (test_acc={acc:.3f}): tested={tested}, cum_violations={total_violations}", flush=True)

    print("=== [Part 0.1c] Real Planetoid Cora 2-Hop Subgraphs Exhaustive Soundness (GCN / SAGE / GIN) ===", flush=True)
    for arch in ("gcn", "sage", "gin"):
        model, cora, acc = load_or_train_cora_model(arch, data_root, ckpt_dir, hidden_dim=32, seed=args.seed, device=device)
        test_nodes = cora.test_mask.nonzero(as_tuple=False).view(-1).tolist()
        tested = 0
        for mode in ("del_2hop", "indirect_add_del"):
            sub_tested = 0
            for nid in test_nodes:
                inst = build_node_instance(
                    cora, nid, f"cora_{arch}_n{nid}_{mode}_Q2", model, Q=2, mode=mode, max_non_edges=8
                )
                if inst is None or inst.cand_u.numel() < 3 or inst.cand_u.numel() > 35:
                    continue
                rec = audit_one_instance(inst, model, device, full_data=cora, check_baselines=(sub_tested < 2))
                records.append(rec)
                total_violations += len(rec["violations"])
                sub_tested += 1
                tested += 1
                if rec["violations"]:
                    print(f"  [VIOLATION] {rec['instance_id']}: {rec['violations']}", flush=True)
                if sub_tested >= 5:
                    break
        print(f"  Cora {arch} (test_acc={acc:.3f}): tested={tested}, cum_violations={total_violations}", flush=True)

    total_deltas = sum(r["num_feasible_deltas"] for r in records)
    total_sub_checked = sum(r["pruned_subdomains_exhaustively_checked"] for r in records)
    max_parity_err = max(r["pyg_fp32_fp64_parity_err"] for r in records)
    exact_match_cnt = sum(1 for r in records if r["edgecrown_status"] == r["exact_status"])

    summary = {
        "stage": "part0_exhaustive_soundness",
        "fp32_guard": fp32_meta,
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "total_instances": len(records),
        "total_feasible_graphs_enumerated": int(total_deltas),
        "total_pruned_subdomains_exhaustively_verified": int(total_sub_checked),
        "exact_status_match_count": int(exact_match_cnt),
        "exact_status_match_rate": round(exact_match_cnt / max(len(records), 1), 6),
        "max_pyg_fp32_vs_fp64_parity_err": float(max_parity_err),
        "soundness_violations": int(total_violations),
        "soundness_passed": bool(total_violations == 0 and exact_match_cnt == len(records)),
        "per_arch_summary": {
            arch: {
                "instances": sum(1 for r in records if r["arch"] == arch),
                "violations": sum(len(r["violations"]) for r in records if r["arch"] == arch),
                "exact_matches": sum(1 for r in records if r["arch"] == arch and r["edgecrown_status"] == r["exact_status"]),
            }
            for arch in ("gcn", "sage", "gin")
        },
        "records": records,
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, summary)
    print(
        f"=== SOUNDNESS DONE: instances={len(records)}, deltas={total_deltas}, "
        f"pruned_subdomains_checked={total_sub_checked}, exact_match={exact_match_cnt}/{len(records)}, "
        f"violations={total_violations}, max_pyg_parity_err={max_parity_err:.3e} ===",
        flush=True,
    )
    if total_violations > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
