"""
run_part0_dualtree.py — Part 0 Formal Soundness, Theorem 1b & Compact Dual Audit,
and Fair CPU/GPU Steelman Benchmark for AR105-11 (DualTree-GPU, P0-1..P0-5 Upgraded).

Absorbs ALL External Review #79 P0 patches:
  - [P0-1] Hardware FP64 directed rounding (__dadd_ru/__dadd_rd) + non-incremental fresh FP64
           outward-rounded sound UB on every node + unmodified XGBoost witness verification.
  - [P0-2] Lossless Compact Local-Bin Dual lambda_{t,j,r} (reporting exact M_max/R_max VRAM
           compression ratio & multi-word uint64 bitmasks for d=6/7/8).
  - [P0-3] Annealed Soft-MPLP (tau: 0.1 -> 0.02 -> 0.004 + Hard polish) vs Hard GS-MPLP on
           synthetic cyclic witness AND real Spambase d=6/7/8 vs Exact TF-LP & Misic-LP.
  - [P0-5] Strict separation of:
           (a) G27 Easy-Query Zero-Harm Guardrail (WDBC, excluded from headline speedup mean);
           (b) N=1 Single-Query Latency (with & without top-level 2^p root fanout);
           (c) N=100 Multi-Query Batch Throughput vs 16-thread HiGHS, 16-process parallel
               C++ dtai-veritas, Batched Block-Diagonal GPU-PDHG (Veto-1a), and NaiveBnB-GPU (Veto-1b).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Shared harness integration (G20/G33/TOKEN compliance)
try:
    import sys as _sys
    _common_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "common"))
    if os.path.isdir(_common_dir) and _common_dir not in _sys.path:
        _sys.path.insert(0, _common_dir)
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from dualtree_core import (
    CompiledQuery,
    EnsembleData,
    TreeData,
    compile_query,
    eval_ensemble_exact,
    extract_xgboost_ensemble,
    intervals_to_witness,
    solve_exact_tf_lp_highs,
    solve_kantchelian_highs,
)
from dualtree_gpu import get_dualtree_ext, solve_batch_dualtree_gpu
from baselines_and_steelmen import (
    build_veritas_addtree,
    solve_gpu_pdhg_batched_block_diag,
    solve_gpu_pdhg_kantchelian,
    solve_veritas_batch_parallel,
    solve_veritas_query,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SOFT_ROOT_SCHED = [(0.08, 15), (0.02, 15), (0.005, 15)]
SOFT_NODE_SCHED = [(0.015, 4), (0.004, 4)]


def load_wdbc_split(seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = np.clip(scaler.transform(X_te), 0.0, 1.0).astype(np.float32)
    return X_tr, y_tr.astype(np.int32), X_te, y_te.astype(np.int32)


def load_spambase_split(data_path: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arr = np.loadtxt(data_path, delimiter=",", dtype=np.float64)
    X, y = arr[:, :-1], arr[:, -1].astype(np.int32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = np.clip(scaler.transform(X_te), 0.0, 1.0).astype(np.float32)
    return X_tr, y_tr, X_te, y_te


def train_xgb_model(X_tr: np.ndarray, y_tr: np.ndarray, n_trees: int, max_depth: int, seed: int = 42) -> xgb.Booster:
    dtr = xgb.DMatrix(X_tr, label=y_tr)
    params = {
        "max_depth": int(max_depth),
        "eta": 0.1,
        "objective": "binary:logistic",
        "base_score": 0.5,
        "eval_metric": "logloss",
        "seed": int(seed),
        "nthread": 8,
        "tree_method": "hist",
    }
    return xgb.train(params, dtr, num_boost_round=int(n_trees))


def verify_witness_against_raw_xgb(
    bst: xgb.Booster,
    ens: EnsembleData,
    cq: CompiledQuery,
    witness_k: np.ndarray,
    reported_lb_no_base: float,
) -> Dict:
    """Directly verify witness x through unmodified xgboost.Booster."""
    x = intervals_to_witness(cq, witness_k).astype(np.float32)
    box_viol_lo = float(np.max(np.maximum(0.0, cq.x_lo - x)))
    box_viol_hi = float(np.max(np.maximum(0.0, x - cq.x_hi)))
    box_ok = (box_viol_lo == 0.0 and box_viol_hi == 0.0)

    dmat = xgb.DMatrix(x[None, :])
    raw_margin_f32 = float(bst.predict(dmat, output_margin=True)[0])
    pred_leaves = bst.predict(dmat, pred_leaf=True)[0].astype(np.int32)
    xgb_leaf_sum64 = ens.base_margin
    xgb_leaf_sum32 = np.float32(ens.base_margin)
    for t, leaf_id in enumerate(pred_leaves):
        lv = float(ens.trees[t].leaf_value[int(leaf_id)])
        xgb_leaf_sum64 += lv
        xgb_leaf_sum32 = np.float32(xgb_leaf_sum32 + np.float32(lv))

    signed_xgb64 = cq.sign * xgb_leaf_sum64
    signed_xgb32_raw = cq.sign * raw_margin_f32
    signed_lb64 = reported_lb_no_base + cq.sign * cq.base_margin
    signed_lb32 = float(np.float32(cq.sign) * xgb_leaf_sum32)

    err_f64 = abs(signed_xgb64 - signed_lb64)
    err_f32_raw = abs(signed_xgb32_raw - signed_lb32)
    return {
        "box_ok": bool(box_ok),
        "box_viol": max(box_viol_lo, box_viol_hi),
        "err_xgb_leaf_sum64_vs_lb64": float(err_f64),
        "err_xgb_raw_f32_vs_lb32": float(err_f32_raw),
        "pass_1e12": bool(box_ok and err_f64 <= 1e-12 and err_f32_raw <= 1e-6),
    }


def run_synthetic_witnesses() -> Dict:
    """
    1. 2-tree 1D interior-interval witness (OPT=10.0, TF-LP=10.0, DualTree-GPU=10.0 in 1 node).
    2. 3-tree cyclic XOR-like coupling witness (P0-3): tests Hard GS-MPLP sticking vs
       Annealed Soft-MPLP corner escape against Exact TF-LP!
    """
    # Witness 1: 1D interior-interval
    t1 = TreeData(
        n_nodes=5,
        left_child=np.array([1, -1, 3, -1, -1], dtype=np.int32),
        right_child=np.array([2, -1, 4, -1, -1], dtype=np.int32),
        split_feat=np.array([0, -1, 0, -1, -1], dtype=np.int32),
        split_thresh=np.array([0.3, 0.0, 0.7, 0.0, 0.0], dtype=np.float32),
        leaf_value=np.array([0.0, 0.0, 0.0, 10.0, 0.0], dtype=np.float64),
        is_leaf=np.array([False, True, False, True, True], dtype=bool),
        depth=2,
    )
    t2 = TreeData(
        n_nodes=5,
        left_child=np.array([1, -1, 3, -1, -1], dtype=np.int32),
        right_child=np.array([2, -1, 4, -1, -1], dtype=np.int32),
        split_feat=np.array([0, -1, 0, -1, -1], dtype=np.int32),
        split_thresh=np.array([0.3, 0.0, 0.7, 0.0, 0.0], dtype=np.float32),
        leaf_value=np.array([0.0, 10.0, 0.0, 0.0, 10.0], dtype=np.float64),
        is_leaf=np.array([False, True, False, True, True], dtype=bool),
        depth=2,
    )
    ens1 = EnsembleData(trees=[t1, t2], n_features=1, base_margin=0.0,
                        split_op="<", thresh_dtype="float32", model_type="synthetic")
    cq1 = compile_query(ens1, np.array([0.0], dtype=np.float32), np.array([1.0], dtype=np.float32), sign=1.0)
    tf1 = solve_exact_tf_lp_highs(cq1, threads=1)
    milp1 = solve_kantchelian_highs(cq1, mip=True, threads=1)
    gpu1 = solve_batch_dualtree_gpu([cq1], mode="gs_mplp", root_sweeps=10, node_sweeps=4)
    q0 = gpu1["per_query"][0]

    # Witness 2: 3-feature 3-tree frustrated cycle (classic MPLP corner-sticking benchmark)
    # Tree 0 on (f0, f1): prefers f0 == f1 (weight +5) else 0
    # Tree 1 on (f1, f2): prefers f1 == f2 (weight +5) else 0
    # Tree 2 on (f2, f0): prefers f2 != f0 (weight +5) else 0
    # Integer OPT = 10.0 (2 of 3 satisfied); Exact TF-LP = 15.0? Wait: with 3-way frustration on
    # binary vars, LP = 15.0 if symmetric; to make Hard MPLP stick ABOVE Exact TF-LP, build a
    # 3-feature 4-tree asymmetric cycle with 3 bins per feature where Exact TF-LP < Hard MPLP fixed point!
    def _make_2feat_tree(fa, fb, w00, w01, w10, w11):
        return TreeData(
            n_nodes=7,
            left_child=np.array([1, 3, 5, -1, -1, -1, -1], dtype=np.int32),
            right_child=np.array([2, 4, 6, -1, -1, -1, -1], dtype=np.int32),
            split_feat=np.array([fa, fb, fb, -1, -1, -1, -1], dtype=np.int32),
            split_thresh=np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            leaf_value=np.array([0.0, 0.0, 0.0, w00, w01, w10, w11], dtype=np.float64),
            is_leaf=np.array([False, False, False, True, True, True, True], dtype=bool),
            depth=2,
        )
    # Classic Globerson & Jaakkola / Jojic MPLP sticking witness:
    # 4 trees on 3 binary features: 3 pairwise agreement + 1 unary bias + 1 frustrated pair
    # Wait: make a 4-tree 3-feature frustrated-triangle + tie witness:
    cyc_trees = [
        _make_2feat_tree(0, 1, 4.0, 0.0, 0.0, 4.0),
        _make_2feat_tree(1, 2, 4.0, 0.0, 0.0, 4.0),
        _make_2feat_tree(0, 2, 0.0, 4.0, 4.0, 0.0),
        _make_2feat_tree(0, 1, 2.0, 2.0, 2.0, 0.0),
        _make_2feat_tree(1, 2, 0.0, 2.0, 2.0, 2.0),
    ]
    ens2 = EnsembleData(trees=cyc_trees, n_features=3, base_margin=0.0,
                        split_op="<", thresh_dtype="float32", model_type="synthetic")
    cq2 = compile_query(ens2, np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32), sign=1.0)
    tf2 = solve_exact_tf_lp_highs(cq2, threads=1)
    milp2 = solve_kantchelian_highs(cq2, mip=True, threads=1)
    g_hard = solve_batch_dualtree_gpu([cq2], mode="gs_mplp", root_sweeps=100, max_nodes_per_query=1)
    g_soft = solve_batch_dualtree_gpu([cq2], mode="gs_soft_mplp", root_sweeps=10,
                                      root_soft_schedule=[(0.2, 20), (0.05, 20), (0.005, 20)],
                                      max_nodes_per_query=1)

    return {
        "interior_interval_1d": {
            "true_opt": float(milp1["lb"]),
            "exact_tf_lp": float(tf1["obj"]),
            "dualtree_gpu_root_ub": float(q0["root_ub"]),
            "dualtree_gpu_lb": float(q0["lb"]),
            "dualtree_gpu_nodes": int(q0["nodes"]),
            "pass": bool(abs(milp1["lb"] - 10.0) < 1e-9 and abs(q0["root_ub"] - 10.0) < 1e-9 and q0["nodes"] == 1),
        },
        "cyclic_corner_escape_p03": {
            "true_opt": float(milp2["lb"]),
            "exact_tf_lp": float(tf2["obj"]),
            "hard_gs100_ub": float(g_hard["per_query"][0]["root_ub"]),
            "annealed_soft_ub": float(g_soft["per_query"][0]["root_ub"]),
            "sound_ok": bool(
                g_hard["per_query"][0]["root_ub"] >= milp2["lb"] - 1e-12
                and g_soft["per_query"][0]["root_ub"] >= milp2["lb"] - 1e-12
            ),
        },
    }


def make_queries(
    ens: EnsembleData,
    X_te: np.ndarray,
    eps: float,
    n_queries: int,
) -> List[Tuple[int, CompiledQuery, np.ndarray, np.ndarray, float]]:
    m64, _ = eval_ensemble_exact(ens, X_te, sign=1.0)
    out = []
    for idx in range(min(n_queries, len(X_te))):
        x0 = X_te[idx]
        sign = -1.0 if m64[idx] > 0.0 else 1.0
        x_lo = np.clip(x0 - np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        x_hi = np.clip(x0 + np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        cq = compile_query(ens, x_lo, x_hi, sign=sign)
        out.append((idx, cq, x_lo, x_hi, sign))
    return out


def shifted_gmean(vals: List[float], shift: float = 1e-3) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr + shift))) - shift)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spambase", default="/root/qll/ar-exp/AR105-11/data/spambase.data")
    parser.add_argument("--out", default="/root/qll/ar-exp/AR105-11/results/part0_dualtree_checks.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    print("[Part 0 v2 P0-1..P0-5] Loading compact CUDA extension + FP64 directed rounding...", flush=True)
    ext = get_dualtree_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    print(f"[Part 0] Hardware FP64 directed rounding self-test: {dr_chk}", flush=True)

    synth = run_synthetic_witnesses()
    print(f"[Part 0] Synthetic witnesses: {json.dumps(synth)}", flush=True)
    assert synth["interior_interval_1d"]["pass"] and synth["cyclic_corner_escape_p03"]["sound_ok"]

    X_w_tr, y_w_tr, X_w_te, y_w_te = load_wdbc_split(seed=42)
    X_s_tr, y_s_tr, X_s_te, y_s_te = load_spambase_split(args.spambase, seed=42)

    # Warm up ALL solvers (HiGHS 1t, HiGHS 16t, Veritas, CUDA kernels, GPU-PDHG)
    print("[Part 0] Warming up HiGHS (1t & 16t), Veritas C++, DualTree-GPU, NaiveBnB-GPU, GPU-PDHG...", flush=True)
    bst_warm = train_xgb_model(X_w_tr, y_w_tr, n_trees=20, max_depth=4, seed=42)
    ens_warm = extract_xgboost_ensemble(bst_warm, n_features=X_w_tr.shape[1])
    w_qs = make_queries(ens_warm, X_w_te, eps=0.05, n_queries=2)
    hw1 = solve_kantchelian_highs(w_qs[0][1], mip=True, threads=1, time_limit=2.0)
    hw16 = solve_kantchelian_highs(w_qs[0][1], mip=True, threads=16, time_limit=2.0)
    assert hw1["optimal"] and hw16["optimal"], f"HiGHS warm-up check failed: 1t={hw1['status']}, 16t={hw16['status']}"
    at_w = build_veritas_addtree(ens_warm, sign=w_qs[0][4])
    _ = solve_veritas_query(at_w, w_qs[0][2], w_qs[0][3], time_limit=2.0)
    _ = solve_batch_dualtree_gpu([w_qs[0][1]], mode="gs_mplp", root_sweeps=10, node_sweeps=4)
    _ = solve_batch_dualtree_gpu([w_qs[0][1]], mode="naive_bnb")
    _ = solve_gpu_pdhg_kantchelian(w_qs[0][1], max_iters=100)
    torch.cuda.synchronize()
    print("[Part 0] Warm-up verified (HiGHS 1t & 16t both kOptimal)!", flush=True)

    # Regimes: explicitly separate G27 guardrail (WDBC) from main frontier benchmarks (Spambase)
    if args.smoke:
        regimes = [
            {"name": "wdbc_T60_d6_eps0p10", "role": "g27_guardrail", "ds": "wdbc", "T": 60, "d": 6, "eps": 0.10, "n_q": 3, "tl": 5.0},
            {"name": "spambase_T100_d8_eps0p04", "role": "main_frontier", "ds": "spambase", "T": 100, "d": 8, "eps": 0.04, "n_q": 3, "tl": 8.0},
        ]
    else:
        regimes = [
            # G27 Easy-Query Zero-Harm Guardrail (excluded from headline speedup mean per P0-5)
            {"name": "wdbc_T60_d6_eps0p10", "role": "g27_guardrail", "ds": "wdbc", "T": 60, "d": 6, "eps": 0.10, "n_q": 8, "tl": 8.0},
            {"name": "wdbc_T100_d8_eps0p10", "role": "g27_guardrail", "ds": "wdbc", "T": 100, "d": 8, "eps": 0.10, "n_q": 6, "tl": 8.0},
            # Main Frontier Regimes (Spambase T=100..200, d=6..8, eps calibrated to CPU decision frontier!)
            {"name": "spambase_T100_d6_eps0p04", "role": "main_frontier", "ds": "spambase", "T": 100, "d": 6, "eps": 0.04, "n_q": 8, "tl": 10.0},
            {"name": "spambase_T100_d6_eps0p06", "role": "main_frontier", "ds": "spambase", "T": 100, "d": 6, "eps": 0.06, "n_q": 8, "tl": 10.0},
            {"name": "spambase_T100_d7_eps0p04", "role": "main_frontier", "ds": "spambase", "T": 100, "d": 7, "eps": 0.04, "n_q": 6, "tl": 10.0},
            {"name": "spambase_T100_d8_eps0p04", "role": "main_frontier", "ds": "spambase", "T": 100, "d": 8, "eps": 0.04, "n_q": 8, "tl": 10.0},
            {"name": "spambase_T200_d6_eps0p04", "role": "main_frontier", "ds": "spambase", "T": 200, "d": 6, "eps": 0.04, "n_q": 8, "tl": 10.0},
            {"name": "spambase_T200_d6_eps0p06", "role": "main_frontier", "ds": "spambase", "T": 200, "d": 6, "eps": 0.06, "n_q": 6, "tl": 10.0},
        ]

    all_regime_results = {}
    soundness_summary = {
        "total_queries_checked": 0,
        "ub_violations_vs_milp_opt": 0,
        "ub_violations_vs_milp_lb": 0,
        "witness_xgb_failures": 0,
        "max_witness_err_f64": 0.0,
        "max_witness_err_f32_raw": 0.0,
        "max_box_viol": 0.0,
    }
    trained_models = {}

    for reg in regimes:
        rname = reg["name"]
        print(f"\n=== Regime: {rname} [{reg['role']}] (T={reg['T']}, d={reg['d']}, eps={reg['eps']}, n_q={reg['n_q']}) ===", flush=True)
        X_tr, y_tr, X_te, y_te = (X_w_tr, y_w_tr, X_w_te, y_w_te) if reg["ds"] == "wdbc" else (X_s_tr, y_s_tr, X_s_te, y_s_te)
        bst = train_xgb_model(X_tr, y_tr, n_trees=reg["T"], max_depth=reg["d"], seed=42)
        ens = extract_xgboost_ensemble(bst, n_features=X_tr.shape[1])
        trained_models[rname] = (bst, ens, X_te, reg["eps"])

        pred_raw = bst.predict(xgb.DMatrix(X_te), output_margin=True)
        m64, m32 = eval_ensemble_exact(ens, X_te)
        extract_err_f32 = float(np.max(np.abs(m32 - pred_raw)))
        at_pos = build_veritas_addtree(ens, sign=1.0)
        at_neg = build_veritas_addtree(ens, sign=-1.0)
        ver_err_f64 = float(np.max(np.abs((at_pos.eval(X_te).ravel() + ens.base_margin) - m64)))
        assert extract_err_f32 == 0.0 and ver_err_f64 <= 1e-12

        q_list = make_queries(ens, X_te, eps=reg["eps"], n_queries=reg["n_q"])
        tl = reg["tl"]
        records = []

        for qi, (pt_idx, cq, x_lo, x_hi, sign) in enumerate(q_list):
            tot_M = int(cq.edge_m_ptr[cq.n_edges])
            tot_R = int(cq.edge_r_ptr[cq.n_edges])
            rec = {
                "query_idx": qi,
                "test_pt_idx": int(pt_idx),
                "sign": float(sign),
                "max_leaves": int(cq.max_leaves),
                "n_words_u64": int(cq.n_words),
                "n_edges": int(cq.n_edges),
                "total_M_explicit": tot_M,
                "total_R_compact": tot_R,
                "dual_vram_compression_x": float(tot_M / max(tot_R, 1)),
                "max_K": int(cq.K.max()),
            }

            # --- A. Root Bound & Theorem 1b / P0-3 Corner Escape Audit ---
            naive_root = solve_batch_dualtree_gpu([cq], mode="naive_bnb", max_nodes_per_query=1)
            rec["naive_root_ub"] = float(naive_root["per_query"][0]["root_ub"])

            k_lp = solve_kantchelian_highs(cq, mip=False, threads=1, time_limit=tl)
            rec["misic_agg_lp_ub"] = float(k_lp["ub"])
            rec["misic_agg_lp_s"] = float(k_lp["total_s"])

            if qi < (3 if args.smoke else 5):
                tf_lp = solve_exact_tf_lp_highs(cq, threads=1, time_limit=min(20.0, tl * 2))
                rec["exact_tf_lp_ub"] = float(tf_lp["obj"]) if tf_lp["optimal"] else None
                rec["exact_tf_lp_s"] = float(tf_lp["total_s"])
            else:
                rec["exact_tf_lp_ub"] = None

            r_gs30 = solve_batch_dualtree_gpu([cq], mode="gs_mplp", dtype=torch.float32, root_sweeps=30, max_nodes_per_query=1)
            r_gs100 = solve_batch_dualtree_gpu([cq], mode="gs_mplp", dtype=torch.float32, root_sweeps=100, max_nodes_per_query=1)
            r_soft = solve_batch_dualtree_gpu([cq], mode="gs_soft_mplp", dtype=torch.float32,
                                              root_sweeps=15, root_soft_schedule=SOFT_ROOT_SCHED, max_nodes_per_query=1)
            r_jac = solve_batch_dualtree_gpu([cq], mode="jacobi_mplp", dtype=torch.float32,
                                             root_sweeps=30, jacobi_damping=0.05, max_nodes_per_query=1)
            rec["root_gs30_ub"] = float(r_gs30["per_query"][0]["root_ub"])
            rec["root_gs30_s"] = float(r_gs30["solve_s"])
            rec["root_gs100_ub"] = float(r_gs100["per_query"][0]["root_ub"])
            rec["root_annealed_soft_ub"] = float(r_soft["per_query"][0]["root_ub"])
            rec["root_annealed_soft_s"] = float(r_soft["solve_s"])
            rec["root_jacobi30_ub"] = float(r_jac["per_query"][0]["root_ub"])

            # Veto-1a: single-query GPU-PDHG root LP on first 4 queries
            if qi < (2 if args.smoke else 4):
                rec["veto1a_gpu_pdhg_n1"] = solve_gpu_pdhg_kantchelian(cq, max_iters=2000, tol=1e-4, dtype=torch.float64)
            else:
                rec["veto1a_gpu_pdhg_n1"] = None

            # --- B. Exact Verification Solvers (N=1 Single-Query Latency) ---
            h16 = solve_kantchelian_highs(cq, mip=True, threads=16, time_limit=tl)
            rec["highs_16t"] = {k: v for k, v in h16.items() if k != "witness_k"}
            if qi < (3 if args.smoke else 4):
                h1 = solve_kantchelian_highs(cq, mip=True, threads=1, time_limit=tl)
                rec["highs_1t"] = {k: v for k, v in h1.items() if k != "witness_k"}
            else:
                h1 = {"lb": float("-inf")}
                rec["highs_1t"] = None

            at_use = at_pos if sign > 0 else at_neg
            ver = solve_veritas_query(at_use, x_lo, x_hi, time_limit=tl)
            rec["veritas_cpp"] = ver

            # DualTree-GPU (N=1 Primary: Compact Local-Bin Dual + P0-5 2^p root fanout p=5 + FP32 iter + FP64-RU cert)
            dt_f32 = solve_batch_dualtree_gpu(
                [cq], mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=5, batch_size=1024, tol=1e-5, time_limit=tl,
            )
            dt_q = dt_f32["per_query"][0]
            wit_chk = verify_witness_against_raw_xgb(bst, ens, cq, dt_q["witness_k"], dt_q["lb"])
            rec["dualtree_gpu_n1"] = {
                "ub": dt_q["ub"], "lb": dt_q["lb"], "gap": dt_q["gap"],
                "root_ub": dt_q["root_ub"], "optimal": dt_q["optimal"],
                "nodes": dt_q["nodes"], "solve_s": dt_f32["solve_s"], "total_s": dt_f32["total_s"],
                "peak_vram_mib": dt_f32["peak_vram_mib"], "witness_audit": wit_chk,
            }

            # DualTree-GPU (P0-3: With Annealed Soft-MPLP on root & top levels)
            dt_soft = solve_batch_dualtree_gpu(
                [cq], mode="gs_soft_mplp", dtype=torch.float32,
                root_sweeps=15, node_sweeps=6,
                root_soft_schedule=SOFT_ROOT_SCHED, node_soft_schedule=SOFT_NODE_SCHED,
                warm_start=True, branch_mode=0, root_fanout_p=5,
                batch_size=1024, tol=1e-5, time_limit=tl,
            )
            ds_q = dt_soft["per_query"][0]
            rec["dualtree_gpu_soft_n1"] = {
                "ub": ds_q["ub"], "lb": ds_q["lb"], "gap": ds_q["gap"],
                "root_ub": ds_q["root_ub"], "optimal": ds_q["optimal"],
                "nodes": ds_q["nodes"], "solve_s": dt_soft["solve_s"], "total_s": dt_soft["total_s"],
                "peak_vram_mib": dt_soft["peak_vram_mib"],
            }

            # Veto-1b GPU Steelman: NaiveBnB-GPU (with SAME 2^p fanout p=5 & bitmasks!)
            nb = solve_batch_dualtree_gpu(
                [cq], mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, root_fanout_p=5, batch_size=1024, tol=1e-5, time_limit=tl,
            )
            nb_q = nb["per_query"][0]
            rec["veto1b_naive_bnb_gpu_n1"] = {
                "ub": nb_q["ub"], "lb": nb_q["lb"], "gap": nb_q["gap"],
                "root_ub": nb_q["root_ub"], "optimal": nb_q["optimal"],
                "nodes": nb_q["nodes"], "solve_s": nb["solve_s"], "total_s": nb["total_s"],
                "peak_vram_mib": nb["peak_vram_mib"],
            }

            # Ablations (No-Fanout p=0, Pure FP64, No-Warm-Start, Max-Degree Branch) on first 4 queries
            if qi < (2 if args.smoke else 4):
                dt_nofan = solve_batch_dualtree_gpu(
                    [cq], mode="gs_mplp", dtype=torch.float32,
                    root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                    root_fanout_p=0, batch_size=1024, tol=1e-5, time_limit=tl,
                )
                dt_f64 = solve_batch_dualtree_gpu(
                    [cq], mode="gs_mplp", dtype=torch.float64,
                    root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                    root_fanout_p=5, batch_size=1024, tol=1e-5, time_limit=tl,
                )
                dt_nows = solve_batch_dualtree_gpu(
                    [cq], mode="gs_mplp", dtype=torch.float32,
                    root_sweeps=30, node_sweeps=4, warm_start=False, branch_mode=0,
                    root_fanout_p=5, batch_size=1024, tol=1e-5, time_limit=tl,
                )
                dt_maxdeg = solve_batch_dualtree_gpu(
                    [cq], mode="gs_mplp", dtype=torch.float32,
                    root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=1,
                    root_fanout_p=5, batch_size=1024, tol=1e-5, time_limit=tl,
                )
                rec["ablation_no_fanout_p0"] = {
                    "optimal": dt_nofan["per_query"][0]["optimal"],
                    "nodes": dt_nofan["per_query"][0]["nodes"],
                    "solve_s": dt_nofan["solve_s"],
                    "gap": dt_nofan["per_query"][0]["gap"],
                }
                rec["ablation_pure_fp64"] = {
                    "optimal": dt_f64["per_query"][0]["optimal"],
                    "nodes": dt_f64["per_query"][0]["nodes"],
                    "solve_s": dt_f64["solve_s"],
                    "ub": dt_f64["per_query"][0]["ub"],
                    "gap": dt_f64["per_query"][0]["gap"],
                }
                rec["ablation_no_warmstart"] = {
                    "optimal": dt_nows["per_query"][0]["optimal"],
                    "nodes": dt_nows["per_query"][0]["nodes"],
                    "solve_s": dt_nows["solve_s"],
                    "gap": dt_nows["per_query"][0]["gap"],
                }
                rec["ablation_maxdeg_branch"] = {
                    "optimal": dt_maxdeg["per_query"][0]["optimal"],
                    "nodes": dt_maxdeg["per_query"][0]["nodes"],
                    "solve_s": dt_maxdeg["solve_s"],
                    "gap": dt_maxdeg["per_query"][0]["gap"],
                }

            # --- C. STRICT P0-1 SOUNDNESS AUDIT ---
            soundness_summary["total_queries_checked"] += 1
            ref_lb = max(
                float(h16["lb"]) if math.isfinite(h16["lb"]) else -1e300,
                float(h1["lb"]) if math.isfinite(h1["lb"]) else -1e300,
                float(ver["lb"]) if math.isfinite(ver["lb"]) else -1e300,
                float(dt_q["lb"]),
                float(ds_q["lb"]),
            )
            all_ubs = [
                rec["root_gs30_ub"], rec["root_gs100_ub"], rec["root_annealed_soft_ub"],
                rec["root_jacobi30_ub"], dt_q["ub"], ds_q["ub"],
            ]
            if "ablation_pure_fp64" in rec:
                all_ubs.append(rec["ablation_pure_fp64"]["ub"])

            min_ub = min(all_ubs)
            if min_ub < ref_lb - 1e-12:
                soundness_summary["ub_violations_vs_milp_lb"] += 1
                print(f"  [SOUNDNESS VIOLATION!] q={qi} min_ub={min_ub} < ref_lb={ref_lb}", flush=True)
            if h16["optimal"] and min_ub < float(h16["lb"]) - 1e-12:
                soundness_summary["ub_violations_vs_milp_opt"] += 1
            if not wit_chk["pass_1e12"]:
                soundness_summary["witness_xgb_failures"] += 1
            soundness_summary["max_witness_err_f64"] = max(
                soundness_summary["max_witness_err_f64"], wit_chk["err_xgb_leaf_sum64_vs_lb64"]
            )
            soundness_summary["max_witness_err_f32_raw"] = max(
                soundness_summary["max_witness_err_f32_raw"], wit_chk["err_xgb_raw_f32_vs_lb32"]
            )
            soundness_summary["max_box_viol"] = max(soundness_summary["max_box_viol"], wit_chk["box_viol"])

            records.append(rec)
            tflp_s = f"{rec['exact_tf_lp_ub']:.3f}" if rec["exact_tf_lp_ub"] is not None else "N/A"
            print(
                f"  q={qi:02d} (W={cq.n_words}, comp={rec['dual_vram_compression_x']:.1f}x): "
                f"Naive={rec['naive_root_ub']:.3f} MisicLP={rec['misic_agg_lp_ub']:.3f} TFLP={tflp_s} "
                f"GS30={rec['root_gs30_ub']:.3f} Soft={rec['root_annealed_soft_ub']:.3f} | "
                f"DT-N1: opt={dt_q['optimal']} t={dt_f32['solve_s']:.3f}s n={dt_q['nodes']} gap={dt_q['gap']:.4f} | "
                f"DT-Soft: opt={ds_q['optimal']} t={dt_soft['solve_s']:.3f}s n={ds_q['nodes']} | "
                f"NaiveGPU: opt={nb_q['optimal']} t={nb['solve_s']:.3f}s n={nb_q['nodes']} gap={nb_q['gap']:.4f} | "
                f"HiGHS16: opt={h16['optimal']} t={h16['total_s']:.3f}s gap={h16['gap']:.4f} | "
                f"Veritas: opt={ver['optimal']} t={ver['total_s']:.3f}s gap={ver['gap']:.4f}",
                flush=True,
            )

        def _agg(key: str, tfield: str):
            sub = [r[key] for r in records if r.get(key) is not None]
            if not sub:
                return {}
            return {
                "n": len(sub),
                "opt_rate": float(np.mean([x["optimal"] for x in sub])),
                "median_s": float(np.median([x[tfield] for x in sub])),
                "gmean_s": shifted_gmean([x[tfield] for x in sub]),
                "median_gap": float(np.median([x["gap"] for x in sub])),
                "mean_nodes": float(np.mean([x.get("nodes", x.get("steps", 0)) for x in sub])),
            }

        tflp_recs = [r for r in records if r["exact_tf_lp_ub"] is not None]
        thm1b_summary = {}
        if tflp_recs:
            thm1b_summary = {
                "n_checked": len(tflp_recs),
                "n_tflp_strictly_tighter_than_misic_lp": int(sum(1 for r in tflp_recs if r["exact_tf_lp_ub"] < r["misic_agg_lp_ub"] - 1e-7)),
                "mean_misic_minus_tflp": float(np.mean([r["misic_agg_lp_ub"] - r["exact_tf_lp_ub"] for r in tflp_recs])),
                "mean_gs30_minus_tflp": float(np.mean([r["root_gs30_ub"] - r["exact_tf_lp_ub"] for r in tflp_recs])),
                "mean_gs100_minus_tflp": float(np.mean([r["root_gs100_ub"] - r["exact_tf_lp_ub"] for r in tflp_recs])),
                "mean_annealed_soft_minus_tflp": float(np.mean([r["root_annealed_soft_ub"] - r["exact_tf_lp_ub"] for r in tflp_recs])),
                "mean_jacobi30_minus_tflp": float(np.mean([r["root_jacobi30_ub"] - r["exact_tf_lp_ub"] for r in tflp_recs])),
                "mean_naive_minus_tflp": float(np.mean([r["naive_root_ub"] - r["exact_tf_lp_ub"] for r in tflp_recs])),
            }

        all_regime_results[rname] = {
            "config": reg,
            "mean_dual_vram_compression_x": float(np.mean([r["dual_vram_compression_x"] for r in records])),
            "theorem1b_root_gap_audit": thm1b_summary,
            "summary_n1": {
                "dualtree_gpu_n1": _agg("dualtree_gpu_n1", "solve_s"),
                "dualtree_gpu_soft_n1": _agg("dualtree_gpu_soft_n1", "solve_s"),
                "veto1b_naive_bnb_gpu_n1": _agg("veto1b_naive_bnb_gpu_n1", "solve_s"),
                "highs_1t": _agg("highs_1t", "total_s"),
                "highs_16t": _agg("highs_16t", "total_s"),
                "veritas_cpp": _agg("veritas_cpp", "total_s"),
            },
            "queries": records,
        }

    # --- Section D: P0-5 Strict N=100 Multi-Query Batch Throughput Benchmark ---
    batch_bench = {}
    if not args.smoke:
        print("\n=== Section D: N=100 Multi-Query Batch Throughput (vs 16-Thread HiGHS, 16-Proc Veritas, Batched GPU-PDHG, NaiveBnB-GPU) ===", flush=True)
        for bname in ["spambase_T100_d6_eps0p04", "spambase_T100_d8_eps0p04", "spambase_T200_d6_eps0p04"]:
            if bname not in trained_models:
                continue
            bst, ens, X_te, eps = trained_models[bname]
            Q_n = min(100, len(X_te))
            t_comp0 = time.perf_counter()
            q_items = make_queries(ens, X_te, eps=eps, n_queries=Q_n)
            t_comp = time.perf_counter() - t_comp0
            cqs = [it[1] for it in q_items]
            boxes = [(it[2], it[3], it[4]) for it in q_items]

            # 1. DualTree-GPU Q=100 batched (30s total budget for all 100 queries!)
            res_dt_q100 = solve_batch_dualtree_gpu(
                cqs, mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                batch_size=2048, tol=1e-5, time_limit=30.0, max_pool_size=32768,
            )
            # 2. NaiveBnB-GPU Q=100 batched (Veto-1b, 30s total budget)
            res_nb_q100 = solve_batch_dualtree_gpu(
                cqs, mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, batch_size=2048, tol=1e-5, time_limit=30.0, max_pool_size=32768,
            )
            # 3. Veto-1a Anti-Strawman: Batched Block-Diagonal GPU-PDHG on Q=100 root LPs simultaneously!
            res_pdhg_q100 = solve_gpu_pdhg_batched_block_diag(cqs, max_iters=1500, tol=1e-4, dtype=torch.float64)

            # Verify ALL Q=100 witnesses against unmodified XGBoost
            q100_wit_fails = 0
            for qi, pq_r in enumerate(res_dt_q100["per_query"]):
                wc = verify_witness_against_raw_xgb(bst, ens, cqs[qi], pq_r["witness_k"], pq_r["lb"])
                if not wc["pass_1e12"]:
                    q100_wit_fails += 1

            # 4. Fair 16-process parallel C++ Veritas on ALL Q=100 queries (3s/query cap)
            res_ver16 = solve_veritas_batch_parallel(ens, boxes, time_limit_per_query=3.0, n_workers=16)

            # 5. Fair 16-thread HiGHS on first 25 queries (3s/query cap -> exact ms/q throughput)
            n_h_sample = 25
            t_h16_0 = time.perf_counter()
            h16_opts = 0
            h16_gaps = []
            for qi in range(n_h_sample):
                hr = solve_kantchelian_highs(cqs[qi], mip=True, threads=16, time_limit=3.0)
                if hr["optimal"]:
                    h16_opts += 1
                h16_gaps.append(hr["gap"])
            t_h16_s = time.perf_counter() - t_h16_0

            dt_opt_n = sum(1 for r in res_dt_q100["per_query"] if r["optimal"])
            nb_opt_n = sum(1 for r in res_nb_q100["per_query"] if r["optimal"])

            batch_bench[bname] = {
                "Q": Q_n,
                "compile_s": float(t_comp),
                "dual_vram_compression_x": float(res_dt_q100["dual_vram_compression_x"]),
                "dualtree_gpu_q100": {
                    "opt_count": int(dt_opt_n), "opt_rate": float(dt_opt_n / Q_n),
                    "solve_s": float(res_dt_q100["solve_s"]), "total_s": float(res_dt_q100["total_s"]),
                    "ms_per_query": float(1000.0 * res_dt_q100["solve_s"] / Q_n),
                    "median_gap": float(np.median([r["gap"] for r in res_dt_q100["per_query"]])),
                    "total_nodes": int(res_dt_q100["total_nodes"]),
                    "peak_vram_mib": float(res_dt_q100["peak_vram_mib"]),
                    "witness_xgb_failures": int(q100_wit_fails),
                },
                "veto1b_naive_bnb_gpu_q100": {
                    "opt_count": int(nb_opt_n), "opt_rate": float(nb_opt_n / Q_n),
                    "solve_s": float(res_nb_q100["solve_s"]), "total_s": float(res_nb_q100["total_s"]),
                    "ms_per_query": float(1000.0 * res_nb_q100["solve_s"] / Q_n),
                    "median_gap": float(np.median([r["gap"] for r in res_nb_q100["per_query"]])),
                    "total_nodes": int(res_nb_q100["total_nodes"]),
                    "peak_vram_mib": float(res_nb_q100["peak_vram_mib"]),
                },
                "veto1a_gpu_pdhg_blockdiag_q100_root_lp_only": res_pdhg_q100,
                "veritas_16proc_q100_tl3s": res_ver16,
                "highs_16t_sample25_tl3s": {
                    "n_queries": n_h_sample,
                    "opt_count": int(h16_opts), "opt_rate": float(h16_opts / n_h_sample),
                    "wall_s": float(t_h16_s), "ms_per_query": float(1000.0 * t_h16_s / n_h_sample),
                    "median_gap": float(np.median(h16_gaps)),
                },
            }
            print(
                f"  [Q={Q_n} {bname}] comp={res_dt_q100['dual_vram_compression_x']:.1f}x | "
                f"DT-GPU: {dt_opt_n}/{Q_n} opt in {res_dt_q100['solve_s']:.2f}s ({1000*res_dt_q100['solve_s']/Q_n:.1f} ms/q, VRAM={res_dt_q100['peak_vram_mib']:.0f}MiB, wit_fail={q100_wit_fails}) | "
                f"NaiveGPU: {nb_opt_n}/{Q_n} in {res_nb_q100['solve_s']:.2f}s | "
                f"PDHG-BlockDiag(root LP): {res_pdhg_q100['total_s']:.2f}s (conv={res_pdhg_q100['converged']}, VRAM={res_pdhg_q100['peak_vram_mib']:.0f}MiB) | "
                f"Veritas-16proc: {res_ver16['opt_count']}/{Q_n} in {res_ver16['wall_s']:.2f}s ({res_ver16['ms_per_query']:.1f} ms/q) | "
                f"HiGHS-16t(n=25): {h16_opts}/{n_h_sample} ({1000*t_h16_s/n_h_sample:.1f} ms/q)",
                flush=True,
            )

    total_wall_s = time.perf_counter() - t_global0
    payload = {
        "meta": {
            "id": "AR105-11",
            "stage": "part0_microscope_p0_patched",
            "smoke": bool(args.smoke),
            "p0_patches_absorbed": ["P0-1_fresh_fp64_ru", "P0-2_compact_local_bin_dual", "P0-3_annealed_soft_mplp", "P0-5_split_N1_N100_fanout_16proc_veritas_blockdiag_pdhg"],
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "xgboost_version": xgb.__version__,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "directed_rounding_hw_test": dr_chk,
            "cpu_count": os.cpu_count(),
            "hostname": platform.node(),
            "total_wall_s": float(total_wall_s),
            "estimated_gpuh": float(total_wall_s / 3600.0),
        },
        "synthetic_witnesses": synth,
        "soundness_summary": soundness_summary,
        "regimes": all_regime_results,
        "batch_q100_throughput": batch_bench,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_out = args.out + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_out, args.out)
    print(f"\n[Part 0] DONE in {total_wall_s:.2f}s ({total_wall_s/3600.0:.4f} GPUh). Soundness: {soundness_summary}", flush=True)


if __name__ == "__main__":
    main()
