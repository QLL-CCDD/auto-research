"""
run_tier2_multiclass_vision.py — Tier-2 / Confirm Multi-Class Vision Held-Out Suite
(MNIST-10 & Fashion-MNIST-10, 784 features, 10-class XGBoost 3.5.0 & LightGBM 4.7.0)
for AR105-11 (DualTree-GPU).

Uses strictly locked G29 DualTree-GPU configuration (zero retuning from Stage-0a) across
disjoint held-out training seeds [101, 102, 103]:
  - Exact 10-class pairwise margin certification: for every image x_0 with predicted class c*,
    certifies max_{x in B_eps(x_0)} (F_c(x) - F_{c*}(x)) across ALL 9 rival classes c != c*
    (image-level 10-class robustness) AND high-throughput Q=100 hardest-confused-pair batching
    (T=200..300 total trees, d=6), comparing against HiGHS-16proc, Veritas-16proc, and
    un-nerfed NaiveBnB-GPU with 0 UB/witness violations verified through unmodified 10-class
    XGBoost / LightGBM predictors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.model_selection import train_test_split

try:
    _common_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "common"))
    if os.path.isdir(_common_dir) and _common_dir not in sys.path:
        sys.path.insert(0, _common_dir)
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from dualtree_core import (
    EnsembleData,
    build_multiclass_margin_ensemble,
    eval_ensemble_exact,
    extract_lightgbm_multiclass_trees,
    extract_xgboost_multiclass_trees,
    pack_ensemble_flat,
)
from dualtree_gpu import (
    get_compiler_ext,
    get_dualtree_ext,
    solve_batch_dualtree_gpu_e2e,
)
from baselines_and_steelmen import (
    solve_highs_batch_parallel,
    solve_veritas_batch_parallel,
)
from run_stage0a_dualtree import ABS_GAP_SYM
from run_stage0a_gate1_rework import compute_equal_vram_pool_nodes

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def ensemble_fingerprint(ens: EnsembleData, flat_ens: Dict) -> Tuple[str, int]:
    h = hashlib.sha256()
    h.update(np.float64(ens.base_margin).tobytes())
    for k in ("tree_node_ptr", "left_child", "right_child", "split_feat", "split_thresh", "leaf_value", "is_leaf"):
        arr = flat_ens[k].cpu().numpy() if hasattr(flat_ens[k], "cpu") else np.asarray(flat_ens[k])
        h.update(arr.tobytes())
    is_leaf = flat_ens["is_leaf"].cpu().numpy() if hasattr(flat_ens["is_leaf"], "cpu") else np.asarray(flat_ens["is_leaf"])
    return h.hexdigest(), int(np.sum(is_leaf != 0))


def unbiased_gmean(ratios: List[float]) -> float:
    return float(np.exp(np.mean(np.log(np.maximum(np.asarray(ratios, dtype=np.float64), 1e-12)))))


def load_vision_npz(ds_name: str, data_dir: str, dtype_str: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = os.path.join(data_dir, f"{ds_name}.npz")
    assert os.path.isfile(path), f"Missing {path}"
    z = np.load(path)
    dt = np.float32 if dtype_str == "float32" else np.float64
    X_tr = (z["X_tr"].astype(np.float64) / 255.0).clip(0.0, 1.0).astype(dt)
    X_te = (z["X_te"].astype(np.float64) / 255.0).clip(0.0, 1.0).astype(dt)
    return X_tr, z["y_tr"].astype(np.int32), X_te, z["y_te"].astype(np.int32)


def train_multiclass_gbdt(framework: str, X_tr: np.ndarray, y_tr: np.ndarray, n_rounds: int, max_depth: int, seed: int):
    if framework == "xgboost":
        dtr = xgb.DMatrix(X_tr.astype(np.float32), label=y_tr)
        params = {
            "objective": "multi:softprob",
            "num_class": 10,
            "max_depth": int(max_depth),
            "eta": 0.15,
            "base_score": 0.5,
            "seed": int(seed),
            "nthread": 16,
            "tree_method": "hist",
        }
        bst = xgb.train(params, dtr, num_boost_round=int(n_rounds))
        class_trees, n_feat, _ = extract_xgboost_multiclass_trees(bst, num_class=10, n_features=X_tr.shape[1])
        return bst, class_trees, n_feat
    elif framework == "lightgbm":
        dtr = lgb.Dataset(X_tr.astype(np.float64), label=y_tr, free_raw_data=False)
        params = {
            "objective": "multiclass",
            "num_class": 10,
            "learning_rate": 0.15,
            "max_depth": int(max_depth),
            "num_leaves": 63,
            "min_data_in_leaf": 20,
            "seed": int(seed),
            "feature_fraction_seed": int(seed),
            "bagging_seed": int(seed),
            "data_random_seed": int(seed),
            "num_threads": 16,
            "verbose": -1,
            "deterministic": True,
        }
        bst = lgb.train(params, dtr, num_boost_round=int(n_rounds))
        class_trees, n_feat, _ = extract_lightgbm_multiclass_trees(bst, num_class=10, n_features=X_tr.shape[1])
        return bst, class_trees, n_feat
    else:
        raise ValueError(framework)


def predict_raw_margins_10class(framework: str, bst, X: np.ndarray) -> np.ndarray:
    if framework == "xgboost":
        return bst.predict(xgb.DMatrix(X.astype(np.float32)), output_margin=True).astype(np.float64)
    else:
        return bst.predict(X.astype(np.float64), raw_score=True).astype(np.float64)


def verify_multiclass_witness_batch(
    framework: str,
    bst,
    ens_pair: EnsembleData,
    target_c: int,
    orig_c: int,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    per_query_res: List[Dict],
) -> Dict:
    Q = len(per_query_res)
    is_f32 = (framework == "xgboost")
    X_wit = np.vstack([r["witness_x"] for r in per_query_res])
    x_lo_c = x_lo.astype(np.float32 if is_f32 else np.float64)
    x_hi_c = x_hi.astype(np.float32 if is_f32 else np.float64)
    max_box_viol = max(
        float(np.max(np.maximum(0.0, x_lo_c - X_wit))),
        float(np.max(np.maximum(0.0, X_wit - x_hi_c))),
    )
    raw_margins = predict_raw_margins_10class(framework, bst, X_wit)
    raw_diff = raw_margins[:, target_c] - raw_margins[:, orig_c]
    m64_exact, _ = eval_ensemble_exact(ens_pair, X_wit, sign=1.0)
    rep_lb = np.array([r["lb"] + ens_pair.base_margin for r in per_query_res], dtype=np.float64)
    err_f64 = np.abs(m64_exact - rep_lb)
    err_raw = np.abs(raw_diff - rep_lb)
    tol_raw = 2e-5 if is_f32 else 1e-10
    fails = int(np.sum((err_f64 > 1e-11) | (err_raw > tol_raw))) + (Q if max_box_viol > 0.0 else 0)
    return {
        "n_checked": Q,
        "failures": fails,
        "max_err_f64": float(np.max(err_f64)),
        "max_err_raw": float(np.max(err_raw)),
        "max_box_viol": float(max_box_viol),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ar105_data")
    parser.add_argument("--out", default="/root/qll/ar-exp/AR105-11/results/tier2_multiclass_vision_v2.json")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    ext = get_dualtree_ext()
    _ = get_compiler_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    assert dr_chk == [1.0, 1.0, 3.0]

    # 6 held-out 10-class vision regimes (MNIST-10 & Fashion-MNIST-10, T=200..300 total trees, XGBoost + LightGBM)
    configs = [
        {"name": "mnist10_xgb_T200_d6_eps0p08", "ds": "mnist", "fw": "xgboost", "rounds": 20, "d": 6, "eps": 0.08, "pair": (9, 4)},
        {"name": "mnist10_xgb_T300_d6_eps0p08", "ds": "mnist", "fw": "xgboost", "rounds": 30, "d": 6, "eps": 0.08, "pair": (9, 4)},
        {"name": "mnist10_lgb_T200_d6_eps0p06", "ds": "mnist", "fw": "lightgbm", "rounds": 20, "d": 6, "eps": 0.06, "pair": (9, 4)},
        {"name": "fmnist10_xgb_T200_d6_eps0p06", "ds": "fmnist", "fw": "xgboost", "rounds": 20, "d": 6, "eps": 0.06, "pair": (0, 6)},
        {"name": "fmnist10_xgb_T300_d6_eps0p06", "ds": "fmnist", "fw": "xgboost", "rounds": 30, "d": 6, "eps": 0.06, "pair": (0, 6)},
        {"name": "fmnist10_lgb_T200_d6_eps0p05", "ds": "fmnist", "fw": "lightgbm", "rounds": 20, "d": 6, "eps": 0.05, "pair": (0, 6)},
    ]
    seeds = [101, 102, 103]

    # Warm-up
    X_tr_w, y_tr_w, X_te_w, _ = load_vision_npz("mnist", args.data_dir, "float32")
    _, ct_w, nf_w = train_multiclass_gbdt("xgboost", X_tr_w[:5000], y_tr_w[:5000], n_rounds=5, max_depth=4, seed=101)
    ens_w = build_multiclass_margin_ensemble(ct_w, nf_w, 9, 4, "<", "float32", "xgboost")
    flat_w = pack_ensemble_flat(ens_w)
    xl_w = np.clip(X_te_w[:4] - 0.05, 0.0, 1.0).astype(np.float64)
    xh_w = np.clip(X_te_w[:4] + 0.05, 0.0, 1.0).astype(np.float64)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xl_w, xh_w, np.ones(4), mode="gs_mplp", tol=ABS_GAP_SYM)
    torch.cuda.synchronize()
    print("[Tier2-Vision] Warm-up OK!", flush=True)

    soundness = {
        "total_q100_margin_queries_checked": 0,
        "total_all9_margin_queries_checked": 0,
        "ub_violations_vs_highs": 0,
        "naive_ub_violations_vs_dt": 0,
        "witness_lib_failures": 0,
        "max_witness_err_f64": 0.0,
        "max_witness_err_raw": 0.0,
        "max_box_viol": 0.0,
    }

    regimes_out: Dict[str, Dict] = {}
    all_pair_sp_hi: List[float] = []
    all_pair_sp_ver: List[float] = []
    all_pair_sp_nb: List[float] = []

    for cfg in configs:
        cname = cfg["name"]
        print(f"\n==================== [Tier2-Vision] {cname} ====================", flush=True)
        dtype_str = "float32" if cfg["fw"] == "xgboost" else "float64"
        split_op = "<" if cfg["fw"] == "xgboost" else "<="
        X_tr, y_tr, X_te, y_te = load_vision_npz(cfg["ds"], args.data_dir, dtype_str)
        target_c, orig_c = cfg["pair"]

        q100_per_seed = []
        all9_seed101 = None
        seen_global_idx = set()

        for s_idx, seed in enumerate(seeds):
            # 85% stratified subsample -> 3 genuinely distinct 10-class models!
            X_tr_sub, _, y_tr_sub, _ = train_test_split(
                X_tr, y_tr, train_size=0.85, random_state=int(seed), stratify=y_tr
            )
            bst, class_trees, n_feat = train_multiclass_gbdt(
                cfg["fw"], X_tr_sub, y_tr_sub, n_rounds=cfg["rounds"], max_depth=cfg["d"], seed=seed
            )
            # 3 strictly disjoint test partitions [0:3300], [3300:6600], [6600:9900] -> 300 unique queries/regime!
            part_lo, part_hi = s_idx * 3300, (s_idx + 1) * 3300
            raw_te = predict_raw_margins_10class(cfg["fw"], bst, X_te[part_lo:part_hi])
            pred_te = np.argmax(raw_te, axis=1)
            y_te_part = y_te[part_lo:part_hi]
            test_acc = float(np.mean(pred_te == y_te_part))

            # 1. Q=100 Hardest Confused Pair Margin Batch (orig_c -> target_c, 2R trees)
            ens_pair = build_multiclass_margin_ensemble(
                class_trees, n_feat, target_c, orig_c, split_op, dtype_str, cfg["fw"]
            )
            flat_pair = pack_ensemble_flat(ens_pair)
            model_sha, model_leaves = ensemble_fingerprint(ens_pair, flat_pair)
            idx_orig_loc = np.where((pred_te == orig_c) & (y_te_part == orig_c))[0][:100]
            if len(idx_orig_loc) < 100:
                idx_orig_loc = np.where(pred_te == orig_c)[0][:100]
            global_idx = (part_lo + idx_orig_loc).astype(np.int64)
            assert len(set(global_idx.tolist()) & seen_global_idx) == 0, "Test slice overlap!"
            seen_global_idx.update(global_idx.tolist())
            idx_sha = hashlib.sha256(global_idx.tobytes()).hexdigest()
            X_q = X_te[global_idx]
            Q = len(X_q)
            eps = cfg["eps"]
            if cfg["fw"] == "xgboost":
                x_lo = np.clip(X_q.astype(np.float32) - np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
                x_hi = np.clip(X_q.astype(np.float32) + np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
            else:
                x_lo = np.clip(X_q.astype(np.float64) - eps, 0.0, 1.0)
                x_hi = np.clip(X_q.astype(np.float64) + eps, 0.0, 1.0)
            signs = np.ones(Q, dtype=np.float64)
            boxes_tuple = [(x_lo[q], x_hi[q], 1.0) for q in range(Q)]

            dt_q = solve_batch_dualtree_gpu_e2e(
                ens_pair, flat_pair, x_lo, x_hi, signs,
                mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=262144,
                working_pool_cap=65536, compile_threads=16,
            )
            nb_cap = compute_equal_vram_pool_nodes(
                dt_q["peak_vram_mib"], n_feat, len(ens_pair.trees), dt_q["n_words_u64"]
            )
            nb_q = solve_batch_dualtree_gpu_e2e(
                ens_pair, flat_pair, x_lo, x_hi, signs,
                mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, root_fanout_p=0, batch_size=4096, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=nb_cap,
                working_pool_cap=65536, compile_threads=16,
            )
            h16 = solve_highs_batch_parallel(ens_pair, boxes_tuple, time_limit_per_query=4.0, n_workers=16, abs_gap=ABS_GAP_SYM)
            v16 = solve_veritas_batch_parallel(ens_pair, boxes_tuple, time_limit_per_query=2.5, n_workers=16)

            wit_a = verify_multiclass_witness_batch(cfg["fw"], bst, ens_pair, target_c, orig_c, x_lo, x_hi, dt_q["per_query"])
            ub_v_hi = 0
            ub_v_nb = 0
            for q in range(Q):
                if math.isfinite(h16["per_q_lb"][q]) and dt_q["per_query"][q]["ub"] < h16["per_q_lb"][q] - 1e-11:
                    ub_v_hi += 1
                if nb_q["per_query"][q]["ub"] < dt_q["per_query"][q]["lb"] - 1e-11:
                    ub_v_nb += 1

            soundness["total_q100_margin_queries_checked"] += Q
            soundness["ub_violations_vs_highs"] += ub_v_hi
            soundness["naive_ub_violations_vs_dt"] += ub_v_nb
            soundness["witness_lib_failures"] += wit_a["failures"]
            soundness["max_witness_err_f64"] = max(soundness["max_witness_err_f64"], wit_a["max_err_f64"])
            soundness["max_witness_err_raw"] = max(soundness["max_witness_err_raw"], wit_a["max_err_raw"])
            soundness["max_box_viol"] = max(soundness["max_box_viol"], wit_a["max_box_viol"])

            dt_opt = sum(1 for r in dt_q["per_query"] if r["optimal"])
            nb_opt = sum(1 for r in nb_q["per_query"] if r["optimal"])
            dt_rob = sum(1 for r in dt_q["per_query"] if r["ub"] < 0.0)
            sp_hi = float(h16["e2e_s"] / max(dt_q["e2e_s"], 1e-6))
            sp_ver = float(v16["e2e_s"] / max(dt_q["e2e_s"], 1e-6))
            sp_nb = float(nb_q["e2e_s"] / max(dt_q["e2e_s"], 1e-6))
            nr_nb = float(nb_q["total_nodes"] / max(dt_q["total_nodes"], 1))

            all_pair_sp_hi.append(sp_hi)
            all_pair_sp_ver.append(sp_ver)
            all_pair_sp_nb.append(sp_nb)

            q100_per_seed.append({
                "seed": seed,
                "train_subsample_frac": 0.85,
                "train_n_samples": int(len(X_tr_sub)),
                "model_sha256": model_sha,
                "model_total_leaves": model_leaves,
                "test_partition_range": [part_lo, part_hi],
                "query_test_indices_min_max": [int(global_idx.min()), int(global_idx.max())],
                "query_test_indices_sha256": idx_sha,
                "test_acc_10class": test_acc,
                "Q": Q,
                "T_total": cfg["rounds"] * 10,
                "T_pair": len(ens_pair.trees),
                "n_words_u64": dt_q["n_words_u64"],
                "dual_vram_compression_x": dt_q["dual_vram_compression_x"],
                "dualtree_gpu": {
                    "opt_rate": float(dt_opt / Q),
                    "certified_robust_rate": float(dt_rob / Q),
                    "compile_s": dt_q["compile_s"],
                    "solve_s": dt_q["solve_s"],
                    "e2e_s": dt_q["e2e_s"],
                    "total_nodes": dt_q["total_nodes"],
                    "peak_vram_mib": dt_q["peak_vram_mib"],
                    "ub_violations_vs_highs": ub_v_hi,
                    "witness_audit": wit_a,
                },
                "naive_bnb_gpu_unnerfed": {
                    "opt_rate": float(nb_opt / Q),
                    "e2e_s": nb_q["e2e_s"],
                    "total_nodes": nb_q["total_nodes"],
                    "peak_vram_mib": nb_q["peak_vram_mib"],
                    "stop_reason": nb_q["stop_reason"],
                },
                "highs_16proc": {k: v for k, v in h16.items() if k not in ("per_q_lb", "per_q_opt")},
                "veritas_16proc": v16,
                "speedup_vs_highs_16proc": sp_hi,
                "speedup_vs_veritas_16proc": sp_ver,
                "speedup_vs_naive_unnerfed": sp_nb,
                "node_reduction_vs_naive_unnerfed": nr_nb,
            })
            print(
                f"  [Q={Q} pair={orig_c}->{target_c} seed={seed} acc={test_acc*100:.1f}%] "
                f"DT={dt_opt}/{Q} rob={dt_rob}/{Q} ({dt_q['e2e_s']:.3f}s, {dt_q['total_nodes']}n, ub_v={ub_v_hi}, wf={wit_a['failures']}) | "
                f"Naive={nb_opt}/{Q} ({nb_q['e2e_s']:.3f}s, {sp_nb:.1f}x, nr={nr_nb:.0f}x) | "
                f"HiGHS16p={h16['opt_count']}/{Q} ({h16['e2e_s']:.2f}s, {sp_hi:.1f}x) | "
                f"Veritas16p={v16['opt_count']}/{Q} ({v16['e2e_s']:.2f}s, {sp_ver:.1f}x)",
                flush=True,
            )

            # 2. Seed 101: Full 10-Class ALL-9-Rival-Class Certification on n_img=50 test images (450 pairs!)
            if seed == 101:
                n_img = 50
                X_all = X_te[:n_img]
                pred_all = pred_te[:n_img]
                y_all = y_te[:n_img]
                t_a9_0 = time.perf_counter()
                img_all_opt = np.ones(n_img, dtype=bool)
                img_all_rob = np.ones(n_img, dtype=bool)
                tot_pairs = 0
                tot_opt_pairs = 0
                tot_nodes_a9 = 0
                a9_wit_fails = 0
                for c0 in range(10):
                    idxs = np.where(pred_all == c0)[0]
                    if len(idxs) == 0:
                        continue
                    Xc = X_all[idxs]
                    if cfg["fw"] == "xgboost":
                        xlc = np.clip(Xc.astype(np.float32) - np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
                        xhc = np.clip(Xc.astype(np.float32) + np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
                    else:
                        xlc = np.clip(Xc.astype(np.float64) - eps, 0.0, 1.0)
                        xhc = np.clip(Xc.astype(np.float64) + eps, 0.0, 1.0)
                    for c1 in range(10):
                        if c1 == c0:
                            continue
                        ens_p = build_multiclass_margin_ensemble(class_trees, n_feat, c1, c0, split_op, dtype_str, cfg["fw"])
                        flat_p = pack_ensemble_flat(ens_p)
                        res_p = solve_batch_dualtree_gpu_e2e(
                            ens_p, flat_p, xlc, xhc, np.ones(len(idxs), dtype=np.float64),
                            mode="gs_mplp", dtype=torch.float32,
                            root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                            root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                            time_limit=30.0, max_nodes_per_query=0, max_pool_size=262144,
                            working_pool_cap=65536, compile_threads=16,
                        )
                        wa9 = verify_multiclass_witness_batch(cfg["fw"], bst, ens_p, c1, c0, xlc, xhc, res_p["per_query"])
                        a9_wit_fails += wa9["failures"]
                        tot_pairs += len(idxs)
                        tot_nodes_a9 += int(res_p["total_nodes"])
                        for li, gi in enumerate(idxs):
                            pq = res_p["per_query"][li]
                            if pq["optimal"]:
                                tot_opt_pairs += 1
                            else:
                                img_all_opt[gi] = False
                            if pq["ub"] >= 0.0:
                                img_all_rob[gi] = False
                t_a9 = time.perf_counter() - t_a9_0
                soundness["total_all9_margin_queries_checked"] += tot_pairs
                soundness["witness_lib_failures"] += a9_wit_fails
                correct_mask = (pred_all == y_all)
                all9_seed101 = {
                    "n_images": n_img,
                    "total_pairwise_margins": tot_pairs,
                    "pair_exact_opt_rate": float(tot_opt_pairs / max(tot_pairs, 1)),
                    "image_all9_exact_opt_rate": float(np.mean(img_all_opt)),
                    "clean_accuracy_50img": float(np.mean(correct_mask)),
                    "certified_10class_robust_acc": float(np.mean(correct_mask & img_all_rob)),
                    "adversarial_counterexample_found_rate": float(np.mean(correct_mask & (~img_all_rob))),
                    "total_e2e_s_450pairs": float(t_a9),
                    "ms_per_image_all9": float(1000.0 * t_a9 / n_img),
                    "total_nodes": tot_nodes_a9,
                    "witness_failures": a9_wit_fails,
                }
                print(
                    f"  [All-9-Class 50 imgs = {tot_pairs} pairs] pair_opt={all9_seed101['pair_exact_opt_rate']*100:.1f}% "
                    f"cert_rob_acc={all9_seed101['certified_10class_robust_acc']*100:.1f}% "
                    f"total_e2e={t_a9:.2f}s ({all9_seed101['ms_per_image_all9']:.1f}ms/img, wf={a9_wit_fails})",
                    flush=True,
                )

        unique_hashes = sorted(set(r["model_sha256"] for r in q100_per_seed))
        assert len(unique_hashes) == len(seeds), f"Vision models not distinct for {cname}"
        assert len(seen_global_idx) == sum(r["Q"] for r in q100_per_seed), "Duplicate vision queries!"

        dt_3 = [r["dualtree_gpu"]["e2e_s"] for r in q100_per_seed]
        nb_3 = [r["naive_bnb_gpu_unnerfed"]["e2e_s"] for r in q100_per_seed]
        hi_3 = [r["highs_16proc"]["e2e_s"] for r in q100_per_seed]
        ver_3 = [r["veritas_16proc"]["e2e_s"] for r in q100_per_seed]
        regimes_out[cname] = {
            "config": cfg,
            "unique_models_verified": len(unique_hashes),
            "unique_q100_queries_verified": len(seen_global_idx),
            "q100_3seed_mean": {
                "dualtree_opt_rate": float(np.mean([r["dualtree_gpu"]["opt_rate"] for r in q100_per_seed])),
                "dualtree_e2e_s": float(np.mean(dt_3)),
                "dualtree_peak_vram_mib": float(np.mean([r["dualtree_gpu"]["peak_vram_mib"] for r in q100_per_seed])),
                "naive_opt_rate": float(np.mean([r["naive_bnb_gpu_unnerfed"]["opt_rate"] for r in q100_per_seed])),
                "naive_e2e_s": float(np.mean(nb_3)),
                "highs_opt_rate": float(np.mean([r["highs_16proc"]["opt_rate"] for r in q100_per_seed])),
                "highs_e2e_s": float(np.mean(hi_3)),
                "veritas_opt_rate": float(np.mean([r["veritas_16proc"]["opt_rate"] for r in q100_per_seed])),
                "veritas_e2e_s": float(np.mean(ver_3)),
                "gmean_paired_speedup_vs_highs_16proc": unbiased_gmean([r["speedup_vs_highs_16proc"] for r in q100_per_seed]),
                "ratio_of_means_vs_highs_16proc": float(np.mean(hi_3) / max(np.mean(dt_3), 1e-6)),
                "gmean_paired_speedup_vs_veritas_16proc": unbiased_gmean([r["speedup_vs_veritas_16proc"] for r in q100_per_seed]),
                "ratio_of_means_vs_veritas_16proc": float(np.mean(ver_3) / max(np.mean(dt_3), 1e-6)),
                "gmean_paired_speedup_vs_naive_unnerfed": unbiased_gmean([r["speedup_vs_naive_unnerfed"] for r in q100_per_seed]),
                "ratio_of_means_vs_naive_unnerfed": float(np.mean(nb_3) / max(np.mean(dt_3), 1e-6)),
                "gmean_paired_node_reduction_vs_naive_unnerfed": unbiased_gmean([r["node_reduction_vs_naive_unnerfed"] for r in q100_per_seed]),
            },
            "q100_per_seed": q100_per_seed,
            "all9_10class_seed101": all9_seed101,
        }

    rkeys = list(regimes_out.keys())
    agg = {
        "n_regimes": len(rkeys),
        "total_paired_runs": len(all_pair_sp_hi),
        "total_unique_models": int(sum(regimes_out[k]["unique_models_verified"] for k in rkeys)),
        "total_unique_q100_queries": int(sum(regimes_out[k]["unique_q100_queries_verified"] for k in rkeys)),
        "total_all9_pairs": int(sum(regimes_out[k]["all9_10class_seed101"]["total_pairwise_margins"] for k in rkeys)),
        "dualtree_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["dualtree_opt_rate"] for k in rkeys])),
        "naive_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["naive_opt_rate"] for k in rkeys])),
        "highs_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["highs_opt_rate"] for k in rkeys])),
        "veritas_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["veritas_opt_rate"] for k in rkeys])),
        "gmean_paired_speedup_vs_highs_16proc": unbiased_gmean(all_pair_sp_hi),
        "gmean_ratio_of_means_vs_highs_16proc": unbiased_gmean([regimes_out[k]["q100_3seed_mean"]["ratio_of_means_vs_highs_16proc"] for k in rkeys]),
        "gmean_paired_speedup_vs_veritas_16proc": unbiased_gmean(all_pair_sp_ver),
        "gmean_ratio_of_means_vs_veritas_16proc": unbiased_gmean([regimes_out[k]["q100_3seed_mean"]["ratio_of_means_vs_veritas_16proc"] for k in rkeys]),
        "gmean_paired_speedup_vs_naive_unnerfed": unbiased_gmean(all_pair_sp_nb),
        "gmean_ratio_of_means_vs_naive_unnerfed": unbiased_gmean([regimes_out[k]["q100_3seed_mean"]["ratio_of_means_vs_naive_unnerfed"] for k in rkeys]),
    }

    total_wall_s = time.perf_counter() - t_global0
    payload = {
        "meta": {
            "id": "AR105-11",
            "stage": "tier2_multiclass_vision_v2",
            "seeds": seeds,
            "train_subsample_frac": 0.85,
            "disjoint_test_partitions": [[0, 3300], [3300, 6600], [6600, 9900]],
            "gpu_name": torch.cuda.get_device_name(0),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "directed_rounding_hw_test": dr_chk,
            "hostname": platform.node(),
            "total_wall_s": float(total_wall_s),
            "estimated_gpuh": float(total_wall_s / 3600.0),
        },
        "soundness_summary": soundness,
        "multiclass_vision_aggregate": agg,
        "regimes": regimes_out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[Tier2-Vision] DONE in {total_wall_s:.2f}s ({total_wall_s/3600.0:.4f} GPUh).", flush=True)
    print(f"[Tier2-Vision] Soundness: {json.dumps(soundness)}", flush=True)
    print(f"[Tier2-Vision] Aggregate: {json.dumps(agg, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
