"""
run_stage0a_dualtree.py — Complete Stage-0a Evaluation Suite for AR105-11 (DualTree-GPU).

Implements ALL Gate-1 Anti-HOLD & External Review #79 P0 requirements:
  - [Anti-HOLD #1] Fast C++17+OpenMP query compiler (dualtree_compiler.cpp) reducing Q=100
                   compile_s from ~16s to ~10-30ms; ALL tables report BOTH solve_s AND full
                   end-to-end e2e_s = compile_s + h2d_s + solve_s symmetrically across all arms.
  - [Anti-HOLD #2] Fair Q=100 CPU batch steelman: 16-process parallel HiGHS (16 x 1-thread)
                   AND 16-process parallel C++ dtai-veritas on ALL Q=100 queries.
  - [Anti-HOLD #3] Symmetric exact stopping tolerance abs_gap=1e-6 across DualTree-GPU,
                   NaiveBnB-GPU, and HiGHS (mip_abs_gap=1e-6, mip_rel_gap=1e-9); zero-byte
                   freeze on part0_dualtree_checks.json.
  - [G30 / P0-1..5] Locked primary method DualTree-GPU (Hard Batch-Parallel Compact Local-Bin
                    GS-MPLP, FP32 inner + fresh FP64 __dadd_ru soundness certificate, 2^5 root
                    fanout for N=1); strictly separates WDBC (G27 guardrail) from main frontier
                    datasets (Spambase, LIBSVM ijcnn1, LIBSVM covtype) across XGBoost + LightGBM
                    and 3 independent training seeds [42, 43, 44] x Q=100 queries.
"""
from __future__ import annotations

import argparse
import bz2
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
from scipy import stats as sp_stats
from sklearn.datasets import load_breast_cancer, load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Shared harness integration (TOKEN / G20 / G33 compliance)
try:
    _common_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "common"))
    if os.path.isdir(_common_dir) and _common_dir not in sys.path:
        sys.path.insert(0, _common_dir)
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from dualtree_core import (
    EnsembleData,
    compile_query,
    eval_ensemble_exact,
    extract_lightgbm_ensemble,
    extract_xgboost_ensemble,
    pack_ensemble_flat,
    solve_kantchelian_highs,
)
from dualtree_gpu import (
    get_compiler_ext,
    get_dualtree_ext,
    solve_batch_dualtree_gpu_e2e,
)
from baselines_and_steelmen import (
    build_veritas_addtree,
    solve_gpu_pdhg_batched_block_diag,
    solve_highs_batch_parallel,
    solve_veritas_batch_parallel,
    solve_veritas_query,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ABS_GAP_SYM = 1e-6


# =============================================================================
# Dataset Loaders (100% Real Ungated Public Datasets)
# =============================================================================

_DS_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def load_raw_dataset(ds_name: str, data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    if ds_name in _DS_CACHE:
        return _DS_CACHE[ds_name]

    if ds_name == "wdbc":
        X, y = load_breast_cancer(return_X_y=True)
        X = X.astype(np.float64)
        y = (y > 0).astype(np.int32)
    elif ds_name == "spambase":
        arr = np.loadtxt(os.path.join(data_dir, "spambase.data"), delimiter=",", dtype=np.float64)
        X, y = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
    elif ds_name == "ijcnn1":
        path = os.path.join(data_dir, "ijcnn1.bz2")
        with bz2.open(path, "rb") as f:
            X_sp, y_raw = load_svmlight_file(f, n_features=22)
        X = X_sp.toarray().astype(np.float64)
        y = (y_raw > 0).astype(np.int32)
    elif ds_name == "covtype":
        path = os.path.join(data_dir, "covtype.libsvm.binary.scale.bz2")
        with bz2.open(path, "rb") as f:
            X_sp, y_raw = load_svmlight_file(f, n_features=54)
        X = X_sp.toarray().astype(np.float64)
        # covtype.libsvm.binary labels are {1, 2}
        y = (y_raw > 1.5).astype(np.int32)
    else:
        raise ValueError(f"Unknown dataset: {ds_name}")

    _DS_CACHE[ds_name] = (X, y)
    return X, y


def get_dataset_split(ds_name: str, data_dir: str, seed: int, dtype_str: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = load_raw_dataset(ds_name, data_dir)
    if ds_name == "covtype":
        # Stratified 50k train / 2k test split for fast repeatable multi-seed training
        X_sub, _, y_sub, _ = train_test_split(X, y, train_size=52000, random_state=seed, stratify=y)
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=2000, random_state=seed, stratify=y_sub)
    elif ds_name == "ijcnn1":
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=2000, random_state=seed, stratify=y)
    elif ds_name == "wdbc":
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=142, random_state=seed, stratify=y)
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)

    scaler = MinMaxScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), 0.0, 1.0)
    X_te_s = np.clip(scaler.transform(X_te), 0.0, 1.0)
    dt = np.float32 if dtype_str == "float32" else np.float64
    return X_tr_s.astype(dt), y_tr.astype(np.int32), X_te_s.astype(dt), y_te.astype(np.int32)


def train_and_extract(
    framework: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_trees: int,
    max_depth: int,
    seed: int,
) -> Tuple[object, EnsembleData]:
    if framework == "xgboost":
        dtr = xgb.DMatrix(X_tr.astype(np.float32), label=y_tr)
        params = {
            "max_depth": int(max_depth),
            "eta": 0.1,
            "objective": "binary:logistic",
            "base_score": 0.5,
            "eval_metric": "logloss",
            "seed": int(seed),
            "nthread": 16,
            "tree_method": "hist",
        }
        bst = xgb.train(params, dtr, num_boost_round=int(n_trees))
        ens = extract_xgboost_ensemble(bst, n_features=X_tr.shape[1])
        return bst, ens
    elif framework == "lightgbm":
        dtr = lgb.Dataset(X_tr.astype(np.float64), label=y_tr, free_raw_data=False)
        params = {
            "objective": "binary",
            "learning_rate": 0.1,
            "max_depth": int(max_depth),
            "num_leaves": min(2 ** int(max_depth), 63 if max_depth <= 6 else 127),
            "min_data_in_leaf": 10,
            "seed": int(seed),
            "feature_fraction_seed": int(seed),
            "bagging_seed": int(seed),
            "data_random_seed": int(seed),
            "num_threads": 16,
            "verbose": -1,
            "deterministic": True,
        }
        bst = lgb.train(params, dtr, num_boost_round=int(n_trees))
        ens = extract_lightgbm_ensemble(bst, n_features=X_tr.shape[1])
        return bst, ens
    else:
        raise ValueError(f"Unknown framework: {framework}")


def verify_model_extraction(framework: str, bst, ens: EnsembleData, X_te: np.ndarray) -> Dict:
    """Bit-exact check of our extracted ensemble AND Veritas AddTree vs unmodified library predictor."""
    m64, m32 = eval_ensemble_exact(ens, X_te)
    at_pos = build_veritas_addtree(ens, sign=1.0)
    ver_pred = at_pos.eval(X_te.astype(np.float64)).ravel() + ens.base_margin
    ver_err_f64 = float(np.max(np.abs(ver_pred - m64)))

    if framework == "xgboost":
        raw_pred = bst.predict(xgb.DMatrix(X_te.astype(np.float32)), output_margin=True)
        lib_err = float(np.max(np.abs(m32 - raw_pred)))
        assert lib_err == 0.0, f"XGBoost f32 extraction mismatch: {lib_err}"
    else:
        raw_pred = bst.predict(X_te.astype(np.float64), raw_score=True)
        lib_err = float(np.max(np.abs(m64 - raw_pred)))
        assert lib_err <= 1e-11, f"LightGBM f64 extraction mismatch: {lib_err}"
    assert ver_err_f64 <= 1e-11, f"Veritas f64 mismatch: {ver_err_f64}"
    return {"lib_extract_max_err": lib_err, "veritas_f64_max_err": ver_err_f64}


def verify_witness_batch_against_raw_lib(
    framework: str,
    bst,
    ens: EnsembleData,
    x_lo_batch: np.ndarray,
    x_hi_batch: np.ndarray,
    signs_batch: np.ndarray,
    per_query_res: List[Dict],
) -> Dict:
    """
    Directly evaluate EVERY returned concrete witness x through the unmodified XGBoost/LightGBM
    library predictor and check exact box containment and |F_raw(x) - LB| <= 1e-12.
    """
    Q = len(per_query_res)
    is_f32 = (framework == "xgboost")
    X_wit = np.vstack([r["witness_x"] for r in per_query_res])
    x_lo_c = x_lo_batch.astype(np.float32 if is_f32 else np.float64)
    x_hi_c = x_hi_batch.astype(np.float32 if is_f32 else np.float64)

    box_viol_lo = float(np.max(np.maximum(0.0, x_lo_c - X_wit)))
    box_viol_hi = float(np.max(np.maximum(0.0, X_wit - x_hi_c)))
    max_box_viol = max(box_viol_lo, box_viol_hi)

    reported_lb64 = np.array(
        [r["lb"] + float(signs_batch[q]) * ens.base_margin for q, r in enumerate(per_query_res)],
        dtype=np.float64,
    )

    if framework == "xgboost":
        dmat = xgb.DMatrix(X_wit.astype(np.float32))
        raw_f32 = bst.predict(dmat, output_margin=True)
        pred_leaves = bst.predict(dmat, pred_leaf=True).astype(np.int32)
        xgb64 = np.full(Q, ens.base_margin, dtype=np.float64)
        xgb32 = np.full(Q, np.float32(ens.base_margin), dtype=np.float32)
        for t, tr in enumerate(ens.trees):
            lv = tr.leaf_value[pred_leaves[:, t]]
            xgb64 += lv
            xgb32 = xgb32 + lv.astype(np.float32)
        signed_xgb64 = signs_batch * xgb64
        signed_raw32 = signs_batch * raw_f32.astype(np.float64)
        signed_lb32 = (signs_batch.astype(np.float32) * xgb32).astype(np.float64)
        err_f64 = np.abs(signed_xgb64 - reported_lb64)
        err_f32_raw = np.abs(signed_raw32 - signed_lb32)
        fails = int(np.sum((err_f64 > 1e-12) | (err_f32_raw > 1e-6))) + (Q if max_box_viol > 0.0 else 0)
        return {
            "n_checked": Q,
            "failures": fails,
            "max_err_f64": float(np.max(err_f64)),
            "max_err_raw_f32": float(np.max(err_f32_raw)),
            "max_box_viol": float(max_box_viol),
        }
    else:
        raw_f64 = bst.predict(X_wit.astype(np.float64), raw_score=True)
        signed_raw64 = signs_batch * raw_f64
        err_f64 = np.abs(signed_raw64 - reported_lb64)
        fails = int(np.sum(err_f64 > 1e-11)) + (Q if max_box_viol > 0.0 else 0)
        return {
            "n_checked": Q,
            "failures": fails,
            "max_err_f64": float(np.max(err_f64)),
            "max_err_raw_f32": 0.0,
            "max_box_viol": float(max_box_viol),
        }


def make_query_boxes(ens: EnsembleData, X_te: np.ndarray, eps: float, n_queries: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Q = min(n_queries, len(X_te))
    X_sub = X_te[:Q]
    m64, _ = eval_ensemble_exact(ens, X_sub, sign=1.0)
    signs = np.where(m64 > 0.0, -1.0, 1.0).astype(np.float64)
    if ens.thresh_dtype == "float32":
        x_lo = np.clip(X_sub.astype(np.float32) - np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
        x_hi = np.clip(X_sub.astype(np.float32) + np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
    else:
        x_lo = np.clip(X_sub.astype(np.float64) - float(eps), 0.0, 1.0)
        x_hi = np.clip(X_sub.astype(np.float64) + float(eps), 0.0, 1.0)
    return x_lo, x_hi, signs


def shifted_gmean(vals: List[float], shift: float = 1e-3) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr + shift))) - shift)


def bootstrap_ci_median(vals: List[float], n_boot: int = 2000, seed: int = 123) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return v, v
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/qll/ar-exp/AR105-11/data")
    parser.add_argument("--out", default="/root/qll/ar-exp/AR105-11/results/stage0a_dualtree_results.json")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke & eps calibration check")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    print("[Stage-0a] Loading CUDA + C++17/OpenMP extensions...", flush=True)
    ext = get_dualtree_ext()
    _ = get_compiler_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    print(f"[Stage-0a] Hardware FP64 directed rounding: {dr_chk}", flush=True)
    assert dr_chk == [1.0, 1.0, 3.0]

    # Warm up CUDA + C++ OpenMP compiler + HiGHS + Veritas
    X_w_tr, y_w_tr, X_w_te, _ = get_dataset_split("wdbc", args.data_dir, seed=42, dtype_str="float32")
    bst_w, ens_w = train_and_extract("xgboost", X_w_tr, y_w_tr, n_trees=20, max_depth=4, seed=42)
    flat_w = pack_ensemble_flat(ens_w)
    xlo_w, xhi_w, sgn_w = make_query_boxes(ens_w, X_w_te, eps=0.05, n_queries=4)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="gs_mplp", tol=ABS_GAP_SYM)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="naive_bnb", tol=ABS_GAP_SYM)
    torch.cuda.synchronize()
    print("[Stage-0a] Warm-up complete!", flush=True)

    if args.smoke:
        # Smoke: verify C++ compiler speed, LightGBM exactness, and calibrate ijcnn1/covtype eps!
        configs = [
            {"name": "spambase_xgb_T200_d6_eps0p05", "role": "main_frontier", "ds": "spambase", "fw": "xgboost", "T": 200, "d": 6, "eps": 0.05},
            {"name": "spambase_lgb_T200_d6_eps0p05", "role": "main_frontier", "ds": "spambase", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.05},
            {"name": "ijcnn1_xgb_T200_d6_eps0p08", "role": "main_frontier", "ds": "ijcnn1", "fw": "xgboost", "T": 200, "d": 6, "eps": 0.08},
            {"name": "ijcnn1_lgb_T200_d6_eps0p08", "role": "main_frontier", "ds": "ijcnn1", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.08},
            {"name": "covtype_xgb_T300_d6_eps0p06", "role": "main_frontier", "ds": "covtype", "fw": "xgboost", "T": 300, "d": 6, "eps": 0.06},
            {"name": "covtype_lgb_T200_d6_eps0p06", "role": "main_frontier", "ds": "covtype", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.06},
        ]
        seeds = [42]
        Q_batch = 100
        highs_tl_q100 = 3.0
        veritas_tl_q100 = 2.0
        n1_count = 3
        n1_tl = 5.0
    else:
        configs = [
            # G27 Easy-Query Zero-Harm Guardrail (explicitly excluded from main speedup mean)
            {"name": "wdbc_xgb_T100_d6_eps0p10", "role": "g27_guardrail", "ds": "wdbc", "fw": "xgboost", "T": 100, "d": 6, "eps": 0.10},
            {"name": "wdbc_lgb_T100_d6_eps0p10", "role": "g27_guardrail", "ds": "wdbc", "fw": "lightgbm", "T": 100, "d": 6, "eps": 0.10},
            # Main Frontier Suite: Spambase, LIBSVM ijcnn1, LIBSVM covtype across XGBoost & LightGBM
            {"name": "spambase_xgb_T200_d6_eps0p05", "role": "main_frontier", "ds": "spambase", "fw": "xgboost", "T": 200, "d": 6, "eps": 0.05},
            {"name": "spambase_xgb_T100_d8_eps0p04", "role": "main_frontier", "ds": "spambase", "fw": "xgboost", "T": 100, "d": 8, "eps": 0.04},
            {"name": "spambase_lgb_T200_d6_eps0p05", "role": "main_frontier", "ds": "spambase", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.05},
            {"name": "ijcnn1_xgb_T200_d6_eps0p10", "role": "main_frontier", "ds": "ijcnn1", "fw": "xgboost", "T": 200, "d": 6, "eps": 0.10},
            {"name": "ijcnn1_lgb_T200_d6_eps0p08", "role": "main_frontier", "ds": "ijcnn1", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.08},
            {"name": "covtype_xgb_T300_d6_eps0p12", "role": "main_frontier", "ds": "covtype", "fw": "xgboost", "T": 300, "d": 6, "eps": 0.12},
            {"name": "covtype_lgb_T200_d6_eps0p06", "role": "main_frontier", "ds": "covtype", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.06},
        ]
        seeds = [42, 43, 44]
        Q_batch = 100
        highs_tl_q100 = 4.0
        veritas_tl_q100 = 2.5
        n1_count = 10
        n1_tl = 8.0

    soundness_global = {
        "total_q100_queries_checked": 0,
        "total_n1_queries_checked": 0,
        "ub_violations_vs_highs": 0,
        "witness_lib_failures": 0,
        "max_witness_err_f64": 0.0,
        "max_witness_err_raw_f32": 0.0,
        "max_box_viol": 0.0,
    }

    all_results = {}

    for cfg in configs:
        cname = cfg["name"]
        print(f"\n==================== {cname} [{cfg['role']}] ====================", flush=True)
        seed_q100_records = []
        n1_summary_seed42 = None
        pdhg_seed42 = None

        for seed in seeds:
            dtype_str = "float32" if cfg["fw"] == "xgboost" else "float64"
            X_tr, y_tr, X_te, _ = get_dataset_split(cfg["ds"], args.data_dir, seed=seed, dtype_str=dtype_str)
            bst, ens = train_and_extract(cfg["fw"], X_tr, y_tr, n_trees=cfg["T"], max_depth=cfg["d"], seed=seed)
            ext_audit = verify_model_extraction(cfg["fw"], bst, ens, X_te[:200])
            flat_ens = pack_ensemble_flat(ens)

            x_lo, x_hi, signs = make_query_boxes(ens, X_te, eps=cfg["eps"], n_queries=Q_batch)
            Q_actual = len(signs)
            boxes_tuple = [(x_lo[q], x_hi[q], float(signs[q])) for q in range(Q_actual)]

            # --- Table 1: Q=100 Multi-Query Batch Throughput (Full E2E!) ---
            dt_q100 = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                time_limit=30.0, max_pool_size=32768, compile_threads=16,
            )
            nb_q100 = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                time_limit=30.0, max_pool_size=32768, compile_threads=16,
            )
            # Fair 16-process HiGHS (16 x 1t) on ALL Q=100 queries!
            h16p_q100 = solve_highs_batch_parallel(
                ens, boxes_tuple, time_limit_per_query=highs_tl_q100, n_workers=16, abs_gap=ABS_GAP_SYM
            )
            # Fair 16-process C++ Veritas on ALL Q=100 queries!
            ver16_q100 = solve_veritas_batch_parallel(
                ens, boxes_tuple, time_limit_per_query=veritas_tl_q100, n_workers=16
            )

            # Soundness + unmodified library witness audit across ALL Q=100 queries!
            wit_audit = verify_witness_batch_against_raw_lib(
                cfg["fw"], bst, ens, x_lo, x_hi, signs, dt_q100["per_query"]
            )
            ub_viols = 0
            for q in range(Q_actual):
                dt_ub_q = dt_q100["per_query"][q]["ub"]
                h_lb_q = h16p_q100["per_q_lb"][q]
                if math.isfinite(h_lb_q) and dt_ub_q < h_lb_q - 1e-11:
                    ub_viols += 1
                    print(f"  [SOUNDNESS VIOLATION!] {cname} seed={seed} q={q}: dt_ub={dt_ub_q} < highs_lb={h_lb_q}", flush=True)

            soundness_global["total_q100_queries_checked"] += Q_actual
            soundness_global["ub_violations_vs_highs"] += ub_viols
            soundness_global["witness_lib_failures"] += wit_audit["failures"]
            soundness_global["max_witness_err_f64"] = max(soundness_global["max_witness_err_f64"], wit_audit["max_err_f64"])
            soundness_global["max_witness_err_raw_f32"] = max(soundness_global["max_witness_err_raw_f32"], wit_audit["max_err_raw_f32"])
            soundness_global["max_box_viol"] = max(soundness_global["max_box_viol"], wit_audit["max_box_viol"])

            dt_opt_cnt = sum(1 for r in dt_q100["per_query"] if r["optimal"])
            nb_opt_cnt = sum(1 for r in nb_q100["per_query"] if r["optimal"])

            # Veto-1a Block-Diagonal GPU-PDHG on seed 42
            if seed == 42:
                t_c_pdhg0 = time.perf_counter()
                cqs_pdhg = [compile_query(ens, x_lo[q], x_hi[q], sign=float(signs[q])) for q in range(Q_actual)]
                t_c_pdhg = time.perf_counter() - t_c_pdhg0
                pdhg_res = solve_gpu_pdhg_batched_block_diag(cqs_pdhg, max_iters=1500, tol=1e-4, dtype=torch.float64)
                pdhg_seed42 = {
                    "Q": Q_actual,
                    "converged": pdhg_res["converged"],
                    "solve_s": pdhg_res["solve_s"],
                    "build_s": pdhg_res["build_s"],
                    "total_s_no_compile": pdhg_res["total_s"],
                    "e2e_s_with_py_compile": float(t_c_pdhg + pdhg_res["total_s"]),
                    "peak_vram_mib": pdhg_res["peak_vram_mib"],
                    "n_vars": pdhg_res["n_vars"],
                    "n_rows": pdhg_res["n_rows"],
                    "n_nnz": pdhg_res["n_nnz"],
                }

            rec_seed = {
                "seed": seed,
                "Q": Q_actual,
                "extract_audit": ext_audit,
                "n_words_u64": dt_q100["n_words_u64"],
                "max_leaves": dt_q100["max_leaves"],
                "dual_vram_compression_x": dt_q100["dual_vram_compression_x"],
                "dualtree_gpu_q100": {
                    "opt_count": dt_opt_cnt,
                    "opt_rate": float(dt_opt_cnt / Q_actual),
                    "compile_s": dt_q100["compile_s"],
                    "h2d_s": dt_q100["h2d_s"],
                    "solve_s": dt_q100["solve_s"],
                    "e2e_s": dt_q100["e2e_s"],
                    "ms_per_query_solve": float(1000.0 * dt_q100["solve_s"] / Q_actual),
                    "ms_per_query_e2e": float(1000.0 * dt_q100["e2e_s"] / Q_actual),
                    "median_gap": float(np.median([r["gap"] for r in dt_q100["per_query"]])),
                    "total_nodes": dt_q100["total_nodes"],
                    "peak_vram_mib": dt_q100["peak_vram_mib"],
                    "ub_violations_vs_highs": ub_viols,
                    "witness_audit": wit_audit,
                },
                "veto1b_naive_bnb_gpu_q100": {
                    "opt_count": nb_opt_cnt,
                    "opt_rate": float(nb_opt_cnt / Q_actual),
                    "compile_s": nb_q100["compile_s"],
                    "solve_s": nb_q100["solve_s"],
                    "e2e_s": nb_q100["e2e_s"],
                    "ms_per_query_e2e": float(1000.0 * nb_q100["e2e_s"] / Q_actual),
                    "median_gap": float(np.median([r["gap"] for r in nb_q100["per_query"]])),
                    "total_nodes": nb_q100["total_nodes"],
                    "peak_vram_mib": nb_q100["peak_vram_mib"],
                },
                "highs_16proc_1t_q100": {
                    k: v for k, v in h16p_q100.items() if k not in ("per_q_lb", "per_q_opt")
                },
                "veritas_16proc_q100": ver16_q100,
                "speedup_e2e_vs_highs_16proc": float(h16p_q100["e2e_s"] / max(dt_q100["e2e_s"], 1e-6)),
                "speedup_e2e_vs_veritas_16proc": float(ver16_q100["e2e_s"] / max(dt_q100["e2e_s"], 1e-6)),
            }
            seed_q100_records.append(rec_seed)
            print(
                f"  [Q={Q_actual} seed={seed} W={dt_q100['n_words_u64']} comp={dt_q100['dual_vram_compression_x']:.1f}x] "
                f"DT-GPU: {dt_opt_cnt}/{Q_actual} comp={dt_q100['compile_s']*1000:.1f}ms solve={dt_q100['solve_s']:.3f}s "
                f"e2e={dt_q100['e2e_s']:.3f}s ({dt_q100['peak_vram_mib']:.0f}MiB, wit_fail={wit_audit['failures']}, ub_viol={ub_viols}) | "
                f"NaiveGPU: {nb_opt_cnt}/{Q_actual} e2e={nb_q100['e2e_s']:.3f}s | "
                f"HiGHS-16proc: {h16p_q100['opt_count']}/{Q_actual} e2e={h16p_q100['e2e_s']:.2f}s ({rec_seed['speedup_e2e_vs_highs_16proc']:.1f}x) | "
                f"Veritas-16proc: {ver16_q100['opt_count']}/{Q_actual} e2e={ver16_q100['e2e_s']:.2f}s ({rec_seed['speedup_e2e_vs_veritas_16proc']:.1f}x)",
                flush=True,
            )

            # --- Table 2: N=1 Single-Query Latency (seed 42, n=n1_count queries) ---
            if seed == 42:
                at_pos = build_veritas_addtree(ens, sign=1.0)
                at_neg = build_veritas_addtree(ens, sign=-1.0)
                is_f32_flag = (cfg["fw"] == "xgboost")
                n1_rows = []
                for qi in range(min(n1_count, Q_actual)):
                    xl1 = x_lo[qi:qi + 1]
                    xh1 = x_hi[qi:qi + 1]
                    sg1 = signs[qi:qi + 1]
                    dt1 = solve_batch_dualtree_gpu_e2e(
                        ens, flat_ens, xl1, xh1, sg1,
                        mode="gs_mplp", dtype=torch.float32,
                        root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                        root_fanout_p=5, batch_size=1024, tol=ABS_GAP_SYM,
                        time_limit=n1_tl, max_pool_size=32768, compile_threads=1,
                    )
                    nb1 = solve_batch_dualtree_gpu_e2e(
                        ens, flat_ens, xl1, xh1, sg1,
                        mode="naive_bnb", dtype=torch.float32,
                        branch_mode=0, root_fanout_p=5, batch_size=1024, tol=ABS_GAP_SYM,
                        time_limit=n1_tl, max_pool_size=32768, compile_threads=1,
                    )
                    t_c0 = time.perf_counter()
                    cq1 = compile_query(ens, x_lo[qi], x_hi[qi], sign=float(signs[qi]))
                    t_c1 = time.perf_counter() - t_c0
                    h1 = solve_kantchelian_highs(cq1, mip=True, threads=1, time_limit=n1_tl, abs_gap=ABS_GAP_SYM, rel_gap=1e-9)
                    at_u = at_pos if signs[qi] > 0 else at_neg
                    v1 = solve_veritas_query(at_u, x_lo[qi], x_hi[qi], time_limit=n1_tl, is_f32=is_f32_flag)

                    soundness_global["total_n1_queries_checked"] += 1
                    if math.isfinite(h1["lb"]) and dt1["per_query"][0]["ub"] < h1["lb"] - 1e-11:
                        soundness_global["ub_violations_vs_highs"] += 1

                    n1_rows.append({
                        "q": qi,
                        "dt_opt": dt1["per_query"][0]["optimal"],
                        "dt_compile_s": dt1["compile_s"],
                        "dt_solve_s": dt1["solve_s"],
                        "dt_e2e_s": dt1["e2e_s"],
                        "dt_nodes": dt1["per_query"][0]["nodes"],
                        "dt_gap": dt1["per_query"][0]["gap"],
                        "nb_opt": nb1["per_query"][0]["optimal"],
                        "nb_e2e_s": nb1["e2e_s"],
                        "nb_nodes": nb1["per_query"][0]["nodes"],
                        "nb_gap": nb1["per_query"][0]["gap"],
                        "highs1t_opt": h1["optimal"],
                        "highs1t_solve_s": h1["solve_s"],
                        "highs1t_e2e_s": float(t_c1 + h1["total_s"]),
                        "highs1t_gap": h1["gap"],
                        "veritas_opt": v1["optimal"],
                        "veritas_e2e_s": v1["total_s"],
                        "veritas_gap": v1["gap"],
                    })

                dt_e2e_list = [r["dt_e2e_s"] for r in n1_rows]
                h1_e2e_list = [r["highs1t_e2e_s"] for r in n1_rows]
                v1_e2e_list = [r["veritas_e2e_s"] for r in n1_rows]
                nb_e2e_list = [r["nb_e2e_s"] for r in n1_rows]
                try:
                    w_stat_h, p_val_h = sp_stats.wilcoxon(h1_e2e_list, dt_e2e_list, alternative="greater")
                except Exception:
                    w_stat_h, p_val_h = 0.0, 1.0
                try:
                    w_stat_v, p_val_v = sp_stats.wilcoxon(v1_e2e_list, dt_e2e_list, alternative="greater")
                except Exception:
                    w_stat_v, p_val_v = 0.0, 1.0
                dt_ci = bootstrap_ci_median(dt_e2e_list)
                h1_ci = bootstrap_ci_median(h1_e2e_list)

                n1_summary_seed42 = {
                    "n": len(n1_rows),
                    "time_limit_s": n1_tl,
                    "dualtree_gpu_n1": {
                        "opt_rate": float(np.mean([r["dt_opt"] for r in n1_rows])),
                        "median_compile_ms": float(1000.0 * np.median([r["dt_compile_s"] for r in n1_rows])),
                        "median_solve_s": float(np.median([r["dt_solve_s"] for r in n1_rows])),
                        "median_e2e_s": float(np.median(dt_e2e_list)),
                        "gmean_e2e_s": shifted_gmean(dt_e2e_list),
                        "ci95_median_e2e_s": list(dt_ci),
                        "mean_nodes": float(np.mean([r["dt_nodes"] for r in n1_rows])),
                        "median_gap": float(np.median([r["dt_gap"] for r in n1_rows])),
                    },
                    "veto1b_naive_bnb_gpu_n1": {
                        "opt_rate": float(np.mean([r["nb_opt"] for r in n1_rows])),
                        "median_e2e_s": float(np.median(nb_e2e_list)),
                        "gmean_e2e_s": shifted_gmean(nb_e2e_list),
                        "mean_nodes": float(np.mean([r["nb_nodes"] for r in n1_rows])),
                        "median_gap": float(np.median([r["nb_gap"] for r in n1_rows])),
                    },
                    "highs_1t_n1": {
                        "opt_rate": float(np.mean([r["highs1t_opt"] for r in n1_rows])),
                        "median_solve_s": float(np.median([r["highs1t_solve_s"] for r in n1_rows])),
                        "median_e2e_s": float(np.median(h1_e2e_list)),
                        "gmean_e2e_s": shifted_gmean(h1_e2e_list),
                        "ci95_median_e2e_s": list(h1_ci),
                        "median_gap": float(np.median([r["highs1t_gap"] for r in n1_rows])),
                    },
                    "veritas_cpp_n1": {
                        "opt_rate": float(np.mean([r["veritas_opt"] for r in n1_rows])),
                        "median_e2e_s": float(np.median(v1_e2e_list)),
                        "gmean_e2e_s": shifted_gmean(v1_e2e_list),
                        "median_gap": float(np.median([r["veritas_gap"] for r in n1_rows])),
                    },
                    "wilcoxon_p_dt_faster_than_highs1t": float(p_val_h),
                    "wilcoxon_p_dt_faster_than_veritas": float(p_val_v),
                    "gmean_speedup_e2e_vs_highs1t": float(shifted_gmean(h1_e2e_list) / max(shifted_gmean(dt_e2e_list), 1e-6)),
                    "gmean_speedup_e2e_vs_veritas": float(shifted_gmean(v1_e2e_list) / max(shifted_gmean(dt_e2e_list), 1e-6)),
                    "gmean_speedup_e2e_vs_naive_gpu": float(shifted_gmean(nb_e2e_list) / max(shifted_gmean(dt_e2e_list), 1e-6)),
                    "rows": n1_rows,
                }
                print(
                    f"  [N=1 seed=42 n={len(n1_rows)}] "
                    f"DT: opt={n1_summary_seed42['dualtree_gpu_n1']['opt_rate']*100:.0f}% "
                    f"comp={n1_summary_seed42['dualtree_gpu_n1']['median_compile_ms']:.2f}ms "
                    f"med_e2e={n1_summary_seed42['dualtree_gpu_n1']['median_e2e_s']:.3f}s n={n1_summary_seed42['dualtree_gpu_n1']['mean_nodes']:.0f} | "
                    f"NaiveGPU: opt={n1_summary_seed42['veto1b_naive_bnb_gpu_n1']['opt_rate']*100:.0f}% "
                    f"med_e2e={n1_summary_seed42['veto1b_naive_bnb_gpu_n1']['median_e2e_s']:.3f}s n={n1_summary_seed42['veto1b_naive_bnb_gpu_n1']['mean_nodes']:.0f} | "
                    f"HiGHS-1t: opt={n1_summary_seed42['highs_1t_n1']['opt_rate']*100:.0f}% "
                    f"med_e2e={n1_summary_seed42['highs_1t_n1']['median_e2e_s']:.3f}s ({n1_summary_seed42['gmean_speedup_e2e_vs_highs1t']:.1f}x, p={p_val_h:.4g}) | "
                    f"Veritas: opt={n1_summary_seed42['veritas_cpp_n1']['opt_rate']*100:.0f}% "
                    f"med_e2e={n1_summary_seed42['veritas_cpp_n1']['median_e2e_s']:.3f}s",
                    flush=True,
                )

        # Aggregate across the 3 seeds for Q=100
        def _mean_q100(path_fn):
            vals = [path_fn(r) for r in seed_q100_records]
            return float(np.mean(vals))

        q100_agg = {
            "n_seeds": len(seed_q100_records),
            "total_queries_across_seeds": int(sum(r["Q"] for r in seed_q100_records)),
            "mean_compression_x": _mean_q100(lambda r: r["dual_vram_compression_x"]),
            "dualtree_gpu_q100_mean": {
                "opt_rate": _mean_q100(lambda r: r["dualtree_gpu_q100"]["opt_rate"]),
                "compile_s": _mean_q100(lambda r: r["dualtree_gpu_q100"]["compile_s"]),
                "solve_s": _mean_q100(lambda r: r["dualtree_gpu_q100"]["solve_s"]),
                "e2e_s": _mean_q100(lambda r: r["dualtree_gpu_q100"]["e2e_s"]),
                "ms_per_query_e2e": _mean_q100(lambda r: r["dualtree_gpu_q100"]["ms_per_query_e2e"]),
                "peak_vram_mib": _mean_q100(lambda r: r["dualtree_gpu_q100"]["peak_vram_mib"]),
            },
            "veto1b_naive_bnb_gpu_q100_mean": {
                "opt_rate": _mean_q100(lambda r: r["veto1b_naive_bnb_gpu_q100"]["opt_rate"]),
                "e2e_s": _mean_q100(lambda r: r["veto1b_naive_bnb_gpu_q100"]["e2e_s"]),
                "median_gap": _mean_q100(lambda r: r["veto1b_naive_bnb_gpu_q100"]["median_gap"]),
            },
            "highs_16proc_1t_q100_mean": {
                "opt_rate": _mean_q100(lambda r: r["highs_16proc_1t_q100"]["opt_rate"]),
                "e2e_s": _mean_q100(lambda r: r["highs_16proc_1t_q100"]["e2e_s"]),
                "ms_per_query": _mean_q100(lambda r: r["highs_16proc_1t_q100"]["ms_per_query"]),
            },
            "veritas_16proc_q100_mean": {
                "opt_rate": _mean_q100(lambda r: r["veritas_16proc_q100"]["opt_rate"]),
                "e2e_s": _mean_q100(lambda r: r["veritas_16proc_q100"]["e2e_s"]),
                "ms_per_query": _mean_q100(lambda r: r["veritas_16proc_q100"]["ms_per_query"]),
            },
            "mean_speedup_e2e_vs_highs_16proc": _mean_q100(lambda r: r["speedup_e2e_vs_highs_16proc"]),
            "mean_speedup_e2e_vs_veritas_16proc": _mean_q100(lambda r: r["speedup_e2e_vs_veritas_16proc"]),
        }

        all_results[cname] = {
            "config": cfg,
            "q100_3seed_summary": q100_agg,
            "q100_per_seed": seed_q100_records,
            "veto1a_gpu_pdhg_blockdiag_seed42": pdhg_seed42,
            "n1_seed42": n1_summary_seed42,
        }

    # Overall Main-Frontier vs G27-Guardrail aggregate (strictly excluding WDBC from main speedup!)
    main_cfgs = [k for k, v in all_results.items() if v["config"]["role"] == "main_frontier"]
    guard_cfgs = [k for k, v in all_results.items() if v["config"]["role"] == "g27_guardrail"]

    def _frontier_agg(keys: List[str]) -> Dict:
        if not keys:
            return {}
        dt_rates = [all_results[k]["q100_3seed_summary"]["dualtree_gpu_q100_mean"]["opt_rate"] for k in keys]
        nb_rates = [all_results[k]["q100_3seed_summary"]["veto1b_naive_bnb_gpu_q100_mean"]["opt_rate"] for k in keys]
        h_rates = [all_results[k]["q100_3seed_summary"]["highs_16proc_1t_q100_mean"]["opt_rate"] for k in keys]
        v_rates = [all_results[k]["q100_3seed_summary"]["veritas_16proc_q100_mean"]["opt_rate"] for k in keys]
        sp_h = [all_results[k]["q100_3seed_summary"]["mean_speedup_e2e_vs_highs_16proc"] for k in keys]
        sp_v = [all_results[k]["q100_3seed_summary"]["mean_speedup_e2e_vs_veritas_16proc"] for k in keys]
        return {
            "n_regimes": len(keys),
            "regimes": keys,
            "dualtree_q100_mean_opt_rate": float(np.mean(dt_rates)),
            "naive_gpu_q100_mean_opt_rate": float(np.mean(nb_rates)),
            "highs_16proc_q100_mean_opt_rate": float(np.mean(h_rates)),
            "veritas_16proc_q100_mean_opt_rate": float(np.mean(v_rates)),
            "gmean_e2e_speedup_vs_highs_16proc": float(np.exp(np.mean(np.log(sp_h)))),
            "gmean_e2e_speedup_vs_veritas_16proc": float(np.exp(np.mean(np.log(sp_v)))),
        }

    total_wall_s = time.perf_counter() - t_global0
    payload = {
        "meta": {
            "id": "AR105-11",
            "stage": "stage0a_complete" if not args.smoke else "stage0a_smoke",
            "smoke": bool(args.smoke),
            "symmetric_abs_gap_tol": ABS_GAP_SYM,
            "compiler": "dualtree_compiler.cpp (C++17 + OpenMP)",
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "xgboost_version": xgb.__version__,
            "lightgbm_version": lgb.__version__,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "directed_rounding_hw_test": dr_chk,
            "cpu_count": os.cpu_count(),
            "hostname": platform.node(),
            "total_wall_s": float(total_wall_s),
            "estimated_gpuh": float(total_wall_s / 3600.0),
        },
        "soundness_summary": soundness_global,
        "main_frontier_aggregate": _frontier_agg(main_cfgs),
        "g27_guardrail_aggregate": _frontier_agg(guard_cfgs),
        "regimes": all_results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_out = args.out + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_out, args.out)
    print(f"\n[Stage-0a] DONE in {total_wall_s:.2f}s ({total_wall_s/3600.0:.4f} GPUh).", flush=True)
    print(f"[Stage-0a] Soundness: {soundness_global}", flush=True)
    print(f"[Stage-0a] Main Frontier Aggregate: {json.dumps(payload['main_frontier_aggregate'], indent=2)}", flush=True)


if __name__ == "__main__":
    main()
