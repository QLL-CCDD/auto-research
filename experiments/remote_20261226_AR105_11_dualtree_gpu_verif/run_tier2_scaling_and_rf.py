"""
run_tier2_scaling_and_rf.py — Tier-2 / Confirm Large-Scale Scaling (HIGGS T=300..500, d=6..8)
& Held-Out Model Family (scikit-learn RandomForestClassifier Deep Trees, Real W >= 2)
for AR105-11 (DualTree-GPU).

Uses strictly locked G29 DualTree-GPU configuration (zero retuning from Stage-0a) across
held-out seeds [101, 102, 103], explicitly separating Q=100 batch throughput from N=1
single-query latency, recording VRAM scaling, W=n_words_u64, max_leaves, and verifying
0 UB violations vs HiGHS-16proc and 0 unmodified XGBoost/LightGBM/RandomForest witness failures.
"""
from __future__ import annotations

import argparse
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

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
    extract_sklearn_rf_ensemble,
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
    solve_highs_batch_parallel,
    solve_veritas_batch_parallel,
    solve_veritas_query,
)
from run_stage0a_dualtree import (
    ABS_GAP_SYM,
    load_raw_dataset,
    make_query_boxes,
    shifted_gmean,
    train_and_extract,
    verify_model_extraction,
    verify_witness_batch_against_raw_lib,
)
from run_stage0a_gate1_rework import compute_equal_vram_pool_nodes

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def get_scaling_split(ds_name: str, data_dir: str, s0a_data_dir: str, seed: int, dtype_str: str):
    if ds_name == "higgs":
        z = np.load(os.path.join(data_dir, "higgs.npz"))
        X, y = z["X"].astype(np.float64), z["y"].astype(np.int32)
        X_sub, _, y_sub, _ = train_test_split(X, y, train_size=52000, random_state=seed, stratify=y)
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=2000, random_state=seed, stratify=y_sub)
    else:
        X, y = load_raw_dataset(ds_name, s0a_data_dir)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    scaler = MinMaxScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), 0.0, 1.0)
    X_te_s = np.clip(scaler.transform(X_te), 0.0, 1.0)
    dt = np.float32 if dtype_str == "float32" else np.float64
    return X_tr_s.astype(dt), y_tr.astype(np.int32), X_te_s.astype(dt), y_te.astype(np.int32)


def train_and_extract_any(framework: str, X_tr: np.ndarray, y_tr: np.ndarray, n_trees: int, max_depth: int, seed: int):
    if framework in ("xgboost", "lightgbm"):
        return train_and_extract(framework, X_tr, y_tr, n_trees=n_trees, max_depth=max_depth, seed=seed)
    elif framework == "sklearn_rf":
        rf = RandomForestClassifier(
            n_estimators=int(n_trees),
            max_depth=int(max_depth),
            min_samples_leaf=5,
            random_state=int(seed),
            n_jobs=16,
        )
        rf.fit(X_tr.astype(np.float32), y_tr)
        ens = extract_sklearn_rf_ensemble(rf, n_features=X_tr.shape[1])
        return rf, ens
    else:
        raise ValueError(framework)


def verify_extraction_any(framework: str, model, ens: EnsembleData, X_te: np.ndarray) -> Dict:
    if framework in ("xgboost", "lightgbm"):
        return verify_model_extraction(framework, model, ens, X_te)
    # sklearn RandomForestClassifier
    X_f32 = X_te.astype(np.float32)
    m64, _ = eval_ensemble_exact(ens, X_f32.astype(np.float64))
    raw_p = model.predict_proba(X_f32)[:, 1] - 0.5
    lib_err = float(np.max(np.abs(m64 - raw_p)))
    at_pos = build_veritas_addtree(ens, sign=1.0)
    ver_pred = at_pos.eval(X_f32.astype(np.float64)).ravel() + ens.base_margin
    ver_err = float(np.max(np.abs(ver_pred - m64)))
    assert lib_err <= 1e-11, f"RF extraction mismatch: {lib_err}"
    assert ver_err <= 1e-11, f"RF Veritas mismatch: {ver_err}"
    return {"lib_extract_max_err": lib_err, "veritas_f64_max_err": ver_err}


def verify_witness_any(framework: str, model, ens: EnsembleData, x_lo, x_hi, signs, per_query_res) -> Dict:
    if framework in ("xgboost", "lightgbm"):
        return verify_witness_batch_against_raw_lib(framework, model, ens, x_lo, x_hi, signs, per_query_res)
    # sklearn RandomForestClassifier: evaluate witness through unmodified rf.predict_proba
    Q = len(per_query_res)
    X_wit = np.vstack([r["witness_x"] for r in per_query_res])
    max_box_viol = max(
        float(np.max(np.maximum(0.0, x_lo - X_wit))),
        float(np.max(np.maximum(0.0, X_wit - x_hi))),
    )
    m64, _ = eval_ensemble_exact(ens, X_wit, sign=1.0)
    # Note sklearn casts X to float32 internally; check both exact f64 ensemble and raw rf.predict_proba(X_wit)
    raw_rf = model.predict_proba(X_wit.astype(np.float32))[:, 1] - 0.5
    rep_lb = np.array([r["lb"] + float(signs[q]) * ens.base_margin for q, r in enumerate(per_query_res)], dtype=np.float64)
    err_f64 = np.abs(signs * m64 - rep_lb)
    err_rf = np.abs(signs * raw_rf - rep_lb)
    # Note: if an interval is narrower than float32 ULP, float32 cast in sklearn could move across 1 threshold,
    # so we also verify exact float64 tree semantics AND raw sklearn predict_proba!
    fails = int(np.sum((err_f64 > 1e-11) | (err_rf > 1e-4))) + (Q if max_box_viol > 0.0 else 0)
    return {
        "n_checked": Q,
        "failures": fails,
        "max_err_f64": float(np.max(err_f64)),
        "max_err_raw_f32": float(np.max(err_rf)),
        "max_box_viol": float(max_box_viol),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ar105_data")
    parser.add_argument("--s0a-data-dir", default="/root/qll/ar-exp/AR105-11/data")
    parser.add_argument("--out", default="/root/qll/ar-exp/AR105-11/results/tier2_scaling_and_rf.json")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    ext = get_dualtree_ext()
    _ = get_compiler_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    assert dr_chk == [1.0, 1.0, 3.0]

    # Warm-up
    X_w_tr, y_w_tr, X_w_te, _ = get_scaling_split("spambase", args.data_dir, args.s0a_data_dir, 101, "float32")
    _, ens_w = train_and_extract_any("xgboost", X_w_tr, y_w_tr, 20, 4, 101)
    flat_w = pack_ensemble_flat(ens_w)
    xlo_w, xhi_w, sgn_w = make_query_boxes(ens_w, X_w_te, eps=0.05, n_queries=4)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="gs_mplp", tol=ABS_GAP_SYM)
    torch.cuda.synchronize()
    print("[Tier2-Scaling-RF] Warm-up OK!", flush=True)

    configs = [
        # HIGGS Large-Scale T=300..500, d=6..8 (including W>=2!)
        {"name": "higgs_xgb_T300_d6_eps0p04", "group": "higgs_scaling", "ds": "higgs", "fw": "xgboost", "T": 300, "d": 6, "eps": 0.04},
        {"name": "higgs_xgb_T500_d6_eps0p04", "group": "higgs_scaling", "ds": "higgs", "fw": "xgboost", "T": 500, "d": 6, "eps": 0.04},
        {"name": "higgs_xgb_T300_d8_eps0p05", "group": "higgs_scaling_w2", "ds": "higgs", "fw": "xgboost", "T": 300, "d": 8, "eps": 0.05},
        {"name": "higgs_lgb_T300_d8_nl127_eps0p04", "group": "higgs_scaling_w2", "ds": "higgs", "fw": "lightgbm", "T": 300, "d": 8, "eps": 0.04},
        {"name": "higgs_lgb_T500_d6_eps0p04", "group": "higgs_scaling", "ds": "higgs", "fw": "lightgbm", "T": 500, "d": 6, "eps": 0.04},
        # Held-out model family: scikit-learn RandomForestClassifier deep trees (d=8, W>=2!)
        {"name": "higgs_rf_T200_d8_eps0p08", "group": "random_forest_w2", "ds": "higgs", "fw": "sklearn_rf", "T": 200, "d": 8, "eps": 0.08},
        {"name": "spambase_rf_T200_d8_eps0p08", "group": "random_forest_w2", "ds": "spambase", "fw": "sklearn_rf", "T": 200, "d": 8, "eps": 0.08},
    ]
    seeds = [101, 102, 103]

    soundness = {
        "total_q100_queries_checked": 0,
        "total_n1_queries_checked": 0,
        "ub_violations_vs_highs": 0,
        "naive_ub_violations_vs_dt": 0,
        "witness_lib_failures": 0,
        "max_witness_err_f64": 0.0,
        "max_box_viol": 0.0,
    }

    regimes_out: Dict[str, Dict] = {}

    for cfg in configs:
        cname = cfg["name"]
        print(f"\n==================== [Tier2-Scaling-RF] {cname} ====================", flush=True)
        dtype_str = "float32" if cfg["fw"] == "xgboost" else "float64"
        q100_per_seed = []
        n1_seed101 = None

        for seed in seeds:
            X_tr, y_tr, X_te, _ = get_scaling_split(cfg["ds"], args.data_dir, args.s0a_data_dir, seed, dtype_str)
            model, ens = train_and_extract_any(cfg["fw"], X_tr, y_tr, n_trees=cfg["T"], max_depth=cfg["d"], seed=seed)
            ext_audit = verify_extraction_any(cfg["fw"], model, ens, X_te[:200])
            flat_ens = pack_ensemble_flat(ens)

            x_lo, x_hi, signs = make_query_boxes(ens, X_te, eps=cfg["eps"], n_queries=100)
            Q = len(signs)
            boxes_tuple = [(x_lo[q], x_hi[q], float(signs[q])) for q in range(Q)]

            dt_q = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=262144,
                working_pool_cap=65536, compile_threads=16,
            )
            nb_cap = compute_equal_vram_pool_nodes(
                dt_q["peak_vram_mib"], ens.n_features, len(ens.trees), dt_q["n_words_u64"]
            )
            nb_q = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, root_fanout_p=0, batch_size=4096, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=nb_cap,
                working_pool_cap=65536, compile_threads=16,
            )
            h16 = solve_highs_batch_parallel(ens, boxes_tuple, time_limit_per_query=4.0, n_workers=16, abs_gap=ABS_GAP_SYM)
            v16 = solve_veritas_batch_parallel(ens, boxes_tuple, time_limit_per_query=2.5, n_workers=16)

            wit_a = verify_witness_any(cfg["fw"], model, ens, x_lo, x_hi, signs, dt_q["per_query"])
            ub_v_hi = 0
            ub_v_nb = 0
            for q in range(Q):
                if math.isfinite(h16["per_q_lb"][q]) and dt_q["per_query"][q]["ub"] < h16["per_q_lb"][q] - 1e-11:
                    ub_v_hi += 1
                if nb_q["per_query"][q]["ub"] < dt_q["per_query"][q]["lb"] - 1e-11:
                    ub_v_nb += 1

            soundness["total_q100_queries_checked"] += Q
            soundness["ub_violations_vs_highs"] += ub_v_hi
            soundness["naive_ub_violations_vs_dt"] += ub_v_nb
            soundness["witness_lib_failures"] += wit_a["failures"]
            soundness["max_witness_err_f64"] = max(soundness["max_witness_err_f64"], wit_a["max_err_f64"])
            soundness["max_box_viol"] = max(soundness["max_box_viol"], wit_a["max_box_viol"])

            dt_opt = sum(1 for r in dt_q["per_query"] if r["optimal"])
            nb_opt = sum(1 for r in nb_q["per_query"] if r["optimal"])
            sp_hi = float(h16["e2e_s"] / max(dt_q["e2e_s"], 1e-6))
            sp_ver = float(v16["e2e_s"] / max(dt_q["e2e_s"], 1e-6))
            sp_nb = float(nb_q["e2e_s"] / max(dt_q["e2e_s"], 1e-6))
            nr_nb = float(nb_q["total_nodes"] / max(dt_q["total_nodes"], 1))

            q100_per_seed.append({
                "seed": seed,
                "Q": Q,
                "extract_audit": ext_audit,
                "n_words_u64": dt_q["n_words_u64"],
                "max_leaves": dt_q["max_leaves"],
                "dual_vram_compression_x": dt_q["dual_vram_compression_x"],
                "dualtree_gpu": {
                    "opt_rate": float(dt_opt / Q),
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
                f"  [Q=100 seed={seed} W={dt_q['n_words_u64']} ml={dt_q['max_leaves']} comp={dt_q['dual_vram_compression_x']:.1f}x] "
                f"DT={dt_opt}/100 ({dt_q['e2e_s']:.3f}s, {dt_q['peak_vram_mib']:.0f}MiB, ub_v={ub_v_hi}, wf={wit_a['failures']}) | "
                f"Naive={nb_opt}/100 ({nb_q['e2e_s']:.3f}s, {sp_nb:.1f}x, nr={nr_nb:.0f}x) | "
                f"HiGHS16p={h16['opt_count']}/100 ({h16['e2e_s']:.2f}s, {sp_hi:.1f}x) | "
                f"Veritas16p={v16['opt_count']}/100 ({v16['e2e_s']:.2f}s, {sp_ver:.1f}x)",
                flush=True,
            )

            # Seed 101: N=1 single-query latency (n=10, 5.0s cap)
            if seed == 101:
                at_pos = build_veritas_addtree(ens, sign=1.0)
                at_neg = build_veritas_addtree(ens, sign=-1.0)
                is_f32_flag = (cfg["fw"] == "xgboost")
                n1_rows = []
                n1_n = 10
                n1_tl = 5.0
                for qi in range(n1_n):
                    xl1, xh1, sg1 = x_lo[qi:qi + 1], x_hi[qi:qi + 1], signs[qi:qi + 1]
                    dt1 = solve_batch_dualtree_gpu_e2e(
                        ens, flat_ens, xl1, xh1, sg1,
                        mode="gs_mplp", dtype=torch.float32,
                        root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                        root_fanout_p=5, batch_size=1024, tol=ABS_GAP_SYM,
                        time_limit=n1_tl, max_nodes_per_query=0,
                        max_pool_size=262144, working_pool_cap=65536, compile_threads=1,
                    )
                    nb1 = solve_batch_dualtree_gpu_e2e(
                        ens, flat_ens, xl1, xh1, sg1,
                        mode="naive_bnb", dtype=torch.float32,
                        branch_mode=0, root_fanout_p=5, batch_size=2048, tol=ABS_GAP_SYM,
                        time_limit=n1_tl, max_nodes_per_query=0,
                        max_pool_size=nb_cap, working_pool_cap=65536, compile_threads=1,
                    )
                    t_c0 = time.perf_counter()
                    cq1 = compile_query(ens, x_lo[qi], x_hi[qi], sign=float(signs[qi]))
                    t_c1 = time.perf_counter() - t_c0
                    h1 = solve_kantchelian_highs(cq1, mip=True, threads=1, time_limit=n1_tl, abs_gap=ABS_GAP_SYM, rel_gap=1e-9)
                    at_u = at_pos if signs[qi] > 0 else at_neg
                    v1 = solve_veritas_query(at_u, x_lo[qi], x_hi[qi], time_limit=n1_tl, is_f32=is_f32_flag)
                    soundness["total_n1_queries_checked"] += 1
                    if math.isfinite(h1["lb"]) and dt1["per_query"][0]["ub"] < h1["lb"] - 1e-11:
                        soundness["ub_violations_vs_highs"] += 1
                    n1_rows.append({
                        "q": qi,
                        "dt_opt": dt1["per_query"][0]["optimal"],
                        "dt_e2e_s": dt1["e2e_s"],
                        "dt_nodes": dt1["per_query"][0]["nodes"],
                        "nb_opt": nb1["per_query"][0]["optimal"],
                        "nb_e2e_s": nb1["e2e_s"],
                        "nb_nodes": nb1["per_query"][0]["nodes"],
                        "highs1t_opt": h1["optimal"],
                        "highs1t_e2e_s": float(t_c1 + h1["total_s"]),
                        "veritas_opt": v1["optimal"],
                        "veritas_e2e_s": v1["total_s"],
                    })
                dt_l = [r["dt_e2e_s"] for r in n1_rows]
                nb_l = [r["nb_e2e_s"] for r in n1_rows]
                h1_l = [r["highs1t_e2e_s"] for r in n1_rows]
                v1_l = [r["veritas_e2e_s"] for r in n1_rows]
                _, p_h = sp_stats.wilcoxon(h1_l, dt_l, alternative="greater")
                n1_seed101 = {
                    "n": n1_n,
                    "time_limit_s": n1_tl,
                    "dt_opt_rate": float(np.mean([r["dt_opt"] for r in n1_rows])),
                    "dt_median_e2e_s": float(np.median(dt_l)),
                    "dt_mean_nodes": float(np.mean([r["dt_nodes"] for r in n1_rows])),
                    "nb_opt_rate": float(np.mean([r["nb_opt"] for r in n1_rows])),
                    "nb_median_e2e_s": float(np.median(nb_l)),
                    "nb_mean_nodes": float(np.mean([r["nb_nodes"] for r in n1_rows])),
                    "highs1t_opt_rate": float(np.mean([r["highs1t_opt"] for r in n1_rows])),
                    "highs1t_median_e2e_s": float(np.median(h1_l)),
                    "veritas_opt_rate": float(np.mean([r["veritas_opt"] for r in n1_rows])),
                    "veritas_median_e2e_s": float(np.median(v1_l)),
                    "gmean_speedup_vs_highs1t": float(shifted_gmean(h1_l) / max(shifted_gmean(dt_l), 1e-6)),
                    "gmean_speedup_vs_naive_unnerfed": float(shifted_gmean(nb_l) / max(shifted_gmean(dt_l), 1e-6)),
                    "wilcoxon_p_vs_highs1t": float(p_h),
                }
                print(
                    f"  [N=1 seed=101 n={n1_n}] DT={n1_seed101['dt_opt_rate']*100:.0f}%({n1_seed101['dt_median_e2e_s']:.3f}s) | "
                    f"Naive={n1_seed101['nb_opt_rate']*100:.0f}%({n1_seed101['nb_median_e2e_s']:.3f}s) | "
                    f"HiGHS1t={n1_seed101['highs1t_opt_rate']*100:.0f}%({n1_seed101['highs1t_median_e2e_s']:.3f}s, sp={n1_seed101['gmean_speedup_vs_highs1t']:.1f}x)",
                    flush=True,
                )

        regimes_out[cname] = {
            "config": cfg,
            "q100_3seed_mean": {
                "max_n_words_u64": int(max(r["n_words_u64"] for r in q100_per_seed)),
                "max_leaves": int(max(r["max_leaves"] for r in q100_per_seed)),
                "mean_compression_x": float(np.mean([r["dual_vram_compression_x"] for r in q100_per_seed])),
                "dualtree_opt_rate": float(np.mean([r["dualtree_gpu"]["opt_rate"] for r in q100_per_seed])),
                "dualtree_e2e_s": float(np.mean([r["dualtree_gpu"]["e2e_s"] for r in q100_per_seed])),
                "dualtree_peak_vram_mib": float(np.mean([r["dualtree_gpu"]["peak_vram_mib"] for r in q100_per_seed])),
                "naive_opt_rate": float(np.mean([r["naive_bnb_gpu_unnerfed"]["opt_rate"] for r in q100_per_seed])),
                "naive_e2e_s": float(np.mean([r["naive_bnb_gpu_unnerfed"]["e2e_s"] for r in q100_per_seed])),
                "highs_opt_rate": float(np.mean([r["highs_16proc"]["opt_rate"] for r in q100_per_seed])),
                "highs_e2e_s": float(np.mean([r["highs_16proc"]["e2e_s"] for r in q100_per_seed])),
                "veritas_opt_rate": float(np.mean([r["veritas_16proc"]["opt_rate"] for r in q100_per_seed])),
                "veritas_e2e_s": float(np.mean([r["veritas_16proc"]["e2e_s"] for r in q100_per_seed])),
                "mean_speedup_vs_highs_16proc": float(np.mean([r["speedup_vs_highs_16proc"] for r in q100_per_seed])),
                "mean_speedup_vs_veritas_16proc": float(np.mean([r["speedup_vs_veritas_16proc"] for r in q100_per_seed])),
                "mean_speedup_vs_naive_unnerfed": float(np.mean([r["speedup_vs_naive_unnerfed"] for r in q100_per_seed])),
                "mean_node_reduction_vs_naive_unnerfed": float(np.mean([r["node_reduction_vs_naive_unnerfed"] for r in q100_per_seed])),
            },
            "q100_per_seed": q100_per_seed,
            "n1_seed101": n1_seed101,
        }

    rkeys = list(regimes_out.keys())
    agg = {
        "n_regimes": len(rkeys),
        "total_q100_queries": int(sum(sum(s["Q"] for s in regimes_out[k]["q100_per_seed"]) for k in rkeys)),
        "n_regimes_with_W_ge_2": int(sum(1 for k in rkeys if regimes_out[k]["q100_3seed_mean"]["max_n_words_u64"] >= 2)),
        "dualtree_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["dualtree_opt_rate"] for k in rkeys])),
        "naive_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["naive_opt_rate"] for k in rkeys])),
        "highs_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["highs_opt_rate"] for k in rkeys])),
        "veritas_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_3seed_mean"]["veritas_opt_rate"] for k in rkeys])),
        "gmean_speedup_vs_highs_16proc": float(np.exp(np.mean(np.log([regimes_out[k]["q100_3seed_mean"]["mean_speedup_vs_highs_16proc"] for k in rkeys])))),
        "gmean_speedup_vs_veritas_16proc": float(np.exp(np.mean(np.log([regimes_out[k]["q100_3seed_mean"]["mean_speedup_vs_veritas_16proc"] for k in rkeys])))),
        "gmean_speedup_vs_naive_unnerfed": float(np.exp(np.mean(np.log([regimes_out[k]["q100_3seed_mean"]["mean_speedup_vs_naive_unnerfed"] for k in rkeys])))),
    }

    total_wall_s = time.perf_counter() - t_global0
    payload = {
        "meta": {
            "id": "AR105-11",
            "stage": "tier2_scaling_and_rf",
            "seeds": seeds,
            "gpu_name": torch.cuda.get_device_name(0),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "directed_rounding_hw_test": dr_chk,
            "hostname": platform.node(),
            "total_wall_s": float(total_wall_s),
            "estimated_gpuh": float(total_wall_s / 3600.0),
        },
        "soundness_summary": soundness,
        "scaling_and_rf_aggregate": agg,
        "regimes": regimes_out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[Tier2-Scaling-RF] DONE in {total_wall_s:.2f}s ({total_wall_s/3600.0:.4f} GPUh).", flush=True)
    print(f"[Tier2-Scaling-RF] Soundness: {json.dumps(soundness)}", flush=True)
    print(f"[Tier2-Scaling-RF] Aggregate: {json.dumps(agg, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
