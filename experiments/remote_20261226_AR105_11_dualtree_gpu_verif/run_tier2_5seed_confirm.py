"""
run_tier2_5seed_confirm.py — Tier-2 / Confirm 5-Seed & 5-Disjoint-Holdout-Slice Confirmation
for AR105-11 (DualTree-GPU).

Locked G29 solver configuration (zero retuning from Stage-0a):
  - Hard Batch-Parallel Compact Local-Bin GS-MPLP (root_sweeps=30, node_sweeps=4, warm_start=True,
    branch_mode=0, FP32 inner + non-incremental FP64 __dadd_ru soundness certificate, abs_gap=1e-6).
Evaluates 4 core strong-coupling regimes across 5 independent held-out seeds [101, 102, 103, 104, 105]
and 5 strictly non-overlapping 100-query test slices (500 disjoint test queries per regime = 2,000 total),
comparing DualTree-GPU against HiGHS-16proc, Veritas-16proc, and un-nerfed NaiveBnB-GPU (memory-safe
two-tier overflow fallback, equal-VRAM reserve pool, unlimited nodes, full 30s/8s budgets).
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
from scipy import stats as sp_stats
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
    compile_query,
    eval_ensemble_exact,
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
    bootstrap_ci_median,
    load_raw_dataset,
    shifted_gmean,
    train_and_extract,
    verify_model_extraction,
    verify_witness_batch_against_raw_lib,
)
from run_stage0a_gate1_rework import compute_equal_vram_pool_nodes

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

CONFIRM_CONFIGS = [
    {"name": "spambase_xgb_T200_d6_eps0p05", "ds": "spambase", "fw": "xgboost", "T": 200, "d": 6, "eps": 0.05},
    {"name": "spambase_lgb_T200_d6_eps0p05", "ds": "spambase", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.05},
    {"name": "ijcnn1_lgb_T200_d6_eps0p08", "ds": "ijcnn1", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.08},
    {"name": "covtype_lgb_T200_d6_eps0p06", "ds": "covtype", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.06},
]

CONFIRM_SEEDS = [101, 102, 103, 104, 105]


def ensemble_fingerprint(ens, flat_ens: Dict) -> Tuple[str, int]:
    """Deterministic SHA256 fingerprint of all tree structures & leaf weights plus total leaf count."""
    h = hashlib.sha256()
    h.update(np.float64(ens.base_margin).tobytes())
    for k in ("tree_node_ptr", "left_child", "right_child", "split_feat", "split_thresh", "leaf_value", "is_leaf"):
        arr = flat_ens[k].cpu().numpy() if hasattr(flat_ens[k], "cpu") else np.asarray(flat_ens[k])
        h.update(arr.tobytes())
    is_leaf = flat_ens["is_leaf"].cpu().numpy() if hasattr(flat_ens["is_leaf"], "cpu") else np.asarray(flat_ens["is_leaf"])
    return h.hexdigest(), int(np.sum(is_leaf != 0))


def unbiased_gmean(ratios: List[float]) -> float:
    return float(np.exp(np.mean(np.log(np.maximum(np.asarray(ratios, dtype=np.float64), 1e-12)))))


def get_fixed_disjoint_split(ds_name: str, data_dir: str, dtype_str: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fixed canonical train/test partition (random_state=2026) so the 5 held-out slices
    [0:100], [100:200], [200:300], [300:400], [400:500] are GUARANTEED 100% pairwise
    non-overlapping across the 5 independent ensemble training seeds [101..105]!
    """
    X, y = load_raw_dataset(ds_name, data_dir)
    if ds_name == "covtype":
        X_sub, _, y_sub, _ = train_test_split(X, y, train_size=52000, random_state=2026, stratify=y)
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=2000, random_state=2026, stratify=y_sub)
    elif ds_name == "ijcnn1":
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=2000, random_state=2026, stratify=y)
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=2026, stratify=y)

    assert len(X_te) >= 500, f"Need >=500 test points for 5 disjoint 100-query slices, got {len(X_te)}"
    scaler = MinMaxScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), 0.0, 1.0)
    X_te_s = np.clip(scaler.transform(X_te), 0.0, 1.0)
    dt = np.float32 if dtype_str == "float32" else np.float64
    return X_tr_s.astype(dt), y_tr.astype(np.int32), X_te_s.astype(dt), y_te.astype(np.int32)


def make_slice_boxes(ens, X_te: np.ndarray, eps: float, start_idx: int, n_queries: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_sub = X_te[start_idx:start_idx + n_queries]
    m64, _ = eval_ensemble_exact(ens, X_sub, sign=1.0)
    signs = np.where(m64 > 0.0, -1.0, 1.0).astype(np.float64)
    if ens.thresh_dtype == "float32":
        x_lo = np.clip(X_sub.astype(np.float32) - np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
        x_hi = np.clip(X_sub.astype(np.float32) + np.float32(eps), np.float32(0.0), np.float32(1.0)).astype(np.float64)
    else:
        x_lo = np.clip(X_sub.astype(np.float64) - float(eps), 0.0, 1.0)
        x_hi = np.clip(X_sub.astype(np.float64) + float(eps), 0.0, 1.0)
    return x_lo, x_hi, signs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/qll/ar-exp/AR105-11/data")
    parser.add_argument("--out", default="/root/qll/ar-exp/AR105-11/results/tier2_5seed_confirm_v2.json")
    parser.add_argument("--skip-n1", action="store_true", help="Skip N=1 seed101 sub-block (already recorded in frozen v1 JSON)")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    ext = get_dualtree_ext()
    _ = get_compiler_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    assert dr_chk == [1.0, 1.0, 3.0], f"Directed rounding self-test failed: {dr_chk}"

    # Warm-up CUDA kernels
    X_w_tr, y_w_tr, X_w_te, _ = get_fixed_disjoint_split("spambase", args.data_dir, "float32")
    _, ens_w = train_and_extract("xgboost", X_w_tr, y_w_tr, n_trees=20, max_depth=4, seed=101)
    flat_w = pack_ensemble_flat(ens_w)
    xlo_w, xhi_w, sgn_w = make_slice_boxes(ens_w, X_w_te, eps=0.05, start_idx=0, n_queries=4)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="gs_mplp", tol=ABS_GAP_SYM)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="naive_bnb", tol=ABS_GAP_SYM, max_nodes_per_query=0)
    torch.cuda.synchronize()
    print("[Tier2-5Seed] Warm-up complete!", flush=True)

    soundness = {
        "total_q100_queries_checked": 0,
        "total_n1_queries_checked": 0,
        "ub_violations_vs_highs": 0,
        "naive_ub_violations_vs_dt": 0,
        "witness_lib_failures": 0,
        "max_witness_err_f64": 0.0,
        "max_witness_err_raw_f32": 0.0,
        "max_box_viol": 0.0,
    }

    regimes_out: Dict[str, Dict] = {}
    all_pair_dt_e2e: List[float] = []
    all_pair_hi_e2e: List[float] = []
    all_pair_ver_e2e: List[float] = []
    all_pair_nb_e2e: List[float] = []

    for cfg in CONFIRM_CONFIGS:
        cname = cfg["name"]
        print(f"\n==================== [Tier2-5Seed] {cname} ====================", flush=True)
        dtype_str = "float32" if cfg["fw"] == "xgboost" else "float64"
        X_tr, y_tr, X_te, _ = get_fixed_disjoint_split(cfg["ds"], args.data_dir, dtype_str)

        per_seed_records = []
        n1_seed101 = None

        for s_idx, seed in enumerate(CONFIRM_SEEDS):
            slice_start = s_idx * 100
            # 85% stratified subsample per seed -> 5 genuinely distinct independent models!
            X_tr_sub, _, y_tr_sub, _ = train_test_split(
                X_tr, y_tr, train_size=0.85, random_state=int(seed), stratify=y_tr
            )
            bst, ens = train_and_extract(cfg["fw"], X_tr_sub, y_tr_sub, n_trees=cfg["T"], max_depth=cfg["d"], seed=seed)
            ext_audit = verify_model_extraction(cfg["fw"], bst, ens, X_te[:200])
            flat_ens = pack_ensemble_flat(ens)
            model_sha, model_leaves = ensemble_fingerprint(ens, flat_ens)
            x_lo, x_hi, signs = make_slice_boxes(ens, X_te, eps=cfg["eps"], start_idx=slice_start, n_queries=100)
            Q = len(signs)
            boxes_tuple = [(x_lo[q], x_hi[q], float(signs[q])) for q in range(Q)]

            # Locked G29 DualTree-GPU (symmetric 30.0s time limit)
            dt_q100 = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=262144,
                working_pool_cap=65536, compile_threads=16,
            )
            dt_opt = sum(1 for r in dt_q100["per_query"] if r["optimal"])

            # Un-nerfed NaiveBnB-GPU (symmetric 30.0s time limit aligned 100% with DualTree-GPU!)
            nb_pool_cap = compute_equal_vram_pool_nodes(
                dt_q100["peak_vram_mib"], ens.n_features, len(ens.trees), dt_q100["n_words_u64"]
            )
            nb_q100 = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, root_fanout_p=0, batch_size=4096, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=nb_pool_cap,
                working_pool_cap=65536, compile_threads=16,
            )
            nb_opt = sum(1 for r in nb_q100["per_query"] if r["optimal"])

            # Fair 16-process HiGHS (4.0s/q) & Veritas (2.5s/q) aligned with Stage-0a!
            h16 = solve_highs_batch_parallel(ens, boxes_tuple, time_limit_per_query=4.0, n_workers=16, abs_gap=ABS_GAP_SYM)
            v16 = solve_veritas_batch_parallel(ens, boxes_tuple, time_limit_per_query=2.5, n_workers=16)

            wit_audit = verify_witness_batch_against_raw_lib(
                cfg["fw"], bst, ens, x_lo, x_hi, signs, dt_q100["per_query"]
            )
            ub_v_hi = 0
            ub_v_nb = 0
            for q in range(Q):
                if math.isfinite(h16["per_q_lb"][q]) and dt_q100["per_query"][q]["ub"] < h16["per_q_lb"][q] - 1e-11:
                    ub_v_hi += 1
                if nb_q100["per_query"][q]["ub"] < dt_q100["per_query"][q]["lb"] - 1e-11:
                    ub_v_nb += 1

            soundness["total_q100_queries_checked"] += Q
            soundness["ub_violations_vs_highs"] += ub_v_hi
            soundness["naive_ub_violations_vs_dt"] += ub_v_nb
            soundness["witness_lib_failures"] += wit_audit["failures"]
            soundness["max_witness_err_f64"] = max(soundness["max_witness_err_f64"], wit_audit["max_err_f64"])
            soundness["max_witness_err_raw_f32"] = max(soundness["max_witness_err_raw_f32"], wit_audit["max_err_raw_f32"])
            soundness["max_box_viol"] = max(soundness["max_box_viol"], wit_audit["max_box_viol"])

            sp_hi = float(h16["e2e_s"] / max(dt_q100["e2e_s"], 1e-6))
            sp_ver = float(v16["e2e_s"] / max(dt_q100["e2e_s"], 1e-6))
            sp_nb = float(nb_q100["e2e_s"] / max(dt_q100["e2e_s"], 1e-6))
            nr_nb = float(nb_q100["total_nodes"] / max(dt_q100["total_nodes"], 1))

            all_pair_dt_e2e.append(float(dt_q100["e2e_s"]))
            all_pair_hi_e2e.append(float(h16["e2e_s"]))
            all_pair_ver_e2e.append(float(v16["e2e_s"]))
            all_pair_nb_e2e.append(float(nb_q100["e2e_s"]))

            per_seed_records.append({
                "seed": seed,
                "train_subsample_frac": 0.85,
                "train_n_samples": int(len(X_tr_sub)),
                "model_sha256": model_sha,
                "model_total_leaves": model_leaves,
                "disjoint_test_slice": [slice_start, slice_start + Q],
                "Q": Q,
                "extract_audit": ext_audit,
                "n_words_u64": dt_q100["n_words_u64"],
                "max_leaves": dt_q100["max_leaves"],
                "dual_vram_compression_x": dt_q100["dual_vram_compression_x"],
                "dualtree_gpu_q100": {
                    "opt_count": dt_opt,
                    "opt_rate": float(dt_opt / Q),
                    "compile_s": dt_q100["compile_s"],
                    "solve_s": dt_q100["solve_s"],
                    "e2e_s": dt_q100["e2e_s"],
                    "total_nodes": dt_q100["total_nodes"],
                    "peak_vram_mib": dt_q100["peak_vram_mib"],
                    "ub_violations_vs_highs": ub_v_hi,
                    "witness_audit": wit_audit,
                },
                "naive_bnb_gpu_unnerfed_q100": {
                    "opt_count": nb_opt,
                    "opt_rate": float(nb_opt / Q),
                    "e2e_s": nb_q100["e2e_s"],
                    "total_nodes": nb_q100["total_nodes"],
                    "median_gap": float(np.median([r["gap"] for r in nb_q100["per_query"]])),
                    "peak_vram_mib": nb_q100["peak_vram_mib"],
                    "stop_reason": nb_q100["stop_reason"],
                    "overflow_events": nb_q100["overflow_events"],
                },
                "highs_16proc_1t_q100": {k: v for k, v in h16.items() if k not in ("per_q_lb", "per_q_opt")},
                "veritas_16proc_q100": v16,
                "speedup_vs_highs_16proc": sp_hi,
                "speedup_vs_veritas_16proc": sp_ver,
                "speedup_vs_naive_unnerfed": sp_nb,
                "node_reduction_vs_naive_unnerfed": nr_nb,
            })
            print(
                f"  [seed={seed} slice={slice_start}:{slice_start+Q}] DT={dt_opt}/100 ({dt_q100['e2e_s']:.3f}s, {dt_q100['total_nodes']}n) | "
                f"Naive={nb_opt}/100 ({nb_q100['e2e_s']:.3f}s, {nb_q100['total_nodes']}n, {sp_nb:.1f}x, nr={nr_nb:.0f}x) | "
                f"HiGHS={h16['opt_count']}/100 ({h16['e2e_s']:.2f}s, {sp_hi:.1f}x) | "
                f"Veritas={v16['opt_count']}/100 ({v16['e2e_s']:.2f}s, {sp_ver:.1f}x)",
                flush=True,
            )

            # Seed 101: paired N=1 latency (n=10) unless --skip-n1 is set
            if seed == 101 and (not args.skip_n1):
                at_pos = build_veritas_addtree(ens, sign=1.0)
                at_neg = build_veritas_addtree(ens, sign=-1.0)
                is_f32_flag = (cfg["fw"] == "xgboost")
                n1_rows = []
                n1_n = 10
                n1_tl = 4.0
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
                        max_pool_size=nb_pool_cap, working_pool_cap=65536, compile_threads=1,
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
                _, p_v = sp_stats.wilcoxon(v1_l, dt_l, alternative="greater")
                _, p_nb = sp_stats.wilcoxon(nb_l, dt_l, alternative="greater")
                _, p_h_2s = sp_stats.wilcoxon(h1_l, dt_l, alternative="two-sided")
                _, p_v_2s = sp_stats.wilcoxon(v1_l, dt_l, alternative="two-sided")
                _, p_nb_2s = sp_stats.wilcoxon(nb_l, dt_l, alternative="two-sided")
                n1_seed101 = {
                    "n": n1_n,
                    "time_limit_s": n1_tl,
                    "dt_opt_rate": float(np.mean([r["dt_opt"] for r in n1_rows])),
                    "dt_median_e2e_s": float(np.median(dt_l)),
                    "dt_ci95_median_e2e_s": list(bootstrap_ci_median(dt_l)),
                    "dt_mean_nodes": float(np.mean([r["dt_nodes"] for r in n1_rows])),
                    "nb_opt_rate": float(np.mean([r["nb_opt"] for r in n1_rows])),
                    "nb_median_e2e_s": float(np.median(nb_l)),
                    "nb_mean_nodes": float(np.mean([r["nb_nodes"] for r in n1_rows])),
                    "highs1t_opt_rate": float(np.mean([r["highs1t_opt"] for r in n1_rows])),
                    "highs1t_median_e2e_s": float(np.median(h1_l)),
                    "veritas_opt_rate": float(np.mean([r["veritas_opt"] for r in n1_rows])),
                    "veritas_median_e2e_s": float(np.median(v1_l)),
                    "gmean_speedup_vs_highs1t": float(shifted_gmean(h1_l) / max(shifted_gmean(dt_l), 1e-6)),
                    "gmean_speedup_vs_veritas": float(shifted_gmean(v1_l) / max(shifted_gmean(dt_l), 1e-6)),
                    "gmean_speedup_vs_naive_unnerfed": float(shifted_gmean(nb_l) / max(shifted_gmean(dt_l), 1e-6)),
                    "wilcoxon_p_one_sided_vs_highs1t": float(p_h),
                    "wilcoxon_p_two_sided_vs_highs1t": float(p_h_2s),
                    "wilcoxon_p_one_sided_vs_veritas": float(p_v),
                    "wilcoxon_p_two_sided_vs_veritas": float(p_v_2s),
                    "wilcoxon_p_one_sided_vs_naive_unnerfed": float(p_nb),
                    "wilcoxon_p_two_sided_vs_naive_unnerfed": float(p_nb_2s),
                }
                print(
                    f"  [N=1 seed=101 n={n1_n}] DT={n1_seed101['dt_opt_rate']*100:.0f}%({n1_seed101['dt_median_e2e_s']:.3f}s) | "
                    f"Naive={n1_seed101['nb_opt_rate']*100:.0f}%({n1_seed101['nb_median_e2e_s']:.3f}s, p={p_nb:.3g}) | "
                    f"HiGHS={n1_seed101['highs1t_opt_rate']*100:.0f}%({n1_seed101['highs1t_median_e2e_s']:.3f}s, p={p_h:.3g})",
                    flush=True,
                )

        unique_hashes = sorted(set(r["model_sha256"] for r in per_seed_records))
        assert len(unique_hashes) == len(CONFIRM_SEEDS), f"Models not distinct for {cname}: {len(unique_hashes)}"

        def _ms(vals):
            arr = np.asarray(vals, dtype=np.float64)
            return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}

        # Paired 5-seed Wilcoxon per regime (both one-sided and two-sided!)
        dt_5 = [r["dualtree_gpu_q100"]["e2e_s"] for r in per_seed_records]
        hi_5 = [r["highs_16proc_1t_q100"]["e2e_s"] for r in per_seed_records]
        ver_5 = [r["veritas_16proc_q100"]["e2e_s"] for r in per_seed_records]
        nb_5 = [r["naive_bnb_gpu_unnerfed_q100"]["e2e_s"] for r in per_seed_records]
        _, p5_hi = sp_stats.wilcoxon(hi_5, dt_5, alternative="greater")
        _, p5_ver = sp_stats.wilcoxon(ver_5, dt_5, alternative="greater")
        _, p5_nb = sp_stats.wilcoxon(nb_5, dt_5, alternative="greater")
        _, p5_hi_2s = sp_stats.wilcoxon(hi_5, dt_5, alternative="two-sided")
        _, p5_ver_2s = sp_stats.wilcoxon(ver_5, dt_5, alternative="two-sided")
        _, p5_nb_2s = sp_stats.wilcoxon(nb_5, dt_5, alternative="two-sided")

        sp_hi_5 = [r["speedup_vs_highs_16proc"] for r in per_seed_records]
        sp_ver_5 = [r["speedup_vs_veritas_16proc"] for r in per_seed_records]
        sp_nb_5 = [r["speedup_vs_naive_unnerfed"] for r in per_seed_records]
        nr_nb_5 = [r["node_reduction_vs_naive_unnerfed"] for r in per_seed_records]

        regimes_out[cname] = {
            "config": cfg,
            "n_seeds": len(per_seed_records),
            "unique_models_verified": len(unique_hashes),
            "total_disjoint_queries": int(sum(r["Q"] for r in per_seed_records)),
            "q100_5seed_stats": {
                "dualtree_opt_rate": _ms([r["dualtree_gpu_q100"]["opt_rate"] for r in per_seed_records]),
                "dualtree_e2e_s": _ms(dt_5),
                "dualtree_solve_s": _ms([r["dualtree_gpu_q100"]["solve_s"] for r in per_seed_records]),
                "dualtree_nodes": _ms([r["dualtree_gpu_q100"]["total_nodes"] for r in per_seed_records]),
                "dualtree_peak_vram_mib": _ms([r["dualtree_gpu_q100"]["peak_vram_mib"] for r in per_seed_records]),
                "naive_unnerfed_opt_rate": _ms([r["naive_bnb_gpu_unnerfed_q100"]["opt_rate"] for r in per_seed_records]),
                "naive_unnerfed_e2e_s": _ms(nb_5),
                "naive_unnerfed_nodes": _ms([r["naive_bnb_gpu_unnerfed_q100"]["total_nodes"] for r in per_seed_records]),
                "highs_16proc_opt_rate": _ms([r["highs_16proc_1t_q100"]["opt_rate"] for r in per_seed_records]),
                "highs_16proc_e2e_s": _ms(hi_5),
                "veritas_16proc_opt_rate": _ms([r["veritas_16proc_q100"]["opt_rate"] for r in per_seed_records]),
                "veritas_16proc_e2e_s": _ms(ver_5),
                # Unbiased dual speedup metrics: gmean(paired_ratios) + ratio_of_means (plus descriptive mean/std)
                "gmean_paired_speedup_vs_highs_16proc": unbiased_gmean(sp_hi_5),
                "ratio_of_means_vs_highs_16proc": float(np.mean(hi_5) / max(np.mean(dt_5), 1e-6)),
                "gmean_paired_speedup_vs_veritas_16proc": unbiased_gmean(sp_ver_5),
                "ratio_of_means_vs_veritas_16proc": float(np.mean(ver_5) / max(np.mean(dt_5), 1e-6)),
                "gmean_paired_speedup_vs_naive_unnerfed": unbiased_gmean(sp_nb_5),
                "ratio_of_means_vs_naive_unnerfed": float(np.mean(nb_5) / max(np.mean(dt_5), 1e-6)),
                "gmean_paired_node_reduction_vs_naive_unnerfed": unbiased_gmean(nr_nb_5),
                "speedup_vs_highs_16proc_mean_std": _ms(sp_hi_5),
                "speedup_vs_veritas_16proc_mean_std": _ms(sp_ver_5),
                "speedup_vs_naive_unnerfed_mean_std": _ms(sp_nb_5),
                "node_reduction_vs_naive_unnerfed_mean_std": _ms(nr_nb_5),
                "wilcoxon_5seed_p_one_sided_vs_highs": float(p5_hi),
                "wilcoxon_5seed_p_two_sided_vs_highs": float(p5_hi_2s),
                "wilcoxon_5seed_p_one_sided_vs_veritas": float(p5_ver),
                "wilcoxon_5seed_p_two_sided_vs_veritas": float(p5_ver_2s),
                "wilcoxon_5seed_p_one_sided_vs_naive_unnerfed": float(p5_nb),
                "wilcoxon_5seed_p_two_sided_vs_naive_unnerfed": float(p5_nb_2s),
            },
            "q100_per_seed": per_seed_records,
            "n1_seed101": n1_seed101,
        }

    # Global 5-seed x 4-regime (20 paired runs, 2,000 disjoint queries, 20 distinct models) unbiased aggregate
    _, p20_hi = sp_stats.wilcoxon(all_pair_hi_e2e, all_pair_dt_e2e, alternative="greater")
    _, p20_ver = sp_stats.wilcoxon(all_pair_ver_e2e, all_pair_dt_e2e, alternative="greater")
    _, p20_nb = sp_stats.wilcoxon(all_pair_nb_e2e, all_pair_dt_e2e, alternative="greater")
    _, p20_hi_2s = sp_stats.wilcoxon(all_pair_hi_e2e, all_pair_dt_e2e, alternative="two-sided")
    _, p20_ver_2s = sp_stats.wilcoxon(all_pair_ver_e2e, all_pair_dt_e2e, alternative="two-sided")
    _, p20_nb_2s = sp_stats.wilcoxon(all_pair_nb_e2e, all_pair_dt_e2e, alternative="two-sided")

    rkeys = list(regimes_out.keys())
    agg = {
        "n_regimes": len(rkeys),
        "n_seeds_per_regime": len(CONFIRM_SEEDS),
        "total_paired_runs": len(all_pair_dt_e2e),
        "total_unique_models": int(sum(regimes_out[k]["unique_models_verified"] for k in rkeys)),
        "total_disjoint_queries": int(sum(regimes_out[k]["total_disjoint_queries"] for k in rkeys)),
        "dualtree_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_5seed_stats"]["dualtree_opt_rate"]["mean"] for k in rkeys])),
        "naive_unnerfed_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_5seed_stats"]["naive_unnerfed_opt_rate"]["mean"] for k in rkeys])),
        "highs_16proc_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_5seed_stats"]["highs_16proc_opt_rate"]["mean"] for k in rkeys])),
        "veritas_16proc_q100_mean_opt_rate": float(np.mean([regimes_out[k]["q100_5seed_stats"]["veritas_16proc_opt_rate"]["mean"] for k in rkeys])),
        "gmean_paired_e2e_speedup_vs_highs_16proc": unbiased_gmean([a / max(b, 1e-6) for a, b in zip(all_pair_hi_e2e, all_pair_dt_e2e)]),
        "gmean_ratio_of_means_vs_highs_16proc": unbiased_gmean([regimes_out[k]["q100_5seed_stats"]["ratio_of_means_vs_highs_16proc"] for k in rkeys]),
        "gmean_paired_e2e_speedup_vs_veritas_16proc": unbiased_gmean([a / max(b, 1e-6) for a, b in zip(all_pair_ver_e2e, all_pair_dt_e2e)]),
        "gmean_ratio_of_means_vs_veritas_16proc": unbiased_gmean([regimes_out[k]["q100_5seed_stats"]["ratio_of_means_vs_veritas_16proc"] for k in rkeys]),
        "gmean_paired_e2e_speedup_vs_naive_unnerfed": unbiased_gmean([a / max(b, 1e-6) for a, b in zip(all_pair_nb_e2e, all_pair_dt_e2e)]),
        "gmean_ratio_of_means_vs_naive_unnerfed": unbiased_gmean([regimes_out[k]["q100_5seed_stats"]["ratio_of_means_vs_naive_unnerfed"] for k in rkeys]),
        "paired_20run_wilcoxon_p_one_sided_vs_highs": float(p20_hi),
        "paired_20run_wilcoxon_p_two_sided_vs_highs": float(p20_hi_2s),
        "paired_20run_wilcoxon_p_one_sided_vs_veritas": float(p20_ver),
        "paired_20run_wilcoxon_p_two_sided_vs_veritas": float(p20_ver_2s),
        "paired_20run_wilcoxon_p_one_sided_vs_naive_unnerfed": float(p20_nb),
        "paired_20run_wilcoxon_p_two_sided_vs_naive_unnerfed": float(p20_nb_2s),
    }

    total_wall_s = time.perf_counter() - t_global0
    payload = {
        "meta": {
            "id": "AR105-11",
            "stage": "tier2_5seed_confirm_v2",
            "seeds": CONFIRM_SEEDS,
            "train_subsample_frac": 0.85,
            "symmetric_gpu_time_limit_s": 30.0,
            "highs_16proc_time_limit_per_query_s": 4.0,
            "veritas_16proc_time_limit_per_query_s": 2.5,
            "symmetric_abs_gap_tol": ABS_GAP_SYM,
            "gpu_name": torch.cuda.get_device_name(0),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "directed_rounding_hw_test": dr_chk,
            "hostname": platform.node(),
            "total_wall_s": float(total_wall_s),
            "estimated_gpuh": float(total_wall_s / 3600.0),
        },
        "soundness_summary": soundness,
        "confirm_5seed_aggregate": agg,
        "regimes": regimes_out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[Tier2-5Seed] DONE in {total_wall_s:.2f}s ({total_wall_s/3600.0:.4f} GPUh).", flush=True)
    print(f"[Tier2-5Seed] Soundness: {json.dumps(soundness)}", flush=True)
    print(f"[Tier2-5Seed] Aggregate: {json.dumps(agg, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
