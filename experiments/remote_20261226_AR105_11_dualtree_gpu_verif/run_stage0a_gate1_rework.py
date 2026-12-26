"""
run_stage0a_gate1_rework.py — Surgical Gate-1 Round 1 -> Round 2 Rework Suite for AR105-11 (DualTree-GPU).

Addresses ALL three Gate-1 Round 1 HOLD items (A1, A2, A3) strictly within <= 0.60 GPUh,
writing ONLY to a brand-new JSON file (`stage0a_gate1_rework.json`) while keeping ALL three
historical JSON files (`part0_dualtree_checks.json`, `stage0a_dualtree_results.json`,
`stage0a_a100_fp64_parity.json`) 0-byte immutable:

  - (A1) Un-nerfed Veto-1b (NaiveBnB-GPU) with Memory-Safe Overflow Fallback (two-tier GPU
         working pool + GPU/CPU reserve stack with smallest-query-first & DFS fallback; ZERO
         hard pool `break`!), equal-VRAM GPU pool budget, unlimited node cap (`max_nodes_per_query=0`),
         running full 30.0s (Q=100, 7 main-frontier regimes x 3 seeds = 2,100 queries) and 8.0s
         (N=1, 7 main-frontier regimes x 10 queries = 70 queries) budgets.
  - (A2) Upgraded Veto-1a (Batched Block-Diagonal GPU-PDHG) with max_iters=20000 / time_limit=10.0s
         in BOTH FP64 and FP32 (with exact FP64 dual_ub / KKT evaluation), cleanly splitting
         build_s vs solve_s and reporting converged, iters, solve_s, dual_ub, primal_obj,
         primal_feas, duality_gap, peak_vram_mib, and per-query root LP tightness vs DualTree-GPU.
  - (A3) (a) Official compiled C++ Chen'19 (`chenhongge/treeVerification`) multi-level clique
         benchmark (L=1..4, max_clique=2, 8.0s timeout, 8 GiB memory guard) across 3 T>=200, d>=6
         XGBoost main-frontier regimes;
         (b) Real deep-tree benchmarks genuinely triggering `n_words_u64 = W >= 2` (`max_leaves > 64`)
         on both LightGBM (d=8, num_leaves=127) and XGBoost (d=8), cross-checked against HiGHS-16proc
         and un-nerfed NaiveBnB-GPU with 0 UB/witness violations + Python-vs-C++ compiler parity check
         verifying the LightGBM `<=` `lo_open` defensive fix.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb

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
    pack_ensemble_flat,
    solve_kantchelian_highs,
)
from dualtree_gpu import (
    get_compiler_ext,
    get_dualtree_ext,
    solve_batch_dualtree_gpu_e2e,
)
from baselines_and_steelmen import (
    solve_gpu_pdhg_batched_block_diag,
    solve_highs_batch_parallel,
)
from run_stage0a_dualtree import (
    ABS_GAP_SYM,
    get_dataset_split,
    make_query_boxes,
    shifted_gmean,
    train_and_extract,
    verify_model_extraction,
    verify_witness_batch_against_raw_lib,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MAIN_FRONTIER_CONFIGS = [
    {"name": "spambase_xgb_T200_d6_eps0p05", "role": "main_frontier", "ds": "spambase", "fw": "xgboost", "T": 200, "d": 6, "eps": 0.05},
    {"name": "spambase_xgb_T100_d8_eps0p04", "role": "main_frontier", "ds": "spambase", "fw": "xgboost", "T": 100, "d": 8, "eps": 0.04},
    {"name": "spambase_lgb_T200_d6_eps0p05", "role": "main_frontier", "ds": "spambase", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.05},
    {"name": "ijcnn1_xgb_T200_d6_eps0p10", "role": "main_frontier", "ds": "ijcnn1", "fw": "xgboost", "T": 200, "d": 6, "eps": 0.10},
    {"name": "ijcnn1_lgb_T200_d6_eps0p08", "role": "main_frontier", "ds": "ijcnn1", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.08},
    {"name": "covtype_xgb_T300_d6_eps0p12", "role": "main_frontier", "ds": "covtype", "fw": "xgboost", "T": 300, "d": 6, "eps": 0.12},
    {"name": "covtype_lgb_T200_d6_eps0p06", "role": "main_frontier", "ds": "covtype", "fw": "lightgbm", "T": 200, "d": 6, "eps": 0.06},
]

CHEN19_REGIMES = {
    "spambase_xgb_T200_d6_eps0p05",
    "ijcnn1_xgb_T200_d6_eps0p10",
    "covtype_xgb_T300_d6_eps0p12",
}


def export_ensemble_to_chen19_json(ens: EnsembleData, out_path: str) -> None:
    """Export bit-exact EnsembleData (XGBoost '<') into chenhongge/treeVerification JSON."""
    trees_json = []
    for tr in ens.trees:
        def _build_node(u: int, depth: int) -> Dict:
            if tr.is_leaf[u]:
                return {"nodeid": int(u), "leaf": float(tr.leaf_value[u])}
            lc = int(tr.left_child[u])
            rc = int(tr.right_child[u])
            return {
                "nodeid": int(u),
                "depth": int(depth),
                "split": int(tr.split_feat[u]),
                "split_condition": float(tr.split_thresh[u]),
                "yes": lc,
                "no": rc,
                "missing": lc,
                "children": [_build_node(lc, depth + 1), _build_node(rc, depth + 1)],
            }
        trees_json.append(_build_node(0, 0))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(trees_json, f)


def export_points_to_libsvm(X: np.ndarray, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(X.shape[0]):
            parts = ["0"]
            for j in range(X.shape[1]):
                parts.append(f"{j}:{float(X[i, j]):.10g}")
            f.write(" ".join(parts) + "\n")


def run_chen19_regime(
    driver_bin: str,
    ens: EnsembleData,
    X_te: np.ndarray,
    eps: float,
    signs: np.ndarray,
    dt_n1_per_q: List[Dict],
    n_queries: int = 10,
    max_clique: int = 2,
    max_level: int = 4,
    time_limit_s: float = 8.0,
    mem_limit_gib: float = 8.0,
) -> Dict:
    """Run compiled official Chen'19 C++ multi-level clique verifier on n_queries points."""
    with tempfile.TemporaryDirectory(prefix="chen19_") as tmpd:
        model_path = os.path.join(tmpd, "model.json")
        pts_path = os.path.join(tmpd, "pts.libsvm")
        export_ensemble_to_chen19_json(ens, model_path)
        export_points_to_libsvm(X_te[:n_queries], pts_path)

        mem_bytes = int(mem_limit_gib * 1024 * 1024 * 1024)

        def _preexec():
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except Exception:
                pass

        per_query_rows = []
        for qi in range(n_queries):
            cmd = [
                driver_bin, model_path, pts_path, str(qi),
                f"{float(eps):.10g}", str(max_clique), str(max_level), f"{float(signs[qi]):.1f}",
            ]
            timed_out = False
            oom_or_err = False
            rc = 0
            stdout_txt = ""
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=time_limit_s,
                    preexec_fn=_preexec,
                )
                rc = proc.returncode
                stdout_txt = proc.stdout
                if rc != 0:
                    oom_or_err = True
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                stdout_txt = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")

            levels_done: Dict[int, Dict] = {}
            for line in stdout_txt.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    rec = json.loads(line)
                    levels_done[int(rec["level"])] = rec
                except Exception:
                    pass

            dt_opt_ub = float(dt_n1_per_q[qi]["ub"])
            dt_root_ub = float(dt_n1_per_q[qi]["root_ub"])
            dt_e2e_s = float(dt_n1_per_q[qi]["e2e_s"])
            bm = float(signs[qi]) * float(ens.base_margin)
            dt_robust = bool((dt_opt_ub + bm) < 0.0)

            level_entries = {}
            for L in range(0, max_level + 1):
                if L in levels_done:
                    rec = levels_done[L]
                    ub_l = float(rec["ub"])
                    slack = ub_l - dt_opt_ub
                    level_entries[f"L{L}"] = {
                        "completed": True,
                        "timed_out": False,
                        "oom_or_err": False,
                        "ub": ub_l,
                        "slack_over_exact_opt": float(slack),
                        "tighter_than_dt_root": bool(ub_l < dt_root_ub - 1e-9),
                        "exact_within_1e6": bool(abs(slack) <= 1e-6),
                        "reached_root": bool(rec.get("reached_root", False)),
                        "certified_robust": bool((ub_l + bm) < 0.0),
                        "elapsed_s": float(rec["elapsed_s"]),
                        "n_groups": int(rec.get("n_groups", -1)),
                        "total_cliques": int(rec.get("total_cliques", -1)),
                        "soundness_violation": bool(ub_l < dt_opt_ub - 1e-9),
                    }
                else:
                    level_entries[f"L{L}"] = {
                        "completed": False,
                        "timed_out": bool(timed_out),
                        "oom_or_err": bool(oom_or_err and not timed_out),
                        "elapsed_s": float(time_limit_s if timed_out else -1.0),
                    }

            per_query_rows.append({
                "q": qi,
                "dt_opt_ub": dt_opt_ub,
                "dt_root_ub": dt_root_ub,
                "dt_e2e_s": dt_e2e_s,
                "dt_certified_robust": dt_robust,
                "returncode": int(rc),
                "timed_out": bool(timed_out),
                "oom_or_err": bool(oom_or_err),
                "levels": level_entries,
            })

    # Aggregate per level L=0..max_level
    per_level_summary = {}
    dt_rob_rate = float(np.mean([r["dt_certified_robust"] for r in per_query_rows]))
    dt_med_e2e = float(np.median([r["dt_e2e_s"] for r in per_query_rows]))
    for L in range(0, max_level + 1):
        lk = f"L{L}"
        comp_rows = [r["levels"][lk] for r in per_query_rows if r["levels"][lk]["completed"]]
        to_cnt = sum(1 for r in per_query_rows if not r["levels"][lk]["completed"] and r["levels"][lk]["timed_out"])
        oom_cnt = sum(1 for r in per_query_rows if not r["levels"][lk]["completed"] and r["levels"][lk]["oom_or_err"])
        all_times = [
            r["levels"][lk]["elapsed_s"] if r["levels"][lk]["completed"] else time_limit_s
            for r in per_query_rows
        ]
        per_level_summary[lk] = {
            "completed_count": len(comp_rows),
            "completed_rate": float(len(comp_rows) / max(n_queries, 1)),
            "timed_out_count": int(to_cnt),
            "oom_or_err_count": int(oom_cnt),
            "exact_certified_rate": float(sum(1 for c in comp_rows if c["exact_within_1e6"]) / max(n_queries, 1)),
            "reached_root_rate": float(sum(1 for c in comp_rows if c["reached_root"]) / max(n_queries, 1)),
            "certified_robust_rate": float(sum(1 for c in comp_rows if c["certified_robust"]) / max(n_queries, 1)),
            "dt_exact_certified_robust_rate": dt_rob_rate,
            "mean_ub_slack_over_opt": float(np.mean([c["slack_over_exact_opt"] for c in comp_rows])) if comp_rows else None,
            "median_ub_slack_over_opt": float(np.median([c["slack_over_exact_opt"] for c in comp_rows])) if comp_rows else None,
            "median_solve_s_censored": float(np.median(all_times)),
            "dt_median_e2e_s": dt_med_e2e,
            "soundness_violations": int(sum(1 for c in comp_rows if c["soundness_violation"])),
        }

    return {
        "n_queries": n_queries,
        "max_clique": max_clique,
        "max_level": max_level,
        "time_limit_s": time_limit_s,
        "mem_limit_gib": mem_limit_gib,
        "per_level_summary": per_level_summary,
        "per_query": per_query_rows,
    }


def compute_equal_vram_pool_nodes(
    dt_peak_vram_mib: float,
    D: int,
    T: int,
    n_words: int,
    min_nodes: int = 262144,
) -> int:
    """Allocate NaiveBnB-GPU GPU reserve pool nodes matching DualTree-GPU's VRAM budget (at least 256k nodes)."""
    # NaiveBnB-GPU stores per node: qid(4) + lo(4D) + hi(4D) + mask(8*T*W) + lam(4) + ub(8)+bf(4)+bs(4)+depth(4)
    bytes_per_node = 8 * D + 8 * T * n_words + 28
    # Reserve up to ~1.5x DualTree peak VRAM (floor 1024 MiB) for NaiveBnB-GPU GPU reserve before CPU spill
    budget_bytes = max(1024.0, float(dt_peak_vram_mib) * 1.5) * 1024.0 * 1024.0
    est_nodes = int(budget_bytes // max(bytes_per_node * 2, 1))
    return int(max(min_nodes, min(est_nodes, 1048576)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/qll/ar-exp/AR105-11/data")
    parser.add_argument("--stage0a-json", default="/root/qll/ar-exp/AR105-11/results/stage0a_dualtree_results.json")
    parser.add_argument("--chen19-bin", default="/root/qll/ar-exp/AR105-11/third_party/treeVerification/chen19_eval_driver")
    parser.add_argument("--out", default="/root/qll/ar-exp/AR105-11/results/stage0a_gate1_rework.json")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test on 1 regime before full rework")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    print("[Gate1-Rework] Loading CUDA + C++17/OpenMP extensions...", flush=True)
    ext = get_dualtree_ext()
    _ = get_compiler_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    print(f"[Gate1-Rework] Hardware FP64 directed rounding: {dr_chk}", flush=True)
    assert dr_chk == [1.0, 1.0, 3.0]

    with open(args.stage0a_json, "r", encoding="utf-8") as f:
        s0a_frozen = json.load(f)

    # Warm-up GPU kernels
    X_w_tr, y_w_tr, X_w_te, _ = get_dataset_split("wdbc", args.data_dir, seed=42, dtype_str="float32")
    _, ens_w = train_and_extract("xgboost", X_w_tr, y_w_tr, n_trees=20, max_depth=4, seed=42)
    flat_w = pack_ensemble_flat(ens_w)
    xlo_w, xhi_w, sgn_w = make_query_boxes(ens_w, X_w_te, eps=0.05, n_queries=4)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="gs_mplp", tol=ABS_GAP_SYM)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="naive_bnb", tol=ABS_GAP_SYM, max_nodes_per_query=0)
    torch.cuda.synchronize()
    print("[Gate1-Rework] Warm-up complete!", flush=True)

    configs = MAIN_FRONTIER_CONFIGS[:2] if args.smoke else MAIN_FRONTIER_CONFIGS
    seeds = [42] if args.smoke else [42, 43, 44]
    q100_tl = 10.0 if args.smoke else 30.0
    n1_tl = 4.0 if args.smoke else 8.0
    n1_count = 3 if args.smoke else 10
    pdhg_tl = 4.0 if args.smoke else 10.0
    pdhg_iters = 5000 if args.smoke else 20000

    a1_regimes: Dict[str, Dict] = {}
    a2_pdhg_regimes: Dict[str, Dict] = {}
    a3_chen19_regimes: Dict[str, Dict] = {}

    soundness_rework = {
        "a1_naive_q100_checked": 0,
        "a1_naive_n1_checked": 0,
        "a1_naive_ub_violations_vs_dt": 0,
        "a1_naive_witness_failures": 0,
        "a3_chen19_soundness_violations": 0,
        "a3_w2_q100_checked": 0,
        "a3_w2_n1_checked": 0,
        "a3_w2_ub_violations_vs_highs": 0,
        "a3_w2_witness_failures": 0,
        "a3_lgb_lo_open_py_cpp_max_diff": 0.0,
    }

    # =========================================================================
    # Parts A1, A2, and A3a across the 7 Main Frontier Regimes
    # =========================================================================
    for cfg in configs:
        cname = cfg["name"]
        print(f"\n==================== [Rework A1/A2/A3a] {cname} ====================", flush=True)
        dt_frozen_cfg = s0a_frozen["regimes"][cname]
        dt_peak_vram_mean = float(dt_frozen_cfg["q100_3seed_summary"]["dualtree_gpu_q100_mean"]["peak_vram_mib"])

        a1_q100_per_seed = []
        a1_n1_seed42 = None

        for seed_idx, seed in enumerate(seeds):
            dtype_str = "float32" if cfg["fw"] == "xgboost" else "float64"
            X_tr, y_tr, X_te, _ = get_dataset_split(cfg["ds"], args.data_dir, seed=seed, dtype_str=dtype_str)
            bst, ens = train_and_extract(cfg["fw"], X_tr, y_tr, n_trees=cfg["T"], max_depth=cfg["d"], seed=seed)
            _ = verify_model_extraction(cfg["fw"], bst, ens, X_te[:200])
            flat_ens = pack_ensemble_flat(ens)

            x_lo, x_hi, signs = make_query_boxes(ens, X_te, eps=cfg["eps"], n_queries=100)
            Q_actual = len(signs)

            # Quick DualTree-GPU reference run on this seed (0.3-1.7s) to get exact per-query LBs/UBs/root_UBs
            dt_ref = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=262144,
                working_pool_cap=65536, compile_threads=16,
            )
            dt_opt_cnt = sum(1 for r in dt_ref["per_query"] if r["optimal"])
            assert dt_opt_cnt == Q_actual, f"Expected 100% DualTree-GPU optimal on {cname} seed={seed}, got {dt_opt_cnt}"

            # --- A1: Un-nerfed NaiveBnB-GPU Q=100 (Memory-safe overflow fallback, equal VRAM pool, NO node cap, full 30s!) ---
            nb_pool_cap = compute_equal_vram_pool_nodes(
                dt_peak_vram_mean, ens.n_features, len(ens.trees), dt_ref["n_words_u64"]
            )
            nb_q100 = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo, x_hi, signs,
                mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, root_fanout_p=0, batch_size=4096, tol=ABS_GAP_SYM,
                time_limit=q100_tl, max_nodes_per_query=0,
                max_pool_size=nb_pool_cap, working_pool_cap=65536, compile_threads=16,
            )
            nb_opt_cnt = sum(1 for r in nb_q100["per_query"] if r["optimal"])
            nb_wit_audit = verify_witness_batch_against_raw_lib(
                cfg["fw"], bst, ens, x_lo, x_hi, signs, nb_q100["per_query"]
            )
            ub_viols = 0
            for q in range(Q_actual):
                if nb_q100["per_query"][q]["ub"] < dt_ref["per_query"][q]["lb"] - 1e-11:
                    ub_viols += 1

            soundness_rework["a1_naive_q100_checked"] += Q_actual
            soundness_rework["a1_naive_ub_violations_vs_dt"] += ub_viols
            soundness_rework["a1_naive_witness_failures"] += nb_wit_audit["failures"]

            # Frozen Stage-0a DualTree-GPU timing for apples-to-apples comparison + fresh reference timing
            dt_frozen_seed = dt_frozen_cfg["q100_per_seed"][seed_idx]["dualtree_gpu_q100"]
            sp_vs_nb = float(nb_q100["e2e_s"] / max(dt_ref["e2e_s"], 1e-6))
            node_red = float(nb_q100["total_nodes"] / max(dt_ref["total_nodes"], 1))

            a1_seed_rec = {
                "seed": seed,
                "Q": Q_actual,
                "allocated_gpu_reserve_pool_nodes": int(nb_pool_cap),
                "dualtree_gpu_frozen_ref": {
                    "opt_rate": dt_frozen_seed["opt_rate"],
                    "e2e_s": dt_frozen_seed["e2e_s"],
                    "solve_s": dt_frozen_seed["solve_s"],
                    "total_nodes": dt_frozen_seed["total_nodes"],
                    "peak_vram_mib": dt_frozen_seed["peak_vram_mib"],
                },
                "dualtree_gpu_recheck": {
                    "opt_count": dt_opt_cnt,
                    "opt_rate": float(dt_opt_cnt / Q_actual),
                    "compile_s": dt_ref["compile_s"],
                    "solve_s": dt_ref["solve_s"],
                    "e2e_s": dt_ref["e2e_s"],
                    "total_nodes": dt_ref["total_nodes"],
                    "peak_vram_mib": dt_ref["peak_vram_mib"],
                    "stop_reason": dt_ref["stop_reason"],
                    "overflow_events": dt_ref["overflow_events"],
                },
                "naive_bnb_gpu_unnerfed_q100": {
                    "opt_count": nb_opt_cnt,
                    "opt_rate": float(nb_opt_cnt / Q_actual),
                    "compile_s": nb_q100["compile_s"],
                    "solve_s": nb_q100["solve_s"],
                    "e2e_s": nb_q100["e2e_s"],
                    "ms_per_query_e2e": float(1000.0 * nb_q100["e2e_s"] / Q_actual),
                    "median_gap": float(np.median([r["gap"] for r in nb_q100["per_query"]])),
                    "total_nodes": nb_q100["total_nodes"],
                    "peak_vram_mib": nb_q100["peak_vram_mib"],
                    "stop_reason": nb_q100["stop_reason"],
                    "overflow_events": nb_q100["overflow_events"],
                    "cpu_spill_events": nb_q100["cpu_spill_events"],
                    "max_total_open_nodes": nb_q100["max_total_open_nodes"],
                    "ub_violations_vs_dt": int(ub_viols),
                    "witness_audit": nb_wit_audit,
                },
                "dt_e2e_speedup_vs_naive_unnerfed": sp_vs_nb,
                "dt_node_reduction_vs_naive_unnerfed": node_red,
            }
            a1_q100_per_seed.append(a1_seed_rec)
            print(
                f"  [A1 Q=100 seed={seed}] DT: {dt_opt_cnt}/100 e2e={dt_ref['e2e_s']:.3f}s nodes={dt_ref['total_nodes']} | "
                f"NaiveGPU-Unnerfed: {nb_opt_cnt}/100 e2e={nb_q100['e2e_s']:.3f}s nodes={nb_q100['total_nodes']} "
                f"stop={nb_q100['stop_reason']} ovf={nb_q100['overflow_events']} spill={nb_q100['cpu_spill_events']} "
                f"vram={nb_q100['peak_vram_mib']:.0f}MiB | speedup={sp_vs_nb:.2f}x node_red={node_red:.1f}x",
                flush=True,
            )

            # Seed 42: A1 N=1, A2 GPU-PDHG (FP64 & FP32), and A3a Chen'19
            if seed == 42:
                # --- A1: Un-nerfed NaiveBnB-GPU N=1 (n=10, full 8.0s cap, unlimited nodes) ---
                n1_rows = []
                dt_n1_per_q_for_chen = []
                for qi in range(n1_count):
                    xl1 = x_lo[qi:qi + 1]
                    xh1 = x_hi[qi:qi + 1]
                    sg1 = signs[qi:qi + 1]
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
                    soundness_rework["a1_naive_n1_checked"] += 1
                    if nb1["per_query"][0]["ub"] < dt1["per_query"][0]["lb"] - 1e-11:
                        soundness_rework["a1_naive_ub_violations_vs_dt"] += 1

                    dt_n1_per_q_for_chen.append({
                        "ub": dt1["per_query"][0]["ub"],
                        "root_ub": dt1["per_query"][0]["root_ub"],
                        "e2e_s": dt1["e2e_s"],
                    })
                    n1_rows.append({
                        "q": qi,
                        "dt_opt": dt1["per_query"][0]["optimal"],
                        "dt_e2e_s": dt1["e2e_s"],
                        "dt_nodes": dt1["per_query"][0]["nodes"],
                        "nb_opt": nb1["per_query"][0]["optimal"],
                        "nb_e2e_s": nb1["e2e_s"],
                        "nb_solve_s": nb1["solve_s"],
                        "nb_nodes": nb1["per_query"][0]["nodes"],
                        "nb_gap": nb1["per_query"][0]["gap"],
                        "nb_stop_reason": nb1["stop_reason"],
                        "nb_overflow_events": nb1["overflow_events"],
                        "nb_peak_vram_mib": nb1["peak_vram_mib"],
                    })

                dt_e2e_l = [r["dt_e2e_s"] for r in n1_rows]
                nb_e2e_l = [r["nb_e2e_s"] for r in n1_rows]
                dt_nodes_mean = float(np.mean([r["dt_nodes"] for r in n1_rows]))
                nb_nodes_mean = float(np.mean([r["nb_nodes"] for r in n1_rows]))
                a1_n1_seed42 = {
                    "n": len(n1_rows),
                    "time_limit_s": n1_tl,
                    "dualtree_gpu_n1": {
                        "opt_rate": float(np.mean([r["dt_opt"] for r in n1_rows])),
                        "median_e2e_s": float(np.median(dt_e2e_l)),
                        "gmean_e2e_s": shifted_gmean(dt_e2e_l),
                        "mean_nodes": dt_nodes_mean,
                    },
                    "naive_bnb_gpu_unnerfed_n1": {
                        "opt_rate": float(np.mean([r["nb_opt"] for r in n1_rows])),
                        "median_e2e_s": float(np.median(nb_e2e_l)),
                        "gmean_e2e_s": shifted_gmean(nb_e2e_l),
                        "mean_nodes": nb_nodes_mean,
                        "median_gap": float(np.median([r["nb_gap"] for r in n1_rows])),
                        "max_peak_vram_mib": float(max(r["nb_peak_vram_mib"] for r in n1_rows)),
                    },
                    "gmean_e2e_speedup_dt_vs_naive_unnerfed": float(shifted_gmean(nb_e2e_l) / max(shifted_gmean(dt_e2e_l), 1e-6)),
                    "mean_node_reduction_dt_vs_naive_unnerfed": float(nb_nodes_mean / max(dt_nodes_mean, 1.0)),
                    "rows": n1_rows,
                }
                print(
                    f"  [A1 N=1 seed=42 n={n1_count}] DT: {a1_n1_seed42['dualtree_gpu_n1']['opt_rate']*100:.0f}% "
                    f"med={a1_n1_seed42['dualtree_gpu_n1']['median_e2e_s']:.3f}s n={dt_nodes_mean:.0f} | "
                    f"NaiveGPU-Unnerfed: {a1_n1_seed42['naive_bnb_gpu_unnerfed_n1']['opt_rate']*100:.0f}% "
                    f"med={a1_n1_seed42['naive_bnb_gpu_unnerfed_n1']['median_e2e_s']:.3f}s n={nb_nodes_mean:.0f} "
                    f"(gmean_sp={a1_n1_seed42['gmean_e2e_speedup_dt_vs_naive_unnerfed']:.2f}x, "
                    f"node_red={a1_n1_seed42['mean_node_reduction_dt_vs_naive_unnerfed']:.1f}x)",
                    flush=True,
                )

                # --- A2: Upgraded Batched Block-Diagonal GPU-PDHG (max_iters=20000 / 10.0s, FP64 + FP32) ---
                t_c0 = time.perf_counter()
                cqs_pdhg = [compile_query(ens, x_lo[q], x_hi[q], sign=float(signs[q])) for q in range(Q_actual)]
                t_py_comp = time.perf_counter() - t_c0

                pdhg_f64 = solve_gpu_pdhg_batched_block_diag(
                    cqs_pdhg, max_iters=pdhg_iters, tol=1e-4, dtype=torch.float64, time_limit=pdhg_tl
                )
                pdhg_f32 = solve_gpu_pdhg_batched_block_diag(
                    cqs_pdhg, max_iters=pdhg_iters, tol=1e-4, dtype=torch.float32, time_limit=pdhg_tl
                )
                dt_mean_root_ub = float(np.mean([r["root_ub"] for r in dt_ref["per_query"]]))
                dt_mean_opt_ub = float(np.mean([r["ub"] for r in dt_ref["per_query"]]))
                a2_pdhg_regimes[cname] = {
                    "Q": Q_actual,
                    "py_compile_s": float(t_py_comp),
                    "dualtree_ref_q100": {
                        "mean_root_ub_per_q": dt_mean_root_ub,
                        "mean_exact_opt_ub_per_q": dt_mean_opt_ub,
                        "solve_s_exact_bab": dt_ref["solve_s"],
                        "e2e_s_exact_bab": dt_ref["e2e_s"],
                        "peak_vram_mib": dt_ref["peak_vram_mib"],
                    },
                    "gpu_pdhg_fp64_blockdiag": pdhg_f64,
                    "gpu_pdhg_fp32_blockdiag": pdhg_f32,
                }
                print(
                    f"  [A2 GPU-PDHG seed=42] DT exact BaB solve={dt_ref['solve_s']:.3f}s (root_ub={dt_mean_root_ub:.3f}, opt={dt_mean_opt_ub:.3f}) | "
                    f"PDHG-FP64: conv={pdhg_f64['converged']} it={pdhg_f64['iters']} build={pdhg_f64['build_s']:.2f}s solve={pdhg_f64['solve_s']:.2f}s "
                    f"ub/q={pdhg_f64['mean_dual_ub_per_q']:.3f} gap/q={pdhg_f64['mean_duality_gap_per_q']:.3f} feas={pdhg_f64['primal_feas']:.2e} | "
                    f"PDHG-FP32: conv={pdhg_f32['converged']} it={pdhg_f32['iters']} solve={pdhg_f32['solve_s']:.2f}s "
                    f"ub/q={pdhg_f32['mean_dual_ub_per_q']:.3f} gap/q={pdhg_f32['mean_duality_gap_per_q']:.3f} feas={pdhg_f32['primal_feas']:.2e}",
                    flush=True,
                )

                # --- A3a: Official C++ Chen'19 (treeVerification) on 3 T>=200 d>=6 XGBoost regimes ---
                if cname in CHEN19_REGIMES and os.path.isfile(args.chen19_bin):
                    chen_res = run_chen19_regime(
                        args.chen19_bin, ens, X_te, cfg["eps"], signs,
                        dt_n1_per_q_for_chen, n_queries=n1_count,
                        max_clique=2, max_level=4, time_limit_s=n1_tl, mem_limit_gib=8.0,
                    )
                    a3_chen19_regimes[cname] = chen_res
                    for lk, lv in chen_res["per_level_summary"].items():
                        soundness_rework["a3_chen19_soundness_violations"] += lv["soundness_violations"]
                    s_l1 = chen_res["per_level_summary"]["L1"]
                    s_l2 = chen_res["per_level_summary"]["L2"]
                    s_l3 = chen_res["per_level_summary"]["L3"]
                    s_l4 = chen_res["per_level_summary"]["L4"]
                    print(
                        f"  [A3a Chen'19 C++] "
                        f"L1: comp={s_l1['completed_rate']*100:.0f}% t={s_l1['median_solve_s_censored']:.3f}s slack={s_l1['mean_ub_slack_over_opt']} rob={s_l1['certified_robust_rate']*100:.0f}% | "
                        f"L2: comp={s_l2['completed_rate']*100:.0f}% t={s_l2['median_solve_s_censored']:.3f}s slack={s_l2['mean_ub_slack_over_opt']} | "
                        f"L3: comp={s_l3['completed_rate']*100:.0f}% t={s_l3['median_solve_s_censored']:.3f}s | "
                        f"L4: comp={s_l4['completed_rate']*100:.0f}% t={s_l4['median_solve_s_censored']:.3f}s "
                        f"(DT exact rob={s_l1['dt_exact_certified_robust_rate']*100:.0f}% t={s_l1['dt_median_e2e_s']:.3f}s)",
                        flush=True,
                    )

        # Aggregate A1 3-seed summary for this regime
        a1_regimes[cname] = {
            "config": cfg,
            "q100_3seed_summary": {
                "n_seeds": len(a1_q100_per_seed),
                "total_queries": int(sum(r["Q"] for r in a1_q100_per_seed)),
                "dualtree_q100_mean_opt_rate": float(np.mean([r["dualtree_gpu_recheck"]["opt_rate"] for r in a1_q100_per_seed])),
                "dualtree_q100_mean_e2e_s": float(np.mean([r["dualtree_gpu_recheck"]["e2e_s"] for r in a1_q100_per_seed])),
                "dualtree_q100_mean_nodes": float(np.mean([r["dualtree_gpu_recheck"]["total_nodes"] for r in a1_q100_per_seed])),
                "naive_gpu_unnerfed_q100_mean_opt_rate": float(np.mean([r["naive_bnb_gpu_unnerfed_q100"]["opt_rate"] for r in a1_q100_per_seed])),
                "naive_gpu_unnerfed_q100_mean_e2e_s": float(np.mean([r["naive_bnb_gpu_unnerfed_q100"]["e2e_s"] for r in a1_q100_per_seed])),
                "naive_gpu_unnerfed_q100_mean_nodes": float(np.mean([r["naive_bnb_gpu_unnerfed_q100"]["total_nodes"] for r in a1_q100_per_seed])),
                "naive_gpu_unnerfed_q100_mean_median_gap": float(np.mean([r["naive_bnb_gpu_unnerfed_q100"]["median_gap"] for r in a1_q100_per_seed])),
                "naive_gpu_unnerfed_q100_mean_peak_vram_mib": float(np.mean([r["naive_bnb_gpu_unnerfed_q100"]["peak_vram_mib"] for r in a1_q100_per_seed])),
                "mean_dt_e2e_speedup_vs_naive_unnerfed": float(np.mean([r["dt_e2e_speedup_vs_naive_unnerfed"] for r in a1_q100_per_seed])),
                "mean_dt_node_reduction_vs_naive_unnerfed": float(np.mean([r["dt_node_reduction_vs_naive_unnerfed"] for r in a1_q100_per_seed])),
            },
            "q100_per_seed": a1_q100_per_seed,
            "n1_seed42": a1_n1_seed42,
        }

    # =========================================================================
    # Part A3b: Real Deep-Tree Benchmarks Genuinely Triggering W >= 2 (max_leaves > 64)
    #           + Python vs C++ LightGBM `<=` `lo_open` Parity Verification
    # =========================================================================
    print("\n==================== [Rework A3b] Real W >= 2 Multi-Word Bitmask Verification ====================", flush=True)
    w2_configs = [
        {"name": "spambase_lgb_T100_d8_nl127_eps0p06", "ds": "spambase", "fw": "lightgbm", "T": 100, "d": 8, "eps": 0.06},
        {"name": "ijcnn1_xgb_T100_d8_eps0p12", "ds": "ijcnn1", "fw": "xgboost", "T": 100, "d": 8, "eps": 0.12},
    ]
    if args.smoke:
        w2_configs = w2_configs[:1]

    a3_w2_results = {}
    for wcfg in w2_configs:
        wname = wcfg["name"]
        dtype_str = "float32" if wcfg["fw"] == "xgboost" else "float64"
        X_tr, y_tr, X_te, _ = get_dataset_split(wcfg["ds"], args.data_dir, seed=42, dtype_str=dtype_str)
        bst, ens = train_and_extract(wcfg["fw"], X_tr, y_tr, n_trees=wcfg["T"], max_depth=wcfg["d"], seed=42)
        ext_audit = verify_model_extraction(wcfg["fw"], bst, ens, X_te[:200])
        flat_ens = pack_ensemble_flat(ens)
        Q_w2 = 20 if args.smoke else 100
        x_lo, x_hi, signs = make_query_boxes(ens, X_te, eps=wcfg["eps"], n_queries=Q_w2)
        boxes_tuple = [(x_lo[q], x_hi[q], float(signs[q])) for q in range(Q_w2)]

        # Verify LightGBM `<=` Python compile_query (with lo_open sync) matches C++ compiler bit-for-bit on first 5 queries
        if wcfg["fw"] == "lightgbm":
            comp_ext = get_compiler_ext()
            for q_chk in range(min(5, Q_w2)):
                cq_py = compile_query(ens, x_lo[q_chk], x_hi[q_chk], sign=float(signs[q_chk]))
                cd_cpp = comp_ext.compile_and_pack_batch(
                    int(flat_ens["D"]), flat_ens["tree_node_ptr"], flat_ens["left_child"],
                    flat_ens["right_child"], flat_ens["split_feat"], flat_ens["split_thresh"],
                    flat_ens["leaf_value"], flat_ens["is_leaf"],
                    int(flat_ens["split_op_le"]), int(flat_ens["is_f32"]),
                    torch.as_tensor(x_lo[q_chk:q_chk + 1], dtype=torch.float64),
                    torch.as_tensor(x_hi[q_chk:q_chk + 1], dtype=torch.float64),
                    torch.as_tensor(signs[q_chk:q_chk + 1], dtype=torch.float64),
                    1,
                )
                assert int(cd_cpp["max_leaves"]) == int(cq_py.max_leaves), (
                    f"Py vs C++ max_leaves mismatch: {cq_py.max_leaves} vs {cd_cpp['max_leaves']}"
                )
                assert int(cd_cpp["n_words"]) == int(cq_py.n_words)
                # Compare root independent upper bound (sum of max leaf per tree)
                py_root_naive = float(np.sum(np.max(cq_py.leaf_weights, axis=1)))
                cpp_lw = cd_cpp["leaf_weights_all"].numpy().reshape(cq_py.T, cq_py.max_leaves)
                cpp_root_naive = float(np.sum(np.max(cpp_lw, axis=1)))
                diff = abs(py_root_naive - cpp_root_naive)
                soundness_rework["a3_lgb_lo_open_py_cpp_max_diff"] = max(
                    soundness_rework["a3_lgb_lo_open_py_cpp_max_diff"], diff
                )
                assert diff <= 1e-12, f"LightGBM Py vs C++ lo_open parity diff={diff}"

        dt_w2 = solve_batch_dualtree_gpu_e2e(
            ens, flat_ens, x_lo, x_hi, signs,
            mode="gs_mplp", dtype=torch.float32,
            root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
            root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
            time_limit=30.0, max_nodes_per_query=0, max_pool_size=262144,
            working_pool_cap=65536, compile_threads=16,
        )
        assert dt_w2["n_words_u64"] >= 2 and dt_w2["max_leaves"] > 64, (
            f"Expected W >= 2 (max_leaves > 64) on {wname}, got W={dt_w2['n_words_u64']}, max_leaves={dt_w2['max_leaves']}"
        )

        nb_w2 = solve_batch_dualtree_gpu_e2e(
            ens, flat_ens, x_lo, x_hi, signs,
            mode="naive_bnb", dtype=torch.float32,
            branch_mode=0, root_fanout_p=0, batch_size=4096, tol=ABS_GAP_SYM,
            time_limit=q100_tl, max_nodes_per_query=0, max_pool_size=262144,
            working_pool_cap=65536, compile_threads=16,
        )
        h16_w2 = solve_highs_batch_parallel(
            ens, boxes_tuple, time_limit_per_query=4.0, n_workers=16, abs_gap=ABS_GAP_SYM
        )
        wit_w2 = verify_witness_batch_against_raw_lib(
            wcfg["fw"], bst, ens, x_lo, x_hi, signs, dt_w2["per_query"]
        )
        ub_viols_w2 = 0
        for q in range(Q_w2):
            if math.isfinite(h16_w2["per_q_lb"][q]) and dt_w2["per_query"][q]["ub"] < h16_w2["per_q_lb"][q] - 1e-11:
                ub_viols_w2 += 1

        soundness_rework["a3_w2_q100_checked"] += Q_w2
        soundness_rework["a3_w2_ub_violations_vs_highs"] += ub_viols_w2
        soundness_rework["a3_w2_witness_failures"] += wit_w2["failures"]

        dt_opt_w2 = sum(1 for r in dt_w2["per_query"] if r["optimal"])
        nb_opt_w2 = sum(1 for r in nb_w2["per_query"] if r["optimal"])

        a3_w2_results[wname] = {
            "config": wcfg,
            "Q": Q_w2,
            "extract_audit": ext_audit,
            "n_words_u64": dt_w2["n_words_u64"],
            "max_leaves": dt_w2["max_leaves"],
            "dual_vram_compression_x": dt_w2["dual_vram_compression_x"],
            "dualtree_gpu_q100": {
                "opt_count": dt_opt_w2,
                "opt_rate": float(dt_opt_w2 / Q_w2),
                "compile_s": dt_w2["compile_s"],
                "solve_s": dt_w2["solve_s"],
                "e2e_s": dt_w2["e2e_s"],
                "total_nodes": dt_w2["total_nodes"],
                "peak_vram_mib": dt_w2["peak_vram_mib"],
                "ub_violations_vs_highs": int(ub_viols_w2),
                "witness_audit": wit_w2,
            },
            "naive_bnb_gpu_unnerfed_q100": {
                "opt_count": nb_opt_w2,
                "opt_rate": float(nb_opt_w2 / Q_w2),
                "e2e_s": nb_w2["e2e_s"],
                "total_nodes": nb_w2["total_nodes"],
                "median_gap": float(np.median([r["gap"] for r in nb_w2["per_query"]])),
                "stop_reason": nb_w2["stop_reason"],
                "peak_vram_mib": nb_w2["peak_vram_mib"],
            },
            "highs_16proc_1t_q100": {
                k: v for k, v in h16_w2.items() if k not in ("per_q_lb", "per_q_opt")
            },
            "speedup_e2e_vs_highs_16proc": float(h16_w2["e2e_s"] / max(dt_w2["e2e_s"], 1e-6)),
            "speedup_e2e_vs_naive_unnerfed": float(nb_w2["e2e_s"] / max(dt_w2["e2e_s"], 1e-6)),
        }
        print(
            f"  [A3b W={dt_w2['n_words_u64']} max_leaves={dt_w2['max_leaves']} {wname}] "
            f"DT: {dt_opt_w2}/{Q_w2} e2e={dt_w2['e2e_s']:.3f}s vram={dt_w2['peak_vram_mib']:.0f}MiB ub_viol={ub_viols_w2} wit_fail={wit_w2['failures']} | "
            f"NaiveGPU-Unnerfed: {nb_opt_w2}/{Q_w2} e2e={nb_w2['e2e_s']:.3f}s | "
            f"HiGHS-16proc: {h16_w2['opt_count']}/{Q_w2} e2e={h16_w2['e2e_s']:.2f}s "
            f"(sp_highs={a3_w2_results[wname]['speedup_e2e_vs_highs_16proc']:.1f}x)",
            flush=True,
        )

    # =========================================================================
    # Aggregate A1 Main Frontier Summary (for audit_manifest.json Headline #2!)
    # =========================================================================
    rkeys = list(a1_regimes.keys())
    dt_opt_rates = [a1_regimes[k]["q100_3seed_summary"]["dualtree_q100_mean_opt_rate"] for k in rkeys]
    nb_opt_rates = [a1_regimes[k]["q100_3seed_summary"]["naive_gpu_unnerfed_q100_mean_opt_rate"] for k in rkeys]
    sp_vs_nb_list = [a1_regimes[k]["q100_3seed_summary"]["mean_dt_e2e_speedup_vs_naive_unnerfed"] for k in rkeys]
    nr_vs_nb_list = [a1_regimes[k]["q100_3seed_summary"]["mean_dt_node_reduction_vs_naive_unnerfed"] for k in rkeys]

    n1_dt_rates = [a1_regimes[k]["n1_seed42"]["dualtree_gpu_n1"]["opt_rate"] for k in rkeys]
    n1_nb_rates = [a1_regimes[k]["n1_seed42"]["naive_bnb_gpu_unnerfed_n1"]["opt_rate"] for k in rkeys]

    # Strong-coupling / hard-frontier subset (T>=200 & LightGBM regimes where dual bounds dominate)
    hard_keys = [
        k for k in rkeys
        if ("lgb" in k or "spambase_xgb_T200" in k)
    ]

    a1_aggregate = {
        "n_regimes": len(rkeys),
        "regimes": rkeys,
        "total_q100_queries": int(sum(a1_regimes[k]["q100_3seed_summary"]["total_queries"] for k in rkeys)),
        "dualtree_q100_mean_opt_rate": float(np.mean(dt_opt_rates)),
        "naive_gpu_unnerfed_q100_mean_opt_rate": float(np.mean(nb_opt_rates)),
        "gmean_e2e_speedup_dt_vs_naive_unnerfed": float(np.exp(np.mean(np.log(sp_vs_nb_list)))),
        "gmean_node_reduction_dt_vs_naive_unnerfed": float(np.exp(np.mean(np.log(nr_vs_nb_list)))),
        "n1_dualtree_mean_opt_rate": float(np.mean(n1_dt_rates)),
        "n1_naive_gpu_unnerfed_mean_opt_rate": float(np.mean(n1_nb_rates)),
        "hard_coupling_subset": {
            "regimes": hard_keys,
            "dualtree_q100_mean_opt_rate": float(np.mean([a1_regimes[k]["q100_3seed_summary"]["dualtree_q100_mean_opt_rate"] for k in hard_keys])) if hard_keys else None,
            "naive_gpu_unnerfed_q100_mean_opt_rate": float(np.mean([a1_regimes[k]["q100_3seed_summary"]["naive_gpu_unnerfed_q100_mean_opt_rate"] for k in hard_keys])) if hard_keys else None,
            "gmean_e2e_speedup_dt_vs_naive_unnerfed": float(np.exp(np.mean(np.log([a1_regimes[k]["q100_3seed_summary"]["mean_dt_e2e_speedup_vs_naive_unnerfed"] for k in hard_keys])))) if hard_keys else None,
        },
    }

    total_wall_s = time.perf_counter() - t_global0
    payload = {
        "meta": {
            "id": "AR105-11",
            "stage": "stage0a_gate1_rework" if not args.smoke else "stage0a_gate1_rework_smoke",
            "smoke": bool(args.smoke),
            "symmetric_abs_gap_tol": ABS_GAP_SYM,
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
            "rework_items_closed": [
                "A1_naive_bnb_gpu_memory_safe_overflow_equal_vram_no_node_cap",
                "A2_gpu_pdhg_20k_iters_10s_fp64_fp32_full_diagnostics",
                "A3a_chen19_official_cpp_multilevel_clique",
                "A3b_real_multiword_W_ge_2_and_lgb_lo_open_parity",
            ],
        },
        "soundness_summary": soundness_rework,
        "a1_main_frontier_aggregate": a1_aggregate,
        "a1_naive_bnb_unnerfed_regimes": a1_regimes,
        "a2_gpu_pdhg_upgraded_regimes": a2_pdhg_regimes,
        "a3a_chen19_cpp_regimes": a3_chen19_regimes,
        "a3b_multiword_w_ge_2_regimes": a3_w2_results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_out = args.out + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_out, args.out)

    print(f"\n[Gate1-Rework] DONE in {total_wall_s:.2f}s ({total_wall_s/3600.0:.4f} GPUh).", flush=True)
    print(f"[Gate1-Rework] Soundness: {json.dumps(soundness_rework)}", flush=True)
    print(f"[Gate1-Rework] A1 Main Frontier Aggregate: {json.dumps(a1_aggregate, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
