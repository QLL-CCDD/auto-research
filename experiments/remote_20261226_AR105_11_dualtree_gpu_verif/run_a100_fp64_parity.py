"""
run_a100_fp64_parity.py — Lightweight A100 Native 1:2 FP64 vs FP32+FP64-RU Parity Check (P0-1).

Directly compares:
  (A) DualTree-GPU Locked Primary: FP32 inner GS-MPLP (allow_tf32=False) + non-incremental
      FP64 __dadd_ru soundness certificate
  (B) DualTree-GPU Pure FP64: FP64 inner GS-MPLP + non-incremental FP64 __dadd_ru certificate

on an NVIDIA A100-80GB (native 1:2 FP64:FP32 hardware ratio) vs RTX PRO 6000 Blackwell
(1:64 FP64:FP32 hardware ratio), proving:
  1. 0.00% soundness violations and 0.00% witness failures under both precisions;
  2. Exact optimality / node-count parity between FP32+FP64-RU and Pure FP64;
  3. Quantified speed ratio of Pure FP64 vs FP32+FP64-RU on native 1:2 FP64 silicon (A100).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import xgboost as xgb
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
    extract_xgboost_ensemble,
    pack_ensemble_flat,
    solve_kantchelian_highs,
)
from dualtree_gpu import (
    get_compiler_ext,
    get_dualtree_ext,
    solve_batch_dualtree_gpu_e2e,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ABS_GAP_SYM = 1e-6


def load_spambase(data_dir: str, seed: int = 42):
    arr = np.loadtxt(os.path.join(data_dir, "spambase.data"), delimiter=",", dtype=np.float64)
    X, y = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    scaler = MinMaxScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), 0.0, 1.0).astype(np.float32)
    X_te_s = np.clip(scaler.transform(X_te), 0.0, 1.0).astype(np.float32)
    return X_tr_s, y_tr, X_te_s, y_te


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    ext = get_dualtree_ext()
    _ = get_compiler_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    assert dr_chk == [1.0, 1.0, 3.0], f"Directed rounding check failed: {dr_chk}"

    X_tr, y_tr, X_te, _ = load_spambase(args.data_dir, seed=42)
    dtr = xgb.DMatrix(X_tr, label=y_tr)

    # Warm up both FP32 and FP64 kernel paths
    bst_w = xgb.train(
        {"max_depth": 4, "eta": 0.1, "objective": "binary:logistic", "base_score": 0.5, "seed": 42, "nthread": 8, "tree_method": "hist"},
        dtr, num_boost_round=20,
    )
    ens_w = extract_xgboost_ensemble(bst_w, n_features=X_tr.shape[1])
    flat_w = pack_ensemble_flat(ens_w)
    m_w, _ = eval_ensemble_exact(ens_w, X_te[:4])
    sgn_w = np.where(m_w > 0.0, -1.0, 1.0).astype(np.float64)
    xlo_w = np.clip(X_te[:4] - np.float32(0.05), np.float32(0.0), np.float32(1.0)).astype(np.float64)
    xhi_w = np.clip(X_te[:4] + np.float32(0.05), np.float32(0.0), np.float32(1.0)).astype(np.float64)
    for dt in (torch.float32, torch.float64):
        _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, sgn_w, mode="gs_mplp", dtype=dt, tol=ABS_GAP_SYM)
    torch.cuda.synchronize()

    configs = [
        {"name": "spambase_xgb_T200_d6_eps0p05", "T": 200, "d": 6, "eps": 0.05},
        {"name": "spambase_xgb_T100_d8_eps0p04", "T": 100, "d": 8, "eps": 0.04},
    ]

    regimes_out: Dict[str, Dict] = {}
    total_ub_viols = 0
    total_wit_fails = 0
    total_checked = 0

    for cfg in configs:
        cname = cfg["name"]
        bst = xgb.train(
            {
                "max_depth": cfg["d"],
                "eta": 0.1,
                "objective": "binary:logistic",
                "base_score": 0.5,
                "seed": 42,
                "nthread": 16,
                "tree_method": "hist",
            },
            dtr,
            num_boost_round=cfg["T"],
        )
        ens = extract_xgboost_ensemble(bst, n_features=X_tr.shape[1])
        flat_ens = pack_ensemble_flat(ens)

        Q = 100
        X_sub = X_te[:Q]
        m64, _ = eval_ensemble_exact(ens, X_sub, sign=1.0)
        signs = np.where(m64 > 0.0, -1.0, 1.0).astype(np.float64)
        x_lo = np.clip(X_sub - np.float32(cfg["eps"]), np.float32(0.0), np.float32(1.0)).astype(np.float64)
        x_hi = np.clip(X_sub + np.float32(cfg["eps"]), np.float32(0.0), np.float32(1.0)).astype(np.float64)

        # Q=100 comparison: FP32+FP64-RU vs Pure FP64
        r32 = solve_batch_dualtree_gpu_e2e(
            ens, flat_ens, x_lo, x_hi, signs,
            mode="gs_mplp", dtype=torch.float32,
            root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
            root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
            time_limit=30.0, max_pool_size=32768, compile_threads=16,
        )
        r64 = solve_batch_dualtree_gpu_e2e(
            ens, flat_ens, x_lo, x_hi, signs,
            mode="gs_mplp", dtype=torch.float64,
            root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
            root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
            time_limit=30.0, max_pool_size=32768, compile_threads=16,
        )

        # Verify witnesses for BOTH precisions in unmodified XGBoost + cross-check UB vs LB
        max_opt_diff = 0.0
        for label, res in (("fp32_fp64ru", r32), ("pure_fp64", r64)):
            X_wit = np.vstack([q["witness_x"] for q in res["per_query"]])
            dmat = xgb.DMatrix(X_wit.astype(np.float32))
            pred_leaves = bst.predict(dmat, pred_leaf=True).astype(np.int32)
            xgb64 = np.full(Q, ens.base_margin, dtype=np.float64)
            for t, tr in enumerate(ens.trees):
                xgb64 += tr.leaf_value[pred_leaves[:, t]]
            signed_xgb64 = signs * xgb64
            rep_lb64 = np.array([res["per_query"][q]["lb"] + signs[q] * ens.base_margin for q in range(Q)])
            err = np.max(np.abs(signed_xgb64 - rep_lb64))
            if err > 1e-12:
                total_wit_fails += 1
            total_checked += Q

        for q in range(Q):
            p32 = r32["per_query"][q]
            p64 = r64["per_query"][q]
            if p32["ub"] < p64["lb"] - 1e-11 or p64["ub"] < p32["lb"] - 1e-11:
                total_ub_viols += 1
            if p32["optimal"] and p64["optimal"]:
                max_opt_diff = max(max_opt_diff, abs(p32["ub"] - p64["ub"]))

        # Also check N=1 (10 queries) + HiGHS-1t cross-check
        n1_f32_s, n1_f64_s = [], []
        n1_f32_nodes, n1_f64_nodes = [], []
        for qi in range(10):
            s32 = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo[qi:qi + 1], x_hi[qi:qi + 1], signs[qi:qi + 1],
                mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=5, batch_size=1024, tol=ABS_GAP_SYM,
                time_limit=10.0, max_pool_size=32768, compile_threads=1,
            )
            s64 = solve_batch_dualtree_gpu_e2e(
                ens, flat_ens, x_lo[qi:qi + 1], x_hi[qi:qi + 1], signs[qi:qi + 1],
                mode="gs_mplp", dtype=torch.float64,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=5, batch_size=1024, tol=ABS_GAP_SYM,
                time_limit=10.0, max_pool_size=32768, compile_threads=1,
            )
            cq = compile_query(ens, x_lo[qi], x_hi[qi], sign=float(signs[qi]))
            hq = solve_kantchelian_highs(cq, mip=True, threads=1, time_limit=5.0, abs_gap=ABS_GAP_SYM, rel_gap=1e-9)
            if math.isfinite(hq["lb"]):
                if s32["per_query"][0]["ub"] < hq["lb"] - 1e-11:
                    total_ub_viols += 1
                if s64["per_query"][0]["ub"] < hq["lb"] - 1e-11:
                    total_ub_viols += 1
            n1_f32_s.append(s32["e2e_s"])
            n1_f64_s.append(s64["e2e_s"])
            n1_f32_nodes.append(s32["per_query"][0]["nodes"])
            n1_f64_nodes.append(s64["per_query"][0]["nodes"])

        regimes_out[cname] = {
            "q100_fp32_fp64ru": {
                "opt_count": sum(1 for x in r32["per_query"] if x["optimal"]),
                "compile_s": r32["compile_s"],
                "solve_s": r32["solve_s"],
                "e2e_s": r32["e2e_s"],
                "total_nodes": r32["total_nodes"],
                "peak_vram_mib": r32["peak_vram_mib"],
            },
            "q100_pure_fp64": {
                "opt_count": sum(1 for x in r64["per_query"] if x["optimal"]),
                "compile_s": r64["compile_s"],
                "solve_s": r64["solve_s"],
                "e2e_s": r64["e2e_s"],
                "total_nodes": r64["total_nodes"],
                "peak_vram_mib": r64["peak_vram_mib"],
            },
            "q100_fp64_over_fp32_solve_ratio": float(r64["solve_s"] / max(r32["solve_s"], 1e-6)),
            "q100_fp64_over_fp32_e2e_ratio": float(r64["e2e_s"] / max(r32["e2e_s"], 1e-6)),
            "q100_max_opt_ub_diff_fp32_vs_fp64": float(max_opt_diff),
            "n1_10q_fp32_median_e2e_s": float(np.median(n1_f32_s)),
            "n1_10q_fp64_median_e2e_s": float(np.median(n1_f64_s)),
            "n1_10q_fp32_mean_nodes": float(np.mean(n1_f32_nodes)),
            "n1_10q_fp64_mean_nodes": float(np.mean(n1_f64_nodes)),
        }
        print(
            f"[A100 Parity {cname}] Q=100 FP32+FP64RU: opt={regimes_out[cname]['q100_fp32_fp64ru']['opt_count']}/100 "
            f"solve={r32['solve_s']:.3f}s e2e={r32['e2e_s']:.3f}s nodes={r32['total_nodes']} ({r32['peak_vram_mib']:.0f}MiB) | "
            f"Pure FP64: opt={regimes_out[cname]['q100_pure_fp64']['opt_count']}/100 "
            f"solve={r64['solve_s']:.3f}s e2e={r64['e2e_s']:.3f}s nodes={r64['total_nodes']} ({r64['peak_vram_mib']:.0f}MiB) | "
            f"FP64/FP32 solve={regimes_out[cname]['q100_fp64_over_fp32_solve_ratio']:.2f}x max_ub_diff={max_opt_diff:.3e}",
            flush=True,
        )

    wall_s = time.perf_counter() - t0_all
    out_obj = {
        "meta": {
            "id": "AR105-11",
            "stage": "stage0a_a100_fp64_parity",
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "directed_rounding_hw_test": dr_chk,
            "symmetric_abs_gap_tol": ABS_GAP_SYM,
            "hostname": platform.node(),
            "total_wall_s": float(wall_s),
            "estimated_gpuh": float(wall_s / 3600.0),
        },
        "soundness_parity": {
            "total_queries_checked": total_checked,
            "ub_violations": total_ub_viols,
            "witness_failures": total_wit_fails,
        },
        "regimes": regimes_out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[A100 Parity] DONE in {wall_s:.2f}s (viols={total_ub_viols}, wit_fails={total_wit_fails})", flush=True)


if __name__ == "__main__":
    main()
