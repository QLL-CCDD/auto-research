#!/usr/bin/env python3
"""
P1 Steelman (Audit #84): Active-Set Cutting-Plane Clarabel (0-GPUh CPU).
Runs iterative Top-2p cutting-plane Clarabel on Part 0 benchmarks and saves to results/p1_cutting_plane.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from datasets_part0 import (
    load_autompg_p25,
    load_communities_p100,
    load_diabetes_p64,
    load_superconductivity,
    make_synthetic_ar1,
)
from clarabel_sdp2 import self_test_clarabel_psd_order, solve_clarabel_cutting_plane
from rankonesdp_solver import thin_qr_gram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dd = Path(args.data_dir)
    out_path = Path(args.out)
    self_test_clarabel_psd_order()

    X_am, y_am, _ = load_autompg_p25(dd)
    X_di, y_di, _ = load_diabetes_p64()
    X_sc, y_sc, _ = load_superconductivity(dd, target_p=81)
    X_cm, y_cm, _ = load_communities_p100(dd)
    X_s50, y_s50, _ = make_synthetic_ar1(p=50, n=100, rho=0.90, k_true=8, snr=5.0, seed=42)
    X_s100, y_s100, _ = make_synthetic_ar1(p=100, n=200, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_s200, y_s200, _ = make_synthetic_ar1(p=200, n=400, rho=0.90, k_true=10, snr=5.0, seed=42)

    specs = [
        ("autompg_p25_lam0", X_am, y_am, 5, 0.0),
        ("syn_ar1_p50_rho0.90_lam0", X_s50, y_s50, 8, 0.0),
        ("diabetes_p64_lam5e-3", X_di, y_di, 8, 0.005),
        ("superconduct_p81_lam5e-3", X_sc, y_sc, 10, 0.005),
        ("communities_p99_lam5e-3", X_cm, y_cm, 10, 0.005),
        ("syn_ar1_p100_rho0.90_lam0", X_s100, y_s100, 10, 0.0),
        ("syn_p200_rho0.90_lam0", X_s200, y_s200, 10, 0.0),
    ]

    results = {}
    for name, X, y, k, lam in specs:
        Q, _ = thin_qr_gram(X, lam=lam)
        c = np.ascontiguousarray(X.T @ y, dtype=np.float64)
        y0 = float(y @ y)
        res = solve_clarabel_cutting_plane(
            Q, c, y0, k, max_rounds=5, batch_mult=2, eps_in=1e-4, tol=1e-8, time_limit_per_round=45.0
        )
        results[name] = {
            "p": int(X.shape[1]),
            "k": int(k),
            "lam": float(lam),
            "status": res["status"],
            "obj_val": res["obj_val"],
            "solve_time_s": res["solve_time_s"],
            "rounds": res["rounds"],
            "final_E_act": res["final_E_act"],
            "active_pair_frac": res["active_pair_frac"],
            "round_logs": res["round_logs"],
        }
        print(
            f"  [CP-Clarabel {name:26s}] p={X.shape[1]:3d} status={res['status']:12s} "
            f"time={res['solve_time_s']:6.2f}s rounds={res['rounds']} "
            f"|E_act|={res['final_E_act']:4d} ({res['active_pair_frac']*100:5.2f}%) obj={res['obj_val']:.6f}",
            flush=True,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)
    print(f"[DONE] Saved P1 cutting-plane Clarabel results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
