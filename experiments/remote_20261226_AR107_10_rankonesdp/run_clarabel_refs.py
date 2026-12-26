#!/usr/bin/env python3
"""
CPU-only Clarabel reference generator for AR107-10 Part 0 (Check 1 & Check 3).
Computes exact Atamturk-Gomez (1901.10334) sdp2_orig vs explicit kink-free sdp2_kinkfree,
sdp1 (OptPersp), diagonal perspective LB, primal UB_0, and Clarabel-dual Rump certificate.
Runs strictly on CPU so zero A100 GPU quota is spent waiting on interior-point solves.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np

from datasets_part0 import (
    load_autompg_p25,
    load_communities_p100,
    load_diabetes_p64,
    load_superconductivity,
    make_synthetic_ar1,
)
from clarabel_sdp2 import (
    self_test_clarabel_psd_order,
    solve_clarabel_cutting_plane,
    solve_clarabel_sdp,
    solve_diagonal_perspective_lb,
    solve_primal_l0_heuristic,
)
from rankonesdp_solver import thin_qr_gram
from rump_certificate import compute_rump_certificate


def atomic_write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--time-limit", type=float, default=240.0)
    args = ap.parse_args()

    dd = Path(args.data_dir)
    out_path = Path(args.out)
    self_test_clarabel_psd_order()

    X_am, y_am, m_am = load_autompg_p25(dd)
    X_di, y_di, m_di = load_diabetes_p64()
    X_cm, y_cm, m_cm = load_communities_p100(dd)
    X_sc, y_sc, m_sc = load_superconductivity(dd, target_p=81)
    X_s50, y_s50, m_s50 = make_synthetic_ar1(p=50, n=100, rho=0.90, k_true=8, snr=5.0, seed=42)
    X_s100, y_s100, m_s100 = make_synthetic_ar1(p=100, n=200, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_s100_95, y_s100_95, m_s100_95 = make_synthetic_ar1(p=100, n=200, rho=0.95, k_true=10, snr=5.0, seed=42)

    # Order from fastest (p=25, 50, 64) to slowest (p=81, 99, 100) with incremental checkpointing!
    specs = [
        ("autompg_p25_lam0", X_am, y_am, m_am, 5, 0.0, True),
        ("syn_ar1_p50_rho0.90_lam0", X_s50, y_s50, m_s50, 8, 0.0, True),
        ("diabetes_p64_lam0", X_di, y_di, m_di, 8, 0.0, True),
        ("diabetes_p64_lam5e-3", X_di, y_di, m_di, 8, 0.005, True),
        ("superconduct_p81_lam0", X_sc, y_sc, m_sc, 10, 0.0, False),
        ("superconduct_p81_lam5e-3", X_sc, y_sc, m_sc, 10, 0.005, False),
        ("communities_p99_lam0", X_cm, y_cm, m_cm, 10, 0.0, True),
        ("communities_p99_lam5e-3", X_cm, y_cm, m_cm, 10, 0.005, False),
        ("syn_ar1_p100_rho0.90_lam0", X_s100, y_s100, m_s100, 10, 0.0, True),
        ("syn_ar1_p100_rho0.95_lam5e-3", X_s100_95, y_s100_95, m_s100_95, 10, 0.005, False),
    ]

    cache: Dict[str, Dict] = {}
    if out_path.exists():
        try:
            cache = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    for name, X, y, meta, k, lam, do_orig in specs:
        if name in cache and cache[name].get("clarabel_status") in ("Solved", "AlmostSolved"):
            print(f"[SKIP cached] {name}", flush=True)
            continue
        p = X.shape[1]
        Q, _ = thin_qr_gram(X, lam=lam)
        c = np.ascontiguousarray(X.T @ y, dtype=np.float64)
        y0 = float(y @ y)
        eigs = np.linalg.eigvalsh(Q)
        lam_min_Q = float(eigs[0])
        kappa_Q = float(eigs[-1] / max(lam_min_Q, 1e-16)) if lam_min_Q > 0 else float("inf")

        print(f"[Clarabel CPU] Solving {name} (n={meta['n']}, p={p}, k={k}, lam={lam}, kappa={kappa_Q:.2e})...", flush=True)
        sol_kf = solve_clarabel_sdp(Q, c, y0, k, formulation="sdp2_kinkfree", tol=1e-9, time_limit=args.time_limit)
        if do_orig and sol_kf["solve_time_s"] < args.time_limit * 0.8:
            sol_orig = solve_clarabel_sdp(Q, c, y0, k, formulation="sdp2_orig", tol=1e-9, time_limit=args.time_limit)
            alg_diff = abs(sol_orig["obj_val"] - sol_kf["obj_val"])
        else:
            sol_orig = None
            alg_diff = None

        # P1 Steelman: Active-Set Cutting-Plane Clarabel (Top-2p per round)
        cp_res = solve_clarabel_cutting_plane(Q, c, y0, k, max_rounds=5, batch_mult=2, time_limit_per_round=45.0)
        cp_summary = {
            "status": cp_res["status"],
            "obj_val": cp_res["obj_val"],
            "solve_time_s": cp_res["solve_time_s"],
            "rounds": cp_res["rounds"],
            "final_E_act": cp_res["final_E_act"],
            "active_pair_frac": cp_res["active_pair_frac"],
        }

        sol_sdp1 = solve_clarabel_sdp(Q, c, y0, k, formulation="sdp1", tol=1e-10, time_limit=60.0)
        diag_res = solve_diagonal_perspective_lb(X, y, lam, k)
        primal_res = solve_primal_l0_heuristic(Q, c, y0, k, beta_hint=sol_kf["beta"], z_hint=sol_kf["z"])
        ub0 = primal_res["ub"]

        # Certify Clarabel's own dual via Theorem 1 Rump FP64 Cholesky (P0-2 Golden-Section!)
        cert_cl = compute_rump_certificate(
            Q, c, y0, k, sol_kf["Y"], sol_kf["W"], sol_kf["theta"], sol_kf["nu"],
            sol_kf["pairs"], xi=sol_kf["xi"], lam=lam, mu=0.0, ub0=ub0,
            do_polish=True, polish_steps=10, use_gpu=False,
        )

        rec = {
            "instance": name,
            "n": meta["n"], "p": p, "k": k, "lam": lam,
            "lam_min_Q": lam_min_Q, "kappa_Q": kappa_Q,
            "clarabel_status": sol_kf["status"],
            "clarabel_sdp2_kinkfree": sol_kf["obj_val"],
            "clarabel_sdp2_kinkfree_dual": sol_kf["obj_val_dual"],
            "clarabel_solve_s": sol_kf["solve_time_s"],
            "clarabel_sdp2_orig": sol_orig["obj_val"] if sol_orig else None,
            "clarabel_orig_status": sol_orig["status"] if sol_orig else None,
            "algebraic_diff_orig_vs_kinkfree": alg_diff,
            "clarabel_sdp1": sol_sdp1["obj_val"],
            "clarabel_cutting_plane": cp_summary,
            "diag_persp_lb": diag_res["lb"],
            "primal_ub0": ub0,
            "clarabel_dual_rump_lb": cert_cl["lb_cert"],
            "clarabel_dual_rump_boundary_naive": cert_cl["lb_radial_boundary_naive"],
            "clarabel_dual_rump_route": cert_cl["route_used"],
            "clarabel_dual_rump_alpha": cert_cl["alpha"],
            "clarabel_dual_rump_sound": bool(cert_cl["certified"] and cert_cl["lb_cert"] <= sol_kf["obj_val"] + 1e-8 and cert_cl["lb_cert"] <= ub0 + 1e-12),
        }
        cache[name] = rec
        atomic_write_json(out_path, cache)
        alg_s = f"{alg_diff:.2e}" if alg_diff is not None else "n/a"
        print(
            f"  -> status={sol_kf['status']} ({sol_kf['solve_time_s']:.1f}s) OPT_kf={sol_kf['obj_val']:.8f} "
            f"alg_diff={alg_s} Rump_cl={cert_cl['lb_cert']:.8f} (sound={rec['clarabel_dual_rump_sound']}) "
            f"sdp1={sol_sdp1['obj_val']:.6f} diag={diag_res['lb']:.6f} UB0={ub0:.6f}",
            flush=True,
        )

    print(f"[DONE] Clarabel references saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
