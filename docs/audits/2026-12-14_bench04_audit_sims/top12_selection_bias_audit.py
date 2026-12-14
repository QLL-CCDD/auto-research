#!/usr/bin/env python3
"""Audit of Gate P2 Appendix Table 5 Top-12 policy-subset selection rule.

Verifies that run_position_gateP2_confounder_free_ppi.py:804-805 selects Top-12 exclusively
by sorting on a single baseline proxy (`naive_forgiving_sim`), without disclosing this in main.tex,
and quantifies how tau_12 and r_12 shift when Top-12 is instead selected by:
  (1) `naive_forgiving_sim` (stored in Table 5),
  (2) `real_target_gt` (true top-12 competitive policies in the target environment), or
  (3) `self` (each proxy's own predicted top-12 policies).

Usage:
    python top12_selection_bias_audit.py [path/to/bench04_wm_evaluator_audit]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats

BASE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (Path(__file__).resolve().parent.parent / "audit_bench04")
P2 = json.loads((BASE / "results" / "position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))

TASKS = ["square", "can", "lift"]
PROXIES = ["exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only", "micropert_act", "micropert_obs_act"]

print("=== GATE P2 TOP-12 COMPETITIVE SUBSET SELECTION AUDIT (NAIVESIM vs REAL_TARGET_GT vs SELF) ===")
for tk in TASKS:
    td = P2["tasks"][tk]
    pnames = td["policy_names"]
    r_gt = np.array([np.mean(td["raw_binary_trials_real"][p]) * 100.0 for p in pnames], dtype=np.float64)
    r_naive = np.array([np.mean(td["raw_binary_trials_proxy_paired"]["naive_forgiving_sim"][p]) * 100.0 for p in pnames], dtype=np.float64)

    idx_naive = np.argsort(-r_naive)[:12]
    idx_real = np.argsort(-r_gt)[:12]
    overlap_nr = len(set(idx_naive.tolist()) & set(idx_real.tolist()))

    print(f"\n[Task {tk.upper()}]")
    print(f"  NaiveSim Top-12 indices      : {idx_naive.tolist()}")
    print(f"  real_target_gt Top-12 indices: {idx_real.tolist()} (overlap with NaiveSim Top-12: {overlap_nr}/12)")
    print(f"  {'Proxy':20s} | {'Tab5 tau12 (Naive)':>18s} | {'True tau12 (Real)':>17s} | {'Delta_tau':>9s} | {'Self tau12':>10s} | {'Tab5 r12 (Naive)':>16s} | {'True r12 (Real)':>15s} | {'Delta_r':>8s}")
    print("  " + "-" * 130)

    for pk in PROXIES:
        p_sr = np.array([np.mean(td["raw_binary_trials_proxy_paired"][pk][p]) * 100.0 for p in pnames], dtype=np.float64)
        idx_self = np.argsort(-p_sr)[:12]

        tau_naive = float(stats.kendalltau(p_sr[idx_naive], r_gt[idx_naive]).statistic)
        tau_real = float(stats.kendalltau(p_sr[idx_real], r_gt[idx_real]).statistic)
        tau_self = float(stats.kendalltau(p_sr[idx_self], r_gt[idx_self]).statistic)

        r_naive_12 = float(stats.pearsonr(p_sr[idx_naive], r_gt[idx_naive]).statistic)
        r_real_12 = float(stats.pearsonr(p_sr[idx_real], r_gt[idx_real]).statistic)

        stored_t12 = td["metrics_top12"][pk]["tau"]
        stored_r12 = td["metrics_top12"][pk]["r"]
        assert abs(round(tau_naive, 4) - stored_t12) < 1e-9, f"Mismatch vs stored tau12 on {tk}|{pk}"
        assert abs(round(r_naive_12, 4) - stored_r12) < 1e-9, f"Mismatch vs stored r12 on {tk}|{pk}"

        print(
            f"  {pk:20s} | {tau_naive:+18.3f} | {tau_real:+17.3f} | {tau_real - tau_naive:+9.3f} | "
            f"{tau_self:+10.3f} | {r_naive_12:+16.3f} | {r_real_12:+15.3f} | {r_real_12 - r_naive_12:+8.3f}"
        )
