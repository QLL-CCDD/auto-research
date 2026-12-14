#!/usr/bin/env python3
"""Small-K Louis-EB forensics: WorldGym 17-task pooled df=34 vs per-task df=2, and B=0 / UNCOMPUTABLE census.

Covers:
1. WorldGym 17-task (K=3 policies/task) per-task Louis-EB (df=2) vs pooled within-task Louis-EB (df=34, B_pooled=0.8779) under Bin(10), Bin(20), and realistic two-sample finite N_u=10.
2. Full census of low-B / NaN Monte Carlo draws across all 37 Gate P1 panels.
3. Exact reproduction of Gate P2's B=0 -> tau=NaN -> 'UNCOMPUTABLE' silent denominator dropping across all 15 Task x Proxy cells at n in {10, 20, 40} (pinpointing the exact 2/200 dropped subsamples on Can @ n=10).

Usage:
    python worldgym_pooled_df34_and_b0_audit.py [path/to/bench04_wm_evaluator_audit]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy import stats

BASE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (Path(__file__).resolve().parent.parent / "audit_bench04")
sys.path.insert(0, str(BASE))
import run_position_gateP1_unified_audit as g1_mod
import run_position_gateP2_confounder_free_ppi as g2_mod

P1 = json.loads((BASE / "results" / "position_gateP1_unified_audit.json").read_text(encoding="utf-8"))
P2 = json.loads((BASE / "results" / "position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))
PUB = json.loads((BASE / "data_public" / "public_proxy_panels.json").read_text(encoding="utf-8"))

print("=== 1. WORLDGYM 17-TASK (K=3): PER-TASK df=2 LOUIS-EB vs POOLED WITHIN-TASK df=34 ===")
wg_tasks = PUB["worldgym_2506_00613"]["tasks"]
obs_taus = []
within_vars = []
msvs_bin10 = []
for idx_t, t in enumerate(wg_tasks, 1):
    r_t = np.asarray(t["real"], dtype=np.float64)
    w_t = np.asarray(t["wm"], dtype=np.float64)
    tv = float(stats.kendalltau(w_t, r_t).statistic)
    obs_var = float(np.var(r_t, ddof=1))
    r_j = (r_t * 10.0 + 0.5) / 11.0
    msv = float(np.mean(r_j * (1.0 - r_j) / 10.0))
    b_t = 0.0 if obs_var <= 1e-12 else max(0.0, min(1.0, 1.0 - msv / obs_var))
    obs_taus.append(tv)
    within_vars.append(obs_var)
    msvs_bin10.append(msv)
    print(f"  Task {idx_t:2d} ({t['task'][:36]:36s}): real={r_t.tolist()} wm={w_t.tolist()} | obs_tau={tv:+.4f} | s2={obs_var:.4f} v_bar={msv:.4f} B_df2={b_t:.4f}")

mean_obs_tau = float(np.mean(obs_taus))
print(f"\n  Mean observed Kendall tau_b across 17 tasks = {mean_obs_tau:.4f}")
print("  Paper / Gate P1 stored per-task (df=2) meta-analysis:")
for k_sub, v_sub in P1.get("worldgym_per_task_meta", {}).items():
    if isinstance(v_sub, dict) and "louis_eb" in v_sub:
        print(f"    {k_sub}: louis_eb={v_sub.get('louis_eb')}")
    else:
        print(f"    {k_sub}: {v_sub}")

for gm, label in [(1, "Bin(10) [grid_mult=1]"), (2, "Bin(20) [grid_mult=2]")]:
    n_eff = 10 * gm
    msvs_gm = [float(np.mean(((np.asarray(t["real"]) * n_eff + 0.5) / (n_eff + 1.0)) * (1.0 - (np.asarray(t["real"]) * n_eff + 0.5) / (n_eff + 1.0)) / n_eff)) for t in wg_tasks]
    b_pool = max(0.0, min(1.0, 1.0 - float(np.mean(msvs_gm)) / float(np.mean(within_vars))))

    # (a) Single-sided N_u = inf with pooled df=34 B
    rng = np.random.default_rng(2027 + 999 + gm)
    mc_sum = np.zeros(10000)
    mc_cnt = np.zeros(10000)
    for t in wg_tasks:
        r_t = np.asarray(t["real"], dtype=np.float64)
        p_true = np.clip(np.mean(r_t) + math.sqrt(b_pool) * (r_t - np.mean(r_t)), 0.0, 1.0)
        sim_r = np.column_stack([rng.binomial(n_eff, p, size=10000) / float(n_eff) for p in p_true])
        iu, ju = np.triu_indices(3, k=1)
        sp = np.sign(p_true[iu] - p_true[ju])[None, :]
        sr = np.sign(sim_r[:, iu] - sim_r[:, ju])
        den = np.sqrt(np.sum(sp != 0) * np.sum(sr != 0, axis=1))
        ok = den > 0
        mc_sum[ok] += np.sum(sp * sr, axis=1)[ok] / den[ok]
        mc_cnt[ok] += 1.0
    mc_m = mc_sum / np.maximum(1.0, mc_cnt)
    ci_inf = np.percentile(mc_m, [2.5, 97.5])
    p_inf = float(np.mean(mc_m <= mean_obs_tau + 1e-12))

    # (b) Two-sample finite N_u = n_eff (10 real trials vs 10 paired WM rollouts) with pooled df=34 B
    rng2 = np.random.default_rng(2027 + 1999 + gm)
    mc_sum2 = np.zeros(10000)
    mc_cnt2 = np.zeros(10000)
    for t in wg_tasks:
        r_t = np.asarray(t["real"], dtype=np.float64)
        p_true = np.clip(np.mean(r_t) + math.sqrt(b_pool) * (r_t - np.mean(r_t)), 0.0, 1.0)
        sim_r = np.column_stack([rng2.binomial(n_eff, p, size=10000) / float(n_eff) for p in p_true])
        sim_w = np.column_stack([rng2.binomial(n_eff, p, size=10000) / float(n_eff) for p in p_true])
        iu, ju = np.triu_indices(3, k=1)
        sw = np.sign(sim_w[:, iu] - sim_w[:, ju])
        sr = np.sign(sim_r[:, iu] - sim_r[:, ju])
        den = np.sqrt(np.sum(sw != 0, axis=1) * np.sum(sr != 0, axis=1))
        ok = den > 0
        mc_sum2[ok] += np.sum(sw * sr, axis=1)[ok] / den[ok]
        mc_cnt2[ok] += 1.0
    mc_m2 = mc_sum2 / np.maximum(1.0, mc_cnt2)
    ci_2s = np.percentile(mc_m2, [2.5, 97.5])
    p_2s = float(np.mean(mc_m2 <= mean_obs_tau + 1e-12))

    print(
        f"  Pooled df=34 {label}: B_pooled={b_pool:.4f} | "
        f"N_u=inf CI=[{ci_inf[0]:.4f}, {ci_inf[1]:.4f}], p={p_inf:.5f} ({'FAIL' if mean_obs_tau < ci_inf[0] else 'ENV'}) | "
        f"Two-sample N_u=n CI=[{ci_2s[0]:.4f}, {ci_2s[1]:.4f}], p={p_2s:.5f} ({'FAIL' if mean_obs_tau < ci_2s[0] else 'ENV'})"
    )

print("\n=== 2. GATE P1 (37 PANELS): LOW-B AND DEGENERATE TIE (nan_frac > 0) CENSUS ===")
for idx_p, pan in enumerate(P1["panels"], 1):
    eb = pan["oracle_null_louis_eb"]
    if pan["k_items"] <= 4 or eb["eb_reliability_B"] < 0.50 or eb["nan_frac"] > 0.0:
        print(
            f"  Panel #{idx_p:2d} ({pan['panel_id']:44s}): K={pan['k_items']:2d}, n={pan['n_real_trials']:2d} | "
            f"B_louis={eb['eb_reliability_B']:.4f}, nan_frac={eb['nan_frac']:.4f} | "
            f"obs_tau={pan['observed']['tau']:+.3f}, CI95=[{eb['tau_oracle_ci95'][0]:+.3f}, {eb['tau_oracle_ci95'][1]:+.3f}] -> {eb['verdict']}"
        )

print("\n=== 3. GATE P2 (15 CELLS x 3 BUDGETS): B=0 -> UNCOMPUTABLE SILENT DENOMINATOR DROPPING ===")
for tk in ("square", "can", "lift"):
    td = P2["tasks"][tk]
    pnames = td["policy_names"]
    R = np.array([td["raw_binary_trials_real"][p] for p in pnames], dtype=np.float64)
    # Trace exact 200 subsamples under seed=2028 (matching subsample_n_detection_power)
    for n_sub in (10, 20, 40):
        rng = np.random.default_rng(2028)
        b0_indices = []
        for rep in range(200):
            cols = rng.choice(R.shape[1], size=n_sub, replace=False)
            sub_sr = np.mean(R[:, cols], axis=1)
            # Replicate subsample_n_detection_power's RNG consumption on oracle_null_deattenuation
            _, b_val = g2_mod.empirical_bayes_louis(sub_sr, n_sub)
            # Advance rng exactly as subsample_n_detection_power does (no extra rng calls inside loop, seed=seed+rep)
            if b_val == 0.0:
                b0_indices.append((rep, float(np.var(sub_sr, ddof=1))))
        pk0 = "exact_phys_matched"
        stored = td["metrics_full24"][pk0][f"true_subsample_power_n{n_sub}_louis_eb"]
        print(
            f"  Task {tk.upper():6s} @ n={n_sub:2d}: stored valid_reps={stored['valid_reps']}/200 | "
            f"B==0 subsample count={len(b0_indices)}/200"
            + (f" (exact rep indices & s2_hat: {b0_indices})" if b0_indices else "")
        )
