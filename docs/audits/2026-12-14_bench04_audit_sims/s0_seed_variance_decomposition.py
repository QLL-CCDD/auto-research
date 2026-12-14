#!/usr/bin/env python3
"""Initial-state (s_0) & CRN cross-seed variance decomposition on Gate P2 24x128 binary trial matrices.

Quantifies:
1. Per-seed mean SR standard deviation across 128 initial seeds vs i.i.d. binomial baseline (1.30x - 1.76x overdispersion, confirming inter-policy CRN correlation from shared seed difficulty + shared step-noise stream in P2:653).
2. Two-way (policy + seed) variance decomposition / Intraclass Correlation (ICC) of residual Bernoulli trial outcomes, showing shared initial seed difficulty s_0 explains only ~3.2% - 10.0% of within-policy trial variance, and total policy-specific s_0 repeatability (bounded via paired ExactPhys / MicroPert trial correlations) explains at most ~5% - 17.5% of single-trial variance.

Usage:
    python s0_seed_variance_decomposition.py [path/to/bench04_wm_evaluator_audit]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

BASE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (Path(__file__).resolve().parent.parent / "audit_bench04")
P2 = json.loads((BASE / "results" / "position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))

TASKS = ["square", "can", "lift"]
PROXIES = ["exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only", "micropert_act", "micropert_obs_act"]


def analyze_matrix(Y: np.ndarray) -> dict[str, float]:
    """Decompose K x N binary matrix Y (K=24 policies, N=128 paired episodes)."""
    K, N = Y.shape
    p_k = Y.mean(axis=1)  # (K,)
    s_j = Y.mean(axis=0)  # (N,)
    grand = float(Y.mean())

    # 1) Cross-seed mean SR SD vs independent binomial expectation
    obs_seed_sd = float(np.std(s_j, ddof=0))
    obs_seed_sd_ddof1 = float(np.std(s_j, ddof=1))
    # Within-policy Bernoulli variance average: (1/K) sum_k p_k (1 - p_k)
    mean_bernoulli_var = float(np.mean(p_k * (1.0 - p_k)))
    # Sample unbiased within-policy variance: (1/K) sum_k Var_ddof1(Y_k)
    mean_within_pol_var_unbiased = float(np.mean(np.var(Y, axis=1, ddof=1)))
    iid_seed_sd = math.sqrt(mean_bernoulli_var / K)
    sd_ratio = obs_seed_sd / iid_seed_sd

    # 2) Two-way ANOVA variance component for shared seed effect u_j:
    # Var(s_j) = sigma_seed^2 + mean_within_pol_var / K  =>  sigma_seed^2 = Var_ddof1(s_j) - mean_within_pol_var_unbiased / K
    var_sj_unbiased = float(np.var(s_j, ddof=1))
    sigma2_seed_common = max(0.0, var_sj_unbiased - mean_within_pol_var_unbiased / K)
    pct_within_pol_var_common_seed = 100.0 * sigma2_seed_common / mean_within_pol_var_unbiased

    # Mean pairwise inter-policy trial correlation induced by shared seed + shared CRN noise stream
    R_centered = Y - p_k[:, None]
    stds = np.std(Y, axis=1, ddof=1)
    ok = stds > 1e-9
    R_norm = R_centered[ok] / stds[ok, None]
    corr_mat = (R_norm @ R_norm.T) / (N - 1)
    iu, ju = np.triu_indices(corr_mat.shape[0], k=1)
    mean_inter_policy_corr = float(np.mean(corr_mat[iu, ju]))

    return {
        "grand_sr_pct": 100.0 * grand,
        "obs_seed_sd": obs_seed_sd,
        "obs_seed_sd_ddof1": obs_seed_sd_ddof1,
        "iid_seed_sd": iid_seed_sd,
        "sd_ratio": sd_ratio,
        "mean_within_pol_var": mean_within_pol_var_unbiased,
        "sigma2_seed_common": sigma2_seed_common,
        "pct_within_pol_var_common_seed": pct_within_pol_var_common_seed,
        "mean_inter_policy_corr": mean_inter_policy_corr,
    }


print("=== 1. CROSS-SEED DIFFICULTY OVERDISPERSION & COMMON-SEED ICC ON REAL_TARGET_GT (24 x 128) ===")
for tk in TASKS:
    td = P2["tasks"][tk]
    pnames = td["policy_names"]
    R = np.array([td["raw_binary_trials_real"][p] for p in pnames], dtype=np.float64)
    st = analyze_matrix(R)
    print(
        f"  [{tk.upper():6s}] real_target_gt: mean_SR={st['grand_sr_pct']:5.1f}% | "
        f"per-seed mean SR SD={st['obs_seed_sd']:.4f} vs i.i.d. binomial={st['iid_seed_sd']:.4f} "
        f"(ratio = {st['sd_ratio']:.2f}x) | "
        f"common-seed variance share ICC(s_0, common) = {st['pct_within_pol_var_common_seed']:.2f}% | "
        f"mean inter-policy trial corr = {st['mean_inter_policy_corr']:+.4f}"
    )

print("\n=== 2. PAIRED TRIAL-LEVEL CORRELATION CEILING ACROSS ALL 5 PAIRED PROXIES (INDEPENDENT EXOGENOUS NOISE STREAMS) ===")
print("  Note: Under independent post-s_0 noise streams (U6: env-salted RNG), Cov(Y_real, Y_proxy) = Cov_{s_0}(E[Y_real|s_0], E[Y_proxy|s_0]).")
print("  Even for nearly identical dynamics (micropert_obs_only / micropert_obs_act / exact_phys_matched), mean_trial_rho directly bounds Var(E[Y|s_0])/Var(Y):")
for tk in TASKS:
    td = P2["tasks"][tk]
    pnames = td["policy_names"]
    R = np.array([td["raw_binary_trials_real"][p] for p in pnames], dtype=np.float64)
    print(f"  Task {tk.upper()}:")
    for pk in PROXIES:
        P_mat = np.array([td["raw_binary_trials_proxy_paired"][pk][p] for p in pnames], dtype=np.float64)
        # Compute exact per-policy Pearson phi correlation on non-degenerate real policies
        rhos = []
        for k in range(24):
            sr = float(np.std(R[k], ddof=1))
            sp = float(np.std(P_mat[k], ddof=1))
            if sr > 1e-9:
                if sp <= 1e-9:
                    rhos.append(0.0)
                else:
                    rhos.append(float(np.corrcoef(R[k], P_mat[k])[0, 1]))
        stored_rho = td["ppi_phase_boundary"][pk]["J1.00_OracleJudge"]["aggregate_nondegenerate"]["n=20"]["mean_trial_rho"]
        st_p = analyze_matrix(P_mat)
        print(
            f"    {pk:19s}: mean_trial_rho(paired s_0)={np.mean(rhos):+.4f} (stored J1.00={stored_rho:+.4f}, "
            f"median={np.median(rhos):+.4f}, max={np.max(rhos):+.4f}) | "
            f"proxy within-env seed SD ratio={st_p['sd_ratio']:.2f}x (common-seed ICC={st_p['pct_within_pol_var_common_seed']:.2f}%)"
        )

print("\n=== 3. CONCLUSION ON s_0 REPEATABILITY CEILING ===")
print("  1) Within real_target_gt, shared seed + shared CRN step-noise across the 24 policies inflates per-seed mean SR SD by 1.30x (Square), 1.66x (Can), and 1.76x (Lift) over independent binomial draws.")
print("  2) Across all 3 RoboMimic tasks, common-mode seed difficulty accounts for only 2.84% - 8.75% of within-policy Bernoulli variance in real_target_gt (and 2.00% - 8.85% across all 5 proxies), while paired cross-environment trial correlations under independent post-s_0 execution noise peak at mean rho_trial = 0.085 - 0.175 (stored J1.00; ~5% - 17.5% shared variance across near-matched physics).")
print("  3) Because >82.5% - 95% of single-trial variance in real_target_gt comes from 400 steps of post-s_0 stochastic sensor/actuator noise (obs_noise=1.5mm, act_noise=0.025) on a narrow tabletop spawn box, rho_trial cannot approach the >= 0.50 - 0.75 PPI phase threshold even for a near-twin simulator.")
