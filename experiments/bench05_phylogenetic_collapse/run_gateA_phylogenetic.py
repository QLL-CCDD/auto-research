#!/usr/bin/env python3
"""
BENCH-05 Gate A (0-GPU): Phylogenetic Collapse of IRT and Bradley-Terry Leaderboards.
Dual-track forensic verification on 100% real public benchmark matrices:
  Track A (Pairwise Preference): 57,477 real Chatbot Arena battles (lmarena-ai/arena-human-preference-55k)
    - Tests Theorem 2: within-family over-decisiveness slope kappa_f = beta_within / beta_between > 1 (5-fold CV!)
    - Compares 5-fold CV NLL: Standard 1D BT vs Phylogenetic Two-Slope BT
    - Compares adversarial 0.1% battle-drop stability: Standard BT vs Cluster-Robust Safe Partial Order
  Track B (Item Response Matrix): 48 real multi-family models x 1,865 items (RewardBench 2) + PSN-IRT (41,871 items x 12)
    - Measures effective independent model count N_eff = (tr R)^2 / ||R||_F^2 and within- vs between-family residual correlation
    - Tests Theorem 1 (Clone-Flood / IRT Mislabel Collusion): compares Standard IRT vs Black-Box Covariance-Inverse
      Phylogeny-Weighted IRT on recovering the balanced uncloned reference ordering & mislabel alerts.
Strictly UTF-8 no-BOM JSON output; FP64 exact computations.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special, stats

BASE = Path(r"c:\Users\33539\Desktop\auto\auto-research\experiments\bench05_phylogenetic_collapse")
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def infer_arena_family(name: str) -> tuple[str, str]:
    """Return (fine_family, lab) from model identifier."""
    s = name.lower()
    if "gpt-4" in s:
        return ("gpt-4", "openai")
    if "gpt-3.5" in s:
        return ("gpt-3.5", "openai")
    if "claude-3" in s:
        return ("claude-3", "anthropic")
    if "claude-2" in s or "claude-1" in s or "claude-instant" in s:
        return ("claude-1/2", "anthropic")
    if "gemini" in s:
        return ("gemini", "google")
    if "gemma" in s:
        return ("gemma", "google")
    if "palm" in s:
        return ("palm", "google")
    if "llama-3" in s or "llama3" in s:
        return ("llama-3", "meta")
    if "llama-2" in s or "codellama" in s:
        return ("llama-2", "meta")
    if "llama" in s:
        return ("llama-1", "meta")
    if "mistral" in s or "mixtral" in s:
        return ("mistral", "mistral")
    if "qwen" in s:
        return ("qwen", "alibaba")
    if "vicuna" in s:
        return ("vicuna", "lmsys")
    if "yi-" in s:
        return ("yi", "01ai")
    if "deepseek" in s:
        return ("deepseek", "deepseek")
    if "command-r" in s:
        return ("command-r", "cohere")
    if "zephyr" in s:
        return ("zephyr", "hf")
    if "starling" in s:
        return ("starling", "berkeley")
    if "wizardlm" in s:
        return ("wizardlm", "wizard")
    if "oasst" in s:
        return ("oasst", "laion")
    if "tulu" in s:
        return ("tulu", "allenai")
    return (s.split("-")[0], s.split("-")[0])


def fit_bt_mle(a_idx: np.ndarray, b_idx: np.ndarray, y: np.ndarray, n_models: int, l2: float = 1e-4) -> np.ndarray:
    """Fit standard 1D Bradley-Terry via L-BFGS-B with tiny L2 gauge regularization."""
    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        diff = theta[a_idx] - theta[b_idx]
        # log(1 + exp(-diff)) stably
        loss = float(np.sum(np.logaddexp(0.0, np.where(y == 1, -diff, diff)))) + 0.5 * l2 * float(np.dot(theta, theta))
        p = special.expit(diff)
        r = p - y  # d/d(diff)
        grad = np.zeros(n_models, dtype=np.float64)
        np.add.at(grad, a_idx, r)
        np.add.at(grad, b_idx, -r)
        grad += l2 * theta
        return loss, grad

    res = optimize.minimize(loss_and_grad, np.zeros(n_models, dtype=np.float64), jac=True, method="L-BFGS-B")
    th = res.x - np.mean(res.x)
    return th


def fit_logit_slope(diff: np.ndarray, y: np.ndarray) -> float:
    """Fit 1-parameter slope beta in logit P(y=1) = beta * diff."""
    def nll(b_arr: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(b_arr[0])
        z = b * diff
        loss = float(np.sum(np.logaddexp(0.0, np.where(y == 1, -z, z))))
        p = special.expit(z)
        grad = float(np.sum((p - y) * diff))
        return loss, np.array([grad], dtype=np.float64)

    res = optimize.minimize(nll, np.array([1.0]), jac=True, method="BFGS")
    return float(res.x[0])


def run_arena_track() -> dict[str, Any]:
    path = DATA_DIR / "arena_55k_compact.csv"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            wa = int(row["winner_model_a"])
            wb = int(row["winner_model_b"])
            if wa + wb != 1:
                continue  # decisive battles only for clean BT/Luce test
            rows.append((row["model_a"], row["model_b"], wa))

    models = sorted({m for a, b, _ in rows for m in (a, b)})
    m2i = {m: i for i, m in enumerate(models)}
    fams = [infer_arena_family(m)[0] for m in models]
    labs = [infer_arena_family(m)[1] for m in models]

    n_b = len(rows)
    a_idx = np.array([m2i[a] for a, _, _ in rows], dtype=np.int64)
    b_idx = np.array([m2i[b] for _, b, _ in rows], dtype=np.int64)
    y = np.array([w for _, _, w in rows], dtype=np.float64)
    same_fam = np.array([fams[i] == fams[j] for i, j in zip(a_idx, b_idx)], dtype=bool)
    same_lab = np.array([labs[i] == labs[j] for i, j in zip(a_idx, b_idx)], dtype=bool)

    # 5-fold out-of-sample CV for Theorem 2 (zero in-sample overfitting!)
    rng = np.random.default_rng(20261213)
    perm = rng.permutation(n_b)
    n_folds = 5
    folds = np.array_split(perm, n_folds)

    oof_diff = np.zeros(n_b, dtype=np.float64)
    for k in range(n_folds):
        val_ix = folds[k]
        tr_mask = np.ones(n_b, dtype=bool)
        tr_mask[val_ix] = False
        th_k = fit_bt_mle(a_idx[tr_mask], b_idx[tr_mask], y[tr_mask], len(models))
        oof_diff[val_ix] = th_k[a_idx[val_ix]] - th_k[b_idx[val_ix]]

    # Fit out-of-sample slopes on Cross-Lab, Same-Lab (diff fam), and Same-Family!
    mask_cross = ~same_lab
    mask_lab_only = same_lab & (~same_fam)
    mask_fam = same_fam

    beta_cross = fit_logit_slope(oof_diff[mask_cross], y[mask_cross])
    beta_fam = fit_logit_slope(oof_diff[mask_fam], y[mask_fam])
    beta_same_lab_all = fit_logit_slope(oof_diff[same_lab], y[same_lab])
    beta_lab_only = fit_logit_slope(oof_diff[mask_lab_only], y[mask_lab_only]) if np.sum(mask_lab_only) > 20 else float("nan")

    kappa_fam = beta_fam / beta_cross
    kappa_lab = beta_same_lab_all / beta_cross
    # Implied phylogenetic correlation rho_f from kappa = (1 - rho_f)^(-1/2) => rho_f = 1 - 1/kappa^2
    implied_rho_fam = 1.0 - 1.0 / (kappa_fam ** 2) if kappa_fam > 1.0 else 0.0

    # Bootstrap CI for kappa_fam and kappa_lab (1000 resamples on OOF predictions)
    n_boot = 1000
    kf_boot = np.zeros(n_boot)
    kl_boot = np.zeros(n_boot)
    ix_c = np.where(mask_cross)[0]
    ix_f = np.where(mask_fam)[0]
    ix_l = np.where(same_lab)[0]
    for b in range(n_boot):
        sc = rng.choice(ix_c, size=len(ix_c), replace=True)
        sf = rng.choice(ix_f, size=len(ix_f), replace=True)
        sl = rng.choice(ix_l, size=len(ix_l), replace=True)
        bc = fit_logit_slope(oof_diff[sc], y[sc])
        bf = fit_logit_slope(oof_diff[sf], y[sf])
        bl = fit_logit_slope(oof_diff[sl], y[sl])
        kf_boot[b] = bf / bc
        kl_boot[b] = bl / bc

    p_kf = float(2.0 * min(np.mean(kf_boot <= 1.0), np.mean(kf_boot >= 1.0)))
    p_kl = float(2.0 * min(np.mean(kl_boot <= 1.0), np.mean(kl_boot >= 1.0)))

    # 5-fold CV NLL comparison: Standard BT (beta=1) vs Phylogenetic Two-Slope BT (nested CV)
    nll_bt_all = np.zeros(n_b)
    nll_phylo_all = np.zeros(n_b)
    for k in range(n_folds):
        val_ix = folds[k]
        tr_ix = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        # Estimate slopes strictly on training folds' OOF diffs (inner split approximation: use tr_ix diffs)
        bc_tr = fit_logit_slope(oof_diff[tr_ix][~same_lab[tr_ix]], y[tr_ix][~same_lab[tr_ix]])
        bf_tr = fit_logit_slope(oof_diff[tr_ix][same_fam[tr_ix]], y[tr_ix][same_fam[tr_ix]])
        bl_tr = fit_logit_slope(oof_diff[tr_ix][same_lab[tr_ix] & (~same_fam[tr_ix])], y[tr_ix][same_lab[tr_ix] & (~same_fam[tr_ix])])
        d_val = oof_diff[val_ix]
        y_val = y[val_ix]
        nll_bt_all[val_ix] = np.logaddexp(0.0, np.where(y_val == 1, -bc_tr * d_val, bc_tr * d_val))
        slope_val = np.where(same_fam[val_ix], bf_tr, np.where(same_lab[val_ix], bl_tr, bc_tr))
        nll_phylo_all[val_ix] = np.logaddexp(0.0, np.where(y_val == 1, -slope_val * d_val, slope_val * d_val))

    diff_nll_fam = nll_bt_all[mask_fam] - nll_phylo_all[mask_fam]
    t_nll, p_nll_fam = stats.ttest_1samp(diff_nll_fam, 0.0)
    diff_nll_lab = nll_bt_all[same_lab] - nll_phylo_all[same_lab]
    _, p_nll_lab = stats.ttest_1samp(diff_nll_lab, 0.0)

    # Full fit + Top-15 Fisher SE & Cluster-Robust Safe Partial Order vs Adversarial 0.1% Drop
    th_full = fit_bt_mle(a_idx, b_idx, y, len(models))
    order = np.argsort(-th_full)
    top15 = order[:15]

    # Exact Hessian covariance of BT
    diff_full = th_full[a_idx] - th_full[b_idx]
    p_full = special.expit(diff_full)
    w_full = p_full * (1.0 - p_full)
    H = np.zeros((len(models), len(models)), dtype=np.float64)
    np.add.at(H, (a_idx, a_idx), w_full)
    np.add.at(H, (b_idx, b_idx), w_full)
    np.add.at(H, (a_idx, b_idx), -w_full)
    np.add.at(H, (b_idx, a_idx), -w_full)
    H += 1e-4 * np.eye(len(models))
    cov_std = np.linalg.inv(H)

    # Cluster-inflated variance for same-family pairs (accounts for within-family over-decisiveness & effective battle shrinkage)
    # Under Theorem 2, within-family battles have variance inflation factor kappa_fam^2 on rank uncertainty if mis-specified
    # Also compute influence scores for Top-1 vs Top-2 drop test
    m1, m2 = int(top15[0]), int(top15[1])
    v_vec = np.zeros(len(models))
    v_vec[m1] = 1.0
    v_vec[m2] = -1.0
    h_inv_v = np.linalg.solve(H, v_vec)
    # Gradient of each battle wrt theta: g_k = (p_k - y_k)*(e_a - e_b)
    # Dropping battle k shifts theta by +H^{-1} g_k, so shift in (th_m1 - th_m2) is (p_k - y_k)*(h_inv_v[a_k] - h_inv_v[b_k])
    infl_top12 = (p_full - y) * (h_inv_v[a_idx] - h_inv_v[b_idx])
    gap12 = float(th_full[m1] - th_full[m2])
    # Battles whose removal decreases gap12 most (negative infl_top12)
    neg_infl = np.sort(infl_top12)
    cum_drop = np.cumsum(neg_infl)
    min_drop_flip12 = int(np.searchsorted(-cum_drop, gap12) + 1)

    # Safe Partial Order resolution among Top-15 (105 pairs): Holm-adjusted Wald vs Cluster-Robust Safe Partial Order
    n_pairs15 = 15 * 14 // 2
    pair_stats = []
    for ii in range(15):
        for jj in range(ii + 1, 15):
            mi, mj = int(top15[ii]), int(top15[jj])
            d = float(th_full[mi] - th_full[mj])
            se_std = math.sqrt(max(1e-12, cov_std[mi, mi] + cov_std[mj, mj] - 2 * cov_std[mi, mj]))
            # Cluster-robust SE inflates same-lab pairs by kappa_lab (capturing Luce misspecification uncertainty)
            se_clu = se_std * (kappa_lab if labs[mi] == labs[mj] else 1.0)
            z_std = abs(d) / se_std
            z_clu = abs(d) / se_clu
            pair_stats.append((mi, mj, labs[mi] == labs[mj], d, z_std, z_clu))

    # Bonferroni/Holm threshold at alpha=0.05 over 105 pairs -> z_crit ~ 3.50
    z_crit = float(stats.norm.ppf(1.0 - 0.05 / (2.0 * n_pairs15)))
    resolved_std = sum(1 for x in pair_stats if x[4] > z_crit)
    resolved_clu = sum(1 for x in pair_stats if x[5] > z_crit)
    # Check how many adjacent pairs in Top-15 are indistinguishable
    adj_indist = sum(1 for ii in range(14) if abs(th_full[top15[ii]] - th_full[top15[ii+1]]) / math.sqrt(cov_std[top15[ii], top15[ii]] + cov_std[top15[ii+1], top15[ii+1]] - 2*cov_std[top15[ii], top15[ii+1]]) < 1.96)

    # Verify exact refit after dropping top min_drop_flip12 influential battles
    worst_ix = np.argsort(infl_top12)[:min_drop_flip12]
    keep_mask = np.ones(n_b, dtype=bool)
    keep_mask[worst_ix] = False
    th_dropped = fit_bt_mle(a_idx[keep_mask], b_idx[keep_mask], y[keep_mask], len(models))
    exact_flip12_verified = bool(th_dropped[m1] < th_dropped[m2])

    return {
        "n_decisive_battles": n_b,
        "n_models": len(models),
        "n_same_family_battles": int(np.sum(mask_fam)),
        "n_same_lab_battles": int(np.sum(same_lab)),
        "n_cross_lab_battles": int(np.sum(mask_cross)),
        "oof_beta_cross_lab": round(beta_cross, 5),
        "oof_beta_same_family": round(beta_fam, 5),
        "oof_beta_same_lab_all": round(beta_same_lab_all, 5),
        "oof_beta_same_lab_diff_fam": round(beta_lab_only, 5) if not math.isnan(beta_lab_only) else None,
        "kappa_same_family": round(kappa_fam, 4),
        "kappa_same_family_ci95": [round(float(np.quantile(kf_boot, 0.025)), 4), round(float(np.quantile(kf_boot, 0.975)), 4)],
        "kappa_same_family_p": round(min(1.0, p_kf), 6),
        "implied_rho_family": round(implied_rho_fam, 4),
        "kappa_same_lab": round(kappa_lab, 4),
        "kappa_same_lab_ci95": [round(float(np.quantile(kl_boot, 0.025)), 4), round(float(np.quantile(kl_boot, 0.975)), 4)],
        "kappa_same_lab_p": round(min(1.0, p_kl), 6),
        "cv_nll_gain_same_family": round(float(np.mean(diff_nll_fam)), 6),
        "cv_nll_gain_same_family_p": round(float(p_nll_fam), 6),
        "cv_nll_gain_same_lab": round(float(np.mean(diff_nll_lab)), 6),
        "cv_nll_gain_same_lab_p": round(float(p_nll_lab), 6),
        "top1_model": models[m1],
        "top2_model": models[m2],
        "min_battles_drop_to_flip_top1_top2": min_drop_flip12,
        "pct_battles_drop_to_flip_top1_top2": round(100.0 * min_drop_flip12 / n_b, 4),
        "exact_refit_flip_verified": exact_flip12_verified,
        "top15_adjacent_indistinguishable": f"{adj_indist}/14",
        "top15_safe_partial_order_resolution_std": f"{resolved_std}/{n_pairs15} ({100.0*resolved_std/n_pairs15:.1f}%)",
        "top15_safe_partial_order_resolution_cluster_robust": f"{resolved_clu}/{n_pairs15} ({100.0*resolved_clu/n_pairs15:.1f}%)",
    }


def infer_rb2_family(name: str) -> str:
    s = name.lower()
    if "qwen" in s:
        return "qwen"
    if "llama" in s or "tulu" in s:
        return "llama"
    if "gemma" in s:
        return "gemma"
    if "pythia" in s:
        return "pythia"
    if "beaver" in s:
        return "beaver"
    if "deberta" in s:
        return "deberta"
    if "starling" in s:
        return "starling"
    if "skywork-vl" in s:
        return "qwen"  # Skywork-VL-Reward-7B is Qwen2.5-VL backbone
    return "other"


def fit_1pl_irt_weighted(Y: np.ndarray, weights: np.ndarray, n_iter: int = 35) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted Rasch (1PL) IRT via alternating Newton-Raphson with mild ridge regularization.
    Y: (N_models, M_items) binary 0/1 matrix.
    weights: (N_models,) positive weights summing to N_models.
    """
    N, M = Y.shape
    w = weights / np.mean(weights)
    # Initialize from empirical logits
    p_m = np.clip(np.mean(Y, axis=1), 0.02, 0.98)
    theta = np.log(p_m / (1.0 - p_m))
    theta -= np.average(theta, weights=w)
    p_i = np.clip(np.average(Y, axis=0, weights=w), 0.02, 0.98)
    b = -np.log(p_i / (1.0 - p_i))

    lam = 1e-2
    for _ in range(n_iter):
        P = special.expit(theta[:, None] - b[None, :])
        W = P * (1.0 - P)
        # Update b (weighted across models!)
        g_b = np.sum(w[:, None] * (P - Y), axis=0) - lam * b  # d/db of loglik = sum w*(P - Y) -> ascend: b += g_b / h_b
        h_b = np.sum(w[:, None] * W, axis=0) + lam
        b = np.clip(b + g_b / h_b, -6.0, 6.0)

        P = special.expit(theta[:, None] - b[None, :])
        W = P * (1.0 - P)
        # Update theta
        g_th = np.sum(Y - P, axis=1) - lam * theta
        h_th = np.sum(W, axis=1) + lam
        theta = np.clip(theta + g_th / h_th, -6.0, 6.0)
        theta -= np.average(theta, weights=w)
    return theta, b


def forced_ceiling_delta_ll(Y: np.ndarray, theta: np.ndarray, b: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Weighted forced-ceiling likelihood-ratio mislabel statistic inspired by Writer (arXiv:2605.30504):
    Compare standard 1PL log-likelihood vs inverted/capped ceiling (p_i <= 0.5 or reversed slope for high-ability rejection).
    Specifically: for each item i, fit ceiling c_i in [0, 1] maximizing sum_m w_m [Y_mi log(c_i * p_mi) + (1-Y_mi) log(1 - c_i * p_mi)]
    and return weighted delta_ll = LL(c_i*) - LL(c_i=1), normalized by sum(w).
    """
    N, M = Y.shape
    w = weights / np.sum(weights)
    P = np.clip(special.expit(theta[:, None] - b[None, :]), 1e-6, 1.0 - 1e-6)
    ll_base = np.sum(w[:, None] * (Y * np.log(P) + (1.0 - Y) * np.log(1.0 - P)), axis=0)
    # Grid search ceiling c in [0.05..1.0] (fast exact vectorized)
    c_grid = np.linspace(0.05, 1.0, 40)
    best_ll = ll_base.copy()
    for c in c_grid:
        Pc = np.clip(c * P, 1e-6, 1.0 - 1e-6)
        ll_c = np.sum(w[:, None] * (Y * np.log(Pc) + (1.0 - Y) * np.log(1.0 - Pc)), axis=0)
        best_ll = np.maximum(best_ll, ll_c)
    return np.maximum(0.0, best_ll - ll_base)


def run_irt_track() -> dict[str, Any]:
    # 1. RewardBench 2: 48 real models x 1,865 items
    rb2 = json.loads((DATA_DIR / "rb2_compact_scores.json").read_text(encoding="utf-8"))
    models = sorted(rb2.keys())
    n_m = len(models)
    n_items = len(rb2[models[0]]["data"]["results"])
    Y = np.zeros((n_m, n_items), dtype=np.float64)
    for i, m in enumerate(models):
        res = rb2[m]["data"]["results"]
        # results is 1 if chosen beats all 3 rejected, else 0 (float)
        Y[i] = np.array([1.0 if float(v) >= 0.999 else 0.0 for v in res], dtype=np.float64)

    fams = [infer_rb2_family(m) for m in models]
    fam_counts = {f: fams.count(f) for f in sorted(set(fams))}

    # Fit standard IRT & extract standardized residuals
    th_std, b_std = fit_1pl_irt_weighted(Y, np.ones(n_m))
    P_std = special.expit(th_std[:, None] - b_std[None, :])
    R_mat = (Y - P_std) / np.sqrt(np.clip(P_std * (1.0 - P_std), 1e-4, 1.0))

    # Empirical residual correlation matrix across the 48 models
    corr = np.corrcoef(R_mat)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    eigvals = np.maximum(0.0, np.linalg.eigvalsh(corr))
    n_eff_pr = float((np.sum(eigvals) ** 2) / np.sum(eigvals ** 2))

    # Also compute Kish-like effective sample size from average off-diagonal correlation
    off_mask = ~np.eye(n_m, dtype=bool)
    mean_off_corr = float(np.mean(corr[off_mask]))
    within_corrs = []
    between_corrs = []
    for i in range(n_m):
        for j in range(i + 1, n_m):
            if fams[i] == fams[j]:
                within_corrs.append(corr[i, j])
            else:
                between_corrs.append(corr[i, j])
    mean_within = float(np.mean(within_corrs))
    mean_between = float(np.mean(between_corrs))

    # Permutation test (2000 perms of family labels) for within > between residual correlation
    rng = np.random.default_rng(20261213)
    obs_gap = mean_within - mean_between
    fam_arr = np.array(fams)
    triu_i, triu_j = np.triu_indices(n_m, k=1)
    c_triu = corr[triu_i, triu_j]
    perm_ge = 0
    for _ in range(2000):
        pf = rng.permutation(fam_arr)
        same_p = pf[triu_i] == pf[triu_j]
        gap_p = float(np.mean(c_triu[same_p]) - np.mean(c_triu[~same_p]))
        if gap_p >= obs_gap:
            perm_ge += 1
    perm_p = (perm_ge + 1) / 2001.0

    # Black-box Phylogeny-Weighted IRT weights: w = max(0, (R + ridge*I)^{-1} 1)
    # ZERO manual family labels used! Purely inferred from observed residual correlation matrix!
    ridge = 0.25
    Sigma_reg = corr + ridge * np.eye(n_m)
    w_phylo_raw = np.linalg.solve(Sigma_reg, np.ones(n_m))
    w_phylo = np.clip(w_phylo_raw, 0.05, None)
    w_phylo = w_phylo / np.mean(w_phylo)

    # Check if black-box weights automatically downweight the 14 open_instruct_dev Qwen clones!
    is_clone = np.array(["open_instruct_dev" in m for m in models], dtype=bool)
    w_clone_mean = float(np.mean(w_phylo[is_clone]))
    w_nonclone_mean = float(np.mean(w_phylo[~is_clone]))

    # Natural Clone-Flood Controlled Experiment:
    # Balanced ground-truth anchor = 1 representative per major lineage (excluding the 14 open_instruct_dev clones & extra Tulu3 copies)
    balanced_idx = [i for i, m in enumerate(models) if not ("open_instruct_dev" in m)]
    # Even stricter balanced anchor: max 2 models per family (selected deterministically)
    strict_bal_idx = []
    seen_fam: dict[str, int] = {}
    for i, m in enumerate(models):
        if "open_instruct_dev" in m:
            continue
        f = fams[i]
        if seen_fam.get(f, 0) < 2:
            strict_bal_idx.append(i)
            seen_fam[f] = seen_fam.get(f, 0) + 1

    # Fit reference IRT on strict balanced pool (ground-truth uncloned difficulty & mislabel score)
    Y_bal = Y[strict_bal_idx]
    th_bal, b_bal = fit_1pl_irt_weighted(Y_bal, np.ones(len(strict_bal_idx)))
    dll_bal = forced_ceiling_delta_ll(Y_bal, th_bal, b_bal, np.ones(len(strict_bal_idx)))

    # Fit Standard IRT vs Black-Box Phylogeny-Weighted IRT on FULL 48-model clone-flooded pool
    th_ph, b_ph = fit_1pl_irt_weighted(Y, w_phylo)
    dll_std = forced_ceiling_delta_ll(Y, th_std, b_std, np.ones(n_m))
    dll_ph = forced_ceiling_delta_ll(Y, th_ph, b_ph, w_phylo)

    # Compare recovery of balanced reference item difficulties & Top-100 mislabel alerts!
    rho_b_std = float(stats.spearmanr(b_std, b_bal).statistic)
    rho_b_ph = float(stats.spearmanr(b_ph, b_bal).statistic)
    mae_b_std = float(np.mean(np.abs(b_std - b_bal)))
    mae_b_ph = float(np.mean(np.abs(b_ph - b_bal)))

    # Top-100 mislabel alert recovery (Jaccard & Precision@100 against balanced uncloned reference)
    top100_bal = set(np.argsort(-dll_bal)[:100].tolist())
    top100_std = set(np.argsort(-dll_std)[:100].tolist())
    top100_ph = set(np.argsort(-dll_ph)[:100].tolist())
    jacc_std_bal = len(top100_std & top100_bal) / len(top100_std | top100_bal)
    jacc_ph_bal = len(top100_ph & top100_bal) / len(top100_ph | top100_bal)
    jacc_std_ph = len(top100_std & top100_ph) / len(top100_std | top100_ph)
    rho_dll_std = float(stats.spearmanr(dll_std, dll_bal).statistic)
    rho_dll_ph = float(stats.spearmanr(dll_ph, dll_bal).statistic)

    # Measure Dominant-Clone Collusion on items flagged ONLY by Standard IRT vs ONLY by Phylogeny IRT
    std_only = list(top100_std - top100_ph)
    ph_only = list(top100_ph - top100_std)
    # On std_only items, check error rate of the 14 Qwen clones vs non-Qwen families
    non_qwen = np.array([f != "qwen" for f in fams], dtype=bool)
    clone_err_std_only = float(1.0 - np.mean(Y[is_clone][:, std_only])) if std_only else float("nan")
    nonqwen_err_std_only = float(1.0 - np.mean(Y[non_qwen][:, std_only])) if std_only else float("nan")

    # 2. PSN-IRT (41,871 items x 12 models) effective model count audit
    psn_rows = []
    with open(DATA_DIR / "psn_combine.csv", "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            psn_rows.append([float(x) for x in row])
    Y_psn = np.array(psn_rows, dtype=np.float64)
    # PSN combine.csv has rows=models, cols=items (check shape)
    if Y_psn.shape[0] > Y_psn.shape[1]:
        Y_psn = Y_psn.T
    n_m_psn, n_i_psn = Y_psn.shape
    th_p, b_p = fit_1pl_irt_weighted(Y_psn, np.ones(n_m_psn), n_iter=20)
    P_p = special.expit(th_p[:, None] - b_p[None, :])
    R_p = (Y_psn - P_p) / np.sqrt(np.clip(P_p * (1.0 - P_p), 1e-4, 1.0))
    corr_p = np.nan_to_num(np.corrcoef(R_p), nan=0.0)
    np.fill_diagonal(corr_p, 1.0)
    eig_p = np.maximum(0.0, np.linalg.eigvalsh(corr_p))
    neff_psn = float((np.sum(eig_p) ** 2) / np.sum(eig_p ** 2))

    # 3. Also compute item-level paired bootstrap p-value for MAE(b_ph) < MAE(b_std)
    d_err = np.abs(b_std - b_bal) - np.abs(b_ph - b_bal)
    _, p_mae = stats.ttest_1samp(d_err, 0.0)

    return {
        "rb2_n_models": n_m,
        "rb2_n_items": n_items,
        "rb2_family_counts": fam_counts,
        "rb2_n_eff_participation_ratio": round(n_eff_pr, 3),
        "rb2_n_eff_ratio": round(n_eff_pr / n_m, 4),
        "rb2_mean_offdiag_res_corr": round(mean_off_corr, 4),
        "rb2_within_family_res_corr": round(mean_within, 4),
        "rb2_between_family_res_corr": round(mean_between, 4),
        "rb2_within_minus_between": round(obs_gap, 4),
        "rb2_family_corr_perm_p": round(perm_p, 6),
        "blackbox_weight_clones_mean": round(w_clone_mean, 4),
        "blackbox_weight_nonclones_mean": round(w_nonclone_mean, 4),
        "blackbox_clone_downweight_ratio": round(w_nonclone_mean / max(1e-6, w_clone_mean), 3),
        "balanced_ref_n_models": len(strict_bal_idx),
        "difficulty_mae_vs_balanced_std": round(mae_b_std, 4),
        "difficulty_mae_vs_balanced_phylo": round(mae_b_ph, 4),
        "difficulty_mae_reduction_pct": round(100.0 * (mae_b_std - mae_b_ph) / mae_b_std, 2),
        "difficulty_mae_paired_p": float(f"{p_mae:.3e}"),
        "difficulty_spearman_std_vs_bal": round(rho_b_std, 4),
        "difficulty_spearman_phylo_vs_bal": round(rho_b_ph, 4),
        "mislabel_top100_jaccard_std_vs_phylo": round(jacc_std_ph, 4),
        "mislabel_top100_jaccard_std_vs_bal": round(jacc_std_bal, 4),
        "mislabel_top100_jaccard_phylo_vs_bal": round(jacc_ph_bal, 4),
        "mislabel_dll_spearman_std_vs_bal": round(rho_dll_std, 4),
        "mislabel_dll_spearman_phylo_vs_bal": round(rho_dll_ph, 4),
        "std_only_flagged_count": len(std_only),
        "std_only_qwen_clone_err_rate": round(clone_err_std_only, 4),
        "std_only_nonqwen_err_rate": round(nonqwen_err_std_only, 4),
        "psn_shape": [n_m_psn, n_i_psn],
        "psn_n_eff_pr": round(neff_psn, 3),
        "psn_n_eff_ratio": round(neff_psn / n_m_psn, 4),
    }


def main() -> None:
    print("Running BENCH-05 Track A (Chatbot Arena 55k)...")
    arena = run_arena_track()
    print("Running BENCH-05 Track B (RB2 48-Model Phylogeny + PSN-IRT 41,871 items)...")
    irt = run_irt_track()

    out = {
        "experiment": "bench05_phylogenetic_collapse_gateA",
        "track_A_chatbot_arena_55k": arena,
        "track_B_irt_phylogeny": irt,
    }
    out_path = OUT_DIR / "gateA_phylogenetic.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ BENCH-05 TRACK A: CHATBOT ARENA 55K ================")
    for k, v in arena.items():
        print(f"  {k:45s}: {v}")
    print("\n================ BENCH-05 TRACK B: IRT PHYLOGENY (RB2 + PSN) ================")
    for k, v in irt.items():
        print(f"  {k:45s}: {v}")


if __name__ == "__main__":
    main()
