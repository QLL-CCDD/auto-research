"""Comprehensive baseline suite for AR105-02 (SCCA) — v2 post external review.

Includes ALL contract baselines PLUS the external review's surgical additions:
  - MIRA (norm=True paper [0,1] AND norm=False official mira.py default, verifying Appx A.5 Eq. 48)
  - Pooled-TARP-CvM (Lemos et al., arXiv:2302.03026) AND Switch-TARP-CvM (Remy et al., arXiv:2611.15829 Sec 3.3/5.1)
  - TARP-ECP, qW-TARP, Signed Coord-PIT, Rand1D-SBC, Predictive-PCA (Laajil et al. 2601.22895)
  - Allen Hand-Crafted Pre-Ranks (2307.05846), PQMass (2402.04355)
  - Energy Score & Variogram Score (p=0.5) [ranking reference]
  - V1-Perm: Hotelling-T^2 + Ledoit-Wolf Frobenius (exact Paired-Exchangeability Permutation!)
  - V2-Perm: Energy-Score-Perm, Variogram(p=0.5)-Perm, and Knuppel (2211.16362) Score-PIT!
  - V3-Perm: Whitened-Residual Conditional MMD-Perm (K_X * K_Z)!
  - L-C2ST (2306.03580), Discriminative Calibration (2305.14593), NN-CK2ST (2407.16550),
    LADaR/Cal-PIT (2205.14568), R_HSIC (2106.00394), ERT (ICML 2026 vaApZm6MKM),
    and asymptotic StdRes-Hotelling-Sph.

Strict FP32 (allow_tf32=False), identical data & split parity (G8).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import torch
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

from scca_core import (
    _hsic_rbf_linear_perm,
    cvm_uniform_test,
    make_two_folds,
    randomized_pit_1d,
    run_stdres_hotelling_sphericity,
    wild_mds_cvm_test,
)


def _cvm_or_wild(
    u: np.ndarray,
    time_series: bool,
    ts_block_len: int,
    rng: np.random.Generator,
    n_boot: int = 499,
) -> dict[str, float]:
    if time_series and ts_block_len >= 1:
        return wild_mds_cvm_test(u, block_len=ts_block_len, rng=rng, n_boot=n_boot)
    return cvm_uniform_test(u)


def _normalize_box_01(y_true: np.ndarray, y_sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Official MIRA/TARP [0, 1]^D coordinate min-max normalization."""
    all_min = np.minimum(y_true.min(axis=0), y_sim.min(axis=(0, 1)))
    all_max = np.maximum(y_true.max(axis=0), y_sim.max(axis=(0, 1)))
    span = np.where((all_max - all_min) < 1e-8, 1.0, all_max - all_min)
    return (y_true - all_min) / span, (y_sim - all_min) / span


def eval_mira_and_tarp(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    ts_block_len: int = 1,
    n_boot: int = 499,
) -> dict[str, dict[str, float]]:
    """Compute MIRA (norm=True & norm=False, Appx A.5 Eq. 48), TARP-ECP, Pooled-TARP-CvM,
    and Remy (2611.15829) Switch-Rule Unpooled TARP-CvM.
    """
    rng = np.random.default_rng(seed)
    yt_raw = np.asarray(y_true, dtype=np.float64)
    ys_raw = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys_raw.shape

    # --- 1. Pooled [0, 1]^D normalized TARP & MIRA (norm=True) ---
    yt_01, ys_01 = _normalize_box_01(yt_raw, ys_raw)
    refs_01 = rng.uniform(0.0, 1.0, size=(l_num, d))
    d_t_01 = np.linalg.norm(yt_01 - refs_01, axis=1)
    d_s_01 = np.linalg.norm(ys_01 - refs_01[:, None, :], axis=2)
    u_01 = randomized_pit_1d(d_t_01, d_s_01, rng)

    # Exact MIRA Algorithm 1 (inner y_r draw, matching Sharief et al. 2605.02014 Appx A.5 Eq. 48):
    # Target for finite N: 0.5 + (N/(N+2)) * (1/6) = (2/3) * (1 - 1/(2*(N+2))) ... wait:
    # Let f_i = (#{j: d_s[i,j] < d_t[i]}) / N = U_discrete.
    # MIRA Alg 1 draws y_r from q_i and counts probability mass -> E[MIRA] = 0.5 + (N/(N+2)) * E[U(1-U)]
    # Wait: in mira.py, exact max_val = (N+1)/(N+2) when computing empirical CDF coverage;
    # exact paired Monte Carlo estimator with 2 distinct samples y_r, y_s from q_i:
    idx_r = rng.integers(0, n_sim, size=l_num)
    idx_s = (idx_r + rng.integers(1, n_sim, size=l_num)) % n_sim
    d_r = d_s_01[np.arange(l_num), idx_r]
    d_s2 = d_s_01[np.arange(l_num), idx_s]
    mira_alg1_i = 0.5 + 0.5 * (
        ((d_r <= d_t_01) & (d_s2 > d_t_01)).astype(np.float64)
        + ((d_s2 <= d_t_01) & (d_r > d_t_01)).astype(np.float64)
    )
    mira_alg1 = float(np.mean(mira_alg1_i))
    # Exact Appx A.5 Eq. (48) closed-form finite-N factor N/(N+2)
    finite_n_factor = float(n_sim) / float(n_sim + 2)
    mira_target_fin = 0.5 + finite_n_factor * (1.0 / 6.0)
    mira_closed_i = 0.5 + finite_n_factor * u_01 * (1.0 - u_01)
    mira_closed = float(np.mean(mira_closed_i))

    def _mira_pval(vals_i: np.ndarray, target_val: float) -> float:
        diff_m = float(np.mean(vals_i)) - target_val
        if time_series and ts_block_len > 1:
            b = max(1, min(ts_block_len, max(1, l_num // 4)))
            n_blk = l_num // b
            blk_m = vals_i[: n_blk * b].reshape(n_blk, b).mean(axis=1)
            se = float(np.std(blk_m, ddof=1) / math.sqrt(max(1, n_blk)))
            se = max(se, math.sqrt((1.0 / 180.0) / max(1, l_num)))
        else:
            se = math.sqrt((finite_n_factor * finite_n_factor / 180.0) / max(1, l_num))
        return float(np.clip(2.0 * stats.norm.sf(abs(diff_m) / max(se, 1e-12)), 1e-16, 1.0))

    p_mira_01 = _mira_pval(mira_closed_i, mira_target_fin)

    # --- 2. Official mira.py norm=False (unnormalized bounding box refs ~ Unif[min, max]) ---
    lo = np.minimum(yt_raw.min(axis=0), ys_raw.min(axis=(0, 1)))
    hi = np.maximum(yt_raw.max(axis=0), ys_raw.max(axis=(0, 1)))
    refs_raw = rng.uniform(lo, hi, size=(l_num, d))
    d_t_raw = np.linalg.norm(yt_raw - refs_raw, axis=1)
    d_s_raw = np.linalg.norm(ys_raw - refs_raw[:, None, :], axis=2)
    u_raw = randomized_pit_1d(d_t_raw, d_s_raw, rng)
    mira_unnorm_i = 0.5 + finite_n_factor * u_raw * (1.0 - u_raw)
    mira_unnorm = float(np.mean(mira_unnorm_i))
    p_mira_unnorm = _mira_pval(mira_unnorm_i, mira_target_fin)

    # --- 3. TARP-ECP & Pooled-TARP-CvM (Lemos 2023) ---
    ks_res = stats.kstest(u_01, "uniform")
    ecp_stat = float(ks_res.statistic)
    p_ecp = float(np.clip(ks_res.pvalue, 1e-16, 1.0))
    pooled_cvm = _cvm_or_wild(u_01, time_series=time_series, ts_block_len=ts_block_len, rng=rng, n_boot=n_boot)

    # --- 4. Switch-Rule Unpooled TARP-CvM (Remy et al., arXiv:2611.15829 Sec 3.3 / 5.1) ---
    # Uses point estimate b(x_i) from independent split-anchor N1 samples (exact finite-N H_0!)
    # and shifts reference point along a measurement-dependent unit direction / hyperplane switch
    # determined by x_i (crushing isotropic bias-variance cancellation while remaining isotropic
    # in y-space -> still subject to O(1/sqrt(D)) correlation blindness & d_x hyperplane curse).
    n_anc = max(2, n_sim // 3)
    b_x = ys_raw[:, :n_anc, :].mean(axis=1)  # (L, D) point estimator independent of ranking set!
    rad_scale = np.std(ys_raw[:, :n_anc, :] - b_x[:, None, :], axis=1)  # (L, D)
    rad_scale = np.where(rad_scale < 1e-6, 1.0, rad_scale)
    if x is not None:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]
        x_c = (x_arr - x_arr.mean(axis=0, keepdims=True)) / np.where(
            x_arr.std(axis=0, keepdims=True) < 1e-6, 1.0, x_arr.std(axis=0, keepdims=True)
        )
        # Random hyperplane switch s(x_i) = sign(x_i^T w_sw) in {-1, +1} (Remy Sec 3.3)
        w_sw = rng.standard_normal(x_c.shape[1])
        sw_sign = np.where((x_c @ w_sw) >= 0.0, 1.0, -1.0)[:, None]
    else:
        sw_sign = np.ones((l_num, 1), dtype=np.float64)
    # Unpooled switch reference: c_i = b(x_i) + sw_sign * (0.8 * rad_scale * u_dir)
    # Fixed global random unit vector u_dir so bias along u_dir is NOT cancelled by random sign!
    u_dir = rng.standard_normal(d)
    u_dir /= np.linalg.norm(u_dir) + 1e-12
    c_switch = b_x + (1.5 * math.sqrt(float(d))) * sw_sign * (rad_scale * u_dir[None, :])
    d_t_sw = np.linalg.norm((yt_raw - c_switch) / rad_scale, axis=1)
    d_s_sw = np.linalg.norm((ys_raw[:, n_anc:, :] - c_switch[:, None, :]) / rad_scale[:, None, :], axis=2)
    u_sw = randomized_pit_1d(d_t_sw, d_s_sw, rng)
    sw_cvm = _cvm_or_wild(u_sw, time_series=time_series, ts_block_len=ts_block_len, rng=rng, n_boot=n_boot)

    return {
        "MIRA": {
            "mira_alg1": mira_alg1,
            "mira_closed": mira_closed,
            "mira_target_fin": mira_target_fin,
            "abs_diff": abs(mira_closed - mira_target_fin),
            "pvalue": p_mira_01,
            "score": abs(mira_closed - mira_target_fin),
        },
        "MIRA-Unnorm": {
            "mira_closed": mira_unnorm,
            "abs_diff": abs(mira_unnorm - mira_target_fin),
            "pvalue": p_mira_unnorm,
            "score": abs(mira_unnorm - mira_target_fin),
        },
        "TARP-ECP": {
            "ks_stat": ecp_stat,
            "pvalue": p_ecp,
            "score": ecp_stat,
        },
        "TARP-CvM": {
            "w2": pooled_cvm["w2"],
            "cvm_norm": pooled_cvm["cvm_norm"],
            "pvalue": pooled_cvm["pvalue"],
            "score": pooled_cvm["cvm_norm"],
        },
        "Switch-TARP-CvM": {
            "w2": sw_cvm["w2"],
            "cvm_norm": sw_cvm["cvm_norm"],
            "pvalue": sw_cvm["pvalue"],
            "score": sw_cvm["cvm_norm"],
        },
    }


def eval_qwhitened_tarp(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    ridge_lambda: float = 1e-2,
    time_series: bool = False,
    gap: int = 0,
    ts_block_len: int = 1,
) -> dict[str, float]:
    """q-Whitened TARP-CvM (2-fold whitening for exact finite-sample H_0)."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys.shape
    idx0, idx1 = make_two_folds(l_num, rng, time_series=time_series, gap=gap)

    pvals, cvm_norms = [], []
    for fit_idx, eval_idx in ((idx0, idx1), (idx1, idx0)):
        mu_f = ys[fit_idx].mean(axis=1)
        diff = ys[fit_idx] - mu_f[:, None, :]
        cstd = np.std(diff.reshape(-1, d), axis=0)
        cstd = np.where(cstd < 1e-6, 1.0, cstd)
        flat = (diff / cstd[None, None, :]).reshape(-1, d)
        sq = (flat.T @ flat) / float(max(1, len(fit_idx) * (n_sim - 1)))
        sq = 0.5 * (sq + sq.T) + ridge_lambda * np.eye(d)
        ev, ec = np.linalg.eigh(sq)
        wq = (ec * (1.0 / np.sqrt(np.maximum(ev, 1e-6)))[None, :]) @ ec.T

        a_white = wq * (1.0 / cstd)[None, :]
        ys_fit_w = (ys[fit_idx].reshape(-1, d) @ a_white.T).reshape(len(fit_idx), n_sim, d)
        b_min = ys_fit_w.min(axis=(0, 1))
        b_max = ys_fit_w.max(axis=(0, 1))
        span = np.where((b_max - b_min) < 1e-6, 1.0, b_max - b_min)

        yt_e = (yt[eval_idx] @ a_white.T - b_min) / span
        ys_e = (
            (ys[eval_idx].reshape(-1, d) @ a_white.T).reshape(len(eval_idx), n_sim, d) - b_min
        ) / span
        refs = rng.uniform(0.0, 1.0, size=(len(eval_idx), d))
        d_t = np.linalg.norm(yt_e - refs, axis=1)
        d_s = np.linalg.norm(ys_e - refs[:, None, :], axis=2)
        u = randomized_pit_1d(d_t, d_s, rng)
        res = _cvm_or_wild(u, time_series=time_series, ts_block_len=ts_block_len, rng=rng)
        pvals.append(res["pvalue"])
        cvm_norms.append(res["cvm_norm"])

    return {
        "pvalue": float(min(1.0, 2.0 * min(pvals))),
        "cvm_norm": float(np.mean(cvm_norms)),
        "score": float(np.mean(cvm_norms)),
    }


def eval_coord_pit(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    ts_block_len: int = 1,
) -> dict[str, float]:
    """Signed Coordinate-Only PIT CvM with Bonferroni across D dims."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    d = yt.shape[1]
    pvals, cvm_norms = [], []
    for j in range(d):
        u = randomized_pit_1d(yt[:, j], ys[:, :, j], rng)
        res = _cvm_or_wild(u, time_series=time_series, ts_block_len=ts_block_len, rng=rng)
        pvals.append(res["pvalue"])
        cvm_norms.append(res["cvm_norm"])
    return {
        "pvalue": float(min(1.0, d * min(pvals))),
        "cvm_max": float(max(cvm_norms)),
        "score": float(max(cvm_norms)),
    }


def eval_rand1d_sbc(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    n_proj: int = 16,
    time_series: bool = False,
    ts_block_len: int = 1,
) -> dict[str, float]:
    """Random-1D Projected SBC (MIRA Appx E.3.5) with M random unit projections."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    d = yt.shape[1]
    dirs = rng.standard_normal(size=(n_proj, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    pvals, cvm_norms = [], []
    for k in range(n_proj):
        v = dirs[k]
        u = randomized_pit_1d(yt @ v, ys @ v, rng)
        res = _cvm_or_wild(u, time_series=time_series, ts_block_len=ts_block_len, rng=rng)
        pvals.append(res["pvalue"])
        cvm_norms.append(res["cvm_norm"])
    return {
        "pvalue": float(min(1.0, n_proj * min(pvals))),
        "cvm_max": float(max(cvm_norms)),
        "score": float(max(cvm_norms)),
    }


def eval_predictive_pca(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    k_eig: int = 2,
    time_series: bool = False,
    gap: int = 0,
    ts_block_len: int = 1,
) -> dict[str, float]:
    """Predictive-Covariance PCA Pre-Rank (Laajil et al., arXiv:2601.22895)."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys.shape
    idx0, idx1 = make_two_folds(l_num, rng, time_series=time_series, gap=gap)

    fold_pvals, fold_scores = [], []
    k_use = min(k_eig, d)
    for fit_idx, eval_idx in ((idx0, idx1), (idx1, idx0)):
        mu_f = ys[fit_idx].mean(axis=1)
        diff = (ys[fit_idx] - mu_f[:, None, :]).reshape(-1, d)
        sig_q = (diff.T @ diff) / float(max(1, len(fit_idx) * (n_sim - 1)))
        sig_q = 0.5 * (sig_q + sig_q.T)
        _, evecs = np.linalg.eigh(sig_q)
        vecs = [evecs[:, d - 1 - j] for j in range(k_use)] + [evecs[:, j] for j in range(k_use)]
        p_ch, s_ch = [], []
        for v in vecs:
            u = randomized_pit_1d(yt[eval_idx] @ v, ys[eval_idx] @ v, rng)
            res = _cvm_or_wild(u, time_series=time_series, ts_block_len=ts_block_len, rng=rng)
            p_ch.append(res["pvalue"])
            s_ch.append(res["cvm_norm"])
        fold_pvals.append(min(1.0, len(p_ch) * min(p_ch)))
        fold_scores.append(max(s_ch))

    return {
        "pvalue": float(min(1.0, 2.0 * min(fold_pvals))),
        "cvm_max": float(np.mean(fold_scores)),
        "score": float(np.mean(fold_scores)),
    }


def eval_allen_preranks(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    ts_block_len: int = 1,
) -> dict[str, float]:
    """Allen et al. (arXiv:2307.05846) hand-crafted multivariate pre-rank functions."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    n_sim = ys.shape[1]
    n_anc = max(2, n_sim // 3)
    ys_anc = ys[:, :n_anc, :]
    ys_rk = ys[:, n_anc:, :]

    u_sum = randomized_pit_1d(yt.mean(axis=1), ys.mean(axis=2), rng)
    u_l2 = randomized_pit_1d(np.linalg.norm(yt, axis=1), np.linalg.norm(ys, axis=2), rng)
    mu_anc = ys_anc.mean(axis=1)
    u_disp = randomized_pit_1d(
        np.linalg.norm(yt - mu_anc, axis=1),
        np.linalg.norm(ys_rk - mu_anc[:, None, :], axis=2),
        rng,
    )
    m_sub = min(n_anc, 24)
    d_s_anc = np.linalg.norm(ys_rk[:, :, None, :] - ys_anc[:, None, :m_sub, :], axis=3).mean(axis=2)
    d_t_anc = np.linalg.norm(yt[:, None, :] - ys_anc[:, :m_sub, :], axis=2).mean(axis=1)
    u_avgd = randomized_pit_1d(d_t_anc, d_s_anc, rng)

    pvals, scores = [], []
    for u in (u_sum, u_l2, u_disp, u_avgd):
        res = _cvm_or_wild(u, time_series=time_series, ts_block_len=ts_block_len, rng=rng)
        pvals.append(res["pvalue"])
        scores.append(res["cvm_norm"])
    return {
        "pvalue": float(min(1.0, len(pvals) * min(pvals))),
        "score": float(max(scores)),
    }


def eval_pqmass(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    n_regions: int = 20,
    n_trials: int = 5,
) -> dict[str, float]:
    """PQMass (Lemos et al., arXiv:2402.04355): Voronoi chi-squared test."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, _ = ys.shape
    n_anc = max(2, n_sim // 2)
    mu_anc = ys[:, :n_anc, :].mean(axis=1)
    y_q = ys[:, n_anc, :]
    zt = yt - mu_anc
    zq = y_q - mu_anc
    scale = np.std(zq, axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    zt = zt / scale
    zq = zq / scale

    idx_ref = min(n_sim - 1, n_anc + 1)
    z_ref_pool = (ys[:, idx_ref, :] - mu_anc) / scale
    k_reg = min(n_regions, max(4, l_num // 15))

    pvals, chi2_stats = [], []
    for _ in range(n_trials):
        c_idx = rng.choice(l_num, size=k_reg, replace=False)
        centers = z_ref_pool[c_idx]
        dt = np.sum((zt[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        dq = np.sum((zq[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        ct = np.bincount(np.argmin(dt, axis=1), minlength=k_reg).astype(np.float64)
        cq = np.bincount(np.argmin(dq, axis=1), minlength=k_reg).astype(np.float64)
        tot = ct + cq
        valid = tot > 0
        if np.sum(valid) < 2:
            pvals.append(1.0)
            chi2_stats.append(0.0)
            continue
        chi2 = float(np.sum(((ct[valid] - cq[valid]) ** 2) / tot[valid]))
        df = int(np.sum(valid)) - 1
        pvals.append(float(stats.chi2.sf(chi2, df=df)))
        chi2_stats.append(chi2 / float(max(1, df)))

    return {
        "pvalue": float(min(1.0, n_trials * min(pvals))),
        "score": float(np.mean(chi2_stats)),
    }


def eval_v1_hotelling_lw_perm(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    ridge_lambda: float = 1e-2,
    n_perm: int = 299,
    device: torch.device | None = None,
) -> dict[str, float]:
    """V1-Perm: Hotelling-T^2 + Ledoit-Wolf Frobenius with exact Paired-Exchangeability Perm.

    Uses split-anchor N1 to compute mu_{q,i} and pooled Sigma_q^{-1/2}, keeping
    {y_i*, y_{i, N1}, ..., y_{i, N-1}} strictly exchangeable under H_0 for ANY distribution!
    """
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys.shape
    n_anc = max(2, n_sim // 3)
    ys_anc = ys[:, :n_anc, :]
    mu_anc = ys_anc.mean(axis=1)  # (L, D)

    diff_anc = ys_anc - mu_anc[:, None, :]
    cstd = np.std(diff_anc.reshape(-1, d), axis=0)
    cstd = np.where(cstd < 1e-6, 1.0, cstd)
    flat = (diff_anc / cstd[None, None, :]).reshape(-1, d)
    dev = device if device is not None else torch.device("cpu")
    if dev.type == "cuda" and d >= 16:
        ft = torch.as_tensor(flat, dtype=torch.float32, device=dev)
        sq = ((ft.T @ ft) / float(max(1, l_num * (n_anc - 1)))).detach().cpu().numpy().astype(np.float64)
    else:
        sq = (flat.T @ flat) / float(max(1, l_num * (n_anc - 1)))
    sq = 0.5 * (sq + sq.T) + ridge_lambda * np.eye(d)
    ev, ec = np.linalg.eigh(sq)
    wq = (ec * (1.0 / np.sqrt(np.maximum(ev, 1e-6)))[None, :]) @ ec.T
    a_white = wq * (1.0 / cstd)[None, :]

    # Form exchangeable pool of standardized residuals: index 0 is y_true, 1..M are y_sim[N1:N1+M]
    m_pool = min(32, n_sim - n_anc)
    pool_raw = np.concatenate([yt[:, None, :], ys[:, n_anc : n_anc + m_pool, :]], axis=1) - mu_anc[:, None, :]
    # Transform to whitened residuals z_pool: (L, M+1, D)
    z_pool = (pool_raw.reshape(-1, d) @ a_white.T).reshape(l_num, m_pool + 1, d)
    z_pool_t = torch.as_tensor(z_pool, dtype=torch.float32, device=dev)
    eye_d = torch.eye(d, dtype=torch.float32, device=dev)

    def _stats(z_mat: torch.Tensor) -> tuple[float, float]:
        z_bar = z_mat.mean(dim=0)
        t_mean = float(torch.dot(z_bar, z_bar).item())
        cov = (z_mat.T @ z_mat) / float(l_num)
        diff_i = cov - eye_d
        t_cov = float(torch.sum(diff_i * diff_i).item())
        return t_mean, t_cov

    tm_obs, tc_obs = _stats(z_pool_t[:, 0, :])
    tm_perm = np.empty(n_perm, dtype=np.float64)
    tc_perm = np.empty(n_perm, dtype=np.float64)
    row_idx = torch.arange(l_num, device=dev)
    choices = rng.integers(0, m_pool + 1, size=(n_perm, l_num))
    choices_t = torch.as_tensor(choices, dtype=torch.long, device=dev)
    for b in range(n_perm):
        zb = z_pool_t[row_idx, choices_t[b], :]
        tm_perm[b], tc_perm[b] = _stats(zb)

    p_mean = float((1 + np.sum(tm_perm >= tm_obs - 1e-12)) / float(n_perm + 1))
    p_cov = float((1 + np.sum(tc_perm >= tc_obs - 1e-12)) / float(n_perm + 1))
    zm = (tm_obs - float(np.mean(tm_perm))) / (float(np.std(tm_perm)) + 1e-12)
    zc = (tc_obs - float(np.mean(tc_perm))) / (float(np.std(tc_perm)) + 1e-12)
    return {
        "pvalue": float(min(1.0, 2.0 * min(p_mean, p_cov))),
        "p_mean": p_mean,
        "p_cov": p_cov,
        "score": float(max(0.0, max(zm, zc))),
    }


def eval_v2_scores_perm_and_knuppel(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    max_pairs: int = 48,
    vario_p: float = 0.5,
    n_perm: int = 299,
    time_series: bool = False,
    ts_block_len: int = 1,
) -> dict[str, dict[str, Any]]:
    """V2-Perm + Proper Scoring Rules + Knuppel (2211.16362) Score-PIT.

    Computes:
      - EnergyScore & VariogramScore (p=0.5) [raw proper scoring rules]
      - V2-Energy-Perm & V2-Vario-Perm [exact Paired-Exchangeability Permutation p-values]
      - Knuppel-ScorePIT [exact 1D PIT of Energy Score against disjoint q-ensemble -> CvM]
    """
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys.shape

    # Split N into anchor ensemble (to define the scoring rule S(q_anc, y)) and exchangeable
    # evaluation pool {y*, y_sim[N1:]}! Strictly exact finite-N exchangeability under H_0.
    n_anc = max(4, min(max_pairs, n_sim // 2))
    ys_anc = ys[:, :n_anc, :]  # (L, n_anc, D)
    m_pool = min(32, n_sim - n_anc)
    y_pool = np.concatenate([yt[:, None, :], ys[:, n_anc : n_anc + m_pool, :]], axis=1)  # (L, M+1, D)

    # Energy score term 1 for each candidate y in pool: E_anc ||Y_anc - y||
    # Shape: (L, M+1, n_anc) -> mean over n_anc -> (L, M+1)
    # Vectorized via ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    p_sq = np.sum(y_pool * y_pool, axis=2)  # (L, M+1)
    a_sq = np.sum(ys_anc * ys_anc, axis=2)  # (L, n_anc)
    cross = np.einsum("lmd,lad->lma", y_pool, ys_anc)
    d_pa = np.sqrt(np.maximum(0.0, p_sq[:, :, None] + a_sq[:, None, :] - 2.0 * cross) + 1e-12)
    es_term1_pool = d_pa.mean(axis=2)  # (L, M+1)

    # Energy score term 2 (constant across pool for each i)
    a_cross = np.einsum("lad,lbd->lab", ys_anc, ys_anc)
    d_aa = np.sqrt(np.maximum(0.0, a_sq[:, :, None] + a_sq[:, None, :] - 2.0 * a_cross) + 1e-12)
    es_term2 = d_aa.sum(axis=(1, 2)) / float(max(1, n_anc * (n_anc - 1)))
    es_pool = es_term1_pool - 0.5 * es_term2[:, None]  # (L, M+1)
    es_obs_val = float(np.mean(es_pool[:, 0]))

    # Paired-exchangeability permutation test on Energy Score (two-sided via |mean - null_mean|)
    choices = rng.integers(0, m_pool + 1, size=(n_perm, l_num))
    row_idx = np.arange(l_num)[None, :]
    es_perm = es_pool[row_idx, choices].mean(axis=1)
    mu_es = float(np.mean(es_perm))
    sd_es = float(np.std(es_perm) + 1e-12)
    p_es_perm = float((1 + np.sum(np.abs(es_perm - mu_es) >= abs(es_obs_val - mu_es) - 1e-12)) / float(n_perm + 1))

    # Knuppel (2211.16362) Score-PIT: rank es_pool[:, 0] among es_pool[:, 1:]
    u_score = randomized_pit_1d(es_pool[:, 0], es_pool[:, 1:], rng)
    knuppel_res = _cvm_or_wild(u_score, time_series=time_series, ts_block_len=ts_block_len, rng=rng)

    # Variogram score (p=0.5) on exchangeable pool
    if d <= 32:
        idx_a, idx_b = np.triu_indices(d, k=1)
    else:
        n_pair = 512
        idx_a = rng.integers(0, d, size=n_pair)
        idx_b = (idx_a + rng.integers(1, d, size=n_pair)) % d

    if len(idx_a) == 0:
        vs_obs_val = 0.0
        p_vs_perm = 1.0
        z_vs = 0.0
    else:
        vm_anc = (np.abs(ys_anc[:, :, idx_a] - ys_anc[:, :, idx_b]) ** vario_p).mean(axis=1)  # (L, P)
        vp_pool = np.abs(y_pool[:, :, idx_a] - y_pool[:, :, idx_b]) ** vario_p  # (L, M+1, P)
        vs_pool = np.mean((vp_pool - vm_anc[:, None, :]) ** 2, axis=2)  # (L, M+1)
        vs_obs_val = float(np.mean(vs_pool[:, 0]))
        vs_perm = vs_pool[row_idx, choices].mean(axis=1)
        mu_vs = float(np.mean(vs_perm))
        sd_vs = float(np.std(vs_perm) + 1e-12)
        p_vs_perm = float((1 + np.sum(np.abs(vs_perm - mu_vs) >= abs(vs_obs_val - mu_vs) - 1e-12)) / float(n_perm + 1))
        z_vs = abs(vs_obs_val - mu_vs) / sd_vs

    return {
        "EnergyScore": {"score": es_obs_val, "pvalue": None, "has_pvalue": False},
        "VariogramScore": {"score": vs_obs_val, "pvalue": None, "has_pvalue": False},
        "V2-Energy-Perm": {
            "pvalue": p_es_perm,
            "score": float(abs(es_obs_val - mu_es) / sd_es),
        },
        "V2-Vario-Perm": {
            "pvalue": p_vs_perm,
            "score": float(z_vs),
        },
        "Knuppel-ScorePIT": {
            "pvalue": knuppel_res["pvalue"],
            "cvm_norm": knuppel_res["cvm_norm"],
            "score": knuppel_res["cvm_norm"],
        },
    }


def eval_v3_whitened_cmmd_perm(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    ridge_lambda: float = 1e-2,
    n_perm: int = 499,
    device: torch.device | None = None,
) -> dict[str, float]:
    """V3-Perm: Whitened-Residual Conditional MMD-Perm (K_X * K_Z) with exact Rademacher signs."""
    rng = np.random.default_rng(seed)
    dev = device if device is not None else torch.device("cpu")
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys.shape

    # Split-anchor whitening so (z_true, z_q) are strictly exchangeable under H_0!
    n_anc = max(2, n_sim // 3)
    ys_anc = ys[:, :n_anc, :]
    mu_anc = ys_anc.mean(axis=1)
    diff_anc = ys_anc - mu_anc[:, None, :]
    cstd = np.std(diff_anc.reshape(-1, d), axis=0)
    cstd = np.where(cstd < 1e-6, 1.0, cstd)
    flat = (diff_anc / cstd[None, None, :]).reshape(-1, d)
    if dev.type == "cuda" and d >= 16:
        ft = torch.as_tensor(flat, dtype=torch.float32, device=dev)
        sq = ((ft.T @ ft) / float(max(1, l_num * (n_anc - 1)))).detach().cpu().numpy().astype(np.float64)
    else:
        sq = (flat.T @ flat) / float(max(1, l_num * (n_anc - 1)))
    sq = 0.5 * (sq + sq.T) + ridge_lambda * np.eye(d)
    ev, ec = np.linalg.eigh(sq)
    wq = (ec * (1.0 / np.sqrt(np.maximum(ev, 1e-6)))[None, :]) @ ec.T
    a_white = wq * (1.0 / cstd)[None, :]

    zt = ((yt - mu_anc) @ a_white.T).astype(np.float32)
    zq = ((ys[:, n_anc, :] - mu_anc) @ a_white.T).astype(np.float32)
    zt_t = torch.as_tensor(zt, dtype=torch.float32, device=dev)
    zq_t = torch.as_tensor(zq, dtype=torch.float32, device=dev)

    def _rbf(a: torch.Tensor, b: torch.Tensor, med_val: float | None = None) -> tuple[torch.Tensor, float]:
        sa = (a * a).sum(dim=1, keepdim=True)
        sb = (b * b).sum(dim=1, keepdim=True)
        d2 = torch.clamp(sa + sb.T - 2.0 * (a @ b.T), min=0.0)
        if med_val is None:
            triu = torch.triu_indices(a.shape[0], a.shape[0], offset=1, device=dev)
            mv = float(torch.median(d2[triu[0], triu[1]]).item()) if triu.numel() > 0 else 1.0
            if not math.isfinite(mv) or mv <= 1e-8:
                mv = 1.0
        else:
            mv = med_val
        return torch.exp(-d2 / (2.0 * mv)), mv

    kz_tt, med_z = _rbf(zt_t, zt_t)
    kz_qq, _ = _rbf(zq_t, zq_t, med_z)
    kz_tq, _ = _rbf(zt_t, zq_t, med_z)
    kz_diff = kz_tt + kz_qq - kz_tq - kz_tq.T

    if x is not None:
        x_np = np.asarray(x, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np[:, None]
        x_sd = np.std(x_np, axis=0, keepdims=True)
        x_sd = np.where(x_sd < 1e-6, 1.0, x_sd)
        xt = torch.as_tensor(x_np / x_sd, dtype=torch.float32, device=dev)
        kx, _ = _rbf(xt, xt)
        w_mat = kx * kz_diff
    else:
        w_mat = kz_diff

    w_mat.fill_diagonal_(0.0)
    inv_l = 1.0 / float(max(1, l_num * (l_num - 1)))
    t_obs = float(w_mat.sum().item()) * inv_l

    signs_t = torch.as_tensor(
        rng.choice([-1.0, 1.0], size=(l_num, n_perm)).astype(np.float32), dtype=torch.float32, device=dev
    )
    t_perm = (torch.sum(signs_t * (w_mat @ signs_t), dim=0) * inv_l).detach().cpu().numpy()
    pval = float((1 + np.sum(t_perm >= t_obs - 1e-12)) / float(n_perm + 1))
    z_score = (t_obs - float(np.mean(t_perm))) / (float(np.std(t_perm)) + 1e-12)
    return {"pvalue": pval, "cmmd_stat": t_obs, "score": float(max(0.0, z_score))}


def eval_lc2st(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    gap: int = 0,
    n_perm: int = 299,
) -> dict[str, float]:
    """L-C2ST (Linhart et al., arXiv:2306.03580): local classifier 2-sample test."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num = yt.shape[0]
    x_arr = np.zeros((l_num, 1), dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]

    yq = ys[:, 0, :]
    idx0, idx1 = make_two_folds(l_num, rng, time_series=time_series, gap=gap)

    fold_pvals, fold_stats = [], []
    for f_idx, (fit_idx, eval_idx) in enumerate(((idx0, idx1), (idx1, idx0))):
        x_tr = np.vstack([
            np.hstack([x_arr[fit_idx], yt[fit_idx]]),
            np.hstack([x_arr[fit_idx], yq[fit_idx]]),
        ])
        y_tr = np.concatenate([np.ones(len(fit_idx)), np.zeros(len(fit_idx))])
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)

        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=80,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed + 17 * f_idx,
            alpha=1e-2,
        )
        clf.fit(x_tr_s, y_tr)

        pt = clf.predict_proba(scaler.transform(np.hstack([x_arr[eval_idx], yt[eval_idx]])))[:, 1]
        pq = clf.predict_proba(scaler.transform(np.hstack([x_arr[eval_idx], yq[eval_idx]])))[:, 1]
        diff = pt - pq
        t_obs = float(np.mean(diff))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
        t_perm = (signs @ diff) / float(len(diff))
        pval = float((1 + np.sum(t_perm >= t_obs - 1e-12)) / float(n_perm + 1))
        fold_pvals.append(pval)
        fold_stats.append(max(0.0, t_obs))

    return {"pvalue": float(min(1.0, 2.0 * min(fold_pvals))), "score": float(np.mean(fold_stats))}


def eval_discriminative_calibration(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    gap: int = 0,
    n_perm: int = 299,
) -> dict[str, float]:
    """Discriminative Calibration (Yao et al., arXiv:2305.14593)."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num = yt.shape[0]
    x_arr = np.zeros((l_num, 1), dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]

    yq = ys[:, 0, :]
    idx0, idx1 = make_two_folds(l_num, rng, time_series=time_series, gap=gap)
    fold_pvals, fold_stats = [], []
    for f_idx, (fit_idx, eval_idx) in enumerate(((idx0, idx1), (idx1, idx0))):
        x_tr = np.vstack([
            np.hstack([x_arr[fit_idx], yt[fit_idx]]),
            np.hstack([x_arr[fit_idx], yq[fit_idx]]),
        ])
        y_tr = np.concatenate([np.ones(len(fit_idx)), np.zeros(len(fit_idx))])
        clf = RandomForestClassifier(
            n_estimators=60, max_depth=8, random_state=seed + 29 * f_idx, n_jobs=1
        )
        clf.fit(x_tr, y_tr)
        pt = clf.predict_proba(np.hstack([x_arr[eval_idx], yt[eval_idx]]))[:, 1]
        pq = clf.predict_proba(np.hstack([x_arr[eval_idx], yq[eval_idx]]))[:, 1]
        diff = pt - pq
        t_obs = float(np.mean(diff))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
        t_perm = (signs @ diff) / float(len(diff))
        pval = float((1 + np.sum(t_perm >= t_obs - 1e-12)) / float(n_perm + 1))
        fold_pvals.append(pval)
        fold_stats.append(max(0.0, t_obs))

    return {"pvalue": float(min(1.0, 2.0 * min(fold_pvals))), "score": float(np.mean(fold_stats))}


def eval_nn_ck2st(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    n_perm: int = 499,
    device: torch.device | None = None,
) -> dict[str, float]:
    """NN-CK2ST (arXiv:2407.16550): conditional kernel two-sample test in raw Y space."""
    rng = np.random.default_rng(seed)
    dev = device if device is not None else torch.device("cpu")
    yt = np.asarray(y_true, dtype=np.float32)
    ys = np.asarray(y_sim, dtype=np.float32)
    l_num = yt.shape[0]
    yq = ys[:, 0, :]

    y_std = np.std(np.vstack([yt, yq]), axis=0, keepdims=True)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)
    yt_t = torch.as_tensor(yt / y_std, dtype=torch.float32, device=dev)
    yq_t = torch.as_tensor(yq / y_std, dtype=torch.float32, device=dev)

    def _rbf(a: torch.Tensor, b: torch.Tensor, med_val: float | None = None) -> tuple[torch.Tensor, float]:
        sa = (a * a).sum(dim=1, keepdim=True)
        sb = (b * b).sum(dim=1, keepdim=True)
        d2 = torch.clamp(sa + sb.T - 2.0 * (a @ b.T), min=0.0)
        if med_val is None:
            triu = torch.triu_indices(a.shape[0], a.shape[0], offset=1, device=dev)
            mv = float(torch.median(d2[triu[0], triu[1]]).item()) if triu.numel() > 0 else 1.0
            if not math.isfinite(mv) or mv <= 1e-8:
                mv = 1.0
        else:
            mv = med_val
        return torch.exp(-d2 / (2.0 * mv)), mv

    ky_tt, med_y = _rbf(yt_t, yt_t)
    ky_qq, _ = _rbf(yq_t, yq_t, med_y)
    ky_tq, _ = _rbf(yt_t, yq_t, med_y)
    ky_diff = ky_tt + ky_qq - ky_tq - ky_tq.T

    if x is not None:
        x_np = np.asarray(x, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np[:, None]
        x_sd = np.std(x_np, axis=0, keepdims=True)
        x_sd = np.where(x_sd < 1e-6, 1.0, x_sd)
        xt = torch.as_tensor(x_np / x_sd, dtype=torch.float32, device=dev)
        kx, _ = _rbf(xt, xt)
        w_mat = kx * ky_diff
    else:
        w_mat = ky_diff

    w_mat.fill_diagonal_(0.0)
    inv_l = 1.0 / float(max(1, l_num * (l_num - 1)))
    t_obs = float(w_mat.sum().item()) * inv_l

    signs_t = torch.as_tensor(
        rng.choice([-1.0, 1.0], size=(l_num, n_perm)).astype(np.float32), dtype=torch.float32, device=dev
    )
    t_perm = (torch.sum(signs_t * (w_mat @ signs_t), dim=0) * inv_l).detach().cpu().numpy()
    pval = float((1 + np.sum(t_perm >= t_obs - 1e-12)) / float(n_perm + 1))
    z_score = (t_obs - float(np.mean(t_perm))) / (float(np.std(t_perm)) + 1e-12)
    return {"pvalue": pval, "ck2st_stat": t_obs, "score": float(max(0.0, z_score))}


def eval_ladar_r_hsic_ert(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    gap: int = 0,
    n_perm: int = 499,
    device: torch.device | None = None,
) -> dict[str, dict[str, float]]:
    """Conditional diagnostics operating on radial PIT U(x): R_HSIC, LADaR/Cal-PIT, ERT."""
    rng = np.random.default_rng(seed)
    yt, ys = _normalize_box_01(
        np.asarray(y_true, dtype=np.float64), np.asarray(y_sim, dtype=np.float64)
    )
    l_num, n_sim, _ = ys.shape
    x_arr = np.zeros((l_num, 1), dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]

    n_anc = max(2, n_sim // 3)
    mu_anc = ys[:, :n_anc, :].mean(axis=1)
    d_t = np.linalg.norm(yt - mu_anc, axis=1)
    d_s = np.linalg.norm(ys[:, n_anc:, :] - mu_anc[:, None, :], axis=2)
    u_rad = randomized_pit_1d(d_t, d_s, rng)

    x_std = (x_arr - x_arr.mean(axis=0, keepdims=True)) / np.where(
        x_arr.std(axis=0, keepdims=True) < 1e-6, 1.0, x_arr.std(axis=0, keepdims=True)
    )
    r_hsic_list = _hsic_rbf_linear_perm(
        x_std, [u_rad - 0.5, np.abs(u_rad - 0.5) - 0.25], rng=rng, n_perm=n_perm, device=device
    )
    p_rhsic = float(min(1.0, 2.0 * min(r_hsic_list[0]["pvalue"], r_hsic_list[1]["pvalue"])))
    s_rhsic = float(max(r_hsic_list[0]["z_score"], r_hsic_list[1]["z_score"]))

    idx0, idx1 = make_two_folds(l_num, rng, time_series=time_series, gap=gap)
    ladar_pvals, ladar_scores = [], []
    ert_pvals, ert_scores = [], []
    alpha_cov = 0.5

    for f_idx, (fit_idx, eval_idx) in enumerate(((idx0, idx1), (idx1, idx0))):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_arr[fit_idx])
        x_ev = scaler.transform(x_arr[eval_idx])
        u_tr = u_rad[fit_idx]
        u_ev = u_rad[eval_idx]

        reg = MLPRegressor(
            hidden_layer_sizes=(32, 16), max_iter=80, alpha=1e-1, random_state=seed + 31 * f_idx
        )
        reg.fit(x_tr, u_tr)
        u_hat = np.clip(reg.predict(x_ev), 0.0, 1.0)
        u_c = u_ev - 0.5
        uh_c = u_hat - np.mean(u_hat)
        corr_obs = float(np.mean(u_c * uh_c))
        perm_corrs = np.empty(n_perm, dtype=np.float64)
        for b in range(n_perm):
            perm_corrs[b] = float(np.mean(rng.permutation(u_c) * uh_c))
        p_lad = float((1 + np.sum(perm_corrs >= corr_obs - 1e-12)) / float(n_perm + 1))
        z_lad = (corr_obs - float(np.mean(perm_corrs))) / (float(np.std(perm_corrs)) + 1e-12)
        ladar_pvals.append(p_lad)
        ladar_scores.append(max(0.0, z_lad))

        y_cov_tr = (u_tr <= alpha_cov).astype(np.int64)
        y_cov_ev = (u_ev <= alpha_cov).astype(np.float64)
        if len(np.unique(y_cov_tr)) < 2:
            ert_pvals.append(1.0)
            ert_scores.append(0.0)
        else:
            clf = RandomForestClassifier(
                n_estimators=40, max_depth=5, random_state=seed + 43 * f_idx, n_jobs=1
            )
            clf.fit(x_tr, y_cov_tr)
            p_hat = clf.predict_proba(x_ev)[:, 1]
            er_obs = float(np.mean((y_cov_ev - alpha_cov) ** 2 - (y_cov_ev - p_hat) ** 2))
            perm_er = np.empty(n_perm, dtype=np.float64)
            for b in range(n_perm):
                y_p = rng.permutation(y_cov_ev)
                perm_er[b] = float(np.mean((y_p - alpha_cov) ** 2 - (y_p - p_hat) ** 2))
            p_ert = float((1 + np.sum(perm_er >= er_obs - 1e-12)) / float(n_perm + 1))
            z_ert = (er_obs - float(np.mean(perm_er))) / (float(np.std(perm_er)) + 1e-12)
            ert_pvals.append(p_ert)
            ert_scores.append(max(0.0, z_ert))

    return {
        "R_HSIC": {"pvalue": p_rhsic, "score": max(0.0, s_rhsic)},
        "LADaR": {"pvalue": float(min(1.0, 2.0 * min(ladar_pvals))), "score": float(np.mean(ladar_scores))},
        "ERT": {"pvalue": float(min(1.0, 2.0 * min(ert_pvals))), "score": float(np.mean(ert_scores))},
    }


def eval_all_baselines(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    gap: int = 0,
    ts_block_len: int = 1,
    include_classifiers: bool = True,
    device: torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all required baselines + V1/V2/V3-Perm + Switch-TARP-CvM on identical inputs."""
    out: dict[str, dict[str, Any]] = {}
    out.update(
        eval_mira_and_tarp(
            x, y_true, y_sim, seed=seed, time_series=time_series, ts_block_len=ts_block_len
        )
    )
    out["qW-TARP"] = eval_qwhitened_tarp(
        y_true, y_sim, seed=seed + 1, time_series=time_series, gap=gap, ts_block_len=ts_block_len
    )
    out["Coord-PIT"] = eval_coord_pit(
        y_true, y_sim, seed=seed + 2, time_series=time_series, ts_block_len=ts_block_len
    )
    out["Rand1D-SBC"] = eval_rand1d_sbc(
        y_true, y_sim, seed=seed + 3, time_series=time_series, ts_block_len=ts_block_len
    )
    out["Predictive-PCA"] = eval_predictive_pca(
        y_true, y_sim, seed=seed + 4, time_series=time_series, gap=gap, ts_block_len=ts_block_len
    )
    out["Allen-PreRanks"] = eval_allen_preranks(
        y_true, y_sim, seed=seed + 5, time_series=time_series, ts_block_len=ts_block_len
    )
    out["PQMass"] = eval_pqmass(y_true, y_sim, seed=seed + 6)
    out["V1-HotLW-Perm"] = eval_v1_hotelling_lw_perm(y_true, y_sim, seed=seed + 7, device=device)
    out.update(
        eval_v2_scores_perm_and_knuppel(
            y_true, y_sim, seed=seed + 8, time_series=time_series, ts_block_len=ts_block_len
        )
    )
    out["V3-Whitened-cMMD-Perm"] = eval_v3_whitened_cmmd_perm(
        x, y_true, y_sim, seed=seed + 9, device=device
    )
    out["StdRes-Hotelling-Sph"] = run_stdres_hotelling_sphericity(y_true, y_sim, device=device)

    if include_classifiers:
        out["L-C2ST"] = eval_lc2st(x, y_true, y_sim, seed=seed + 10, time_series=time_series, gap=gap)
        out["Discrim-Cal"] = eval_discriminative_calibration(
            x, y_true, y_sim, seed=seed + 11, time_series=time_series, gap=gap
        )
        out["NN-CK2ST"] = eval_nn_ck2st(x, y_true, y_sim, seed=seed + 12, device=device)
        out.update(
            eval_ladar_r_hsic_ert(
                x, y_true, y_sim, seed=seed + 13, time_series=time_series, gap=gap, device=device
            )
        )
    return out
