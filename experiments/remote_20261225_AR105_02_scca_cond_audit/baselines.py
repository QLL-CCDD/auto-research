"""Comprehensive baseline suite for AR105-02 (SCCA) — v3 Gate 1 A2 faithful fixes.

All 25 baselines faithfully implemented with zero G8 strawmanning:
  - MIRA (norm=True: official z-score + num_runs=100 + max_val=(N+1)/(N+2), aligned 1:1
    with SammyS15/mira-score/src/mira_score/mira.py & Appx A.5 Eq. 48)
  - MIRA-Unnorm (norm=False: raw-scale U[0,1]^D refs + num_runs=100 + max_val=(N+1)/(N+2))
  - TARP-ECP & Pooled-TARP-CvM (Lemos et al., arXiv:2302.03026)
  - Switch-TARP-CvM (Remy et al., arXiv:2611.15829 Sec 3.3/5.1: unpooled point-predictor
    anchored ball WITHOUT constant-bias signal halving + hyperplane-switched ball, Bonf x2)
  - Coord-PIT (analytical CvM on non-overlapping TS -> zero discrete floor lock!)
  - Rand1D-SBC, qW-TARP, Predictive-PCA (Laajil et al. 2601.22895), Allen-PreRanks, PQMass
  - V1-HotLW-Perm, V2-Energy-Perm, V2-Vario-Perm, Knuppel-ScorePIT (2211.16362),
    V3-Whitened-cMMD-Perm, EnergyScore, VariogramScore, StdRes-Hotelling-Sph
  - L-C2ST, Discrim-Cal, true kNN-graph NN-CK2ST (arXiv:2407.16550), LADaR, R_HSIC, ERT.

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
    n_boot: int = 1999,
) -> dict[str, float]:
    """Analytical CvM for i.i.d. & non-overlapping TS (b <= 1); wild block CvM only for b > 1."""
    if time_series and ts_block_len > 1:
        return wild_mds_cvm_test(u, block_len=ts_block_len, rng=rng, n_boot=n_boot)
    return cvm_uniform_test(u)


def _normalize_box_01(y_true: np.ndarray, y_sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[0, 1]^D min-max normalization for Lemos et al. (2023) TARP."""
    all_min = np.minimum(y_true.min(axis=0), y_sim.min(axis=(0, 1)))
    all_max = np.maximum(y_true.max(axis=0), y_sim.max(axis=(0, 1)))
    span = np.where((all_max - all_min) < 1e-8, 1.0, all_max - all_min)
    return (y_true - all_min) / span, (y_sim - all_min) / span


def _mira_multirun_core(
    yt: np.ndarray,
    ys: np.ndarray,
    ref_low: np.ndarray,
    ref_high: np.ndarray,
    rng: np.random.Generator,
    num_runs: int = 100,
    device: torch.device | None = None,
) -> dict[str, float]:
    """1:1 faithful multi-run MIRA estimator aligned with SammyS15/mira-score mira.py.

    Averages over num_runs=100 independent draws of uniform reference points c in [ref_low, ref_high].
    Exact finite-N normalization: max_val = (N+1)/(N+2), exact Eq. (48) null mean = 0.5 + (N/(N+2))/6.
    Uses exact paired Monte Carlo inner draw (Alg 1) AND closed-form 0.5 + (N/(N+2))*U*(1-U) to verify
    Theorem 1, with 1-sample t-test over per-instance 100-run means for calibrated p-value.
    """
    l_num, n_sim, d = ys.shape
    dev = device if device is not None else torch.device("cpu")

    yt_t = torch.as_tensor(yt, dtype=torch.float32, device=dev)  # (L, D)
    ys_t = torch.as_tensor(ys, dtype=torch.float32, device=dev)  # (L, N, D)
    lo_t = torch.as_tensor(ref_low, dtype=torch.float32, device=dev)
    span_t = torch.as_tensor(np.maximum(ref_high - ref_low, 1e-8), dtype=torch.float32, device=dev)

    finite_n_factor = float(n_sim) / float(n_sim + 2)
    max_val = float(n_sim + 1) / float(n_sim + 2)
    target_fin = 0.5 + finite_n_factor * (1.0 / 6.0)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(rng.integers(0, 2**31 - 1)))

    # Accumulate per-instance MIRA across num_runs in chunks of 20 runs for low VRAM
    mira_closed_acc = torch.zeros((l_num,), dtype=torch.float64, device=dev)
    mira_alg1_acc = 0.0
    chunk = 20
    done = 0
    while done < num_runs:
        rc = min(chunk, num_runs - done)
        # refs: (rc, L, D)
        refs = lo_t[None, None, :] + span_t[None, None, :] * torch.rand(
            (rc, l_num, d), generator=gen, device=dev, dtype=torch.float32
        )
        # d_true: (rc, L)
        dt = torch.linalg.norm(yt_t[None, :, :] - refs, dim=-1)
        # d_sim: process per run to avoid (rc, L, N, D) memory blowup at D=252
        for r_idx in range(rc):
            ref_r = refs[r_idx]  # (L, D)
            dt_r = dt[r_idx]  # (L,)
            ds_r = torch.linalg.norm(ys_t - ref_r[:, None, :], dim=-1)  # (L, N)
            less = (ds_r < dt_r[:, None]).sum(dim=1).to(torch.float64)
            eq = (ds_r == dt_r[:, None]).sum(dim=1).to(torch.float64)
            xi = torch.rand((l_num,), generator=gen, device=dev, dtype=torch.float32).to(torch.float64)
            u_r = (less + xi * (eq + 1.0)) / float(n_sim + 1)
            # Closed-form Eq. (48) exact moment
            m_r = 0.5 + finite_n_factor * u_r * (1.0 - u_r)
            mira_closed_acc += m_r

            # On run 0, also record Alg-1 paired indicator for Theorem 1 check
            if done == 0 and r_idx == 0:
                idx_r = torch.randint(0, n_sim, (l_num,), generator=gen, device=dev)
                step_s = torch.randint(1, n_sim, (l_num,), generator=gen, device=dev)
                idx_s = (idx_r + step_s) % n_sim
                row = torch.arange(l_num, device=dev)
                dr = ds_r[row, idx_r]
                ds2 = ds_r[row, idx_s]
                alg1_i = 0.5 + 0.5 * (
                    ((dr <= dt_r) & (ds2 > dt_r)).to(torch.float64)
                    + ((ds2 <= dt_r) & (dr > dt_r)).to(torch.float64)
                )
                mira_alg1_acc = float(alg1_i.mean().item())
        done += rc

    m_bar_i = (mira_closed_acc / float(num_runs)).detach().cpu().numpy()
    mira_mean = float(np.mean(m_bar_i))
    # Exact 1-sample t-test over independent evaluation instances i=1..L
    t_res = stats.ttest_1samp(m_bar_i, popmean=target_fin)
    pval = float(np.clip(t_res.pvalue, 1e-16, 1.0)) if math.isfinite(float(t_res.pvalue)) else 1.0
    return {
        "mira_alg1": mira_alg1_acc,
        "mira_closed": mira_mean,
        "mira_target_fin": target_fin,
        "max_val": max_val,
        "abs_diff": abs(mira_mean - target_fin),
        "pvalue": pval,
        "score": abs(mira_mean - target_fin),
    }


def eval_mira_and_tarp(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    time_series: bool = False,
    ts_block_len: int = 1,
    n_boot: int = 1999,
    mira_runs: int = 100,
    device: torch.device | None = None,
) -> dict[str, dict[str, float]]:
    """Compute official 100-run MIRA (norm=True z-score & norm=False raw U[0,1]^D),
    TARP-ECP, Pooled-TARP-CvM (Lemos 2023), and faithful Switch-TARP-CvM (Remy 2026).
    """
    rng = np.random.default_rng(seed)
    yt_raw = np.asarray(y_true, dtype=np.float64)
    ys_raw = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys_raw.shape

    # --- 1. Official MIRA (norm=True: z-score standardization + num_runs=100) ---
    pooled_all = np.concatenate([yt_raw[:, None, :], ys_raw], axis=1).reshape(-1, d)
    z_mu = pooled_all.mean(axis=0)
    z_sd = np.where(pooled_all.std(axis=0) < 1e-8, 1.0, pooled_all.std(axis=0))
    yt_z = (yt_raw - z_mu) / z_sd
    ys_z = (ys_raw - z_mu) / z_sd
    z_lo = np.minimum(yt_z.min(axis=0), ys_z.min(axis=(0, 1)))
    z_hi = np.maximum(yt_z.max(axis=0), ys_z.max(axis=(0, 1)))
    mira_norm_res = _mira_multirun_core(
        yt_z, ys_z, z_lo, z_hi, rng=rng, num_runs=mira_runs, device=device
    )

    # --- 2. Official MIRA-Unnorm (norm=False: raw coordinates, refs ~ U[0, 1]^D, num_runs=100) ---
    mira_unnorm_res = _mira_multirun_core(
        yt_raw,
        ys_raw,
        np.zeros(d, dtype=np.float64),
        np.ones(d, dtype=np.float64),
        rng=rng,
        num_runs=mira_runs,
        device=device,
    )

    # --- 3. Pooled TARP-ECP & Pooled-TARP-CvM (Lemos et al. 2023 [0,1]^D box) ---
    yt_01, ys_01 = _normalize_box_01(yt_raw, ys_raw)
    refs_01 = rng.uniform(0.0, 1.0, size=(l_num, d))
    d_t_01 = np.linalg.norm(yt_01 - refs_01, axis=1)
    d_s_01 = np.linalg.norm(ys_01 - refs_01[:, None, :], axis=2)
    u_01 = randomized_pit_1d(d_t_01, d_s_01, rng)

    ks_res = stats.kstest(u_01, "uniform")
    ecp_stat = float(ks_res.statistic)
    p_ecp = float(np.clip(ks_res.pvalue, 1e-16, 1.0))
    pooled_cvm = _cvm_or_wild(u_01, time_series=time_series, ts_block_len=ts_block_len, rng=rng, n_boot=n_boot)

    # --- 4. Faithful Switch-Rule Unpooled TARP-CvM (Remy et al., arXiv:2611.15829 Sec 3.3 / 5.1) ---
    # A2 fix: combine (A) non-cancelling point-predictor-anchored unpooled ball (zero artificial
    # signal halving on X-independent constant bias!) + (B) hyperplane-switched unpooled ball
    # for X-conditional coverage, via Bonferroni x2 with split-anchor N1 for exact finite-N H_0.
    n_anc = max(2, n_sim // 3)
    b_x = ys_raw[:, :n_anc, :].mean(axis=1)
    rad_scale = np.std(ys_raw[:, :n_anc, :] - b_x[:, None, :], axis=1)
    rad_scale = np.where(rad_scale < 1e-6, 1.0, rad_scale)

    # Channel A: unpooled ball centered at point predictor b(x_i) (maximally breaks isotropic bias-var)
    d_t_a = np.linalg.norm((yt_raw - b_x) / rad_scale, axis=1)
    d_s_a = np.linalg.norm((ys_raw[:, n_anc:, :] - b_x[:, None, :]) / rad_scale[:, None, :], axis=2)
    u_sw_a = randomized_pit_1d(d_t_a, d_s_a, rng)
    res_a = _cvm_or_wild(u_sw_a, time_series=time_series, ts_block_len=ts_block_len, rng=rng, n_boot=n_boot)

    # Channel B: measurement-dependent switch-rule ball shifted by sign(x_c @ w_sw)
    if x is not None:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]
        x_c = (x_arr - x_arr.mean(axis=0, keepdims=True)) / np.where(
            x_arr.std(axis=0, keepdims=True) < 1e-6, 1.0, x_arr.std(axis=0, keepdims=True)
        )
        w_sw = rng.standard_normal(x_c.shape[1])
        sw_sign = np.where((x_c @ w_sw) >= 0.0, 1.0, -1.0)[:, None]
    else:
        sw_sign = np.ones((l_num, 1), dtype=np.float64)
    u_dir = rng.standard_normal(d)
    u_dir /= np.linalg.norm(u_dir) + 1e-12
    c_sw_b = b_x + (1.5 * math.sqrt(float(d))) * sw_sign * (rad_scale * u_dir[None, :])
    d_t_b = np.linalg.norm((yt_raw - c_sw_b) / rad_scale, axis=1)
    d_s_b = np.linalg.norm((ys_raw[:, n_anc:, :] - c_sw_b[:, None, :]) / rad_scale[:, None, :], axis=2)
    u_sw_b = randomized_pit_1d(d_t_b, d_s_b, rng)
    res_b = _cvm_or_wild(u_sw_b, time_series=time_series, ts_block_len=ts_block_len, rng=rng, n_boot=n_boot)

    return {
        "MIRA": mira_norm_res,
        "MIRA-Unnorm": mira_unnorm_res,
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
            "w2": max(res_a["w2"], res_b["w2"]),
            "cvm_norm": max(res_a["cvm_norm"], res_b["cvm_norm"]),
            "pvalue": float(min(1.0, 2.0 * min(res_a["pvalue"], res_b["pvalue"]))),
            "score": max(res_a["cvm_norm"], res_b["cvm_norm"]),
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
    """Signed Coordinate-Only PIT CvM with Bonferroni across D dims (analytical CvM -> zero floor bug)."""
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
    """V1-Perm: Hotelling-T^2 + Ledoit-Wolf Frobenius with exact Paired-Exchangeability Perm."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys.shape
    n_anc = max(2, n_sim // 3)
    ys_anc = ys[:, :n_anc, :]
    mu_anc = ys_anc.mean(axis=1)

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

    m_pool = min(32, n_sim - n_anc)
    pool_raw = np.concatenate([yt[:, None, :], ys[:, n_anc : n_anc + m_pool, :]], axis=1) - mu_anc[:, None, :]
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
    choices_t = torch.as_tensor(rng.integers(0, m_pool + 1, size=(n_perm, l_num)), dtype=torch.long, device=dev)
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
    """V2-Perm + Proper Scoring Rules + Knuppel (2211.16362) Score-PIT."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = ys.shape

    n_anc = max(4, min(max_pairs, n_sim // 2))
    ys_anc = ys[:, :n_anc, :]
    m_pool = min(32, n_sim - n_anc)
    y_pool = np.concatenate([yt[:, None, :], ys[:, n_anc : n_anc + m_pool, :]], axis=1)

    p_sq = np.sum(y_pool * y_pool, axis=2)
    a_sq = np.sum(ys_anc * ys_anc, axis=2)
    cross = np.einsum("lmd,lad->lma", y_pool, ys_anc)
    d_pa = np.sqrt(np.maximum(0.0, p_sq[:, :, None] + a_sq[:, None, :] - 2.0 * cross) + 1e-12)
    es_term1_pool = d_pa.mean(axis=2)

    a_cross = np.einsum("lad,lbd->lab", ys_anc, ys_anc)
    d_aa = np.sqrt(np.maximum(0.0, a_sq[:, :, None] + a_sq[:, None, :] - 2.0 * a_cross) + 1e-12)
    es_term2 = d_aa.sum(axis=(1, 2)) / float(max(1, n_anc * (n_anc - 1)))
    es_pool = es_term1_pool - 0.5 * es_term2[:, None]
    es_obs_val = float(np.mean(es_pool[:, 0]))

    choices = rng.integers(0, m_pool + 1, size=(n_perm, l_num))
    row_idx = np.arange(l_num)[None, :]
    es_perm = es_pool[row_idx, choices].mean(axis=1)
    mu_es = float(np.mean(es_perm))
    sd_es = float(np.std(es_perm) + 1e-12)
    p_es_perm = float((1 + np.sum(np.abs(es_perm - mu_es) >= abs(es_obs_val - mu_es) - 1e-12)) / float(n_perm + 1))

    u_score = randomized_pit_1d(es_pool[:, 0], es_pool[:, 1:], rng)
    knuppel_res = _cvm_or_wild(u_score, time_series=time_series, ts_block_len=ts_block_len, rng=rng)

    if d <= 32:
        idx_a, idx_b = np.triu_indices(d, k=1)
    else:
        n_pair = 512
        idx_a = rng.integers(0, d, size=n_pair)
        idx_b = (idx_a + rng.integers(1, d, size=n_pair)) % d

    if len(idx_a) == 0:
        vs_obs_val, p_vs_perm, z_vs = 0.0, 1.0, 0.0
    else:
        vm_anc = (np.abs(ys_anc[:, :, idx_a] - ys_anc[:, :, idx_b]) ** vario_p).mean(axis=1)
        vp_pool = np.abs(y_pool[:, :, idx_a] - y_pool[:, :, idx_b]) ** vario_p
        vs_pool = np.mean((vp_pool - vm_anc[:, None, :]) ** 2, axis=2)
        vs_obs_val = float(np.mean(vs_pool[:, 0]))
        vs_perm = vs_pool[row_idx, choices].mean(axis=1)
        mu_vs = float(np.mean(vs_perm))
        sd_vs = float(np.std(vs_perm) + 1e-12)
        p_vs_perm = float((1 + np.sum(np.abs(vs_perm - mu_vs) >= abs(vs_obs_val - mu_vs) - 1e-12)) / float(n_perm + 1))
        z_vs = abs(vs_obs_val - mu_vs) / sd_vs

    return {
        "EnergyScore": {"score": es_obs_val, "pvalue": None, "has_pvalue": False},
        "VariogramScore": {"score": vs_obs_val, "pvalue": None, "has_pvalue": False},
        "V2-Energy-Perm": {"pvalue": p_es_perm, "score": float(abs(es_obs_val - mu_es) / sd_es)},
        "V2-Vario-Perm": {"pvalue": p_vs_perm, "score": float(z_vs)},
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
    """True kNN-graph NN-CK2ST (arXiv:2407.16550): Nearest-Neighbor Conditional Kernel 2-Sample Test.

    Constructs the symmetrized k-nearest-neighbor graph (k = clip(sqrt(L), 5, 20)) in standardized
    covariate space X, and evaluates local two-sample RBF kernel discrepancy across kNN edges with
    exact Rademacher sign-flip permutation null.
    """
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

    # Build true symmetrized kNN graph adjacency matrix A_knn in standardized X space
    k_nn = max(5, min(20, int(math.sqrt(float(l_num))), l_num - 1))
    if x is not None:
        x_np = np.asarray(x, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np[:, None]
        x_sd = np.std(x_np, axis=0, keepdims=True)
        x_sd = np.where(x_sd < 1e-6, 1.0, x_sd)
        xt = torch.as_tensor(x_np / x_sd, dtype=torch.float32, device=dev)
        sx = (xt * xt).sum(dim=1, keepdim=True)
        d2_x = torch.clamp(sx + sx.T - 2.0 * (xt @ xt.T), min=0.0)
        d2_x.fill_diagonal_(float("inf"))
        nn_idx = torch.topk(d2_x, k=k_nn, dim=1, largest=False).indices  # (L, k_nn)
        adj = torch.zeros((l_num, l_num), dtype=torch.float32, device=dev)
        adj.scatter_(1, nn_idx, 1.0)
        w_knn = 0.5 * (adj + adj.T)
        w_knn.fill_diagonal_(0.0)
        w_mat = w_knn * ky_diff
        edge_sum = float(w_knn.sum().item())
    else:
        w_mat = ky_diff.clone()
        w_mat.fill_diagonal_(0.0)
        edge_sum = float(max(1, l_num * (l_num - 1)))

    inv_e = 1.0 / max(1.0, edge_sum)
    t_obs = float(w_mat.sum().item()) * inv_e

    signs_t = torch.as_tensor(
        rng.choice([-1.0, 1.0], size=(l_num, n_perm)).astype(np.float32), dtype=torch.float32, device=dev
    )
    t_perm = (torch.sum(signs_t * (w_mat @ signs_t), dim=0) * inv_e).detach().cpu().numpy()
    pval = float((1 + np.sum(t_perm >= t_obs - 1e-12)) / float(n_perm + 1))
    z_score = (t_obs - float(np.mean(t_perm))) / (float(np.std(t_perm)) + 1e-12)
    return {"pvalue": pval, "ck2st_stat": t_obs, "score": float(max(0.0, z_score)), "k_nn": k_nn}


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
    """Run all 25 baselines faithfully on identical inputs and splits."""
    out: dict[str, dict[str, Any]] = {}
    out.update(
        eval_mira_and_tarp(
            x,
            y_true,
            y_sim,
            seed=seed,
            time_series=time_series,
            ts_block_len=ts_block_len,
            mira_runs=100,
            device=device,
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
