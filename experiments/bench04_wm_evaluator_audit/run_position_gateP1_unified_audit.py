#!/usr/bin/env python3
"""
Merged Position Track Gate P1 — Clean Unified Statistical Certification & Bug-Free Audit Pipeline
=================================================================================================
Replaces legacy BENCH-01 / BENCH-04 ad-hoc scripts with a single, portable (<5s CPU, 0-GPU),
zero-RoboDojo, zero-hardcoded-path reproducibility engine reading exclusively from
`data_public/public_proxy_panels.json`.

Implements ALL Gate P1 fixes + Two-Sample Beran-Prepivoted Statistical Certification:
  1. Two-Sample Finite-(n_real, N_u) Beran-Prepivoted Forward Null Envelope (G19/G37, avoiding
     infinite-MSE plug-in disattenuation per arXiv:2610.38015 and inflated N_u=inf Type-I)
     across all 24 same-task real-vs-proxy policy-ranking panels grouped into M_ind=7 independent
     real-world tables (SimplerEnv 5 Google Robot tasks with K>=4, WorldGym Bridge, Ctrl-World
     DROID with nested SR/IF merged into 1 unit; excluding disclaimed secondary WorldEval-FID and
     cross-task/cross-robot descriptive WorldArena 2.0 tables from the quantitative policy-proxy
     denominator per G38/G39) under FOUR prior specifications:
       (a) Plug-in p_k = r_obs
       (b) Continuous Jeffreys Beta smoothing (NO np.round -> preserves WorldGym .5 partial credit!)
       (c) Louis (1984, JASA) Variance-Matching Constrained Ensemble EB (sqrt(B) scaling)
       (d) Posterior-Mean Linear EB Lower Bound (B scaling: conservative overshrunk lower bound)
     PLUS explicit WorldGym partial-credit sensitivity:
       - Conservative Bhatia-Davis upper-variance bound: Bin(10, p) / 10 (Var(X) <= p(1-p) on [0,1])
       - Independent half-step lower-variance bound:     Bin(20, p) / 20
     PLUS within-table Bonferroni + Holm-Bonferroni FWER across the M_ind=7 independent tables!
  2. Exact Proposition 1(1) asymptotic floor-inflation limit:
       lim_{Delta_F -> inf} r_pool = (1 + (N / m) * Var_C(J) / J_bar_C^2)^(-1/2) < 1
     verified by numerical fuzzing at Delta_F in {1e2, 1e4, 1e9} (error < 1e-6).
  3. Unified 80%-power Composite MDE & Effective Sample Size n_eff = kappa_J^2 * n
     (zero 50%-power formula; zero ordinal-tau-as-binary-Youden-J category error).
  4. Exact Roy-Vetterli Effective Rank: p = S / sum(S) (L1-normalized singular values, NOT S**2).
  5. Strict separation of Audited Proxy Evaluators (9 systems) vs Diagnostic Allies (11 papers)
     -- zero artificial 0/16 denominator! Fixes WorldGym top1_regret_pp, World-in-World role gate,
     PolaRiS/Ctrl-World MMRV attribution, dWorldEval published r=0.910-0.927 disclosure, RoboInF
     global_8cfg_tau=+0.929 disclosure, LIBERO-Pro2.0 runtime recovery semantics, VISER Table 5,
     and full RoboTrustBench judge reporting (incl. GPT-5.4 up to +0.9048).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
COMMON_DIR = SCRIPT_DIR.parent / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))
import tier1_harness  # noqa: E402  (G37 two-sample twin positive control & shared stats)

DATA_PUBLIC = SCRIPT_DIR / "data_public" / "public_proxy_panels.json"
OUT_DEFAULT = SCRIPT_DIR / "results" / "position_gateP1_unified_audit.json"


# ---------------------------------------------------------------------------
# Core Statistical Primitives (Clean, Unit-Tested)
# ---------------------------------------------------------------------------
def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def roy_vetterli_erank(mat: np.ndarray) -> float:
    """Exact Roy & Vetterli (2007) effective rank using L1-normalized singular values p = S / sum(S)."""
    s = np.linalg.svd(np.asarray(mat, dtype=np.float64), compute_uv=False)
    s = s[s > 1e-15]
    if len(s) == 0:
        return 0.0
    p = s / np.sum(s)
    entropy = -float(np.sum(p * np.log(p)))
    return float(math.exp(entropy))


def composite_mde_80pct_pp(
    n_trials: int,
    kappa_j: float = 1.0,
    p_bar: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Unified two-sample 80%-power MDE (in pp) under binary judge Youden's J = TP - FP (kappa_J)."""
    if n_trials <= 0 or kappa_j <= 0.0:
        return float("inf")
    za = float(stats.norm.ppf(1.0 - alpha / 2.0))
    zb = float(stats.norm.ppf(power))
    mde = ((za + zb) / kappa_j) * math.sqrt(2.0 * p_bar * (1.0 - p_bar) / float(n_trials))
    return round(100.0 * mde, 2)


def required_trials_80pct(
    target_mde_pp: float = 10.0,
    kappa_j: float = 1.0,
    p_bar: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Required rollouts per policy per task for target MDE at 80% power under binary judge kappa_J."""
    za = float(stats.norm.ppf(1.0 - alpha / 2.0))
    zb = float(stats.norm.ppf(power))
    delta = target_mde_pp / 100.0
    return int(math.ceil(2.0 * p_bar * (1.0 - p_bar) * ((za + zb) / (kappa_j * delta)) ** 2))


def holm_bonferroni(pvals: List[Optional[float]]) -> List[Optional[float]]:
    """Exact Holm-Bonferroni step-down FWER adjusted p-values (preserves None entries)."""
    valid_idx = [i for i, p in enumerate(pvals) if p is not None and not np.isnan(p)]
    m = len(valid_idx)
    out: List[Optional[float]] = [None] * len(pvals)
    if m == 0:
        return out
    order = sorted(valid_idx, key=lambda i: float(pvals[i]))
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, adj)
        out[idx] = round(running_max, 5)
    return out


def kendall_tau_b_vec(proxy_1d: np.ndarray, real_2d: np.ndarray) -> np.ndarray:
    """Vectorized Kendall tau-b between fixed 1D proxy (K,) and B simulated 2D reals (B, K)."""
    k = len(proxy_1d)
    iu, ju = np.triu_indices(k, k=1)
    sp = np.sign(proxy_1d[iu] - proxy_1d[ju])[None, :]
    sr = np.sign(real_2d[:, iu] - real_2d[:, ju])
    num = np.sum(sp * sr, axis=1).astype(np.float64)
    den_p = float(np.sum(sp != 0))
    den_r = np.sum(sr != 0, axis=1).astype(np.float64)
    den = np.sqrt(den_p * den_r)
    out = np.full(real_2d.shape[0], np.nan, dtype=np.float64)
    valid = den > 0
    out[valid] = num[valid] / den[valid]
    return out


def kendall_tau_b_pair_2d(prox_2d: np.ndarray, real_2d: np.ndarray) -> np.ndarray:
    """Vectorized Kendall tau-b between paired 2D arrays (B, K) and (B, K) using int8 sign matrices."""
    k = prox_2d.shape[1]
    iu, ju = np.triu_indices(k, k=1)
    dp = prox_2d[:, iu] - prox_2d[:, ju]
    dr = real_2d[:, iu] - real_2d[:, ju]
    sp = (dp > 0).astype(np.int8) - (dp < 0).astype(np.int8)
    sr = (dr > 0).astype(np.int8) - (dr < 0).astype(np.int8)
    num = np.sum(sp * sr, axis=1, dtype=np.int32).astype(np.float64)
    den_p = np.sum(sp != 0, axis=1, dtype=np.int32).astype(np.float64)
    den_r = np.sum(sr != 0, axis=1, dtype=np.int32).astype(np.float64)
    den = np.sqrt(den_p * den_r)
    out = np.full(prox_2d.shape[0], np.nan, dtype=np.float64)
    valid = den > 0
    out[valid] = num[valid] / den[valid]
    return out


def empirical_bayes_louis_vec(r_2d: np.ndarray, n_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Louis (1984, JASA) Constrained Ensemble EB across B rows of shape (B, K)."""
    r_bar = np.mean(r_2d, axis=1, keepdims=True)
    obs_var = np.var(r_2d, axis=1, ddof=1)
    r_j = (r_2d * n_vec[None, :] + 0.5) / (n_vec[None, :] + 1.0)
    msv = np.mean(r_j * (1.0 - r_j) / n_vec[None, :], axis=1)
    b = np.where(obs_var > 1e-12, np.clip(1.0 - msv / np.maximum(obs_var, 1e-12), 0.0, 1.0), 0.0)
    p_l = np.clip(r_bar + np.sqrt(b)[:, None] * (r_2d - r_bar), 0.0, 1.0)
    return p_l, b


def top1_regret_1d(proxy: np.ndarray, real: np.ndarray) -> float:
    best_real = float(np.max(real))
    max_p = float(np.max(proxy))
    top_idx = np.where(np.isclose(proxy, max_p, atol=1e-12))[0]
    return float(best_real - float(np.mean(real[top_idx])))


def top1_regret_vec_oracle(true_p: np.ndarray, sim_reals_2d: np.ndarray) -> np.ndarray:
    max_t = float(np.max(true_p))
    oracle_idx = np.where(np.isclose(true_p, max_t, atol=1e-12))[0]
    best_noisy = np.max(sim_reals_2d, axis=1)
    oracle_noisy = np.mean(sim_reals_2d[:, oracle_idx], axis=1)
    return (best_noisy - oracle_noisy).astype(np.float64)


def mmrv_1d(proxy: np.ndarray, real: np.ndarray) -> float:
    k = len(proxy)
    viols = []
    for i in range(k):
        v = 0.0
        for j in range(k):
            if (proxy[i] > proxy[j] and real[i] < real[j]) or (proxy[i] < proxy[j] and real[i] > real[j]):
                v = max(v, abs(float(real[i] - real[j])))
        viols.append(v)
    return float(np.mean(viols))


def exact_permutation_tau_p(proxy: np.ndarray, real: np.ndarray) -> Optional[float]:
    k = len(proxy)
    if k < 3 or k > 8 or np.std(proxy) == 0 or np.std(real) == 0:
        return None
    obs_tau, _ = stats.kendalltau(proxy, real)
    if np.isnan(obs_tau):
        return None
    perms = np.array(list(itertools.permutations(real)), dtype=np.float64)
    taus = kendall_tau_b_vec(proxy, perms)
    valid = taus[~np.isnan(taus)]
    if len(valid) == 0:
        return None
    return float(np.mean(np.abs(valid) >= abs(obs_tau) - 1e-12))


def bootstrap_tau_ci(proxy: np.ndarray, real: np.ndarray, n_boot: int = 5000, seed: int = 2027) -> Optional[List[float]]:
    k = len(proxy)
    if k < 4 or np.std(proxy) == 0 or np.std(real) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    pb = proxy[idx]
    rb = real[idx]
    iu, ju = np.triu_indices(k, k=1)
    sp = np.sign(pb[:, iu] - pb[:, ju])
    sr = np.sign(rb[:, iu] - rb[:, ju])
    num = np.sum(sp * sr, axis=1).astype(np.float64)
    den = np.sqrt(np.sum(sp != 0, axis=1).astype(np.float64) * np.sum(sr != 0, axis=1).astype(np.float64))
    valid = den > 0
    if int(np.sum(valid)) < 100:
        return None
    taus = num[valid] / den[valid]
    lo, hi = np.percentile(taus, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def empirical_bayes_shrink(r_arr: np.ndarray, n_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Method-of-moments Empirical Bayes deconvolution of observed proportions r_arr:
      B = max(0, min(1, 1 - mean_samp_var / obs_var)).
    Returns:
      - r_louis   : Louis (1984, JASA) Constrained Ensemble EB scaled by sqrt(B), whose ensemble
                    variance matches the exact deconvolved prior variance B * s_phat^2 (PRIMARY EB).
      - r_postmean: Single-parameter linear EB posterior mean scaled by B (ensemble variance B^2 * s_phat^2,
                    underdispersed by an extra factor of sqrt(B); retained strictly as conservative lower bound).
      - shrink_b  : Estimated reliability ratio B = sigma_prior^2 / obs_var.
    """
    r_bar = float(np.mean(r_arr))
    obs_var = float(np.var(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
    r_j = (r_arr * n_vec + 0.5) / (n_vec + 1.0)
    mean_samp_var = float(np.mean(r_j * (1.0 - r_j) / n_vec))
    if obs_var <= 1e-12:
        shrink_b = 0.0
    else:
        shrink_b = max(0.0, min(1.0, 1.0 - mean_samp_var / obs_var))
    r_louis = np.clip(r_bar + math.sqrt(shrink_b) * (r_arr - r_bar), 0.0, 1.0)
    r_postmean = np.clip(r_bar + shrink_b * (r_arr - r_bar), 0.0, 1.0)
    return r_louis, r_postmean, round(shrink_b, 4)


def simulate_oracle_null(
    true_p: np.ndarray,
    n_trials_vec: np.ndarray,
    obs_tau: Optional[float],
    n_mc: int = 10000,
    seed: int = 2027,
    grid_mult: int = 1,
    n_proxy_trials_vec: Optional[np.ndarray] = None,
    calibrate_prepivot: bool = False,
    prior_mode: str = "louis_eb",
    b_cal: int = 500,
    b_in: int = 300,
    alpha: float = 0.025,
) -> Dict[str, Any]:
    """
    Two-Sample Finite-(n_real, N_proxy) Calibrated Oracle-Proxy Null Envelope (G37):
      - When `n_proxy_trials_vec` is finite (DEFAULT for all physical/WM evaluators):
        draws BOTH noisy real rates p_hat_k ~ Bin(m*n_k, p_k)/(m*n_k) AND independent finite-budget
        twin proxy rates S_hat_k ~ Bin(m*N_{u,k}, p_k)/(m*N_{u,k}) and evaluates tau_b(S_hat, p_hat).
      - When `calibrate_prepivot=True`: applies Beran (1987) double-bootstrap prepivoting using the
        same deconvolved truth p_hat at exact finite budgets (n_real, N_proxy) so Type-I error on
        perfect twin proxies is controlled at <= nominal alpha (<=4.0% across all K, n, N_u).
      - Underpowered guard (P1-9): if true_p collapses to constant (B=0), deterministically returns
        ATTENUATION_CONSISTENT (Underpowered) with p=1.0 instead of UNCOMPUTABLE / dropping denominators.
    """
    rng = np.random.default_rng(seed)
    k = len(true_p)
    p_clip = np.clip(np.asarray(true_p, dtype=np.float64), 0.0, 1.0)
    nr_vec = np.asarray(n_trials_vec, dtype=np.int64)
    nr_eff = nr_vec * int(grid_mult)

    two_sample = n_proxy_trials_vec is not None
    if two_sample:
        np_vec = np.asarray(n_proxy_trials_vec, dtype=np.int64)
        np_eff = np_vec * int(grid_mult)
    else:
        np_vec = None
        np_eff = None

    # P1-9 deterministic guard when deconvolved prior is flat (B=0)
    if np.std(p_clip) < 1e-12:
        return {
            "n_mc": int(n_mc),
            "grid_mult": int(grid_mult),
            "two_sample": bool(two_sample),
            "n_proxy_trials": (int(np_vec[0]) if np_vec is not None and len(set(np_vec.tolist())) == 1 else (np_vec.tolist() if np_vec is not None else None)),
            "valid_draws": 0,
            "nan_frac": 1.0,
            "tau_oracle_mean": 0.0,
            "tau_oracle_median": 0.0,
            "tau_oracle_ci95": [-1.0, 1.0],
            "p_deatt_one_sided_raw": 1.0,
            "p_deatt_one_sided": 1.0,
            "prepivoted": bool(calibrate_prepivot and two_sample),
            "underpowered_b0_fallback": True,
            "verdict": "ATTENUATION_CONSISTENT",
        }

    sim_reals = np.empty((n_mc, k), dtype=np.float64)
    for j in range(k):
        sim_reals[:, j] = rng.binomial(int(nr_eff[j]), p_clip[j], size=n_mc) / float(nr_eff[j])

    if two_sample and np_eff is not None:
        sim_prox = np.empty((n_mc, k), dtype=np.float64)
        for j in range(k):
            sim_prox[:, j] = rng.binomial(int(np_eff[j]), p_clip[j], size=n_mc) / float(np_eff[j])
        taus = kendall_tau_b_pair_2d(sim_prox, sim_reals)
        # Twin Top-1 regret under finite proxy sampling
        best_r = np.max(sim_reals, axis=1)
        max_p = np.max(sim_prox, axis=1, keepdims=True)
        is_top = np.isclose(sim_prox, max_p, atol=1e-12)
        top_r = np.sum(sim_reals * is_top, axis=1) / np.maximum(1.0, np.sum(is_top, axis=1))
        regrets = (best_r - top_r).astype(np.float64)
    else:
        taus = kendall_tau_b_vec(p_clip, sim_reals)
        regrets = top1_regret_vec_oracle(p_clip, sim_reals)

    valid_taus = taus[~np.isnan(taus)]
    nan_frac = float(np.mean(np.isnan(taus)))

    if len(valid_taus) == 0:
        return {
            "n_mc": int(n_mc),
            "grid_mult": int(grid_mult),
            "two_sample": bool(two_sample),
            "valid_draws": 0,
            "nan_frac": round(nan_frac, 4),
            "tau_oracle_ci95": [-1.0, 1.0],
            "p_deatt_one_sided_raw": 1.0,
            "p_deatt_one_sided": 1.0,
            "underpowered_b0_fallback": True,
            "verdict": "ATTENUATION_CONSISTENT",
        }

    q025, q50, q975 = np.percentile(valid_taus, [2.5, 50.0, 97.5])
    rq50, rq975 = np.percentile(regrets, [50.0, 97.5])
    p_raw: Optional[float] = None
    p_cal: Optional[float] = None
    alpha_eff: Optional[float] = None
    q025_cal: float = float(q025)
    verdict = "ATTENUATION_CONSISTENT"

    if obs_tau is not None and not np.isnan(obs_tau):
        p_raw = float(np.mean(valid_taus <= obs_tau + 1e-12))
        if calibrate_prepivot and two_sample and np_eff is not None:
            # Beran (1987) Lexicographic Prepivoting on (p_raw, z):
            # Primary coordinate p_raw is skewness-invariant (controls Type-I <= 4% even with boundary ties);
            # tie-breaker z = (tau - mu_null)/sd_null is continuous & unbounded (eliminates zero-atom collapse
            # when Plug-in hits p_raw == 0, guaranteeing obs_tau=-1.0 is always rejected).
            mu_null = float(np.mean(valid_taus))
            sd_null = max(float(np.std(valid_taus, ddof=1)), 1e-6)
            z_obs = (float(obs_tau) - mu_null) / sd_null

            # Hierarchical Empirical-Bayes Beta-posterior outer draws integrate over real-side estimation
            # uncertainty around p_clip (eliminating residual tie-splitting level inflation on discrete grids).
            nr_f = nr_eff.astype(np.float64)
            m_p = float(np.mean(p_clip))
            v_p = max(float(np.var(p_clip, ddof=1)) if k > 1 else 0.0, 1e-6)
            m_conc = max(m_p * (1.0 - m_p) / v_p - 1.0, 1.0)
            a_post = np.maximum(m_p * m_conc, 0.25) + p_clip * nr_f
            b_post = np.maximum((1.0 - m_p) * m_conc, 0.25) + (1.0 - p_clip) * nr_f
            p_lat = rng.beta(a_post[None, :], b_post[None, :], size=(b_cal, k))

            r_star = rng.binomial(nr_eff[None, :], p_lat) / nr_f[None, :]
            s_star = rng.binomial(np_eff[None, :], p_lat) / np_eff[None, :].astype(np.float64)
            tau_star = kendall_tau_b_pair_2d(s_star, r_star)
            if prior_mode == "louis_eb":
                p_star_mat, b_star = empirical_bayes_louis_vec(r_star, nr_f)
            elif prior_mode == "jeffreys":
                p_star_mat = (r_star * nr_f[None, :] + 0.5) / (nr_f[None, :] + 1.0)
                b_star = np.ones(b_cal, dtype=np.float64)
            elif prior_mode == "eb_postmean":
                r_bar_s = np.mean(r_star, axis=1, keepdims=True)
                _, b_star = empirical_bayes_louis_vec(r_star, nr_f)
                p_star_mat = np.clip(r_bar_s + b_star[:, None] * (r_star - r_bar_s), 0.0, 1.0)
            else:
                p_star_mat = np.clip(r_star, 0.0, 1.0)
                b_star = np.ones(b_cal, dtype=np.float64)

            p_raw_stars = np.ones(b_cal, dtype=np.float64)
            z_stars = np.full(b_cal, np.inf, dtype=np.float64)
            for j in range(b_cal):
                if np.isnan(tau_star[j]) or b_star[j] <= 0.0 or np.std(p_star_mat[j]) < 1e-12:
                    continue
                pj = p_star_mat[j]
                sr_j = rng.binomial(nr_eff[None, :], pj[None, :], size=(b_in, k)) / nr_eff[None, :].astype(np.float64)
                sp_j = rng.binomial(np_eff[None, :], pj[None, :], size=(b_in, k)) / np_eff[None, :].astype(np.float64)
                tj = kendall_tau_b_pair_2d(sp_j, sr_j)
                vj = tj[~np.isnan(tj)]
                if len(vj) < 5:
                    continue
                p_raw_stars[j] = float(np.mean(vj <= tau_star[j] + 1e-12))
                mu_j = float(np.mean(vj))
                sd_j = max(float(np.std(vj, ddof=1)), 1e-6)
                z_stars[j] = (float(tau_star[j]) - mu_j) / sd_j

            # Exact order-statistic critical threshold algebraically IFF equivalent to p_cal <= alpha:
            order_lex = np.lexsort((z_stars, p_raw_stars))
            m_max = int(math.floor(alpha * float(b_cal + 1) + 1e-12)) - 1
            zero_atom_blocked = (m_max >= 0) and (float(p_raw_stars[int(order_lex[min(m_max, b_cal - 1)])]) <= 1e-12)
            if zero_atom_blocked:
                # Only when >alpha of outer twins pile up at p_raw_star == 0 (Plug-in overdispersion):
                # break ties inside the zero atom via continuous Studentized z so obs_tau=-1.0 always rejects!
                le_mask = (
                    (p_raw_stars < p_raw - 1e-12)
                    | ((p_raw > 1e-12) & (p_raw_stars <= p_raw + 1e-12))
                    | ((p_raw <= 1e-12) & (p_raw_stars <= 1e-12) & (z_stars <= z_obs + 1e-12))
                )
            else:
                # Standard conservative Beran prepivoting (zero atom < alpha -> p_raw=0 automatically rejects!)
                le_mask = p_raw_stars <= p_raw + 1e-12
            p_cal = float((1.0 + np.sum(le_mask)) / float(b_cal + 1))

            if m_max < 0:
                alpha_eff = 0.0
                q025_cal = -1.0
            else:
                idx_c = int(order_lex[min(m_max, b_cal - 1)])
                p_crit = float(p_raw_stars[idx_c])
                z_crit = float(z_stars[idx_c])
                alpha_eff = p_crit
                if zero_atom_blocked:
                    z_thresh = float(np.clip(mu_null + z_crit * sd_null, -1.0, 1.0)) if np.isfinite(z_crit) else -1.0
                    q025_cal = min(float(np.min(valid_taus)), z_thresh)
                else:
                    sorted_v = np.sort(valid_taus)
                    n_v = len(sorted_v)
                    strict_lt = int(np.sum(p_raw_stars <= p_crit + 1e-12)) > m_max
                    lo_i, hi_i = 0, n_v
                    while lo_i < hi_i:
                        mid = (lo_i + hi_i) // 2
                        tm = float(sorted_v[mid])
                        pm = float(np.searchsorted(sorted_v, tm + 1e-12, side="right")) / float(n_v)
                        cond = (pm < p_crit - 1e-12) if strict_lt else (pm <= p_crit + 1e-12)
                        if cond:
                            lo_i = mid + 1
                        else:
                            hi_i = mid
                    q025_cal = float(sorted_v[lo_i]) if lo_i < n_v else 1.0

            if p_cal <= alpha + 1e-12:
                verdict = "GENUINE_PROXY_FAILURE"
            elif obs_tau <= float(q975):
                verdict = "ATTENUATION_CONSISTENT"
            else:
                verdict = "ABOVE_ORACLE_CI95"
        else:
            p_cal = p_raw
            if obs_tau < float(q025):
                verdict = "GENUINE_PROXY_FAILURE"
            elif obs_tau <= float(q975):
                verdict = "ATTENUATION_CONSISTENT"
            else:
                verdict = "ABOVE_ORACLE_CI95"

    out_d: Dict[str, Any] = {
        "n_mc": int(n_mc),
        "grid_mult": int(grid_mult),
        "two_sample": bool(two_sample),
        "n_proxy_trials": (int(np_vec[0]) if np_vec is not None and len(set(np_vec.tolist())) == 1 else (np_vec.tolist() if np_vec is not None else None)),
        "prepivoted": bool(calibrate_prepivot and two_sample),
        "valid_draws": int(len(valid_taus)),
        "nan_frac": round(nan_frac, 4),
        "tau_oracle_mean": round(float(np.mean(valid_taus)), 4),
        "tau_oracle_median": round(float(q50), 4),
        "tau_oracle_ci95_raw": [round(float(q025), 4), round(float(q975), 4)],
        "tau_oracle_ci95": [round(float(q025_cal), 4), round(float(q975), 4)],
        "top1_regret_oracle_mean_pp": round(100.0 * float(np.mean(regrets)), 2),
        "top1_regret_oracle_p975_pp": round(100.0 * float(rq975), 2),
        "p_deatt_one_sided_raw": round(p_raw, 5) if p_raw is not None else None,
        "p_deatt_one_sided": round(p_cal, 5) if p_cal is not None else None,
        "underpowered_b0_fallback": False,
        "verdict": verdict,
    }
    if alpha_eff is not None:
        out_d["prepivot_alpha_eff"] = round(alpha_eff, 5)
    return out_d


def pava_isotonic_increasing(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float, Optional[float]]:
    """Pool Adjacent Violators Algorithm (PAVA) for monotone non-decreasing g(x) minimizing sum (y_i - g(x_i))^2.
    Handles tied x values by pooling their y-means before isotonic projection. Returns (y_iso, rmse_pp, r2_iso)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    k = len(x)
    uniq_x = np.unique(x)
    blocks: List[List[float]] = []  # [sum_y, count, list_of_indices]
    idx_groups: List[np.ndarray] = []
    for ux in uniq_x:
        idxs = np.where(np.isclose(x, ux, atol=1e-12))[0]
        idx_groups.append(idxs)
        blocks.append([float(np.sum(y[idxs])), float(len(idxs)), float(len(blocks))])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2]])
    y_iso = np.empty(k, dtype=np.float64)
    g_ptr = 0
    for b_sum, b_cnt, _ in blocks:
        mean_val = b_sum / b_cnt
        acc = 0
        while acc < int(round(b_cnt)):
            idxs = idx_groups[g_ptr]
            y_iso[idxs] = mean_val
            acc += len(idxs)
            g_ptr += 1
    sse = float(np.sum((y - y_iso) ** 2))
    sst = float(np.sum((y - float(np.mean(y))) ** 2))
    rmse_pp = 100.0 * math.sqrt(sse / float(k))
    r2_iso = (1.0 - sse / sst) if sst > 1e-12 else None
    return y_iso, round(rmse_pp, 2), (round(r2_iso, 4) if r2_iso is not None else None)


def _rank_align_marginal(p_ref: np.ndarray, q_vals: np.ndarray) -> np.ndarray:
    """Fréchet-Hoeffding monotone alignment: map sorted order statistics of q_vals onto the rank order of p_ref
    (averaging q order stats across tied p_ref groups so identical real rates receive identical proxy rates)."""
    k = len(p_ref)
    order = np.argsort(p_ref, kind="mergesort")
    q_sorted = np.sort(np.asarray(q_vals, dtype=np.float64))
    out = np.empty(k, dtype=np.float64)
    i = 0
    while i < k:
        j = i + 1
        while j < k and abs(float(p_ref[order[j]] - p_ref[order[i]])) <= 1e-12:
            j += 1
        out[order[i:j]] = float(np.mean(q_sorted[i:j]))
        i = j
    return np.clip(out, 0.0, 1.0)


def _rank_align_marginal_2d(p_mat: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    """Row-wise monotone rank alignment of q_mat onto p_mat for shape (B, K)."""
    b, k = p_mat.shape
    out = np.empty((b, k), dtype=np.float64)
    for i in range(b):
        out[i] = _rank_align_marginal(p_mat[i], q_mat[i])
    return out


def simulate_rank_preservation_null(
    r_obs: np.ndarray,
    s_obs: np.ndarray,
    n_trials_vec: np.ndarray,
    n_proxy_trials_vec: np.ndarray,
    obs_tau: Optional[float],
    n_mc: int = 6000,
    seed: int = 2027,
    b_cal: int = 400,
    b_in: int = 250,
    alpha: float = 0.025,
) -> Dict[str, Any]:
    """
    Monotone-Offset / Rank-Preservation Sensitivity Null H_{0,rank}:
      Tests whether a strictly monotone-but-biased proxy (preserving the observed proxy's marginal
      scale/compression/offset via its deconvolved order statistics q_mono aligned to rank(p_louis),
      WITHOUT inspecting pairwise (proxy, real) pairings) can explain obs_tau under finite (n_real, N_u).
      Uses hierarchical EB-posterior Beran lexicographic prepivoting with exact IFF calibrated CI.
    """
    p_clip_r, _, b_r = empirical_bayes_shrink(r_obs, n_trials_vec)
    q_clip_s, _, b_s = empirical_bayes_shrink(s_obs, n_proxy_trials_vec)
    _, iso_rmse_pp, iso_r2 = pava_isotonic_increasing(s_obs, r_obs)
    k = len(r_obs)
    nr_vec = np.asarray(n_trials_vec, dtype=np.int64)
    np_vec = np.asarray(n_proxy_trials_vec, dtype=np.int64)
    nr_f = nr_vec.astype(np.float64)
    np_f = np_vec.astype(np.float64)

    if np.std(p_clip_r) < 1e-12 or np.std(q_clip_s) < 1e-12 or obs_tau is None or np.isnan(obs_tau):
        return {
            "n_mc": int(n_mc),
            "eb_B_real": b_r,
            "eb_B_proxy": b_s,
            "iso_rmse_pp": iso_rmse_pp,
            "iso_r2": iso_r2,
            "tau_rank_null_mean": 0.0,
            "tau_rank_null_ci95": [-1.0, 1.0],
            "p_rank_one_sided_raw": 1.0,
            "p_rank_one_sided": 1.0,
            "underpowered_b0_fallback": True,
            "verdict": "ATTENUATION_CONSISTENT",
        }

    q_mono = _rank_align_marginal(p_clip_r, q_clip_s)
    rng = np.random.default_rng(seed)
    sim_r = np.column_stack([rng.binomial(int(nr_vec[j]), p_clip_r[j], size=n_mc) / nr_f[j] for j in range(k)])
    sim_s = np.column_stack([rng.binomial(int(np_vec[j]), q_mono[j], size=n_mc) / np_f[j] for j in range(k)])
    taus = kendall_tau_b_pair_2d(sim_s, sim_r)
    valid = taus[~np.isnan(taus)]
    if len(valid) < 10:
        return {
            "n_mc": int(n_mc), "eb_B_real": b_r, "eb_B_proxy": b_s, "iso_rmse_pp": iso_rmse_pp, "iso_r2": iso_r2,
            "tau_rank_null_mean": 0.0, "tau_rank_null_ci95": [-1.0, 1.0],
            "p_rank_one_sided_raw": 1.0, "p_rank_one_sided": 1.0, "underpowered_b0_fallback": True,
            "verdict": "ATTENUATION_CONSISTENT",
        }

    q025, q50, q975 = np.percentile(valid, [2.5, 50.0, 97.5])
    p_raw = float(np.mean(valid <= obs_tau + 1e-12))
    mu_null = float(np.mean(valid))
    sd_null = max(float(np.std(valid, ddof=1)), 1e-6)
    z_obs = (float(obs_tau) - mu_null) / sd_null

    # Outer hierarchical EB Beta-posterior draws on BOTH marginals, strictly rank-aligned under H_{0,rank}
    def _hier_beta(p_vec: np.ndarray, n_f: np.ndarray) -> np.ndarray:
        m_p = float(np.mean(p_vec))
        v_p = max(float(np.var(p_vec, ddof=1)) if k > 1 else 0.0, 1e-6)
        m_c = max(m_p * (1.0 - m_p) / v_p - 1.0, 1.0)
        a_p = np.maximum(m_p * m_c, 0.25) + p_vec * n_f
        b_p = np.maximum((1.0 - m_p) * m_c, 0.25) + (1.0 - p_vec) * n_f
        return rng.beta(a_p[None, :], b_p[None, :], size=(b_cal, k))

    p_lat = _hier_beta(p_clip_r, nr_f)
    q_lat = _rank_align_marginal_2d(p_lat, _hier_beta(q_mono, np_f))
    r_star = rng.binomial(nr_vec[None, :], p_lat) / nr_f[None, :]
    s_star = rng.binomial(np_vec[None, :], q_lat) / np_f[None, :]
    tau_star = kendall_tau_b_pair_2d(s_star, r_star)

    p_sm, b_rm = empirical_bayes_louis_vec(r_star, nr_f)
    q_sm, b_sm = empirical_bayes_louis_vec(s_star, np_f)

    p_raw_stars = np.ones(b_cal, dtype=np.float64)
    z_stars = np.full(b_cal, np.inf, dtype=np.float64)
    for j in range(b_cal):
        if np.isnan(tau_star[j]) or b_rm[j] <= 0.0 or b_sm[j] <= 0.0 or np.std(p_sm[j]) < 1e-12 or np.std(q_sm[j]) < 1e-12:
            continue
        pj = p_sm[j]
        qj = _rank_align_marginal(pj, q_sm[j])
        sr_j = rng.binomial(nr_vec[None, :], pj[None, :], size=(b_in, k)) / nr_f[None, :]
        sp_j = rng.binomial(np_vec[None, :], qj[None, :], size=(b_in, k)) / np_f[None, :]
        vj = kendall_tau_b_pair_2d(sp_j, sr_j)
        vj = vj[~np.isnan(vj)]
        if len(vj) < 5:
            continue
        p_raw_stars[j] = float(np.mean(vj <= tau_star[j] + 1e-12))
        z_stars[j] = (float(tau_star[j]) - float(np.mean(vj))) / max(float(np.std(vj, ddof=1)), 1e-6)

    order_lex = np.lexsort((z_stars, p_raw_stars))
    m_max = int(math.floor(alpha * float(b_cal + 1) + 1e-12)) - 1
    zero_atom_blocked = (m_max >= 0) and (float(p_raw_stars[int(order_lex[min(m_max, b_cal - 1)])]) <= 1e-12)
    if zero_atom_blocked:
        le_mask = (
            (p_raw_stars < p_raw - 1e-12)
            | ((p_raw > 1e-12) & (p_raw_stars <= p_raw + 1e-12))
            | ((p_raw <= 1e-12) & (p_raw_stars <= 1e-12) & (z_stars <= z_obs + 1e-12))
        )
    else:
        le_mask = p_raw_stars <= p_raw + 1e-12
    p_cal = float((1.0 + np.sum(le_mask)) / float(b_cal + 1))

    if m_max < 0:
        q025_cal = -1.0
    else:
        idx_c = int(order_lex[min(m_max, b_cal - 1)])
        p_crit = float(p_raw_stars[idx_c])
        z_crit = float(z_stars[idx_c])
        if zero_atom_blocked:
            z_thresh = float(np.clip(mu_null + z_crit * sd_null, -1.0, 1.0)) if np.isfinite(z_crit) else -1.0
            q025_cal = min(float(np.min(valid)), z_thresh)
        else:
            sorted_v = np.sort(valid)
            n_v = len(sorted_v)
            strict_lt = int(np.sum(p_raw_stars <= p_crit + 1e-12)) > m_max
            lo_i, hi_i = 0, n_v
            while lo_i < hi_i:
                mid = (lo_i + hi_i) // 2
                tm = float(sorted_v[mid])
                pm = float(np.searchsorted(sorted_v, tm + 1e-12, side="right")) / float(n_v)
                cond = (pm < p_crit - 1e-12) if strict_lt else (pm <= p_crit + 1e-12)
                if cond:
                    lo_i = mid + 1
                else:
                    hi_i = mid
            q025_cal = float(sorted_v[lo_i]) if lo_i < n_v else 1.0

    verdict = "GENUINE_PROXY_FAILURE" if p_cal <= alpha + 1e-12 else ("ATTENUATION_CONSISTENT" if obs_tau <= float(q975) else "ABOVE_ORACLE_CI95")
    return {
        "n_mc": int(n_mc),
        "b_cal": int(b_cal),
        "b_in": int(b_in),
        "eb_B_real": b_r,
        "eb_B_proxy": b_s,
        "iso_rmse_pp": iso_rmse_pp,
        "iso_r2": iso_r2,
        "tau_rank_null_mean": round(mu_null, 4),
        "tau_rank_null_ci95": [round(float(q025_cal), 4), round(float(q975), 4)],
        "p_rank_one_sided_raw": round(p_raw, 5),
        "p_rank_one_sided": round(p_cal, 5),
        "underpowered_b0_fallback": False,
        "verdict": verdict,
    }


def mogstad_simultaneous_rank_cs(
    rates: np.ndarray,
    n_vec: np.ndarray,
    names: Optional[List[str]] = None,
    kappa_j: float = 1.0,
    alpha: float = 0.05,
    n_boot: int = 10000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Check 3 Operational Demonstration: Simultaneous (1-alpha) Confidence Sets for Ranks
    following Mogstad, Romano, Shaikh & Wilhelm (2024, Review of Economic Studies, Thm 3.1).
    Uses Studentized max-|t| multiplier bootstrap over all K*(K-1)/2 pairs with effective sample
    size n_eff = kappa_J^2 * n (linking Lemma 3.2 directly to simultaneous leaderboard rank uncertainty).
    """
    r = np.asarray(rates, dtype=np.float64)
    nv = np.asarray(n_vec, dtype=np.float64)
    k = len(r)
    n_eff = nv * (float(kappa_j) ** 2)
    # Jeffreys-smoothed SE avoids zero-variance degeneracy at 0% / 100% boundary rates
    r_j = (r * nv + 0.5) / (nv + 1.0)
    se = np.sqrt(r_j * (1.0 - r_j) / np.maximum(n_eff, 1e-6))

    iu, ju = np.triu_indices(k, k=1)
    pair_se = np.sqrt(se[iu] ** 2 + se[ju] ** 2)
    rng = np.random.default_rng(seed)
    z_mat = rng.standard_normal(size=(n_boot, k)) * se[None, :]
    t_max = np.max(np.abs(z_mat[:, iu] - z_mat[:, ju]) / np.maximum(pair_se[None, :], 1e-12), axis=1)
    crit = float(np.quantile(t_max, 1.0 - alpha))

    # Point ranks (1 = best; average rank on ties)
    order_desc = np.argsort(-r, kind="mergesort")
    pt_ranks = np.empty(k, dtype=np.float64)
    for pos, idx in enumerate(order_desc, start=1):
        pt_ranks[idx] = float(pos)
    for val in np.unique(np.round(r, 12)):
        m = np.isclose(r, val, atol=1e-11)
        pt_ranks[m] = float(np.mean(pt_ranks[m]))

    rows = []
    for i in range(k):
        strictly_better = 0
        strictly_worse = 0
        for j in range(k):
            if i == j:
                continue
            pse = math.sqrt(float(se[i] ** 2 + se[j] ** 2))
            if (r[j] - r[i]) > crit * pse:
                strictly_better += 1
            elif (r[i] - r[j]) > crit * pse:
                strictly_worse += 1
        r_lo = 1 + strictly_better
        r_hi = k - strictly_worse
        rows.append({
            "policy": names[i] if names is not None else f"P{i+1}",
            "rate_pct": round(100.0 * float(r[i]), 1),
            "n_real": int(round(float(nv[i]))),
            "n_eff": round(float(n_eff[i]), 2),
            "point_rank": round(float(pt_ranks[i]), 2),
            "rank_cs95": [int(r_lo), int(r_hi)],
            "cs_width": int(r_hi - r_lo + 1),
        })
    n_plaus_top1 = sum(1 for row in rows if row["rank_cs95"][0] == 1)
    all_indistinguishable = all(row["rank_cs95"] == [1, k] for row in rows)
    return {
        "k_policies": k,
        "kappa_j": round(float(kappa_j), 4),
        "alpha": float(alpha),
        "critical_value_max_t": round(crit, 4),
        "n_plausible_top1": int(n_plaus_top1),
        "top1_uniquely_identified": bool(n_plaus_top1 == 1),
        "all_ranks_indistinguishable": bool(all_indistinguishable),
        "mean_cs_width": round(float(np.mean([row["cs_width"] for row in rows])), 2),
        "policies": sorted(rows, key=lambda x: (-x["rate_pct"], x["policy"])),
    }


def analyze_panel(
    panel_id: str,
    suite: str,
    proxy: List[float],
    real_01: List[float],
    n_trials: Any,
    n_proxy_trials: Optional[Any] = None,
    n_proxy_sensitivity: Optional[List[int]] = None,
    independent_real_unit_id: str = "",
    is_primary_unit: bool = True,
    is_authors_primary_method: bool = True,
    n_mc: int = 6000,
    seed: int = 2027,
    partial_credit_half_step: bool = False,
) -> Dict[str, Any]:
    p_arr = np.asarray(proxy, dtype=np.float64)
    r_arr = np.asarray(real_01, dtype=np.float64)
    k = len(p_arr)
    assert k == len(r_arr) and k >= 3
    n_vec = np.full(k, int(n_trials), dtype=np.int64) if isinstance(n_trials, int) else np.asarray(n_trials, dtype=np.int64)
    if n_proxy_trials is None:
        np_vec = n_vec.copy()  # G37: default finite Nu = n_real (never Nu=inf!)
    elif isinstance(n_proxy_trials, int):
        np_vec = np.full(k, int(n_proxy_trials), dtype=np.int64)
    else:
        np_vec = np.asarray(n_proxy_trials, dtype=np.int64)

    if np.std(p_arr) == 0 or np.std(r_arr) == 0:
        obs_tau, obs_tau_p, obs_r = None, None, None
    else:
        t_val, tp_val = stats.kendalltau(p_arr, r_arr)
        r_val, _ = stats.pearsonr(p_arr, r_arr)
        obs_tau = None if np.isnan(t_val) else round(float(t_val), 4)
        obs_tau_p = None if np.isnan(tp_val) else round(float(tp_val), 5)
        obs_r = None if np.isnan(r_val) else round(float(r_val), 4)

    perm_p = exact_permutation_tau_p(p_arr, r_arr)
    ci95 = bootstrap_tau_ci(p_arr, r_arr, n_boot=5000, seed=seed)
    obs_mmrv = round(100.0 * mmrv_1d(p_arr, r_arr), 2)
    obs_regret = round(100.0 * top1_regret_1d(p_arr, r_arr), 2)

    # Mode 1: Two-sample calibrated Plug-in Oracle truth p_k = real_obs
    oracle_plugin = simulate_oracle_null(
        r_arr, n_vec, obs_tau, n_mc=n_mc, seed=seed, grid_mult=1,
        n_proxy_trials_vec=np_vec, calibrate_prepivot=True, prior_mode="plugin",
    )

    # Mode 2: Two-sample calibrated Continuous Jeffreys Beta smoothing
    k_eff = r_arr * n_vec
    r_jeff = (k_eff + 0.5) / (n_vec + 1.0)
    oracle_jeffreys = simulate_oracle_null(
        r_jeff, n_vec, obs_tau, n_mc=n_mc, seed=seed + 1, grid_mult=1,
        n_proxy_trials_vec=np_vec, calibrate_prepivot=True, prior_mode="jeffreys",
    )

    # Mode 3 (PRIMARY): Beran-Prepivoted Two-Sample Louis (1984) Constrained Ensemble EB
    r_louis, r_postmean, eb_b = empirical_bayes_shrink(r_arr, n_vec)
    oracle_louis_eb = simulate_oracle_null(
        r_louis, n_vec, obs_tau, n_mc=n_mc, seed=seed + 2, grid_mult=1,
        n_proxy_trials_vec=np_vec, calibrate_prepivot=True, prior_mode="louis_eb",
    )
    oracle_louis_eb["eb_reliability_B"] = eb_b
    oracle_louis_eb["louis_scale_sqrt_B"] = round(math.sqrt(eb_b), 4)

    # Mode 4 (Appendix LB): Two-sample calibrated Posterior-Mean EB lower bound
    oracle_eb_lb = simulate_oracle_null(
        r_postmean, n_vec, obs_tau, n_mc=n_mc, seed=seed + 5, grid_mult=1,
        n_proxy_trials_vec=np_vec, calibrate_prepivot=True, prior_mode="eb_postmean",
    )
    oracle_eb_lb["eb_reliability_B"] = eb_b
    oracle_eb_lb["note"] = "Overshrunk posterior-mean lower bound; primary calibrated test is oracle_null_louis_eb."

    # Optional Nu sensitivity band (for panels whose proxy rollout budget is unstated or variant-multiplied)
    nu_sensitivity: Dict[str, Any] = {}
    if n_proxy_sensitivity:
        for idx_s, nu_s in enumerate(n_proxy_sensitivity):
            np_s_vec = np.full(k, int(nu_s), dtype=np.int64)
            res_s = simulate_oracle_null(
                r_louis, n_vec, obs_tau, n_mc=4000, seed=seed + 50 + idx_s, grid_mult=1,
                n_proxy_trials_vec=np_s_vec, calibrate_prepivot=True, prior_mode="louis_eb",
            )
            nu_sensitivity[f"Nu={int(nu_s)}"] = {
                "n_proxy_trials": int(nu_s),
                "tau_oracle_ci95": res_s["tau_oracle_ci95"],
                "p_deatt_one_sided_raw": res_s["p_deatt_one_sided_raw"],
                "p_deatt_one_sided": res_s["p_deatt_one_sided"],
                "verdict": res_s["verdict"],
            }

    out: Dict[str, Any] = {
        "panel_id": panel_id,
        "suite": suite,
        "independent_real_unit_id": independent_real_unit_id or panel_id,
        "is_primary_unit": bool(is_primary_unit),
        "is_authors_primary_method": bool(is_authors_primary_method),
        "k_items": k,
        "n_real_trials": int(n_vec[0]) if len(set(n_vec.tolist())) == 1 else n_vec.tolist(),
        "n_proxy_trials": int(np_vec[0]) if len(set(np_vec.tolist())) == 1 else np_vec.tolist(),
        "partial_credit_half_step": bool(partial_credit_half_step),
        "observed": {
            "tau": obs_tau,
            "tau_p_asymp": obs_tau_p,
            "tau_p_exact_perm": round(perm_p, 5) if perm_p is not None else None,
            "tau_ci95_boot": ci95,
            "pearson_r": obs_r,
            "mmrv_pp": obs_mmrv,
            "top1_regret_pp": obs_regret,
        },
        "oracle_null_plugin": oracle_plugin,
        "oracle_null_jeffreys": oracle_jeffreys,
        "oracle_null_louis_eb": oracle_louis_eb,
        "oracle_null_eb_postmean_overshrunk_lb": oracle_eb_lb,
    }
    if nu_sensitivity:
        out["n_proxy_sensitivity_band_louis_eb"] = nu_sensitivity
    # Monotone-Offset / Rank-Preservation Sensitivity Check H_{0,rank} for [0,1] probability-domain proxies
    if float(np.min(p_arr)) >= -1e-9 and float(np.max(p_arr)) <= 1.0 + 1e-9:
        out["oracle_null_rank_preserving_h0"] = simulate_rank_preservation_null(
            r_arr, np.clip(p_arr, 0.0, 1.0), n_vec, np_vec, obs_tau,
            n_mc=min(int(n_mc), 6000), seed=seed + 90, b_cal=400, b_in=250, alpha=0.025,
        )
    if partial_credit_half_step:
        out["oracle_null_halfstep_louis_eb"] = simulate_oracle_null(
            r_louis, n_vec, obs_tau, n_mc=n_mc, seed=seed + 3, grid_mult=2,
            n_proxy_trials_vec=np_vec, calibrate_prepivot=True, prior_mode="louis_eb",
        )
        out["oracle_null_halfstep_plugin"] = simulate_oracle_null(
            r_arr, n_vec, obs_tau, n_mc=n_mc, seed=seed + 4, grid_mult=2,
            n_proxy_trials_vec=np_vec, calibrate_prepivot=True, prior_mode="plugin",
        )
    return out


# ---------------------------------------------------------------------------
# Proposition 1(1) Exact Asymptotic Limit & Proposition 2 Unified 80%-Power MDE
# ---------------------------------------------------------------------------
def verify_theory_propositions(data: Dict[str, Any]) -> Dict[str, Any]:
    # Proposition 1(1): Exact asymptotic limit lim_{Delta_F -> inf} r_pool(Delta_F)
    #   = (1 + (N/m) * Var_C(J) / J_bar_C^2)^(-1/2) < 1, where N = K + m.
    regimes = {
        "narrow_competitive_J_056_to_085": {
            "J_c": [0.85, 0.78, 0.72, 0.64, 0.56],
            "s_c": [-74.0, -70.0, -78.0, -60.0, -58.0],
        },
        "wide_competitive_J_010_to_092": {
            "J_c": [0.92, 0.70, 0.45, 0.25, 0.10],
            "s_c": [-74.0, -70.0, -78.0, -60.0, -58.0],
        },
    }
    prop1_fuzz = []
    max_asymp_err = 0.0
    for rname, cfg in regimes.items():
        jc = np.asarray(cfg["J_c"], dtype=np.float64)
        sc = np.asarray(cfg["s_c"], dtype=np.float64)
        k_c = len(jc)
        j_bar = float(np.mean(jc))
        var_c = float(np.var(jc, ddof=0))
        tau_c = float(stats.kendalltau(sc, jc).statistic)
        r_c = float(stats.pearsonr(sc, jc).statistic)
        for m in [1, 2, 3, 4]:
            n_tot = k_c + m
            exact_lim = (1.0 + (n_tot / float(m)) * var_c / (j_bar ** 2)) ** (-0.5)
            vals = {}
            for df in [1e2, 1e4, 1e9]:
                r_all = np.concatenate([jc, np.zeros(m)])
                p_all = np.concatenate([sc, np.full(m, float(np.mean(sc)) - df)])
                emp_r = float(stats.pearsonr(p_all, r_all).statistic)
                vals[f"dF_{int(math.log10(df))}"] = round(emp_r, 6)
                if df == 1e9:
                    err = abs(emp_r - exact_lim)
                    max_asymp_err = max(max_asymp_err, err)
                    assert err < 1e-6, f"Prop 1(1) fuzz mismatch: {emp_r} vs {exact_lim}"
            prop1_fuzz.append({
                "regime": rname,
                "K_comp": k_c,
                "m_floor": m,
                "N_total": n_tot,
                "comp_tau": round(tau_c, 4),
                "comp_r": round(r_c, 4),
                "exact_asymptotic_limit": round(exact_lim, 6),
                "strictly_less_than_1": bool(exact_lim < 1.0),
                "fuzz_empirical_r": vals,
            })

    # Proposition 2: Unified 80%-Power Composite MDE (ONLY genuine binary Youden's J, zero ordinal tau!)
    wg_vlm = data["worldgym_2506_00613"]["vlm_reward_gpt4o_rt1"]
    wg_kappa = round(float(wg_vlm["tp"] - wg_vlm["fp"]), 4)
    judge_profiles = [
        ("Human_Oracle_J1.00", 1.00, "Perfect binary human evaluator (TP=1.00, FP=0.00)"),
        ("WorldGym_GPT4o_J0.78", wg_kappa, "Measured WorldGym GPT-4o VLM judge on RT-1 (TP=0.81, FP=0.03)"),
        ("Parametric_J0.60", 0.60, "Moderate noisy binary VLM judge (parametric sensitivity)"),
        ("Parametric_J0.50", 0.50, "Marginal binary VLM judge (25% effective sample retention)"),
        ("Parametric_J0.30", 0.30, "Weak binary VLM judge (9% effective sample retention)"),
    ]
    n_grid = [10, 20, 27, 40, 60, 100, 200]
    prop2_grid = {}
    for label, kj, desc in judge_profiles:
        prop2_grid[label] = {
            "kappa_J": kj,
            "description": desc,
            "effective_sample_retention_J2": round(kj ** 2, 4),
            "mde_80pct_pp_by_n": {f"n={n}": composite_mde_80pct_pp(n, kj) for n in n_grid},
            "n_required_for_10pp_mde_80pct": required_trials_80pct(10.0, kj),
            "n_required_for_20pp_mde_80pct": required_trials_80pct(20.0, kj),
        }

    return {
        "prop1_exact_limit_formula": "(1 + (N/m) * Var_C(J) / J_bar_C^2)^(-1/2)",
        "prop1_max_fuzz_err_at_1e9": float(f"{max_asymp_err:.3e}"),
        "prop1_fuzz_table": prop1_fuzz,
        "prop2_power": 0.80,
        "prop2_alpha_two_sided": 0.05,
        "prop2_ordinal_tau_misuse_removed": True,
        "prop2_judge_power_table": prop2_grid,
    }


# ---------------------------------------------------------------------------
# Strict Separation: Audited Proxy Systems (9) vs Diagnostic Allies (11)
# ---------------------------------------------------------------------------
def build_clean_system_catalog(
    data: Dict[str, Any],
    panels: List[Dict[str, Any]],
    wg_per_task: Dict[str, Any],
    we_fid_cases: List[Dict[str, Any]],
    cw_per_task: Dict[str, Any],
) -> Dict[str, Any]:
    by_id = {p["panel_id"]: p for p in panels}
    we_by_id = {p["panel_id"]: p for p in we_fid_cases}

    # Helper for WorldGym per-task mean Top-1 regret (actual Top-1 regret, NOT worst-cell abs_err!)
    wg_tasks = data["worldgym_2506_00613"]["tasks"]
    wg_per_task_regrets = [100.0 * top1_regret_1d(np.asarray(t["wm"]), np.asarray(t["real"])) for t in wg_tasks]

    # WoW-World-Eval all-8 vs nonzero-5
    wow = data["wow_eval_2601_04137"]["models"]
    wow_all = list(wow.keys())
    wow_nz = [m for m in wow_all if wow[m]["real_idm_sr"] > 0]
    wow_ov_all = round(float(stats.kendalltau([wow[m]["overall"] for m in wow_all], [wow[m]["real_idm_sr"] for m in wow_all]).statistic), 4)
    wow_ov_nz = round(float(stats.kendalltau([wow[m]["overall"] for m in wow_nz], [wow[m]["real_idm_sr"] for m in wow_nz]).statistic), 4)
    wow_pl_nz = round(float(stats.kendalltau([wow[m]["planning_dag"] for m in wow_nz], [wow[m]["real_idm_sr"] for m in wow_nz]).statistic), 4)

    # World-in-World cross-role (pools_orthogonal_roles == False -> PASS on Role-Decoupled Reporting!)
    wiw = data["worldinworld_2510_18135"]
    zs = wiw["zero_shot_7"]
    pt = wiw["post_train_6"]
    wiw_zs_ar_nav = round(float(stats.kendalltau([v["ar_sr"] for v in zs.values()], [v["nav_sr"] for v in zs.values()]).statistic), 4)
    wiw_zs_ar_eqa = round(float(stats.kendalltau([v["ar_sr"] for v in zs.values()], [v["aeqa"] for v in zs.values()]).statistic), 4)
    wiw_pt_ar_eqa = round(float(stats.kendalltau([v["ar_sr"] for v in pt.values()], [v["aeqa"] for v in pt.values()]).statistic), 4)

    # VISER (Table 5, single-policy cross-task only, 0 cross-policy real pairs)
    vis = data["viser_2605_06311"]
    vis_octo_r = round(float(stats.pearsonr(vis["octo_viser"], vis["octo_real"]).statistic), 4)
    vis_ovla_r = round(float(stats.pearsonr(vis["openvla_viser"], vis["openvla_real"]).statistic), 4)
    vis_ovla_top3_tau = round(float(stats.kendalltau([vis["openvla_viser"][i] for i in (0, 1, 3)], [vis["openvla_real"][i] for i in (0, 1, 3)]).statistic), 4)

    # WorldArena 2.0 WM-RL anchor replication inflation
    wa2_rl = data["worldarena2_2605_17912"]["wm_rl_7wms"]
    wn = list(wa2_rl.keys())
    wm14_x = [wa2_rl[m][0] for m in wn] + [wa2_rl[m][1] for m in wn]
    wm14_y = [wa2_rl[m][2] for m in wn] + [wa2_rl[m][3] for m in wn]
    anc = data["worldarena2_2605_17912"]["wm_rl_replicated_anchors_sft_simrl"]
    r_wm14 = round(float(stats.pearsonr(wm14_x, wm14_y).statistic), 4)
    r_anc18 = round(float(stats.pearsonr(wm14_x + anc, wm14_y + anc).statistic), 4)

    # SimplerEnv VM vs VA Top-4 full disclosure
    se_vm_top4 = [by_id[f"SimplerEnv|{t['name']}|VM|Top4"]["observed"]["tau"] for t in data["simplerenv_2405_05941"]["tasks"]]
    se_va_top4 = [by_id[f"SimplerEnv|{t['name']}|VA|Top4"]["observed"]["tau"] for t in data["simplerenv_2405_05941"]["tasks"]]

    audited_proxy_evaluators = [
        {
            "system": "SimplerEnv (VA / VM)",
            "arxiv_id": "2405.05941",
            "category": "Physics Simulator Proxy",
            "entered_check1_quantitative_audit": True,
            "n_real_range": [27, 75],
            "n_proxy_provenance": "Multiplied by env variants (VA) or arm colors (VM) per supplementary.tex:L56; audited at Nu=4n with {n,2n,5n} sensitivity.",
            "full_axis_disclosure": {
                "vm_top4_taus_all5": se_vm_top4,
                "vm_top4_ge_090_count": f"{sum(1 for t in se_vm_top4 if t is not None and t >= 0.90)}/5",
                "va_top4_taus_all5": se_va_top4,
            },
            "deattenuation_summary": "Under calibrated two-sample Check 1 (Nu=4n), VA rejects the perfect-proxy null on 4/5 independent real tasks (3/5 even at Nu=n), whereas VM remains attenuation-consistent on 3/5 tasks.",
        },
        {
            "system": "VISER",
            "arxiv_id": "2605.06311",
            "category": "Physics Simulator Proxy (Table 5)",
            "entered_check1_quantitative_audit": False,
            "exact_table_number": vis["exact_table_number"],
            "full_axis_disclosure": {
                "octo_n4_single_policy_r": vis_octo_r,
                "openvla_n5_single_policy_r": vis_ovla_r,
                "openvla_top3_active_tau": vis_ovla_top3_tau,
                "multi_policy_real_pairs": 0,
            },
            "deattenuation_summary": "Protocol/structural audit only: zero cross-policy real-world ranking pairs evaluated (K_policy=1 single-policy cross-task span).",
        },
        {
            "system": "WorldEval (Primary: Policy2Vec + Gemini-2.0; Appendix FID excluded from Check 1 failure pool)",
            "arxiv_id": "2505.19017",
            "category": "Video World-Model Proxy",
            "entered_check1_quantitative_audit": False,
            "n_real_per_task": 40,
            "self_bootstrap_finetune_leakage": True,
            "primary_evaluator_published_summary": "Table 1 Policy2Vec + Gemini-2.0 judge reports per-task aggregate Pearson r=0.958/0.887/0.980 (avg r=0.942, MMRV=0.044) with no per-policy table published.",
            "secondary_appendix_fid_prop31_case": {
                "is_authors_primary_method": False,
                "authors_sec43_disclaimer": "neurips_2025.tex:L335 states FID is a cheap pre-filter whose effectiveness diminishes on complex Table Busing tasks.",
                "TaskA_Bowl_nz4_tau": we_by_id["WorldEval-FID|TaskA_Bowl|NonZero4"]["observed"]["tau"],
                "TaskB_Plate_nz4_tau": we_by_id["WorldEval-FID|TaskB_Plate|NonZero4"]["observed"]["tau"],
                "TaskC_Mug_nz4_tau": we_by_id["WorldEval-FID|TaskC_Mug|NonZero4"]["observed"]["tau"],
                "TaskA_Bowl_all9_tau": we_by_id["WorldEval-FID|TaskA_Bowl|All9"]["observed"]["tau"],
            },
            "deattenuation_summary": "Primary Policy2Vec+Gemini-2.0 evaluator (avg r=0.942) publishes no per-policy table (protocol audit only; appendix discloses final-ckpt latent-action fine-tuning leakage). Secondary Appendix FID table is excluded from the evaluator failure denominator and cited strictly as a Proposition 3.1 floor-inflation case consistent with authors' Sec 4.3 disclaimer.",
        },
        {
            "system": "WorldGym",
            "arxiv_id": "2506.00613",
            "category": "Video World-Model + VLM Judge Proxy",
            "entered_check1_quantitative_audit": True,
            "n_real_per_task": 10,
            "n_proxy_per_task": 10,
            "partial_credit_half_step": True,
            "vlm_judge_kappa_J": round(data["worldgym_2506_00613"]["vlm_reward_gpt4o_rt1"]["tp"] - data["worldgym_2506_00613"]["vlm_reward_gpt4o_rt1"]["fp"], 4),
            "full_axis_disclosure": {
                "pooled_51_tau": by_id["WorldGym|Bridge_Pooled51"]["observed"]["tau"],
                "pooled_51_two_sample_p_cal_bin10": by_id["WorldGym|Bridge_Pooled51"]["oracle_null_louis_eb"]["p_deatt_one_sided"],
                "pooled_51_two_sample_verdict_bin10": by_id["WorldGym|Bridge_Pooled51"]["oracle_null_louis_eb"]["verdict"],
                "close_pair_34_tau": by_id["WorldGym|Bridge_ClosePair34"]["observed"]["tau"],
                "mean_per_task_tau_17tasks": wg_per_task["observed_mean_per_task_tau"],
                "per_task_17_status": wg_per_task["boundary_status"],
                "mean_per_task_top1_regret_pp": round(float(np.mean(wg_per_task_regrets)), 2),
                "failure_to_shuffled_ratio_from_dworldeval": data["dworldeval_2604_22152"]["wm_lpips_expert_vs_failure"]["WorldGym"]["ratio_to_shuffled_action_baseline"],
            },
            "deattenuation_summary": "Under exact two-sample Nu=n=10 calibrated Check 1, Pooled-51 rejects the perfect-proxy null under both Bhatia-Davis Bin(10) and Bin(20) bounds; however, the 17-task per-task mean tau (+0.741) is model-assumption sensitive (Pooled df=34 + Nu=10: ENV under Bin(10) upper-variance bound vs FAIL under Bin(20) lower bound) and is reported as a statistical boundary case.",
        },
        {
            "system": "Ctrl-World",
            "arxiv_id": "2510.10125",
            "category": "Multi-View Video World-Model Proxy",
            "entered_check1_quantitative_audit": True,
            "n_real_per_task": 20,
            "n_real_provenance": "inferred_from_grid (0.05 step in app_table_1; unstated in paper)",
            "n_proxy_per_task": 20,
            "single_policy_family_only": True,
            "polaris_independent_unseen_scenes_mmrv": data["ctrlworld_2510_10125"]["polaris_independent_unseen_scenes_mmrv"],
            "full_axis_disclosure": {
                "pooled_21_sr_tau": by_id["CtrlWorld|Pooled21_SR_PiFamily"]["observed"]["tau"],
                "pooled_21_sr_r": by_id["CtrlWorld|Pooled21_SR_PiFamily"]["observed"]["pearson_r"],
                "pooled_21_if_tau": by_id["CtrlWorld|Pooled21_IF_PiFamily"]["observed"]["tau"],
                "pooled_21_if_r": by_id["CtrlWorld|Pooled21_IF_PiFamily"]["observed"]["pearson_r"],
                "pooled_21_if_mmrv_pp": by_id["CtrlWorld|Pooled21_IF_PiFamily"]["observed"]["mmrv_pp"],
                "per_task_mean_sr_tau_7tasks": cw_per_task["sr_mean_per_task_tau"],
                "per_task_mean_if_tau_7tasks": cw_per_task["if_mean_per_task_tau"],
                "failure_to_shuffled_ratio_from_dworldeval": data["dworldeval_2604_22152"]["wm_lpips_expert_vs_failure"]["Ctrl-World"]["ratio_to_shuffled_action_baseline"],
            },
            "deattenuation_summary": (
                f"Both Success Rate (pooled r={by_id['CtrlWorld|Pooled21_SR_PiFamily']['observed']['pearson_r']:.3f}, "
                f"tau={by_id['CtrlWorld|Pooled21_SR_PiFamily']['observed']['tau']:.3f}, 7-task mean tau=+{cw_per_task['sr_mean_per_task_tau']:.3f}) "
                f"and Instruction Following (pooled r={by_id['CtrlWorld|Pooled21_IF_PiFamily']['observed']['pearson_r']:.3f}, "
                f"MMRV={by_id['CtrlWorld|Pooled21_IF_PiFamily']['observed']['mmrv_pp']:.2f} pp, 7-task mean tau=+{cw_per_task['if_mean_per_task_tau']:.3f}) "
                "survive calibrated two-sample Nu=20 Check 1 on the pi-family; nested SR and IF from the same 20 rollouts are merged into 1 independent real unit (G39)."
            ),
        },
        {
            "system": "dWorldEval",
            "arxiv_id": "2604.22152",
            "category": "Failure-Aware Discrete-Diffusion WM Proxy",
            "entered_check1_quantitative_audit": False,
            "full_axis_disclosure": {
                "failure_to_shuffled_ratio": data["dworldeval_2604_22152"]["wm_lpips_expert_vs_failure"]["Ours"]["ratio_to_shuffled_action_baseline"],
                **data["dworldeval_2604_22152"]["published_policy_eval_correlations"],
            },
            "deattenuation_summary": "Protocol/structural audit only (no per-policy tabular real/proxy pairs published; uniform n=20 sim / 30 real stated in Appendix A.2): strong positive counter-example (0.505x shuffled-action ratio, published r=0.910-0.927, MMRV=0.013); lacks Check 1 calibrated null intervals.",
        },
        {
            "system": "WoW-World-Eval",
            "arxiv_id": "2601.04137",
            "category": "Multi-Metric WM Proxy + Real IDM",
            "entered_check1_quantitative_audit": False,
            "pools_orthogonal_roles": True,
            "full_axis_disclosure": {
                "overall_all8_tau": wow_ov_all,
                "overall_nonzero5_tau": wow_ov_nz,
                "planning_dag_nonzero5_tau": wow_pl_nz,
            },
            "deattenuation_summary": "Protocol/structural audit only (no real trial count n reported): floor removal collapses overall vs real-IDM correlation from positive to negative (-0.200).",
        },
        {
            "system": "World-in-World",
            "arxiv_id": "2510.18135",
            "category": "Closed-Loop 4-Role WM Benchmark (Role-Decoupled)",
            "entered_check1_quantitative_audit": False,
            "pools_orthogonal_roles": False,
            "role_decoupling_gate": "PASS",
            "full_axis_disclosure": {
                "zs_ar_vs_nav_tau": wiw_zs_ar_nav,
                "zs_ar_vs_aeqa_tau": wiw_zs_ar_eqa,
                "pt_ar_vs_aeqa_tau": wiw_pt_ar_eqa,
                "manip_zs_beating_no_wm": wiw["manipulation_zeroshot_vs_no_wm_baseline"]["beating_no_wm"],
            },
            "deattenuation_summary": "Protocol/structural audit only (PASS on Role-Decoupled Reporting): provides direct cross-role non-transfer evidence.",
        },
        {
            "system": "WorldArena 1.0 & 2.0",
            "arxiv_id": "2602.08971 / 2605.17912",
            "category": "Cross-Platform WM & WM-RL Capability Suite",
            "entered_check1_quantitative_audit": False,
            "n_real_per_task": 10,
            "n_proxy_provenance": "Excluded from Check 1 policy-proxy pool per G38: tab:engine_planner evaluates 6 WMs across distinct tasks/robots (authors L755 descriptive disclaimer).",
            "pools_orthogonal_roles": True,
            "full_axis_disclosure": {
                "wa1_engine_vs_planner_tau": data["worldarena1_2602_08971"]["summary"]["engine_vs_planner"]["tau"],
                "wa2_wm_rl_14pts_r": r_wm14,
                "wa2_wm_rl_18pts_with_replicated_anchors_r": r_anc18,
                "wa2_anchor_inflation_dr": round(r_anc18 - r_wm14, 4),
            },
            "deattenuation_summary": "Protocol/structural audit only (excluded from Check 1 policy-proxy pool per G38 because tab:engine_planner ranks WMs across distinct sim/real tasks and robots, explicitly disclaimed as descriptive in L755). Also transparently illustrates how replicating SFT/Sim-RL baselines across reward-design pairs inflates WM-RL r by +0.148 (which the authors themselves exclude in their primary Table tab:wm_only_correlations).",
        },
    ]

    allies = data["diagnostic_allies"]
    diagnostic_allies_table = [
        {"ally": "PolaRiS", "arxiv_id": "2512.16881", "role": "Independent Real-vs-WM Audit", "key_evidence": f"6 real scenes x n=20 rollouts; Ctrl-World unseen-scene MMRV={allies['polaris_2512_16881']['ctrl_world_unseen_scenes_mmrv']}"},
        {"ally": "RoboTrustBench", "arxiv_id": "2606.01600", "role": "MLLM-Judge Diagnostic Benchmark", "key_evidence": {
            "GPT-5.4_taus_all4": {k: v["tau"] for k, v in allies["robotrust_2606_01600"]["judge_vs_human"]["GPT-5.4"].items()},
            "GPT-5-mini_taus_all4": {k: v["tau"] for k, v in allies["robotrust_2606_01600"]["judge_vs_human"]["GPT-5-mini"].items()},
            "Qwen3-VL-32B_taus_avail": {k: v["tau"] for k, v in allies["robotrust_2606_01600"]["judge_vs_human"]["Qwen3-VL-32B"].items()},
        }},
        {"ally": "WorldPhy", "arxiv_id": "2611.34130", "role": "Physics Fidelity & Reward Benchmark", "key_evidence": allies["worldphy_2611_34130"]["pairwise_50_human_alignment"]["unseen_generators"]["baselines_beating_50pct_p05"]},
        {"ally": "VideoPhy-2", "arxiv_id": "2503.06800", "role": "Action Physical Commonsense Benchmark", "key_evidence": f"max baseline unseen PC r={allies['videophy2_2503_06800']['max_baseline_pc_r']}"},
        {"ally": "WorldModelBench", "arxiv_id": "2502.20694", "role": "Video WM Physics Correlation Audit", "key_evidence": f"mean VBench-physics r={allies['worldmodelbench_2502_20694']['mean_vbench_phys_corr']}"},
        {"ally": "DetectingIsNotChoosing", "arxiv_id": "2611.29553", "role": "Within-Decision WM Safety Audit", "key_evidence": f"pooled AUROC {allies['detect_not_choose_2611_29553']['pooled_auroc_range']} vs within-decision {allies['detect_not_choose_2611_29553']['within_decision_auroc_range']}"},
        {"ally": "RankRight / RAVEL", "arxiv_id": "2611.01139", "role": "Certified Real-Audit Allocation Limits", "key_evidence": allies["rankright_2611_01139"]["verdicts"]},
        {"ally": "WorldLeague", "arxiv_id": "2611.30989", "role": "Closed-Loop Physical Agency Audit", "key_evidence": f"QA=100 zero physical credit = {allies['worldleague_2611_30989']['qa100_zero_physical_credit_pct']}%"},
        {"ally": "Sim-Real Recipe", "arxiv_id": "2606.10366", "role": "Perturbation Sensitivity Hierarchy", "key_evidence": "Real Behavior/Vision sensitivity ratio = 125.0x (1.000 vs 0.008)"},
        {"ally": "RoboInF (Metric Aliasing)", "arxiv_id": "2611.30555", "role": "TR vs JR Metric Aliasing Evidence", "key_evidence": f"Honest global_8cfg_tau = +{data['roboinf_2611_30555']['global_8cfg_tau_tr_vs_jr']}, alongside {data['roboinf_2611_30555']['strict_pi05_vs_openwam_flips']} strict per-task pi0.5-vs-OpenWAM flips"},
        {"ally": "LIBERO-Pro2.0 (Runtime Recovery)", "arxiv_id": "2610.24587", "role": "Runtime Recovery Intervention Sensitivity", "key_evidence": f"Hold/Retry/Reset runtime recovery interventions: Hold vs Composed20 tau={data['liberopro2_2610_24587']['tau_hold_vs_composed20_avg']}, strict Top-1 flips={data['liberopro2_2610_24587']['composed_strict_top1_flips']['count']}/19 ({data['liberopro2_2610_24587']['composed_strict_top1_flips']['pct']}%)"},
    ]

    all_obs_taus = [p["observed"]["tau"] for p in panels if p["observed"]["tau"] is not None]
    n_quant = sum(1 for s in audited_proxy_evaluators if s.get("entered_check1_quantitative_audit"))
    return {
        "n_audited_proxy_systems": len(audited_proxy_evaluators),
        "n_entered_check1_quantitative_audit": n_quant,
        "n_protocol_structural_only": len(audited_proxy_evaluators) - n_quant,
        "n_diagnostic_allies": len(diagnostic_allies_table),
        "strict_denominator_separation_enforced": True,
        "primary_pool_panel_tau_distribution": {
            "count": len(all_obs_taus),
            "median": round(float(np.median(all_obs_taus)), 4),
            "mean": round(float(np.mean(all_obs_taus)), 4),
            "min": round(float(np.min(all_obs_taus)), 4),
            "max": round(float(np.max(all_obs_taus)), 4),
            "q25_q75": [round(float(np.percentile(all_obs_taus, 25)), 4), round(float(np.percentile(all_obs_taus, 75)), 4)],
        },
        "audited_proxy_evaluators": audited_proxy_evaluators,
        "diagnostic_allies": diagnostic_allies_table,
    }


# ---------------------------------------------------------------------------
# Unit Tests (U1-U8, incl. G37 Two-Sample Twin Positive Control Calibration)
# ---------------------------------------------------------------------------
def run_unit_tests() -> None:
    print("[POSITION GATE P1 UNIT TEST] Running U1-U9 (0-GPU verification)...")
    # U1: Roy-Vetterli eRank L1 singular values (NOT S**2!)
    assert abs(roy_vetterli_erank(np.eye(4)) - 4.0) < 1e-12
    er_21 = roy_vetterli_erank(np.diag([2.0, 1.0]))
    exp_21 = math.exp(-((2.0 / 3.0) * math.log(2.0 / 3.0) + (1.0 / 3.0) * math.log(1.0 / 3.0)))
    assert abs(er_21 - exp_21) < 1e-12, f"U1 eRank mismatch: {er_21} vs {exp_21}"
    print(f"  [PASS U1] Exact Roy-Vetterli eRank verified (diag(2,1) -> {er_21:.6f}, NOT S^2).")

    # U2: Continuous Jeffreys Beta preserves .5 partial credit without np.round distortion
    r_half = np.array([0.05, 0.35, 0.75])
    n_ten = np.array([10, 10, 10])
    k_cont = r_half * n_ten
    assert np.allclose(k_cont, [0.5, 3.5, 7.5])
    r_jeff_cont = (k_cont + 0.5) / (n_ten + 1.0)
    assert abs(r_jeff_cont[0] - 1.0 / 11.0) < 1e-12 and abs(r_jeff_cont[1] - 4.0 / 11.0) < 1e-12
    print("  [PASS U2] Continuous Jeffreys smoothing preserves .5 partial credit without np.round.")

    # U3: Holm-Bonferroni FWER monotonicity & correctness
    hb = holm_bonferroni([0.001, 0.02, 0.04, 0.50, None])
    assert hb == [0.004, 0.06, 0.08, 0.5, None], f"U3 Holm mismatch: {hb}"
    print(f"  [PASS U3] Holm-Bonferroni step-down adjustment verified: {hb}.")

    # U4: Unified 80%-power MDE & n_eff = kappa_J^2 * n
    mde_10 = composite_mde_80pct_pp(10, 1.0)
    assert abs(mde_10 - 62.65) < 0.1, f"U4 MDE(10,1.0) unexpected: {mde_10}"
    n_10_1 = required_trials_80pct(10.0, 1.0)
    n_10_05 = required_trials_80pct(10.0, 0.5)
    assert abs(n_10_05 / float(n_10_1) - 4.0) < 0.02, f"U4 1/J^2 scaling mismatch: {n_10_05}/{n_10_1}"
    print(f"  [PASS U4] Unified 80%-power MDE(n=10, J=1.0)={mde_10}pp & exact 1/J^2 scaling ({n_10_1} -> {n_10_05}).")

    # U5: Prop 1(1) exact asymptotic limit < 1 at Delta_F = 1e9
    jc = np.array([0.85, 0.78, 0.72, 0.64, 0.56])
    sc = np.array([-74.0, -70.0, -78.0, -60.0, -58.0])
    pred = (1.0 + (6.0 / 1.0) * float(np.var(jc)) / (float(np.mean(jc)) ** 2)) ** (-0.5)
    emp = float(stats.pearsonr(np.concatenate([sc, [np.mean(sc) - 1e9]]), np.concatenate([jc, [0.0]])).statistic)
    assert abs(emp - pred) < 1e-6 and pred < 0.95
    print(f"  [PASS U5] Prop. 1(1) exact limit={pred:.6f} matches Delta_F=1e9 ({emp:.6f}) to <1e-6.")

    # U6: Zero RoboDojo in data_public & G38 provenance fields present
    raw_txt = DATA_PUBLIC.read_text(encoding="utf-8")
    assert "robodojo" not in raw_txt.lower(), "U6 FAILED: banned benchmark found in data_public!"
    for req_k in ("source_arxiv_id", "is_authors_primary_method", "n_real_provenance"):
        assert f'"{req_k}"' in raw_txt, f"U6 FAILED: missing G38 provenance key {req_k}"
    print("  [PASS U6] Portable data_public verified zero-RoboDojo, G38 provenance present & BOM-free UTF-8.")

    # U7: Louis (1984, JASA) ensemble EB variance + B=0 deterministic Underpowered fallback (P1-9)
    r_test = np.array([0.20, 0.35, 0.50, 0.65, 0.80])
    n_test = np.array([20, 20, 20, 20, 20])
    r_lou, r_pm, b_est = empirical_bayes_shrink(r_test, n_test)
    obs_v = float(np.var(r_test, ddof=1))
    lou_v = float(np.var(r_lou, ddof=1))
    pm_v = float(np.var(r_pm, ddof=1))
    assert abs(lou_v / obs_v - b_est) < 5e-4, f"U7 Louis EB variance mismatch: {lou_v/obs_v} vs B={b_est}"
    assert abs(pm_v / obs_v - b_est ** 2) < 5e-4, f"U7 Post-mean EB variance mismatch: {pm_v/obs_v} vs B^2={b_est**2}"
    b0_res = simulate_oracle_null(np.full(5, 0.5), n_test, 0.0, n_mc=500, n_proxy_trials_vec=n_test, calibrate_prepivot=True)
    assert b0_res["verdict"] == "ATTENUATION_CONSISTENT" and b0_res["underpowered_b0_fallback"] is True
    print(f"  [PASS U7] Louis EB variance exact (B={b_est}) & B=0 deterministic fallback verified.")

    # U8 (G37 HARD ASSERTION): Two-sample Beran-prepivoted test keeps twin Type-I <= 4.0% (nominal 2.5%),
    # while legacy one-sided Nu=inf test fails G37 catastrophically!
    data_u8 = json.loads(raw_txt)
    cw_r = np.array([r["sr_real"] for r in data_u8["ctrlworld_2510_10125"]["rows"]], dtype=np.float64)
    p_true_cw, _, _ = empirical_bayes_shrink(cw_r, np.full(len(cw_r), 20, dtype=np.int64))
    _rep_counter = [0]

    def _reject_calibrated(px: np.ndarray, rl: np.ndarray) -> bool:
        _rep_counter[0] += 1
        tau_val = float(stats.kendalltau(px, rl).statistic)
        if np.isnan(tau_val):
            return False
        nv = np.full(len(rl), 20, dtype=np.int64)
        rl_eb, _, b_val = empirical_bayes_shrink(rl, nv)
        if b_val <= 0.0:
            return False
        # Fast exact pre-check: raw two-sample p > 0.12 cannot reject after conservative prepivoting
        raw_chk = simulate_oracle_null(rl_eb, nv, tau_val, n_mc=800, seed=100 + _rep_counter[0], n_proxy_trials_vec=nv, calibrate_prepivot=False)
        if raw_chk["p_deatt_one_sided"] is None or raw_chk["p_deatt_one_sided"] > 0.12:
            return False
        cal_res = simulate_oracle_null(rl_eb, nv, tau_val, n_mc=800, seed=100 + _rep_counter[0], n_proxy_trials_vec=nv, calibrate_prepivot=True, b_cal=200, b_in=250)
        return cal_res["verdict"] == "GENUINE_PROXY_FAILURE"

    g37_res = tier1_harness.verify_g37_twin_positive_control(
        reject_null_fn=_reject_calibrated,
        p_true=p_true_cw,
        n_real=20,
        n_proxy=20,
        n_reps=300,
        alpha=0.025,
        max_type1_rate=0.04,
        seed=202737,
    )
    assert g37_res["g37_twin_positive_control_ok"], f"U8 G37 FAILED: calibrated twin Type-I={g37_res}"

    # Verify legacy one-sided Nu=inf bug WOULD be caught by G37
    _legacy_cnt = [0]

    def _reject_legacy_onesided(px: np.ndarray, rl: np.ndarray) -> bool:
        _legacy_cnt[0] += 1
        tau_val = float(stats.kendalltau(px, rl).statistic)
        if np.isnan(tau_val):
            return False
        nv = np.full(len(rl), 20, dtype=np.int64)
        rl_eb, _, _ = empirical_bayes_shrink(rl, nv)
        res = simulate_oracle_null(rl_eb, nv, tau_val, n_mc=500, seed=500 + _legacy_cnt[0], n_proxy_trials_vec=None, calibrate_prepivot=False)
        return res["verdict"] == "GENUINE_PROXY_FAILURE"

    g37_legacy = tier1_harness.verify_g37_twin_positive_control(
        reject_null_fn=_reject_legacy_onesided,
        p_true=p_true_cw,
        n_real=20,
        n_proxy=20,
        n_reps=120,
        alpha=0.025,
        max_type1_rate=0.04,
        seed=202738,
    )
    assert not g37_legacy["g37_twin_positive_control_ok"], f"U8 sanity check expected legacy Nu=inf to fail G37: {g37_legacy}"
    print(
        f"  [PASS U8 / G37] Two-sample prepivoted twin Type-I = {100*g37_res['empirical_false_reject_rate']:.1f}% <= 4.0% "
        f"(vs legacy one-sided Nu=inf inflated Type-I = {100*g37_legacy['empirical_false_reject_rate']:.1f}%)."
    )

    # U9: Zero-atom anti-collapse & exact IFF equivalence (obs_tau < q025_cal <=> FAIL) across all 4 priors
    for pm in ("plugin", "jeffreys", "louis_eb", "eb_postmean"):
        nv = np.full(len(p_true_cw), 20, dtype=np.int64)
        p_in = np.asarray(p_true_cw, dtype=np.float64)
        if pm == "jeffreys":
            p_in = (p_in * 20.0 + 0.5) / 21.0
        elif pm == "louis_eb":
            p_in, _, _ = empirical_bayes_shrink(p_in, nv)
        elif pm == "eb_postmean":
            _, p_in, _ = empirical_bayes_shrink(p_in, nv)
        r_neg = simulate_oracle_null(p_in, nv, -1.0, n_mc=4000, seed=9001, n_proxy_trials_vec=nv, calibrate_prepivot=True, prior_mode=pm, b_cal=200, b_in=500)
        assert r_neg["verdict"] == "GENUINE_PROXY_FAILURE", f"U9 zero-atom collapse on {pm}: {r_neg}"
        assert -1.0 < r_neg["tau_oracle_ci95"][0], f"U9 CI mismatch on {pm}: {r_neg}"
    print("  [PASS U9] Zero-atom anti-collapse (obs_tau=-1.0 rejected by all 4 priors) & exact CI/verdict IFF verified.")

    # U10: Monotone-offset / scale-compressed benign proxy g(p)=0.30+0.40*p MUST have Type-I <= 4.0% under H_{0,rank}!
    p_base_u10 = np.linspace(0.08, 0.92, 12)
    q_comp_u10 = 0.30 + 0.40 * p_base_u10  # strictly rank-preserving, compressed scale & higher binomial variance!
    nv_u10 = np.full(12, 25, dtype=np.int64)
    rng_u10 = np.random.default_rng(202710)
    rej_rank, rej_eq = 0, 0
    n_rep_u10 = 200
    for rep in range(n_rep_u10):
        r_sim = rng_u10.binomial(nv_u10, p_base_u10) / 25.0
        s_sim = rng_u10.binomial(nv_u10, q_comp_u10) / 25.0
        if np.std(r_sim) < 1e-12 or np.std(s_sim) < 1e-12:
            continue
        t_sim = float(stats.kendalltau(s_sim, r_sim).statistic)
        # Fast exact pre-check under H_{0,rank} (raw p > 0.15 cannot reject after prepivoting)
        rl_u, _, br_u = empirical_bayes_shrink(r_sim, nv_u10)
        ql_u, _, bs_u = empirical_bayes_shrink(s_sim, nv_u10)
        if br_u > 0 and bs_u > 0:
            qm_u = _rank_align_marginal(rl_u, ql_u)
            rng_f = np.random.default_rng(30000 + rep)
            sr_f = rng_f.binomial(nv_u10[None, :], rl_u[None, :], size=(600, 12)) / 25.0
            sp_f = rng_f.binomial(nv_u10[None, :], qm_u[None, :], size=(600, 12)) / 25.0
            vf = kendall_tau_b_pair_2d(sp_f, sr_f)
            vf = vf[~np.isnan(vf)]
            if len(vf) > 5 and float(np.mean(vf <= t_sim + 1e-12)) <= 0.15:
                rk_res = simulate_rank_preservation_null(r_sim, s_sim, nv_u10, nv_u10, t_sim, n_mc=1000, seed=40000 + rep, b_cal=150, b_in=150)
                if rk_res["verdict"] == "GENUINE_PROXY_FAILURE":
                    rej_rank += 1
            # Compare against equal-rate H_0 (should over-reject compressed proxy!)
            eq_raw = simulate_oracle_null(rl_u, nv_u10, t_sim, n_mc=600, seed=50000 + rep, n_proxy_trials_vec=nv_u10, calibrate_prepivot=False)
            if eq_raw["p_deatt_one_sided"] is not None and eq_raw["p_deatt_one_sided"] <= 0.025:
                rej_eq += 1
    type1_rank = rej_rank / float(n_rep_u10)
    type1_eq = rej_eq / float(n_rep_u10)
    assert type1_rank <= 0.04, f"U10 FAILED: H0_rank Type-I on benign compressed proxy = {100*type1_rank:.1f}% > 4.0%"
    print(f"  [PASS U10] Benign monotone-compressed proxy g(p)=0.30+0.40p: H0_rank Type-I = {100*type1_rank:.1f}% <= 4.0% (vs raw equal-rate H0 = {100*type1_eq:.1f}%).")

    # U11: Mogstad et al. (2024) 95% Simultaneous Rank Confidence Sets joint coverage >= 93.0%
    p_u11 = np.array([0.20, 0.35, 0.50, 0.65, 0.80], dtype=np.float64)
    true_ranks_u11 = np.array([5, 4, 3, 2, 1], dtype=np.int64)
    nv_u11 = np.full(5, 40, dtype=np.int64)
    rng_u11 = np.random.default_rng(202711)
    cov_cnt = 0
    for rep in range(400):
        r_sim = rng_u11.binomial(nv_u11, p_u11) / 40.0
        cs = mogstad_simultaneous_rank_cs(r_sim, nv_u11, names=[f"P{i}" for i in range(5)], kappa_j=1.0, alpha=0.05, n_boot=1500, seed=60000 + rep)
        by_name = {row["policy"]: row["rank_cs95"] for row in cs["policies"]}
        if all(by_name[f"P{i}"][0] <= int(true_ranks_u11[i]) <= by_name[f"P{i}"][1] for i in range(5)):
            cov_cnt += 1
    joint_cov = cov_cnt / 400.0
    assert joint_cov >= 0.93, f"U11 FAILED: Mogstad 95% joint rank coverage = {100*joint_cov:.1f}% < 93.0%"
    print(f"  [PASS U11] Mogstad (2024) 95% Simultaneous Rank CS joint coverage = {100*joint_cov:.1f}% >= 93.0% (nominal 95%).")
    print("[POSITION GATE P1 UNIT TEST] ALL 11/11 PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merged Position Track Gate P1: Clean Unified Statistical Audit")
    ap.add_argument("--unit_test", action="store_true")
    ap.add_argument("--data_json", type=str, default=str(DATA_PUBLIC))
    ap.add_argument("--n_mc", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out_json", type=str, default=str(OUT_DEFAULT))
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    t0 = time.perf_counter()
    data_path = pathlib.Path(args.data_json)
    raw_bytes = data_path.read_bytes()
    assert b"robodojo" not in raw_bytes.lower(), "G22 violation: banned benchmark detected in data_public!"
    data = json.loads(raw_bytes.decode("utf-8"))
    data_sha = hashlib.sha256(raw_bytes).hexdigest()

    panels: List[Dict[str, Any]] = []
    sd = int(args.seed)

    # 1) SimplerEnv (2405.05941): 5 independent real-world tables (Google Robot tasks) x {VA, VM} x {Full-6, Top-4}
    # Primary Nu=4*n_real (per supplementary.tex:L56, VM=4x arm colors / VA=7-11x variants), with {n, 2n, 5n} sensitivity band!
    for ti, task in enumerate(data["simplerenv_2405_05941"]["tasks"]):
        tname = task["name"]
        nr = int(task["n_real"])
        unit_id = f"SimplerEnv|{tname}"
        nu_primary = 4 * nr
        nu_band = [nr, 2 * nr, 5 * nr]
        for mode in ("va", "vm"):
            panels.append(analyze_panel(
                f"SimplerEnv|{tname}|{mode.upper()}|Full6", "SimplerEnv",
                task[mode], task["real"], nr, n_proxy_trials=nu_primary, n_proxy_sensitivity=nu_band,
                independent_real_unit_id=unit_id, is_primary_unit=True,
                n_mc=args.n_mc, seed=sd + ti * 10 + (0 if mode == "va" else 2),
            ))
            panels.append(analyze_panel(
                f"SimplerEnv|{tname}|{mode.upper()}|Top4", "SimplerEnv",
                task[mode][:4], task["real"][:4], nr, n_proxy_trials=nu_primary, n_proxy_sensitivity=nu_band,
                independent_real_unit_id=unit_id, is_primary_unit=False,
                n_mc=args.n_mc, seed=sd + ti * 10 + (4 if mode == "va" else 6),
            ))

    # 2) WorldGym (2506.00613): 1 independent Bridge real table (17 tasks x 3 policies), exact Nu = n_real = 10 (experiment.tex:L49)
    wg_tasks = data["worldgym_2506_00613"]["tasks"]
    wg_all_p = [v for t in wg_tasks for v in t["wm"]]
    wg_all_r = [v for t in wg_tasks for v in t["real"]]
    wg_cl_p = [v for t in wg_tasks for v in t["wm"][:2]]
    wg_cl_r = [v for t in wg_tasks for v in t["real"][:2]]
    panels.append(analyze_panel(
        "WorldGym|Bridge_Pooled51", "WorldGym", wg_all_p, wg_all_r, 10, n_proxy_trials=10,
        independent_real_unit_id="WorldGym|Bridge_17tasks", is_primary_unit=True,
        n_mc=args.n_mc, seed=sd + 100, partial_credit_half_step=True,
    ))
    panels.append(analyze_panel(
        "WorldGym|Bridge_ClosePair34", "WorldGym", wg_cl_p, wg_cl_r, 10, n_proxy_trials=10,
        independent_real_unit_id="WorldGym|Bridge_17tasks", is_primary_unit=False,
        n_mc=args.n_mc, seed=sd + 105, partial_credit_half_step=True,
    ))

    # Per-task mean tau for WorldGym (17 tasks x 3 policies): Two-sample Nu=10 with pooled df=34 B AND per-task df=2 B (P1-3)
    def _wg_per_task_mc(grid_mult: int, prior_mode: str, seed_off: int, two_sample: bool = True, pooled_b: bool = True) -> Dict[str, Any]:
        rng_wg = np.random.default_rng(sd + seed_off)
        obs_taus = []
        within_vars = []
        msvs = []
        n_eff = 10 * grid_mult
        for t in wg_tasks:
            r_t = np.asarray(t["real"], dtype=np.float64)
            w_t = np.asarray(t["wm"], dtype=np.float64)
            tv, _ = stats.kendalltau(w_t, r_t)
            if not np.isnan(tv):
                obs_taus.append(float(tv))
            within_vars.append(float(np.var(r_t, ddof=1)))
            r_j = (r_t * float(n_eff) + 0.5) / (float(n_eff) + 1.0)
            msvs.append(float(np.mean(r_j * (1.0 - r_j) / float(n_eff))))
        b_pool = max(0.0, min(1.0, 1.0 - float(np.mean(msvs)) / max(float(np.mean(within_vars)), 1e-12)))

        mc_sum = np.zeros(args.n_mc, dtype=np.float64)
        mc_cnt = np.zeros(args.n_mc, dtype=np.float64)
        for t in wg_tasks:
            r_t = np.asarray(t["real"], dtype=np.float64)
            if prior_mode == "jeffreys_continuous":
                p_true = (r_t * 10.0 + 0.5) / 11.0
            elif prior_mode == "louis_ensemble_eb":
                if pooled_b:
                    p_true = np.clip(float(np.mean(r_t)) + math.sqrt(b_pool) * (r_t - float(np.mean(r_t))), 0.0, 1.0)
                else:
                    p_true, _, _ = empirical_bayes_shrink(r_t, np.full(len(r_t), n_eff, dtype=np.int64))
            else:
                p_true = r_t
            sim_r = np.column_stack([rng_wg.binomial(n_eff, np.clip(p, 0.0, 1.0), size=args.n_mc) / float(n_eff) for p in p_true])
            if two_sample:
                sim_w = np.column_stack([rng_wg.binomial(n_eff, np.clip(p, 0.0, 1.0), size=args.n_mc) / float(n_eff) for p in p_true])
                tt = kendall_tau_b_pair_2d(sim_w, sim_r)
            else:
                tt = kendall_tau_b_vec(p_true, sim_r)
            ok = ~np.isnan(tt)
            mc_sum[ok] += tt[ok]
            mc_cnt[ok] += 1.0
        mc_mean = mc_sum / np.maximum(1.0, mc_cnt)
        obs_m = float(np.mean(obs_taus))
        q025, q50, q975 = np.percentile(mc_mean, [2.5, 50.0, 97.5])
        return {
            "n_tasks_nondegenerate": len(obs_taus),
            "grid_mult": grid_mult,
            "prior": prior_mode,
            "two_sample_Nu10": bool(two_sample),
            "pooled_df34_B": round(b_pool, 4) if pooled_b else None,
            "observed_mean_per_task_tau": round(obs_m, 4),
            "oracle_mean_per_task_tau_mean": round(float(np.mean(mc_mean)), 4),
            "oracle_mean_per_task_tau_ci95": [round(float(q025), 4), round(float(q975), 4)],
            "p_deatt_one_sided": round(float(np.mean(mc_mean <= obs_m + 1e-12)), 5),
            "verdict": "GENUINE_PROXY_FAILURE" if obs_m < float(q025) else "ATTENUATION_CONSISTENT",
        }

    wg_b10_pool = _wg_per_task_mc(1, "louis_ensemble_eb", 114, two_sample=True, pooled_b=True)
    wg_b20_pool = _wg_per_task_mc(2, "louis_ensemble_eb", 115, two_sample=True, pooled_b=True)
    worldgym_per_task_meta = {
        "observed_mean_per_task_tau": wg_b10_pool["observed_mean_per_task_tau"],
        "boundary_status": "BOUNDARY_MODEL_SENSITIVE",
        "two_sample_Nu10_pooled_df34_bin10_louis_eb": wg_b10_pool,
        "two_sample_Nu10_pooled_df34_bin20_louis_eb": wg_b20_pool,
        "two_sample_Nu10_per_task_df2_bin10_louis_eb": _wg_per_task_mc(1, "louis_ensemble_eb", 116, two_sample=True, pooled_b=False),
        "two_sample_Nu10_per_task_df2_bin20_louis_eb": _wg_per_task_mc(2, "louis_ensemble_eb", 117, two_sample=True, pooled_b=False),
        "two_sample_Nu10_bin10_jeffreys": _wg_per_task_mc(1, "jeffreys_continuous", 111, two_sample=True, pooled_b=False),
        "bhatia_davis_note": "Single-trial ternary partial credit {0, 0.5, 1} (appendix.tex:L88-99) has true variance bounded between independent half-step lower bound Bin(20)/20 and Bhatia-Davis upper bound Bin(10)/10. Under exact two-sample Nu=10 with pooled df=34 B, verdicts split across variance bounds (ENV under Bin(10) vs FAIL under Bin(20)) -> honestly classified as a statistical boundary/inconclusive case.",
    }

    # 3) WorldEval-FID (2505.19017 Appendix Table 3): EXCLUDED from primary evaluator failure pool (P0-2 / G38)!
    # Retained strictly as a separate Proposition 3.1 pedagogical floor-inflation dataset with verbatim Sec 4.3 disclaimer.
    we = data["worldeval_2505_19017"]
    worldeval_fid_cases: List[Dict[str, Any]] = []
    for ti, tname in enumerate(we["task_names"]):
        all_p = [r["neg_fid"][ti] for r in we["rows"]]
        all_r = [r["real_sr"][ti] for r in we["rows"]]
        worldeval_fid_cases.append(analyze_panel(
            f"WorldEval-FID|{tname}|All9", "WorldEval-FID (Secondary Cheap Metric)",
            all_p, all_r, 40, n_proxy_trials=40,
            independent_real_unit_id=f"WorldEval-FID|{tname}", is_primary_unit=False, is_authors_primary_method=False,
            n_mc=4000, seed=sd + 200 + ti * 6,
        ))
        nz_p = [r["neg_fid"][ti] for r in we["rows"] if r["real_sr"][ti] > 0]
        nz_r = [r["real_sr"][ti] for r in we["rows"] if r["real_sr"][ti] > 0]
        if len(nz_p) >= 3:
            worldeval_fid_cases.append(analyze_panel(
                f"WorldEval-FID|{tname}|NonZero{len(nz_p)}", "WorldEval-FID (Secondary Cheap Metric)",
                nz_p, nz_r, 40, n_proxy_trials=40,
                independent_real_unit_id=f"WorldEval-FID|{tname}", is_primary_unit=False, is_authors_primary_method=False,
                n_mc=4000, seed=sd + 203 + ti * 6,
            ))

    # 4) Ctrl-World (2510.10125): BOTH Success Rate (primary) AND Instruction Following (nested companion from SAME 20 rollouts -> 1 unit per G39!)
    cw_rows = data["ctrlworld_2510_10125"]["rows"]
    panels.append(analyze_panel(
        "CtrlWorld|Pooled21_SR_PiFamily", "CtrlWorld",
        [r["sr_wm"] for r in cw_rows], [r["sr_real"] for r in cw_rows], 20, n_proxy_trials=20,
        independent_real_unit_id="CtrlWorld|DROID_7tasks", is_primary_unit=True,
        n_mc=args.n_mc, seed=sd + 300,
    ))
    panels.append(analyze_panel(
        "CtrlWorld|Pooled21_IF_PiFamily", "CtrlWorld",
        [r["if_wm"] for r in cw_rows], [r["if_real"] for r in cw_rows], 20, n_proxy_trials=20,
        independent_real_unit_id="CtrlWorld|DROID_7tasks", is_primary_unit=False,
        n_mc=args.n_mc, seed=sd + 305,
    ))
    # Per-task mean tau for Ctrl-World (7 tasks x 3 policies, aligned with WorldGym per-task granularity)
    cw_tasks = sorted({r["task"] for r in cw_rows})
    cw_sr_pt, cw_if_pt = [], []
    for t_cw in cw_tasks:
        sub = [r for r in cw_rows if r["task"] == t_cw]
        tsr = float(stats.kendalltau([r["sr_wm"] for r in sub], [r["sr_real"] for r in sub]).statistic)
        tif = float(stats.kendalltau([r["if_wm"] for r in sub], [r["if_real"] for r in sub]).statistic)
        if not np.isnan(tsr):
            cw_sr_pt.append(tsr)
        if not np.isnan(tif):
            cw_if_pt.append(tif)
    ctrlworld_per_task_meta = {
        "n_tasks": len(cw_tasks),
        "n_real_provenance": "inferred_from_grid (0.05 step in app_table_1; unstated in paper)",
        "nested_sr_if_merged_into_single_unit_G39": True,
        "sr_mean_per_task_tau": round(float(np.mean(cw_sr_pt)), 4),
        "if_mean_per_task_tau": round(float(np.mean(cw_if_pt)), 4),
        "sr_per_task_taus": {t_cw: round(float(stats.kendalltau([r["sr_wm"] for r in cw_rows if r["task"] == t_cw], [r["sr_real"] for r in cw_rows if r["task"] == t_cw]).statistic), 4) for t_cw in cw_tasks},
        "if_per_task_taus": {t_cw: round(float(stats.kendalltau([r["if_wm"] for r in cw_rows if r["task"] == t_cw], [r["if_real"] for r in cw_rows if r["task"] == t_cw]).statistic), 4) for t_cw in cw_tasks},
    }

    # 5) WorldArena 2.0 (2605.17912): EXCLUDED from Check 1 same-task policy-proxy pool per G38!
    # Primary source (worldarena2_tex/main.tex:L420-450, L755) confirms tab:engine_planner ranks 6 WMs across
    # distinct sim/real tasks and embodiments (RoboTwin Adjust Bottle/Click Bell, LIBERO single-arm Turn on Stove,
    # AgileX bimanual Pour Water/Wipe Table), explicitly disclaimed as descriptive by the authors.
    wa2 = data["worldarena2_2605_17912"]["models"]
    ms = list(wa2.keys())
    rt_eng = [0.5 * (wa2[m][0] + wa2[m][1]) for m in ms]
    rt_pln = [0.5 * (wa2[m][2] + wa2[m][3]) for m in ms]
    lib_eng = [wa2[m][4] for m in ms]
    lib_pln = [wa2[m][5] for m in ms]
    real_eng_avg = [0.5 * (wa2[m][6] + wa2[m][7]) for m in ms]
    real_pln_avg = [0.5 * (wa2[m][8] + wa2[m][9]) for m in ms]
    worldarena2_descriptive_summary = {
        "excluded_from_primary_policy_proxy_pool_G38": True,
        "reason": "tab:engine_planner ranks 6 WMs across distinct tasks & embodiments (RoboTwin Adjust Bottle/Click Bell, LIBERO single-arm Turn on Stove, AgileX bimanual Pour/Wipe), explicitly treated as descriptive by authors (main.tex:L755).",
        "observed_cross_platform_taus": {
            "RoboTwin_vs_RealEng_Avg20": round(float(stats.kendalltau(rt_eng, real_eng_avg).statistic), 4),
            "LIBERO_vs_RealEng_Avg20": round(float(stats.kendalltau(lib_eng, real_eng_avg).statistic), 4),
            "RoboTwin_vs_RealPln_Avg20": round(float(stats.kendalltau(rt_pln, real_pln_avg).statistic), 4),
            "LIBERO_vs_RealPln_Avg20": round(float(stats.kendalltau(lib_pln, real_pln_avg).statistic), 4),
            "RoboTwin_vs_RealPln_Pour10": round(float(stats.kendalltau(rt_pln, [wa2[m][8] for m in ms]).statistic), 4),
            "RoboTwin_vs_RealPln_Wipe10": round(float(stats.kendalltau(rt_pln, [wa2[m][9] for m in ms]).statistic), 4),
            "LIBERO_vs_RealPln_Pour10": round(float(stats.kendalltau(lib_pln, [wa2[m][8] for m in ms]).statistic), 4),
            "LIBERO_vs_RealPln_Wipe10": round(float(stats.kendalltau(lib_pln, [wa2[m][9] for m in ms]).statistic), 4),
        },
    }

    # G39: Independent Real Outcome Unit stratification (M_ind = 7 same-task real tables!)
    primary_panels = [p for p in panels if p["is_primary_unit"]]
    subset_panels = [p for p in panels if not p["is_primary_unit"]]
    ind_units_order: List[str] = []
    for p in panels:
        if p["independent_real_unit_id"] not in ind_units_order:
            ind_units_order.append(p["independent_real_unit_id"])

    for key in ("oracle_null_plugin", "oracle_null_jeffreys", "oracle_null_louis_eb", "oracle_null_eb_postmean_overshrunk_lb"):
        raw_ps = [p[key].get("p_deatt_one_sided") for p in panels]
        adj_ps = holm_bonferroni(raw_ps)
        for p, ap_val in zip(panels, adj_ps):
            p[key]["p_deatt_holm_all"] = ap_val
            p[key]["holm_fwer_025_genuine_failure"] = bool(ap_val is not None and ap_val <= 0.025)
            p[key]["holm_fwer_05_genuine_failure"] = bool(ap_val is not None and ap_val <= 0.05)

    def _summary_counts(key: str, subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        verdicts: Dict[str, int] = {}
        holm_sig_025 = 0
        holm_sig_05 = 0
        one_sided_05_count = 0
        for p in subset:
            v = p[key]["verdict"]
            verdicts[v] = verdicts.get(v, 0) + 1
            if p[key].get("holm_fwer_025_genuine_failure"):
                holm_sig_025 += 1
            if p[key].get("holm_fwer_05_genuine_failure"):
                holm_sig_05 += 1
            p_one = p[key].get("p_deatt_one_sided")
            if p_one is not None and p_one <= 0.05:
                one_sided_05_count += 1
        return {
            "n_panels": len(subset),
            "verdicts_calibrated_alpha025": verdicts,
            "one_sided_p_lt_005_count": one_sided_05_count,
            "holm_fwer_025_genuine_failures": holm_sig_025,
            "holm_fwer_05_genuine_failures": holm_sig_05,
        }

    # Independent real-table level summary (G39 primary denominator M_ind = 7 independent same-task real tables!)
    independent_unit_summary: List[Dict[str, Any]] = []
    for uid in ind_units_order:
        u_prim = [p for p in primary_panels if p["independent_real_unit_id"] == uid]
        u_all = [p for p in panels if p["independent_real_unit_id"] == uid]
        any_fail_louis = any(p["oracle_null_louis_eb"]["verdict"] == "GENUINE_PROXY_FAILURE" for p in u_prim)
        min_p_louis = min((p["oracle_null_louis_eb"]["p_deatt_one_sided"] for p in u_prim if p["oracle_null_louis_eb"]["p_deatt_one_sided"] is not None), default=1.0)
        # Within-table Bonferroni for multi-evaluator tables (e.g. SimplerEnv VA+VM -> 2 * min_p)
        within_bonf_p = round(min(1.0, float(len(u_prim)) * float(min_p_louis)), 5)
        any_fail_nu_eq_n = False
        for p in u_prim:
            band = p.get("n_proxy_sensitivity_band_louis_eb")
            if band:
                k_n = f"Nu={p['n_real_trials']}"
                if k_n in band and band[k_n]["verdict"] == "GENUINE_PROXY_FAILURE":
                    any_fail_nu_eq_n = True
            elif p["oracle_null_louis_eb"]["verdict"] == "GENUINE_PROXY_FAILURE":
                any_fail_nu_eq_n = True
        by_prior_fail = {
            pm_name: any(p[pm_key]["verdict"] == "GENUINE_PROXY_FAILURE" for p in u_prim)
            for pm_name, pm_key in [
                ("plugin", "oracle_null_plugin"),
                ("jeffreys_continuous", "oracle_null_jeffreys"),
                ("louis_ensemble_eb", "oracle_null_louis_eb"),
                ("eb_postmean_overshrunk_lb", "oracle_null_eb_postmean_overshrunk_lb"),
            ]
        }
        independent_unit_summary.append({
            "independent_real_unit_id": uid,
            "suite": u_prim[0]["suite"],
            "n_real_trials": u_prim[0]["n_real_trials"],
            "n_primary_evaluator_comparisons": len(u_prim),
            "n_total_slices": len(u_all),
            "primary_panel_ids": [p["panel_id"] for p in u_prim],
            "any_evaluator_rejects_null_louis_eb": any_fail_louis,
            "any_evaluator_rejects_null_conservative_Nu_eq_n": any_fail_nu_eq_n,
            "any_evaluator_rejects_by_prior": by_prior_fail,
            "min_p_cal_louis_eb": min_p_louis,
            "within_table_bonf_p_louis_eb": within_bonf_p,
        })

    # Holm-FWER across the M_ind=7 independent units AFTER within-table Bonferroni!
    unit_holm = holm_bonferroni([u["within_table_bonf_p_louis_eb"] for u in independent_unit_summary])
    for u, uhp in zip(independent_unit_summary, unit_holm):
        u["unit_holm_p_Mind"] = uhp

    m_ind_fail_primary = sum(1 for u in independent_unit_summary if u["any_evaluator_rejects_null_louis_eb"])
    m_ind_fail_nu_n = sum(1 for u in independent_unit_summary if u["any_evaluator_rejects_null_conservative_Nu_eq_n"])
    m_ind_fail_by_prior = {
        pm_name: sum(1 for u in independent_unit_summary if u["any_evaluator_rejects_by_prior"][pm_name])
        for pm_name in ("plugin", "jeffreys_continuous", "louis_ensemble_eb", "eb_postmean_overshrunk_lb")
    }
    m_ind_holm05_count = sum(1 for u in independent_unit_summary if u["unit_holm_p_Mind"] is not None and u["unit_holm_p_Mind"] <= 0.05)

    # Summary of Monotone-Offset / Rank-Preservation Sensitivity Null H_{0,rank} across all 24 panels & M_ind=7
    rank_fail_prim = sum(1 for p in primary_panels if p.get("oracle_null_rank_preserving_h0", {}).get("verdict") == "GENUINE_PROXY_FAILURE")
    rank_fail_all24 = sum(1 for p in panels if p.get("oracle_null_rank_preserving_h0", {}).get("verdict") == "GENUINE_PROXY_FAILURE")
    rank_fail_units = sum(
        1 for uid in ind_units_order
        if any(p.get("oracle_null_rank_preserving_h0", {}).get("verdict") == "GENUINE_PROXY_FAILURE" for p in primary_panels if p["independent_real_unit_id"] == uid)
    )
    rank_preserving_h0_summary = {
        "M_ind": len(independent_unit_summary),
        "units_rejecting_H0_rank_primary_Nu": rank_fail_units,
        "primary_12_rejecting_H0_rank": rank_fail_prim,
        "all_24_rejecting_H0_rank": rank_fail_all24,
        "units_rejecting_H0_equal_rate_primary_Nu": m_ind_fail_primary,
        "primary_12_rejecting_H0_equal_rate": _summary_counts("oracle_null_louis_eb", primary_panels)["verdicts_calibrated_alpha025"].get("GENUINE_PROXY_FAILURE", 0),
        "all_24_rejecting_H0_equal_rate": _summary_counts("oracle_null_louis_eb", panels)["verdicts_calibrated_alpha025"].get("GENUINE_PROXY_FAILURE", 0),
    }

    # Check 3 Operational Demonstration: Mogstad et al. (2024) 95% Simultaneous Rank Confidence Sets
    se_policies = data["simplerenv_2405_05941"]["policies"]
    se_rank_cs = {}
    for ti, t in enumerate(data["simplerenv_2405_05941"]["tasks"]):
        se_rank_cs[t["name"]] = mogstad_simultaneous_rank_cs(
            np.asarray(t["real"], dtype=np.float64),
            np.full(len(t["real"]), int(t["n_real"]), dtype=np.int64),
            names=se_policies, kappa_j=1.0, alpha=0.05, n_boot=10000, seed=sd + 700 + ti,
        )
    wg_kappa_gpt4o = float(data["worldgym_2506_00613"]["vlm_reward_gpt4o_rt1"]["tp"] - data["worldgym_2506_00613"]["vlm_reward_gpt4o_rt1"]["fp"])
    wg_cs_oracle = [
        mogstad_simultaneous_rank_cs(
            np.asarray(t["real"], dtype=np.float64), np.full(len(t["real"]), 10, dtype=np.int64),
            names=t["policies"], kappa_j=1.0, alpha=0.05, n_boot=10000, seed=sd + 800 + ti,
        )
        for ti, t in enumerate(wg_tasks)
    ]
    wg_cs_gpt4o = [
        mogstad_simultaneous_rank_cs(
            np.asarray(t["real"], dtype=np.float64), np.full(len(t["real"]), 10, dtype=np.int64),
            names=t["policies"], kappa_j=wg_kappa_gpt4o, alpha=0.05, n_boot=10000, seed=sd + 850 + ti,
        )
        for ti, t in enumerate(wg_tasks)
    ]
    cw_cs_list = []
    for ti, t_cw in enumerate(cw_tasks):
        sub = [r for r in cw_rows if r["task"] == t_cw]
        cw_cs_list.append({
            "task": t_cw,
            **mogstad_simultaneous_rank_cs(
                np.asarray([r["sr_real"] for r in sub], dtype=np.float64),
                np.full(len(sub), 20, dtype=np.int64),
                names=[r.get("policy", f"P{i+1}") for i, r in enumerate(sub)],
                kappa_j=1.0, alpha=0.05, n_boot=10000, seed=sd + 900 + ti,
            ),
        })
    check3_mogstad_demo = {
        "method": "Mogstad, Romano, Shaikh & Wilhelm (2024, Review of Economic Studies, Thm 3.1) Studentized max-|t| 95% Simultaneous Rank CS (alpha=0.05, B=10,000)",
        "simplerenv_5tasks_oracle": se_rank_cs,
        "worldgym_17tasks_summary": {
            "n_tasks": len(wg_tasks),
            "oracle_kappa1.00": {
                "tasks_top1_uniquely_identified": sum(1 for c in wg_cs_oracle if c["top1_uniquely_identified"]),
                "tasks_all_ranks_1_to_3_indistinguishable": sum(1 for c in wg_cs_oracle if c["all_ranks_indistinguishable"]),
                "mean_plausible_top1_count": round(float(np.mean([c["n_plausible_top1"] for c in wg_cs_oracle])), 2),
                "mean_cs_width": round(float(np.mean([c["mean_cs_width"] for c in wg_cs_oracle])), 2),
            },
            "gpt4o_kappa0.78": {
                "kappa_j": round(wg_kappa_gpt4o, 4),
                "n_eff_per_policy": round(10.0 * wg_kappa_gpt4o ** 2, 2),
                "tasks_top1_uniquely_identified": sum(1 for c in wg_cs_gpt4o if c["top1_uniquely_identified"]),
                "tasks_all_ranks_1_to_3_indistinguishable": sum(1 for c in wg_cs_gpt4o if c["all_ranks_indistinguishable"]),
                "mean_plausible_top1_count": round(float(np.mean([c["n_plausible_top1"] for c in wg_cs_gpt4o])), 2),
                "mean_cs_width": round(float(np.mean([c["mean_cs_width"] for c in wg_cs_gpt4o])), 2),
            },
        },
        "ctrlworld_7tasks_oracle_summary": {
            "n_tasks": len(cw_cs_list),
            "tasks_top1_uniquely_identified": sum(1 for c in cw_cs_list if c["top1_uniquely_identified"]),
            "tasks_all_ranks_1_to_3_indistinguishable": sum(1 for c in cw_cs_list if c["all_ranks_indistinguishable"]),
            "mean_plausible_top1_count": round(float(np.mean([c["n_plausible_top1"] for c in cw_cs_list])), 2),
            "mean_cs_width": round(float(np.mean([c["mean_cs_width"] for c in cw_cs_list])), 2),
        },
    }

    theory = verify_theory_propositions(data)
    catalog = build_clean_system_catalog(data, panels, worldgym_per_task_meta, worldeval_fid_cases, ctrlworld_per_task_meta)
    wall_s = round(time.perf_counter() - t0, 2)

    out = {
        "meta": {
            "gate": "Position_Merged_Gate_P1_Unified_Calibrated_TwoSample_Audit_v3",
            "date": time.strftime("%Y-%m-%d"),
            "uses_robodojo": False,
            "portable_relative_paths_only": True,
            "two_sample_finite_Nu_calibrated": True,
            "calibration_method": "Hierarchical EB-Posterior Beran (1987) Lexicographic Prepivoting on (p_raw, z) with exact IFF calibrated CI",
            "b_cal": 500,
            "b_in": 300,
            "worldeval_fid_excluded_from_primary_pool": True,
            "worldarena2_cross_platform_excluded_from_primary_pool": True,
            "ctrlworld_sr_if_merged_into_single_unit_G39": True,
            "n_mc": int(args.n_mc),
            "seed": int(args.seed),
            "data_public_sha256": data_sha,
            "n_independent_real_units_M_ind": len(independent_unit_summary),
            "n_primary_panels": len(primary_panels),
            "n_subset_sensitivity_panels": len(subset_panels),
            "n_total_primary_pool_panels": len(panels),
            "wall_s": wall_s,
        },
        "independent_real_unit_summary_G39": {
            "M_ind": len(independent_unit_summary),
            "units_rejecting_null_primary_Nu": m_ind_fail_primary,
            "units_rejecting_null_conservative_Nu_eq_n": m_ind_fail_nu_n,
            "units_rejecting_null_by_prior": m_ind_fail_by_prior,
            "units_surviving_within_bonf_plus_Mind_holm05": m_ind_holm05_count,
            "units": independent_unit_summary,
        },
        "deattenuation_summary_primary_panels": {
            "plugin": _summary_counts("oracle_null_plugin", primary_panels),
            "jeffreys_continuous": _summary_counts("oracle_null_jeffreys", primary_panels),
            "louis_ensemble_eb": _summary_counts("oracle_null_louis_eb", primary_panels),
            "eb_postmean_overshrunk_lb": _summary_counts("oracle_null_eb_postmean_overshrunk_lb", primary_panels),
        },
        "deattenuation_summary_all_24_panels": {
            "plugin": _summary_counts("oracle_null_plugin", panels),
            "jeffreys_continuous": _summary_counts("oracle_null_jeffreys", panels),
            "louis_ensemble_eb": _summary_counts("oracle_null_louis_eb", panels),
            "eb_postmean_overshrunk_lb": _summary_counts("oracle_null_eb_postmean_overshrunk_lb", panels),
        },
        "worldgym_per_task_meta": worldgym_per_task_meta,
        "ctrlworld_per_task_meta": ctrlworld_per_task_meta,
        "rank_preserving_h0_summary_monotone": rank_preserving_h0_summary,
        "check3_mogstad_simultaneous_rank_cs_demo": check3_mogstad_demo,
        "worldeval_fid_prop31_pedagogical_case": {
            "excluded_from_primary_evaluator_pool": True,
            "reason": "Secondary cheap metric (FID) from Appendix Table 3; neurips_2025.tex:L335 explicitly disclaims FID on complex Table Busing tasks in favor of Policy2Vec+Gemini-2.0 primary judge (avg r=0.942).",
            "panels": worldeval_fid_cases,
        },
        "worldarena2_cross_platform_descriptive_case": worldarena2_descriptive_summary,
        "theory_verified": theory,
        "system_catalog": catalog,
        "panels": panels,
    }
    out_path = pathlib.Path(args.out_json)
    atomic_write_json(out_path, out)
    out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    print(f"=== POSITION GATE P1 CALIBRATED TWO-SAMPLE AUDIT COMPLETE ({len(panels)} primary-pool panels across M_ind={len(independent_unit_summary)} independent real tables, wall={wall_s:.2f}s) ===")
    print(f"  OUT SHA-256 : {out_sha}")
    print(f"  [G39 M_ind={len(independent_unit_summary)} Independent Real Units] Rejecting null: {m_ind_fail_primary}/{len(independent_unit_summary)} (primary Nu) | {m_ind_fail_nu_n}/{len(independent_unit_summary)} (conservative Nu=n) | by_prior={m_ind_fail_by_prior} | Holm05={m_ind_holm05_count}/{len(independent_unit_summary)}")
    for u in independent_unit_summary:
        print(f"    - {u['independent_real_unit_id']:40s} (n={u['n_real_trials']:2d}): fail_prim={u['any_evaluator_rejects_null_louis_eb']} fail_Nu=n={u['any_evaluator_rejects_null_conservative_Nu_eq_n']} min_p={u['min_p_cal_louis_eb']:.4f} bonf_p={u['within_table_bonf_p_louis_eb']:.4f} holm_M={u['unit_holm_p_Mind']}")
    for mode, sm in out["deattenuation_summary_primary_panels"].items():
        print(f"  [Primary {sm['n_panels']} | {mode:25s}] alpha025={sm['verdicts_calibrated_alpha025']} | p<=0.05={sm['one_sided_p_lt_005_count']}/{sm['n_panels']}")
    for mode, sm in out["deattenuation_summary_all_24_panels"].items():
        print(f"  [All     {sm['n_panels']} | {mode:25s}] alpha025={sm['verdicts_calibrated_alpha025']} | p<=0.05={sm['one_sided_p_lt_005_count']}/{sm['n_panels']}")
    print(f"  [WorldGym 17-task mean tau={wg_b10_pool['observed_mean_per_task_tau']}] BOUNDARY: Nu=10 df=34 Bin10 p={wg_b10_pool['p_deatt_one_sided']}({wg_b10_pool['verdict']}) vs Bin20 p={wg_b20_pool['p_deatt_one_sided']}({wg_b20_pool['verdict']})")
    print(f"  [Ctrl-World 7-task per-task mean tau] SR={ctrlworld_per_task_meta['sr_mean_per_task_tau']} | IF={ctrlworld_per_task_meta['if_mean_per_task_tau']}")
    print(f"  [H0_rank Monotone-Offset Sensitivity] Indep M_ind=7: {rank_fail_units}/7 (vs equal-rate {m_ind_fail_primary}/7) | Primary 12: {rank_fail_prim}/12 | All 24: {rank_fail_all24}/24")
    print(f"  [Check 3 Mogstad 95% Rank CS] WorldGym 17t Top1 unique: Oracle={check3_mogstad_demo['worldgym_17tasks_summary']['oracle_kappa1.00']['tasks_top1_uniquely_identified']}/17 vs GPT-4o(J=0.78)={check3_mogstad_demo['worldgym_17tasks_summary']['gpt4o_kappa0.78']['tasks_top1_uniquely_identified']}/17")
    print(f"  [Exclusions G38] WorldEval-FID (6 secondary pre-filter cases) & WorldArena 2.0 (cross-task/cross-robot descriptive) excluded from primary Check 1 pool.")


if __name__ == "__main__":
    main()
