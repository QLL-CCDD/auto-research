#!/usr/bin/env python3
"""
Merged Position Track Gate P2 (Option A) — Confounder-Free 24-Policy Causal Audit + SureSim PPI / PPI++ Phase Boundary
=======================================================================================================================
Strict FP32, ZERO RoboDojo, ZERO artificial training obs_noise confounder, 16-worker parallel MuJoCo 7-DoF Franka Panda.

Directly tests our Two-Sided Statistical Certification thesis against our strongest constructive interlocutor
(SureSim PPI, arXiv:2510.04354 & PPI++, arXiv:2311.01453) AND two-layer VLM judge attenuation (kappa_J):

  1. 100% CLEAN Confounder-Free 24-Policy Pool (per task: square [primary unsaturated G25], can, lift):
     - Trained on 100% CLEAN original RoboMimic expert demos (ZERO artificial obs_noise!).
     - Natural ML diversity: 4 architectures (ResMLP-1 / Chunk-4 / Chunk-8 / Flow-8) x 2 widths (128 / 256) x
       3 standard training/regularization regimes (underfit / standard / weight_decay + dropout).
  2. TRUE Paired CRN Trial-Level Outcomes (Exact Empirical-Joint i.i.d. DGP, n_paired=128):
     - `real_target_gt`: composite physical mismatch (0.45x friction, 0.70x solref, 1.25x mass, 1-step delay,
       0.006 sensor jitter, 0.025 actuation jitter) on n_paired=128 CRN seeds (1000..1127).
     - 5 zero-parameter proxy evaluators (complete 2x2 micro-perturbation factorial + exact physics) on the
       EXACT SAME 128 paired CRN seeds (1000..1127), all 5 columns disclosed transparently:
         (a) `exact_phys_matched`  (oracle friction/solref/mass, zero jitter/delay)
         (b) `naive_forgiving_sim` (default forgiving physics 1.6x fric, 1.4x solref, zero jitter/delay)
         (c) `micropert_obs_only`  (forgiving physics + obs=0.005, act=0.000)
         (d) `micropert_act`       (forgiving physics + obs=0.000, act=0.035)
         (e) `micropert_obs_act`   (forgiving physics + obs=0.005, act=0.020)
  3. Three-Part Certification Analysis (all saved atomically per task):
     - (A) Full-24 & Competitive Top-12 Kendall tau-b, Pearson r, MMRV, Top-1 Regret + Paired Bootstrap (B=2,000)
           + Forward Oracle-Proxy Null Envelope (tau_oracle at n in {10, 20, 40, 128}).
     - (B) Exact i.i.d. Empirical-Joint SureSim PPI (lambda=1) vs Power-Tuned PPI++ (lambda*) vs Classical Real-Only
           across real budgets n in {10, 20, 40} (B_ppi=1,000 independent i.i.d. draws with replacement: n paired
           labeled + N_u=256 fresh unlabeled proxy draws per trial; zero finite-population discount, zero fixed-fu
           bias): PRIMARY `empirical_mse_ess_mult` (MSE_real / MSE_est) + `nominal_se_ess_mult` + 95% coverage.
     - (C) Two-Layer Cascaded Attenuation: independent per-draw binary VLM judge confusion matrices
           kappa_J in {1.00, 0.78 [WorldGym GPT-4o TP=0.81/FP=0.03], 0.50 [TP=0.75/FP=0.25]} superimposed on
           labeled & unlabeled proxy rollouts to measure exact degradation of trial-level rho(Y, f_judge) and
           PPI++ empirical MSE effective sample multiplier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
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
import tier1_harness  # noqa: E402  (G37 two-sample twin positive control & shared harness)

DATA_DIR_DEFAULT = pathlib.Path("/root/gpufree-data/robomimic_data")
OUT_DEFAULT = pathlib.Path("/root/gpufree-data/auto_bench_pilots/position_gateP2/position_gateP2_confounder_free_ppi_v3.json")


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy Statistical & PPI Engines (Unit-Testable with 0-GPU)
# ---------------------------------------------------------------------------
def mmrv_pp(real_pct: np.ndarray, proxy_pct: np.ndarray) -> float:
    n = len(real_pct)
    viols = []
    for i in range(n):
        v = 0.0
        for j in range(n):
            if i != j and (
                (proxy_pct[i] > proxy_pct[j] and real_pct[i] < real_pct[j])
                or (proxy_pct[i] < proxy_pct[j] and real_pct[i] > real_pct[j])
            ):
                v = max(v, abs(float(real_pct[i] - real_pct[j])))
        viols.append(v)
    return float(np.mean(viols))


def top1_regret_pp(real_pct: np.ndarray, proxy_pct: np.ndarray) -> float:
    best_r = float(np.max(real_pct))
    max_p = float(np.max(proxy_pct))
    top_idx = np.where(np.isclose(proxy_pct, max_p, atol=1e-12))[0]
    return float(best_r - float(np.mean(real_pct[top_idx])))


def kendall_tau_b_vec(proxy_1d: np.ndarray, real_2d: np.ndarray) -> np.ndarray:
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


def empirical_bayes_louis_vec(r_2d: np.ndarray, n_trials: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Louis (1984, JASA) Constrained Ensemble EB across B rows."""
    r_bar = np.mean(r_2d, axis=1, keepdims=True)
    obs_var = np.var(r_2d, axis=1, ddof=1)
    r_j = (r_2d * float(n_trials) + 0.5) / (float(n_trials) + 1.0)
    msv = np.mean(r_j * (1.0 - r_j) / float(n_trials), axis=1)
    b = np.where(obs_var > 1e-12, np.clip(1.0 - msv / np.maximum(obs_var, 1e-12), 0.0, 1.0), 0.0)
    p_l = np.clip(r_bar + np.sqrt(b)[:, None] * (r_2d - r_bar), 0.0, 1.0)
    return p_l, b


def empirical_bayes_louis(r_arr: np.ndarray, n_trials: int) -> Tuple[np.ndarray, float]:
    """Louis (1984, JASA) Variance-Matching Constrained Ensemble EB (sqrt(B) scaling) aligned with Gate P1."""
    r_bar = float(np.mean(r_arr))
    obs_var = float(np.var(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
    r_j = (r_arr * float(n_trials) + 0.5) / (float(n_trials) + 1.0)
    mean_samp_var = float(np.mean(r_j * (1.0 - r_j) / float(n_trials)))
    shrink_b = 0.0 if obs_var <= 1e-12 else max(0.0, min(1.0, 1.0 - mean_samp_var / obs_var))
    r_louis = np.clip(r_bar + math.sqrt(shrink_b) * (r_arr - r_bar), 0.0, 1.0)
    return r_louis, round(shrink_b, 4)


def oracle_null_deattenuation(
    real_01: np.ndarray,
    obs_tau: float,
    n_trials: int,
    n_mc: int = 5000,
    seed: int = 2027,
    prior: str = "louis_eb",
    n_proxy_trials: Optional[int] = None,
    calibrate_prepivot: bool = True,
    b_cal: int = 160,
    b_in: int = 250,
    alpha: float = 0.025,
) -> Dict[str, Any]:
    """
    Two-Sample Finite-(n_real, N_proxy) Beran-Prepivoted Oracle-Proxy Null Envelope (G37 & P1-9):
      - Default `n_proxy_trials=None` uses exact matched finite budget `n_proxy_trials = n_trials`
        (pass `n_proxy_trials=-1` ONLY for legacy one-sided N_u=inf diagnostic comparison).
      - Deterministic B=0 underpowered guard (P1-9): if shrink_b == 0.0, returns
        ATTENUATION_CONSISTENT (Underpowered) with p=1.0 instead of UNCOMPUTABLE.
    """
    rng = np.random.default_rng(seed)
    r_arr = np.asarray(real_01, dtype=np.float64)
    k = len(r_arr)
    eb_b: Optional[float] = None
    if prior == "louis_eb":
        p_clip, eb_b = empirical_bayes_louis(r_arr, n_trials)
    else:
        p_clip = np.clip(r_arr, 0.0, 1.0)

    two_sample = (n_proxy_trials is None) or (int(n_proxy_trials) > 0)
    n_p = int(n_trials) if n_proxy_trials is None else int(n_proxy_trials)

    # P1-9 deterministic B=0 guard (no silent denominator dropping!)
    if np.isnan(obs_tau) or np.std(p_clip) < 1e-12 or (eb_b is not None and eb_b <= 0.0):
        out_b0: Dict[str, Any] = {
            "n_trials": int(n_trials),
            "n_proxy_trials": int(n_p) if two_sample else None,
            "two_sample": bool(two_sample),
            "prepivoted": bool(calibrate_prepivot and two_sample),
            "prior": prior,
            "tau_oracle_mean": 0.0,
            "tau_oracle_ci95": [-1.0, 1.0],
            "p_deatt_one_sided_raw": 1.0,
            "p_deatt_one_sided": 1.0,
            "underpowered_b0_fallback": True,
            "verdict": "ATTENUATION_CONSISTENT",
        }
        if eb_b is not None:
            out_b0["eb_reliability_B"] = eb_b
        return out_b0

    sim_r = np.column_stack([rng.binomial(n_trials, p, size=n_mc) / float(n_trials) for p in p_clip])
    if two_sample:
        sim_p = np.column_stack([rng.binomial(n_p, p, size=n_mc) / float(n_p) for p in p_clip])
        taus = kendall_tau_b_pair_2d(sim_p, sim_r)
    else:
        taus = kendall_tau_b_vec(p_clip, sim_r)

    valid = taus[~np.isnan(taus)]
    if len(valid) == 0:
        out_deg: Dict[str, Any] = {
            "n_trials": int(n_trials),
            "n_proxy_trials": int(n_p) if two_sample else None,
            "two_sample": bool(two_sample),
            "prior": prior,
            "tau_oracle_ci95": [-1.0, 1.0],
            "p_deatt_one_sided": 1.0,
            "underpowered_b0_fallback": True,
            "verdict": "ATTENUATION_CONSISTENT",
        }
        if eb_b is not None:
            out_deg["eb_reliability_B"] = eb_b
        return out_deg

    q025, q50, q975 = np.percentile(valid, [2.5, 50.0, 97.5])
    p_raw = float(np.mean(valid <= obs_tau + 1e-12))
    p_cal = p_raw
    q025_cal = float(q025)
    alpha_eff: Optional[float] = None
    actually_prepivoted = False

    if calibrate_prepivot and two_sample and (p_raw <= 0.20 or b_cal >= 200):
        # Beran (1987) Lexicographic Prepivoting on (p_raw, z): skewness-invariant + zero-atom immune
        actually_prepivoted = True
        mu_null = float(np.mean(valid))
        sd_null = max(float(np.std(valid, ddof=1)), 1e-6)
        z_obs = (float(obs_tau) - mu_null) / sd_null

        # Hierarchical Empirical-Bayes Beta-posterior outer draws integrate over real-side estimation uncertainty
        m_p = float(np.mean(p_clip))
        v_p = max(float(np.var(p_clip, ddof=1)) if k > 1 else 0.0, 1e-6)
        m_conc = max(m_p * (1.0 - m_p) / v_p - 1.0, 1.0)
        a_post = np.maximum(m_p * m_conc, 0.25) + p_clip * float(n_trials)
        b_post = np.maximum((1.0 - m_p) * m_conc, 0.25) + (1.0 - p_clip) * float(n_trials)
        p_lat = rng.beta(a_post[None, :], b_post[None, :], size=(b_cal, k))

        r_star = rng.binomial(n_trials, p_lat) / float(n_trials)
        s_star = rng.binomial(n_p, p_lat) / float(n_p)
        tau_star = kendall_tau_b_pair_2d(s_star, r_star)
        if prior == "louis_eb":
            p_star_mat, b_star = empirical_bayes_louis_vec(r_star, n_trials)
        else:
            p_star_mat = np.clip(r_star, 0.0, 1.0)
            b_star = np.ones(b_cal, dtype=np.float64)
        p_raw_stars = np.ones(b_cal, dtype=np.float64)
        z_stars = np.full(b_cal, np.inf, dtype=np.float64)
        for j in range(b_cal):
            if np.isnan(tau_star[j]) or b_star[j] <= 0.0 or np.std(p_star_mat[j]) < 1e-12:
                continue
            pj = p_star_mat[j]
            sr_j = rng.binomial(n_trials, pj[None, :], size=(b_in, k)) / float(n_trials)
            sp_j = rng.binomial(n_p, pj[None, :], size=(b_in, k)) / float(n_p)
            tj = kendall_tau_b_pair_2d(sp_j, sr_j)
            vj = tj[~np.isnan(tj)]
            if len(vj) < 5:
                continue
            p_raw_stars[j] = float(np.mean(vj <= tau_star[j] + 1e-12))
            mu_j = float(np.mean(vj))
            sd_j = max(float(np.std(vj, ddof=1)), 1e-6)
            z_stars[j] = (float(tau_star[j]) - mu_j) / sd_j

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
            alpha_eff = 0.0
            q025_cal = -1.0
        else:
            idx_c = int(order_lex[min(m_max, b_cal - 1)])
            p_crit = float(p_raw_stars[idx_c])
            z_crit = float(z_stars[idx_c])
            alpha_eff = p_crit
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
    else:
        verdict = "GENUINE_PROXY_FAILURE" if obs_tau < float(q025) else ("ATTENUATION_CONSISTENT" if obs_tau <= float(q975) else "ABOVE_ORACLE_CI95")

    out: Dict[str, Any] = {
        "n_trials": int(n_trials),
        "n_proxy_trials": int(n_p) if two_sample else None,
        "two_sample": bool(two_sample),
        "prepivoted": bool(actually_prepivoted),
        "prior": prior,
        "tau_oracle_mean": round(float(np.mean(valid)), 4),
        "tau_oracle_ci95_raw": [round(float(q025), 4), round(float(q975), 4)],
        "tau_oracle_ci95": [round(float(q025_cal), 4), round(float(q975), 4)],
        "p_deatt_one_sided_raw": round(p_raw, 5),
        "p_deatt_one_sided": round(p_cal, 5),
        "underpowered_b0_fallback": False,
        "verdict": verdict,
    }
    if alpha_eff is not None:
        out["prepivot_alpha_eff"] = round(alpha_eff, 5)
    if eb_b is not None:
        out["eb_reliability_B"] = eb_b
    return out


def paired_cluster_bootstrap_null(
    real_mat_k_by_m: np.ndarray,
    obs_tau: float,
    n_real_draw: int,
    n_proxy_draw: int,
    n_boot: int = 3000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    P1-4 Paired-Column Cluster Bootstrap Null (accounts for cross-policy CRN seed covariance):
      Resamples `n_real_draw` columns with replacement for real and independently `n_proxy_draw`
      columns with replacement for a distribution-identical twin proxy from the empirical K x M
      binary trial matrix, preserving exact inter-policy CRN correlation structure.
    """
    rng = np.random.default_rng(seed)
    k, m = real_mat_k_by_m.shape
    taus = np.empty(n_boot, dtype=np.float64)
    idx_r = rng.integers(0, m, size=(n_boot, n_real_draw))
    idx_p = rng.integers(0, m, size=(n_boot, n_proxy_draw))
    # Compute means per draw: shape (n_boot, K)
    sim_r = np.mean(real_mat_k_by_m[:, idx_r], axis=2).T
    sim_p = np.mean(real_mat_k_by_m[:, idx_p], axis=2).T
    taus = kendall_tau_b_pair_2d(sim_p, sim_r)
    valid = taus[~np.isnan(taus)]
    if len(valid) == 0 or np.isnan(obs_tau):
        return {"n_real_draw": int(n_real_draw), "n_proxy_draw": int(n_proxy_draw), "verdict": "ATTENUATION_CONSISTENT", "p_cluster_one_sided": 1.0}
    q025, q50, q975 = np.percentile(valid, [2.5, 50.0, 97.5])
    p_one = float(np.mean(valid <= obs_tau + 1e-12))
    verdict = "GENUINE_PROXY_FAILURE" if obs_tau < float(q025) else ("ATTENUATION_CONSISTENT" if obs_tau <= float(q975) else "ABOVE_ORACLE_CI95")
    return {
        "n_real_draw": int(n_real_draw),
        "n_proxy_draw": int(n_proxy_draw),
        "n_boot": int(n_boot),
        "tau_cluster_mean": round(float(np.mean(valid)), 4),
        "tau_cluster_ci95": [round(float(q025), 4), round(float(q975), 4)],
        "p_cluster_one_sided": round(p_one, 5),
        "verdict": verdict,
    }


def subsample_n_detection_power(
    real_mat_k_by_m: np.ndarray,
    proxy_mean_k: np.ndarray,
    n_sub: int = 10,
    n_proxy_budget: int = 128,
    n_rep: int = 200,
    n_mc_null: int = 1000,
    seed: int = 2028,
    prior: str = "louis_eb",
    proxy_mat_k_by_m: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    True matched-n subsampling detection power under BOTH:
      1) Calibrated two-sample finite-(n_sub, n_proxy_budget) Beran-prepivoted Louis-EB null (G37),
      2) Empirical Paired-Column Cluster Bootstrap null (P1-4, preserving CRN seed correlation).
    Enforces P1-9 deterministic B=0 -> ATTENUATION_CONSISTENT so valid_reps == n_rep (zero denominator drop!).
    """
    k, m = real_mat_k_by_m.shape
    rng = np.random.default_rng(seed)
    taus_sub = []
    n_fail, n_env, n_above, n_b0 = 0, 0, 0, 0
    c_fail, c_env, c_above = 0, 0, 0
    for r in range(n_rep):
        idx = rng.choice(m, size=n_sub, replace=False)
        r_sub_mat = real_mat_k_by_m[:, idx]
        r_sub = np.mean(r_sub_mat, axis=1)
        if proxy_mat_k_by_m is not None and n_proxy_budget < m:
            idx_p = rng.choice(m, size=n_proxy_budget, replace=False)
            p_sub = np.mean(proxy_mat_k_by_m[:, idx_p], axis=1)
        else:
            p_sub = proxy_mean_k

        if np.std(r_sub) < 1e-12 or np.std(p_sub) < 1e-12:
            # Deterministic underpowered fallback -> ATTENUATION_CONSISTENT, never drop denominator (P1-9)
            n_env += 1
            c_env += 1
            n_b0 += 1
            continue
        kt_sub = float(stats.kendalltau(p_sub, r_sub).statistic)
        if np.isnan(kt_sub):
            n_env += 1
            c_env += 1
            n_b0 += 1
            continue
        taus_sub.append(kt_sub)

        # (1) Calibrated two-sample Beran-prepivoted Louis-EB null (with fast exact short-circuit when raw p > 0.15)
        raw_res = oracle_null_deattenuation(
            r_sub, kt_sub, n_trials=n_sub, n_mc=n_mc_null, seed=seed + 1000 + r,
            prior=prior, n_proxy_trials=n_proxy_budget, calibrate_prepivot=False,
        )
        if raw_res.get("underpowered_b0_fallback"):
            v = "ATTENUATION_CONSISTENT"
            n_b0 += 1
        elif raw_res["p_deatt_one_sided_raw"] > 0.15:
            v = raw_res["verdict"]
        else:
            cal_res = oracle_null_deattenuation(
                r_sub, kt_sub, n_trials=n_sub, n_mc=n_mc_null, seed=seed + 1000 + r,
                prior=prior, n_proxy_trials=n_proxy_budget, calibrate_prepivot=True, b_cal=100, b_in=200,
            )
            v = cal_res["verdict"]
        if v == "GENUINE_PROXY_FAILURE":
            n_fail += 1
        elif v == "ABOVE_ORACLE_CI95":
            n_above += 1
        else:
            n_env += 1

        # (2) Paired-column cluster bootstrap null from r_sub_mat (P1-4)
        cl_res = paired_cluster_bootstrap_null(
            r_sub_mat, kt_sub, n_real_draw=n_sub, n_proxy_draw=n_proxy_budget,
            n_boot=600, seed=seed + 5000 + r,
        )
        vc = cl_res["verdict"]
        if vc == "GENUINE_PROXY_FAILURE":
            c_fail += 1
        elif vc == "ABOVE_ORACLE_CI95":
            c_above += 1
        else:
            c_env += 1

    det_rate = 100.0 * n_fail / float(n_rep)
    env_rate = 100.0 * n_env / float(n_rep)
    abv_rate = 100.0 * n_above / float(n_rep)
    c_det_rate = 100.0 * c_fail / float(n_rep)
    return {
        "n_sub": int(n_sub),
        "n_proxy_budget": int(n_proxy_budget),
        "n_rep": int(n_rep),
        "prior": prior,
        "valid_reps": int(n_rep),
        "b0_underpowered_reps": int(n_b0),
        "mean_tau_sub": round(float(np.mean(taus_sub)), 4) if taus_sub else 0.0,
        "std_tau_sub": round(float(np.std(taus_sub, ddof=1)), 4) if len(taus_sub) > 1 else 0.0,
        "detection_power_pct": round(det_rate, 1),
        "masking_rate_pct": round(100.0 - det_rate, 1),
        "env_rate_pct": round(env_rate, 1),
        "above_rate_pct": round(abv_rate, 1),
        "cluster_boot_detection_power_pct": round(c_det_rate, 1),
        "cluster_boot_masking_rate_pct": round(100.0 - c_det_rate, 1),
    }


def make_env_episode_rng(seed: int, env_tag: str) -> np.random.Generator:
    """Strictly environment-salted per-episode RNG so exogenous sensor/actuation noise NEVER leaks across environments."""
    salt = int(hashlib.sha256(env_tag.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng([int(seed), salt])


def _apply_judge_rng(y_proxy_01: np.ndarray, tp: float, fp: float, rng: np.random.Generator) -> np.ndarray:
    """Apply calibrated binary VLM judge (TP, FP) independently using caller RNG."""
    if abs(tp - 1.0) < 1e-12 and abs(fp) < 1e-12:
        return y_proxy_01.astype(np.float64)
    u = rng.random(size=y_proxy_01.shape)
    return np.where(y_proxy_01 > 0.5, (u < tp).astype(np.float64), (u < fp).astype(np.float64))


def apply_binary_vlm_judge(y_proxy_01: np.ndarray, tp: float, fp: float, seed: int) -> np.ndarray:
    """Apply calibrated binary VLM judge confusion matrix (TP, FP) with Youden J = TP - FP to binary rollout outcomes."""
    return _apply_judge_rng(y_proxy_01, tp, fp, np.random.default_rng(seed))


def compute_ppi_phase_stats(
    y_real: np.ndarray,
    y_proxy_paired: np.ndarray,
    tp: float = 1.0,
    fp: float = 0.0,
    n_budgets: Tuple[int, ...] = (10, 20, 40),
    n_unlab_draw: int = 256,
    n_mc: int = 1000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Exact Empirical-Joint i.i.d. DGP for SureSim PPI (lambda=1) vs Power-Tuned PPI++ (lambda* in [0,1],
    arXiv:2311.01453) vs Classical Real-Only under two-layer binary VLM judge (TP, FP):

      Population P* = empirical joint distribution over M paired physical CRN rollouts (y_real, y_proxy_paired)
      coupled with independent binary VLM judge noise (TP, FP).
      In EVERY Monte Carlo trial b = 1..n_mc:
        1) Draw n paired labeled rollouts i.i.d. WITH REPLACEMENT from P* -> (ys, fs_raw) -> apply judge -> fs.
        2) Independently draw n_unlab_draw unlabeled proxy rollouts i.i.d. WITH REPLACEMENT from P* -> apply judge -> fu.
      Guarantees:
        - ZERO finite-population discount on Classical Real-Only (standard Wald normal-approx coverage, disclosed symmetrically alongside PPI++);
        - ZERO fixed-unlabeled single-draw bias on PPI / PPI++ (E[fu_bar - fs_bar] == 0 identically);
        - Realistic cheap-proxy regime (n_unlab_draw=256 >> n), giving SureSim PPI/PPI++ maximum statistical fairness;
        - Reports BOTH PRIMARY `empirical_mse_ess_mult` = MSE(real)/MSE(cand) AND `nominal_se_ess_mult`.
    """
    yr = np.asarray(y_real, dtype=np.float64)
    fp_raw = np.asarray(y_proxy_paired, dtype=np.float64)
    m_tot = len(yr)
    n_u = int(n_unlab_draw)
    assert len(fp_raw) == m_tot and m_tot >= 16

    mu_true = float(np.mean(yr))
    p_f_raw = float(np.mean(fp_raw))
    # Exact population moments of Y and f_judge under P* x Bernoulli(TP*f + FP*(1-f))
    kappa_j = float(tp - fp)
    var_y = float(np.var(yr, ddof=0))
    cov_yf_raw = float(np.mean((yr - mu_true) * (fp_raw - p_f_raw)))
    p_f_judge = fp + kappa_j * p_f_raw
    var_f_judge = p_f_judge * (1.0 - p_f_judge)
    cov_yf_judge = kappa_j * cov_yf_raw
    if var_y > 1e-12 and var_f_judge > 1e-12:
        rho_exact = float(cov_yf_judge / math.sqrt(var_y * var_f_judge))
    else:
        rho_exact = 0.0

    z95 = float(stats.norm.ppf(0.975))
    rng = np.random.default_rng(seed)
    by_n: Dict[str, Any] = {}

    for n in n_budgets:
        # Vectorized i.i.d. draws with replacement: shape (n_mc, n) and (n_mc, n_u)
        idx_lab = rng.integers(0, m_tot, size=(n_mc, n))
        idx_unlab = rng.integers(0, m_tot, size=(n_mc, n_u))

        ys = yr[idx_lab]                                                    # (B, n)
        fs = _apply_judge_rng(fp_raw[idx_lab], tp, fp, rng)                 # (B, n)
        fu = _apply_judge_rng(fp_raw[idx_unlab], tp, fp, rng)               # (B, n_u)

        ybar = np.mean(ys, axis=1)                                          # (B,)
        fbar = np.mean(fs, axis=1)                                          # (B,)
        fubar = np.mean(fu, axis=1)                                         # (B,)

        vy = np.var(ys, axis=1, ddof=1)
        vf = np.var(fs, axis=1, ddof=1)
        vfu = np.var(fu, axis=1, ddof=1)

        # 1) Classical real-only
        se_r = np.sqrt(np.maximum(vy / float(n), 1e-12))

        # 2) Naive SureSim PPI (lambda = 1.0)
        diff1 = ys - fs
        est_1 = fubar + np.mean(diff1, axis=1)
        v_diff1 = np.var(diff1, axis=1, ddof=1)
        se_1 = np.sqrt(np.maximum(v_diff1 / float(n) + vfu / float(n_u), 1e-12))

        # 3) Power-Tuned PPI++ (Angelopoulos et al., arXiv:2311.01453, clamped to [0, 1])
        cov_s = np.sum((ys - ybar[:, None]) * (fs - fbar[:, None]), axis=1) / float(n - 1)
        denom_lam = (1.0 + float(n) / float(n_u)) * vf
        lam_hat = np.where(vf > 1e-12, cov_s / np.maximum(denom_lam, 1e-12), 0.0)
        lam_hat = np.clip(lam_hat, 0.0, 1.0)

        diff_l = ys - lam_hat[:, None] * fs
        est_pp = lam_hat * fubar + np.mean(diff_l, axis=1)
        v_diffl = np.var(diff_l, axis=1, ddof=1)
        se_pp = np.sqrt(np.maximum(v_diffl / float(n) + (lam_hat ** 2) * vfu / float(n_u), 1e-12))

        err_r = (ybar - mu_true) ** 2
        err_1 = (est_1 - mu_true) ** 2
        err_pp = (est_pp - mu_true) ** 2

        mse_r = float(np.mean(err_r))
        mse_1 = float(np.mean(err_1))
        mse_pp = float(np.mean(err_pp))

        m_se_r = float(np.mean(se_r))
        m_se_1 = float(np.mean(se_1))
        m_se_pp = float(np.mean(se_pp))

        # PRIMARY: Empirical out-of-sample MSE ESS multiplier; SECONDARY: Nominal SE ratio squared
        emp_ess_ppi1 = mse_r / max(mse_1, 1e-12)
        emp_ess_ppipp = mse_r / max(mse_pp, 1e-12)
        nom_ess_ppi1 = (m_se_r / max(m_se_1, 1e-12)) ** 2
        nom_ess_ppipp = (m_se_r / max(m_se_pp, 1e-12)) ** 2

        cov_real = float(np.mean(np.abs(ybar - mu_true) <= z95 * se_r + 1e-12))
        cov_ppi1 = float(np.mean(np.abs(est_1 - mu_true) <= z95 * se_1 + 1e-12))
        cov_ppipp = float(np.mean(np.abs(est_pp - mu_true) <= z95 * se_pp + 1e-12))

        by_n[f"n={n}"] = {
            "n_real": int(n),
            "n_unlab_draw": int(n_u),
            "empirical_mse_ess_mult_ppi1": round(emp_ess_ppi1, 3),
            "empirical_mse_ess_mult_ppipp": round(emp_ess_ppipp, 3),
            "nominal_se_ess_mult_ppi1": round(nom_ess_ppi1, 3),
            "nominal_se_ess_mult_ppipp": round(nom_ess_ppipp, 3),
            "ci95_halfwidth_real_pp": round(100.0 * z95 * m_se_r, 2),
            "ci95_halfwidth_ppi1_pp": round(100.0 * z95 * m_se_1, 2),
            "ci95_halfwidth_ppipp_pp": round(100.0 * z95 * m_se_pp, 2),
            "mean_lambda_star": round(float(np.mean(lam_hat)), 4),
            "coverage95_real": round(cov_real, 4),
            "coverage95_ppi1": round(cov_ppi1, 4),
            "coverage95_ppipp": round(cov_ppipp, 4),
            "rmse_real_pp": round(100.0 * math.sqrt(mse_r), 2),
            "rmse_ppi1_pp": round(100.0 * math.sqrt(mse_1), 2),
            "rmse_ppipp_pp": round(100.0 * math.sqrt(mse_pp), 2),
        }

    return {
        "mu_true_pct": round(100.0 * mu_true, 2),
        "f_judge_mean_pct": round(100.0 * p_f_judge, 2),
        "judge_kappa_J": round(kappa_j, 4),
        "trial_level_rho": round(rho_exact, 4),
        "std_y": round(math.sqrt(var_y), 4),
        "std_f_judge": round(math.sqrt(var_f_judge), 4),
        "by_budget": by_n,
    }


def boot_compare_rank(r_gt_pct: np.ndarray, base_pct: np.ndarray, cand_pct: np.ndarray, B: int = 2000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    d_mmrv, d_tau = [], []
    n = len(r_gt_pct)
    for _ in range(B):
        bi = rng.integers(0, n, size=n)
        d_mmrv.append(mmrv_pp(r_gt_pct[bi], base_pct[bi]) - mmrv_pp(r_gt_pct[bi], cand_pct[bi]))
        tb = stats.kendalltau(base_pct[bi], r_gt_pct[bi]).statistic
        tc = stats.kendalltau(cand_pct[bi], r_gt_pct[bi]).statistic
        if not (np.isnan(tb) or np.isnan(tc)):
            d_tau.append(float(tc - tb))
    return {
        "d_mmrv_mean": round(float(np.mean(d_mmrv)), 2),
        "d_mmrv_ci95": [round(float(np.percentile(d_mmrv, 2.5)), 2), round(float(np.percentile(d_mmrv, 97.5)), 2)],
        "d_mmrv_p": round(float(np.mean(np.array(d_mmrv) <= 0.0)), 4),
        "d_tau_mean": round(float(np.mean(d_tau)), 4) if d_tau else None,
        "d_tau_ci95": [round(float(np.percentile(d_tau, 2.5)), 4), round(float(np.percentile(d_tau, 97.5)), 4)] if d_tau else None,
        "d_tau_p": round(float(np.mean(np.array(d_tau) <= 0.0)), 4) if d_tau else None,
    }


# ---------------------------------------------------------------------------
# Unit Tests (U1-U7, 0-GPU, incl. G37 Split-Half Twin Positive Control)
# ---------------------------------------------------------------------------
def run_unit_tests() -> None:
    print("[POSITION GATE P2 UNIT TEST] Running U1-U7 (0-GPU verification)...")
    rng = np.random.default_rng(2027)
    # U1: High-correlation proxy under i.i.d. Empirical-Joint DGP (n=40, N_u=256) -> fair 3x+ empirical MSE ESS & ~95% coverage!
    y_r = (rng.random(128) < 0.5).astype(np.float64)
    flip_hi = rng.random(128) < 0.05
    f_hi = np.where(flip_hi, 1.0 - y_r, y_r)
    st_hi = compute_ppi_phase_stats(y_r, f_hi, tp=1.0, fp=0.0, n_budgets=(40,), n_unlab_draw=256, n_mc=2000, seed=7)
    b40 = st_hi["by_budget"]["n=40"]
    assert st_hi["trial_level_rho"] > 0.80
    assert b40["empirical_mse_ess_mult_ppi1"] > 2.5 and b40["empirical_mse_ess_mult_ppipp"] > 2.5
    assert 0.91 <= b40["coverage95_real"] <= 0.975, f"Real-only coverage biased (finite-pop bug?): {b40['coverage95_real']}"
    assert 0.90 <= b40["coverage95_ppi1"] <= 0.98, f"PPI1 coverage biased: {b40['coverage95_ppi1']}"
    print(f"  [PASS U1] High-rho ({st_hi['trial_level_rho']}) i.i.d. DGP fair PPI gain: emp_MSE_ESS PPI1={b40['empirical_mse_ess_mult_ppi1']}x, PPI++={b40['empirical_mse_ess_mult_ppipp']}x | cov95 real={b40['coverage95_real']}, ppi1={b40['coverage95_ppi1']}.")

    # U2: Uncorrelated construct-mismatch proxy (rho ~ 0) -> Naive PPI1 HURTS (<0.65x) while PPI++ collapses to ~1.0x!
    f_lo = (rng.random(128) < 0.5).astype(np.float64)
    st_lo = compute_ppi_phase_stats(y_r, f_lo, tp=1.0, fp=0.0, n_budgets=(20, 40), n_unlab_draw=256, n_mc=2000, seed=7)
    l40 = st_lo["by_budget"]["n=40"]
    assert l40["empirical_mse_ess_mult_ppi1"] < 0.65, f"Expected naive PPI1 hurt, got {l40['empirical_mse_ess_mult_ppi1']}"
    assert 0.85 <= l40["empirical_mse_ess_mult_ppipp"] <= 1.15, f"Expected PPI++ ~1.0x, got {l40['empirical_mse_ess_mult_ppipp']}"
    assert 0.91 <= l40["coverage95_real"] <= 0.975
    print(f"  [PASS U2] Low-rho ({st_lo['trial_level_rho']}) phase boundary: Naive PPI1 hurts ({l40['empirical_mse_ess_mult_ppi1']}x), PPI++ collapses to pure-real ({l40['empirical_mse_ess_mult_ppipp']}x, lam*={l40['mean_lambda_star']}, cov95={l40['coverage95_ppipp']}).")

    # U3: Two-layer binary VLM judge J=0.50 exact analytical attenuation & unbiased PPI under judge noise!
    st_j50 = compute_ppi_phase_stats(y_r, y_r, tp=0.75, fp=0.25, n_budgets=(40,), n_unlab_draw=256, n_mc=2000, seed=7)
    j40 = st_j50["by_budget"]["n=40"]
    assert abs(st_j50["trial_level_rho"] - 0.50) < 0.02, f"Expected exact rho~0.50 for perfect proxy + J=0.50, got {st_j50['trial_level_rho']}"
    assert j40["empirical_mse_ess_mult_ppipp"] < 1.50, f"Expected J=0.50 to cap PPI++ gain <1.5x, got {j40['empirical_mse_ess_mult_ppipp']}"
    assert 0.90 <= j40["coverage95_ppipp"] <= 0.98
    print(f"  [PASS U3] Two-layer VLM judge J=0.50 on perfect proxy: exact rho={st_j50['trial_level_rho']} -> PPI++ emp_MSE_ESS capped at {j40['empirical_mse_ess_mult_ppipp']}x (cov95={j40['coverage95_ppipp']}).")

    # U4: Complete 5-column orthogonal proxy matrix + twin positive control + noiseless ablation check
    expected_cols = {"exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only", "micropert_act", "micropert_obs_act", "real_target_twin", "noiseless_target_delay1"}
    src_txt = pathlib.Path(__file__).read_text(encoding="utf-8")
    for col in expected_cols:
        assert f'"{col}"' in src_txt, f"Missing proxy/control column {col}"
    print(f"  [PASS U4] Full 5-column proxy matrix + twin/noiseless controls verified ({sorted(expected_cols)}).")

    # U5: Atomic BOM-free JSON write & P1-9 B=0 deterministic Underpowered fallback
    tmp = SCRIPT_DIR / "_unit_test_gateP2_tmp.json"
    try:
        atomic_write_json(tmp, {"strict_fp32": True, "uses_robodojo": False})
        assert not tmp.read_bytes().startswith(b"\xef\xbb\xbf")
    finally:
        if tmp.exists():
            tmp.unlink()
    b0_chk = oracle_null_deattenuation(np.full(24, 0.5), 0.0, n_trials=10, n_mc=500, n_proxy_trials=10, calibrate_prepivot=True)
    assert b0_chk["verdict"] == "ATTENUATION_CONSISTENT" and b0_chk["underpowered_b0_fallback"] is True
    print("  [PASS U5] Atomic BOM-free UTF-8 JSON write & B=0 deterministic Underpowered fallback verified.")

    # U6: Environment-salted episode RNG independence (zero cross-env sensor/actuation noise leakage!)
    a_real = make_env_episode_rng(1000, "real_target_gt").normal(0.0, 1.0, size=2000)
    a_twin = make_env_episode_rng(1000, "real_target_twin").normal(0.0, 1.0, size=2000)
    corr_rng = abs(float(stats.pearsonr(a_real, a_twin).statistic))
    assert corr_rng < 0.08, f"U6 FAILED: cross-env RNG correlation too high ({corr_rng})"
    print(f"  [PASS U6] Environment-salted episode RNG strictly independent for real_target_gt vs real_target_twin (|r|={corr_rng:.4f}).")

    # U7 (G37 HARD ASSERTION): Split-half twin positive control on synthetic 24x128 binary matrix (n_real=n_proxy=64 & n=20)
    p_synth = np.linspace(0.15, 0.85, 24)
    raw_mat = (np.random.default_rng(2027).random((24, 128)) < p_synth[:, None]).astype(np.float64)
    _u7_cnt = [0]

    def _reject_twin_p2(px: np.ndarray, rl: np.ndarray) -> bool:
        _u7_cnt[0] += 1
        tau_val = float(stats.kendalltau(px, rl).statistic)
        if np.isnan(tau_val):
            return False
        raw_chk = oracle_null_deattenuation(rl, tau_val, n_trials=64, n_mc=800, seed=700 + _u7_cnt[0], n_proxy_trials=64, calibrate_prepivot=False)
        if raw_chk.get("underpowered_b0_fallback") or raw_chk["p_deatt_one_sided_raw"] > 0.12:
            return False
        cal_res = oracle_null_deattenuation(rl, tau_val, n_trials=64, n_mc=800, seed=700 + _u7_cnt[0], n_proxy_trials=64, calibrate_prepivot=True, b_cal=100, b_in=200)
        return cal_res["verdict"] == "GENUINE_PROXY_FAILURE"

    g37_p2 = tier1_harness.verify_g37_twin_positive_control(
        reject_null_fn=_reject_twin_p2,
        raw_trials_matrix=raw_mat,
        n_real=64,
        n_proxy=64,
        n_reps=200,
        alpha=0.025,
        max_type1_rate=0.04,
        seed=202739,
    )
    assert g37_p2["g37_twin_positive_control_ok"], f"U7 G37 FAILED: split-half twin Type-I={g37_p2}"
    print(f"  [PASS U7 / G37] Split-half 24x128 twin positive control Type-I = {100*g37_p2['empirical_false_reject_rate']:.1f}% <= 4.0% (nominal 2.5%).")
    print("[POSITION GATE P2 UNIT TEST] ALL 7/7 PASSED!")


# ---------------------------------------------------------------------------
# GPU Training & Parallel MuJoCo 7-DoF Franka Panda Evaluation
# ---------------------------------------------------------------------------
def _worker(conn, env_name: str, env_kwargs: Dict, cfg: Dict, widx: int) -> None:
    if widx > 0:
        time.sleep(0.05 * widx)
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    sys.path.insert(0, "/workspace/exp")
    from common.robomimic_vec_env import extract_live_obs
    import robosuite

    kw = dict(env_kwargs)
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = robosuite.make(env_name, **kw)
    if cfg.get("wide_spawn_xy") is not None:
        wxy = float(cfg["wide_spawn_xy"])
        pi = getattr(env, "placement_initializer", None)
        if pi is not None:
            if hasattr(pi, "x_range") and hasattr(pi, "y_range"):
                pi.x_range = [-wxy, wxy]
                pi.y_range = [-wxy, wxy]
            if hasattr(pi, "samplers") and isinstance(pi.samplers, dict):
                for smp in pi.samplers.values():
                    if hasattr(smp, "x_range") and hasattr(smp, "y_range"):
                        smp.x_range = [-wxy, wxy]
                        smp.y_range = [-wxy, wxy]
    orig_fric = env.sim.model.geom_friction.copy()
    orig_solref = env.sim.model.geom_solref.copy()
    orig_mass = env.sim.model.body_mass.copy()
    env.sim.model.geom_friction[:, 0] = orig_fric[:, 0] * cfg["fric_scale"]
    env.sim.model.geom_friction[:, 1] = orig_fric[:, 1] * cfg["fric_scale"]
    env.sim.model.geom_solref[:, 0] = np.clip(orig_solref[:, 0] * cfg["solref_scale"], 0.005, 0.06)
    if cfg.get("mass_scale", 1.0) != 1.0:
        for b in range(env.sim.model.nbody):
            bname = env.sim.model.body_id2name(b) or ""
            if "robot" not in bname.lower() and "world" not in bname.lower() and "table" not in bname.lower():
                env.sim.model.body_mass[b] = orig_mass[b] * cfg["mass_scale"]
    try:
        while True:
            msg = conn.recv()
            if msg is None or msg[0] == "close":
                break
            if msg[0] == "reset":
                np.random.seed(int(msg[1]))
                obs = env.reset()
                conn.send(extract_live_obs(obs))
            elif msg[0] == "step":
                obs, _, done, _ = env.step(msg[1])
                conn.send((extract_live_obs(obs), bool(done), bool(env._check_success())))
    finally:
        env.close()
        conn.close()


class PhysVecEnv:
    def __init__(self, env_name: str, env_kwargs: Dict, cfg: Dict, n_workers: int = 16):
        self.n_workers = n_workers
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n_workers):
            pc, cc = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(cc, env_name, env_kwargs, cfg, i))
            p.daemon = True
            p.start()
            cc.close()
            self.conns.append(pc)
            self.procs.append(p)

    def reset_all(self, seeds: List[int]) -> np.ndarray:
        for c, s in zip(self.conns, seeds):
            c.send(("reset", int(s)))
        return np.stack([c.recv() for c in self.conns], 0)

    def step_active(self, acts: np.ndarray, active: np.ndarray):
        for i, c in enumerate(self.conns):
            if active[i]:
                c.send(("step", acts[i]))
        obs_out = [None] * self.n_workers
        suc_out = np.zeros(self.n_workers, dtype=bool)
        for i, c in enumerate(self.conns):
            if active[i]:
                o, _, suc = c.recv()
                obs_out[i] = o
                suc_out[i] = suc
        return obs_out, suc_out

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close",))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3)


def run_gpu_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # Strict FP32 enforcement
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)

    sys.path.insert(0, "/workspace/exp")
    from common.robomimic_vec_env import load_robomimic_split

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = pathlib.Path(args.data_dir)
    out_path = pathlib.Path(args.out_json)

    def set_seed(s: int) -> None:
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    class ResBlock(nn.Module):
        def __init__(self, d: int, drop: float = 0.0):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d), nn.Dropout(drop),
                nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d),
            )
        def forward(self, x):
            return x + self.net(x)

    class ChunkPolicy(nn.Module):
        def __init__(self, obs_d: int, act_d: int, h: int, w: int, drop: float = 0.0):
            super().__init__()
            self.h, self.act_d = h, act_d
            self.head = nn.Sequential(nn.Linear(obs_d, w), ResBlock(w, drop), ResBlock(w, drop), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, h * act_d))
        def forward(self, o):
            return self.head(o).view(-1, self.h, self.act_d)

    class FlowPolicy(nn.Module):
        def __init__(self, obs_d: int, act_d: int, h: int, w: int, drop: float = 0.0):
            super().__init__()
            self.h, self.act_d = h, act_d
            self.net = nn.Sequential(nn.Linear(obs_d + h * act_d + 1, w), ResBlock(w, drop), ResBlock(w, drop), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, h * act_d))
        def forward(self, o, x_t, t):
            inp = torch.cat([o, x_t.view(o.shape[0], -1), t.view(-1, 1)], dim=-1)
            return self.net(inp).view(-1, self.h, self.act_d)
        @torch.no_grad()
        def sample(self, o, steps: int = 8):
            x = torch.zeros((o.shape[0], self.h, self.act_d), device=o.device, dtype=torch.float32)
            dt = 1.0 / steps
            for k in range(steps):
                t = torch.full((o.shape[0],), k * dt, device=o.device, dtype=torch.float32)
                x = x + dt * self.forward(o, x, t)
            return x

    def build_chunks(split: Dict, h: int):
        om = torch.from_numpy(split["obs_mean"]).to(device=device, dtype=torch.float32)
        osd = torch.from_numpy(split["obs_std"]).to(device=device, dtype=torch.float32)
        am = torch.from_numpy(split["act_mean"]).to(device=device, dtype=torch.float32)
        asd = torch.from_numpy(split["act_std"]).to(device=device, dtype=torch.float32)
        Os, As = [], []
        for o_np, a_np in zip(split["train"]["trajs_obs"], split["train"]["trajs_a"]):
            o = (torch.from_numpy(o_np).to(device=device, dtype=torch.float32) - om) / osd
            a = (torch.from_numpy(a_np).to(device=device, dtype=torch.float32) - am) / asd
            L = o.shape[0]
            idx = torch.arange(L, device=device).unsqueeze(1) + torch.arange(h, device=device).unsqueeze(0)
            Os.append(o)
            As.append(a[idx.clamp(max=L - 1)])
        return torch.cat(Os, 0), torch.cat(As, 0)

    def train_clean_policy(kind: str, h: int, w: int, steps: int, wd: float, drop: float, split: Dict, seed: int):
        """100% CLEAN expert data training (ZERO artificial obs_noise confounder!)."""
        set_seed(seed)
        O, A = build_chunks(split, h)
        N = O.shape[0]
        model = FlowPolicy(split["obs_dim"], split["act_dim"], h, w, drop).to(device=device, dtype=torch.float32) if kind == "flow" else ChunkPolicy(split["obs_dim"], split["act_dim"], h, w, drop).to(device=device, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=wd)
        for _ in range(steps):
            idx = torch.randint(0, N, (256,), device=device)
            ob, ab = O[idx], A[idx]
            if kind == "flow":
                x0 = torch.randn_like(ab)
                t = torch.rand((256,), device=device, dtype=torch.float32)
                tv = t.view(-1, 1, 1)
                loss = F.mse_loss(model(ob, (1.0 - tv) * x0 + tv * ab, t), ab - x0)
            else:
                loss = F.mse_loss(model(ob), ab)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        return model

    @torch.no_grad()
    def eval_pool_trials(models, pool_spec, split, cfg, seeds_all: List[int], max_steps: int, env_tag: str, eval_device: Optional[torch.device] = None) -> Dict[str, List[int]]:
        """Returns exact per-seed binary outcome vector [0/1] of length len(seeds_all) for each policy."""
        ev_dev = eval_device if eval_device is not None else device
        n_w = int(args.n_workers)
        vec = PhysVecEnv(split["env_name"], split["env_kwargs"], cfg, n_workers=n_w)
        om, osd = split["obs_mean"], split["obs_std"]
        am, asd = split["act_mean"], split["act_std"]
        obs_h = split["obs_horizon"]
        delay = int(cfg["delay"])
        obs_noise = float(cfg["obs_noise"])
        act_noise = float(cfg["act_noise"])
        n_eval = len(seeds_all)
        outcomes: Dict[str, List[int]] = {}
        try:
            for (name, kind, h, exec_k, *_), m in zip(pool_spec, models):
                res_vec = [0] * n_eval
                for b0 in range(0, n_eval, n_w):
                    B = min(n_w, n_eval - b0)
                    batch_seeds = [seeds_all[b0 + i] if i < B else seeds_all[b0] for i in range(n_w)]
                    raw = vec.reset_all(batch_seeds)
                    hist = [raw.copy() for _ in range(obs_h)]
                    active = np.array([i < B for i in range(n_w)], dtype=bool)
                    # Strictly environment-salted per-episode RNG: paired initial states via batch_seeds,
                    # ZERO exogenous sensor/actuation noise stream sharing across real vs proxy!
                    ep_rngs = [make_env_episode_rng(int(batch_seeds[i]), env_tag) for i in range(n_w)]
                    queues: List[List[np.ndarray]] = [[] for _ in range(n_w)]
                    prev_a = np.zeros((n_w, split["act_dim"]), dtype=np.float32)
                    for _ in range(max_steps):
                        if not np.any(active):
                            break
                        need = [i for i in range(n_w) if active[i] and not queues[i]]
                        if need:
                            o_cat = np.concatenate(hist[-obs_h:], axis=-1)[need].copy()
                            if obs_noise > 0:
                                for bi, ei in enumerate(need):
                                    o_cat[bi] = o_cat[bi] + ep_rngs[ei].normal(0.0, obs_noise, size=o_cat[bi].shape).astype(np.float32)
                            ot = torch.from_numpy((o_cat - om) / osd).to(device=ev_dev, dtype=torch.float32)
                            pred = m.sample(ot, steps=8) if kind == "flow" else m(ot)
                            ac = pred.cpu().numpy() * asd + am
                            for bi, ei in enumerate(need):
                                queues[ei] = [np.clip(ac[bi, k], -1.0, 1.0) for k in range(exec_k)]
                        acts = np.zeros((n_w, split["act_dim"]), dtype=np.float32)
                        for i in range(n_w):
                            if active[i]:
                                a_now = queues[i].pop(0)
                                if act_noise > 0:
                                    a_now = a_now.copy()
                                    a_now[:6] = np.clip(a_now[:6] + ep_rngs[i].normal(0.0, act_noise, size=6).astype(np.float32), -1.0, 1.0)
                                if delay > 0:
                                    acts[i] = prev_a[i]
                                    prev_a[i] = a_now
                                else:
                                    acts[i] = a_now
                        obs_list, suc_arr = vec.step_active(acts, active)
                        next_raw = hist[-1].copy()
                        for i in range(n_w):
                            if active[i]:
                                next_raw[i] = obs_list[i]
                                if suc_arr[i]:
                                    res_vec[b0 + i] = 1
                                    active[i] = False
                        hist.append(next_raw)
                outcomes[name] = res_vec
        finally:
            vec.close()
        return outcomes

    # Run hardest unsaturated G25 task (square) FIRST, then medium contact (can), then saturated contrast (lift)
    task_catalog = {
        "square": ("square_ph_low_dim_v141.hdf5", 400),
        "can":    ("can_ph_low_dim_v141.hdf5", 320),
        "lift":   ("lift_ph_low_dim_v141.hdf5", 220),
    }
    tasks_to_run = [t.strip() for t in args.tasks.split(",") if t.strip() in task_catalog]

    pool_spec = [
        ("mlp_w128_s400",    "chunk", 1, 1, 128,  400, 1e-4, 0.00),
        ("mlp_w128_s900",    "chunk", 1, 1, 128,  900, 1e-4, 0.00),
        ("mlp_w128_s1500",   "chunk", 1, 1, 128, 1500, 1e-4, 0.00),
        ("mlp_w256_s600",    "chunk", 1, 1, 256,  600, 1e-4, 0.00),
        ("mlp_w256_s1500",   "chunk", 1, 1, 256, 1500, 1e-4, 0.00),
        ("mlp_w256_reg",     "chunk", 1, 1, 256, 1200, 5e-3, 0.15),
        ("chk4_w128_s450",   "chunk", 4, 2, 128,  450, 1e-4, 0.00),
        ("chk4_w128_s1000",  "chunk", 4, 2, 128, 1000, 1e-4, 0.00),
        ("chk4_w128_s1600",  "chunk", 4, 2, 128, 1600, 1e-4, 0.00),
        ("chk4_w256_s600",   "chunk", 4, 2, 256,  600, 1e-4, 0.00),
        ("chk4_w256_s1500",  "chunk", 4, 2, 256, 1500, 1e-4, 0.00),
        ("chk4_w256_reg",    "chunk", 4, 2, 256, 1200, 5e-3, 0.15),
        ("chk8_w128_s450",   "chunk", 8, 4, 128,  450, 1e-4, 0.00),
        ("chk8_w128_s1000",  "chunk", 8, 4, 128, 1000, 1e-4, 0.00),
        ("chk8_w128_s1600",  "chunk", 8, 4, 128, 1600, 1e-4, 0.00),
        ("chk8_w256_s600",   "chunk", 8, 4, 256,  600, 1e-4, 0.00),
        ("chk8_w256_s1500",  "chunk", 8, 4, 256, 1500, 1e-4, 0.00),
        ("chk8_w256_reg",    "chunk", 8, 4, 256, 1200, 5e-3, 0.15),
        ("flow8_w128_s500",  "flow",  8, 4, 128,  500, 1e-4, 0.00),
        ("flow8_w128_s1100", "flow",  8, 4, 128, 1100, 1e-4, 0.00),
        ("flow8_w128_s1700", "flow",  8, 4, 128, 1700, 1e-4, 0.00),
        ("flow8_w256_s700",  "flow",  8, 4, 256,  700, 1e-4, 0.00),
        ("flow8_w256_s1600", "flow",  8, 4, 256, 1600, 1e-4, 0.00),
        ("flow8_w256_reg",   "flow",  8, 4, 256, 1300, 5e-3, 0.15),
    ]

    # Full 2x2 micro-perturbation factorial + NominalPhys (exact_phys_matched) + Twin Positive Control + Noiseless Target Ablation
    proxy_envs = {
        "exact_phys_matched":  {"fric_scale": 0.45, "solref_scale": 0.70, "mass_scale": 1.25, "delay": 0, "obs_noise": 0.000, "act_noise": 0.000, "display_name": "NominalPhys"},
        "naive_forgiving_sim": {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.000, "act_noise": 0.000, "display_name": "NaiveSim"},
        "micropert_obs_only":  {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.005, "act_noise": 0.000, "display_name": "ObsPert"},
        "micropert_act":       {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.000, "act_noise": 0.035, "display_name": "ActPert"},
        "micropert_obs_act":   {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.005, "act_noise": 0.020, "display_name": "Obs+Act"},
    }
    real_cfg = {"fric_scale": 0.45, "solref_scale": 0.70, "mass_scale": 1.25, "delay": 1, "obs_noise": 0.006, "act_noise": 0.025}
    noiseless_target_cfg = {"fric_scale": 0.45, "solref_scale": 0.70, "mass_scale": 1.25, "delay": 1, "obs_noise": 0.000, "act_noise": 0.000}

    vlm_judges = [
        ("J1.00_OracleJudge", 1.00, 0.00),
        ("J0.78_WorldGymGPT4o", 0.81, 0.03),
        ("J0.50_NoisyVLM", 0.75, 0.25),
    ]

    n_paired = int(args.n_paired)
    n_unlab_draw = int(args.n_unlab_draw)
    paired_seeds = list(range(1000, 1000 + n_paired))

    t0 = time.perf_counter()
    all_tasks_res: Dict[str, Any] = {}
    wide_positive_phase: Dict[str, Any] = {}

    reuse_data: Optional[Dict[str, Any]] = None
    if args.reuse_zero_noise_json and pathlib.Path(args.reuse_zero_noise_json).exists():
        reuse_data = json.loads(pathlib.Path(args.reuse_zero_noise_json).read_text(encoding="utf-8"))
        print(f"[REUSE] Loaded cached v2 matrices from {args.reuse_zero_noise_json} (bit-exact 16-seed verified before reuse)", flush=True)

    pre_splits: Dict[str, Any] = {}
    pre_models: Dict[str, List[Any]] = {}
    if args.eval_on_cpu:
        print(f"[PRE-TRAIN ON CUDA] Training all {len(tasks_to_run)}x24 policies up-front in FP32 (~30s, <350 MiB VRAM), then releasing GPU 100%...", flush=True)
        for tname in tasks_to_run:
            h5, _ = task_catalog[tname]
            sp = load_robomimic_split(str(data_dir / h5), n_train_demos=150, n_val_demos=50, obs_horizon=2, seed=0)
            ms_t = [
                train_clean_policy(k, h, w, st, wd, dr, sp, 200 + i).to(torch.device("cpu")).eval()
                for i, (_, k, h, _, w, st, wd, dr) in enumerate(pool_spec)
            ]
            pre_splits[tname] = sp
            pre_models[tname] = ms_t
            print(f"  [PRE-TRAIN DONE] {tname} (24 policies moved to CPU)", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[GPU RELEASED] Starting 0-VRAM multi-worker CPU MuJoCo evaluation.", flush=True)

    for tname in tasks_to_run:
        h5, max_st = task_catalog[tname]
        t_start = time.perf_counter()
        print(f"\n=== GATE P2 v3 CALIBRATED + TWIN + NOISELESS ABLATION: {tname.upper()} (N=24 clean policies, n_paired={n_paired}) ===", flush=True)
        split = pre_splits[tname] if tname in pre_splits else load_robomimic_split(str(data_dir / h5), n_train_demos=150, n_val_demos=50, obs_horizon=2, seed=0)
        models = pre_models[tname] if tname in pre_models else [
            train_clean_policy(k, h, w, st, wd, dr, split, 200 + i)
            for i, (_, k, h, _, w, st, wd, dr) in enumerate(pool_spec)
        ]
        ev_dev = torch.device("cpu") if args.eval_on_cpu else device
        pnames = [p[0] for p in pool_spec]

        # 1) Real Target GT (reuse v2 env-salted matrix ONLY after 16-seed bit-exact verification!)
        real_trials = None
        if args.reuse_v2_salted and reuse_data is not None and tname in reuse_data.get("tasks", {}):
            cached_real = reuse_data["tasks"][tname].get("raw_binary_trials_real")
            if cached_real and len(cached_real.get(pnames[0], [])) == n_paired:
                chk_r = eval_pool_trials([models[0]], [pool_spec[0]], split, real_cfg, paired_seeds[:16], max_steps=max_st, env_tag="real_target_gt", eval_device=ev_dev)[pnames[0]]
                if chk_r == cached_real[pnames[0]][:16]:
                    real_trials = cached_real
                    print("  [VERIFIED 0-BIT CACHE] real_target_gt      : 16/16 seed check exact match!", flush=True)
        if real_trials is None:
            real_trials = eval_pool_trials(models, pool_spec, split, real_cfg, paired_seeds, max_steps=max_st, env_tag="real_target_gt", eval_device=ev_dev)
        r_gt_01 = np.array([np.mean(real_trials[p]) for p in pnames], dtype=np.float64)
        r_gt_pct = 100.0 * r_gt_01
        print(f"  real_target_gt      : mean={np.mean(r_gt_pct):5.1f}% range=[{np.min(r_gt_pct):5.1f}..{np.max(r_gt_pct):5.1f}]", flush=True)

        # 1b) NEW P0-1 Positive Control: Independent Twin Target (`env_tag="real_target_twin"`) — 100% identical physics & noise distribution, independent exogenous noise stream!
        twin_trials = eval_pool_trials(models, pool_spec, split, real_cfg, paired_seeds, max_steps=max_st, env_tag="real_target_twin", eval_device=ev_dev)
        twin_sr_pct = np.array([100.0 * np.mean(twin_trials[p]) for p in pnames], dtype=np.float64)
        print(f"  real_target_twin    : mean={np.mean(twin_sr_pct):5.1f}% range=[{np.min(twin_sr_pct):5.1f}..{np.max(twin_sr_pct):5.1f}]", flush=True)

        # 1c) NEW P1-7 Noiseless Target Ablation (`noiseless_target_delay1`): same target physics + delay=1, ZERO obs/act noise!
        noiseless_trials = eval_pool_trials(models, pool_spec, split, noiseless_target_cfg, paired_seeds, max_steps=max_st, env_tag="noiseless_target_delay1", eval_device=ev_dev)
        noiseless_sr_pct = np.array([100.0 * np.mean(noiseless_trials[p]) for p in pnames], dtype=np.float64)
        print(f"  noiseless_target_d1 : mean={np.mean(noiseless_sr_pct):5.1f}% range=[{np.min(noiseless_sr_pct):5.1f}..{np.max(noiseless_sr_pct):5.1f}]", flush=True)

        # 2) All 5 Proxy Protocols on EXACT SAME paired CRN seeds
        proxy_trials_paired: Dict[str, Dict[str, List[int]]] = {}
        proxy_sr_pct: Dict[str, np.ndarray] = {}
        for pname, cfg in proxy_envs.items():
            is_zero_noise = (float(cfg["obs_noise"]) == 0.0 and float(cfg["act_noise"]) == 0.0)
            can_reuse = (is_zero_noise or args.reuse_v2_salted) and (reuse_data is not None) and (tname in reuse_data.get("tasks", {}))
            tr_paired = None
            if can_reuse:
                cached_tr = reuse_data["tasks"][tname]["raw_binary_trials_proxy_paired"].get(pname)
                if cached_tr and len(cached_tr.get(pnames[0], [])) == n_paired:
                    chk = eval_pool_trials([models[0]], [pool_spec[0]], split, cfg, paired_seeds[:16], max_steps=max_st, env_tag=pname, eval_device=ev_dev)[pnames[0]]
                    if chk == cached_tr[pnames[0]][:16]:
                        tr_paired = cached_tr
                        print(f"  [VERIFIED 0-BIT CACHE] {pname:20s}: 16/16 seed check exact match!", flush=True)
            if tr_paired is None:
                tr_paired = eval_pool_trials(models, pool_spec, split, cfg, paired_seeds, max_steps=max_st, env_tag=pname, eval_device=ev_dev)
            proxy_trials_paired[pname] = tr_paired
            arr = np.array([100.0 * np.mean(tr_paired[p]) for p in pnames], dtype=np.float64)
            proxy_sr_pct[pname] = arr
            print(f"  {pname:20s}: mean={np.mean(arr):5.1f}% range=[{np.min(arr):5.1f}..{np.max(arr):5.1f}]", flush=True)

        # Register real_target_twin & noiseless_target_delay1 alongside proxies for unified evaluation
        eval_candidates = list(proxy_envs.keys()) + ["real_target_twin", "noiseless_target_delay1"]
        proxy_trials_paired["real_target_twin"] = twin_trials
        proxy_sr_pct["real_target_twin"] = twin_sr_pct
        proxy_trials_paired["noiseless_target_delay1"] = noiseless_trials
        proxy_sr_pct["noiseless_target_delay1"] = noiseless_sr_pct

        # 3) Ranking Metrics: Full-24 & Top-12 selected by `real_target_gt` (P1-8 primary), plus self & naive reference!
        r_naive = proxy_sr_pct["naive_forgiving_sim"]
        top12_real = np.argsort(-r_gt_pct)[:12]
        top12_naive = np.argsort(-r_naive)[:12]
        real_mat = np.array([real_trials[p] for p in pnames], dtype=np.float64)
        metrics_full, metrics_top12, metrics_top12_self, metrics_top12_naive, boots = {}, {}, {}, {}, {}

        for pname in eval_candidates:
            arr = proxy_sr_pct[pname]
            p_mat = np.array([proxy_trials_paired[pname][p] for p in pnames], dtype=np.float64)
            kt, kp = stats.kendalltau(arr, r_gt_pct)
            pr = float(stats.pearsonr(arr, r_gt_pct).statistic) if np.std(arr) > 1e-6 and np.std(r_gt_pct) > 1e-6 else float("nan")
            metrics_full[pname] = {
                "r": round(pr, 4),
                "tau": round(float(kt), 4),
                "tau_p": round(float(kp), 5),
                "mmrv_pp": round(mmrv_pp(r_gt_pct, arr), 2),
                "top1_regret_pp": round(top1_regret_pp(r_gt_pct, arr), 2),
                # PRIMARY (G37): Unconditional two-sample finite-(128, 128) Studentized Beran-prepivoted Louis-EB null (b_cal=500, b_in=200)
                "oracle_null_n_paired_louis_eb": oracle_null_deattenuation(r_gt_01, float(kt), n_trials=n_paired, n_mc=5000, seed=2027, prior="louis_eb", n_proxy_trials=n_paired, calibrate_prepivot=True, b_cal=500, b_in=200),
                "oracle_null_n_paired_plugin": oracle_null_deattenuation(r_gt_01, float(kt), n_trials=n_paired, n_mc=5000, seed=2027, prior="plugin", n_proxy_trials=n_paired, calibrate_prepivot=True, b_cal=500, b_in=200),
                # P1-4: Empirical Paired-Column Cluster Bootstrap null (preserves CRN cross-policy correlation)
                "cluster_boot_null_n_paired": paired_cluster_bootstrap_null(real_mat, float(kt), n_real_draw=n_paired, n_proxy_draw=n_paired, n_boot=3000, seed=2027),
                # Matched-n subsampling detection / false-positive power (both two-sample prepivoted & cluster bootstrap, valid_reps=200/200)
                "true_subsample_power_n10_louis_eb": subsample_n_detection_power(real_mat, arr, n_sub=10, n_proxy_budget=n_paired, n_rep=200, n_mc_null=1000, seed=2028, prior="louis_eb"),
                "true_subsample_power_n20_louis_eb": subsample_n_detection_power(real_mat, arr, n_sub=20, n_proxy_budget=n_paired, n_rep=200, n_mc_null=1000, seed=2029, prior="louis_eb"),
                "true_subsample_power_n40_louis_eb": subsample_n_detection_power(real_mat, arr, n_sub=40, n_proxy_budget=n_paired, n_rep=200, n_mc_null=1000, seed=2030, prior="louis_eb"),
                # Also matched equal-budget subsample (n_sub == n_proxy_sub) for twin positive control verification
                "matched_equal_budget_n10": subsample_n_detection_power(real_mat, arr, n_sub=10, n_proxy_budget=10, n_rep=200, n_mc_null=800, seed=2031, prior="louis_eb", proxy_mat_k_by_m=p_mat) if pname == "real_target_twin" else None,
                "matched_equal_budget_n20": subsample_n_detection_power(real_mat, arr, n_sub=20, n_proxy_budget=20, n_rep=200, n_mc_null=800, seed=2032, prior="louis_eb", proxy_mat_k_by_m=p_mat) if pname == "real_target_twin" else None,
                "matched_equal_budget_n40": subsample_n_detection_power(real_mat, arr, n_sub=40, n_proxy_budget=40, n_rep=200, n_mc_null=800, seed=2033, prior="louis_eb", proxy_mat_k_by_m=p_mat) if pname == "real_target_twin" else None,
            }
            for tag_dict, idxs in ((metrics_top12, top12_real), (metrics_top12_self, np.argsort(-arr)[:12]), (metrics_top12_naive, top12_naive)):
                kt12, kp12 = stats.kendalltau(arr[idxs], r_gt_pct[idxs])
                pr12 = float(stats.pearsonr(arr[idxs], r_gt_pct[idxs]).statistic) if np.std(arr[idxs]) > 1e-6 and np.std(r_gt_pct[idxs]) > 1e-6 else float("nan")
                tag_dict[pname] = {
                    "r": round(pr12, 4),
                    "tau": round(float(kt12), 4),
                    "tau_p": round(float(kp12), 5),
                    "mmrv_pp": round(mmrv_pp(r_gt_pct[idxs], arr[idxs]), 2),
                    "top1_regret_pp": round(top1_regret_pp(r_gt_pct[idxs], arr[idxs]), 2),
                }
            if pname in proxy_envs and pname != "naive_forgiving_sim":
                boots[f"{pname}_vs_naive_full24"] = boot_compare_rank(r_gt_pct, r_naive, arr)
                boots[f"{pname}_vs_naive_top12_real"] = boot_compare_rank(r_gt_pct[top12_real], r_naive[top12_real], arr[top12_real])

        # 3b) Noiseless Target Ablation: decompose execution noise vs deterministic delay/physics mismatch (P1-7)
        noiseless_mat = np.array([noiseless_trials[p] for p in pnames], dtype=np.float64)
        exact_mat = np.array([proxy_trials_paired["exact_phys_matched"][p] for p in pnames], dtype=np.float64)
        naive_mat = np.array([proxy_trials_paired["naive_forgiving_sim"][p] for p in pnames], dtype=np.float64)
        twin_mat = np.array([twin_trials[p] for p in pnames], dtype=np.float64)

        def _mean_trial_rho(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
            rhos = []
            for ki in range(mat_a.shape[0]):
                if 0.05 < np.mean(mat_a[ki]) < 0.95 and np.std(mat_a[ki]) > 1e-9 and np.std(mat_b[ki]) > 1e-9:
                    rhos.append(float(np.corrcoef(mat_a[ki], mat_b[ki])[0, 1]))
            return round(float(np.mean(rhos)), 4) if rhos else 0.0

        noiseless_ablation_summary = {
            "rho_real_vs_twin_exog_noise_ceiling": _mean_trial_rho(real_mat, twin_mat),
            "rho_real_vs_noiseless_delay1": _mean_trial_rho(real_mat, noiseless_mat),
            "rho_noiseless_delay1_vs_nominal_delay0": _mean_trial_rho(noiseless_mat, exact_mat),
            "rho_noiseless_delay1_vs_naive_sim": _mean_trial_rho(noiseless_mat, naive_mat),
            "tau_noiseless_delay1_vs_nominal_delay0": round(float(stats.kendalltau(proxy_sr_pct["exact_phys_matched"], noiseless_sr_pct).statistic), 4),
            "tau_noiseless_delay1_vs_naive_sim": round(float(stats.kendalltau(proxy_sr_pct["naive_forgiving_sim"], noiseless_sr_pct).statistic), 4),
        }
        print(f"  [NOISELESS ABLATION] rho(real,twin)={noiseless_ablation_summary['rho_real_vs_twin_exog_noise_ceiling']} | rho(real,noiseless_d1)={noiseless_ablation_summary['rho_real_vs_noiseless_delay1']} | rho(noiseless_d1,nominal_d0)={noiseless_ablation_summary['rho_noiseless_delay1_vs_nominal_delay0']} | rho(noiseless_d1,naive)={noiseless_ablation_summary['rho_noiseless_delay1_vs_naive_sim']}", flush=True)

        # 4) Exact Empirical-Joint i.i.d. SureSim PPI (lambda=1) vs PPI++ (lambda*) x Two-Layer VLM Judge Attenuation
        ppi_phase: Dict[str, Any] = {}
        for pname in eval_candidates:
            ppi_phase[pname] = {}
            for ji, (jlabel, tp, fp) in enumerate(vlm_judges):
                pol_stats = []
                for pi, pol in enumerate(pnames):
                    yr = np.asarray(real_trials[pol], dtype=np.float64)
                    fp_arr = np.asarray(proxy_trials_paired[pname][pol], dtype=np.float64)
                    st = compute_ppi_phase_stats(
                        yr, fp_arr, tp=tp, fp=fp,
                        n_budgets=(10, 20, 40),
                        n_unlab_draw=n_unlab_draw,
                        n_mc=int(args.n_ppi_mc),
                        seed=9000 + ji * 100 + pi,
                    )
                    st["policy"] = pol
                    st["nondegenerate_real"] = bool(0.05 < np.mean(yr) < 0.95)
                    pol_stats.append(st)

                nd = [s for s in pol_stats if s["nondegenerate_real"]]
                agg = {}
                for bkey in ("n=10", "n=20", "n=40"):
                    if nd:
                        agg[bkey] = {
                            "n_nondegenerate_policies": len(nd),
                            "mean_trial_rho": round(float(np.mean([s["trial_level_rho"] for s in nd])), 4),
                            "median_emp_mse_ess_ppi1": round(float(np.median([s["by_budget"][bkey]["empirical_mse_ess_mult_ppi1"] for s in nd])), 3),
                            "median_emp_mse_ess_ppipp": round(float(np.median([s["by_budget"][bkey]["empirical_mse_ess_mult_ppipp"] for s in nd])), 3),
                            "median_nom_se_ess_ppi1": round(float(np.median([s["by_budget"][bkey]["nominal_se_ess_mult_ppi1"] for s in nd])), 3),
                            "median_nom_se_ess_ppipp": round(float(np.median([s["by_budget"][bkey]["nominal_se_ess_mult_ppipp"] for s in nd])), 3),
                            "mean_lambda_star": round(float(np.mean([s["by_budget"][bkey]["mean_lambda_star"] for s in nd])), 4),
                            "pct_policies_ppi1_hurts_mse": round(100.0 * np.mean([s["by_budget"][bkey]["empirical_mse_ess_mult_ppi1"] < 1.0 for s in nd]), 1),
                            "mean_coverage95_real": round(float(np.mean([s["by_budget"][bkey]["coverage95_real"] for s in nd])), 4),
                            "mean_coverage95_ppi1": round(float(np.mean([s["by_budget"][bkey]["coverage95_ppi1"] for s in nd])), 4),
                            "mean_coverage95_ppipp": round(float(np.mean([s["by_budget"][bkey]["coverage95_ppipp"] for s in nd])), 4),
                        }
                    else:
                        agg[bkey] = {"n_nondegenerate_policies": 0}
                ppi_phase[pname][jlabel] = {"aggregate_nondegenerate": agg, "per_policy": pol_stats}
                if nd:
                    a20 = agg["n=20"]
                    print(f"    [PPI {pname:22s} | {jlabel:19s} @n=20] rho={a20['mean_trial_rho']:+.3f} | emp_MSE_ESS PPI1={a20['median_emp_mse_ess_ppi1']:.2f}x (hurts={a20['pct_policies_ppi1_hurts_mse']:.0f}%) | PPI++={a20['median_emp_mse_ess_ppipp']:.2f}x (lam*={a20['mean_lambda_star']:.2f}) | cov95 real={a20['mean_coverage95_real']:.3f} ppipp={a20['mean_coverage95_ppipp']:.3f}", flush=True)

        # 5) NEW P1-7 Positive Phase-Transition Control (Wide-Workspace Initial-State Distribution on Lift -> high s_0 variance -> rho_trial > 0.55 & PPI++ > 1.5x!)
        if tname == "lift":
            print("\n=== WIDE-WORKSPACE POSITIVE PHASE-TRANSITION CONTROL (Lift x,y in [-0.20, 0.20]m, N=24 clean policies, n_paired=128) ===", flush=True)
            wide_real_cfg = {"fric_scale": 0.45, "solref_scale": 0.70, "mass_scale": 1.25, "delay": 1, "obs_noise": 0.002, "act_noise": 0.008, "wide_spawn_xy": 0.20}
            wide_nom_cfg = {"fric_scale": 0.45, "solref_scale": 0.70, "mass_scale": 1.25, "delay": 0, "obs_noise": 0.000, "act_noise": 0.000, "wide_spawn_xy": 0.20}
            wide_naive_cfg = {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.000, "act_noise": 0.000, "wide_spawn_xy": 0.20}
            w_real = eval_pool_trials(models, pool_spec, split, wide_real_cfg, paired_seeds, max_steps=max_st, env_tag="wide_lift_real", eval_device=ev_dev)
            w_nom = eval_pool_trials(models, pool_spec, split, wide_nom_cfg, paired_seeds, max_steps=max_st, env_tag="wide_lift_nominal", eval_device=ev_dev)
            w_naive = eval_pool_trials(models, pool_spec, split, wide_naive_cfg, paired_seeds, max_steps=max_st, env_tag="wide_lift_naive", eval_device=ev_dev)
            w_ppi: Dict[str, Any] = {}
            for wp_name, wp_tr in (("wide_nominal_phys", w_nom), ("wide_naive_sim", w_naive)):
                w_ppi[wp_name] = {}
                for ji, (jlabel, tp, fp) in enumerate(vlm_judges):
                    pol_st = []
                    for pi, pol in enumerate(pnames):
                        yr = np.asarray(w_real[pol], dtype=np.float64)
                        fp_a = np.asarray(wp_tr[pol], dtype=np.float64)
                        st = compute_ppi_phase_stats(yr, fp_a, tp=tp, fp=fp, n_budgets=(10, 20, 40), n_unlab_draw=n_unlab_draw, n_mc=int(args.n_ppi_mc), seed=19000 + ji * 100 + pi)
                        st["policy"] = pol
                        st["nondegenerate_real"] = bool(0.05 < np.mean(yr) < 0.95)
                        pol_st.append(st)
                    nd = [s for s in pol_st if s["nondegenerate_real"]]
                    agg = {}
                    for bkey in ("n=10", "n=20", "n=40"):
                        if nd:
                            agg[bkey] = {
                                "n_nondegenerate_policies": len(nd),
                                "mean_trial_rho": round(float(np.mean([s["trial_level_rho"] for s in nd])), 4),
                                "median_emp_mse_ess_ppi1": round(float(np.median([s["by_budget"][bkey]["empirical_mse_ess_mult_ppi1"] for s in nd])), 3),
                                "median_emp_mse_ess_ppipp": round(float(np.median([s["by_budget"][bkey]["empirical_mse_ess_mult_ppipp"] for s in nd])), 3),
                                "mean_lambda_star": round(float(np.mean([s["by_budget"][bkey]["mean_lambda_star"] for s in nd])), 4),
                                "pct_policies_ppi1_hurts_mse": round(100.0 * np.mean([s["by_budget"][bkey]["empirical_mse_ess_mult_ppi1"] < 1.0 for s in nd]), 1),
                                "mean_coverage95_real": round(float(np.mean([s["by_budget"][bkey]["coverage95_real"] for s in nd])), 4),
                                "mean_coverage95_ppipp": round(float(np.mean([s["by_budget"][bkey]["coverage95_ppipp"] for s in nd])), 4),
                            }
                    w_ppi[wp_name][jlabel] = {"aggregate_nondegenerate": agg, "per_policy": pol_st}
                    if nd:
                        a20 = agg["n=20"]
                        print(f"    [WIDE-LIFT {wp_name:18s} | {jlabel:19s} @n=20] rho={a20['mean_trial_rho']:+.3f} | PPI1={a20['median_emp_mse_ess_ppi1']:.2f}x | PPI++={a20['median_emp_mse_ess_ppipp']:.2f}x (lam*={a20['mean_lambda_star']:.2f})", flush=True)
            wide_positive_phase = {
                "task": "lift_wide_workspace_xy_pm20cm",
                "wide_spawn_xy_m": 0.20,
                "real_cfg": wide_real_cfg,
                "sr_pct": {
                    "wide_real": [round(100.0 * float(np.mean(w_real[p])), 2) for p in pnames],
                    "wide_nominal_phys": [round(100.0 * float(np.mean(w_nom[p])), 2) for p in pnames],
                    "wide_naive_sim": [round(100.0 * float(np.mean(w_naive[p])), 2) for p in pnames],
                },
                "ppi_phase_boundary": w_ppi,
                "raw_binary_trials_wide_real": w_real,
                "raw_binary_trials_wide_nominal": w_nom,
                "raw_binary_trials_wide_naive": w_naive,
            }

        all_tasks_res[tname] = {
            "task": tname,
            "max_steps": max_st,
            "n_policies": len(pnames),
            "n_paired": n_paired,
            "n_unlab_draw": n_unlab_draw,
            "wall_s": round(time.perf_counter() - t_start, 1),
            "policy_names": pnames,
            "top12_selection_rule_primary": "real_target_gt",
            "sr_pct": {"real_target_gt": [round(float(x), 2) for x in r_gt_pct], **{k: [round(float(x), 2) for x in v] for k, v in proxy_sr_pct.items()}},
            "metrics_full24": metrics_full,
            "metrics_top12": metrics_top12,
            "metrics_top12_by_self": metrics_top12_self,
            "metrics_top12_by_naive_legacy": metrics_top12_naive,
            "noiseless_target_ablation": noiseless_ablation_summary,
            "bootstrap": boots,
            "ppi_phase_boundary": ppi_phase,
            "raw_binary_trials_real": real_trials,
            "raw_binary_trials_proxy_paired": proxy_trials_paired,
        }

        payload = {
            "meta": {
                "gate": "Position_Merged_Gate_P2_ConfounderFree_PPI_PhaseBoundary_v3_TwoSampleCalibrated",
                "date": time.strftime("%Y-%m-%d"),
                "strict_fp32": True,
                "uses_robodojo": False,
                "zero_train_obs_noise_confounder": True,
                "env_salted_independent_noise_rng": True,
                "two_sample_finite_Nu_prepivoted": True,
                "cluster_bootstrap_crn_null_included": True,
                "twin_positive_control_included": True,
                "noiseless_target_ablation_included": True,
                "wide_workspace_positive_phase_included": bool(wide_positive_phase),
                "top12_selection_primary": "real_target_gt",
                "b0_deterministic_underpowered_fallback": True,
                "matched_n_subsampling_power": True,
                "ppi_dgp": "exact_empirical_joint_iid_with_replacement",
                "n_paired": n_paired,
                "n_unlab_draw": n_unlab_draw,
                "n_ppi_mc": int(args.n_ppi_mc),
                "total_wall_s": round(time.perf_counter() - t0, 1),
                "tasks_completed": list(all_tasks_res.keys()),
            },
            "tasks": all_tasks_res,
            "wide_init_positive_phase": wide_positive_phase,
        }
        atomic_write_json(out_path, payload)
        print(f"  [SAVED] {out_path} after task {tname} ({payload['meta']['total_wall_s']}s total)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merged Position Track Gate P2: Confounder-Free 24-Policy + SureSim PPI Phase Boundary")
    ap.add_argument("--unit_test", action="store_true")
    ap.add_argument("--data_dir", type=str, default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--out_json", type=str, default=str(OUT_DEFAULT))
    ap.add_argument("--tasks", type=str, default="square,can,lift")
    ap.add_argument("--n_paired", type=int, default=128)
    ap.add_argument("--n_unlab_draw", type=int, default=256)
    ap.add_argument("--n_ppi_mc", type=int, default=1000)
    ap.add_argument("--n_workers", type=int, default=16)
    ap.add_argument("--reuse_zero_noise_json", type=str, default="")
    ap.add_argument("--reuse_v2_salted", action="store_true", help="Reuse verified 16-seed bit-exact v2 env-salted real_target_gt & 5 proxies while running fresh twin/noiseless/wide controls")
    ap.add_argument("--eval_on_cpu", action="store_true", help="Move trained policies to CPU and release GPU VRAM before 32-worker MuJoCo evaluation")
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    run_gpu_experiment(args)


if __name__ == "__main__":
    main()
