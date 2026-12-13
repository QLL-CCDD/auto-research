#!/usr/bin/env python3
"""Reference implementations of flawed community calibrators, Veto-1 trivial baselines,
and CP-CertCard minimal zero-hyperparameter valid calibrators.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def split_conformal_quantile(scores: Sequence[float] | np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile: ceil((n+1)*(1-alpha))-th smallest score, or +inf if > n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = len(arr)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    k = max(1, k)
    return float(arr[k - 1])


def step_pooled_split_cp(episodes: Sequence[np.ndarray], alpha: float) -> float:
    """Flawed-1: Flattens all sum_{m=1}^M T_m transitions into one pool and applies i.i.d. split CP."""
    pooled = np.concatenate([np.asarray(ep, dtype=np.float64).ravel() for ep in episodes if len(ep) > 0])
    return split_conformal_quantile(pooled, alpha)


def sliding_window_cp(sequence: np.ndarray, window_w: int, alpha: float) -> np.ndarray:
    """Flawed-1b: Online sliding-window empirical conformal quantile along an autocorrelated trajectory."""
    seq = np.asarray(sequence, dtype=np.float64).ravel()
    out = np.empty_like(seq)
    for t in range(len(seq)):
        if t == 0:
            out[t] = float("inf")
        else:
            win = seq[max(0, t - window_w):t]
            out[t] = split_conformal_quantile(win, alpha)
    return out


def random_single_step_cp(
    episodes: Sequence[np.ndarray],
    alpha: float,
    rng: np.random.Generator,
) -> float:
    """Veto-1 Steelman-A: Draws 1 uniform random step per episode. Valid for random-step marginal coverage,
    invalid for episode-wide anytime safety, and discards 1 - 1/E[T] data.
    """
    sampled = [float(ep[int(rng.integers(0, len(ep)))]) for ep in episodes if len(ep) > 0]
    return split_conformal_quantile(sampled, alpha)


def inv_length_weighted_step_cp(episodes: Sequence[np.ndarray], alpha: float) -> float:
    """Veto-1 Steelman-B: Weights each step in episode m by 1/T_m so each episode contributes equal total mass 1.
    Eliminates asymptotic stopping-time censoring bias for step-level risk, with finite-M 1/(M+1) slack.
    """
    valid_eps = [np.asarray(ep, dtype=np.float64).ravel() for ep in episodes if len(ep) > 0]
    m = len(valid_eps)
    if m == 0:
        return float("inf")
    target_mass = math.ceil((m + 1) * (1.0 - alpha))
    if target_mass > m:
        return float("inf")
    vals_list = []
    wts_list = []
    for ep in valid_eps:
        vals_list.append(ep)
        wts_list.append(np.full(len(ep), 1.0 / len(ep), dtype=np.float64))
    vals = np.concatenate(vals_list)
    wts = np.concatenate(wts_list)
    order = np.argsort(vals, kind="mergesort")
    cum = np.cumsum(wts[order])
    idx = int(np.searchsorted(cum, target_mass - 1e-12, side="left"))
    idx = min(max(idx, 0), len(vals) - 1)
    return float(vals[order[idx]])


def rollout_supremum_split_cp(episodes: Sequence[np.ndarray], alpha: float) -> float:
    """CP-CertCard Minimal Valid Certifier (Anytime Rollout Safety):
    Computes S_m = max_{1 <= t <= T_m} r_{m,t} per episode and returns the exact finite-sample quantile.
    """
    maxima = [float(np.max(ep)) for ep in episodes if len(ep) > 0]
    return split_conformal_quantile(maxima, alpha)


def same_split_envelope_fcp(
    episodes: Sequence[np.ndarray],
    alpha: float,
    env_percentile: float = 99.0,
    t_max: int | None = None,
    eps_floor: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """Flawed-2 (SEER-style Same-Split Self-Capping):
    Fits per-step percentile profile b(t) on M episodes AND computes conformal quantile q_hat of
    R_m = max_t (d_m(t) / b(t)) on the EXACT SAME M episodes.
    """
    valid = [np.asarray(ep, dtype=np.float64).ravel() for ep in episodes if len(ep) > 0]
    cal_max = max(len(ep) for ep in valid)
    out_len = max(cal_max, int(t_max)) if t_max is not None else cal_max
    b_profile = np.zeros(out_len, dtype=np.float64)
    last_b = eps_floor
    for t in range(out_len):
        vals_t = [ep[t] for ep in valid if len(ep) > t]
        if vals_t:
            last_b = max(float(np.percentile(vals_t, env_percentile)), eps_floor)
        b_profile[t] = last_b
    ratios = []
    for ep in valid:
        ratios.append(float(np.max(ep / b_profile[:len(ep)])))
    q_hat = split_conformal_quantile(ratios, alpha)
    return b_profile * q_hat, q_hat


def padded_functional_cp(
    episodes_a: Sequence[np.ndarray],
    episodes_b: Sequence[np.ndarray],
    alpha: float,
    t_max: int | None = None,
    eps_floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Flawed-3 (Hide-and-Seek-style Last-Value Padded Functional CP):
    Pads shorter successful episodes to common length T_max by repeating their final score s_{m, T_m},
    fits mu_t, sigma_t on padded D_{cal,A}, and calibrates max_t (s_{j,t} - mu_t)/sigma_t on padded D_{cal,B}.
    """
    eps_a = [np.asarray(ep, dtype=np.float64).ravel() for ep in episodes_a if len(ep) > 0]
    eps_b = [np.asarray(ep, dtype=np.float64).ravel() for ep in episodes_b if len(ep) > 0]
    if t_max is None:
        t_max = max(max(len(e) for e in eps_a), max(len(e) for e in eps_b))

    def pad_ep(ep: np.ndarray) -> np.ndarray:
        if len(ep) >= t_max:
            return ep[:t_max]
        out = np.empty(t_max, dtype=np.float64)
        out[:len(ep)] = ep
        out[len(ep):] = ep[-1]
        return out

    mat_a = np.stack([pad_ep(e) for e in eps_a], axis=0)
    mu = np.mean(mat_a, axis=0)
    sd = np.maximum(np.std(mat_a, axis=0, ddof=1 if len(eps_a) > 1 else 0), eps_floor)

    scores_b = []
    for e in eps_b:
        pe = pad_ep(e)
        scores_b.append(float(np.max((pe - mu) / sd)))
    q_hat = split_conformal_quantile(scores_b, alpha)
    return mu, sd, q_hat


def split_active_set_fcp(
    episodes_a: Sequence[np.ndarray],
    episodes_b: Sequence[np.ndarray],
    alpha: float,
    t_max: int | None = None,
    min_active: int = 5,
    eps_floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    """CP-CertCard Minimal Valid Functional Certifier (Disjoint Split + Active-At-Risk Unpadded Band):
    1. On D_{cal,A}, estimates mu_t, sigma_t ONLY across active episodes {m in A : T_m > t} (freezing the last
       well-supported moment when active count < min_active, completely independent of D_{cal,B} and test).
    2. On D_{cal,B}, evaluates the supremum ONLY over each episode's true realized steps 0 <= t < T_j:
       R_j = max_{0 <= t < T_j} (s_{j,t} - mu_t) / sigma_t.
    By exchangeability of {(s_{j, 0:T_j-1}, T_j)} across D_{cal,B} and a new successful rollout, guarantees
    exact finite-sample trajectory-level false-alarm rate <= alpha without late-horizon padding compression.
    """
    eps_a = [np.asarray(ep, dtype=np.float64).ravel() for ep in episodes_a if len(ep) > 0]
    eps_b = [np.asarray(ep, dtype=np.float64).ravel() for ep in episodes_b if len(ep) > 0]
    if t_max is None:
        t_max = max(max(len(e) for e in eps_a), max(len(e) for e in eps_b))

    mu = np.zeros(t_max, dtype=np.float64)
    sd = np.ones(t_max, dtype=np.float64)
    last_mu = float(np.mean([e[0] for e in eps_a]))
    last_sd = max(float(np.std([e[0] for e in eps_a], ddof=1 if len(eps_a) > 1 else 0)), eps_floor)

    for t in range(t_max):
        active_vals = [e[t] for e in eps_a if len(e) > t]
        if len(active_vals) >= min_active:
            last_mu = float(np.mean(active_vals))
            last_sd = max(float(np.std(active_vals, ddof=1 if len(active_vals) > 1 else 0)), eps_floor)
        mu[t] = last_mu
        sd[t] = last_sd

    scores_b = []
    for e in eps_b:
        L = min(len(e), t_max)
        scores_b.append(float(np.max((e[:L] - mu[:L]) / sd[:L])))
    q_hat = split_conformal_quantile(scores_b, alpha)
    return mu, sd, q_hat


def bonferroni_multi_query_cp(
    passive_rollout_scores: Sequence[float] | np.ndarray,
    alpha: float,
    n_candidates: int,
    k_cycles: int = 1,
) -> float:
    """Veto-1 Union-Bound Multi-Query Calibrator: divides alpha by (n_candidates * k_cycles)."""
    alpha_adj = alpha / float(max(1, n_candidates * k_cycles))
    return split_conformal_quantile(passive_rollout_scores, alpha_adj)
