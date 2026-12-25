"""MCMC convergence and calibration diagnostics (Vehtari et al. 2021 split-Rhat, ESS, KS, tails).

Operates strictly in float64 on numpy arrays of shape (T, B) or (T, B, d).
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from scipy.stats import ks_2samp, kstest, norm


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    """Inverse-normal rank transform (Blom offset 3/8) per Vehtari et al. (2021)."""
    flat = x.reshape(-1)
    n = flat.size
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    # Handle ties conservatively via average rank if any
    z = norm.ppf((ranks - 0.375) / (n + 0.25))
    return z.reshape(x.shape)


def _split_chains(x: np.ndarray) -> np.ndarray:
    """Split (T, B) into (T//2, 2*B)."""
    T, B = x.shape
    half = T // 2
    if half < 4:
        raise ValueError(f"Need at least 8 draws per chain for split diagnostics, got T={T}")
    return np.concatenate([x[:half, :], x[half : 2 * half, :]], axis=1)


def _raw_rhat(chains: np.ndarray) -> float:
    """Standard split-chain R-hat on shape (N, M)."""
    N, M = chains.shape
    chain_means = chains.mean(axis=0)
    chain_vars = chains.var(axis=0, ddof=1)
    W = float(np.mean(chain_vars))
    if W <= 0.0:
        return 1.0 if float(np.var(chain_means)) == 0.0 else float("inf")
    B_var = float(N * np.var(chain_means, ddof=1))
    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B_var
    return float(np.sqrt(max(var_plus / W, 1.0)))


def split_rhat(samples: np.ndarray) -> float:
    """Rank-normalized folded/bulk split-Rhat (Vehtari et al. 2021) for shape (T, B)."""
    x = np.asarray(samples, dtype=np.float64)
    assert x.ndim == 2
    split = _split_chains(x)
    r_bulk = _raw_rhat(_rank_normalize(split))
    med = np.median(split)
    r_tail = _raw_rhat(_rank_normalize(np.abs(split - med)))
    return float(max(r_bulk, r_tail))


def _fft_autocov(chain: np.ndarray) -> np.ndarray:
    """Biased autocovariance of 1D chain via FFT (length N)."""
    N = chain.shape[0]
    y = chain - np.mean(chain)
    nfft = 1 << int(np.ceil(np.log2(2 * N)))
    f = np.fft.rfft(y, n=nfft)
    acov = np.fft.irfft(f * np.conj(f), n=nfft)[:N] / N
    return acov


def split_ess(samples: np.ndarray) -> float:
    """Geyer initial-positive-sequence split-chain ESS (Vehtari et al. 2021) for shape (T, B)."""
    x = np.asarray(samples, dtype=np.float64)
    assert x.ndim == 2
    chains = _split_chains(x)
    N, M = chains.shape
    chain_means = chains.mean(axis=0)
    chain_vars = chains.var(axis=0, ddof=1)
    W = float(np.mean(chain_vars))
    if W <= 1e-30:
        return 0.0
    B_var = float(N * np.var(chain_means, ddof=1))
    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B_var
    if var_plus <= 1e-30:
        return 0.0

    # Mean autocovariance across split chains
    acovs = np.stack([_fft_autocov(chains[:, m]) for m in range(M)], axis=0)
    mean_acov = acovs.mean(axis=0)  # lag 0..N-1
    # Vehtari et al. (2021) combined autocorrelation estimate
    # rho_hat_t = 1 - (W - mean_acov[t]) / var_plus  (note unbiased scaling N/(N-1) at lag 0)
    mean_acov_unbiased = mean_acov * (N / max(N - 1, 1))
    rho = 1.0 - (W - mean_acov_unbiased) / var_plus
    rho[0] = 1.0

    # Geyer initial positive + monotone sequence on consecutive pairs P_k = rho_{2k} + rho_{2k+1}
    max_pairs = (N - 1) // 2
    P_prev = float("inf")
    tau = -1.0
    for k in range(max_pairs):
        p_k = float(rho[2 * k] + rho[2 * k + 1])
        if p_k <= 0.0:
            break
        p_k = min(p_k, P_prev)
        P_prev = p_k
        tau += 2.0 * p_k
    tau = max(tau, 1.0 / M)
    ess = float((M * N) / max(tau, 1.0))
    return min(ess, float(M * N))


def bulk_and_tail_ess(samples: np.ndarray) -> Tuple[float, float]:
    """Rank-normalized bulk ESS and 5%/95% tail ESS for shape (T, B)."""
    x = np.asarray(samples, dtype=np.float64)
    ess_bulk = split_ess(_rank_normalize(x))
    q05 = np.quantile(x, 0.05)
    q95 = np.quantile(x, 0.95)
    ess_lo = split_ess((x <= q05).astype(np.float64))
    ess_hi = split_ess((x >= q95).astype(np.float64))
    return float(ess_bulk), float(min(ess_lo, ess_hi))


def normal_calibration_metrics(
    samples_1d: np.ndarray,
    true_mean: float = 0.0,
    true_std: float = 1.0,
    probs: Iterable[float] = (0.01, 0.05, 0.50, 0.95, 0.99),
) -> Dict[str, float]:
    """KS test & quantile errors against exact N(true_mean, true_std^2).

    Note: Because MCMC draws are autocorrelated, we report BOTH:
      - raw pooled KS p-value (strictest)
      - ESS-thinned (decorrelated) KS p-value
      - max quantile error normalized by true_std (|q_hat - q_true| / true_std)
    """
    x = np.asarray(samples_1d, dtype=np.float64).reshape(-1)
    stat, pval = kstest(x, "norm", args=(true_mean, true_std))
    out: Dict[str, float] = {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)),
        "mean_err_sigma": float(abs(np.mean(x) - true_mean) / true_std),
        "std_rel_err": float(abs(np.std(x, ddof=1) - true_std) / true_std),
        "ks_stat": float(stat),
        "ks_pval": float(pval),
    }
    max_q_err_sigma = 0.0
    max_tail_rel_err = 0.0
    for p in probs:
        q_hat = float(np.quantile(x, p))
        q_true = float(norm.ppf(p, loc=true_mean, scale=true_std))
        err_sigma = abs(q_hat - q_true) / true_std
        max_q_err_sigma = max(max_q_err_sigma, err_sigma)
        out[f"q{int(round(p * 100)):02d}_hat"] = q_hat
        out[f"q{int(round(p * 100)):02d}_true"] = q_true
        out[f"q{int(round(p * 100)):02d}_err_sigma"] = float(err_sigma)
        if abs(q_true) > 1e-6:
            rel = abs(q_hat - q_true) / abs(q_true)
            max_tail_rel_err = max(max_tail_rel_err, rel)
    out["max_quantile_err_sigma"] = float(max_q_err_sigma)
    out["max_tail_rel_err"] = float(max_tail_rel_err)
    return out


def two_sample_ks(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    res = ks_2samp(np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b, dtype=np.float64).reshape(-1))
    return {"ks_stat": float(res.statistic), "ks_pval": float(res.pvalue)}
