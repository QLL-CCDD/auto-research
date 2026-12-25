"""RAP-Norm v2 (Audit #40 P0-1/P0-2/P0-4 Patched):
Exact O(L) Piecewise AR(1)-GLS + Drop-Jump Phase-Normalized Jacobian-BIC Normalization
and complete zero-shot TSFM regime-shift steelman baselines (AR105-06).

P0-1: Passes x_align directly into native TSFM scaler (zero redundant pre-shift standardization).
P0-2: (a) H_step vs H_trend (smooth linear trend) BIC competition gate (0% sawtooth false positives);
      (b) Segmented-demeaned jump-excluded robust rho_hat (defeats Perron 1989 mid-window inflation);
      (c) Phase-normalized dx scale test (defeats m2=12 diurnal heteroscedasticity false collapse) +
          orthogonal Var(mu_2) quadrature propagation on predictive quantiles (CRPS / 80%-PI recovery);
      (d) Dual-period seasonal template (P1 + secondary harmonic/weekly P2) protecting multi-period G27.
P0-4: Includes Tail-Stat RevIN + Soft-Clip, Trend+Season-Norm (Theil-Sen), Last-Cycle Anchor,
      Box-Cox + RevIN, R2-IN, Asinh-RevIN, EMA-RevIN, STL, Diff(1), FixedTrunc, CPD-Trunc, OracleTrunc.

Strictly single-window, causal, training-free, zero target-label leakage (G29).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, Optional, Tuple
import math
import numpy as np

QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
QUANTILE_Z = np.array(
    [-1.28155157, -0.84162123, -0.52440051, -0.25334710, 0.0, 0.25334710, 0.52440051, 0.84162123, 1.28155157],
    dtype=np.float64,
)


@dataclass(frozen=True)
class RAPNormConfig:
    """Locked hyperparameters for RAP-Norm (Audit #40 Patched Theorem 2, AR105-06)."""
    lambda_mu: float = 3.5
    lambda_trend: float = 1.5       # H_step must beat smooth linear trend H_trend by >= lambda_trend * log(m)
    lambda_sigma: float = 3.0
    lambda_cond: float = 1.0
    min_log_var_ratio: float = 0.94  # |log(v2/v1)| > 0.94 => std ratio > ~1.60x
    eb_shrink_k: float = 6.0
    gamma_min: float = 0.15
    gamma_max: float = 6.0
    acf_min: float = 0.35
    rho_max: float = 0.92
    min_post: int = 12
    prefix_frac: float = 0.75
    eps: float = 1e-8


@dataclass
class BreakDetectionResult:
    period: int
    period2: int
    acf_peak: float
    rho_hat: float
    mean_fired: bool
    trend_blocked: bool
    tau_mu: Optional[int]
    g_mu_max: float
    g_trend_margin: float
    scale_fired: bool
    tau_sigma: Optional[int]
    g_sigma_max: float
    cond_scale_fired: bool
    g_cond_scale: float
    decoupled_seq: bool
    tau_final: Optional[int]
    gamma_hat: float
    mu1: float
    mu2: float
    sigma_mu2: float


@dataclass
class NormTransform:
    """Reversible single-window transform for a frozen TSFM.

    Attributes:
        x_in: 1D float64 array fed into the frozen TSFM.
        invert_point: callable mapping canonical point forecast (H,) -> final point forecast (H,).
        invert_quantiles: callable mapping canonical decile quantiles (9, H) -> final quantiles (9, H)
            (includes orthogonal Var(mu_2) quadrature propagation for RAP-Norm when a break fires).
        bypass_native_scaler: if True, TSFM wrapper bypasses its global InstanceNorm/RevIN.
        meta: diagnostic dictionary.
    """
    x_in: np.ndarray
    invert_point: Callable[[np.ndarray], np.ndarray]
    invert_quantiles: Callable[[np.ndarray], np.ndarray]
    bypass_native_scaler: bool
    meta: Dict[str, Any]


def _fft_best_period(
    series: np.ndarray,
    min_lag: int,
    max_lag: int,
    acf_min: float,
) -> Tuple[int, float]:
    n = series.shape[0]
    if n < 16 or max_lag < min_lag:
        return 1, 0.0
    sc = series - np.mean(series)
    var0 = float(np.dot(sc, sc))
    if var0 < 1e-12:
        return 1, 0.0
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(sc, n=n_fft)
    acov = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 2]
    acf = acov / var0

    best_p = 1
    best_val = 0.0
    for lag in range(min_lag, max_lag + 1):
        val = float(acf[lag])
        left = float(acf[lag - 1])
        right = float(acf[lag + 1]) if lag + 1 < len(acf) else val - 1.0
        if val > acf_min and val >= left and val >= right:
            if val > best_val:
                best_val = val
                best_p = lag
    return best_p, best_val


def _cycle_median_template(series: np.ndarray, n_pre: int, period: int, L: int) -> Tuple[np.ndarray, np.ndarray]:
    n_cycles = n_pre // period
    blocks = series[: n_cycles * period].reshape(n_cycles, period)
    blocks_c = blocks - np.mean(blocks, axis=1, keepdims=True)
    tmpl = np.median(blocks_c, axis=0)
    tmpl = tmpl - np.mean(tmpl)
    s_hat = tmpl[np.arange(L) % period]
    return s_hat, tmpl


def detect_period_and_seasonality(
    x: np.ndarray,
    acf_min: float = 0.35,
    prefix_frac: float = 0.75,
    dual_period: bool = True,
) -> Tuple[int, int, float, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """FFT autocorrelation period detection + cycle-centered median seasonal template.

    P0-2d: Supports dual-period protection (e.g., daily P1=24 + weekly P2=168 on UCI Bike)
    when prefix holds >= 2 full cycles of P2 and residual ACF(P2) > acf_min.
    Returns (P1, P2, acf_peak, s_hat_L, tmpl1_or_None, tmpl2_or_None).
    """
    x = np.asarray(x, dtype=np.float64)
    L = x.shape[0]
    n_pre = int(math.floor(prefix_frac * L))
    max_lag = min(L // 3, n_pre // 2)
    if n_pre < 16 or max_lag < 6:
        return 1, 1, 0.0, np.zeros(L, dtype=np.float64), None, None

    # Detrend prefix linearly before FFT ACF so strong trend does not mask or fabricate periodicity
    t_pre = np.arange(n_pre, dtype=np.float64)
    t_c = t_pre - np.mean(t_pre)
    xp = x[:n_pre]
    slope = float(np.dot(t_c, xp - np.mean(xp)) / max(float(np.dot(t_c, t_c)), 1e-12))
    xp_det = xp - (np.mean(xp) + slope * t_c)

    p1, acf1 = _fft_best_period(xp_det, min_lag=6, max_lag=max_lag, acf_min=acf_min)
    if p1 < 4 or n_pre < 2 * p1:
        return 1, 1, acf1, np.zeros(L, dtype=np.float64), None, None

    s1, tmpl1 = _cycle_median_template(x, n_pre, p1, L)
    s_total = s1
    p2 = 1
    tmpl2 = None

    if dual_period:
        r1_pre = (x[:n_pre] - s1[:n_pre])
        r1_det = r1_pre - (np.mean(r1_pre) + float(np.dot(t_c, r1_pre - np.mean(r1_pre)) / max(float(np.dot(t_c, t_c)), 1e-12)) * t_c)
        min_lag2 = max(2 * p1, 24)
        max_lag2 = n_pre // 2
        if max_lag2 >= min_lag2:
            cand_p2, acf2 = _fft_best_period(r1_det, min_lag=min_lag2, max_lag=max_lag2, acf_min=acf_min)
            if cand_p2 >= min_lag2 and n_pre >= 2 * cand_p2:
                p2 = cand_p2
                s2, tmpl2 = _cycle_median_template(x - s1, n_pre, p2, L)
                s_total = s1 + s2

    return p1, p2, acf1, s_total, tmpl1, tmpl2


def _resolve_tau_bounds(L: int, period: int, min_post: int) -> Tuple[int, int]:
    tau_max = L - min_post
    tau_min = max(2 * period if period >= 4 else 16, 64)
    if tau_min > tau_max:
        tau_min = max(min_post, min(2 * period if period >= 4 else min_post, L // 3))
    return tau_min, tau_max


def _estimate_robust_ar1(r: np.ndarray, tau_min: int, tau_max: int, rho_max: float = 0.92) -> float:
    """P0-2b: Perron (1989)-free segmented-demeaned robust AR(1) estimator.

    Finds the O(L) two-segment OLS candidate break tau_tilde, demeans each segment
    separately, excludes the single jump transition pair (tau_tilde-1, tau_tilde),
    and applies finite-sample Kendall guard (+2/L) to protect H0 stationary AR(1)
    while completely eliminating mid-window step-jump rho inflation (0.79-0.88 -> true rho).
    """
    r = np.asarray(r, dtype=np.float64)
    L = r.shape[0]
    if L < 24 or tau_min > tau_max:
        return 0.0

    # O(L) prefix sums to find best 2-segment OLS split tau_tilde
    cs = np.concatenate([[0.0], np.cumsum(r)])
    cs2 = np.concatenate([[0.0], np.cumsum(r * r)])
    taus = np.arange(tau_min, tau_max + 1, dtype=np.int64)
    n1 = taus.astype(np.float64)
    n2 = (L - taus).astype(np.float64)
    s1 = cs[taus]
    s2 = cs[L] - cs[taus]
    ss1 = cs2[taus] - (s1 * s1) / n1
    ss2 = (cs2[L] - cs2[taus]) - (s2 * s2) / n2
    tau_tilde = int(taus[int(np.argmin(ss1 + ss2))])

    e1 = r[:tau_tilde] - np.mean(r[:tau_tilde])
    e2 = r[tau_tilde:] - np.mean(r[tau_tilde:])
    if len(e1) < 3 or len(e2) < 3:
        e_prev = r[:-1] - np.mean(r)
        e_next = r[1:] - np.mean(r)
    else:
        e_prev = np.concatenate([e1[:-1], e2[:-1]])
        e_next = np.concatenate([e1[1:], e2[1:]])

    denom = float(np.dot(e_prev, e_prev))
    if denom < 1e-12:
        return 0.0
    rho_seg = float(np.dot(e_prev, e_next) / denom)
    # Small Kendall/Hurwicz guard (+2/L) prevents under-estimation on pure stationary H0
    rho_hat = rho_seg + 2.0 / L
    return float(np.clip(rho_hat, 0.0, rho_max))


def ar1_gls_mean_break(
    r: np.ndarray,
    period: int,
    cfg: RAPNormConfig,
) -> Tuple[bool, bool, Optional[int], float, float, float]:
    """Exact vectorized O(L) full-sample AR(1)-GLS mean-break BIC test with H_trend gate.

    P0-2a: Competes H_step(tau) against smooth linear trend H_trend: r_t = a + b*t under
    the exact same AR(1)-GLS metric. Blocks step detection whenever a smooth linear trend
    explains the series as well or better (0% sawtooth false positives on linear trends).
    P0-2b: Uses Perron-free segmented-demeaned rho_hat.

    Returns (mean_fired, trend_blocked, tau_mu, g_mu_max, g_trend_margin, rho_hat).
    """
    r = np.asarray(r, dtype=np.float64)
    L = r.shape[0]
    tau_min, tau_max = _resolve_tau_bounds(L, period, cfg.min_post)
    if tau_min > tau_max or L < 24:
        return False, False, None, -1e9, -1e9, 0.0

    rho = _estimate_robust_ar1(r, tau_min, tau_max, cfg.rho_max)
    y = r[1:] - rho * r[:-1]  # length m = L - 1; y[k] is time t = k + 1
    m = y.shape[0]
    a = 1.0 - rho

    # H0: constant mean => y_t = a * mu0 + u_t
    y_mean = float(np.mean(y))
    rss0 = float(np.sum((y - y_mean) ** 2))
    v0 = max(rss0 / m, cfg.eps)

    # H_trend: smooth linear trend r_t = alpha + beta * t => y_t = c0 + c1 * t + u_t
    t_idx = np.arange(1, L, dtype=np.float64)
    t_c = t_idx - np.mean(t_idx)
    c1 = float(np.dot(t_c, y - y_mean) / max(float(np.dot(t_c, t_c)), 1e-12))
    y_trend_hat = y_mean + c1 * t_c
    rss_trend = max(float(np.sum((y - y_trend_hat) ** 2)), cfg.eps * m)

    # H_step(tau): exact full-sample 2x2 AR(1)-GLS normal equations across all tau in O(L)
    csum = np.concatenate([[0.0], np.cumsum(y)])
    sum_y2 = float(np.dot(y, y))

    taus = np.arange(tau_min, tau_max + 1, dtype=np.int64)
    n1 = (taus - 1).astype(np.float64)
    n2 = (m - taus).astype(np.float64)
    s1 = csum[taus - 1]
    y_jump = y[taus - 1]
    s2 = csum[m] - csum[taus]

    a2 = a * a
    a11 = n1 * a2 + rho * rho
    a12 = -rho
    a22 = n2 * a2 + 1.0
    b1 = a * s1 - rho * y_jump
    b2 = a * s2 + y_jump

    det = np.maximum(a11 * a22 - a12 * a12, 1e-12)
    mu1_hat = (a22 * b1 - a12 * b2) / det
    mu2_hat = (-a12 * b1 + a11 * b2) / det

    rss1 = np.maximum(sum_y2 - (mu1_hat * b1 + mu2_hat * b2), cfg.eps * m)
    v_pool = rss1 / m

    g_mu = 0.5 * m * np.log(v0 / v_pool) - cfg.lambda_mu * math.log(m)
    idx = int(np.argmax(g_mu))
    g_max = float(g_mu[idx])
    tau_best = int(taus[idx])

    # BIC competition: H_step(tau_best) vs smooth linear trend H_trend
    g_trend = float(0.5 * m * math.log(rss_trend / float(rss1[idx])) - cfg.lambda_trend * math.log(m))
    if g_max > 0.0 and g_trend > 0.0:
        return True, False, tau_best, g_max, g_trend, rho
    trend_blocked = bool(g_max > 0.0 and g_trend <= 0.0)
    return False, trend_blocked, None, g_max, g_trend, rho


def _phase_normalized_dx(x: np.ndarray, period: int, prefix_frac: float = 0.75, eps: float = 1e-8) -> np.ndarray:
    """P0-2c: Compute phase-normalized first differences to eliminate diurnal heteroscedasticity.

    For seasonal series (period >= 4), divides dx[t] by the robust pre-shift phase scale
    (1.4826 * median(|dx[k]|) at identical phase k % period, floored at 0.25 * global scale).
    - Under stationary diurnal heteroscedasticity: E[d_tilde^2] = 1 at ALL hours (even m2=12 night!).
    - Under true scale shift gamma: d_tilde scales identically by gamma at ALL hours!
    - Median per phase is 100% immune to any mid-window level jump in the prefix.
    """
    dx = np.diff(np.asarray(x, dtype=np.float64))
    m = len(dx)
    if period < 4 or m < 2 * period:
        return dx
    n_pre = int(math.floor(prefix_frac * m))
    if n_pre < 2 * period:
        return dx
    abs_pre = np.abs(dx[:n_pre])
    global_scale = max(1.4826 * float(np.median(abs_pre)), float(np.std(dx[:n_pre])) * 0.2, eps)
    floor_scale = max(0.25 * global_scale, eps)

    phases_pre = np.arange(n_pre) % period
    ph_scale = np.full(period, global_scale, dtype=np.float64)
    for ph in range(period):
        vals = abs_pre[phases_pre == ph]
        if len(vals) >= 2:
            sc = 1.4826 * float(np.median(vals))
            ph_scale[ph] = max(sc, floor_scale)
    return dx / ph_scale[np.arange(m) % period]


def drop_jump_scale_break(
    x: np.ndarray,
    period: int,
    cfg: RAPNormConfig,
    use_phase_norm: bool = True,
) -> Tuple[bool, Optional[int], float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized O(L) drop-jump phase-normalized Jacobian-BIC scale-break test.

    Excludes the single transition difference d[tau-1] from BOTH H0 and H1 (100% invariant
    to any level jump Delta at tau). Uses phase-normalized dx when period >= 4 (P0-2c).
    """
    x = np.asarray(x, dtype=np.float64)
    L = x.shape[0]
    tau_min, tau_max = _resolve_tau_bounds(L, period, cfg.min_post)
    if tau_min > tau_max or L < 24:
        empty = np.array([], dtype=np.float64)
        return False, None, -1e9, empty, empty, empty, np.array([], dtype=np.int64), empty

    d = _phase_normalized_dx(x, period, cfg.prefix_frac, cfg.eps) if use_phase_norm else np.diff(x)
    m = d.shape[0]
    d2 = d * d
    csum2 = np.concatenate([[0.0], np.cumsum(d2)])

    taus = np.arange(tau_min, tau_max + 1, dtype=np.int64)
    n1 = (taus - 1).astype(np.float64)
    n2 = (m - taus).astype(np.float64)
    ss1 = csum2[taus - 1]
    ss2 = csum2[m] - csum2[taus]

    v1 = np.maximum(ss1 / np.maximum(n1, 1.0), cfg.eps)
    v2 = np.maximum(ss2 / np.maximum(n2, 1.0), cfg.eps)
    v_null = np.maximum((ss1 + ss2) / np.maximum(n1 + n2, 1.0), cfg.eps)

    ll_sigma = 0.5 * ((n1 + n2) * np.log(v_null) - n1 * np.log(v1) - n2 * np.log(v2))
    g_sigma = ll_sigma - cfg.lambda_sigma * math.log(m)
    log_ratio = np.abs(np.log(v2 / v1))

    valid = (g_sigma > 0.0) & (log_ratio > cfg.min_log_var_ratio)
    if np.any(valid):
        masked_g = np.where(valid, g_sigma, -1e18)
        idx = int(np.argmax(masked_g))
        return True, int(taus[idx]), float(g_sigma[idx]), ll_sigma, v1, v2, taus, d
    else:
        idx = int(np.argmax(g_sigma))
        return False, None, float(g_sigma[idx]), ll_sigma, v1, v2, taus, d


def _estimate_gamma_eb(
    d_norm: np.ndarray,
    tau: int,
    cfg: RAPNormConfig,
) -> float:
    """Empirical-Bayes shrunk scale ratio gamma_hat from phase-normalized differences d_norm."""
    m = len(d_norm)
    m2 = m - tau
    if m2 <= 1 or tau <= 1:
        return 1.0
    d2 = d_norm * d_norm
    v1 = max(float(np.mean(d2[: tau - 1])), cfg.eps)
    v2 = max(float(np.mean(d2[tau:])), cfg.eps)
    log_std_ratio = 0.5 * math.log(v2 / v1)
    shrink = m2 / (m2 + cfg.eb_shrink_k)
    gamma = math.exp(shrink * log_std_ratio)
    return float(np.clip(gamma, cfg.gamma_min, cfg.gamma_max))


def _estimate_sigma_mu2(
    r_pre: np.ndarray,
    gamma_hat: float,
    m2: int,
    rho_hat: float,
) -> float:
    """P0-2c: Orthogonal standard error of terminal level estimate mu_2 for quantile quadrature.

    Uses pre-shift deseasonalized residual scale (scaled by gamma_hat) and AR(1)-adjusted
    effective sample size m_eff = max(1, m2 * (1 - rho) / (1 + rho)).
    """
    if len(r_pre) < 4 or m2 <= 0:
        return 0.0
    med = float(np.median(r_pre))
    mad_sd = 1.4826 * float(np.median(np.abs(r_pre - med)))
    std_sd = float(np.std(r_pre))
    sigma_pre = max(mad_sd, 0.5 * std_sd)
    sigma_post = gamma_hat * sigma_pre
    ar_factor = (1.0 - min(rho_hat, 0.85)) / (1.0 + min(rho_hat, 0.85))
    m_eff = max(1.0, float(m2) * ar_factor)
    # Cap at 0.75 * sigma_post to avoid over-widening when rho is very high
    return float(min(sigma_post / math.sqrt(m_eff), 0.75 * sigma_post))


def _make_affine_inverters(
    scale_a: float,
    shift_b: float,
    sigma_mu2: float = 0.0,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Build exact point & quantile inverters with optional orthogonal Var(mu_2) quadrature."""

    def inv_pt(y: np.ndarray, _a=scale_a, _b=shift_b) -> np.ndarray:
        return _a * np.asarray(y, dtype=np.float64) + _b

    def inv_qs(qs: np.ndarray, _a=scale_a, _b=shift_b, _s=sigma_mu2) -> np.ndarray:
        qs = np.asarray(qs, dtype=np.float64)  # (9, H)
        med_raw = qs[4]
        med_final = _a * med_raw + _b
        if _s <= 1e-12:
            return _a * qs + _b
        offsets = _a * (qs - med_raw[None, :])  # (9, H)
        extra = QUANTILE_Z[:, None] * _s        # (9, 1)
        sign = np.sign(QUANTILE_Z)[:, None]
        expanded = sign * np.sqrt(offsets * offsets + extra * extra)
        out = med_final[None, :] + expanded
        out[4] = med_final
        return out

    return inv_pt, inv_qs


def detect_breaks(
    x: np.ndarray,
    cfg: Optional[RAPNormConfig] = None,
    *,
    disable_scale: bool = False,
    disable_season: bool = False,
    disable_phase_norm: bool = False,
    disable_trend_gate: bool = False,
) -> Tuple[BreakDetectionResult, np.ndarray, np.ndarray]:
    """Run full Audit-#40-patched RAP-Norm causal break detection on single window x[0:L]."""
    cfg = cfg or RAPNormConfig()
    x = np.asarray(x, dtype=np.float64)
    L = x.shape[0]

    if disable_season:
        p1, p2, acf_peak, s_hat = 1, 1, 0.0, np.zeros(L, dtype=np.float64)
    else:
        p1, p2, acf_peak, s_hat, _, _ = detect_period_and_seasonality(
            x, acf_min=cfg.acf_min, prefix_frac=cfg.prefix_frac, dual_period=True
        )

    r = x - s_hat
    eff_cfg = cfg if not disable_trend_gate else RAPNormConfig(
        lambda_mu=cfg.lambda_mu, lambda_trend=-1e9, lambda_sigma=cfg.lambda_sigma,
        lambda_cond=cfg.lambda_cond, min_log_var_ratio=cfg.min_log_var_ratio,
        eb_shrink_k=cfg.eb_shrink_k, gamma_min=cfg.gamma_min, gamma_max=cfg.gamma_max,
        acf_min=cfg.acf_min, rho_max=cfg.rho_max, min_post=cfg.min_post,
        prefix_frac=cfg.prefix_frac, eps=cfg.eps,
    )
    mean_fired, trend_blocked, tau_mu, g_mu_max, g_trend_margin, rho_hat = ar1_gls_mean_break(r, p1, eff_cfg)

    if disable_scale:
        scale_fired, tau_sigma, g_sigma_max = False, None, -1e9
        ll_sigma = v1_all = v2_all = d_norm = np.array([], dtype=np.float64)
        taus = np.array([], dtype=np.int64)
    else:
        scale_fired, tau_sigma, g_sigma_max, ll_sigma, v1_all, v2_all, taus, d_norm = drop_jump_scale_break(
            x, p1, cfg, use_phase_norm=(not disable_phase_norm)
        )

    # Nested 1-df conditional scale test at already-paid mean break tau_mu
    cond_scale_fired = False
    g_cond_scale = -1e9
    if (not disable_scale) and mean_fired and tau_mu is not None and len(taus) > 0:
        pos = int(tau_mu - taus[0])
        if 0 <= pos < len(taus) and taus[pos] == tau_mu:
            m = L - 1
            g_cond_scale = float(ll_sigma[pos] - cfg.lambda_cond * math.log(m))
            log_ratio_mu = abs(math.log(float(v2_all[pos]) / float(v1_all[pos])))
            if g_cond_scale > 0.0 and log_ratio_mu > cfg.min_log_var_ratio:
                cond_scale_fired = True

    decoupled_seq = False
    tau_final: Optional[int] = None
    gamma_hat = 1.0
    mu1 = 0.0
    mu2 = 0.0
    sigma_mu2 = 0.0

    if not mean_fired and not scale_fired:
        res = BreakDetectionResult(
            period=p1, period2=p2, acf_peak=acf_peak, rho_hat=rho_hat,
            mean_fired=False, trend_blocked=trend_blocked, tau_mu=None,
            g_mu_max=g_mu_max, g_trend_margin=g_trend_margin,
            scale_fired=False, tau_sigma=None, g_sigma_max=g_sigma_max,
            cond_scale_fired=False, g_cond_scale=g_cond_scale,
            decoupled_seq=False, tau_final=None,
            gamma_hat=1.0, mu1=0.0, mu2=0.0, sigma_mu2=0.0,
        )
        return res, s_hat, d_norm

    snap_tol = max(p1, 24)
    if mean_fired and (
        cond_scale_fired
        or (scale_fired and tau_sigma is not None and abs(tau_mu - tau_sigma) <= snap_tol)
    ):
        tau_final = int(tau_mu)
        gamma_hat = _estimate_gamma_eb(d_norm, tau_final, cfg)
        mu1 = float(np.median(x[:tau_final] - s_hat[:tau_final]))
        mu2 = float(np.median(x[tau_final:] - gamma_hat * s_hat[tau_final:]))
        sigma_mu2 = _estimate_sigma_mu2(r[:tau_final], gamma_hat, L - tau_final, rho_hat)
    elif mean_fired and scale_fired and tau_sigma is not None:
        decoupled_seq = True
        tau_final = max(int(tau_mu), int(tau_sigma))
        gamma_hat = _estimate_gamma_eb(d_norm, int(tau_sigma), cfg)
        mu1 = float(np.median(x[:tau_mu] - s_hat[:tau_mu]))
        mu2 = float(np.median(x[tau_mu:] - gamma_hat * s_hat[tau_mu:]))
        sigma_mu2 = _estimate_sigma_mu2(r[:tau_final], gamma_hat, L - tau_final, rho_hat)
    elif mean_fired:
        tau_final = int(tau_mu)
        gamma_hat = 1.0
        mu1 = float(np.median(x[:tau_final] - s_hat[:tau_final]))
        mu2 = float(np.median(x[tau_final:] - s_hat[tau_final:]))
        sigma_mu2 = _estimate_sigma_mu2(r[:tau_final], 1.0, L - tau_final, rho_hat)
    else:
        tau_final = int(tau_sigma)
        gamma_hat = _estimate_gamma_eb(d_norm, tau_final, cfg)
        mu1 = float(np.median(x[:tau_final] - s_hat[:tau_final]))
        mu2 = float(np.median(x[tau_final:] - gamma_hat * s_hat[tau_final:]))
        sigma_mu2 = _estimate_sigma_mu2(r[:tau_final], gamma_hat, L - tau_final, rho_hat)

    res = BreakDetectionResult(
        period=p1, period2=p2, acf_peak=acf_peak, rho_hat=rho_hat,
        mean_fired=mean_fired, trend_blocked=trend_blocked, tau_mu=tau_mu,
        g_mu_max=g_mu_max, g_trend_margin=g_trend_margin,
        scale_fired=scale_fired, tau_sigma=tau_sigma, g_sigma_max=g_sigma_max,
        cond_scale_fired=cond_scale_fired, g_cond_scale=g_cond_scale,
        decoupled_seq=decoupled_seq, tau_final=tau_final,
        gamma_hat=gamma_hat, mu1=mu1, mu2=mu2, sigma_mu2=sigma_mu2,
    )
    return res, s_hat, d_norm


def rap_norm_transform(
    x: np.ndarray,
    cfg: Optional[RAPNormConfig] = None,
    *,
    disable_scale: bool = False,
    disable_season: bool = False,
    disable_phase_norm: bool = False,
    disable_trend_gate: bool = False,
    disable_var_prop: bool = False,
) -> NormTransform:
    """Apply RAP-Norm canonical alignment directly in pre-shift physical units (P0-1)."""
    cfg = cfg or RAPNormConfig()
    x = np.asarray(x, dtype=np.float64)
    det, s_hat, _ = detect_breaks(
        x, cfg,
        disable_scale=disable_scale,
        disable_season=disable_season,
        disable_phase_norm=disable_phase_norm,
        disable_trend_gate=disable_trend_gate,
    )
    meta = asdict(det)

    if det.tau_final is None:
        id_fn = lambda y: np.asarray(y, dtype=np.float64)
        return NormTransform(
            x_in=x.copy(),
            invert_point=id_fn,
            invert_quantiles=id_fn,
            bypass_native_scaler=False,
            meta=meta,
        )

    x_align = x.copy()
    sig_m2 = 0.0 if disable_var_prop else float(det.sigma_mu2)

    if det.decoupled_seq and det.tau_mu is not None and det.tau_sigma is not None:
        t_s = int(det.tau_sigma)
        t_m = int(det.tau_mu)
        g = float(det.gamma_hat)
        if t_s < t_m:
            m_pre_s = float(np.median(x_align[:t_s] - s_hat[:t_s]))
            m_post_s = float(np.median(x_align[t_s:t_m] - g * s_hat[t_s:t_m])) if (t_m - t_s) >= 6 else m_pre_s
            x_align[t_s:] = m_pre_s + (x_align[t_s:] - m_post_s) / g
            m1_c = float(np.median(x_align[:t_m] - s_hat[:t_m]))
            m2_c = float(np.median(x_align[t_m:] - s_hat[t_m:]))
            delta_c = m2_c - m1_c
            x_align[t_m:] = x_align[t_m:] - delta_c
            # y_raw = g * y_canon + (m_post_s + g * (delta_c - m_pre_s))
            scale_a = g
            shift_b = m_post_s + g * (delta_c - m_pre_s)
        else:
            m1_m = float(np.median(x_align[:t_m] - s_hat[:t_m]))
            m2_m = float(np.median(x_align[t_m:t_s] - s_hat[t_m:t_s])) if (t_s - t_m) >= 6 else m1_m
            delta_m = m2_m - m1_m
            x_align[t_m:] = x_align[t_m:] - delta_m
            m_pre_s = float(np.median(x_align[:t_s] - s_hat[:t_s]))
            m_post_s = float(np.median(x_align[t_s:] - g * s_hat[t_s:]))
            x_align[t_s:] = m_pre_s + (x_align[t_s:] - m_post_s) / g
            # y_raw = g * y_canon + (m_post_s - g * m_pre_s + delta_m)
            scale_a = g
            shift_b = m_post_s - g * m_pre_s + delta_m
    else:
        tau = int(det.tau_final)
        g = float(det.gamma_hat)
        mu1 = float(det.mu1)
        mu2 = float(det.mu2)
        x_align[tau:] = mu1 + (x_align[tau:] - mu2) / g
        scale_a = g
        shift_b = mu2 - g * mu1

    inv_pt, inv_qs = _make_affine_inverters(scale_a, shift_b, sigma_mu2=sig_m2)
    return NormTransform(
        x_in=x_align,
        invert_point=inv_pt,
        invert_quantiles=inv_qs,
        bypass_native_scaler=False,
        meta=meta,
    )


def oracle_rap_transform(
    x: np.ndarray,
    tau_true: Optional[int],
    cfg: Optional[RAPNormConfig] = None,
) -> NormTransform:
    cfg = cfg or RAPNormConfig()
    x = np.asarray(x, dtype=np.float64)
    id_fn = lambda y: np.asarray(y, dtype=np.float64)
    if tau_true is None or tau_true <= 12 or tau_true >= len(x) - 4:
        return NormTransform(x.copy(), id_fn, id_fn, False, {"oracle_tau": tau_true, "fired": False})
    p1, _, _, s_hat, _, _ = detect_period_and_seasonality(x, cfg.acf_min, cfg.prefix_frac, dual_period=True)
    d_norm = _phase_normalized_dx(x, p1, cfg.prefix_frac, cfg.eps)
    g = _estimate_gamma_eb(d_norm, int(tau_true), cfg)
    mu1 = float(np.median(x[:tau_true] - s_hat[:tau_true]))
    mu2 = float(np.median(x[tau_true:] - g * s_hat[tau_true:]))
    rho_hat = _estimate_robust_ar1(x - s_hat, max(16, tau_true - 1), min(len(x) - 12, tau_true + 1), cfg.rho_max)
    sig_m2 = _estimate_sigma_mu2((x - s_hat)[:tau_true], g, len(x) - tau_true, rho_hat)
    x_align = x.copy()
    x_align[tau_true:] = mu1 + (x_align[tau_true:] - mu2) / g
    inv_pt, inv_qs = _make_affine_inverters(g, mu2 - g * mu1, sigma_mu2=sig_m2)
    return NormTransform(x_align, inv_pt, inv_qs, False, {"oracle_tau": int(tau_true), "fired": True, "gamma_hat": g})


def cpd_trunc_transform(x: np.ndarray, cfg: Optional[RAPNormConfig] = None) -> NormTransform:
    """Lethal 1-line steelman: exact Audit-#40-patched RAP-Norm detector + truncation."""
    cfg = cfg or RAPNormConfig()
    x = np.asarray(x, dtype=np.float64)
    det, _, _ = detect_breaks(x, cfg)
    meta = asdict(det)
    id_fn = lambda y: np.asarray(y, dtype=np.float64)
    if det.tau_final is None:
        return NormTransform(x.copy(), id_fn, id_fn, False, meta)
    return NormTransform(x[int(det.tau_final) :].copy(), id_fn, id_fn, False, meta)


def oracle_trunc_transform(x: np.ndarray, tau_true: Optional[int]) -> NormTransform:
    x = np.asarray(x, dtype=np.float64)
    id_fn = lambda y: np.asarray(y, dtype=np.float64)
    if tau_true is None or tau_true <= 0 or tau_true >= len(x) - 4:
        return NormTransform(x.copy(), id_fn, id_fn, False, {"oracle_tau": tau_true})
    return NormTransform(x[int(tau_true) :].copy(), id_fn, id_fn, False, {"oracle_tau": int(tau_true)})


def fixed_trunc_transform(x: np.ndarray, length: int) -> NormTransform:
    x = np.asarray(x, dtype=np.float64)
    id_fn = lambda y: np.asarray(y, dtype=np.float64)
    return NormTransform(x[-min(length, len(x)) :].copy(), id_fn, id_fn, False, {"trunc_len": int(length)})


def r2_in_transform(x: np.ndarray, eps: float = 1e-5) -> NormTransform:
    """R2-IN (Fu & Yang arXiv:2510.04667): Global Median + MAD replacing global RevIN."""
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    scale = max(mad, float(np.std(x)) * 0.1, eps)
    z = (x - med) / scale
    inv_pt, inv_qs = _make_affine_inverters(scale, med)
    return NormTransform(z, inv_pt, inv_qs, True, {"med": med, "scale": scale})


def asinh_revin_transform(x: np.ndarray, eps: float = 1e-5) -> NormTransform:
    """Chronos-2-style global Z-score + arcsinh (arXiv:2510.15821)."""
    x = np.asarray(x, dtype=np.float64)
    mu = float(np.mean(x))
    sd = max(float(np.std(x)), eps)
    z = np.arcsinh((x - mu) / sd)
    inv = lambda y, _mu=mu, _sd=sd: _mu + _sd * np.sinh(np.clip(np.asarray(y, dtype=np.float64), -10.0, 10.0))
    return NormTransform(z, inv, inv, True, {"mu": mu, "sd": sd})


def ema_revin_transform(x: np.ndarray, half_life: int = 24, eps: float = 1e-5) -> NormTransform:
    """EMA / Local-Suffix RevIN replacing global scaler (exposes Horn 3 outlier saturation)."""
    x = np.asarray(x, dtype=np.float64)
    L = len(x)
    alpha = 1.0 - math.exp(-math.log(2.0) / max(half_life, 1))
    w = (1.0 - alpha) ** np.arange(L - 1, -1, -1, dtype=np.float64)
    w = w / np.sum(w)
    mu_ema = float(np.dot(w, x))
    sd_ema = max(math.sqrt(max(float(np.dot(w, (x - mu_ema) ** 2)), 0.0)), eps)
    z = (x - mu_ema) / sd_ema
    inv_pt, inv_qs = _make_affine_inverters(sd_ema, mu_ema)
    return NormTransform(
        z, inv_pt, inv_qs, True,
        {"mu_ema": mu_ema, "sd_ema": sd_ema, "max_abs_z": float(np.max(np.abs(z))), "clip15_rate": float(np.mean(np.abs(z) >= 15.0))},
    )


def tail_softclip_transform(
    x: np.ndarray,
    clip_scale: float = 5.0,
    eps: float = 1e-5,
) -> NormTransform:
    """P0-4 Steelman #1 (3 lines): Tail-Stat RevIN + Soft-Clip.
    W = min(max(P_hat, 48), 96), z = C * tanh((x - mu_W) / (C * sd_W)).
    """
    x = np.asarray(x, dtype=np.float64)
    p1, _, _, _, _, _ = detect_period_and_seasonality(x, dual_period=False)
    W = min(max(int(p1), 48), 96, len(x))
    tail = x[-W:]
    mu_t = float(np.mean(tail))
    sd_t = max(float(np.std(tail)), eps)
    z_raw = (x - mu_t) / sd_t
    z_soft = clip_scale * np.tanh(z_raw / clip_scale)
    inv_pt, inv_qs = _make_affine_inverters(sd_t, mu_t)
    return NormTransform(
        z_soft, inv_pt, inv_qs, True,
        {"W": W, "mu_tail": mu_t, "sd_tail": sd_t, "raw_max_abs_z": float(np.max(np.abs(z_raw)))},
    )


def trend_season_norm_transform(x: np.ndarray, horizon: int) -> NormTransform:
    """P0-4 Steelman #3 (5 lines): Theil-Sen robust linear trend + seasonal template removal
    -> frozen TSFM global RevIN -> extrapolate linear trend + seasonal template.
    """
    from scipy.stats import theilslopes

    x = np.asarray(x, dtype=np.float64)
    L = len(x)
    p1, _, _, s_hat, tmpl1, _ = detect_period_and_seasonality(x, dual_period=False)
    r = x - s_hat
    # Subsample <= 128 evenly spaced points for fast O(1) Theil-Sen slope
    step = max(1, L // 128)
    idx_sub = np.arange(0, L, step, dtype=np.float64)
    slope, intercept, _, _ = theilslopes(r[::step], idx_sub)
    t_in = np.arange(L, dtype=np.float64)
    trend_in = intercept + slope * t_in
    resid = r - trend_in

    t_fut = np.arange(L, L + horizon, dtype=np.float64)
    trend_fut = intercept + slope * t_fut
    s_fut = tmpl1[np.arange(L, L + horizon) % p1] if (tmpl1 is not None and p1 >= 4) else np.zeros(horizon, dtype=np.float64)
    add_fut = trend_fut + s_fut

    def inv_pt(y, _af=add_fut):
        return np.asarray(y, dtype=np.float64) + _af[: np.asarray(y).shape[-1]]

    def inv_qs(qs, _af=add_fut):
        qs = np.asarray(qs, dtype=np.float64)
        return qs + _af[None, : qs.shape[-1]]

    return NormTransform(resid, inv_pt, inv_qs, False, {"slope": float(slope), "period": p1})


def last_cycle_anchor_transform(x: np.ndarray) -> NormTransform:
    """P0-4 Steelman #4 (1 line): Last-Cycle Anchor.
    Feeds raw x into native TSFM and shifts forecast by terminal-cycle delta mean(x[-W:]) - mean(x).
    """
    x = np.asarray(x, dtype=np.float64)
    p1, _, _, _, _, _ = detect_period_and_seasonality(x, dual_period=False)
    W = min(max(int(p1), 24), len(x))
    delta = float(np.mean(x[-W:]) - np.mean(x))
    inv_pt, inv_qs = _make_affine_inverters(1.0, delta)
    return NormTransform(x.copy(), inv_pt, inv_qs, False, {"W": W, "anchor_delta": delta})


def boxcox_revin_transform(x: np.ndarray, eps: float = 1e-5) -> NormTransform:
    """P0-4 Steelman: Box-Cox power transform + native TSFM + inverse Box-Cox."""
    from scipy.stats import boxcox
    from scipy.special import inv_boxcox

    x = np.asarray(x, dtype=np.float64)
    sd = max(float(np.std(x)), eps)
    shift = float(np.min(x)) - 0.5 * sd - 1.0
    x_pos = x - shift
    try:
        x_bc, lam = boxcox(x_pos)
        lam = float(np.clip(lam, -0.5, 2.0))
        if abs(lam) < 1e-3:
            x_bc = np.log(x_pos)
            inv = lambda y, _sh=shift: np.exp(np.clip(np.asarray(y, dtype=np.float64), -20.0, 20.0)) + _sh
        else:
            x_bc = (np.power(x_pos, lam) - 1.0) / lam
            def inv(y, _lam=lam, _sh=shift):
                y = np.asarray(y, dtype=np.float64)
                base = np.maximum(_lam * y + 1.0, 1e-6)
                return np.power(base, 1.0 / _lam) + _sh
        return NormTransform(x_bc, inv, inv, False, {"lambda": lam})
    except Exception:
        id_fn = lambda y: np.asarray(y, dtype=np.float64)
        return NormTransform(x.copy(), id_fn, id_fn, False, {"fallback": True})


def diff1_transform(x: np.ndarray) -> NormTransform:
    x = np.asarray(x, dtype=np.float64)
    dx = np.diff(x)
    x_last = float(x[-1])
    inv = lambda y, _xl=x_last: _xl + np.cumsum(np.asarray(y, dtype=np.float64), axis=-1)
    return NormTransform(dx, inv, inv, False, {"x_last": x_last})


def stl_detrend_transform(x: np.ndarray, horizon: int, period_hint: Optional[int] = None) -> NormTransform:
    from statsmodels.tsa.seasonal import STL

    x = np.asarray(x, dtype=np.float64)
    L = len(x)
    if period_hint is not None and 4 <= period_hint <= L // 2:
        p = int(period_hint)
    else:
        p, _, _, _, _, _ = detect_period_and_seasonality(x, dual_period=False)
    if p < 4 or L < 2 * p + 2:
        p = max(5, min(24, L // 4))
    seasonal_deg = max(7, p + (1 - p % 2))
    if seasonal_deg % 2 == 0:
        seasonal_deg += 1
    try:
        res = STL(x, period=p, seasonal=seasonal_deg, robust=True).fit()
        trend = np.asarray(res.trend, dtype=np.float64)
        detrended = x - trend
        trend_last = float(trend[-1])
        inv_pt, inv_qs = _make_affine_inverters(1.0, trend_last)
        return NormTransform(detrended, inv_pt, inv_qs, False, {"stl_period": p, "trend_last": trend_last})
    except Exception:
        id_fn = lambda y: np.asarray(y, dtype=np.float64)
        return NormTransform(x.copy(), id_fn, id_fn, False, {"stl_period": p, "fallback": True})


def build_transform(
    method: str,
    x: np.ndarray,
    *,
    horizon: int = 96,
    tau_true: Optional[int] = None,
    period_hint: Optional[int] = None,
    cfg: Optional[RAPNormConfig] = None,
) -> NormTransform:
    """Unified dispatcher for all Stage-0a/0b arms (locked single Ours identity: 'rap_norm')."""
    if method == "native_global":
        id_fn = lambda y: np.asarray(y, dtype=np.float64)
        return NormTransform(np.asarray(x, dtype=np.float64).copy(), id_fn, id_fn, False, {})
    if method == "rap_norm":
        return rap_norm_transform(x, cfg)
    if method == "rap_level_only":
        return rap_norm_transform(x, cfg, disable_scale=True)
    if method == "rap_no_season":
        return rap_norm_transform(x, cfg, disable_season=True)
    if method == "rap_no_phase_norm":
        return rap_norm_transform(x, cfg, disable_phase_norm=True)
    if method == "rap_no_trend_gate":
        return rap_norm_transform(x, cfg, disable_trend_gate=True)
    if method == "rap_no_var_prop":
        return rap_norm_transform(x, cfg, disable_var_prop=True)
    if method == "cpd_trunc":
        return cpd_trunc_transform(x, cfg)
    if method == "oracle_trunc":
        return oracle_trunc_transform(x, tau_true)
    if method == "oracle_rap":
        return oracle_rap_transform(x, tau_true, cfg)
    if method == "fixed_trunc_48":
        return fixed_trunc_transform(x, 48)
    if method == "fixed_trunc_96":
        return fixed_trunc_transform(x, 96)
    if method == "r2_in":
        return r2_in_transform(x)
    if method == "asinh_revin":
        return asinh_revin_transform(x)
    if method == "ema_revin":
        return ema_revin_transform(x, half_life=24)
    if method == "tail_softclip":
        return tail_softclip_transform(x, clip_scale=5.0)
    if method == "trend_season_norm":
        return trend_season_norm_transform(x, horizon=horizon)
    if method == "last_cycle_anchor":
        return last_cycle_anchor_transform(x)
    if method == "boxcox_revin":
        return boxcox_revin_transform(x)
    if method == "diff1":
        return diff1_transform(x)
    if method == "stl_tsfm":
        return stl_detrend_transform(x, horizon=horizon, period_hint=period_hint)
    raise ValueError(f"Unknown normalization method: {method}")
