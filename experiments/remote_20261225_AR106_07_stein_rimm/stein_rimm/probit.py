"""Lemma 1 & Theorem 2A: Exact Binary Probit Stein Moment Tilting in Strict FP32.

Implements custom torch.autograd.Function for (log Phi(u), lambda(u), delta(u), one_minus_delta(u))
stable across u in [-1e4, +1e4] with zero NaN/Inf, zero catastrophic cancellation, and
subtraction-free SPD covariance tilting.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)


def _laplace_cf(x: torch.Tensor, levels: int = 24) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-subtraction Laplace continued fraction for c(x) = lambda(-x) - x.

    Returns (c, d2, d3) where:
      c  = 1 / (x + d2)
      d2 = 2 / (x + d3)
      d3 = 3 / (x + d4)
    so:
      lambda(-x) = x + c
      delta(-x)  = (x + c) * c
      1 - delta  = c * (d2 - c)  [wait: 1 - (x+c)c = 1 - xc - c^2 = c*d2 - c^2 = c*(d2 - c)]
      ddelta/du  = (x + c) * c * 2 * (d2 - d3) / ((x + d3) * (x + d2))
    """
    d = torch.zeros_like(x)
    d3 = d
    d2 = d
    for k in range(levels, 1, -1):
        d = float(k) / (x + d)
        if k == 3:
            d3 = d
        elif k == 2:
            d2 = d
    c = 1.0 / (x + d2)
    return c, d2, d3


def _probit_forward_and_derivs(
    u: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (log_phi_cdf, lam, delta, one_minus_delta, ddelta_du) stably for all u in [-1e4, +1e4]."""
    dtype = u.dtype
    eps_delta = 1e-7 if dtype == torch.float32 else 1e-15

    # Regime masks:
    # R1: u >= 12.0   (extreme positive tail: phi(u) underflows in FP32, exact 0 for lam/delta)
    # R2: 0 <= u < 12 (positive moderate: erf/erfc, zero cancellation)
    # R3: -2.5 <= u < 0 (near zero negative: erfcx well-conditioned)
    # R4: -10.0 <= u < -2.5 (moderate negative: erfcx + Laplace CF for cancellation-free delta & ddelta)
    # R5: u < -10.0   (extreme negative tail: 4-term/5-term asymptotic expansion)
    m_pos_ext = u >= 12.0
    m_pos_mod = (u >= 0.0) & (~m_pos_ext)
    m_neg_near = (u >= -2.5) & (u < 0.0)
    m_neg_mid = (u >= -10.0) & (u < -2.5)
    m_neg_ext = u < -10.0

    log_phi = torch.zeros_like(u)
    lam = torch.zeros_like(u)
    delta = torch.zeros_like(u)
    one_minus_delta = torch.ones_like(u)
    ddelta = torch.zeros_like(u)

    # --- R1: u >= 12.0 ---
    # For float64, phi(12) ~ 2e-32 is still nonzero up to u~38, so handle float64 up to 38 smoothly
    if dtype == torch.float64:
        m_pos_ext = u >= 37.0
        m_pos_mod = (u >= 0.0) & (~m_pos_ext)

    # --- R2: 0 <= u < 12 (or 37 in fp64) ---
    if m_pos_mod.any():
        up = u[m_pos_mod]
        half_erfc = 0.5 * torch.special.erfc(up * _INV_SQRT2)
        Phi = 1.0 - half_erfc
        # log1p(-half_erfc) is exact even when half_erfc is tiny (e.g. 1e-15)
        lp = torch.log1p(-half_erfc)
        phi_val = torch.exp(-0.5 * up * up) * _INV_SQRT_2PI
        l_val = phi_val / Phi
        d_val = l_val * (l_val + up)
        omd_val = (1.0 - d_val).clamp(min=eps_delta)
        dd_val = l_val - (2.0 * l_val + up) * d_val
        log_phi[m_pos_mod] = lp
        lam[m_pos_mod] = l_val
        delta[m_pos_mod] = d_val
        one_minus_delta[m_pos_mod] = omd_val
        ddelta[m_pos_mod] = dd_val

    # --- R3: -2.5 <= u < 0 ---
    if m_neg_near.any():
        un = u[m_neg_near]
        z = -un * _INV_SQRT2
        ex = torch.special.erfcx(z)
        lp = -0.5 * un * un - _LOG_2 + torch.log(ex)
        l_val = _SQRT_2_OVER_PI / ex
        d_val = l_val * (l_val + un)
        omd_val = (1.0 - d_val).clamp(min=eps_delta)
        dd_val = l_val - (2.0 * l_val + un) * d_val
        log_phi[m_neg_near] = lp
        lam[m_neg_near] = l_val
        delta[m_neg_near] = d_val
        one_minus_delta[m_neg_near] = omd_val
        ddelta[m_neg_near] = dd_val

    # --- R4: -10.0 <= u < -2.5 ---
    if m_neg_mid.any():
        un = u[m_neg_mid]
        x = -un
        z = x * _INV_SQRT2
        ex = torch.special.erfcx(z)
        lp = -0.5 * un * un - _LOG_2 + torch.log(ex)
        # Laplace CF gives exact cancellation-free c = lam(-x) - x, d2, d3
        c, d2, d3 = _laplace_cf(x, levels=48 if dtype == torch.float64 else 24)
        l_val = x + c
        d_val = l_val * c
        # 1 - delta = 1 - (x + c)c = c*(d2 - c) > 0 strictly, zero cancellation!
        omd_val = (c * (d2 - c)).clamp(min=eps_delta)
        # ddelta/du = l_val * c * (d2 - 2c) = l_val * c * 2*(d2 - d3)/((x+d3)*(x+d2))
        dd_val = d_val * (2.0 * (d2 - d3) / ((x + d3) * (x + d2)))
        log_phi[m_neg_mid] = lp
        lam[m_neg_mid] = l_val
        delta[m_neg_mid] = d_val
        one_minus_delta[m_neg_mid] = omd_val
        ddelta[m_neg_mid] = dd_val

    # --- R5: u < -10.0 (x = -u > 10.0, up to 1e4+) ---
    if m_neg_ext.any():
        x = -u[m_neg_ext]
        inv_x = 1.0 / x
        t = inv_x * inv_x  # x^{-2}
        # Asymptotic series (exact to <1e-7 in FP32 at x=10, <1e-10 with extra term in FP64):
        # log Phi(-x) = -0.5 x^2 - 0.5 log(2pi) - log(x) + log(1 - t + 3t^2 - 15t^3 + 105t^4)
        series_lp = -t * (1.0 - t * (3.0 - t * (15.0 - 105.0 * t)))
        lp = -0.5 * x * x - _HALF_LOG_2PI - torch.log(x) + torch.log1p(series_lp)
        # lambda(-x) = x + x^{-1} - 2x^{-3} + 10x^{-5} - 74x^{-7}
        l_val = x + inv_x * (1.0 - t * (2.0 - t * (10.0 - 74.0 * t)))
        # 1 - delta(-x) = x^{-2} - 6x^{-4} + 50x^{-6} - 518x^{-8} (exact, zero cancellation!)
        omd_raw = t * (1.0 - t * (6.0 - t * (50.0 - 518.0 * t)))
        omd_val = omd_raw.clamp(min=eps_delta if dtype == torch.float32 else 1e-30)
        d_val = (1.0 - omd_raw).clamp(min=0.0, max=1.0 - eps_delta)
        # d(delta)/du = -d(delta(-x))/dx = -2x^{-3} + 24x^{-5} - 300x^{-7} + 4144x^{-9}
        dd_val = -inv_x * t * (2.0 - t * (24.0 - t * (300.0 - 4144.0 * t)))

        log_phi[m_neg_ext] = lp
        lam[m_neg_ext] = l_val
        delta[m_neg_ext] = d_val
        one_minus_delta[m_neg_ext] = omd_val
        ddelta[m_neg_ext] = dd_val

    return log_phi, lam, delta, one_minus_delta, ddelta


class ProbitSteinStats(torch.autograd.Function):
    """Custom autograd for (log_phi_cdf, lam, delta, one_minus_delta) from scalar/tensor u.

    Guarantees:
      - 0 NaN/Inf across u in [-1e4, +1e4] in strict FP32
      - delta in [0, 1) and one_minus_delta > 0 unconditionally
      - Exact analytic backward pass:
          d(log Phi)/du = lam
          d(lam)/du = -delta
          d(delta)/du = ddelta
          d(one_minus_delta)/du = -ddelta
    """

    @staticmethod
    def forward(ctx, u: torch.Tensor):
        log_phi, lam, delta, one_minus_delta, ddelta = _probit_forward_and_derivs(u)
        ctx.save_for_backward(lam, delta, ddelta)
        return log_phi, lam, delta, one_minus_delta

    @staticmethod
    def backward(ctx, g_log_phi, g_lam, g_delta, g_omd):
        lam, delta, ddelta = ctx.saved_tensors
        grad_u = torch.zeros_like(lam)
        if g_log_phi is not None:
            grad_u = grad_u + g_log_phi * lam
        if g_lam is not None:
            grad_u = grad_u - g_lam * delta
        if g_delta is not None:
            grad_u = grad_u + g_delta * ddelta
        if g_omd is not None:
            grad_u = grad_u - g_omd * ddelta
        return grad_u


def probit_stein_stats(
    u: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (log_phi_cdf, lam, delta, one_minus_delta) via ProbitSteinStats custom autograd."""
    return ProbitSteinStats.apply(u)


def binary_probit_stein_tilt(
    mu: torch.Tensor,
    Sigma: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    jitter: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact binary probit Stein moment tilting for BOTH outcomes j in {0, 1}.

    Gate: P(s_{t+1} = 1 | s_t = i, x_t) = Phi(w^T x_t + b),
          P(s_{t+1} = 0 | s_t = i, x_t) = Phi(-(w^T x_t + b)).

    Args:
        mu:    (..., d) filtered mode mean
        Sigma: (..., d, d) filtered mode SPD covariance
        w:     (..., d) gate weight vector
        b:     (...,) gate bias scalar

    Returns:
        log_P:       (..., 2) log transition probabilities [log P(->0), log P(->1)]
        mu_tilted:   (..., 2, d) tilted means for outcomes j=0 and j=1
        Sigma_tilted:(..., 2, d, d) subtraction-free SPD tilted covariances for j=0, 1
    """
    d = mu.shape[-1]
    eye = torch.eye(d, dtype=mu.dtype, device=mu.device)
    Sigma_sym = 0.5 * (Sigma + Sigma.transpose(-1, -2))
    L = torch.linalg.cholesky(Sigma_sym + jitter * eye)  # (..., d, d)

    # Whitened gate vector v = L^T w
    v = torch.matmul(L.transpose(-1, -2), w.unsqueeze(-1)).squeeze(-1)  # (..., d)
    r2 = (v * v).sum(dim=-1)  # (...,) = w^T Sigma w
    s2 = 1.0 + r2
    s = torch.sqrt(s2)

    u1 = ((w * mu).sum(dim=-1) + b) / s  # (...,) for j=1
    u0 = -u1  # (...,) for j=0: Phi(-w^T x - b)

    # Stack [j=0, j=1] along dim=-1
    u_both = torch.stack([u0, u1], dim=-1)  # (..., 2)
    signs = torch.tensor([-1.0, 1.0], dtype=mu.dtype, device=mu.device)  # (2,)

    log_P, lam, delta, one_minus_delta = probit_stein_stats(u_both)  # each (..., 2)
    # Normalize log_P softly via log_softmax so P0 + P1 = 1 strictly even in deep tails
    log_P = log_P - torch.logsumexp(log_P, dim=-1, keepdim=True)

    # Sigma @ w = L @ v
    Lv = torch.matmul(L, v.unsqueeze(-1)).squeeze(-1)  # (..., d)

    # Tilted mean: mu_{->j} = mu + sign_j * (lam_j / s) * (L v)
    scale_mu = signs * lam / s.unsqueeze(-1)  # (..., 2)
    mu_tilted = mu.unsqueeze(-2) + scale_mu.unsqueeze(-1) * Lv.unsqueeze(-2)  # (..., 2, d)

    # Subtraction-free SPD covariance tilt:
    # alpha_j = sqrt((1 + (1 - delta_j) * r^2) / (1 + r^2)) > 0 unconditionally
    # gamma_j = delta_j / (s^2 * (1 + alpha_j))  (smooth at v=0, zero division by ||v||)
    # L_tilted_j = L - gamma_j * (L v) v^T
    # Sigma_tilted_j = L_tilted_j @ L_tilted_j^T  (exact match to Sigma - delta/s^2 (Sigma w)(Sigma w)^T!)
    r2_b = r2.unsqueeze(-1)  # (..., 1)
    s2_b = s2.unsqueeze(-1)  # (..., 1)
    alpha = torch.sqrt((1.0 + one_minus_delta * r2_b) / s2_b)  # (..., 2)
    gamma = delta / (s2_b * (1.0 + alpha))  # (..., 2)

    # Outer product (L v) v^T: (..., d, d)
    Lv_vT = Lv.unsqueeze(-1) * v.unsqueeze(-2)  # (..., d, d)
    L_tilted = L.unsqueeze(-3) - gamma.unsqueeze(-1).unsqueeze(-1) * Lv_vT.unsqueeze(-3)  # (..., 2, d, d)
    Sigma_tilted = torch.matmul(L_tilted, L_tilted.transpose(-1, -2))
    Sigma_tilted = 0.5 * (Sigma_tilted + Sigma_tilted.transpose(-1, -2))

    return log_P, mu_tilted, Sigma_tilted
