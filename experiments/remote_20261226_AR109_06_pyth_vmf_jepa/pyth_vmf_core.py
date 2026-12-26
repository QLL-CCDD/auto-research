"""Core mathematical primitives for AR109-06 (PythVMF-JEPA).

Implements:
1. Orthogonal projection onto the centered LayerNorm hyperplane H_0 = {v : 1^T v = 0}.
2. Spherical Pythagorean conditional variance V_hat_j = d(1 - r_bar_j^2) and Law of Total
   Spherical Variance decomposition.
3. Exact Theorem 1b d=4 L1-median norm-overshoot counterexample verification.
4. Overflow-free Amos/Gautschi continued-fraction + Riccati asymptotic evaluation of
   A_p(kappa) = I_{p/2}(kappa) / I_{p/2-1}(kappa), exact Newton-Raphson inversion
   kappa = A_p^{-1}(r_bar), exact derivative A_p'(kappa), and uniform Olver asymptotic
   log Z_p(kappa) & context aleatoric entropy H(kappa).
5. Self-Calibrated Pivotal Surprisal Z_j, Excess Surprisal Delta I_j, Total vMF NLL I_j,
   and all Veto-1a..1g scoring primitives.
6. Custom torch.autograd.Function for overflow-free Bounded Natural-Parameter
   beta-vMF-NLL (zero extra parameters, exact bounded gradient norm <= 2).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
import torch


def project_h0(z: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection onto H_0 = {v in R^d : 1^T v = 0}."""
    return z - z.mean(dim=-1, keepdim=True)


def compute_sphere_geometry(
    z_pred: torch.Tensor,
    h_target: torch.Tensor,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Extract raw & clipped hyperspherical Pythagorean geometry from predictor & target.

    Args:
        z_pred: [..., d] unnormalized predictor output.
        h_target: [..., d] LayerNorm target token on S_0^{d-2}(sqrt(d)).
        eps: clamping margin for vMF inversion on (eps, 1 - eps).

    Returns:
        Dictionary of tensors with shape [...].
    """
    d = z_pred.shape[-1]
    sqrt_d = math.sqrt(float(d))

    z_perp = project_h0(z_pred)
    h_perp = project_h0(h_target)

    z_norm = torch.linalg.vector_norm(z_perp, dim=-1)
    h_norm = torch.linalg.vector_norm(h_perp, dim=-1)

    r_bar_raw = z_norm / sqrt_d
    r_bar_clipped = r_bar_raw.clamp(min=eps, max=1.0 - eps)

    # Exact raw Pythagorean norm deficit (can be negative if L1 median overshoots r_bar > 1)
    v_hat_raw = float(d) * (1.0 - r_bar_raw * r_bar_raw)
    v_hat_clipped = float(d) * (1.0 - r_bar_clipped * r_bar_clipped)

    cos_sim = (z_perp * h_perp).sum(dim=-1) / (
        z_norm.clamp_min(1e-12) * h_norm.clamp_min(1e-12)
    )
    cos_sim = cos_sim.clamp(-1.0, 1.0)

    diff_perp = z_perp - h_perp
    e_sq_perp = (diff_perp * diff_perp).sum(dim=-1)
    e_l1_raw = (z_pred - h_target).abs().mean(dim=-1)
    e_mse_raw = ((z_pred - h_target) ** 2).mean(dim=-1)

    off_h0_sq = (z_pred.mean(dim=-1) ** 2) * float(d)
    target_mean_abs = h_target.mean(dim=-1).abs()
    target_radius_err = (torch.linalg.vector_norm(h_target, dim=-1) - sqrt_d).abs() / sqrt_d

    return {
        "z_perp": z_perp,
        "r_bar_raw": r_bar_raw,
        "r_bar": r_bar_clipped,
        "v_hat_raw": v_hat_raw,
        "v_hat": v_hat_clipped,
        "cos_sim": cos_sim,
        "e_sq_perp": e_sq_perp,
        "e_l1_raw": e_l1_raw,
        "e_mse_raw": e_mse_raw,
        "off_h0_sq": off_h0_sq,
        "target_mean_abs": target_mean_abs,
        "target_radius_err": target_radius_err,
    }


def verify_law_of_total_spherical_variance(
    z_preds_k: torch.Tensor,
) -> Dict[str, float]:
    """Verify exact Law of Total Spherical Variance across K context masks.

    Args:
        z_preds_k: [K, ..., d] predictor outputs for the same target token across K masks.
    """
    d = float(z_preds_k.shape[-1])
    z_perp_k = project_h0(z_preds_k.to(torch.float64))
    z_bar = z_perp_k.mean(dim=0)

    total_var = d - (z_bar * z_bar).sum(dim=-1)
    mean_within_aleatoric = (d - (z_perp_k * z_perp_k).sum(dim=-1)).mean(dim=0)
    between_mask_disagreement = ((z_perp_k - z_bar.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)

    residual = (total_var - (mean_within_aleatoric + between_mask_disagreement)).abs()
    return {
        "max_abs_identity_residual": float(residual.max().item()),
        "mean_total_var": float(total_var.mean().item()),
        "mean_within_aleatoric_vhat": float(mean_within_aleatoric.mean().item()),
        "mean_between_mask_disagreement": float(between_mask_disagreement.mean().item()),
        "aleatoric_share": float(
            (mean_within_aleatoric.mean() / total_var.mean().clamp_min(1e-12)).item()
        ),
    }


def verify_theorem1b_d4_counterexample() -> Dict[str, float]:
    """Exact d=4 L1-median norm-overshoot counterexample (Theorem 1b)."""
    scale = 2.0 / math.sqrt(6.0)
    pts = np.array(
        [
            [1.0, 1.0, 0.0, -2.0],
            [1.0, 0.0, 1.0, -2.0],
            [0.0, 1.0, 1.0, -2.0],
        ],
        dtype=np.float64,
    ) * scale
    mean_sum = np.abs(pts.sum(axis=-1)).max()
    sq_norms = (pts ** 2).sum(axis=-1)

    l2_opt = pts.mean(axis=0)
    l2_opt_perp = l2_opt - l2_opt.mean()
    l2_norm_sq = float((l2_opt_perp ** 2).sum())

    l1_med = np.median(pts, axis=0)
    l1_med_perp = l1_med - l1_med.mean()
    l1_norm_sq = float((l1_med_perp ** 2).sum())
    r_bar_l1 = math.sqrt(l1_norm_sq / 4.0)
    v_hat_l1 = 4.0 - l1_norm_sq

    return {
        "d": 4,
        "max_target_sum_abs": float(mean_sum),
        "target_sq_norms": [float(x) for x in sq_norms],
        "l2_opt_norm_sq": l2_norm_sq,
        "l2_opt_v_hat": float(4.0 - l2_norm_sq),
        "l1_median_raw_sum": float(l1_med.sum()),
        "l1_median_perp_norm_sq": l1_norm_sq,
        "l1_median_r_bar": r_bar_l1,
        "l1_median_v_hat": v_hat_l1,
        "overshoot_verified": bool(abs(l1_norm_sq - 4.5) < 1e-12 and v_hat_l1 < 0.0),
    }


@lru_cache(maxsize=64)
def _riccati_asymptotic_coeffs(p: int, order: int = 14) -> Tuple[float, ...]:
    """Exact Riccati ODE coefficients c_m(p) for A_p(kappa) ~ 1 - sum_{m=1}^M c_m kappa^{-m}.

    Derived from A_p'(k) = 1 - A_p(k)^2 - ((p-1)/k) A_p(k):
      c_1 = (p - 1) / 2
      c_m = 0.5 * (sum_{j=1}^{m-1} c_j c_{m-j} + (m - p) c_{m-1})
    """
    pf = float(p)
    c = [0.0] * (order + 1)
    c[1] = 0.5 * (pf - 1.0)
    for m in range(2, order + 1):
        conv = sum(c[j] * c[m - j] for j in range(1, m))
        c[m] = 0.5 * (conv + (float(m) - pf) * c[m - 1])
    return tuple(c[1:])


@lru_cache(maxsize=8)
def _olver_u_poly_coeffs(max_k: int = 6) -> Tuple[Tuple[float, ...], ...]:
    """Generate exact Olver uniform asymptotic polynomials u_k(t) (DLMF 10.41.10).

    Recurrence:
      u_0(t) = 1
      u_{k+1}(t) = 0.5 * t^2 * (1 - t^2) * u_k'(t) + (1/8) * int_0^t (1 - 5 s^2) u_k(s) ds
    Returns tuple of coefficient lists where poly[deg] is coeff of t^deg.
    """
    # Represent polynomial as list of float coeffs for t^0, t^1, ...
    polys = [[1.0]]
    for _ in range(max_k):
        u = polys[-1]
        deg = len(u) - 1
        nxt = [0.0] * (deg + 4)
        # Term 1: 0.5 * t^2 * (1 - t^2) * u'(t) = 0.5 * sum_{j>=1} j*u[j] * (t^{j+1} - t^{j+3})
        for j in range(1, len(u)):
            if u[j] != 0.0:
                nxt[j + 1] += 0.5 * j * u[j]
                nxt[j + 3] -= 0.5 * j * u[j]
        # Term 2: (1/8) * int_0^t (1 - 5 s^2) u(s) ds
        # = (1/8) * sum_j u[j] * (t^{j+1}/(j+1) - 5*t^{j+3}/(j+3))
        for j in range(len(u)):
            if u[j] != 0.0:
                nxt[j + 1] += 0.125 * u[j] / float(j + 1)
                nxt[j + 3] -= 0.625 * u[j] / float(j + 3)
        polys.append(nxt)
    return tuple(tuple(p) for p in polys)


def bessel_ratio_amos(
    kappa: torch.Tensor,
    p: int,
    max_cf_iters: int = 400,
    tol: float | None = None,
) -> torch.Tensor:
    """Overflow-free Amos/Gautschi continued fraction + Riccati asymptotic for A_p(kappa).

    Computes A_p(kappa) = I_{p/2}(kappa) / I_{p/2-1}(kappa) for all kappa >= 0 up to 1e9,
    preserving input dtype (float32 or float64) and device.

    Strategy:
      - For kappa == 0: returns 0.
      - For kappa <= switch (= 25 * max(p, 2)): exact Gauss/Gautschi continued fraction
        evaluated with Modified Lentz (strictly positive denominators, zero `tiny` drift).
      - For kappa > switch: exact 14-term Riccati asymptotic expansion
        1 - sum_{m=1}^{14} c_m(p) kappa^{-m}, accurate to <1e-15 in FP64.
    """
    orig_dtype = kappa.dtype
    device = kappa.device
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    if tol is None:
        tol = 1e-15 if compute_dtype == torch.float64 else 1e-7

    k = kappa.to(compute_dtype)
    nu = 0.5 * float(p) - 1.0
    switch = 25.0 * max(float(p), 2.0)

    out = torch.zeros_like(k)

    # Branch 1: Continued fraction for 0 < kappa <= switch
    cf_mask = (k > 0.0) & (k <= switch)
    if cf_mask.any():
        kc = k[cf_mask]
        inv_k = 1.0 / kc
        # Step m = 1: b_1 = 2*(nu + 1) / k = p / k
        b1 = float(p) * inv_k
        f = 1.0 / b1
        d_val = 1.0 / b1
        c_inv = torch.zeros_like(kc)  # 1 / C_1 = 0

        for m in range(2, max_cf_iters + 1):
            bm = 2.0 * (nu + float(m)) * inv_k
            c_val = bm + c_inv
            d_val = 1.0 / (bm + d_val)
            delta = c_val * d_val
            f = f * delta
            c_inv = 1.0 / c_val
            if float((delta - 1.0).abs().max().item()) < tol:
                break
        out[cf_mask] = f

    # Branch 2: Exact Riccati asymptotic series for kappa > switch
    asym_mask = k > switch
    if asym_mask.any():
        ka = k[asym_mask]
        inv_k = 1.0 / ka
        coeffs = _riccati_asymptotic_coeffs(p, order=14)
        # Horner evaluation of sum_{m=1}^{14} c_m * inv_k^m
        acc = torch.zeros_like(ka)
        for cm in reversed(coeffs):
            acc = (acc + cm) * inv_k
        out[asym_mask] = 1.0 - acc

    return out.to(orig_dtype)


def bessel_ratio_deriv(
    kappa: torch.Tensor,
    r_bar: torch.Tensor,
    p: int,
) -> torch.Tensor:
    """Exact Riccati derivative A_p'(kappa) = 1 - A_p(kappa)^2 - ((p-1)/kappa) * A_p(kappa)."""
    # For very small kappa, A_p'(0) = 1 / p
    small = kappa < 1e-6
    safe_k = torch.where(small, torch.ones_like(kappa), kappa)
    deriv = 1.0 - r_bar * r_bar - (float(p - 1) / safe_k) * r_bar
    return torch.where(small, torch.full_like(kappa, 1.0 / float(p)), deriv).clamp_min(1e-30)


def inv_bessel_ratio_amos(
    r_bar: torch.Tensor,
    p: int,
    n_newton: int = 16,
) -> torch.Tensor:
    """Invert r_bar = A_p(kappa) via Banerjee init + exact Newton-Raphson iterations.

    Accurate to <1e-14 relative error in FP64 across r_bar in (1e-6, 1 - 1e-7).
    """
    orig_dtype = r_bar.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    r = r_bar.to(compute_dtype).clamp(min=1e-7, max=1.0 - 1e-7)

    # Banerjee et al. (2005) initial guess
    kappa = r * (float(p) - r * r) / (1.0 - r * r)
    kappa = kappa.clamp_min(1e-8)

    rel_tol = 1e-14 if compute_dtype == torch.float64 else 1e-6
    for _ in range(n_newton):
        a = bessel_ratio_amos(kappa, p)
        diff = a - r
        ap = bessel_ratio_deriv(kappa, a, p)
        step = diff / ap
        rel_step = (step / kappa.clamp_min(1e-30)).abs().max().item()
        # Damped guard to keep kappa strictly positive
        kappa_new = kappa - step
        kappa = torch.where(kappa_new > 0.0, kappa_new, 0.5 * kappa)
        if float(rel_step) < rel_tol:
            break

    return kappa.to(orig_dtype)


def log_vmf_normalizer(
    kappa: torch.Tensor,
    p: int,
) -> torch.Tensor:
    """Overflow-free log Z_p(kappa) = log((2*pi)^{p/2} I_{p/2-1}(kappa) / kappa^{p/2-1}).

    Uses Olver's 6-term uniform asymptotic expansion (exact to <1e-14 in FP64 for p >= 42
    across ALL kappa in [0, 1e9] with exact cancellation of -nu*log(kappa) + nu*log(kappa/nu)).
    Falls back to exact scipy/series only if p < 42.
    """
    orig_dtype = kappa.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    k = kappa.to(compute_dtype).clamp_min(0.0)
    nu = 0.5 * float(p) - 1.0

    if nu < 20.0:
        # Exact small-p fallback via scipy.special.ive (never overflows)
        from scipy import special as sp

        k_np = k.detach().cpu().numpy().astype(np.float64)
        log_z0 = math.log(2.0) + 0.5 * float(p) * math.log(math.pi) - math.lgamma(0.5 * float(p))
        out_np = np.full_like(k_np, log_z0)
        nz = k_np > 1e-10
        if np.any(nz):
            knz = k_np[nz]
            ive_val = sp.ive(nu, knz)
            out_np[nz] = (
                0.5 * float(p) * math.log(2.0 * math.pi)
                - nu * np.log(knz)
                + knz
                + np.log(np.maximum(ive_val, 1e-300))
            )
        return torch.from_numpy(out_np).to(device=kappa.device, dtype=orig_dtype)

    # Uniform Olver asymptotic expansion for nu >= 20 (all d >= 43, incl. 64, 384, 1024, 1280)
    # Exact cancellation: -nu*log(k) + nu*eta = nu*(sqrt(1+z^2) - log(nu*(1+sqrt(1+z^2))))
    z = k / nu
    s = torch.sqrt(1.0 + z * z)
    t = 1.0 / s

    polys = _olver_u_poly_coeffs(max_k=6)
    series = torch.ones_like(t)
    inv_nu = 1.0 / nu
    inv_nu_pow = inv_nu
    for deg_idx in range(1, len(polys)):
        poly = polys[deg_idx]
        # Horner eval of u_k(t)
        val = torch.zeros_like(t)
        for coeff in reversed(poly):
            val = val * t + coeff
        series = series + val * inv_nu_pow
        inv_nu_pow *= inv_nu

    log_z = (
        0.5 * float(p) * math.log(2.0 * math.pi)
        + nu * (s - torch.log(nu * (1.0 + s)))
        - 0.5 * math.log(2.0 * math.pi * nu)
        - 0.25 * torch.log1p(z * z)
        + torch.log(series)
    )
    return log_z.to(orig_dtype)


def compute_all_pyth_vmf_scores(
    z_pred: torch.Tensor,
    h_target: torch.Tensor,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Compute all PythVMF-JEPA & Veto-1a..1e scores in a single pass.

    Returns dict of per-token tensors:
      - veto1a_l1, veto1a_mse: raw L1 / MSE prediction error
      - veto1b_raw_cos: 1 - cos(z^perp, h)
      - veto1c_centered_cos: r_bar - cos(z^perp, h)
      - veto1d_norm_vhat: V_hat_raw = d(1 - r_bar_raw^2)
      - veto1d_entropy_H: H(vMF(kappa_j)) = log Z_p(kappa_j) - kappa_j * r_bar_j
      - veto1e_pyth_ratio: E_j / V_hat_j - 1
      - delta_I_excess_surprisal: kappa_j * (r_bar_j - cos_sim)
      - total_vmf_nll_I: H(kappa_j) + delta_I_j
      - pivotal_Z_exact: (r_bar_j - cos_sim) / sqrt(A_p'(kappa_j))
      - pivotal_Z_asym: sqrt(p) * sqrt(1 + r_bar^2)/(1 - r_bar^2) * (r_bar - cos_sim)
      - kappa, r_bar_raw, r_bar, cos_sim, e_sq_perp, v_hat_raw, v_hat
    """
    d = z_pred.shape[-1]
    p = d - 1
    geom = compute_sphere_geometry(z_pred, h_target, eps=eps)

    r_bar = geom["r_bar"]
    cos_sim = geom["cos_sim"]
    e_sq = geom["e_sq_perp"]
    v_hat = geom["v_hat"]

    # Invert r_bar -> kappa in FP64 for numerical purity, then cast back to FP32
    r_bar_64 = r_bar.to(torch.float64)
    kappa_64 = inv_bessel_ratio_amos(r_bar_64, p=p)
    ap_64 = bessel_ratio_deriv(kappa_64, r_bar_64, p=p)
    log_z_64 = log_vmf_normalizer(kappa_64, p=p)

    entropy_H_64 = log_z_64 - kappa_64 * r_bar_64
    centered_cos = r_bar - cos_sim
    delta_I = kappa_64.to(z_pred.dtype) * centered_cos
    total_I = entropy_H_64.to(z_pred.dtype) + delta_I
    pivotal_Z_exact = centered_cos / torch.sqrt(ap_64).to(z_pred.dtype)
    pivotal_Z_asym = (
        math.sqrt(float(p))
        * torch.sqrt(1.0 + r_bar * r_bar)
        / (1.0 - r_bar * r_bar).clamp_min(1e-6)
        * centered_cos
    )
    veto1e_pyth_ratio = e_sq / v_hat.clamp_min(1e-6) - 1.0

    return {
        "veto1a_l1": geom["e_l1_raw"],
        "veto1a_mse": geom["e_mse_raw"],
        "veto1b_raw_cos": 1.0 - cos_sim,
        "veto1c_centered_cos": centered_cos,
        "veto1d_norm_vhat": geom["v_hat_raw"],
        "veto1d_entropy_H": entropy_H_64.to(z_pred.dtype),
        "veto1e_pyth_ratio": veto1e_pyth_ratio,
        "veto1i_bare_neg_norm": -torch.linalg.vector_norm(z_pred, dim=-1),
        "delta_I_excess_surprisal": delta_I,
        "total_vmf_nll_I": total_I,
        "pivotal_Z_exact": pivotal_Z_exact,
        "pivotal_Z_asym": pivotal_Z_asym,
        "kappa": kappa_64.to(z_pred.dtype),
        "r_bar_raw": geom["r_bar_raw"],
        "r_bar": r_bar,
        "cos_sim": cos_sim,
        "e_sq_perp": e_sq,
        "v_hat_raw": geom["v_hat_raw"],
        "v_hat": v_hat,
        "target_mean_abs": geom["target_mean_abs"],
        "target_radius_err": geom["target_radius_err"],
        "off_h0_sq": geom["off_h0_sq"],
    }


def fit_nrd_whitening(
    residuals_id: np.ndarray,
    shrinkage: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Veto-1h NRD (ICLR 2027 PpwzEfEMRu) nominal residual whitening (Sigma_0 + lam*I)^{-1}.

    Args:
        residuals_id: [N, d] unlabeled ID residual vectors (h_j - z_j^perp).
        shrinkage: ridge fraction of trace(Sigma_0) / d.

    Returns:
        (mean_vec [d], precision_matrix [d, d]) in float64.
    """
    X = np.asarray(residuals_id, dtype=np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    lam = float(shrinkage) * float(np.trace(cov)) / float(cov.shape[0])
    cov_reg = cov + lam * np.eye(cov.shape[0], dtype=np.float64)
    prec = np.linalg.inv(cov_reg)
    return mu, prec


def score_nrd_whitened(
    residuals: np.ndarray,
    mu: np.ndarray,
    prec: np.ndarray,
) -> np.ndarray:
    """Compute Veto-1h NRD Mahalanobis residual score (r - mu)^T (Sigma_0 + lam*I)^{-1} (r - mu)."""
    orig_shape = residuals.shape[:-1]
    X = np.asarray(residuals, dtype=np.float64).reshape(-1, residuals.shape[-1]) - mu
    scores = np.einsum("ni,ij,nj->n", X, prec, X, optimize=True)
    return scores.reshape(orig_shape).astype(np.float32)


def fit_empirical_rbin_calibrator(
    r_bar_id: np.ndarray,
    error_id: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, np.ndarray]:
    """Fit Veto-1i 10-bin empirical r_bar mean/std residual calibrator on unlabeled ID tokens."""
    r = np.asarray(r_bar_id, dtype=np.float64).ravel()
    e = np.asarray(error_id, dtype=np.float64).ravel()
    edges = np.quantile(r, np.linspace(0.0, 1.0, n_bins + 1))
    means = np.zeros(n_bins, dtype=np.float64)
    stds = np.ones(n_bins, dtype=np.float64)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (r >= lo) & (r < hi) if b < n_bins - 1 else (r >= lo) & (r <= hi)
        if np.sum(m) > 1:
            means[b] = float(np.mean(e[m]))
            stds[b] = max(float(np.std(e[m])), 1e-6)
        elif np.sum(m) == 1:
            means[b] = float(e[m][0])
            stds[b] = max(float(np.std(e)), 1e-6)
        else:
            means[b] = float(np.mean(e))
            stds[b] = max(float(np.std(e)), 1e-6)
    return {"edges": edges, "means": means, "stds": stds}


def apply_empirical_rbin_calibrator(
    r_bar: np.ndarray,
    error: np.ndarray,
    cal: Dict[str, np.ndarray],
) -> np.ndarray:
    """Apply Veto-1i empirical r_bar-binned z-score (E - mu_{bin(r)}) / std_{bin(r)}."""
    orig_shape = error.shape
    r = np.asarray(r_bar, dtype=np.float64).ravel()
    e = np.asarray(error, dtype=np.float64).ravel()
    edges = cal["edges"]
    n_bins = len(cal["means"])
    # Inner edges determine bin indices in [0, n_bins - 1]
    bins = np.searchsorted(edges[1:-1], r, side="right")
    bins = np.clip(bins, 0, n_bins - 1)
    z = (e - cal["means"][bins]) / cal["stds"][bins]
    return z.reshape(orig_shape).astype(np.float32)


def fit_monotone_logit_calibrator(
    r_bar_id: np.ndarray,
    cos_id: np.ndarray,
    eps: float = 1e-5,
) -> float:
    """P1-1: Solve exact 1-scalar monotone logit shift b_ID with zero overshoot.

    Finds b such that E_ID[sigmoid(logit(r_bar) + b)] == E_ID[cos(z^perp, h)],
    strictly preserving r_cal in (0, 1) without altering angular directions.
    """
    r = np.clip(np.asarray(r_bar_id, dtype=np.float64).ravel(), eps, 1.0 - eps)
    target_mean = float(np.clip(np.mean(np.asarray(cos_id, dtype=np.float64)), eps, 1.0 - eps))
    logits = np.log(r / (1.0 - r))
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(logits + mid, -40.0, 40.0)))))
        if val < target_mean:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def apply_monotone_logit_calibrator(
    r_bar: np.ndarray,
    b_shift: float,
    eps: float = 1e-5,
) -> np.ndarray:
    """Map r_bar -> sigmoid(logit(r_bar) + b_shift) strictly inside (0, 1)."""
    r = np.clip(np.asarray(r_bar, dtype=np.float64), eps, 1.0 - eps)
    logits = np.log(r / (1.0 - r))
    return (1.0 / (1.0 + np.exp(-np.clip(logits + b_shift, -40.0, 40.0)))).astype(np.float32)


class _VMFLogNormalizerFn(torch.autograd.Function):
    """Overflow-free log Z_p(kappa) with exact Amos continued-fraction derivative A_p(kappa)."""

    @staticmethod
    def forward(ctx, kappa: torch.Tensor, p: int) -> torch.Tensor:
        ctx.p = int(p)
        ctx.save_for_backward(kappa)
        return log_vmf_normalizer(kappa, p=int(p))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (kappa,) = ctx.saved_tensors
        # Exact identity: d/dkappa log Z_p(kappa) = A_p(kappa) in [0, 1)
        a_p = bessel_ratio_amos(kappa, p=ctx.p)
        return grad_output * a_p, None


def bounded_beta_vmf_nll_loss(
    theta_raw: torch.Tensor,
    h_target: torch.Tensor,
    kappa_max: float | None = None,
    beta: float = 0.0,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Overflow-free Bounded Natural-Parameter vMF-NLL loss (P0-1 patched Theorem 3).

    P0-1 fixes (External Review #94):
      - Raises default kappa_max from 5*d (which hard-capped r_bar <= 0.9051) to 50*d
        (allowing r_bar > 0.99 on static backgrounds).
      - Removes singular (kappa/p)^{-0.5} blowup as kappa -> 0: defaults to beta=0.0
        (exact natural-parameter vMF-NLL) and clamps max(kappa/p, 1.0)^{-beta} if beta > 0.

    Args:
        theta_raw: [..., d] unnormalized predictor output (zero extra parameters).
        h_target: [..., d] LayerNorm target on S_0^{d-2}(sqrt(d)).
        kappa_max: smooth concentration ceiling (default 50 * d).
        beta: safe upper-tail tempering exponent (0.0 = exact vMF NLL default).

    Returns:
        (scalar_loss, diagnostics_dict)
    """
    d = theta_raw.shape[-1]
    p = d - 1
    if kappa_max is None:
        kappa_max = 50.0 * float(d)

    theta_perp = project_h0(theta_raw)
    h_perp = project_h0(h_target)
    h_unit = h_perp / torch.linalg.vector_norm(h_perp, dim=-1, keepdim=True).clamp_min(eps)

    raw_norm = torch.linalg.vector_norm(theta_perp, dim=-1).clamp_min(eps)
    u_hat = theta_perp / raw_norm.unsqueeze(-1)
    kappa = kappa_max * torch.tanh(raw_norm / kappa_max)
    theta_hat = kappa.unsqueeze(-1) * u_hat

    log_z = _VMFLogNormalizerFn.apply(kappa, p)
    nll = -(theta_hat * h_unit).sum(dim=-1) + log_z

    if beta > 0.0:
        with torch.no_grad():
            # P0-1: non-singular clamp >= 1.0 eliminates kappa -> 0 100x gradient blowup
            weight = (kappa / float(p)).clamp_min(1.0).pow(-beta)
        loss = (weight * nll).mean()
    else:
        loss = nll.mean()

    return loss, {
        "nll_mean": nll.detach().mean(),
        "kappa_mean": kappa.detach().mean(),
        "kappa_max_obs": kappa.detach().max(),
    }
