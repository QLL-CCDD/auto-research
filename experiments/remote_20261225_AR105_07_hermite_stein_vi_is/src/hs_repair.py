"""
Core implementation of AR105-07 (HS-Repair) — Incorporating ALL 5 External Review #50 P0/P1 Patches:
  - Theorem 1: Exact Hermite-Stein orthogonal Fisher decomposition (E0, E1, E_>=2),
               exact Gaussian IS Pareto tail index lambda_max(H_w^(0)) = k*,
               and O(N d r) matrix-free Lanczos with isotropic bulk separation +
               Marchenko-Pastur soft-thresholding + held-out ESS guard (P0-3).
  - Theorem 2: Exact zero-boundary radial-weighted Stein curvature H_w^(m),
               OLS-projected zero-variance Gaussian control-variate tau_tail (N > 2d, P0-2),
               and post-whitening 2-parameter (s^2, nu) robust radial score-curve fit
               (eliminates negative nu & scale-nu confounding on Corr-Student-t / non-converged VI, P0-2).
  - Theorem 3: Scale-invariant degree-2 Hermite funnel tensors (Q2 without 1/2, T),
               closed-form scale-invariant slope ratio gamma_k = A[p*,k]/max(1-H_w^(0)[k,k], 0.1)
               canceling ADVI scale/shift factors, plus held-out split-half ESS & E_ng acceptance
               guard preventing Banana false positives, and post-funnel PSIS-k > 0.50 Student-t
               safeguard (P0-1 & P0-2).
  - G27 + Bimodal Union Gate: NoOp-Clean requires BOTH Hermite-Stein thresholds AND PSIS-k < 0.50 (P0-3).
  - Unified locked single 'Ours' policy: HS-Repair, plus strictly labeled ablations
    (HS-SpecOnly, HS-NoFunnel, HS-FunnelGauss, HS-NoG27Guard).

Strict numerical discipline (G12/G20):
  - Main experiments run in torch.float32 with allow_tf32=False.
  - Joint log-probabilities are always summed over event dimensions (.sum(dim=-1)).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch


def enforce_fp32_strict() -> None:
    """Enforce strict FP32 without TF32 acceleration (G12)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


# ---------------------------------------------------------------------------
# Standard latent base log-densities & sampling (Gaussian & Multivariate Student-t)
# ---------------------------------------------------------------------------

def log_std_normal(z: torch.Tensor) -> torch.Tensor:
    """Log density of N(0, I_d), summed over last dim (G20)."""
    d = z.shape[-1]
    return -0.5 * (d * math.log(2.0 * math.pi) + (z * z).sum(dim=-1))


def log_std_student_t(z: torch.Tensor, df: float, scale: float = 1.0) -> torch.Tensor:
    """
    Log density of isotropic multivariate Student-t(df, loc=0, scale_matrix=scale^2 * I_d).
    Density proportional to (1 + ||z||^2 / (df * scale^2))^{-(df+d)/2}.
    """
    d = z.shape[-1]
    nu = float(df)
    sc = float(scale)
    r2 = ((z / sc) ** 2).sum(dim=-1)
    log_c = (
        math.lgamma(0.5 * (nu + d))
        - math.lgamma(0.5 * nu)
        - 0.5 * d * math.log(nu * math.pi)
        - d * math.log(sc)
    )
    return log_c - 0.5 * (nu + d) * torch.log1p(r2 / nu)


def sample_std_student_t(
    n: int,
    d: int,
    df: float,
    scale: float = 1.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample from isotropic multivariate Student-t(df, 0, scale^2 * I_d)."""
    g = torch.randn((n, d), device=device, dtype=dtype, generator=generator)
    if generator is not None:
        seed_int = int(torch.randint(0, 2**31 - 1, (1,), device=device, generator=generator).item())
        rng = np.random.default_rng(seed_int)
        chi2 = torch.from_numpy(rng.chisquare(df, size=(n, 1))).to(device=device, dtype=dtype)
    else:
        chi2 = torch.distributions.Chi2(torch.tensor(float(df), device=device, dtype=dtype)).sample((n, 1))
    return g * (float(scale) * torch.sqrt(float(df) / chi2.clamp_min(1e-12)))


# ---------------------------------------------------------------------------
# Scalar importance sampling diagnostics: Kish ESS, PSIS k-hat, IMQ-KSD
# ---------------------------------------------------------------------------

def kish_ess_and_logz(log_w: torch.Tensor) -> Tuple[float, float, torch.Tensor]:
    """
    Compute normalized Kish ESS (ESS / N in (0, 1]), log marginal likelihood estimate
    log(mean(exp(log_w))), and normalized self-normalized IS weights (FP64 internal).
    """
    lw = log_w.detach().to(torch.float64)
    n = lw.numel()
    finite_mask = torch.isfinite(lw)
    if not finite_mask.any():
        return 0.0, float("nan"), torch.full((n,), 1.0 / n, dtype=torch.float64, device=lw.device)
    lw_clean = torch.where(finite_mask, lw, torch.tensor(-1e30, dtype=torch.float64, device=lw.device))
    lse = torch.logsumexp(lw_clean, dim=0)
    logz = float((lse - math.log(n)).item())
    w = torch.exp(lw_clean - lse)
    ess_frac = float((1.0 / (n * (w * w).sum().clamp_min(1e-30))).item())
    return ess_frac, logz, w


def gpdfit_zhang_stephens(x: np.ndarray, sort_x: bool = True) -> Tuple[float, float]:
    """
    Empirical Bayes Zhang & Stephens (2009) GPD fit used by Stan/ArviZ/loo PSIS
    (Vehtari et al. JMLR 2024, stan/services/pathfinder/psis.hpp:L137-287).
    """
    x = np.asarray(x, dtype=np.float64)
    if sort_x:
        x = np.sort(x)
    n = x.size
    if n < 5 or x[-1] <= 0.0:
        return 0.0, 1.0
    prior = 3.0
    m = 30 + int(math.floor(math.sqrt(n)))
    bs = np.arange(1, m + 1, dtype=np.float64)
    q25 = x[max(int(math.floor(n / 4.0 + 0.5)) - 1, 0)]
    if q25 <= 0.0:
        q25 = max(float(np.mean(x)), 1e-12)
    b_vals = 1.0 / x[-1] + (1.0 - np.sqrt(m / (bs - 0.5))) / (prior * q25)
    l_vals = np.empty(m, dtype=np.float64)
    k_vals = np.empty(m, dtype=np.float64)
    for i, b in enumerate(b_vals):
        bx = 1.0 - b * x
        if np.any(bx <= 0.0):
            k_vals[i] = 0.0
            l_vals[i] = -np.inf
            continue
        k = float(np.mean(np.log(bx)))
        k_vals[i] = k
        if abs(k) < 1e-12 or abs(b) < 1e-30:
            l_vals[i] = -np.inf
        else:
            ratio = -b / k
            if ratio <= 0.0 or not np.isfinite(ratio):
                l_vals[i] = -np.inf
            else:
                l_vals[i] = n * (math.log(ratio) - k - 1.0)
    l_max = float(np.max(l_vals))
    if not np.isfinite(l_max):
        return 0.0, 1.0
    w = np.exp(l_vals - l_max)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        return 0.0, 1.0
    w /= w_sum
    b_hat = float(np.sum(b_vals * w))
    bx_hat = 1.0 - b_hat * x
    if np.any(bx_hat <= 0.0):
        k_hat = float(np.sum(k_vals * w))
        sigma_hat = max(-k_hat / b_hat, 1e-12) if abs(b_hat) > 1e-30 else 1.0
    else:
        k_hat = float(np.mean(np.log(bx_hat)))
        sigma_hat = float(-k_hat / b_hat) if abs(b_hat) > 1e-30 else 1.0
    k_hat = (n * k_hat + 10.0 * 0.5) / (n + 10.0)
    return float(k_hat), float(sigma_hat)


def psis_khat(log_w: torch.Tensor | np.ndarray) -> float:
    """Vehtari et al. (2024) PSIS Pareto k-hat diagnostic from raw log importance weights."""
    lw = log_w.detach().cpu().numpy().astype(np.float64) if isinstance(log_w, torch.Tensor) else np.asarray(log_w, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    s = lw.size
    if s < 20:
        return float("nan")
    lw = lw - np.max(lw)
    m = int(min(math.ceil(s / 5.0), math.ceil(3.0 * math.sqrt(s))))
    if m < 5:
        return float("nan")
    lw_sorted = np.sort(lw)
    cutoff = lw_sorted[s - m - 1]
    tail = np.exp(np.clip(lw_sorted[s - m:] - cutoff, -500.0, 500.0)) - 1.0
    if np.all(tail <= 1e-15):
        return 0.0
    k_hat, _ = gpdfit_zhang_stephens(tail, sort_x=False)
    return float(k_hat)


def imq_ksd_u_stat(
    z: torch.Tensor,
    score_p: torch.Tensor,
    c2: Optional[float] = None,
    beta: float = -0.5,
    max_n: int = 1024,
) -> float:
    """Inverse Multi-Quadric KSD (Gorham & Mackey ICML 2017) U-statistic in latent space z."""
    with torch.no_grad():
        x = z[:max_n].to(torch.float64)
        s = score_p[:max_n].to(torch.float64)
        n, d = x.shape
        diff = x[:, None, :] - x[None, :, :]
        r2 = (diff * diff).sum(dim=-1)
        if c2 is None:
            tri = r2[torch.triu(torch.ones((n, n), dtype=torch.bool, device=x.device), diagonal=1)]
            med = float(torch.median(tri).item()) if tri.numel() > 0 else float(d)
            c2 = max(med / max(math.log(n), 1.0), 1.0)
        base = c2 + r2
        k_val = base.pow(beta)
        b_m1 = base.pow(beta - 1.0)
        b_m2 = base.pow(beta - 2.0)
        term1 = (s @ s.T) * k_val
        s_diff = s[:, None, :] - s[None, :, :]
        dot_sd = (s_diff * diff).sum(dim=-1)
        term2 = -2.0 * beta * b_m1 * dot_sd
        term3 = -2.0 * beta * d * b_m1 - 4.0 * beta * (beta - 1.0) * r2 * b_m2
        u_mat = term1 + term2 + term3
        u_mat.fill_diagonal_(0.0)
        ksd2 = float((u_mat.sum() / (n * (n - 1))).item())
        return math.sqrt(max(ksd2, 0.0))


# ---------------------------------------------------------------------------
# Theorem 2 (P0-2): Post-Whitening 2-Parameter (s^2, nu) Robust Radial Score Fit
# ---------------------------------------------------------------------------

def fit_radial_student_t_2param(
    U: torch.Tensor,
    g_U: torch.Tensor,
) -> Tuple[float, float, float]:
    """
    P0-2: Two-parameter (s^2, nu) robust radial score-curve fit in whitened space u ~ N(0, I_d).
    Uses exact Student-t radial score identity:
      y_i = 1 - (u_i^T g_U(u_i)) / ||u_i||^2 = -(u_i^T grad_u log p_U(u_i)) / ||u_i||^2
          = (nu + d) / (nu * s^2 + ||u_i||^2)
    Hence w_i := 1 / y_i = a + b * ||u_i||^2, where:
      b = 1 / (nu + d)        => nu_hat = 1/b - d
      a = nu * s^2 / (nu + d) => s_hat^2 = a * (nu_hat + d) / nu_hat

    Uses 8-iteration Huber IRLS on central [5%, 95%] positive y_i for total robustness
    against non-Student-t outliers, and strictly guarantees nu_hat > 2 or inf.
    Returns (nu_hat, s_hat, r2_fit).
    """
    with torch.no_grad():
        u64 = U.to(torch.float64)
        g64 = g_U.to(torch.float64)
        n, d = u64.shape
        r2 = (u64 * u64).sum(dim=-1)
        # y_i = 1 - (u^T g_U) / ||u||^2 = -(u^T grad log p_U) / ||u||^2
        y = 1.0 - (u64 * g64).sum(dim=-1) / r2.clamp_min(1e-8)
        valid = torch.isfinite(y) & (y > 0.05) & (y < 50.0)
        if int(valid.sum().item()) < max(30, n // 5):
            return float("inf"), 1.0, 0.0
        r2_v = r2[valid]
        w_v = 1.0 / y[valid]
        # Trim extreme 5% tails of w_v for outlier robustness
        lo_q = torch.quantile(w_v, 0.05)
        hi_q = torch.quantile(w_v, 0.95)
        keep = (w_v >= lo_q) & (w_v <= hi_q)
        if int(keep.sum().item()) < 20:
            keep = torch.ones_like(w_v, dtype=torch.bool)
        x = r2_v[keep]
        t = w_v[keep]

        # Huber IRLS for t ~ a + b * x
        X_mat = torch.stack([torch.ones_like(x), x], dim=-1)  # (m, 2)
        wt = torch.ones_like(x)
        a, b = float(t.mean().item()), 0.0
        for _ in range(8):
            Xw = X_mat * wt.unsqueeze(-1)
            G = Xw.T @ X_mat + 1e-12 * torch.eye(2, device=x.device, dtype=torch.float64)
            rhs = Xw.T @ t
            coef = torch.linalg.solve(G, rhs)
            a, b = float(coef[0].item()), float(coef[1].item())
            res = t - (a + b * x)
            mad = float(torch.median(res.abs()).item()) * 1.4826 + 1e-8
            delta = 1.345 * mad
            abs_r = res.abs()
            wt = torch.where(abs_r <= delta, torch.ones_like(abs_r), delta / abs_r.clamp_min(1e-12))

        # Fit R^2 quality
        pred = a + b * x
        ss_res = float(((t - pred) ** 2).sum().item())
        ss_tot = float(((t - t.mean()) ** 2).sum().item())
        r2_fit = 1.0 - ss_res / max(ss_tot, 1e-12)

        # Extract (nu_hat, s_hat):
        # Need b > 0 AND 1/b > d + 2.0 (finite variance Student-t, nu > 2)
        if b <= 1e-6:
            return float("inf"), float(math.sqrt(max(min(a, 4.0), 0.25))), r2_fit
        inv_b = 1.0 / b
        nu_raw = inv_b - float(d)
        if nu_raw <= 2.05:
            # Extremely heavy tail (or flat score): clamp nu_hat to 2.5 and infer s^2 at median r^2
            nu_hat = 2.5
            r2_med = float(torch.median(x).item())
            w_med = float(torch.median(t).item())
            # w_med ~ (nu*s^2 + r2_med) / (nu + d) => s^2 ~ (w_med*(nu+d) - r2_med) / nu
            s2_est = (w_med * (nu_hat + d) - r2_med) / nu_hat
            s_hat = float(math.sqrt(max(min(s2_est, 4.0), 0.25)))
            return nu_hat, s_hat, r2_fit
        if nu_raw > 200.0:
            return float("inf"), float(math.sqrt(max(min(a, 4.0), 0.25))), r2_fit
        s2_hat = a * (nu_raw + float(d)) / nu_raw
        if not math.isfinite(s2_hat) or s2_hat <= 0.05:
            # Fallback median scale match
            r2_med = float(torch.median(x).item())
            w_med = float(torch.median(t).item())
            s2_hat = max((w_med * (nu_raw + d) - r2_med) / nu_raw, 0.25)
        s_hat = float(math.sqrt(max(min(s2_hat, 4.0), 0.25)))
        return float(nu_raw), s_hat, r2_fit


# ---------------------------------------------------------------------------
# Theorem 1, 2, 3: Hermite-Stein Diagnostics & MP-Shrunk Matrix-Free Lanczos
# ---------------------------------------------------------------------------

@dataclass
class HermiteSteinDiagnostics:
    d: int
    n_diag: int
    F_total: float
    E0: float
    E1: float
    E_ng: float
    E0_per_d: float
    E1_per_d: float
    E_ng_per_d: float
    k_glob: float
    k_min: float
    k_H1: float
    tau_tail: float
    d_tr: float
    nu_hat_hs: float
    s_hat_2p: float
    nu_hat_2p: float
    fun_str: float
    parent_idx: int
    max_gamma_hat: float
    psis_k_raw: float
    is_clean_g27: bool
    route: str
    bulk_lambda: float = 0.0
    mp_edge: float = 0.0
    lanczos_ms: float = 0.0


def matrix_free_lanczos_centered_H0(
    Zc: torch.Tensor,
    Gc: torch.Tensor,
    bulk_lambda: float = 0.0,
    rank: int = 16,
    n_oversample: int = 8,
    n_power: int = 5,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Matrix-free O(N d r) spectral extraction of the bulk-centered Stein curvature deviation:
      Delta_H = H_w^(0) - bulk_lambda * I_d
    where H_w^(0) = (1/(2N)) (Gc^T Zc + Zc^T Gc) without ever forming a d x d matrix.
    Returns top-magnitude eigenpairs (delta_evals, evecs) of Delta_H sorted descending by
    full eigenvalue (bulk_lambda + delta_eval).
    """
    n, d = Zc.shape
    k = min(rank + n_oversample, d)
    dtype = Zc.dtype
    device = Zc.device
    G_dev = Gc - bulk_lambda * Zc

    def matvec(V: torch.Tensor) -> torch.Tensor:
        zv = Zc @ V
        gv = G_dev @ V
        return (0.5 / n) * (G_dev.T @ zv + Zc.T @ gv)

    Omega = torch.randn((d, k), device=device, dtype=dtype, generator=generator)
    Q, _ = torch.linalg.qr(Omega, mode="reduced")
    for _ in range(n_power):
        Y = matvec(Q)
        Q, _ = torch.linalg.qr(Y, mode="reduced")

    HQ = matvec(Q)
    B = 0.5 * (Q.T @ HQ + HQ.T @ Q)
    evals_b, evecs_b = torch.linalg.eigh(B.to(torch.float64))
    # Also do a shifted pass targeting largest positive spike if negative eigenvalues dominate
    min_ev = float(evals_b.min().item())
    if min_ev < -0.5:
        shift = abs(min_ev) + 1.0
        Q2, _ = torch.linalg.qr(
            torch.randn((d, k), device=device, dtype=dtype, generator=generator), mode="reduced"
        )
        for _ in range(n_power + 2):
            Y2 = matvec(Q2) + shift * Q2
            Q2, _ = torch.linalg.qr(Y2, mode="reduced")
        Q, _ = torch.linalg.qr(torch.cat([Q, Q2], dim=1), mode="reduced")
        HQ = matvec(Q)
        B = 0.5 * (Q.T @ HQ + HQ.T @ Q)
        evals_b, evecs_b = torch.linalg.eigh(B.to(torch.float64))

    # Sample-Gram correction inside the small subspace Q (size <= 2k << N) to kill Z^T Z noise!
    ZQ = (Zc @ Q).to(torch.float64)    # (n, m)
    GQ = (G_dev @ Q).to(torch.float64) # (n, m)
    G_zz = ZQ.T @ ZQ + 1e-8 * torch.eye(Q.shape[1], device=device, dtype=torch.float64)
    B_ols = torch.linalg.solve(G_zz, ZQ.T @ GQ)
    B_sym = 0.5 * (B_ols + B_ols.T)
    ev_all, vec_all = torch.linalg.eigh(B_sym)
    # Sort by magnitude so both positive and negative genuine spikes are captured
    idx_mag = torch.argsort(ev_all.abs(), descending=True)[:rank]
    # Re-sort kept spikes descending by algebraic value
    ev_keep = ev_all[idx_mag]
    vec_keep = vec_all[:, idx_mag]
    idx_desc = torch.argsort(ev_keep, descending=True)
    delta_evals = ev_keep[idx_desc].to(dtype)
    evecs = (Q @ vec_keep[:, idx_desc].to(dtype))
    return delta_evals, evecs


def compute_hermite_stein_diagnostics(
    Z: torch.Tensor,
    g_Z: torch.Tensor,
    log_w: Optional[torch.Tensor] = None,
    low_rank_threshold: int = 128,
    lanczos_rank: int = 16,
    base_type: str = "gaussian",
    base_df: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[HermiteSteinDiagnostics, Dict[str, Any]]:
    """
    Compute exact Hermite-Stein diagnostics (Theorems 1, 2, 3 + P0-1/P0-2/P0-3 patches).
    """
    n, d = Z.shape
    device = Z.device
    dtype = Z.dtype

    if base_type == "gaussian":
        U = Z
    elif base_type == "student_t":
        assert base_df is not None and base_df > 2.0
        r2 = (Z * Z).sum(dim=-1, keepdim=True)
        U = ((base_df + d) / (base_df + r2)) * Z
    else:
        raise ValueError(f"Unknown base_type: {base_type}")

    mu_g = g_Z.mean(dim=0)
    Gc = g_Z - mu_g
    Zc = Z - Z.mean(dim=0)

    F_total = float((g_Z * g_Z).sum(dim=-1).mean().item())
    E0 = float((mu_g * mu_g).sum().item())
    psis_k_raw = psis_khat(log_w) if log_w is not None else 0.0
    if not math.isfinite(psis_k_raw):
        psis_k_raw = 0.0

    artifacts: Dict[str, Any] = {"mu_g": mu_g}
    lanczos_ms = 0.0
    bulk_lambda = 0.0
    mp_edge = 0.0

    use_low_rank = (d > low_rank_threshold) or (n <= 2 * d and d > 64)

    if not use_low_rank:
        if base_type == "gaussian" and n > 2 * d:
            # P0-2: Exact in-sample OLS projection residual guarantees tau_tail = 0 on ANY Gaussian!
            G_zz = (Zc.T @ Zc).to(torch.float64) + 1e-10 * torch.eye(d, device=device, dtype=torch.float64)
            G_zg = (Zc.T @ Gc).to(torch.float64)
            H0_ls = torch.linalg.solve(G_zz, G_zg)  # Gc ~ Zc @ H0_ls
            H0 = (0.5 * (H0_ls + H0_ls.T)).to(dtype)
            mu_affine = mu_g - H0 @ Z.mean(dim=0)
            artifacts["mu_g"] = mu_affine
            # Exact OLS residual for zero-variance tau_tail
            r_ng_ols = Gc - (Zc.to(torch.float64) @ H0_ls).to(dtype)
            r_ng = r_ng_ols
        else:
            H0 = (0.5 / n) * (Gc.T @ U + U.T @ Gc)
            r_ng = Gc - Z @ H0.T
        evals0, evecs0 = torch.linalg.eigh(H0.to(torch.float64))
        k_glob = float(evals0[-1].item())
        k_min = float(evals0[0].item())
        E1 = float((H0 * H0).sum().item())
        E_ng = float((r_ng * r_ng).sum(dim=-1).mean().item())

        # Theorem 2: Exact zero-boundary radial-weighted Stein curvature H_w^(1) & tau_tail
        r2 = (Z * Z).sum(dim=-1)
        if base_type == "gaussian":
            w_rad = (r2 - 2.0).unsqueeze(-1)
            denom_r2 = r2.mean().clamp_min(1e-12)
            H1_raw = (w_rad * Z).T @ g_Z / (n * denom_r2)
            H1 = 0.5 * (H1_raw + H1_raw.T)
            evals1 = torch.linalg.eigvalsh(H1.to(torch.float64))
            k_H1 = float(evals1[-1].item())
            z_dot_rng = (Z * r_ng).sum(dim=-1)
            tau_tail = float((((r2 - d - 2.0) * z_dot_rng).mean() / (2.0 * d)).item())
            d_tr = float((2.0 * tau_tail) / d)
        else:
            w_vec = r2.unsqueeze(-1) * U - 2.0 * Z
            denom_r2 = r2.mean().clamp_min(1e-12)
            H1_raw = w_vec.T @ g_Z / (n * denom_r2)
            H1 = 0.5 * (H1_raw + H1_raw.T)
            evals1 = torch.linalg.eigvalsh(H1.to(torch.float64))
            k_H1 = float(evals1[-1].item())
            tau_tail = float(0.5 * torch.trace(H1 - H0).item())
            d_tr = float(tau_tail * 2.0 / d)

        artifacts["H0"] = H0
        artifacts["evals0"] = evals0.to(dtype)
        artifacts["evecs0"] = evecs0.to(dtype)
        artifacts["H1"] = H1

        # Theorem 3 (P0-1): Scale-invariant closed-form funnel ratio (NO 1/2 factor, NO 1D Newton!)
        # Q2[j,k] = E[(r_NG)_j (z_k^2 - 1)], T[j,k] = E[z_j z_k (r_NG)_k]
        # gamma_hat[k] = sign(Q2[p*,k]) * I(Q2*T > 0) * sqrt(|Q2*T|) / max(1 - H0[k,k], 0.1)
        z2_m1 = Z * Z - 1.0
        Q2 = (r_ng.T @ z2_m1) / n
        zr = Z * r_ng
        T_mat = (Z.T @ zr) / n
        Q2.fill_diagonal_(0.0)
        T_mat.fill_diagonal_(0.0)
        aligned = (Q2 * T_mat) > 0.0
        A = torch.where(aligned, torch.sign(Q2) * torch.sqrt((Q2 * T_mat).abs()), torch.zeros_like(Q2))
        # Scale-normalized energy per candidate parent row
        diag_denom = (1.0 - H0.diagonal()).clamp_min(0.1)  # (d,)
        G_mat = (A / diag_denom.unsqueeze(0)).clamp(-3.0, 3.0)
        G_mat.fill_diagonal_(0.0)
        row_energy = (G_mat * G_mat).sum(dim=1)
        parent_idx = int(torch.argmax(row_energy).item())
        gamma_hat = G_mat[parent_idx].clone()
        # Zero tiny noisy child slopes
        gamma_hat = torch.where(gamma_hat.abs() > 0.08, gamma_hat, torch.zeros_like(gamma_hat))
        gamma_hat[parent_idx] = 0.0

        rms_g = float(torch.sqrt((gamma_hat * gamma_hat).sum() / max(d - 1, 1)).item())
        total_g2 = float((G_mat * G_mat).sum().item())
        parent_dominance = float((row_energy[parent_idx] / max(total_g2, 1e-12)).item()) if total_g2 > 1e-8 else 0.0
        fun_str = parent_dominance * (rms_g / (rms_g + 0.20)) if rms_g > 1e-6 else 0.0
        max_gamma_hat = float(gamma_hat.abs().max().item())

        artifacts["Q2"] = Q2
        artifacts["T_mat"] = T_mat
        artifacts["A"] = A
        artifacts["gamma_hat"] = gamma_hat
        artifacts["parent_idx"] = parent_idx
    else:
        # P0-3: High-dim O(N d r) isotropic bulk separation + Marchenko-Pastur soft-thresholding!
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        # 1. Exact isotropic bulk eigenvalue mean: bulk_lambda = E[Zc^T Gc] / E[||Zc||^2]
        denom_z2 = (Zc * Zc).sum().clamp_min(1e-12)
        bulk_lambda = float(((Zc * Gc).sum() / denom_z2).item())
        # 2. Matrix-free Lanczos on bulk-centered deviation Delta_H = H_w^(0) - bulk_lambda * I
        delta_evals_raw, evecs_r = matrix_free_lanczos_centered_H0(
            Zc, Gc, bulk_lambda=bulk_lambda, rank=lanczos_rank, generator=generator
        )
        # 3. Marchenko-Pastur noise edge for symmetrized (1/(2N))(G_dev^T Zc + Zc^T G_dev):
        # Residual per-coordinate std of G_dev after removing top spikes
        gamma_aspect = float(d) / float(n)
        G_dev = Gc - bulk_lambda * Zc
        # Robust per-coord noise std via median coordinate variance (insensitive to r << d spikes!)
        coord_var = (G_dev * G_dev).mean(dim=0)
        sigma_bulk_noise = float(torch.sqrt(torch.median(coord_var).clamp_min(1e-12)).item())
        # Symmetrized Wishart/MP noise edge ~ sigma_noise * (sqrt(2*gamma) + 0.5*gamma) * safety_factor(1.35)
        # Also include Zc^T Zc fluctuation of bulk_lambda: |bulk_lambda| * (2*sqrt(gamma) + gamma)
        mp_edge = 1.35 * (
            sigma_bulk_noise * (math.sqrt(2.0 * gamma_aspect) + 0.5 * gamma_aspect)
            + abs(bulk_lambda) * (math.sqrt(gamma_aspect))
        )
        # Soft-threshold delta_evals_raw against mp_edge (Gavish-Donoho / MP shrinkage!)
        delta_evals_shrunk = torch.sign(delta_evals_raw) * (delta_evals_raw.abs() - mp_edge).clamp_min(0.0)
        evals_r = bulk_lambda + delta_evals_shrunk

        if device.type == "cuda":
            torch.cuda.synchronize()
        lanczos_ms = (time.perf_counter() - t0) * 1000.0

        k_glob = float(max(bulk_lambda, float(evals_r.max().item())))
        k_min = float(min(bulk_lambda, float(evals_r.min().item())))
        E1 = float(d * bulk_lambda * bulk_lambda + (delta_evals_shrunk * delta_evals_shrunk).sum().item())
        # Residual r_ng after bulk + shrunk low-rank projection
        ZV = Zc @ evecs_r
        r_ng = G_dev - (ZV * delta_evals_shrunk.unsqueeze(0)) @ evecs_r.T
        E_ng = float((r_ng * r_ng).sum(dim=-1).mean().item())

        r2 = (Z * Z).sum(dim=-1)
        z_dot_rng = (Z * r_ng).sum(dim=-1)
        tau_tail = float((((r2 - d - 2.0) * z_dot_rng).mean() / (2.0 * d)).item())
        d_tr = float((2.0 * tau_tail) / d)
        k_H1 = k_glob  # conservative upper proxy when d > 128

        fun_str = 0.0
        parent_idx = -1
        max_gamma_hat = 0.0
        artifacts["bulk_lambda"] = bulk_lambda
        artifacts["mp_edge"] = mp_edge
        artifacts["delta_evals_raw"] = delta_evals_raw
        artifacts["delta_evals_shrunk"] = delta_evals_shrunk
        artifacts["evals_r"] = evals_r
        artifacts["evecs_r"] = evecs_r

    # Raw 2-parameter (s^2, nu) fit on current space (refined post-whitening inside fit_hs_repair!)
    nu_2p, s_2p, _ = fit_radial_student_t_2param(Z, g_Z)
    if tau_tail > 1e-4 and tau_tail < 0.999:
        nu_hat_hs = float(d * (1.0 / tau_tail - 1.0))
    elif tau_tail >= 0.999:
        nu_hat_hs = 2.5
    else:
        nu_hat_hs = float("inf")

    E0_per_d = E0 / d
    E1_per_d = E1 / d
    E_ng_per_d = E_ng / d

    # P0-3: G27 Clean No-Op Gate WITH PSIS-k < 0.50 union guard (catches bimodal delta=5..6!)
    is_clean_g27 = (
        max(k_glob, k_H1) < 0.20
        and E0_per_d < 0.02
        and E_ng_per_d < 0.05
        and tau_tail < 0.15
        and psis_k_raw < 0.50
    )

    if is_clean_g27:
        route = "NoOp-Clean"
    elif (not use_low_rank) and fun_str > 0.45 and E_ng_per_d > 0.12 and max_gamma_hat > 0.20:
        route = "HS-Funnel+AutoT"
    elif use_low_rank:
        route = "HS-BulkLowRank+AutoT" if tau_tail > 0.20 else "HS-BulkLowRank"
    else:
        if k_glob > 0.90:
            route = "HS-Spec2Step+AutoT" if (tau_tail > 0.15 or E_ng_per_d > 0.18) else "HS-Spec2Step"
        else:
            route = "HS-Spec+AutoT" if (tau_tail > 0.15 or E_ng_per_d > 0.18) else "HS-Spec"

    diag = HermiteSteinDiagnostics(
        d=d,
        n_diag=n,
        F_total=F_total,
        E0=E0,
        E1=E1,
        E_ng=E_ng,
        E0_per_d=E0_per_d,
        E1_per_d=E1_per_d,
        E_ng_per_d=E_ng_per_d,
        k_glob=k_glob,
        k_min=k_min,
        k_H1=k_H1,
        tau_tail=tau_tail,
        d_tr=d_tr,
        nu_hat_hs=nu_hat_hs,
        s_hat_2p=s_2p,
        nu_hat_2p=nu_2p,
        fun_str=fun_str,
        parent_idx=parent_idx,
        max_gamma_hat=max_gamma_hat,
        psis_k_raw=psis_k_raw,
        is_clean_g27=is_clean_g27,
        route=route,
        bulk_lambda=bulk_lambda,
        mp_edge=mp_edge,
        lanczos_ms=lanczos_ms,
    )
    return diag, artifacts


# ---------------------------------------------------------------------------
# Latent Diffeomorphism Maps & Unified HS-Repair Policy (Locked Single "Ours")
# ---------------------------------------------------------------------------

class LatentProposalMap:
    def sample_and_logq(
        self,
        n: int,
        d: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class IdentityProposal(LatentProposalMap):
    def __init__(self, base_type: str = "gaussian", df: float = 5.0, scale: float = 1.0):
        self.base_type = base_type
        self.df = float(df)
        self.scale = float(scale)

    def sample_and_logq(self, n, d, device, dtype, generator=None):
        if self.base_type == "gaussian":
            z = torch.randn((n, d), device=device, dtype=dtype, generator=generator)
            logq = log_std_normal(z)
        else:
            z = sample_std_student_t(n, d, self.df, self.scale, device=device, dtype=dtype, generator=generator)
            logq = log_std_student_t(z, self.df, self.scale)
        return z, logq


class AffineProposal(LatentProposalMap):
    """z = shift + u @ L^T, log q(z) = log q_U(u) - log|det L|."""

    def __init__(
        self,
        shift: torch.Tensor,
        L: torch.Tensor,
        log_abs_det: float,
        base_type: str = "gaussian",
        df: float = 5.0,
        scale: float = 1.0,
    ):
        self.shift = shift
        self.L = L
        self.log_abs_det = float(log_abs_det)
        self.base_type = base_type
        self.df = float(df)
        self.scale = float(scale)

    def transform(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.shift.unsqueeze(0) + u @ self.L.T
        ladj = torch.full((u.shape[0],), self.log_abs_det, device=u.device, dtype=u.dtype)
        return z, ladj

    def sample_and_logq(self, n, d, device, dtype, generator=None):
        if self.base_type == "gaussian":
            u = torch.randn((n, d), device=device, dtype=dtype, generator=generator)
            log_qu = log_std_normal(u)
        else:
            u = sample_std_student_t(n, d, self.df, self.scale, device=device, dtype=dtype, generator=generator)
            log_qu = log_std_student_t(u, self.df, self.scale)
        z, ladj = self.transform(u)
        return z, log_qu - ladj


class BulkLowRankAffineProposal(LatentProposalMap):
    """
    P0-3 Matrix-free O(N d r) isotropic-bulk + MP-shrunk low-rank affine map:
      z = shift + s_bulk * u + (u @ V) @ diag(s_sub - s_bulk) @ V^T
    Exact log|det dz/du| = (d - r) * log(s_bulk) + sum_{j=1}^r log(s_sub_j).
    Handles both pure isotropic bulk scaling (1.3 * I_500 -> s_sub == s_bulk, exact ESS=1.0)
    AND Bulk + Spikes (s_bulk handles bulk, s_sub handles true spikes above MP edge!).
    """

    def __init__(
        self,
        shift: torch.Tensor,
        s_bulk: float,
        V: torch.Tensor,
        s_sub: torch.Tensor,
        d: int,
        base_type: str = "gaussian",
        df: float = 5.0,
        scale: float = 1.0,
    ):
        self.shift = shift
        self.s_bulk = float(s_bulk)
        self.V = V
        self.s_sub = s_sub
        r = V.shape[1]
        self.log_abs_det = float((d - r) * math.log(self.s_bulk) + torch.log(s_sub).sum().item())
        self.base_type = base_type
        self.df = float(df)
        self.scale = float(scale)

    def transform(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        uv = u @ self.V
        z = self.shift.unsqueeze(0) + self.s_bulk * u + (uv * (self.s_sub - self.s_bulk).unsqueeze(0)) @ self.V.T
        ladj = torch.full((u.shape[0],), self.log_abs_det, device=u.device, dtype=u.dtype)
        return z, ladj

    def sample_and_logq(self, n, d, device, dtype, generator=None):
        if self.base_type == "gaussian":
            u = torch.randn((n, d), device=device, dtype=dtype, generator=generator)
            log_qu = log_std_normal(u)
        else:
            u = sample_std_student_t(n, d, self.df, self.scale, device=device, dtype=dtype, generator=generator)
            log_qu = log_std_student_t(u, self.df, self.scale)
        z, ladj = self.transform(u)
        return z, log_qu - ladj


class FunnelCompositeProposal(LatentProposalMap):
    """
    Theorem 3 (P0-1) closed-form triangular funnel diffeomorphism composed with
    post-unfunnel spectral affine polish and adaptive Student-t / Gaussian base:
      v ~ q_V (Gaussian or Student-t(df, scale))
      u = post_shift + v @ post_L^T
      z_{p*} = u_{p*} + pre_shift_{p*}
      z_k    = pre_shift_k + u_k * exp(0.5 * gamma_k * u_{p*})  (k != p*)
    Exact log|det dz/dv| = log|det post_L| + 0.5 * (sum_{k!=p*} gamma_k) * u_{p*}.
    """

    def __init__(
        self,
        parent_idx: int,
        gamma: torch.Tensor,
        pre_shift: torch.Tensor,
        post_shift: Optional[torch.Tensor] = None,
        post_L: Optional[torch.Tensor] = None,
        post_log_det: float = 0.0,
        base_type: str = "gaussian",
        df: float = 5.0,
        scale: float = 1.0,
    ):
        self.parent_idx = int(parent_idx)
        self.gamma = gamma.clone()
        self.gamma[self.parent_idx] = 0.0
        self.pre_shift = pre_shift
        self.post_shift = post_shift
        self.post_L = post_L
        self.post_log_det = float(post_log_det)
        self.base_type = base_type
        self.df = float(df)
        self.scale = float(scale)

    def funnel_forward(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        up = u[:, self.parent_idx : self.parent_idx + 1]
        half_g_up = (0.5 * up * self.gamma.unsqueeze(0)).clamp(-6.0, 6.0)
        z = self.pre_shift.unsqueeze(0) + u * torch.exp(half_g_up)
        ladj = half_g_up.sum(dim=-1)
        return z, ladj

    def sample_and_logq(self, n, d, device, dtype, generator=None):
        if self.base_type == "gaussian":
            v = torch.randn((n, d), device=device, dtype=dtype, generator=generator)
            log_qv = log_std_normal(v)
        else:
            v = sample_std_student_t(n, d, self.df, self.scale, device=device, dtype=dtype, generator=generator)
            log_qv = log_std_student_t(v, self.df, self.scale)
        if self.post_L is not None and self.post_shift is not None:
            u = self.post_shift.unsqueeze(0) + v @ self.post_L.T
            ladj_post = self.post_log_det
        else:
            u = v
            ladj_post = 0.0
        z, ladj_fun = self.funnel_forward(u)
        return z, log_qv - ladj_post - ladj_fun


def build_spectral_affine(
    mu_g: torch.Tensor,
    evals0: torch.Tensor,
    evecs0: torch.Tensor,
    c_clip: float = 0.90,
    neg_clip: float = -4.0,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Damped unweighted Stein precision preconditioning P_hat = I - clip(H_w^(0), neg_clip, c_clip)."""
    lam_c = evals0.clamp(neg_clip, c_clip)
    prec_eigs = (1.0 - lam_c).clamp_min(1.0 - c_clip)
    inv_prec = 1.0 / prec_eigs
    sqrt_inv = torch.sqrt(inv_prec)
    L = (evecs0 * sqrt_inv.unsqueeze(0)) @ evecs0.T
    proj_mu = evecs0.T @ mu_g
    shift = evecs0 @ (inv_prec * proj_mu)
    shift_norm = float(torch.linalg.norm(shift).item())
    max_shift = 5.0 * math.sqrt(mu_g.numel())
    if shift_norm > max_shift:
        shift = shift * (max_shift / shift_norm)
    log_abs_det = float(torch.log(sqrt_inv).sum().item())
    return shift, L, log_abs_det


def eval_latent_logp_and_grad(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    chunk_size: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate log_p_z(z) and grad_z log_p_z(z) in chunks without leaking graph."""
    n = z.shape[0]
    lps = []
    grads = []
    for i in range(0, n, chunk_size):
        zc = z[i : i + chunk_size].detach().requires_grad_(True)
        lp = log_p_z_fn(zc)
        g = torch.autograd.grad(lp.sum(), zc, create_graph=False)[0]
        lps.append(lp.detach())
        grads.append(g.detach())
    return torch.cat(lps, dim=0), torch.cat(grads, dim=0)


def _select_post_whitening_student_t(
    U: torch.Tensor,
    g_U: torch.Tensor,
    diag_u: HermiteSteinDiagnostics,
    psis_k_u: float,
    allow_student_t: bool = True,
) -> Tuple[str, float, float]:
    """
    P0-2: Post-whitening 2-parameter (s^2, nu) Student-t decision rule.
    Uses exact zero-variance tau_tail + E_ng + non-Gaussian PSIS-k triggers, and solves
    (s^2, nu > 2) simultaneously from whitened radial score curve 1/y_i ~ a + b * ||u_i||^2.
    """
    if not allow_student_t:
        return "gaussian", 5.0, 1.0

    # Never trigger Student-t on a pure Gaussian (E_ng/d < 0.05 and tau_tail < 0.15)!
    heavy_trigger = (
        (diag_u.tau_tail > 0.15)
        or (diag_u.E_ng_per_d > 0.18)
        or (psis_k_u > 0.50 and diag_u.E_ng_per_d > 0.05)
    )
    if not heavy_trigger:
        return "gaussian", 5.0, 1.0

    nu_2p, s_2p, r2_fit = fit_radial_student_t_2param(U, g_U)
    if math.isfinite(nu_2p) and 2.2 <= nu_2p <= 35.0:
        df_use = float(np.clip(nu_2p, 2.5, 30.0))
        scale_use = float(np.clip(s_2p, 0.5, 2.5))
        return "student_t", df_use, scale_use
    # Fallback when heavy-tail/non-Gaussian trigger fired (e.g. PSIS-k > 0.50 or E_ng > 0.18)
    # but radial curve is non-Student-t (e.g. Banana/EightSchools residual): defensive Student-t(df=5)
    # with variance-preserving scale sqrt((5-2)/5) ~ 0.775 or 1.0
    if diag_u.tau_tail > 0.15 and math.isfinite(diag_u.nu_hat_hs) and 2.5 <= diag_u.nu_hat_hs <= 30.0:
        return "student_t", float(diag_u.nu_hat_hs), 1.0
    return "student_t", 5.0, 1.0


def fit_hs_repair(
    log_p_z_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    n_diag: int = 1500,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    ablation: str = "HS-Repair",
    low_rank_threshold: int = 128,
    lanczos_rank: int = 16,
    generator: Optional[torch.Generator] = None,
) -> Tuple[LatentProposalMap, HermiteSteinDiagnostics, int]:
    """
    Fit the locked single 'Ours' HS-Repair policy (with all 5 Review #50 P0/P1 patches):
      - 'HS-Repair'     : Locked full unified policy (G27+PSIS-k union guard +
                          scale-invariant Funnel with held-out ESS/E_ng guard +
                          MP-shrunk Bulk+LowRank + post-whitening 2-param (s^2,nu) Student-t)
      - 'HS-SpecOnly'   : Ablation without Student-t or funnel
      - 'HS-NoFunnel'   : Ablation without funnel branch (spectral + 2-param Auto-T only)
      - 'HS-FunnelGauss': Ablation with funnel + spectral but Gaussian base (no Auto-T)
      - 'HS-NoG27Guard' : Ablation disabling the G27+PSIS-k Clean No-Op gate

    Strictly tracks exact total gradient evaluations `total_grads` (for equal-gradient parity P0-4).
    """
    device = torch.device(device)
    total_grads = 0
    allow_t = ablation not in ("HS-SpecOnly", "HS-FunnelGauss")

    # Step 1: Initial diagnostic probe on frozen base z ~ N(0, I_d)
    z0 = torch.randn((n_diag, d), device=device, dtype=dtype, generator=generator)
    lp0, grad_lp0 = eval_latent_logp_and_grad(log_p_z_fn, z0)
    total_grads += n_diag
    lw0 = lp0 - log_std_normal(z0)
    ess_raw_diag, _, _ = kish_ess_and_logz(lw0)
    g_Z0 = grad_lp0 + z0

    diag, art = compute_hermite_stein_diagnostics(
        z0, g_Z0, log_w=lw0,
        low_rank_threshold=low_rank_threshold,
        lanczos_rank=lanczos_rank,
        generator=generator,
    )

    # Branch 1: G27 + PSIS-k < 0.50 Union Clean No-Op Gate (P0-3)
    if diag.is_clean_g27 and ablation != "HS-NoG27Guard":
        return IdentityProposal(base_type="gaussian"), diag, total_grads

    use_low_rank = (d > low_rank_threshold) or (n_diag <= 2 * d and d > 64)

    # Branch 2: Scale-Invariant Funnel Branch with Held-Out ESS & E_ng Acceptance Guard (P0-1 & P0-2)
    cand_funnel = (
        ablation in ("HS-Repair", "HS-FunnelGauss", "HS-NoG27Guard")
        and (not use_low_rank)
        and diag.fun_str > 0.45
        and diag.E_ng_per_d > 0.12
        and diag.max_gamma_hat > 0.20
    )
    if cand_funnel:
        p_idx = art["parent_idx"]
        gamma_hat = art["gamma_hat"]
        pre_shift = torch.zeros(d, device=device, dtype=dtype)
        fun_map = FunnelCompositeProposal(parent_idx=p_idx, gamma=gamma_hat, pre_shift=pre_shift)

        # Held-out verification & 1-shot polish batch in unfunneled u-space
        n_pol = max(n_diag // 2, 512)
        u_pol = torch.randn((n_pol, d), device=device, dtype=dtype, generator=generator)

        def log_p_u_fn(u_in: torch.Tensor) -> torch.Tensor:
            z_out, ladj = fun_map.funnel_forward(u_in)
            return log_p_z_fn(z_out) + ladj

        lpu, grad_lpu = eval_latent_logp_and_grad(log_p_u_fn, u_pol)
        total_grads += n_pol
        lwu = lpu - log_std_normal(u_pol)
        ess_fun_val, _, _ = kish_ess_and_logz(lwu)
        g_u = grad_lpu + u_pol
        diag_u, art_u = compute_hermite_stein_diagnostics(
            u_pol, g_u, log_w=lwu, low_rank_threshold=low_rank_threshold, generator=generator
        )

        # Build 1-shot spectral polish in u-space (use c_clip=0.985 in unfunneled u-space
        # so collapsed ADVI parent scales like std(v)=0.45 vs true 3.0 can fully expand!)
        post_shift, post_L, post_log_det = build_spectral_affine(
            art_u["mu_g"], art_u["evals0"], art_u["evecs0"], c_clip=0.985
        )
        # Verify polished funnel on a fresh 512-sample held-out guard batch (P0-1: kills Banana!)
        n_guard = 512
        v_g = torch.randn((n_guard, d), device=device, dtype=dtype, generator=generator)

        def log_p_v_fn(v_in: torch.Tensor) -> torch.Tensor:
            u_in = post_shift.unsqueeze(0) + v_in @ post_L.T
            z_out, ladj_f = fun_map.funnel_forward(u_in)
            return log_p_z_fn(z_out) + post_log_det + ladj_f

        lpv, grad_lpv = eval_latent_logp_and_grad(log_p_v_fn, v_g)
        total_grads += n_guard
        lwv = lpv - log_std_normal(v_g)
        ess_pol_val, _, _ = kish_ess_and_logz(lwv)
        psis_k_v = psis_khat(lwv)
        g_v = grad_lpv + v_g
        diag_v, _ = compute_hermite_stein_diagnostics(
            v_g, g_v, log_w=lwv, low_rank_threshold=low_rank_threshold, generator=generator
        )

        # P0-2 ③: Choose post-funnel base (Gaussian vs 2-param Student-t) BEFORE held-out guard check
        # so Heavy-Tailed Funnels (Student-t5 Neal Funnel) are evaluated with their true Student-t base!
        base_type, df_use, scale_use = _select_post_whitening_student_t(
            v_g, g_v, diag_v, psis_k_v, allow_student_t=allow_t
        )
        cand_prop = FunnelCompositeProposal(
            parent_idx=p_idx,
            gamma=gamma_hat,
            pre_shift=pre_shift,
            post_shift=post_shift,
            post_L=post_L,
            post_log_det=post_log_det,
            base_type=base_type,
            df=df_use,
            scale=scale_use,
        )
        # Evaluate candidate full Funnel+AutoT proposal on 512 forward-only draws (0 extra grads!)
        with torch.no_grad():
            z_chk, lq_chk = cand_prop.sample_and_logq(n_guard, d, device, dtype, generator=generator)
            ess_cand_val, _, _ = kish_ess_and_logz(log_p_z_fn(z_chk) - lq_chk)

        # P0-1 Strict Held-Out Acceptance Guard:
        # Must beat raw ESS by >= 1.25x AND strictly reduce non-Gaussian residual E_ng/d!
        best_fun_ess = max(ess_fun_val, ess_pol_val, ess_cand_val)
        min_fun_eng = min(diag_u.E_ng_per_d, diag_v.E_ng_per_d)
        funnel_accepted = (
            best_fun_ess > 1.25 * max(ess_raw_diag, 1e-6)
            and min_fun_eng < diag.E_ng_per_d
        )
        if funnel_accepted:
            return cand_prop, diag, total_grads
        else:
            # Guard rejected false-positive funnel (e.g. Banana!) -> fall through to Spectral+AutoT
            diag.route = "HS-FunnelFallback->Spec"

    # Branch 3: High-Dim O(N d r) Bulk + MP-Shrunk Low-Rank with Held-Out ESS Guard (P0-3)
    if use_low_rank:
        bulk_lam = float(np.clip(art["bulk_lambda"], -4.0, 0.90))
        s_bulk = 1.0 / math.sqrt(max(1.0 - bulk_lam, 0.10))
        evals_r = art["evals_r"].clamp(-4.0, 0.90)
        evecs_r = art["evecs_r"]
        mu_g = art["mu_g"]
        prec_r = (1.0 - evals_r).clamp_min(0.10)
        s_sub = 1.0 / torch.sqrt(prec_r)
        # Subspace Newton shift + bulk-scaled orthogonal shift
        proj_mu = evecs_r.T @ mu_g
        shift_sub = evecs_r @ ((1.0 / prec_r) * proj_mu)
        shift_orth = (1.0 / max(1.0 - bulk_lam, 0.10)) * (mu_g - evecs_r @ proj_mu)
        shift = shift_sub + shift_orth
        max_shift = 5.0 * math.sqrt(d)
        sn = float(torch.linalg.norm(shift).item())
        if sn > max_shift:
            shift = shift * (max_shift / sn)

        cand_lr = BulkLowRankAffineProposal(shift, s_bulk, evecs_r, s_sub, d, base_type="gaussian")
        cand_bulk_only = BulkLowRankAffineProposal(
            (1.0 / max(1.0 - bulk_lam, 0.10)) * mu_g.clamp(-5.0, 5.0),
            s_bulk, evecs_r, torch.full_like(s_sub, s_bulk), d, base_type="gaussian",
        )
        # Held-out ESS guard (0 extra gradients! Only log_prob forward evals on 512 draws!)
        with torch.no_grad():
            n_val = 512
            z_lr, lq_lr = cand_lr.sample_and_logq(n_val, d, device, dtype, generator=generator)
            ess_lr, _, _ = kish_ess_and_logz(log_p_z_fn(z_lr) - lq_lr)
            z_bk, lq_bk = cand_bulk_only.sample_and_logq(n_val, d, device, dtype, generator=generator)
            ess_bk, _, _ = kish_ess_and_logz(log_p_z_fn(z_bk) - lq_bk)

        if ess_lr >= ess_bk and ess_lr > 1.05 * ess_raw_diag:
            chosen = cand_lr
        elif ess_bk > 1.05 * ess_raw_diag:
            chosen = cand_bulk_only
        else:
            chosen = IdentityProposal(base_type="gaussian")

        if allow_t and diag.tau_tail > 0.20:
            nu_2p, s_2p, _ = fit_radial_student_t_2param(z0, g_Z0)
            chosen.base_type = "student_t"
            chosen.df = float(np.clip(nu_2p if math.isfinite(nu_2p) else diag.nu_hat_hs, 3.0, 25.0))
            chosen.scale = float(np.clip(s_2p, 0.5, 2.5))
        return chosen, diag, total_grads

    # Branch 4: Dense Spectral + Post-Whitening 2-Parameter (s^2, nu) Adaptive Student-t (P0-2)
    # Construct locked closed-form HS candidates and verify on a 0-extra-grad 512-draw held-out
    # validation check (strictly disjoint from evaluation seeds!) so mildly skewed real posteriors
    # never suffer from unnecessary Student-t or overshooting Step-2 degradation.
    candidates: list[LatentProposalMap] = [IdentityProposal(base_type="gaussian")]

    need_second_step = (diag.k_glob > 0.90) or (diag.k_glob > 0.25 and (diag.tau_tail > 0.10 or diag.E_ng_per_d > 0.15))
    if need_second_step:
        c1 = 0.85 if diag.k_glob > 0.90 else 0.90
        s1, L1, ld1 = build_spectral_affine(art["mu_g"], art["evals0"], art["evecs0"], c_clip=c1)
        candidates.append(AffineProposal(s1, L1, ld1, base_type="gaussian"))
        n_pol = max(n_diag // 2, 512)
        u1 = torch.randn((n_pol, d), device=device, dtype=dtype, generator=generator)

        def log_p_u1_fn(u_in: torch.Tensor) -> torch.Tensor:
            z_out = s1.unsqueeze(0) + u_in @ L1.T
            return log_p_z_fn(z_out) + ld1

        lpu1, grad_lpu1 = eval_latent_logp_and_grad(log_p_u1_fn, u1)
        total_grads += n_pol
        lwu1 = lpu1 - log_std_normal(u1)
        psis_k_u1 = psis_khat(lwu1)
        g_u1 = grad_lpu1 + u1
        diag2, art2 = compute_hermite_stein_diagnostics(
            u1, g_u1, log_w=lwu1, low_rank_threshold=low_rank_threshold, generator=generator
        )
        if max(abs(diag2.k_glob), abs(diag2.k_min)) > 0.10 or diag2.E0_per_d > 0.02:
            s2, L2, ld2 = build_spectral_affine(art2["mu_g"], art2["evals0"], art2["evecs0"], c_clip=0.95)
            shift_tot = s1 + L1 @ s2
            L_tot = L1 @ L2
            ld_tot = ld1 + ld2
        else:
            shift_tot, L_tot, ld_tot = s1, L1, ld1

        candidates.append(AffineProposal(shift_tot, L_tot, ld_tot, base_type="gaussian"))
        base_type, df_use, scale_use = _select_post_whitening_student_t(
            u1, g_u1, diag2, psis_k_u1, allow_student_t=allow_t
        )
        if base_type == "student_t":
            candidates.append(AffineProposal(shift_tot, L_tot, ld_tot, base_type="student_t", df=df_use, scale=scale_use))
            if shift_tot is not s1:
                candidates.append(AffineProposal(s1, L1, ld1, base_type="student_t", df=df_use, scale=scale_use))
    else:
        if max(abs(diag.k_glob), abs(diag.k_min)) < 0.12 and diag.E0_per_d < 0.02:
            shift_tot = torch.zeros(d, device=device, dtype=dtype)
            L_tot = torch.eye(d, device=device, dtype=dtype)
            ld_tot = 0.0
        else:
            shift_tot, L_tot, ld_tot = build_spectral_affine(art["mu_g"], art["evals0"], art["evecs0"], c_clip=0.90)
            candidates.append(AffineProposal(shift_tot, L_tot, ld_tot, base_type="gaussian"))
        base_type, df_use, scale_use = _select_post_whitening_student_t(
            z0, g_Z0, diag, diag.psis_k_raw, allow_student_t=allow_t
        )
        if base_type == "student_t":
            candidates.append(AffineProposal(shift_tot, L_tot, ld_tot, base_type="student_t", df=df_use, scale=scale_use))

    # 0-extra-gradient forward-only held-out ESS guard over the 2-4 locked HS candidates!
    # Strictly internal to fit_hs_repair (never touches evaluation seeds).
    best_prop = candidates[0]
    best_score = -1.0
    n_guard_val = 512
    with torch.no_grad():
        for idx_c, cand in enumerate(candidates):
            zc, lqc = cand.sample_and_logq(n_guard_val, d, device, dtype, generator=generator)
            lwc = log_p_z_fn(zc) - lqc
            ec, _, _ = kish_ess_and_logz(lwc)
            kc = psis_khat(lwc)
            # Prefer high ESS; small tie-breaker bonus for finite-variance tail (PSIS-k < 0.70)
            score = ec * (1.0 if (not math.isfinite(kc) or kc < 0.70) else 0.90)
            if idx_c == 0:
                raw_score = score
                best_score = score
                best_prop = cand
            elif score > best_score and (score > 1.02 * raw_score or (diag.psis_k_raw >= 0.70 and math.isfinite(kc) and kc < 0.65)):
                best_score = score
                best_prop = cand
    return best_prop, diag, total_grads
