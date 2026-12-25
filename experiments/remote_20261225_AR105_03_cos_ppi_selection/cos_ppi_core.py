"""COS-PPI Core Library: Estimators, Exact Rectangular Gavish-Donoho SVD, and All 13 Baselines.

Implements:
  - labeled_only: Labeled-Only Paired (Miller 2024, arXiv:2411.00640)
  - diag_ppi: Official ppi_py Per-Model Diagonal PPI++ (Angelopoulos et al. 2023 / AutoEval 2024)
  - shared_ppi: Official ppi_py Vector Shared-Scalar PPI++ (coord=None)
  - pair_ppi: Pairwise-Difference PPI++ (Nelson & Staum 2006 / Chatzi et al. 2024)
  - hodge_pair_ppi: 3-line Transitive Hodge-Projected Pairwise-PPI++
  - full_reppi: Full-M Cross-Fitted RePPI (Ji, Lei & Zrnic 2025, arXiv:2501.09731)
  - gcv_ridge_reppi: Full-M Cross-Fitted GCV-Ridge RePPI
  - centered_gcv_ridge_reppi: Orthogonal Centered Full-M GCV-Ridge RePPI
  - unlab_cov_reppi: Unlabeled-Covariance Matrix RePPI (exact Sigma_FF,un + ridge)
  - collabeval_svd: CollabEval-adapted SVD + Cross-PPI (arXiv:2607.05046-adapted)
  - pas: Prediction-Powered Adaptive Shrinkage (ICML 2025, arXiv:2502.14166)
  - uncentered_svd_reppi: Ablation Veto-1B - Unsupervised GD-SVD on uncentered F_un (no Step 1 P, rank r+1)
  - cos_ppi_r0: Ablation Veto-1A - Step 1 orthogonal decomposition P only (r=0, own contrast proxy)
  - cos_ppi_shared_z: COS-PPI (Shared-Z Only, X_i = Z_i) - identical shared basis across all models,
                      guaranteeing exact linearity beta_a - beta_b = H_gamma(l_a - l_b) & unconditional >=0 pairwise ESS
  - cos_ppi: Full COS-PPI ([Z_i, F_tilde_{i,m}], locked identity: P + exact rectangular GD-SVD + K=5 ridge + max-t)
  - cos_ppi_gd2858: Diagnostic ablation using square GD constant 2.858 instead of exact omega(beta)
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import integrate, optimize

try:
    from ppi_py import ppi_mean_pointestimate as _ppi_py_mean_pointestimate

    HAS_PPI_PY = True
except Exception:
    _ppi_py_mean_pointestimate = None
    HAS_PPI_PY = False


# ---------------------------------------------------------------------------
# Exact Rectangular Gavish-Donoho (2014) Optimal Hard Threshold omega(beta)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=256)
def gavish_donoho_omega(beta: float) -> float:
    """Exact Gavish & Donoho (2014) unknown-noise coefficient omega(beta) = lambda*(beta) / sqrt(mu_beta).

    Args:
        beta: Aspect ratio min(N, d) / max(N, d) in (0, 1].
    """
    b = float(beta)
    if b <= 0.0:
        return math.sqrt(2.0)
    b = min(b, 1.0)
    # Optimal known-noise threshold lambda*(beta) (GD 2014, Eq. 11)
    lam_star = math.sqrt(
        2.0 * (b + 1.0) + (8.0 * b) / (b + 1.0 + math.sqrt(b * b + 14.0 * b + 1.0))
    )
    if b < 1e-6:
        return lam_star

    # Marchenko-Pastur median mu_beta via exact numerical integration + Brent root-finding
    lo = (1.0 - math.sqrt(b)) ** 2
    hi = (1.0 + math.sqrt(b)) ** 2

    def mp_pdf(t: float) -> float:
        if t <= lo or t >= hi:
            return 0.0
        return math.sqrt((hi - t) * (t - lo)) / (2.0 * math.pi * b * t)

    def mp_cdf_minus_half(x: float) -> float:
        val, _ = integrate.quad(mp_pdf, lo, x, epsabs=1e-9, epsrel=1e-9, limit=100)
        return val - 0.5

    mu_beta = optimize.brentq(mp_cdf_minus_half, lo + 1e-12, hi - 1e-12, xtol=1e-9)
    return float(lam_star / math.sqrt(mu_beta))


def select_gd_rank(
    mat_centered: np.ndarray,
    effective_cols: int,
    n_lab: int,
    use_square_2858: bool = False,
    max_rank: int = 5,
    min_rank: int = 0,
) -> tuple[int, np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute unsupervised SVD on unlabeled matrix and select rank via Gavish-Donoho threshold.

    Strictly operates on unlabeled data only (G29).
    """
    N, M = mat_centered.shape
    _, s, vt = np.linalg.svd(mat_centered, full_matrices=False)
    d_eff = max(1, min(int(effective_cols), len(s)))
    s_eff = s[:d_eff]
    s_med = float(np.median(s_eff))
    beta = float(min(N, d_eff)) / float(max(N, d_eff))
    omega = 2.8582 if use_square_2858 else gavish_donoho_omega(beta)
    thresh = omega * s_med
    if s_med <= 1e-14:
        r_gd = 0
    else:
        r_gd = int(np.sum(s_eff > thresh))
    r_cap = min(max_rank, max(1, n_lab // 10), max(1, d_eff))
    r = int(np.clip(r_gd, min_rank, r_cap))
    basis = vt[:r].T if r > 0 else np.zeros((M, 0), dtype=np.float64)
    meta = {
        "r_gd_raw": r_gd,
        "r_selected": r,
        "beta": round(beta, 6),
        "omega": round(omega, 6),
        "s_median": round(s_med, 6),
        "threshold": round(thresh, 6),
        "top_singular_values": [round(float(x), 6) for x in s_eff[: min(10, d_eff)]],
    }
    return r, basis, s_eff, meta


# ---------------------------------------------------------------------------
# Fast Exact Two-Term Influence Multiplier Bootstrap (No Cholesky Singularity)
# ---------------------------------------------------------------------------
def _sym_sqrt(cov: np.ndarray) -> np.ndarray:
    """Symmetric matrix square root S such that S.T @ S == PSD(cov)."""
    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    vals = np.maximum(vals, 0.0)
    return (vecs * np.sqrt(vals)[None, :]).T  # shape (M, M)


def compute_pairwise_and_winner_inference(
    mu: np.ndarray,
    rect_lab: np.ndarray,
    u_unlab: np.ndarray | None = None,
    alpha: float = 0.05,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary_loss: bool = False,
    p_dim_fit: int = 0,
    k_folds: int = 5,
    se_pair_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact two-term joint covariance, pairwise 95% CIs, and BOTH:
      1. All-pairs simultaneous 95% max-t band (M*(M-1)/2 pairs, strong FWER under all-equal null)
      2. Top-1 simultaneous 95% winner set (Mogstad/Hsu M-1 opponents per candidate m)

    Uses direct empirical multiplier bootstrap on centered influence matrices (no Cholesky!),
    immune to rank deficiency when M >= n, with:
      - Fold-fit degrees-of-freedom inflation n_fit / (n_fit - p_dim_fit)
      - Small-n binary 0-1 Ledoit-Wolf / O(1/n^2) variance floor preventing 0/0 collapse on 0-3 disagreements.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, M = rect_lab.shape
    R_c = rect_lab - rect_lab.mean(axis=0, keepdims=True)
    # Fold-fit df inflation: n_fit = (1 - 1/K)*n; inflate labeled covariance by n_fit / max(2, n_fit - p_dim_fit)
    if p_dim_fit > 0 and k_folds >= 2:
        n_fit = max(2.0, n * (1.0 - 1.0 / float(k_folds)))
        df_inflate = n_fit / max(2.0, n_fit - float(p_dim_fit))
    else:
        df_inflate = 1.0
    cov_lab = df_inflate * (R_c.T @ R_c) / float(n * max(1, n - 1))

    if u_unlab is not None and len(u_unlab) > 1:
        N = u_unlab.shape[0]
        U_c = u_unlab - u_unlab.mean(axis=0, keepdims=True)
        cov_un = (U_c.T @ U_c) / float(N * (N - 1))
        S_un = _sym_sqrt(cov_un)
    else:
        cov_un = np.zeros((M, M), dtype=np.float64)
        S_un = None

    cov_tot = cov_lab + cov_un

    # Pairwise SE matrix: se_ab = sqrt(cov_aa + cov_bb - 2 cov_ab)
    diag = np.diag(cov_tot)
    var_pair = diag[:, None] + diag[None, :] - 2.0 * cov_tot
    var_pair = np.maximum(var_pair, 0.0)
    if se_pair_override is not None:
        var_pair = np.maximum(se_pair_override**2, 0.0)

    # Small-n binary 0-1 guard (External Review A3):
    # When two models disagree on only 0-3 out of n=50 items, empirical pairwise variance can collapse to 0.
    # Apply mild diagonal/Laplace continuity floor: var_floor = 1.0 / (n * n) for binary 0-1 losses
    # (equivalent to +1 pseudo-disagreement / n^2, vanishing as O(1/n^2) while strictly eliminating 0/0 spikes).
    if is_binary_loss:
        var_floor = 1.0 / float(n * n)
        var_pair_safe = var_pair + var_floor * (1.0 - np.eye(M))
    else:
        var_pair_safe = var_pair + 1e-12 * (1.0 - np.eye(M))
    se_pair = np.sqrt(var_pair_safe)

    # Pairwise 95% nominal CI (Student-t_{n-1-p} quantile)
    from scipy.stats import norm as std_norm
    from scipy.stats import t as student_t

    df_t = max(2, n - 1 - p_dim_fit)
    t_crit_pair = float(student_t.ppf(1.0 - alpha / 2.0, df=df_t))
    diff_mat = mu[:, None] - mu[None, :]
    ci_half_pair = t_crit_pair * se_pair

    # Direct influence multiplier bootstrap (zero Cholesky!) with exact per-pair Student-t copula mapping.
    # For each bootstrap draw, W has exact covariance cov_tot, so every pair's ratio |W_a - W_b|/se_ab
    # is marginally N(0,1) with the exact empirical correlation structure; mapping through the monotone
    # Student-t_{df} quantile function t_{df}^{-1}(Phi(.)) accounts for per-pair denominator fluctuation
    # across all M*(M-1)/2 pairs without shared-chi2 under-coverage.
    scale_lab = math.sqrt(df_inflate) / math.sqrt(float(n * max(1, n - 1)))
    chunk = 500
    iu, ju = np.triu_indices(M, k=1)
    se_tri = se_pair[iu, ju]
    valid_pairs = se_tri > 1e-10
    max_z_allpairs = np.empty(n_boot, dtype=np.float64)
    # Per-model one-sided max-t over M-1 opponents (Mogstad/Hsu Top-1 winner set)
    max_z_top1_per_m = np.empty((n_boot, M), dtype=np.float64)
    se_safe_full = np.where(se_pair > 1e-10, se_pair, np.inf)
    np.fill_diagonal(se_safe_full, np.inf)

    offset = 0
    while offset < n_boot:
        bs = min(chunk, n_boot - offset)
        xi = rng.standard_normal((bs, n))
        W = (xi @ R_c) * scale_lab
        if S_un is not None:
            eta = rng.standard_normal((bs, M))
            W = W + (eta @ S_un)
        # 1. All-pairs two-sided max-z (M*(M-1)/2 pairs)
        diffs_tri = np.abs(W[:, iu] - W[:, ju])
        if np.any(valid_pairs):
            z_vals = np.zeros_like(diffs_tri)
            z_vals[:, valid_pairs] = diffs_tri[:, valid_pairs] / se_tri[None, valid_pairs]
            max_z_allpairs[offset : offset + bs] = z_vals.max(axis=1)
        else:
            max_z_allpairs[offset : offset + bs] = 0.0
        # 2. Per-candidate one-sided max-z over M-1 opponents: max_{j != m} (W_m - W_j) / se_{m,j}
        dW = W[:, :, None] - W[:, None, :]
        z_one = dW / se_safe_full[None, :, :]
        max_z_top1_per_m[offset : offset + bs] = np.max(z_one, axis=2)
        offset += bs

    # Monotone Student-t_{df} tail calibration (clipped away from 1.0 to avoid inf)
    def _z_to_t(z_val: np.ndarray | float) -> np.ndarray | float:
        p = np.clip(std_norm.cdf(z_val), 1e-15, 1.0 - 1e-15)
        return student_t.ppf(p, df=df_t)

    z_sim_allpairs = float(np.quantile(max_z_allpairs, 1.0 - alpha))
    c_sim_allpairs = float(_z_to_t(z_sim_allpairs))
    z_sim_top1_vec = np.quantile(max_z_top1_per_m, 1.0 - alpha, axis=0)
    c_sim_top1_vec = np.asarray(_z_to_t(z_sim_top1_vec), dtype=np.float64)

    # All-pairs simultaneous FWER winner set (controls strong FWER across all M*(M-1)/2 pairs under global null)
    thresh_all = c_sim_allpairs * se_pair
    np.fill_diagonal(thresh_all, np.inf)
    ruled_out_all = np.any(diff_mat > thresh_all + 1e-12, axis=1)
    ws_allpairs = [int(m) for m in range(M) if not ruled_out_all[m]]
    if not ws_allpairs:
        ws_allpairs = [int(np.argmin(mu))]

    # Top-1 simultaneous winner set (Mogstad/Hsu M-1 opponents: P(m* in S*) >= 1 - alpha)
    thresh_top1 = c_sim_top1_vec[:, None] * se_pair
    np.fill_diagonal(thresh_top1, np.inf)
    ruled_out_top1 = np.any(diff_mat > thresh_top1 + 1e-12, axis=1)
    ws_top1 = [int(m) for m in range(M) if not ruled_out_top1[m]]
    if not ws_top1:
        ws_top1 = [int(np.argmin(mu))]

    return {
        "cov": cov_tot,
        "se_pair": se_pair,
        "t_crit_pair": t_crit_pair,
        "ci_half_pair": ci_half_pair,
        "c_sim": c_sim_allpairs,
        "c_sim_top1_mean": float(np.mean(c_sim_top1_vec)),
        "winner_set_allpairs": ws_allpairs,
        "winner_set_allpairs_size": len(ws_allpairs),
        "winner_set": ws_top1,
        "winner_set_size": len(ws_top1),
        "top1": int(np.argmin(mu)),
    }


# ---------------------------------------------------------------------------
# Helper: 1D PPI++ and K-fold splits
# ---------------------------------------------------------------------------
def _ppi_1d(
    y_lab: np.ndarray, f_lab: np.ndarray, f_un: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Exact 1D PPI++ (official ppi_py formula) returning (est, lam, rect_lab, u_unlab)."""
    n = len(y_lab)
    N = len(f_un)
    r = float(n) / float(N)
    f_all = np.concatenate([f_lab, f_un])
    var_f = float(np.var(f_all, ddof=1))
    if var_f <= 1e-14:
        lam = 0.0
    else:
        cov_yf = float(np.cov(y_lab, f_lab, ddof=1)[0, 1])
        lam = cov_yf / ((1.0 + r) * var_f)
    est = float(np.mean(y_lab) - lam * (np.mean(f_lab) - np.mean(f_un)))
    rect_lab = y_lab - lam * f_lab
    u_unlab = lam * f_un
    return est, lam, rect_lab, u_unlab


def _make_kfold_indices(n: int, k_folds: int, rng: np.random.Generator) -> list[np.ndarray]:
    perm = rng.permutation(n)
    return [arr for arr in np.array_split(perm, k_folds) if len(arr) > 0]


# ---------------------------------------------------------------------------
# Estimators (All 14 arms)
# ---------------------------------------------------------------------------
def est_labeled_only(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    mu = L_lab.mean(axis=0)
    out: dict[str, Any] = {"mu": mu, "top1": int(np.argmin(mu))}
    if do_infer:
        out.update(
            compute_pairwise_and_winner_inference(
                mu, L_lab, None, n_boot=n_boot, rng=rng, is_binary_loss=is_binary
            )
        )
    return out


def est_diag_ppi(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    use_official_ppi_py: bool = True,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    """Official ppi_py per-model Diagonal PPI++ (lam_optim_mode='element', verbatim formula)."""
    n, M = L_lab.shape
    N = F_un.shape[0]
    r = float(n) / float(N)
    lams = np.zeros(M, dtype=np.float64)
    mu = np.zeros(M, dtype=np.float64)
    F_all = np.vstack([F_lab, F_un])
    var_f = np.var(F_all, axis=0, ddof=1)
    Lc = L_lab - L_lab.mean(axis=0, keepdims=True)
    Fc = F_lab - F_lab.mean(axis=0, keepdims=True)
    # Verbatim ppi_py._calc_lam_glm divides cov_grads by n and clips lam to [0, 1]
    cov_lf = np.sum(Lc * Fc, axis=0) / float(max(1, n))
    valid = var_f > 1e-14
    lams[valid] = np.clip(cov_lf[valid] / ((1.0 + r) * var_f[valid]), 0.0, 1.0)

    if use_official_ppi_py and HAS_PPI_PY and np.all(valid):
        mu = np.asarray(
            _ppi_py_mean_pointestimate(L_lab, F_lab, F_un, lam_optim_mode="element"),
            dtype=np.float64,
        ).reshape(M)
    else:
        mu = L_lab.mean(axis=0) - lams * (F_lab.mean(axis=0) - F_un.mean(axis=0))

    rect_lab = L_lab - F_lab * lams[None, :]
    u_unlab = F_un * lams[None, :]
    out: dict[str, Any] = {
        "mu": mu,
        "top1": int(np.argmin(mu)),
        "lambdas": lams,
    }
    if do_infer:
        out.update(
            compute_pairwise_and_winner_inference(
                mu, rect_lab, u_unlab, n_boot=n_boot, rng=rng, is_binary_loss=is_binary
            )
        )
    return out


def est_shared_ppi(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    use_official_ppi_py: bool = True,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    """Official ppi_py Vector Shared-Scalar PPI++ (lam_optim_mode='overall', verbatim formula)."""
    n, M = L_lab.shape
    N = F_un.shape[0]
    r = float(n) / float(N)
    F_all = np.vstack([F_lab, F_un])
    denom = float(np.sum(np.var(F_all, axis=0, ddof=1)))
    Lc = L_lab - L_lab.mean(axis=0, keepdims=True)
    Fc = F_lab - F_lab.mean(axis=0, keepdims=True)
    # Verbatim ppi_py._calc_lam_glm divides cov_grads by n and clips lam to [0, 1]
    num = float(np.sum(Lc * Fc) / float(max(1, n)))
    lam = float(np.clip(num / ((1.0 + r) * denom), 0.0, 1.0)) if denom > 1e-14 else 0.0

    if use_official_ppi_py and HAS_PPI_PY and denom > 1e-14:
        mu = np.asarray(
            _ppi_py_mean_pointestimate(L_lab, F_lab, F_un, lam_optim_mode="overall"),
            dtype=np.float64,
        ).reshape(M)
    else:
        mu = L_lab.mean(axis=0) - lam * (F_lab.mean(axis=0) - F_un.mean(axis=0))

    rect_lab = L_lab - lam * F_lab
    u_unlab = lam * F_un
    out: dict[str, Any] = {"mu": mu, "top1": int(np.argmin(mu)), "lambda": lam}
    if do_infer:
        out.update(
            compute_pairwise_and_winner_inference(
                mu, rect_lab, u_unlab, n_boot=n_boot, rng=rng, is_binary_loss=is_binary
            )
        )
    return out


def est_pair_and_hodge_ppi(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute both Pairwise-Diff PPI++ (non-transitive) and Hodge-Projected Pairwise-PPI++."""
    n, M = L_lab.shape
    N = F_un.shape[0]
    r = float(n) / float(N)

    # Vectorized pairwise covariances:
    # Cov(La - Lb, Fa - Fb) = C_aa + C_bb - C_ab - C_ba where C = Cov(L, F)
    Lc = L_lab - L_lab.mean(axis=0, keepdims=True)
    Fc = F_lab - F_lab.mean(axis=0, keepdims=True)
    C_lf = (Lc.T @ Fc) / float(max(1, n - 1))
    diag_lf = np.diag(C_lf)
    cov_pair = diag_lf[:, None] + diag_lf[None, :] - C_lf - C_lf.T

    # Var(Fa - Fb) on F_all
    F_all = np.vstack([F_lab, F_un])
    Fac = F_all - F_all.mean(axis=0, keepdims=True)
    C_ff = (Fac.T @ Fac) / float(max(1, F_all.shape[0] - 1))
    diag_ff = np.diag(C_ff)
    var_pair = np.maximum(diag_ff[:, None] + diag_ff[None, :] - 2.0 * C_ff, 0.0)

    lam_mat = np.zeros((M, M), dtype=np.float64)
    valid = var_pair > 1e-14
    lam_mat[valid] = cov_pair[valid] / ((1.0 + r) * var_pair[valid])
    np.fill_diagonal(lam_mat, 0.0)

    L_bar = L_lab.mean(axis=0)
    F_bar = F_lab.mean(axis=0)
    Fun_bar = F_un.mean(axis=0)
    dL_bar = L_bar[:, None] - L_bar[None, :]
    dF_bar = (F_bar - Fun_bar)[:, None] - (F_bar - Fun_bar)[None, :]
    delta_mat = dL_bar - lam_mat * dF_bar  # skew-symmetric!

    # Pairwise-Diff PPI++ Top-1 via Copeland wins (lower loss is better: delta_ab < 0)
    wins = np.sum(delta_mat < 0.0, axis=1).astype(np.float64)
    # Tie-break by negative mean margin
    hodge_delta = delta_mat.mean(axis=1)
    top1_pair = int(np.argmax(wins - 1e-6 * hodge_delta))
    pair_out: dict[str, Any] = {
        "delta_mat": delta_mat,
        "mu": L_bar.mean() + hodge_delta,  # only for fallback reference; MSE uses delta_mat!
        "top1": top1_pair,
    }

    # Hodge-Projected Pairwise-PPI++
    mu_bar, _, rect_mean, u_mean = _ppi_1d(L_lab.mean(axis=1), F_lab.mean(axis=1), F_un.mean(axis=1))
    mu_hodge = mu_bar + hodge_delta
    hodge_out: dict[str, Any] = {"mu": mu_hodge, "top1": int(np.argmin(mu_hodge))}

    if do_infer:
        # Linearized influence function for Hodge projection:
        # hodge_delta_a = (1/M) sum_b [ (L_a - L_b) - lam_ab (F_a - F_b) ]
        #               = (L_a - L_bar_i) - ( (sum_b lam_ab)/M * F_a - (1/M) sum_b lam_ab F_b )
        lam_row_mean = lam_mat.mean(axis=1)  # (M,)
        L_tilde = L_lab - L_lab.mean(axis=1, keepdims=True)
        hodge_f_lab = F_lab * lam_row_mean[None, :] - (F_lab @ lam_mat.T) / float(M)
        hodge_f_un = F_un * lam_row_mean[None, :] - (F_un @ lam_mat.T) / float(M)
        rect_lab = rect_mean[:, None] + L_tilde - hodge_f_lab
        u_unlab = u_mean[:, None] + hodge_f_un
        hodge_out.update(
            compute_pairwise_and_winner_inference(
                mu_hodge, rect_lab, u_unlab, n_boot=n_boot, rng=rng, is_binary_loss=is_binary
            )
        )
    return pair_out, hodge_out


def _gcv_ridge_fit(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    alphas: np.ndarray | None = None,
) -> np.ndarray:
    """Exact SVD-accelerated GCV Ridge regression returning coefficient matrix B (p, M)."""
    if alphas is None:
        alphas = np.logspace(-4, 4, 33)
    Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
    Yc = Y_tr - Y_tr.mean(axis=0, keepdims=True)
    n_tr = Xc.shape[0]
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc  # (k, M)
    s2 = s * s
    # Total sum of squares orthogonal to column space of Xc
    y_norm2 = float(np.sum(Yc * Yc))
    uty_norm2 = float(np.sum(UtY * UtY))
    resid_orth = max(0.0, y_norm2 - uty_norm2)

    best_gcv = np.inf
    best_alpha = float(alphas[0])
    for alpha in alphas:
        denom = s2 + alpha
        # Residual in span(U): sum_j (alpha / (s_j^2 + alpha))^2 ||UtY_j||^2
        shrink = alpha / denom
        rss = resid_orth + float(np.sum((shrink[:, None] * UtY) ** 2))
        df = float(np.sum(s2 / denom))
        denom_gcv = max(1e-6, 1.0 - df / float(n_tr))
        gcv = rss / (denom_gcv * denom_gcv)
        if gcv < best_gcv:
            best_gcv = gcv
            best_alpha = float(alpha)

    filt = s / (s2 + best_alpha)
    B = Vt.T @ (filt[:, None] * UtY)
    return B


def est_cross_reppi(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    mode: str = "gcv_ridge",
    k_folds: int = 5,
    center_p: bool = False,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    """Cross-fitted RePPI family:
      - mode='full': unregularized OLS / pinv (jitter 1e-8)
      - mode='gcv_ridge': GCV-Ridge RePPI
      - mode='unlab_cov': Unlabeled-Cov Matrix RePPI using exact Sigma_FF,un + GCV-tuned ridge
    If center_p=True, applies orthogonal projection P first (Centered GCV-Ridge RePPI).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, M = L_lab.shape
    N = F_un.shape[0]
    r_ratio = float(n) / float(N)
    scale_ppi = 1.0 / (1.0 + r_ratio)

    if center_p:
        mu_bar, _, rect_mean, u_mean = _ppi_1d(
            L_lab.mean(axis=1), F_lab.mean(axis=1), F_un.mean(axis=1)
        )
        Y_lab = L_lab - L_lab.mean(axis=1, keepdims=True)
        X_lab = F_lab - F_lab.mean(axis=1, keepdims=True)
        X_un = F_un - F_un.mean(axis=1, keepdims=True)
    else:
        mu_bar = 0.0
        rect_mean = np.zeros(n, dtype=np.float64)
        u_mean = np.zeros(N, dtype=np.float64)
        Y_lab = L_lab
        X_lab = F_lab
        X_un = F_un

    X_un_mean = X_un.mean(axis=0, keepdims=True)
    X_un_c = X_un - X_un_mean
    X_lab_c = X_lab - X_un_mean

    # Precompute unlabeled covariance if needed
    if mode == "unlab_cov":
        Sigma_un = (X_un_c.T @ X_un_c) / float(max(1, N - 1))
        tr_scale = float(np.trace(Sigma_un)) / float(max(1, M))
        if tr_scale <= 1e-14:
            tr_scale = 1.0

    folds = _make_kfold_indices(n, k_folds, rng)
    g_lab = np.zeros((n, M), dtype=np.float64)
    B_avg = np.zeros((M, M), dtype=np.float64)

    for idx_val in folds:
        mask = np.ones(n, dtype=bool)
        mask[idx_val] = False
        X_tr = X_lab_c[mask]
        Y_tr = Y_lab[mask]
        if mode == "full":
            Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
            Yc = Y_tr - Y_tr.mean(axis=0, keepdims=True)
            # Moore-Penrose pseudoinverse (standard unregularized OLS)
            B = np.linalg.pinv(Xc, rcond=1e-8) @ Yc
        elif mode == "gcv_ridge":
            B = _gcv_ridge_fit(X_tr, Y_tr)
        elif mode == "unlab_cov":
            # Exact unlabeled covariance denominator Sigma_un + alpha * tr_scale * I
            # Select alpha by inner 2-fold CV on X_tr, Y_tr so it is a strong steelman
            Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
            Yc = Y_tr - Y_tr.mean(axis=0, keepdims=True)
            n_tr = Xc.shape[0]
            half = n_tr // 2
            best_loss = np.inf
            best_alpha = 1.0
            eigvals, eigvecs = np.linalg.eigh(Sigma_un)
            eigvals = np.maximum(eigvals, 0.0)
            C_tr1 = (Xc[:half].T @ Yc[:half]) / float(max(1, half - 1))
            C_tr2 = (Xc[half:].T @ Yc[half:]) / float(max(1, n_tr - half - 1))
            VtC1 = eigvecs.T @ C_tr1
            VtC2 = eigvecs.T @ C_tr2
            X2V = Xc[half:] @ eigvecs
            X1V = Xc[:half] @ eigvecs
            for alpha in (0.01, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0):
                inv_d = 1.0 / (eigvals + alpha * tr_scale)
                pred2 = X2V @ (inv_d[:, None] * VtC1)
                pred1 = X1V @ (inv_d[:, None] * VtC2)
                loss = float(np.sum((Yc[half:] - pred2) ** 2) + np.sum((Yc[:half] - pred1) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_alpha = alpha
            C_full = (Xc.T @ Yc) / float(max(1, n_tr - 1))
            inv_d = 1.0 / (eigvals + best_alpha * tr_scale)
            B = eigvecs @ (inv_d[:, None] * (eigvecs.T @ C_full))
        else:
            raise ValueError(f"Unknown RePPI mode: {mode}")

        B_scaled = scale_ppi * B
        g_lab[idx_val] = X_lab_c[idx_val] @ B_scaled
        B_avg += (len(idx_val) / float(n)) * B_scaled

    rect_core = Y_lab - g_lab
    u_core = X_un_c @ B_avg  # mean is 0 on unlabeled set
    mu = mu_bar + rect_core.mean(axis=0) + u_core.mean(axis=0)
    out: dict[str, Any] = {"mu": mu, "top1": int(np.argmin(mu))}
    if do_infer:
        rect_tot = rect_mean[:, None] + rect_core
        u_tot = u_mean[:, None] + u_core
        out.update(
            compute_pairwise_and_winner_inference(
                mu, rect_tot, u_tot, n_boot=n_boot, rng=rng, is_binary_loss=is_binary
            )
        )
    return out


def est_collabeval_svd(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    k_folds: int = 5,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    """CollabEval-adapted SVD + Cross-PPI (arXiv:2607.05046-adapted).

    Extracts low-rank SVD strictly on the training-fold labeled scores matrix L_tr
    (matching CollabEval's gold-matrix SVD factor completion without G29 leakage),
    learns a ridge map from F_tr to the gold SVD factors, and cross-fits Cross-PPI.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, M = L_lab.shape
    N = F_un.shape[0]
    scale_ppi = 1.0 / (1.0 + float(n) / float(N))
    F_un_mean = F_un.mean(axis=0, keepdims=True)
    F_un_c = F_un - F_un_mean
    F_lab_c = F_lab - F_un_mean

    folds = _make_kfold_indices(n, k_folds, rng)
    g_lab = np.zeros((n, M), dtype=np.float64)
    B_avg = np.zeros((M, M), dtype=np.float64)

    for idx_val in folds:
        mask = np.ones(n, dtype=bool)
        mask[idx_val] = False
        L_tr = L_lab[mask]
        F_tr = F_lab_c[mask]
        Lc = L_tr - L_tr.mean(axis=0, keepdims=True)
        # SVD on labeled gold scores matrix L_tr (CollabEval core mechanism)
        _, s, vt = np.linalg.svd(Lc, full_matrices=False)
        d_eff = min(Lc.shape)
        beta = float(min(Lc.shape)) / float(max(Lc.shape))
        omega = gavish_donoho_omega(beta)
        s_med = float(np.median(s[:d_eff])) if d_eff > 0 else 0.0
        r_gold = int(np.sum(s[:d_eff] > omega * s_med)) if s_med > 1e-14 else 1
        r_gold = int(np.clip(r_gold, 1, min(5, d_eff)))
        V_r = vt[:r_gold].T  # (M, r_gold)
        # Project targets into gold SVD subspace and fit GCV-ridge from F_tr
        Z_gold = Lc @ V_r  # (n_tr, r_gold)
        W = _gcv_ridge_fit(F_tr, Z_gold)  # (M, r_gold)
        B_scaled = scale_ppi * (W @ V_r.T)  # (M, M)
        g_lab[idx_val] = F_lab_c[idx_val] @ B_scaled
        B_avg += (len(idx_val) / float(n)) * B_scaled

    rect_lab = L_lab - g_lab
    u_unlab = F_un_c @ B_avg
    mu = rect_lab.mean(axis=0) + u_unlab.mean(axis=0)
    out: dict[str, Any] = {"mu": mu, "top1": int(np.argmin(mu))}
    if do_infer:
        out.update(
            compute_pairwise_and_winner_inference(
                mu, rect_lab, u_unlab, n_boot=n_boot, rng=rng, is_binary_loss=is_binary
            )
        )
    return out


def est_pas(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    """Prediction-Powered Adaptive Shrinkage (PAS, ICML 2025, arXiv:2502.14166).

    Empirical-Bayes parallel shrinkage across the M Diagonal PPI++ estimators.
    """
    n, M = L_lab.shape
    N = F_un.shape[0]
    diag_res = est_diag_ppi(L_lab, F_lab, F_un, use_official_ppi_py=False, do_infer=False)
    mu_diag = diag_res["mu"]
    lams = diag_res["lambdas"]
    rect_lab = L_lab - F_lab * lams[None, :]
    u_unlab = F_un * lams[None, :]
    v_m = np.var(rect_lab, axis=0, ddof=1) / float(n) + np.var(u_unlab, axis=0, ddof=1) / float(N)
    v_m = np.maximum(v_m, 1e-12)

    # SURE / Method-of-Moments empirical Bayes prior (mu_0, tau^2)
    inv_v = 1.0 / v_m
    mu_0 = float(np.sum(inv_v * mu_diag) / np.sum(inv_v))
    # Unbiased prior variance estimate: max(0, mean((mu_m - mu_0)^2 - v_m))
    # Use iterative SURE grid over tau^2 for optimal Stein shrinkage
    s2_raw = float(np.mean((mu_diag - mu_0) ** 2))
    tau2_grid = np.concatenate([[0.0], np.geomspace(1e-7, max(1e-3, 10.0 * s2_raw), 60)])
    best_sure = np.inf
    best_tau2 = max(0.0, float(np.mean((mu_diag - mu_0) ** 2 - v_m)))
    for tau2 in tau2_grid:
        w = tau2 / (tau2 + v_m)
        # SURE(w) = sum_m [ (1 - w_m)^2 (mu_m - mu_0)^2 + (2 w_m - 1) v_m ]
        sure = float(np.sum(((1.0 - w) ** 2) * ((mu_diag - mu_0) ** 2) + (2.0 * w - 1.0) * v_m))
        if sure < best_sure:
            best_sure = sure
            best_tau2 = float(tau2)

    w = best_tau2 / (best_tau2 + v_m)
    mu_pas = mu_0 + w * (mu_diag - mu_0)
    out: dict[str, Any] = {"mu": mu_pas, "top1": int(np.argmin(mu_pas)), "tau2": best_tau2}
    if do_infer:
        # Approximate post-shrinkage influence covariance
        rect_pas = rect_lab * w[None, :]
        u_pas = u_unlab * w[None, :]
        out.update(
            compute_pairwise_and_winner_inference(
                mu_pas, rect_pas, u_pas, n_boot=n_boot, rng=rng, is_binary_loss=is_binary
            )
        )
    return out


def est_cos_ppi(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    center_p: bool = True,
    use_svd: bool = True,
    include_own_f: bool = True,
    extra_rank: int = 0,
    fixed_rank: int | None = None,
    use_square_2858: bool = False,
    k_folds: int = 5,
    gamma: float = 1e-2,
    do_infer: bool = False,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    """COS-PPI (and its exact ablations: cos_ppi_shared_z, uncentered_svd_reppi, cos_ppi_r0, cos_ppi_gd2858).

    Locked default identity (COS-PPI):
      center_p=True, use_svd=True, include_own_f=True, use_square_2858=False, k_folds=5, gamma=1e-2.
    Core External-Review A2 variant (COS-PPI Shared-Z Only):
      include_own_f=False -> identical shared basis X_i = Z_i across all models, ensuring exact
      linearity beta_a - beta_b = H_gamma(l_a - l_b) and unconditional asymptotic non-negative pairwise ESS.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, M = L_lab.shape
    N = F_un.shape[0]
    scale_ppi = 1.0 / (1.0 + float(n) / float(N))

    # Step 1: Exact orthogonal mean-contrast decomposition P = I_M - (1/M) 1 1^T
    if center_p:
        mu_bar, lam_mean, rect_mean, u_mean = _ppi_1d(
            L_lab.mean(axis=1), F_lab.mean(axis=1), F_un.mean(axis=1)
        )
        Y_lab = L_lab - L_lab.mean(axis=1, keepdims=True)
        F_lab_p = F_lab - F_lab.mean(axis=1, keepdims=True)
        F_un_p = F_un - F_un.mean(axis=1, keepdims=True)
        d_eff = max(1, M - 1)
    else:
        mu_bar = 0.0
        lam_mean = 0.0
        rect_mean = np.zeros(n, dtype=np.float64)
        u_mean = np.zeros(N, dtype=np.float64)
        Y_lab = L_lab
        F_lab_p = F_lab
        F_un_p = F_un
        d_eff = M

    # Center and standardize each column strictly by unlabeled mean/std (G29: zero labeled leakage).
    # Standardizing columns before Gavish-Donoho SVD satisfies the Marchenko-Pastur isotropic bulk
    # assumption and prevents high-variance noisy proxy columns from hijacking top singular vectors.
    f_un_mean = F_un_p.mean(axis=0, keepdims=True)
    F_un_c = F_un_p - f_un_mean
    F_lab_c = F_lab_p - f_un_mean

    f_std = np.sqrt(np.mean(F_un_c * F_un_c, axis=0))
    f_valid = f_std > 1e-10
    F_un_s = np.zeros_like(F_un_c)
    F_lab_s = np.zeros_like(F_lab_c)
    F_un_s[:, f_valid] = F_un_c[:, f_valid] / f_std[None, f_valid]
    F_lab_s[:, f_valid] = F_lab_c[:, f_valid] / f_std[None, f_valid]

    # Step 2: Unsupervised Gavish-Donoho SVD strictly on unlabeled standardized matrix
    if use_svd:
        if fixed_rank is not None:
            r_cap = min(int(fixed_rank), max(0, d_eff))
            _, s, vt = np.linalg.svd(F_un_s, full_matrices=False)
            B_r = vt[:r_cap].T if r_cap > 0 else np.zeros((M, 0), dtype=np.float64)
            r = r_cap
            svd_meta = {
                "r_gd_raw": r_cap,
                "r_selected": r_cap,
                "fixed_rank": True,
                "top_singular_values": [round(float(x), 6) for x in s[: min(10, d_eff)]],
            }
        else:
            r, B_r, s_eff, svd_meta = select_gd_rank(
                F_un_s,
                effective_cols=d_eff,
                n_lab=n,
                use_square_2858=use_square_2858,
                max_rank=5 + extra_rank,
                min_rank=0,
            )
            if extra_rank > 0:
                # For Veto-1B (Uncentered Top-(r+1) SVD RePPI): add +1 rank to account for uncentered global mean
                _, _, vt_all = np.linalg.svd(F_un_s, full_matrices=False)
                r = min(r + extra_rank, min(6, max(1, n // 10) + extra_rank, d_eff))
                B_r = vt_all[:r].T if r > 0 else np.zeros((M, 0), dtype=np.float64)
                svd_meta["r_selected"] = r
    else:
        r = 0
        B_r = np.zeros((M, 0), dtype=np.float64)
        svd_meta = {"r_gd_raw": 0, "r_selected": 0, "use_svd": False}

    Z_un = F_un_s @ B_r if r > 0 else np.zeros((N, 0), dtype=np.float64)
    Z_lab = F_lab_s @ B_r if r > 0 else np.zeros((n, 0), dtype=np.float64)

    # Standardize shared factors Z strictly by unlabeled std.
    # When center_p=True and r > 0 (asymmetry / multi-family factor detected in P F_un),
    # augment the shared basis with the 1D standardized unlabeled global proxy mean F_bar
    # so asymmetric global-difficulty leakage (alpha_m - alpha_bar) * Z_glob into P F_un
    # is cleanly partialed out while keeping the basis 100% shared across all M models (G29-clean).
    if r > 0:
        z_std = np.sqrt(np.mean(Z_un * Z_un, axis=0))
        z_valid = z_std > 1e-10
        Z_un_s = np.zeros_like(Z_un)
        Z_lab_s = np.zeros_like(Z_lab)
        Z_un_s[:, z_valid] = Z_un[:, z_valid] / z_std[None, z_valid]
        Z_lab_s[:, z_valid] = Z_lab[:, z_valid] / z_std[None, z_valid]
        if center_p:
            fb_un = F_un.mean(axis=1, keepdims=True)
            fb_mean = float(fb_un.mean())
            fb_std = float(np.std(fb_un))
            if fb_std > 1e-10:
                fb_un_s = (fb_un - fb_mean) / fb_std
                fb_lab_s = (F_lab.mean(axis=1, keepdims=True) - fb_mean) / fb_std
                Z_un_s = np.hstack([fb_un_s, Z_un_s])
                Z_lab_s = np.hstack([fb_lab_s, Z_lab_s])
    else:
        Z_un_s = Z_un
        Z_lab_s = Z_lab

    r_eff = Z_un_s.shape[1]
    # Step 3: K=5-fold cross-fitted scale-invariant ridge with exact unlabeled covariance denominator
    p_dim = (r_eff + 1) if include_own_f else r_eff

    if p_dim == 0:
        # Pure r=0 with Shared-Z Only -> zero proxy rectification on contrasts (exact labeled-only contrasts)
        rect_core = Y_lab.copy()
        u_core = np.zeros((N, M), dtype=np.float64)
        delta_hat = rect_core.mean(axis=0)
        mu = mu_bar + delta_hat
        out: dict[str, Any] = {
            "mu": mu,
            "top1": int(np.argmin(mu)),
            "svd_meta": svd_meta,
            "lam_mean": lam_mean,
        }
        if do_infer:
            rect_tot = rect_mean[:, None] + rect_core
            u_tot = u_mean[:, None] + u_core
            out.update(
                compute_pairwise_and_winner_inference(
                    mu, rect_tot, u_tot, n_boot=n_boot, rng=rng,
                    is_binary_loss=is_binary, p_dim_fit=0, k_folds=k_folds,
                )
            )
        return out

    folds = _make_kfold_indices(n, k_folds, rng)
    g_lab = np.zeros((n, M), dtype=np.float64)

    if not include_own_f:
        # Pure Shared-Z Only (External Review A2):
        # Single shared inverse (S_zz + gamma I)^{-1} across ALL M models!
        # Guarantees beta_a - beta_b = H_gamma (l_a - l_b) and unconditional asymptotic non-negative pairwise ESS!
        S_zz = (Z_un_s.T @ Z_un_s) / float(N)  # (r_eff, r_eff)
        inv_Szz = np.linalg.inv(S_zz + gamma * np.eye(r_eff, dtype=np.float64))
        theta_avg = np.zeros((r_eff, M), dtype=np.float64)
        for idx_val in folds:
            mask = np.ones(n, dtype=bool)
            mask[idx_val] = False
            n_tr = int(np.sum(mask))
            Y_tr = Y_lab[mask]
            Y_tr_c = Y_tr - Y_tr.mean(axis=0, keepdims=True)
            Z_tr = Z_lab_s[mask]
            Z_tr_c = Z_tr - Z_tr.mean(axis=0, keepdims=True)
            cov_zy = (Z_tr_c.T @ Y_tr_c) / float(max(1, n_tr - 1))  # (r_eff, M)
            theta = scale_ppi * (inv_Szz @ cov_zy)  # (r_eff, M)
            g_lab[idx_val] = Z_lab_s[idx_val] @ theta
            theta_avg += (len(idx_val) / float(n)) * theta
        rect_core = Y_lab - g_lab
        u_core = Z_un_s @ theta_avg
    else:
        inv_sigmas = np.zeros((M, p_dim, p_dim), dtype=np.float64)
        if r_eff > 0:
            S_zz = (Z_un_s.T @ Z_un_s) / float(N)
            S_zf = (Z_un_s.T @ F_un_s) / float(N)
        else:
            S_zz = np.zeros((0, 0), dtype=np.float64)
            S_zf = np.zeros((0, M), dtype=np.float64)

        for m in range(M):
            Sig = np.zeros((p_dim, p_dim), dtype=np.float64)
            if r_eff > 0:
                Sig[:r_eff, :r_eff] = S_zz
                Sig[:r_eff, r_eff] = S_zf[:, m]
                Sig[r_eff, :r_eff] = S_zf[:, m]
            Sig[r_eff, r_eff] = 1.0 if f_valid[m] else 0.0
            inv_sigmas[m] = np.linalg.inv(Sig + gamma * np.eye(p_dim, dtype=np.float64))

        theta_avg = np.zeros((M, p_dim), dtype=np.float64)
        for idx_val in folds:
            mask = np.ones(n, dtype=bool)
            mask[idx_val] = False
            n_tr = int(np.sum(mask))
            Y_tr = Y_lab[mask]
            Y_tr_c = Y_tr - Y_tr.mean(axis=0, keepdims=True)
            F_tr = F_lab_s[mask]
            F_tr_c = F_tr - F_tr.mean(axis=0, keepdims=True)

            cov_fy = np.sum(F_tr_c * Y_tr_c, axis=0) / float(max(1, n_tr - 1))
            if r_eff > 0:
                Z_tr = Z_lab_s[mask]
                Z_tr_c = Z_tr - Z_tr.mean(axis=0, keepdims=True)
                cov_zy = (Z_tr_c.T @ Y_tr_c) / float(max(1, n_tr - 1))
                rhs = np.vstack([cov_zy, cov_fy[None, :]]).T
            else:
                rhs = cov_fy[:, None]

            theta = scale_ppi * np.einsum("mij,mj->mi", inv_sigmas, rhs)
            pred_val = F_lab_s[idx_val] * theta[:, r_eff][None, :]
            if r_eff > 0:
                pred_val = pred_val + Z_lab_s[idx_val] @ theta[:, :r_eff].T
            g_lab[idx_val] = pred_val
            theta_avg += (len(idx_val) / float(n)) * theta

        rect_core = Y_lab - g_lab
        u_core = F_un_s * theta_avg[:, r_eff][None, :]
        if r_eff > 0:
            u_core = u_core + Z_un_s @ theta_avg[:, :r_eff].T

    # Transitive score vector: mu_hat = mu_bar * 1_M + delta_hat
    delta_hat = rect_core.mean(axis=0) + u_core.mean(axis=0)
    mu = mu_bar + delta_hat

    out = {
        "mu": mu,
        "top1": int(np.argmin(mu)),
        "svd_meta": svd_meta,
        "lam_mean": lam_mean,
    }
    if do_infer:
        rect_tot = rect_mean[:, None] + rect_core
        u_tot = u_mean[:, None] + u_core
        out.update(
            compute_pairwise_and_winner_inference(
                mu, rect_tot, u_tot, n_boot=n_boot, rng=rng,
                is_binary_loss=is_binary, p_dim_fit=p_dim, k_folds=k_folds,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Unified Runner & Metrics
# ---------------------------------------------------------------------------
ALL_METHODS = [
    "labeled_only",
    "diag_ppi",
    "shared_ppi",
    "pair_ppi",
    "hodge_pair_ppi",
    "full_reppi",
    "gcv_ridge_reppi",
    "centered_gcv_ridge_reppi",
    "unlab_cov_reppi",
    "collabeval_svd",
    "pas",
    "uncentered_svd_reppi",
    "cos_ppi_r0",
    "cos_ppi_shared_z",
    "cos_ppi",
    "cos_ppi_gd2858",
]


def run_all_methods(
    L_lab: np.ndarray,
    F_lab: np.ndarray,
    F_un: np.ndarray,
    *,
    methods: list[str] | None = None,
    infer_methods: set[str] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    is_binary: bool = False,
    use_official_ppi_py: bool = True,
) -> dict[str, dict[str, Any]]:
    if methods is None:
        methods = ALL_METHODS
    if infer_methods is None:
        infer_methods = set()

    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, Any]] = {}

    if "labeled_only" in methods:
        results["labeled_only"] = est_labeled_only(
            L_lab, F_lab, F_un, do_infer=("labeled_only" in infer_methods),
            n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "diag_ppi" in methods:
        results["diag_ppi"] = est_diag_ppi(
            L_lab, F_lab, F_un, use_official_ppi_py=use_official_ppi_py,
            do_infer=("diag_ppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "shared_ppi" in methods:
        results["shared_ppi"] = est_shared_ppi(
            L_lab, F_lab, F_un, use_official_ppi_py=use_official_ppi_py,
            do_infer=("shared_ppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "pair_ppi" in methods or "hodge_pair_ppi" in methods:
        pair_res, hodge_res = est_pair_and_hodge_ppi(
            L_lab, F_lab, F_un, do_infer=("hodge_pair_ppi" in infer_methods),
            n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
        if "pair_ppi" in methods:
            results["pair_ppi"] = pair_res
        if "hodge_pair_ppi" in methods:
            results["hodge_pair_ppi"] = hodge_res
    if "full_reppi" in methods:
        results["full_reppi"] = est_cross_reppi(
            L_lab, F_lab, F_un, mode="full", center_p=False,
            do_infer=("full_reppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "gcv_ridge_reppi" in methods:
        results["gcv_ridge_reppi"] = est_cross_reppi(
            L_lab, F_lab, F_un, mode="gcv_ridge", center_p=False,
            do_infer=("gcv_ridge_reppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "centered_gcv_ridge_reppi" in methods:
        results["centered_gcv_ridge_reppi"] = est_cross_reppi(
            L_lab, F_lab, F_un, mode="gcv_ridge", center_p=True,
            do_infer=("centered_gcv_ridge_reppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "unlab_cov_reppi" in methods:
        results["unlab_cov_reppi"] = est_cross_reppi(
            L_lab, F_lab, F_un, mode="unlab_cov", center_p=False,
            do_infer=("unlab_cov_reppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "collabeval_svd" in methods:
        results["collabeval_svd"] = est_collabeval_svd(
            L_lab, F_lab, F_un, do_infer=("collabeval_svd" in infer_methods),
            n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "pas" in methods:
        results["pas"] = est_pas(
            L_lab, F_lab, F_un, do_infer=("pas" in infer_methods),
            n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "uncentered_svd_reppi" in methods:
        # Veto-1B: Uncentered Top-(r+1) SVD RePPI (no Step 1 orthogonal projection P)
        results["uncentered_svd_reppi"] = est_cos_ppi(
            L_lab, F_lab, F_un, center_p=False, use_svd=True, include_own_f=True, extra_rank=1,
            do_infer=("uncentered_svd_reppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "cos_ppi_r0" in methods:
        # Veto-1A: r=0 Centered Diag PPI++ (Step 1 P only, own contrast proxy)
        results["cos_ppi_r0"] = est_cos_ppi(
            L_lab, F_lab, F_un, center_p=True, use_svd=False, include_own_f=True,
            do_infer=("cos_ppi_r0" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "cos_ppi_shared_z" in methods:
        # External Review A2: COS-PPI (Shared-Z Only, X_i = Z_i, unconditional >=0 pairwise ESS)
        results["cos_ppi_shared_z"] = est_cos_ppi(
            L_lab, F_lab, F_un, center_p=True, use_svd=True, include_own_f=False, use_square_2858=False,
            do_infer=("cos_ppi_shared_z" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "cos_ppi" in methods:
        results["cos_ppi"] = est_cos_ppi(
            L_lab, F_lab, F_un, center_p=True, use_svd=True, include_own_f=True, use_square_2858=False,
            do_infer=("cos_ppi" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    if "cos_ppi_gd2858" in methods:
        results["cos_ppi_gd2858"] = est_cos_ppi(
            L_lab, F_lab, F_un, center_p=True, use_svd=True, include_own_f=True, use_square_2858=True,
            do_infer=("cos_ppi_gd2858" in infer_methods), n_boot=n_boot, rng=rng, is_binary=is_binary,
        )
    return results


def pairwise_mse_from_est(res: dict[str, Any], mu_true: np.ndarray) -> float:
    """Mean squared error over all unordered pairs (a < b) of (mu_a - mu_b)."""
    M = len(mu_true)
    true_diff = mu_true[:, None] - mu_true[None, :]
    if "delta_mat" in res:
        est_diff = res["delta_mat"]
    else:
        mu_hat = res["mu"]
        est_diff = mu_hat[:, None] - mu_hat[None, :]
    iu, ju = np.triu_indices(M, k=1)
    return float(np.mean((est_diff[iu, ju] - true_diff[iu, ju]) ** 2))


def cross_family_pairwise_mse(
    res: dict[str, Any], mu_true: np.ndarray, family_ids: np.ndarray
) -> float:
    """Mean squared error over cross-family pairs (family_ids[a] != family_ids[b])."""
    M = len(mu_true)
    true_diff = mu_true[:, None] - mu_true[None, :]
    if "delta_mat" in res:
        est_diff = res["delta_mat"]
    else:
        mu_hat = res["mu"]
        est_diff = mu_hat[:, None] - mu_hat[None, :]
    iu, ju = np.triu_indices(M, k=1)
    cross = family_ids[iu] != family_ids[ju]
    if not np.any(cross):
        return pairwise_mse_from_est(res, mu_true)
    return float(np.mean((est_diff[iu[cross], ju[cross]] - true_diff[iu[cross], ju[cross]]) ** 2))
