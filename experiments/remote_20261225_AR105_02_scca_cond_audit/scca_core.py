"""Core SCCA (Spectral & Conditional Calibration Audit) implementation (v2 — post external review).

Incorporates all 4 surgical review patches:
  1. High-D TS Kronecker marginal spectral contrasts (C_chan in R^{CxC}, C_hor in R^{HxH},
     outer products u_c (x) u_h) whenever ts_shape=(C,H) and D/L_fit > 0.25, avoiding
     degenerate unstructured D x D null-space eigenvectors.
  2. Bounded robust negentropy FastICA (log cosh(u) and -exp(-u^2/2)) inside the
     OAS-shrunk top-r subspace r = min(16, D, max(2, L_fit // 10)), preventing single-outlier
     hijacking on heavy-tailed distributions while capturing sub-Gaussian bimodality.
  3. MDS-valid Wild/Rademacher sign-flip conditional independence test for causal multi-step
     time series (using strictly D_fit-centered RBF RFF features + symmetric dispersion
     indicator & psi_1(U), zero causal leakage from past U_{k-1} into future X_k).
  4. Split-anchor (N1, N2) finite-N exact exchangeability for radial contrast and all
     parametric/permutation baselines.

Strict torch.float32 (allow_tf32=False), zero density requirements, zero auxiliary NN training.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import stats


def enforce_strict_fp32() -> None:
    """Enforce G12 strict FP32 precision with TF32 disabled."""
    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def get_device() -> torch.device:
    enforce_strict_fp32()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def randomized_pit_1d(
    y_true_proj: np.ndarray,
    y_sim_proj: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact continuous Uniform(0,1) PIT under H_0 for finite N via randomized tie-breaking."""
    n_sim = y_sim_proj.shape[1]
    less = np.sum(y_sim_proj < y_true_proj[:, None], axis=1)
    eq = np.sum(y_sim_proj == y_true_proj[:, None], axis=1)
    xi = rng.uniform(0.0, 1.0, size=y_true_proj.shape[0])
    u = (less + xi * (eq + 1.0)) / float(n_sim + 1)
    return np.clip(u.astype(np.float64), 1e-12, 1.0 - 1e-12)


def cvm_uniform_test(u: np.ndarray) -> dict[str, float]:
    """Exact 1-sample Cramer-von Mises test against Uniform(0,1)."""
    u_arr = np.asarray(u, dtype=np.float64)
    m = len(u_arr)
    res = stats.cramervonmises(u_arr, "uniform")
    w2 = float(res.statistic)
    pval = float(np.clip(res.pvalue, 1e-16, 1.0))
    z_score = (w2 - (1.0 / 6.0)) / math.sqrt(1.0 / 45.0)
    return {
        "w2": w2,
        "cvm_norm": w2 / max(1, m),
        "pvalue": pval,
        "z_score": float(z_score),
    }


def wild_mds_cvm_test(
    u: np.ndarray,
    block_len: int,
    rng: np.random.Generator,
    n_boot: int = 999,
    n_grid: int = 64,
) -> dict[str, float]:
    """MDS-valid Wild/Rademacher block-multiplier Cramer-von Mises test (G29).

    On non-overlapping multi-step forecasts, I(U_k <= g) - g is an exact zero-mean
    martingale difference sequence (MDS). Grouping into optional blocks of length b
    and multiplying by independent Rademacher signs preserves exact MDS validity
    without ever permuting past U_{k-1} onto future X_k.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    m = len(u_arr)
    b = max(1, min(int(block_len), max(1, m // 4)))

    grid = (np.arange(n_grid, dtype=np.float64) + 0.5) / float(n_grid)
    ind = (u_arr[:, None] <= grid[None, :]).astype(np.float64)
    ecdf = ind.mean(axis=0)
    diff_obs = ecdf - grid
    w2_obs = float(m * np.mean(diff_obs * diff_obs))

    # Centered empirical process on non-overlapping blocks for wild Rademacher multiplier
    centered = ind - ecdf[None, :]
    n_blocks = m // b
    if n_blocks < 4:
        return cvm_uniform_test(u_arr)
    trimmed = centered[: n_blocks * b].reshape(n_blocks, b, n_grid)
    block_sums = trimmed.sum(axis=1)  # (n_blocks, n_grid)
    scale = 1.0 / float(n_blocks * b)

    # Rademacher wild multipliers {-1, +1}
    rad = rng.choice([-1.0, 1.0], size=(n_boot, n_blocks))
    boot_proc = rad @ block_sums  # (n_boot, n_grid)
    w2_boot = scale * np.mean(boot_proc * boot_proc, axis=1)

    pval = float((1 + np.sum(w2_boot >= w2_obs - 1e-12)) / float(n_boot + 1))
    mu_b = float(np.mean(w2_boot))
    sd_b = float(np.std(w2_boot) + 1e-12)
    z_score = (w2_obs - mu_b) / sd_b
    return {
        "w2": w2_obs,
        "cvm_norm": w2_obs / max(1, m),
        "pvalue": pval,
        "z_score": float(z_score),
    }


def oas_shrinkage_cov(z: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form Oracle Approximating Shrinkage (Chen et al. 2010) around (tr/D)I."""
    n, d = z.shape
    s = (z.T @ z) / max(1, n)
    tr_s = float(np.trace(s))
    mu = tr_s / float(d)
    tr_s2 = float(np.sum(s * s))
    num = (1.0 - 2.0 / d) * tr_s2 + tr_s * tr_s
    den = (n + 1.0 - 2.0 / d) * (tr_s2 - (tr_s * tr_s) / d)
    if den <= 1e-12:
        rho = 1.0
    else:
        rho = float(np.clip(num / den, 0.0, 1.0))
    shrunk = (1.0 - rho) * s + rho * mu * np.eye(d, dtype=np.float64)
    return shrunk, rho


def _robust_negentropy_direction(
    z_fit: np.ndarray,
    c_shrunk: np.ndarray,
    rng: np.random.Generator,
    n_restarts_per_g: int = 2,
    n_iters: int = 25,
) -> np.ndarray:
    """Bounded negentropy FastICA in OAS-whitened top-r subspace (r <= min(16, D, L_fit//10)).

    Uses TWO bounded nonlinearities instead of raw u^4 kurtosis:
      - G1(u) = log cosh(u), g1(u) = tanh(u), g1'(u) = 1 - tanh^2(u)  [general non-Gaussian]
      - G2(u) = -exp(-u^2/2), g2(u) = u exp(-u^2/2), g2'(u) = (1-u^2)exp(-u^2/2) [sub-Gaussian bimodal]
    Immune to heavy-tail single-outlier hijacking while cleanly capturing hidden bimodality.
    """
    n_fit, d = z_fit.shape
    if d == 1:
        return np.ones(1, dtype=np.float64)

    r = min(d, 16, max(2, n_fit // 10))
    evals, evecs = np.linalg.eigh(c_shrunk)
    idx = np.argsort(evals)[::-1][:r]
    top_vals = np.maximum(evals[idx], 1e-6)
    top_vecs = evecs[:, idx]  # (D, r)

    z_centered = z_fit - z_fit.mean(axis=0, keepdims=True)
    u_white = (z_centered @ top_vecs) / np.sqrt(top_vals)[None, :]  # (n_fit, r)

    # Exact E[G(Z)] for Z ~ N(0, 1):
    # E[log cosh(Z)] = 0.3745672075, E[-exp(-Z^2)] = -1/sqrt(3) = -0.5773502692
    e_g1_norm = 0.3745672075
    e_g2_norm = -0.5773502692

    best_score = -1.0
    best_w = np.zeros(r, dtype=np.float64)
    best_w[0] = 1.0

    for mode in ("gauss", "logcosh"):
        for _ in range(n_restarts_per_g):
            w = rng.standard_normal(r)
            w /= np.linalg.norm(w) + 1e-12
            for _ in range(n_iters):
                proj = u_white @ w  # (n_fit,)
                if mode == "logcosh":
                    th = np.tanh(proj)
                    g_val = th
                    gp_val = 1.0 - th * th
                else:
                    # Bounded G2(u) = -exp(-u^2): sharp hole detector at u=0 for sub-Gaussian bimodality
                    ex = np.exp(-np.minimum(proj * proj, 50.0))
                    g_val = 2.0 * proj * ex
                    gp_val = (2.0 - 4.0 * proj * proj) * ex
                w_new = (u_white.T @ g_val) / float(n_fit) - float(np.mean(gp_val)) * w
                norm = float(np.linalg.norm(w_new))
                if norm < 1e-10:
                    break
                w = w_new / norm

            proj = u_white @ w
            if mode == "logcosh":
                ap = np.abs(proj)
                g_emp = float(np.mean(ap + np.log1p(np.exp(-2.0 * ap)) - math.log(2.0)))
                neg_score = abs(g_emp - e_g1_norm) / 0.50
            else:
                g_emp = float(np.mean(-np.exp(-np.minimum(proj * proj, 50.0))))
                neg_score = abs(g_emp - e_g2_norm) / 0.3375
            if neg_score > best_score:
                best_score = neg_score
                best_w = w.copy()

    v = top_vecs @ (best_w / np.sqrt(top_vals))
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-12:
        v = np.zeros(d, dtype=np.float64)
        v[0] = 1.0
    else:
        v = v / v_norm
    return v


def _hsic_rbf_linear_perm(
    x_eval: np.ndarray,
    feat_list: list[np.ndarray],
    rng: np.random.Generator,
    n_perm: int = 999,
    device: torch.device | None = None,
) -> list[dict[str, float]]:
    """Exact i.i.d. permutation RBF-HSIC against 1D Legendre features in one FP32 GEMM."""
    x_arr = np.asarray(x_eval, dtype=np.float32)
    m = x_arr.shape[0]
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]

    dev = device if device is not None else torch.device("cpu")
    xt = torch.as_tensor(x_arr, dtype=torch.float32, device=dev)
    sq_norms = torch.sum(xt * xt, dim=1, keepdim=True)
    dists2 = torch.clamp(sq_norms + sq_norms.T - 2.0 * (xt @ xt.T), min=0.0)

    triu_idx = torch.triu_indices(m, m, offset=1, device=dev)
    pos_d2 = dists2[triu_idx[0], triu_idx[1]]
    med = float(torch.median(pos_d2).item()) if pos_d2.numel() > 0 else 1.0
    if not math.isfinite(med) or med <= 1e-8:
        med = 1.0
    kx = torch.exp(-dists2 / (2.0 * med))

    row_mean = kx.mean(dim=1, keepdim=True)
    col_mean = kx.mean(dim=0, keepdim=True)
    tot_mean = kx.mean()
    a_mat = kx - row_mean - col_mean + tot_mean

    perm_idx = np.empty((m, n_perm), dtype=np.int64)
    for j in range(n_perm):
        perm_idx[:, j] = rng.permutation(m)
    perm_idx_t = torch.as_tensor(perm_idx, dtype=torch.long, device=dev)
    inv_m2 = 1.0 / float(m * m)

    results: list[dict[str, float]] = []
    for feat in feat_list:
        f_np = np.asarray(feat, dtype=np.float32)
        f_np = f_np - np.mean(f_np)
        ft = torch.as_tensor(f_np, dtype=torch.float32, device=dev)
        obs = float(torch.dot(ft, a_mat @ ft).item()) * inv_m2

        f_perm = ft[perm_idx_t]  # (m, n_perm)
        af_perm = a_mat @ f_perm
        perm_stats = (torch.sum(f_perm * af_perm, dim=0) * inv_m2).detach().cpu().numpy()

        pval = float((1 + np.sum(perm_stats >= obs - 1e-12)) / float(n_perm + 1))
        mu_p = float(np.mean(perm_stats))
        sd_p = float(np.std(perm_stats) + 1e-12)
        z_score = (obs - mu_p) / sd_p
        results.append({"hsic": obs, "pvalue": pval, "z_score": float(z_score)})
    return results


def _mds_wild_hsic_test(
    x_eval: np.ndarray,
    x_fit: np.ndarray,
    feat_list: list[np.ndarray],
    rng: np.random.Generator,
    n_perm: int = 999,
    n_rff: int = 64,
    block_len: int = 1,
    device: torch.device | None = None,
) -> list[dict[str, float]]:
    """MDS-valid Wild/Rademacher sign-flip conditional test for causal time series.

    Maps X_k through D_fit-calibrated Random Fourier Features phi(X_k) centered strictly
    using D_fit mean mu_phi (so phi_tilde(X_k) is F_{t_k}-predictable with ZERO future
    leakage). Under H_0, for every zero-mean MDS feature g(U_k) (e.g. psi_1(U_k) or
    symmetric dispersion indicator 2*I(|U_k - 0.5| > 0.25) - 1), the martingale vector
    M = (1/sqrt(m)) sum_k phi_tilde(X_k) g(U_k) has wild-bootstrap null
    M* = (1/sqrt(m)) sum_k eps_k phi_tilde(X_k) g(U_k) with block Rademacher signs eps_k.
    Zero causal leakage from past U_{k-1} -> future X_k!
    """
    xf = np.asarray(x_fit, dtype=np.float64)
    xe = np.asarray(x_eval, dtype=np.float64)
    if xf.ndim == 1:
        xf = xf[:, None]
    if xe.ndim == 1:
        xe = xe[:, None]
    m, d_x = xe.shape

    # Median bandwidth strictly from D_fit
    sub_f = xf[: min(len(xf), 256)]
    sq = np.sum(sub_f * sub_f, axis=1, keepdims=True)
    d2 = np.maximum(0.0, sq + sq.T - 2.0 * (sub_f @ sub_f.T))
    tri = d2[np.triu_indices(len(sub_f), k=1)]
    med = float(np.median(tri)) if len(tri) > 0 else 1.0
    if not math.isfinite(med) or med <= 1e-8:
        med = 1.0
    sigma = math.sqrt(med)

    # Fixed D_fit RFF map phi(x) = sqrt(2/P) cos(x W / sigma + b), centered on D_fit!
    w_rff = rng.standard_normal((d_x, n_rff)) / max(sigma, 1e-6)
    b_rff = rng.uniform(0.0, 2.0 * math.pi, size=(1, n_rff))
    scale = math.sqrt(2.0 / float(n_rff))
    phi_fit = scale * np.cos(xf @ w_rff + b_rff)
    mu_phi = phi_fit.mean(axis=0, keepdims=True)
    phi_ev = (scale * np.cos(xe @ w_rff + b_rff) - mu_phi).astype(np.float32)  # (m, P)

    dev = device if device is not None else torch.device("cpu")
    phi_t = torch.as_tensor(phi_ev, dtype=torch.float32, device=dev)  # (m, P)

    # Block Rademacher signs (b=1 for exact MDS on non-overlapping horizons; b>1 for extra safety)
    blk = max(1, min(int(block_len), max(1, m // 4)))
    n_blk = int(math.ceil(m / float(blk)))
    blk_signs = rng.choice([-1.0, 1.0], size=(n_blk, n_perm)).astype(np.float32)
    rad = np.repeat(blk_signs, blk, axis=0)[:m, :]  # (m, n_perm)
    rad_t = torch.as_tensor(rad, dtype=torch.float32, device=dev)

    results: list[dict[str, float]] = []
    inv_m = 1.0 / float(m)
    for feat in feat_list:
        # DO NOT subtract sample mean of feat (feat is analytically zero-mean MDS under H_0!)
        ft = torch.as_tensor(np.asarray(feat, dtype=np.float32), dtype=torch.float32, device=dev)  # (m,)
        wf = phi_t * ft[:, None]  # (m, P)
        m_obs = wf.sum(dim=0)  # (P,)
        obs = float(torch.dot(m_obs, m_obs).item()) * inv_m

        # Wild sign-flipped martingales: (n_perm, P) = rad_t.T @ wf
        m_boot = rad_t.T @ wf  # (n_perm, P)
        boot_stats = (torch.sum(m_boot * m_boot, dim=1) * inv_m).detach().cpu().numpy()

        pval = float((1 + np.sum(boot_stats >= obs - 1e-12)) / float(n_perm + 1))
        mu_p = float(np.mean(boot_stats))
        sd_p = float(np.std(boot_stats) + 1e-12)
        z_score = (obs - mu_p) / sd_p
        results.append({"hsic": obs, "pvalue": pval, "z_score": float(z_score)})
    return results


def make_two_folds(
    n_total: int,
    rng: np.random.Generator,
    time_series: bool = False,
    gap: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """G29-compliant 2-fold split: random for i.i.d., contiguous blocks + gap >= H for TS."""
    if not time_series:
        perm = rng.permutation(n_total)
        mid = n_total // 2
        return perm[:mid], perm[mid:]

    half = (n_total - gap) // 2
    if half < 10:
        half = n_total // 2
        gap = 0
    f0 = np.arange(0, half, dtype=np.int64)
    f1 = np.arange(half + gap, min(n_total, 2 * half + gap), dtype=np.int64)
    return f0, f1


def fit_scca_contrasts(
    y_true_fit: np.ndarray,
    y_sim_fit: np.ndarray,
    rng: np.random.Generator,
    ridge_lambda: float = 1e-2,
    k_eig: int = 2,
    use_oas: bool = True,
    ts_shape: tuple[int, int] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fit pooled ridge-whitening & SCCA contrast directions strictly on D_fit."""
    l_fit, n_sim, d = y_sim_fit.shape
    mu_q = y_sim_fit.mean(axis=1)  # (L_fit, D)
    diff_sim = y_sim_fit - mu_q[:, None, :]

    coord_std = np.std(diff_sim.reshape(-1, d), axis=0)
    coord_std = np.where(coord_std < 1e-6, 1.0, coord_std)

    diff_std = diff_sim / coord_std[None, None, :]
    flat = diff_std.reshape(-1, d)
    if device is not None and device.type == "cuda" and d >= 16:
        ft = torch.as_tensor(flat, dtype=torch.float32, device=device)
        sq_t = (ft.T @ ft) / float(max(1, l_fit * (n_sim - 1)))
        sigma_q = sq_t.detach().cpu().numpy().astype(np.float64)
    else:
        sigma_q = (flat.T @ flat) / float(max(1, l_fit * (n_sim - 1)))
    sigma_q = 0.5 * (sigma_q + sigma_q.T) + ridge_lambda * np.eye(d, dtype=np.float64)

    evals_q, evecs_q = np.linalg.eigh(sigma_q)
    evals_q = np.maximum(evals_q, 1e-6)
    w_q = (evecs_q * (1.0 / np.sqrt(evals_q))[None, :]) @ evecs_q.T

    res_std = (y_true_fit - mu_q) / coord_std[None, :]
    z_fit = res_std @ w_q.T  # (L_fit, D)

    # Channel 1: Mean bias direction
    mean_z = z_fit.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_z))
    if mean_norm < 1e-12:
        v_bias = np.zeros(d, dtype=np.float64)
        v_bias[0] = 1.0
    else:
        v_bias = mean_z / mean_norm

    # Channel 2: Spectral contrasts (adaptive to D / L_fit ratio!)
    if use_oas:
        c_z, oas_rho = oas_shrinkage_cov(z_fit)
    else:
        c_z = (z_fit.T @ z_fit) / float(max(1, l_fit))
        c_z = 0.5 * (c_z + c_z.T) + 1e-4 * np.eye(d, dtype=np.float64)
        oas_rho = 0.0

    ratio = float(d) / float(max(1, l_fit))
    spec_mode = "full_eig"
    spec_pairs: list[tuple[str, np.ndarray]] = []

    if ts_shape is not None and ratio > 0.25 and ts_shape[0] * ts_shape[1] == d:
        # Patch 1: Kronecker marginal spectral contrasts on Z_i in R^{C x H}
        spec_mode = "kronecker_marginal"
        c_dim, h_dim = ts_shape
        z_ts = z_fit.reshape(l_fit, c_dim, h_dim)
        # C_chan = (1 / (L_fit * H)) sum_i Z_i Z_i^T  (C x C)
        c_chan = np.einsum("lch,ldh->cd", z_ts, z_ts) / float(max(1, l_fit * h_dim))
        c_chan = 0.5 * (c_chan + c_chan.T)
        # C_hor = (1 / (L_fit * C)) sum_i Z_i^T Z_i  (H x H)
        c_hor = np.einsum("lch,lck->hk", z_ts, z_ts) / float(max(1, l_fit * c_dim))
        c_hor = 0.5 * (c_hor + c_hor.T)

        _, ec_c = np.linalg.eigh(c_chan)
        _, ec_h = np.linalg.eigh(c_hor)
        uc_max, uc_min = ec_c[:, -1], ec_c[:, 0]
        uh_max, uh_min = ec_h[:, -1], ec_h[:, 0]
        one_c = np.ones(c_dim, dtype=np.float64) / math.sqrt(float(c_dim))
        one_h = np.ones(h_dim, dtype=np.float64) / math.sqrt(float(h_dim))

        # 4 Kronecker outer-product contrasts (zero unstructured null-space noise!)
        spec_pairs.append(("spec_top1", np.outer(uc_max, uh_max).reshape(d)))
        spec_pairs.append(("spec_top2", np.outer(uc_max, one_h).reshape(d)))
        spec_pairs.append(("spec_bot1", np.outer(uc_min, uh_min).reshape(d)))
        spec_pairs.append(("spec_bot2", np.outer(one_c, uh_max).reshape(d)))
    else:
        evals_c, evecs_c = np.linalg.eigh(c_z)
        k_use = min(k_eig, d)
        for j in range(k_use):
            spec_pairs.append((f"spec_top{j + 1}", evecs_c[:, d - 1 - j]))
        if ratio <= 0.25 or d <= 4:
            for j in range(k_use):
                spec_pairs.append((f"spec_bot{j + 1}", evecs_c[:, j]))
        else:
            # Unstructured high-D (D/L_fit > 0.25): restrict bottom search to well-conditioned
            # top-r subspace of Sigma_q (r <= 0.25 * L_fit) instead of D x D null space!
            spec_mode = "subspace_bottom"
            r_sub = min(d, max(4, int(0.25 * l_fit)))
            q_sub = evecs_q[:, d - r_sub :]
            c_sub = q_sub.T @ c_z @ q_sub
            _, e_sub = np.linalg.eigh(c_sub)
            for j in range(min(k_use, r_sub)):
                spec_pairs.append((f"spec_bot{j + 1}", q_sub @ e_sub[:, j]))

    # Channel 3: Bounded robust negentropy contrast (log cosh + -exp(-u^2/2))
    v_kurt = _robust_negentropy_direction(z_fit, c_z, rng=rng, n_restarts_per_g=6, n_iters=30)

    def _to_raw(v: np.ndarray) -> np.ndarray:
        a = (w_q @ v) / coord_std
        nrm = float(np.linalg.norm(a))
        return a / (nrm + 1e-12)

    linear_axes: list[tuple[str, str, np.ndarray]] = [
        ("bias", "bias", _to_raw(v_bias)),
    ]
    for nm, vec in spec_pairs:
        linear_axes.append((nm, "spec", _to_raw(vec)))
    linear_axes.append(("kurt", "kurt", _to_raw(v_kurt)))

    # Optional Channel 4b: lag-1 temporal difference contrast on ordered multivariate TS
    if ts_shape is not None:
        c_dim, h_dim = ts_shape
        if c_dim * h_dim == d and h_dim >= 2:
            z_ts = z_fit.reshape(l_fit, c_dim, h_dim)
            dz = z_ts[:, :, 1:] - z_ts[:, :, :-1]
            # Channel-marginal lag-1 energy direction (low-D C x C, zero high-D overfitting!)
            c_dz = np.einsum("lch,ldh->cd", dz, dz) / float(max(1, l_fit * (h_dim - 1)))
            _, ec_dz = np.linalg.eigh(0.5 * (c_dz + c_dz.T))
            u_c_dz = ec_dz[:, -1]
            # Alternating diff weights along horizon weighted by u_c_dz
            h_diff_w = np.zeros(h_dim, dtype=np.float64)
            h_diff_w[1:] += 1.0
            h_diff_w[:-1] -= 1.0
            v_lag = np.outer(u_c_dz, h_diff_w).reshape(d)
            v_lag /= np.linalg.norm(v_lag) + 1e-12
            linear_axes.append(("ts_lag1", "radial", _to_raw(v_lag)))

    return {
        "coord_std": coord_std,
        "w_q": w_q,
        "linear_axes": linear_axes,
        "oas_rho": oas_rho,
        "spec_mode": spec_mode,
    }


def eval_scca_fold(
    x_eval: np.ndarray | None,
    x_fit: np.ndarray | None,
    y_true_eval: np.ndarray,
    y_sim_eval: np.ndarray,
    fitted: dict[str, Any],
    rng: np.random.Generator,
    n_perm: int = 999,
    time_series: bool = False,
    ts_block_len: int = 1,
    include_x_cond: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate fitted SCCA contrasts on the strictly held-out evaluation fold."""
    coord_std = fitted["coord_std"]
    w_q = fitted["w_q"]
    linear_axes = fitted["linear_axes"]

    channels: dict[str, dict[str, Any]] = {}
    pits: dict[str, np.ndarray] = {}

    def _run_cvm(u: np.ndarray) -> dict[str, float]:
        if time_series and ts_block_len >= 1:
            return wild_mds_cvm_test(u, block_len=ts_block_len, rng=rng, n_boot=n_perm)
        return cvm_uniform_test(u)

    for name, group, a_vec in linear_axes:
        yt_p = y_true_eval @ a_vec
        ys_p = y_sim_eval @ a_vec
        u = randomized_pit_1d(yt_p, ys_p, rng)
        pits[name] = u
        res = _run_cvm(u)
        res["group"] = group
        channels[name] = res

    # Channel 4: Split-anchor (N1, N2) q-Whitened Radial PIT (exact finite-N exchangeability)
    l_ev, n_sim, d = y_sim_eval.shape
    n_anchor = max(2, n_sim // 3)
    inv_std = (1.0 / coord_std).astype(np.float64)
    a_white = w_q * inv_std[None, :]
    if device is not None and device.type == "cuda" and d >= 16:
        aw_t = torch.as_tensor(a_white.T, dtype=torch.float32, device=device)
        yt_wt = torch.as_tensor(y_true_eval, dtype=torch.float32, device=device) @ aw_t
        ys_wt = (
            torch.as_tensor(y_sim_eval.reshape(-1, d), dtype=torch.float32, device=device) @ aw_t
        ).reshape(l_ev, n_sim, d)
        anc_t = ys_wt[:, :n_anchor, :].mean(dim=1)
        d_true = torch.linalg.norm(yt_wt - anc_t, dim=1).detach().cpu().numpy().astype(np.float64)
        d_sim = (
            torch.linalg.norm(ys_wt[:, n_anchor:, :] - anc_t[:, None, :], dim=2)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    else:
        yt_w = y_true_eval @ a_white.T
        ys_w = (y_sim_eval.reshape(-1, d) @ a_white.T).reshape(l_ev, n_sim, d)
        anchor_mu = ys_w[:, :n_anchor, :].mean(axis=1)
        d_true = np.linalg.norm(yt_w - anchor_mu, axis=1)
        d_sim = np.linalg.norm(ys_w[:, n_anchor:, :] - anchor_mu[:, None, :], axis=2)
    u_rad = randomized_pit_1d(d_true, d_sim, rng)
    pits["radial"] = u_rad
    rad_res = _run_cvm(u_rad)
    rad_res["group"] = "radial"
    channels["radial"] = rad_res

    # Channel 5: Classifier-free orthogonal Legendre-HSIC (i.i.d.) or MDS Wild-Rademacher (TS)
    if include_x_cond and x_eval is not None:
        u_spec1 = pits["spec_top1"]
        psi1_spec = math.sqrt(12.0) * (u_spec1 - 0.5)
        psi1_rad = math.sqrt(12.0) * (u_rad - 0.5)
        if time_series and x_fit is not None:
            # Exact symmetric MDS dispersion feature: +1 in tails, -1 in center (exact mean 0, symmetric!)
            psi2_sym = np.where(np.abs(u_spec1 - 0.5) > 0.25, 1.0, -1.0)
            hsic_res = _mds_wild_hsic_test(
                x_eval,
                x_fit,
                [psi1_spec, psi2_sym, psi1_rad],
                rng=rng,
                n_perm=n_perm,
                block_len=ts_block_len,
                device=device,
            )
        else:
            psi2_spec = math.sqrt(5.0) * (6.0 * u_spec1 * (u_spec1 - 1.0) + 1.0)
            hsic_res = _hsic_rbf_linear_perm(
                x_eval,
                [psi1_spec, psi2_spec, psi1_rad],
                rng=rng,
                n_perm=n_perm,
                device=device,
            )
        for nm, hr in zip(("xcond_psi1_spec", "xcond_psi2_spec", "xcond_psi1_rad"), hsic_res):
            hr["group"] = "x_cond"
            channels[nm] = hr

    pvals = [float(ch["pvalue"]) for ch in channels.values()]
    m_tests = len(pvals)
    fold_p_bonf = float(min(1.0, m_tests * min(pvals)))
    kappa = 0.4
    e_vals = [kappa * (max(p, 1e-12) ** (kappa - 1.0)) for p in pvals]
    fold_e = float(np.mean(e_vals))

    axis_z: dict[str, float] = {}
    for ch in channels.values():
        g = str(ch["group"])
        z = float(ch["z_score"])
        if g not in axis_z or z > axis_z[g]:
            axis_z[g] = z

    return {
        "channels": channels,
        "pits": pits,
        "fold_p_bonf": fold_p_bonf,
        "fold_e": fold_e,
        "axis_z": axis_z,
        "max_z": float(max(axis_z.values())),
        "n_tests": m_tests,
    }


def run_scca(
    x: np.ndarray | None,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    seed: int = 0,
    ridge_lambda: float = 1e-2,
    k_eig: int = 2,
    use_oas: bool = True,
    n_perm: int = 999,
    time_series: bool = False,
    gap: int = 0,
    ts_block_len: int = 1,
    ts_shape: tuple[int, int] | None = None,
    include_x_cond: bool = True,
    return_naive_pooled: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run complete 2-fold cross-fitted SCCA audit."""
    rng = np.random.default_rng(seed)
    y_true_f = np.asarray(y_true, dtype=np.float64)
    y_sim_f = np.asarray(y_sim, dtype=np.float64)
    x_f = None if x is None else np.asarray(x, dtype=np.float64)
    n_total = y_true_f.shape[0]

    idx0, idx1 = make_two_folds(n_total, rng, time_series=time_series, gap=gap)

    def _std_x_pair(fit_idx: np.ndarray, eval_idx: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        if x_f is None:
            return None, None
        mu_x = x_f[fit_idx].mean(axis=0, keepdims=True)
        sd_x = x_f[fit_idx].std(axis=0, keepdims=True)
        sd_x = np.where(sd_x < 1e-6, 1.0, sd_x)
        return (x_f[fit_idx] - mu_x) / sd_x, (x_f[eval_idx] - mu_x) / sd_x

    xf0, xe1 = _std_x_pair(idx0, idx1)
    fit0 = fit_scca_contrasts(
        y_true_f[idx0],
        y_sim_f[idx0],
        rng=rng,
        ridge_lambda=ridge_lambda,
        k_eig=k_eig,
        use_oas=use_oas,
        ts_shape=ts_shape,
        device=device,
    )
    eval1 = eval_scca_fold(
        xe1,
        xf0,
        y_true_f[idx1],
        y_sim_f[idx1],
        fit0,
        rng=rng,
        n_perm=n_perm,
        time_series=time_series,
        ts_block_len=ts_block_len,
        include_x_cond=include_x_cond,
        device=device,
    )

    xf1, xe0 = _std_x_pair(idx1, idx0)
    fit1 = fit_scca_contrasts(
        y_true_f[idx1],
        y_sim_f[idx1],
        rng=rng,
        ridge_lambda=ridge_lambda,
        k_eig=k_eig,
        use_oas=use_oas,
        ts_shape=ts_shape,
        device=device,
    )
    eval0 = eval_scca_fold(
        xe0,
        xf1,
        y_true_f[idx0],
        y_sim_f[idx0],
        fit1,
        rng=rng,
        n_perm=n_perm,
        time_series=time_series,
        ts_block_len=ts_block_len,
        include_x_cond=include_x_cond,
        device=device,
    )

    p_bonf = float(min(1.0, 2.0 * min(eval0["fold_p_bonf"], eval1["fold_p_bonf"])))
    e_avg = 0.5 * (eval0["fold_e"] + eval1["fold_e"])
    p_evalue = float(min(1.0, 1.0 / max(e_avg, 1e-12)))

    all_groups = sorted(set(eval0["axis_z"].keys()) | set(eval1["axis_z"].keys()))
    axis_scores = {
        g: 0.5 * (eval0["axis_z"].get(g, 0.0) + eval1["axis_z"].get(g, 0.0))
        for g in all_groups
    }
    score = 0.5 * (eval0["max_z"] + eval1["max_z"])

    axis_pvals: dict[str, float] = {}
    for g in all_groups:
        p0_g = [ch["pvalue"] for ch in eval0["channels"].values() if ch["group"] == g]
        p1_g = [ch["pvalue"] for ch in eval1["channels"].values() if ch["group"] == g]
        pf0 = min(1.0, len(p0_g) * min(p0_g)) if p0_g else 1.0
        pf1 = min(1.0, len(p1_g) * min(p1_g)) if p1_g else 1.0
        axis_pvals[g] = float(min(1.0, 2.0 * min(pf0, pf1)))

    # Dominant fault axis for 4-axis (+ x_cond) attribution accuracy
    top_axis = max(axis_scores.items(), key=lambda kv: kv[1])[0]

    out: dict[str, Any] = {
        "pvalue": p_bonf,
        "pvalue_bonf": p_bonf,
        "pvalue_evalue": p_evalue,
        "e_avg": float(e_avg),
        "score": float(score),
        "axis_scores": axis_scores,
        "axis_pvals": axis_pvals,
        "top_axis": top_axis,
        "spec_mode": fit0["spec_mode"],
        "oas_rho_mean": 0.5 * (fit0["oas_rho"] + fit1["oas_rho"]),
    }

    if return_naive_pooled:
        pooled_pvals = []
        for name in eval0["pits"].keys():
            if name in eval1["pits"]:
                u_pool = np.concatenate([eval0["pits"][name], eval1["pits"][name]])
                pooled_pvals.append(cvm_uniform_test(u_pool)["pvalue"])
        out["naive_pooled_pvalue"] = float(min(1.0, len(pooled_pvals) * min(pooled_pvals)))
        out["single_split_pvalue"] = float(eval1["fold_p_bonf"])

    return out


def run_stdres_hotelling_sphericity(
    y_true: np.ndarray,
    y_sim: np.ndarray,
    ridge_lambda: float = 1e-2,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Asymptotic 1-line parametric baseline: Hotelling T^2 + Ledoit-Wolf (2002) identity test."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_s = np.asarray(y_sim, dtype=np.float64)
    l_num, n_sim, d = y_s.shape
    mu_q = y_s.mean(axis=1)
    diff = y_s - mu_q[:, None, :]
    coord_std = np.std(diff.reshape(-1, d), axis=0)
    coord_std = np.where(coord_std < 1e-6, 1.0, coord_std)
    flat = (diff / coord_std[None, None, :]).reshape(-1, d)
    if device is not None and device.type == "cuda" and d >= 16:
        ft = torch.as_tensor(flat, dtype=torch.float32, device=device)
        sig_q = ((ft.T @ ft) / float(max(1, l_num * (n_sim - 1)))).detach().cpu().numpy().astype(np.float64)
    else:
        sig_q = (flat.T @ flat) / float(max(1, l_num * (n_sim - 1)))
    sig_q = 0.5 * (sig_q + sig_q.T) + ridge_lambda * np.eye(d, dtype=np.float64)
    ev, ec = np.linalg.eigh(sig_q)
    w_q = (ec * (1.0 / np.sqrt(np.maximum(ev, 1e-6)))[None, :]) @ ec.T
    z = ((y_t - mu_q) / coord_std[None, :]) @ w_q.T

    z_bar = z.mean(axis=0)
    t2 = float(l_num * np.dot(z_bar, z_bar))
    p_mean = float(stats.chi2.sf(t2, df=d))

    s_mat = (z.T @ z) / float(l_num)
    tr_s = float(np.trace(s_mat))
    tr_s2 = float(np.sum(s_mat * s_mat))
    tr_smI2 = tr_s2 - 2.0 * tr_s + float(d)
    t_lw = 0.5 * float(l_num) * (tr_smI2 - (tr_s * tr_s) / float(l_num) + (d * d) / float(l_num))
    df_id = d * (d + 1) // 2
    p_cov = float(stats.chi2.sf(max(0.0, t_lw), df=df_id))

    p_comb = float(min(1.0, 2.0 * min(p_mean, p_cov)))
    score = float(-math.log10(max(p_comb, 1e-16)))
    return {
        "pvalue": p_comb,
        "p_mean": p_mean,
        "p_cov": p_cov,
        "score": score,
    }
