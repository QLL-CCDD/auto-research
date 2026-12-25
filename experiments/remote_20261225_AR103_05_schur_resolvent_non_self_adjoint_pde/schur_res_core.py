"""Core JAX FP32 + FP64-outer Schur-Res solver & steelman baselines (AR103-05).

Incorporates ALL External Review #42 P0/P1 surgical upgrades:
  - P0-1: Replace nonexistent `scipy.linalg.ordschur` with `scipy.linalg.lapack.dtrsen`
          for strictly descending Real-Schur ordering without splitting 2x2 blocks;
          Multi-Shift Complex Resolvent Bank (J=2..3, pure real arithmetic, zero complex AD)
          with wide-basis FP64 thin-SVD compression back to Top-m + Schur block locking.
  - P0-2: Complete outer linear-head warm-start INCLUDING exact bias compensation
          b_head <- (b_head - mu_t) W_t (sI - S_t)^{-1} + (1/s) c_t^T (sI - S_t)^{-1}
          (generalized to complex shifts s_r + i omega_j as well!), zeroing nu_hot != pi
          initial residual; plus Grassmann subspace angle evaluation.
  - P0-4: Conjugate-pair-closed Hungarian complex eigenvalue matching (k_eff in {k, k+1}).
  - P1-5: Steelman baselines: `No-OrdSchur` (single-shift SVD/QR + single final Schur),
          `RFF-Generator-EDMD` (random Fourier features generator EDMD),
          `Veto-1E-Forward` (adjoint-free forward multi-eigenpair PINN), and
          H=4 multi-harmonic periodic embedding [cos(kx), sin(kx)]_{k=1..4} for Pe-AdvDiff.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import jax

jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import numpy as np
import optax
import scipy.linalg as sla
from scipy.linalg import lapack as slalapack
from scipy.optimize import linear_sum_assignment

from pde_benchmarks import PDEBenchmark


# ---------------------------------------------------------------------------
# Shared MLP Backbone (Strictly Identical Across All Neural Arms; H=4 for T^d)
# ---------------------------------------------------------------------------

def compute_input_whitener(x_np: np.ndarray, reg: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    """Compute empirical ZCA whitening (mean, W_zca) on collocation samples (zero test leakage).

    Shared identically by ALL neural arms on non-periodic benchmarks so rotated
    anisotropic collocation measures (e.g. cond(C_inf) ~ 1e3..1e4) enter every MLP
    at O(1) isotropic scale.
    """
    X = np.asarray(x_np, dtype=np.float64)
    mu = np.mean(X, axis=0)
    Xc = X - mu[None, :]
    cov = (Xc.T @ Xc) / float(X.shape[0]) + reg * np.eye(X.shape[1])
    evals, evecs = sla.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, reg))
    W_zca = (evecs * inv_sqrt[None, :]) @ evecs.T
    return mu.astype(np.float32), W_zca.astype(np.float32)


def init_mlp(
    key: jax.Array,
    dim_in: int,
    dim_out: int,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    periodic: bool = False,
    n_harmonics: int = 4,
    in_mean: Optional[np.ndarray] = None,
    in_W: Optional[np.ndarray] = None,
) -> Dict:
    """Initialize smooth SiLU MLP with explicit linear output head (W_out, b_out)."""
    eff_in = (2 * n_harmonics * dim_in) if periodic else dim_in
    keys = jax.random.split(key, len(hidden_dims) + 2)
    layers = []
    d_prev = eff_in
    for i, d_h in enumerate(hidden_dims):
        scale = math.sqrt(2.0 / (d_prev + d_h))
        W = jax.random.normal(keys[i], (d_prev, d_h), dtype=jnp.float32) * jnp.float32(scale)
        b = jnp.zeros((d_h,), dtype=jnp.float32)
        layers.append({"W": W, "b": b})
        d_prev = d_h

    scale_out = math.sqrt(1.0 / d_prev)
    W_out = jax.random.normal(keys[-2], (d_prev, dim_out), dtype=jnp.float32) * jnp.float32(scale_out)
    b_out = jnp.zeros((dim_out,), dtype=jnp.float32)
    if in_mean is None or in_W is None or periodic:
        x_mean = jnp.zeros((dim_in,), dtype=jnp.float32)
        x_W = jnp.eye(dim_in, dtype=jnp.float32)
    else:
        x_mean = jnp.array(in_mean, dtype=jnp.float32)
        x_W = jnp.array(in_W, dtype=jnp.float32)
    return {
        "layers": layers,
        "W_out": W_out,
        "b_out": b_out,
        "x_mean": x_mean,
        "x_W": x_W,
    }


def _embed_input(
    x: jax.Array,
    periodic: bool = False,
    n_harmonics: int = 4,
    x_mean: Optional[jax.Array] = None,
    x_W: Optional[jax.Array] = None,
) -> jax.Array:
    if not periodic:
        if x_mean is not None and x_W is not None:
            return (x - x_mean) @ x_W
        return x
    # Multi-harmonic periodic embedding [cos(kx), sin(kx)]_{k=1..H} (P1-5)
    feats = []
    for k in range(1, n_harmonics + 1):
        kx = jnp.float32(k) * x
        feats.append(jnp.cos(kx))
        feats.append(jnp.sin(kx))
    return jnp.concatenate(feats, axis=-1)


def apply_mlp_single(
    params: Dict, x: jax.Array, periodic: bool = False, n_harmonics: int = 4
) -> jax.Array:
    xm = params.get("x_mean")
    xw = params.get("x_W")
    if xm is not None:
        xm = jax.lax.stop_gradient(xm)
        xw = jax.lax.stop_gradient(xw)
    h = _embed_input(
        x,
        periodic=periodic,
        n_harmonics=n_harmonics,
        x_mean=xm,
        x_W=xw,
    )
    for layer in params["layers"]:
        h = jax.nn.silu(h @ layer["W"] + layer["b"])
    return h @ params["W_out"] + params["b_out"]


def apply_mlp_batch(
    params: Dict, x_batch: jax.Array, periodic: bool = False, n_harmonics: int = 4
) -> jax.Array:
    return jax.vmap(lambda x: apply_mlp_single(params, x, periodic=periodic, n_harmonics=n_harmonics))(x_batch)


# ---------------------------------------------------------------------------
# FP64 Ordered Real-Schur via LAPACK `dtrsen` (Fixes P0-1 ordschur API bug)
# ---------------------------------------------------------------------------

def _parse_real_schur_blocks(S_mat: np.ndarray) -> List[Tuple[int, int, float]]:
    """Return list of (start_idx, block_size in {1,2}, real_part) along diagonal of S."""
    m = S_mat.shape[0]
    blocks = []
    i = 0
    while i < m:
        if i + 1 < m and abs(S_mat[i + 1, i]) > 1e-12:
            ev = sla.eigvals(S_mat[i : i + 2, i : i + 2])
            blocks.append((i, 2, float(np.mean(np.real(ev)))))
            i += 2
        else:
            blocks.append((i, 1, float(S_mat[i, i])))
            i += 1
    return blocks


def ordered_real_schur_desc(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Real-Schur T = U S U^T strictly sorted by descending Re(lambda).

    Uses `scipy.linalg.schur(..., output='real')` + `scipy.linalg.lapack.dtrsen`
    (no nonexistent `ordschur` call!), never splitting 2x2 complex-conjugate blocks.
    """
    T64 = np.asfortranarray(T, dtype=np.float64)
    m = T64.shape[0]
    S, U = sla.schur(T64, output="real")
    S = np.asfortranarray(S, dtype=np.float64)
    U = np.asfortranarray(U, dtype=np.float64)

    n_blocks = len(_parse_real_schur_blocks(S))
    # Ascending-to-top insertion via LAPACK dtrsen:
    # Moving the smallest unmoved block to pos 0 at step k pushes previously moved
    # (even smaller) blocks right -> strictly DESCENDING Re(lambda) after all steps!
    for k in range(n_blocks):
        cur_blocks = _parse_real_schur_blocks(S)
        unmoved = cur_blocks[k:]
        if not unmoved:
            break
        target = min(unmoved, key=lambda b: b[2])
        start, sz, _ = target
        if start == 0:
            continue
        select = np.zeros(m, dtype=np.int32)
        select[start : start + sz] = 1
        S_new, U_new, wr, wi, m_sel, s_cond, sep, info = slalapack.dtrsen(
            select, S, U, lwork=max(16, 4 * m * m), liwork=max(16, 4 * m * m)
        )
        if info != 0:
            raise RuntimeError(f"LAPACK dtrsen failed with info={info}")
        S = np.asfortranarray(S_new, dtype=np.float64)
        U = np.asfortranarray(U_new, dtype=np.float64)

    # Extract eigenvalues in exact Schur diagonal order
    eigs = []
    i = 0
    while i < m:
        if i + 1 < m and abs(S[i + 1, i]) > 1e-12:
            ev = sla.eigvals(S[i : i + 2, i : i + 2])
            if np.imag(ev[0]) < np.imag(ev[1]):
                ev = ev[::-1]
            eigs.extend(ev.tolist())
            i += 2
        else:
            eigs.append(complex(S[i, i], 0.0))
            i += 1
    return np.asarray(S, dtype=np.float64), np.asarray(U, dtype=np.float64), np.array(eigs, dtype=np.complex128)


def fp64_orth_and_schur_compress(
    Z_np: np.ndarray,
    LZ_np: np.ndarray,
    keep_m: Optional[int] = None,
    rank_floor: float = 2e-3,
    tol_lock: float = 2e-3,
) -> Dict:
    """Full-batch FP64 centering + thin-SVD + ordered Real-Schur + Top-m compression & locking.

    Uses relative singular value threshold `rank_floor` (default 2e-3 for FP32 neural
    bases) so redundant multi-shift channels never amplify FP32 roundoff nullspace
    into spurious near-zero Ritz values.
    """
    Z64 = np.asarray(Z_np, dtype=np.float64)
    LZ64 = np.asarray(LZ_np, dtype=np.float64)
    N, M_wide = Z64.shape

    mu = np.mean(Z64, axis=0)
    Z_c = Z64 - mu[None, :]

    # Thin SVD on (N, M_wide): O(N M_wide^2)
    U_z, s, Vt = sla.svd(Z_c / math.sqrt(N), full_matrices=False)
    s_max = max(float(s[0]), 1e-15)
    # Keep at least min(keep_m or M_wide, M_wide) only if above numerical noise floor 1e-5,
    # otherwise strictly drop FP32 roundoff directions below rank_floor * s_max
    eff_floor = rank_floor if (keep_m is not None and M_wide > keep_m) else min(rank_floor, 1e-3)
    valid_mask = s >= (eff_floor * s_max)
    r_eff = max(int(np.sum(valid_mask)), 1)
    if keep_m is not None and r_eff < keep_m:
        # Fallback: include down to 1e-5 * s_max if needed to fill m_work
        r_eff = max(r_eff, min(keep_m, int(np.sum(s >= 1e-5 * s_max)), M_wide))
    V_r = Vt[:r_eff, :].T  # (M_wide, r_eff)
    s_r = np.maximum(s[:r_eff], 1e-12 * s_max)
    W_orth = V_r / s_r[None, :]  # (M_wide, r_eff)

    Q_hat = Z_c @ W_orth  # (N, r_eff)
    gram = (Q_hat.T @ Q_hat) / float(N)
    orth_err = float(np.linalg.norm(gram - np.eye(r_eff), ord="fro"))

    LQ_hat = LZ64 @ W_orth
    c_raw = np.mean(LQ_hat, axis=0)
    T_raw = (Q_hat.T @ LQ_hat) / float(N)

    S_full, U_s, eigs_full = ordered_real_schur_desc(T_raw)
    W_full = W_orth @ U_s  # (M_wide, r_eff)
    c_full = U_s.T @ c_raw
    Q_full = Q_hat @ U_s
    LQ_full = LQ_hat @ U_s

    # Residual-aware guard during wide-basis compression: if r_eff > keep_m and any
    # leading Schur block has huge residual (> 2.5 * max(|lam|, 0.2)) AND positive/near-0 Re,
    # demote it to the tail via dtrsen so amplified noise never displaces genuine modes.
    if keep_m is not None and r_eff > keep_m:
        R_full = LQ_full - c_full[None, :] - Q_full @ S_full
        blocks_f = _parse_real_schur_blocks(S_full)
        good_sel = np.ones(r_eff, dtype=np.int32)
        n_bad = 0
        for b_start, b_sz, re_val in blocks_f:
            R_b = R_full[:, b_start : b_start + b_sz]
            b_res = float(np.sqrt(np.mean(np.sum(R_b * R_b, axis=1))))
            b_ev = sla.eigvals(S_full[b_start : b_start + b_sz, b_start : b_start + b_sz])
            scale_ev = max(float(np.mean(np.abs(b_ev))), 0.15)
            # Only demote blatantly noisy spurious modes (huge residual relative to eigenvalue)
            if (b_res / scale_ev) > 3.0 and (re_val > -0.05):
                good_sel[b_start : b_start + b_sz] = 0
                n_bad += b_sz
        if 0 < n_bad < r_eff:
            S_tmp, U_tmp, _, _, _, _, _, info = slalapack.dtrsen(
                good_sel,
                np.asfortranarray(S_full, dtype=np.float64),
                np.asfortranarray(U_s, dtype=np.float64),
                lwork=max(16, 4 * r_eff * r_eff),
                liwork=max(16, 4 * r_eff * r_eff),
            )
            if info == 0:
                S_full = np.asarray(S_tmp, dtype=np.float64)
                U_s = np.asarray(U_tmp, dtype=np.float64)
                W_full = W_orth @ U_s
                c_full = U_s.T @ c_raw
                Q_full = Q_hat @ U_s
                LQ_full = LQ_hat @ U_s
                # Re-extract eigs in new Schur order
                eigs_list = []
                ii = 0
                while ii < r_eff:
                    if ii + 1 < r_eff and abs(S_full[ii + 1, ii]) > 1e-12:
                        ev = sla.eigvals(S_full[ii : ii + 2, ii : ii + 2])
                        if np.imag(ev[0]) < np.imag(ev[1]):
                            ev = ev[::-1]
                        eigs_list.extend(ev.tolist())
                        ii += 2
                    else:
                        eigs_list.append(complex(S_full[ii, ii], 0.0))
                        ii += 1
                eigs_full = np.array(eigs_list, dtype=np.complex128)

    # Determine compressed dimension m_eff without splitting a 2x2 Schur block
    if keep_m is None or keep_m >= r_eff:
        m_eff = r_eff
    else:
        m_eff = keep_m
        if m_eff < r_eff and abs(S_full[m_eff, m_eff - 1]) > 1e-12:
            # Do not split a 2x2 conjugate block at boundary m_eff-1..m_eff
            m_eff = min(m_eff + 1, r_eff)

    S = S_full[:m_eff, :m_eff]
    W_t = W_full[:, :m_eff]
    c = c_full[:m_eff]
    Q_ord = Q_full[:, :m_eff]
    LQ_ord = LQ_full[:, :m_eff]
    eigs = eigs_full[:m_eff]

    R_all = LQ_ord - c[None, :] - Q_ord @ S
    norm_S = max(float(np.linalg.norm(S, ord="fro")), 1e-12)
    eta_inv_all = float(np.sqrt(np.mean(np.sum(R_all * R_all, axis=1))) / norm_S)

    # Identify locked leading Schur blocks (||r_block|| / ||S|| < tol_lock)
    blocks = _parse_real_schur_blocks(S)
    n_locked_cols = 0
    block_residuals = []
    for b_start, b_sz, _ in blocks:
        R_b = R_all[:, b_start : b_start + b_sz]
        b_res = float(np.sqrt(np.mean(np.sum(R_b * R_b, axis=1))) / norm_S)
        block_residuals.append(b_res)
    for (b_start, b_sz, _), b_res in zip(blocks, block_residuals):
        if b_res < tol_lock:
            n_locked_cols = b_start + b_sz
        else:
            break

    return {
        "mu": mu,
        "W_t": W_t,        # (M_wide, m_eff)
        "S": S,            # (m_eff, m_eff)
        "c": c,            # (m_eff,)
        "eigs": eigs,
        "eigs_full": eigs_full,
        "orth_err": orth_err,
        "eta_inv_all": eta_inv_all,
        "r_eff": r_eff,
        "m_eff": m_eff,
        "n_locked_cols": int(n_locked_cols),
        "block_residuals": block_residuals,
        "Q_ord": Q_ord,
        "LQ_ord": LQ_ord,
    }


def _safe_complex_resolvent_inv(
    S: np.ndarray, s_real: float, omega: float, min_sv_ratio: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """Safely invert ((s_real + i*omega) I - S) in FP64 -> (X_R, X_I)."""
    m = S.shape[0]
    A = (s_real + 1j * omega) * np.eye(m, dtype=np.complex128) - np.asarray(S, dtype=np.complex128)
    Ua, sa, Vha = sla.svd(A, full_matrices=False)
    floor = min_sv_ratio * math.hypot(s_real, omega)
    sa_safe = np.maximum(sa, floor)
    A_inv = (Vha.conj().T / sa_safe[None, :]) @ Ua.conj().T
    return np.real(A_inv), np.imag(A_inv)


def apply_multishift_head_warm_start(
    params: Dict,
    mu: np.ndarray,
    W_t: np.ndarray,
    S: np.ndarray,
    c: np.ndarray,
    shifts: List[Tuple[float, float]],
    m_work: int,
) -> Dict:
    """Analytical linear-head warm-start WITH exact bias compensation (P0-1 & P0-2).

    For real shift (s_r, 0):
      Z_1 = Q_bar X + (1/s_r) 1 c^T X,  X = (s_r I - S)^{-1}
    For complex shift (s_r, omega > 0):
      U + iV = Q_bar (X_R + i X_I) + 1 (1/(s_r + i omega)) c^T (X_R + i X_I)
    so that (s_r I - L) U + omega V = Q_bar and -omega U + (s_r I - L) V = 0
    have ZERO initial constant bias even when nu_hot != pi!
    """
    m_eff = W_t.shape[1]
    # Pad or truncate W_t, S, c to m_work if m_eff differs slightly from m_work
    if m_eff < m_work:
        # Pad with small orthogonal random-like columns? Better: repeat/pad zeros safely
        pad = m_work - m_eff
        W_pad = np.concatenate([W_t, np.zeros((W_t.shape[0], pad))], axis=1)
        S_pad = np.eye(m_work, dtype=np.float64) * (-5.0)
        S_pad[:m_eff, :m_eff] = S
        c_pad = np.concatenate([c, np.zeros((pad,))])
        W_use, S_use, c_use = W_pad, S_pad, c_pad
    else:
        W_use = W_t[:, :m_work]
        S_use = S[:m_work, :m_work]
        c_use = c[:m_work]

    # Note: params["W_out"] has shape (d_h, M_bank) where M_bank matches W_use.shape[0]
    W_out_old = np.asarray(params["W_out"], dtype=np.float64)
    b_out_old = np.asarray(params["b_out"], dtype=np.float64)
    # Q_bar(x) = h(x) @ (W_out_old @ W_use) + (b_out_old - mu) @ W_use
    # Wait: if W_use came from [Q_prev, Z_curr], W_use has more rows than W_out_old!
    # So we only apply warm-start directly to the Z_curr rows OR pass W_t_curr directly.
    M_bank = W_out_old.shape[1]
    if W_use.shape[0] != M_bank:
        # Use only the part corresponding to the current network output
        W_use = W_use[-M_bank:, :]
        mu_use = mu[-M_bank:]
    else:
        mu_use = mu

    W_q = W_out_old @ W_use           # (d_h, m_work)
    b_q = (b_out_old - mu_use) @ W_use  # (m_work,)

    W_blocks = []
    b_blocks = []
    for s_r, omega in shifts:
        if abs(omega) < 1e-12:
            X_r, _ = _safe_complex_resolvent_inv(S_use, s_r, 0.0)
            W_blocks.append(W_q @ X_r)
            b_blocks.append(b_q @ X_r + (c_use @ X_r) / float(s_r))
        else:
            X_r, X_i = _safe_complex_resolvent_inv(S_use, s_r, omega)
            # Bias compensation: d = (1 / (s_r + i omega)) * c^T (X_r + i X_i)
            cX = (c_use @ X_r) + 1j * (c_use @ X_i)
            d_cplx = cX / complex(s_r, omega)
            W_blocks.append(W_q @ X_r)
            b_blocks.append(b_q @ X_r + np.real(d_cplx))
            W_blocks.append(W_q @ X_i)
            b_blocks.append(b_q @ X_i + np.imag(d_cplx))

    W_out_new = jnp.array(np.concatenate(W_blocks, axis=1), dtype=jnp.float32)
    b_out_new = jnp.array(np.concatenate(b_blocks, axis=0), dtype=jnp.float32)
    return {
        "layers": params["layers"],
        "W_out": W_out_new,
        "b_out": b_out_new,
        "x_mean": params["x_mean"],
        "x_W": params["x_W"],
    }


# ---------------------------------------------------------------------------
# Conjugate-Pair-Closed Hungarian Metric & Grassmann Subspace Angle (P0-2, P0-4)
# ---------------------------------------------------------------------------

def conjugate_closed_k(eigs: np.ndarray, k: int) -> int:
    """Return k_eff in {k, k+1} so eigs[:k_eff] never splits a complex conjugate pair."""
    n = len(eigs)
    if k >= n:
        return n
    # If eigs[k-1] has nonzero imaginary part and eigs[k] is its conjugate partner
    if abs(np.imag(eigs[k - 1])) > 1e-6:
        if abs(eigs[k] - np.conj(eigs[k - 1])) < 1e-2 * max(abs(eigs[k - 1]), 1.0):
            return min(k + 1, n)
    return k


def hungarian_complex_eig_error(
    pred_eigs: np.ndarray,
    true_eigs: np.ndarray,
    k: int,
) -> Dict:
    """Conjugate-pair-closed Hungarian matching on leading k_eff eigenvalues (P0-4)."""
    k_eff = conjugate_closed_k(true_eigs, k)
    # Also ensure pred doesn't split a conjugate pair at k_eff
    k_pred = conjugate_closed_k(pred_eigs, k_eff)
    p = np.asarray(pred_eigs[:k_pred], dtype=np.complex128)
    t = np.asarray(true_eigs[:k_eff], dtype=np.complex128)

    denom = np.maximum(np.abs(t)[None, :], 1e-8)
    cost = np.abs(p[:, None] - t[None, :]) / denom
    row_ind, col_ind = linear_sum_assignment(cost)
    matched_rel = cost[row_ind, col_ind]
    matched_abs = np.abs(p[row_ind] - t[col_ind])
    matched_imag_err = np.abs(np.imag(p[row_ind]) - np.imag(t[col_ind]))

    # Diagnostic: best k_eff among all predicted eigenvalues
    p_all = np.asarray(pred_eigs, dtype=np.complex128)
    cost_all = np.abs(p_all[:, None] - t[None, :]) / denom
    r_all, c_all = linear_sum_assignment(cost_all)
    best_of_m_rel = float(np.mean(cost_all[r_all, c_all]))

    return {
        "k_eff": int(k_eff),
        "k_pred": int(k_pred),
        "mean_rel_err": float(np.mean(matched_rel)),
        "max_rel_err": float(np.max(matched_rel)),
        "mean_abs_err": float(np.mean(matched_abs)),
        "mean_imag_err": float(np.mean(matched_imag_err)),
        "best_of_m_rel_err": best_of_m_rel,
        "max_real_pred": float(np.max(np.real(p_all))),
        "spurious_pos_count": int(np.sum(np.real(p_all) > 0.05)),
        "pred_top_k": [[float(np.real(v)), float(np.imag(v))] for v in p],
        "true_top_k": [[float(np.real(v)), float(np.imag(v))] for v in t],
    }


def compute_grassmann_angle(Q_pred: np.ndarray, Q_true: np.ndarray) -> Dict:
    """Compute Grassmannian principal angles between centered subspaces on X_test in FP64."""
    Qp = np.asarray(Q_pred, dtype=np.float64)
    Qt = np.asarray(Q_true, dtype=np.float64)
    # Center both against constant 1 and orthonormalize via QR/SVD in FP64
    Qp = Qp - np.mean(Qp, axis=0, keepdims=True)
    Qt = Qt - np.mean(Qt, axis=0, keepdims=True)
    Up, _, _ = sla.svd(Qp, full_matrices=False)
    Ut, _, _ = sla.svd(Qt, full_matrices=False)
    s = sla.svdvals(Up.T @ Ut)
    s = np.clip(s, 0.0, 1.0)
    angles = np.arccos(s)
    return {
        "grassmann_max_angle_rad": float(np.max(angles)),
        "grassmann_mean_angle_rad": float(np.mean(angles)),
        "grassmann_sin_max": float(np.sin(np.max(angles))),
        "grassmann_chordal_rms": float(np.sqrt(np.mean(np.sin(angles) ** 2))),
        "grassmann_angles_rad": [float(a) for a in angles],
    }


def eval_Z_LZ_batched(
    params: Dict,
    bench: PDEBenchmark,
    x_pool: jax.Array,
    eval_chunk_fn: Callable,
    batch_size: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    n = x_pool.shape[0]
    zs, lzs = [], []
    for i in range(0, n, batch_size):
        zb, lzb = eval_chunk_fn(params, x_pool[i : i + batch_size])
        zs.append(np.asarray(zb, dtype=np.float64))
        lzs.append(np.asarray(lzb, dtype=np.float64))
    return np.concatenate(zs, axis=0), np.concatenate(lzs, axis=0)


def evaluate_basis_arrays(
    Z_all: np.ndarray,
    LZ_all: np.ndarray,
    bench: PDEBenchmark,
    k_target: int,
    x_test_np: Optional[np.ndarray] = None,
) -> Dict:
    """Evaluate any candidate basis (Z_all, LZ_all) on held-out X_test in FP64."""
    if not (np.all(np.isfinite(Z_all)) and np.all(np.isfinite(LZ_all))):
        return {
            "finite": False,
            "mean_rel_err": float("nan"),
            "eta_inv_k": float("nan"),
            "eta_inv_all": float("nan"),
            "orth_err": float("nan"),
        }

    schur_res = fp64_orth_and_schur_compress(Z_all, LZ_all, keep_m=None)
    S = schur_res["S"]
    k_eff = conjugate_closed_k(bench.exact_eigs, k_target)
    k_block = k_eff
    if k_block < S.shape[0] and abs(S[k_block, k_block - 1]) > 1e-12:
        k_block = min(k_block + 1, S.shape[0])
    k_block = min(k_block, S.shape[0])

    Q_k = schur_res["Q_ord"][:, :k_block]
    LQ_k = schur_res["LQ_ord"][:, :k_block]
    S_k = S[:k_block, :k_block]
    c_k = schur_res["c"][:k_block]
    R_k = LQ_k - c_k[None, :] - Q_k @ S_k
    norm_Sk = max(float(np.linalg.norm(S_k, ord="fro")), 1e-12)
    eta_inv_k = float(np.sqrt(np.mean(np.sum(R_k * R_k, axis=1))) / norm_Sk)

    eig_metrics = hungarian_complex_eig_error(schur_res["eigs"], bench.exact_eigs, k_target)
    out = {
        "finite": True,
        "orth_err": schur_res["orth_err"],
        "eta_inv_k": eta_inv_k,
        "eta_inv_all": schur_res["eta_inv_all"],
        "k_block": int(k_block),
        "all_pred_eigs": [[float(np.real(v)), float(np.imag(v))] for v in schur_res["eigs"][: min(16, len(schur_res["eigs"]))]],
        **eig_metrics,
    }
    if bench.exact_subspace_fn is not None and x_test_np is not None:
        try:
            Q_true = bench.exact_subspace_fn(x_test_np, k_eff)
            out.update(compute_grassmann_angle(Q_k[:, :k_eff], Q_true))
        except Exception as e:
            out["grassmann_error_note"] = str(e)
    return out


def evaluate_model_heldout(
    params: Dict,
    bench: PDEBenchmark,
    k_target: int,
    x_test: jax.Array,
    batch_eval: int = 2048,
    n_harmonics: int = 4,
) -> Dict:
    @jax.jit
    def eval_chunk(p, xb):
        fn = lambda x: apply_mlp_single(p, x, periodic=bench.periodic, n_harmonics=n_harmonics)
        return bench.apply_L_batch(fn, xb)

    Z_all, LZ_all = eval_Z_LZ_batched(params, bench, x_test, eval_chunk, batch_size=batch_eval)
    return evaluate_basis_arrays(
        Z_all, LZ_all, bench, k_target, x_test_np=np.asarray(x_test, dtype=np.float64)
    )


# ---------------------------------------------------------------------------
# Arm 1: Schur-Res (Multi-Shift Complex Resolvent Bank + Compression + Locking)
# ---------------------------------------------------------------------------

def run_schur_res(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    shifts: Optional[List[Tuple[float, float]]] = None,
    n_outer: int = 12,
    n_inner: int = 280,
    batch_size: int = 512,
    n_orth: int = 16384,
    lr: float = 1e-3,
    use_head_warm_start: bool = True,
    use_thick_restart: bool = True,
    tol_lock: float = 2e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """Run upgraded Schur-Res with Multi-Shift Complex Resolvent Bank (P0-1 + P0-2)."""
    m_work = k_target + p_guard
    if shifts is None:
        # Default J=2 bank: real shift s_1 = 2.0 + complex shift s_2 = 2.0 + 1.5i
        shifts = [(2.0, 0.0), (2.0, 1.5)]

    # Channel layout: each real shift uses m_work cols; each complex shift uses 2*m_work cols (U, V)
    channel_specs = []
    col_cursor = 0
    for s_r, omega in shifts:
        if abs(omega) < 1e-12:
            channel_specs.append(("real", float(s_r), 0.0, col_cursor, col_cursor + m_work))
            col_cursor += m_work
        else:
            channel_specs.append(("complex", float(s_r), float(omega), col_cursor, col_cursor + 2 * m_work))
            col_cursor += 2 * m_work
    M_bank = col_cursor

    key = jax.random.PRNGKey(seed)
    key, k_init, k_orth, k_test = jax.random.split(key, 4)

    x_orth = bench.sample_nu(k_orth, n_orth)
    in_mean, in_W = compute_input_whitener(np.asarray(x_orth, dtype=np.float64))
    params = init_mlp(
        k_init, bench.dim, M_bank, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    # Track outer-decayed inner warmup-cosine LR so late outer steps polish residual to ~1e-3
    def make_inner_opt(lr_peak: float):
        sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=lr_peak,
            warmup_steps=min(20, max(5, n_inner // 12)),
            decay_steps=max(n_inner, 50),
            end_value=0.05 * lr_peak,
        )
        return optax.chain(optax.clip_by_global_norm(5.0), optax.adam(sched))

    optimizer = make_inner_opt(lr)

    @jax.jit
    def eval_chunk(p, xb):
        fn = lambda x: apply_mlp_single(p, x, periodic=bench.periodic, n_harmonics=n_harmonics)
        return bench.apply_L_batch(fn, xb)

    @jax.jit
    def eval_inner_loss(p, p_frozen, mu_t, W_t, col_weights, xb):
        z_frozen = jax.lax.stop_gradient(
            apply_mlp_batch(p_frozen, xb, periodic=bench.periodic, n_harmonics=n_harmonics)
        )
        q_bar = jax.lax.stop_gradient((z_frozen - mu_t[None, :]) @ W_t)
        fn = lambda x: apply_mlp_single(p, x, periodic=bench.periodic, n_harmonics=n_harmonics)
        Z_bank, LZ_bank = bench.apply_L_batch(fn, xb)
        total_loss = jnp.float32(0.0)
        for kind, s_r, omega, c0, c1 in channel_specs:
            if kind == "real":
                Z_c = Z_bank[:, c0:c1]
                LZ_c = LZ_bank[:, c0:c1]
                res = jnp.float32(s_r) * Z_c - LZ_c - q_bar
                total_loss = total_loss + jnp.mean(jnp.sum(col_weights[None, :] * (res * res), axis=-1))
            else:
                U = Z_bank[:, c0 : c0 + m_work]
                V = Z_bank[:, c0 + m_work : c1]
                LU = LZ_bank[:, c0 : c0 + m_work]
                LV = LZ_bank[:, c0 + m_work : c1]
                res_r = jnp.float32(s_r) * U - LU - jnp.float32(omega) * V - q_bar
                res_i = jnp.float32(omega) * U + jnp.float32(s_r) * V - LV
                total_loss = total_loss + jnp.float32(0.5) * jnp.mean(
                    jnp.sum(col_weights[None, :] * (res_r * res_r + res_i * res_i), axis=-1)
                )
        return total_loss / jnp.float32(len(channel_specs))

    @jax.jit
    def inner_step(p, opt_st, p_frozen, mu_t, W_t, col_weights, xb):
        def loss_fn(p_curr):
            return eval_inner_loss(p_curr, p_frozen, mu_t, W_t, col_weights, xb)

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    # Warm-up JIT before wall-clock timer
    key, k_warm = jax.random.split(key)
    xb_warm = bench.sample_nu(k_warm, batch_size)
    _ = eval_chunk(params, xb_warm)
    dummy_opt = optimizer.init(params)
    _, _, _ = inner_step(
        params,
        dummy_opt,
        params,
        jnp.zeros((M_bank,), dtype=jnp.float32),
        jnp.zeros((M_bank, m_work), dtype=jnp.float32),
        jnp.ones((m_work,), dtype=jnp.float32),
        xb_warm,
    )
    jax.block_until_ready(params["W_out"])

    t_start = time.perf_counter()
    outer_time_total = 0.0
    inner_time_total = 0.0
    total_inner_steps = 0
    history = []

    # Track previous compressed basis on x_orth for thick-restart comparison/diagnostics
    best_eval_params = None
    best_eta = float("inf")

    for t_out in range(n_outer):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break

        # --- Outer step: FP64 wide-bank thin-SVD + dtrsen Real-Schur compression to Top-m ---
        t_o0 = time.perf_counter()
        Z_orth, LZ_orth = eval_Z_LZ_batched(params, bench, x_orth, eval_chunk, batch_size=2048)
        schur_info = fp64_orth_and_schur_compress(
            Z_orth, LZ_orth, keep_m=m_work, tol_lock=tol_lock
        )

        # Ensure W_t has exact shape (M_bank, m_work)
        W_t_np = schur_info["W_t"]
        m_eff = schur_info["m_eff"]
        if m_eff > m_work:
            W_t_use = W_t_np[:, :m_work]
            S_use = schur_info["S"][:m_work, :m_work]
            c_use = schur_info["c"][:m_work]
        elif m_eff < m_work:
            pad = m_work - m_eff
            W_t_use = np.concatenate([W_t_np, np.zeros((M_bank, pad))], axis=1)
            S_use = np.eye(m_work) * (-5.0)
            S_use[:m_eff, :m_eff] = schur_info["S"]
            c_use = np.concatenate([schur_info["c"], np.zeros((pad,))])
        else:
            W_t_use = W_t_np
            S_use = schur_info["S"]
            c_use = schur_info["c"]

        mu_t = jnp.array(schur_info["mu"], dtype=jnp.float32)
        W_t = jnp.array(W_t_use, dtype=jnp.float32)

        # Locking weights: slightly downweight already-locked leading columns so inner
        # solve focuses capacity on unconverged Schur blocks while keeping locked ones anchored
        n_lock = min(schur_info["n_locked_cols"], k_target)
        cw_np = np.ones((m_work,), dtype=np.float32)
        if n_lock > 0 and n_lock < m_work:
            cw_np[:n_lock] = 0.5
        col_weights = jnp.array(cw_np, dtype=jnp.float32)

        p_frozen = jax.tree.map(lambda a: a.copy(), params)
        if use_head_warm_start and t_out >= 1:
            params_ws = apply_multishift_head_warm_start(
                params, schur_info["mu"], W_t_use, S_use, c_use, shifts, m_work
            )
            # Norm + loss line-search safeguard: accept warm-start iff it reduces initial
            # residual without inflating ||W_out||_F (prevents s<1 small-shift blowup!)
            w_old_norm = float(jnp.linalg.norm(params["W_out"]))
            w_ws_norm = float(jnp.linalg.norm(params_ws["W_out"]))
            if np.isfinite(w_ws_norm) and w_ws_norm <= 2.5 * max(w_old_norm, 1.0):
                xb_chk = x_orth[:batch_size]
                l_old = float(eval_inner_loss(params, p_frozen, mu_t, W_t, col_weights, xb_chk))
                l_ws = float(eval_inner_loss(params_ws, p_frozen, mu_t, W_t, col_weights, xb_chk))
                if np.isfinite(l_ws) and l_ws < 0.95 * l_old:
                    params = params_ws
        # Gentle outer-iteration LR scaling via optax state? Keep fixed jitted optimizer
        # (re-init opt_state cleanly; inner warmup-cosine already decays smoothly to 0.05*lr)
        opt_state = optimizer.init(params)
        t_o1 = time.perf_counter()
        outer_time_total += (t_o1 - t_o0)

        # --- Inner step: unbiased multi-shift implicit resolvent solve ---
        t_i0 = time.perf_counter()
        first_loss = 0.0
        last_loss = 0.0
        for step in range(n_inner):
            if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
                break
            key, k_b = jax.random.split(key)
            xb = bench.sample_nu(k_b, batch_size)
            params, opt_state, loss_val = inner_step(
                params, opt_state, p_frozen, mu_t, W_t, col_weights, xb
            )
            total_inner_steps += 1
            if step == 0:
                first_loss = float(loss_val)
            if step == n_inner - 1:
                last_loss = float(loss_val)
        jax.block_until_ready(params["W_out"])
        t_i1 = time.perf_counter()
        inner_time_total += (t_i1 - t_i0)

        eig_err = hungarian_complex_eig_error(schur_info["eigs"], bench.exact_eigs, k_target)
        if schur_info["eta_inv_all"] < best_eta:
            best_eta = schur_info["eta_inv_all"]
            best_eval_params = jax.tree.map(lambda a: a.copy(), params)
        history.append({
            "outer_iter": t_out,
            "wall_s": float(time.perf_counter() - t_start),
            "first_inner_loss": first_loss,
            "last_inner_loss": last_loss,
            "orth_err": schur_info["orth_err"],
            "eta_inv_orth": schur_info["eta_inv_all"],
            "n_locked_cols": schur_info["n_locked_cols"],
            "mean_rel_err_orth": eig_err["mean_rel_err"],
        })

    total_wall_s = float(time.perf_counter() - t_start)
    # Final outer compression on x_orth (zero test leakage) -> compressed m_work-dim basis W_final
    Z_orth_f, LZ_orth_f = eval_Z_LZ_batched(params, bench, x_orth, eval_chunk, batch_size=2048)
    schur_final = fp64_orth_and_schur_compress(Z_orth_f, LZ_orth_f, keep_m=m_work, tol_lock=tol_lock)
    W_final = schur_final["W_t"]  # (M_bank, m_eff)
    mu_final = schur_final["mu"]

    # Evaluate compressed m_eff-dim Schur-Res subspace on completely independent held-out x_test!
    Z_te_raw, LZ_te_raw = eval_Z_LZ_batched(params, bench, x_test, eval_chunk, batch_size=2048)
    Z_te_comp = (Z_te_raw - mu_final[None, :]) @ W_final
    LZ_te_comp = LZ_te_raw @ W_final
    final_eval = evaluate_basis_arrays(
        Z_te_comp, LZ_te_comp, bench, k_target, x_test_np=np.asarray(x_test, dtype=np.float64)
    )

    return {
        "arm": "Schur-Res",
        "bench": bench.name,
        "seed": seed,
        "config": {
            "k_target": k_target,
            "p_guard": p_guard,
            "m_work": m_work,
            "M_bank": M_bank,
            "shifts": [[s_r, om] for s_r, om in shifts],
            "hidden_dims": list(hidden_dims),
            "n_outer": n_outer,
            "n_inner": n_inner,
            "batch_size": batch_size,
            "n_orth": n_orth,
            "lr": lr,
            "use_head_warm_start": use_head_warm_start,
            "tol_lock": tol_lock,
            "n_harmonics": n_harmonics,
        },
        "timing": {
            "total_wall_s": total_wall_s,
            "outer_wall_s": float(outer_time_total),
            "inner_wall_s": float(inner_time_total),
            "outer_frac": float(outer_time_total / max(total_wall_s, 1e-9)),
            "total_inner_steps": int(total_inner_steps),
            "ms_per_inner_step": float(1000.0 * inner_time_total / max(total_inner_steps, 1)),
        },
        "eval_heldout": final_eval,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Steelman Baseline (P1-5): No-OrdSchur (Single Real Shift + SVD/QR + 1 Final Schur)
# ---------------------------------------------------------------------------

def run_no_ordschur(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    shift_s: float = 2.0,
    n_outer: int = 12,
    n_inner: int = 280,
    batch_size: int = 512,
    n_orth: int = 16384,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """No-OrdSchur steelman: single real shift s, plain FP64 SVD orthonormalization (no multi-shift compression, no Schur ordering/locking, no head warm-start), 1 final Schur at evaluation."""
    m = k_target + p_guard
    key = jax.random.PRNGKey(seed)
    key, k_init, k_orth, k_test = jax.random.split(key, 4)

    x_orth = bench.sample_nu(k_orth, n_orth)
    in_mean, in_W = compute_input_whitener(np.asarray(x_orth, dtype=np.float64))
    params = init_mlp(
        k_init, bench.dim, m, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))

    @jax.jit
    def eval_Z_chunk(p, xb):
        return apply_mlp_batch(p, xb, periodic=bench.periodic, n_harmonics=n_harmonics)

    @jax.jit
    def inner_step(p, opt_st, p_frozen, mu_t, W_orth, xb):
        z_f = jax.lax.stop_gradient(
            apply_mlp_batch(p_frozen, xb, periodic=bench.periodic, n_harmonics=n_harmonics)
        )
        q_bar = jax.lax.stop_gradient((z_f - mu_t[None, :]) @ W_orth)

        def loss_fn(p_curr):
            fn = lambda x: apply_mlp_single(p_curr, x, periodic=bench.periodic, n_harmonics=n_harmonics)
            Z, LZ = bench.apply_L_batch(fn, xb)
            res = jnp.float32(shift_s) * Z - LZ - q_bar
            return jnp.mean(jnp.sum(res * res, axis=-1))

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    key, k_w = jax.random.split(key)
    xb_w = bench.sample_nu(k_w, batch_size)
    _ = eval_Z_chunk(params, xb_w)
    _, _, _ = inner_step(
        params, optimizer.init(params), params, jnp.zeros((m,), dtype=jnp.float32), jnp.eye(m, dtype=jnp.float32), xb_w
    )
    jax.block_until_ready(params["W_out"])

    t_start = time.perf_counter()
    total_steps = 0
    for t_out in range(n_outer):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        # Plain SVD whitening only (no LZ outer projection, no Schur ordering/compression)
        zs = [np.asarray(eval_Z_chunk(params, x_orth[i : i + 2048]), dtype=np.float64) for i in range(0, n_orth, 2048)]
        Z64 = np.concatenate(zs, axis=0)
        mu = np.mean(Z64, axis=0)
        Zc = Z64 - mu[None, :]
        _, s, Vt = sla.svd(Zc / math.sqrt(n_orth), full_matrices=False)
        s_safe = np.maximum(s, 1e-8 * max(float(s[0]), 1e-15))
        W_orth = (Vt.T / s_safe[None, :]).astype(np.float32)

        p_frozen = jax.tree.map(lambda a: a.copy(), params)
        opt_state = optimizer.init(params)
        for _ in range(n_inner):
            if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
                break
            key, k_b = jax.random.split(key)
            xb = bench.sample_nu(k_b, batch_size)
            params, opt_state, _ = inner_step(
                params, opt_state, p_frozen, jnp.array(mu, dtype=jnp.float32), jnp.array(W_orth), xb
            )
            total_steps += 1
    jax.block_until_ready(params["W_out"])
    total_wall_s = float(time.perf_counter() - t_start)
    final_eval = evaluate_model_heldout(params, bench, k_target, x_test, n_harmonics=n_harmonics)
    return {
        "arm": "Steelman_No_OrdSchur",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "p_guard": p_guard, "shift_s": shift_s, "n_outer": n_outer, "n_inner": n_inner},
        "timing": {"total_wall_s": total_wall_s, "total_steps": int(total_steps)},
        "eval_heldout": final_eval,
    }


# ---------------------------------------------------------------------------
# Steelman Baseline (P1-5): RFF-Generator-EDMD (Non-Neural Random Fourier Features)
# ---------------------------------------------------------------------------

def run_rff_generator_edmd(
    bench: PDEBenchmark,
    k_target: int = 6,
    n_rff: int = 512,
    n_train: int = 16384,
    lengthscale: float = 1.5,
    reg: float = 1e-5,
    seed: int = 0,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """Classical strong baseline: Random Fourier Features + exact Generator-EDMD."""
    key = jax.random.PRNGKey(seed)
    key, k_w, k_b, k_tr, k_te = jax.random.split(key, 5)
    if bench.periodic:
        # Random integer frequency vectors on T^d (exact periodicity!)
        W_rff = jax.random.randint(k_w, (bench.dim, n_rff), minval=-3, maxval=4, dtype=jnp.int32).astype(jnp.float32)
    else:
        W_rff = jax.random.normal(k_w, (bench.dim, n_rff), dtype=jnp.float32) / jnp.float32(lengthscale)
    b_rff = jax.random.uniform(k_b, (n_rff,), minval=0.0, maxval=2.0 * math.pi, dtype=jnp.float32)

    # Also include linear coordinates x (for R^d) or first harmonic [cos x, sin x] (for T^d)
    def feat_single(x):
        rff = jnp.cos(x @ W_rff + b_rff) * jnp.float32(math.sqrt(2.0 / n_rff))
        if bench.periodic:
            return jnp.concatenate([jnp.cos(x), jnp.sin(x), rff], axis=-1)
        return jnp.concatenate([x, rff], axis=-1)

    @jax.jit
    def eval_feat_chunk(xb):
        return bench.apply_L_batch(feat_single, xb)

    x_train = bench.sample_nu(k_tr, n_train)
    if x_test is None:
        x_test = bench.sample_nu(k_te, 32768)

    t0 = time.perf_counter()
    # Batched evaluation on train
    zs, lzs = [], []
    for i in range(0, n_train, 1024):
        zb, lzb = eval_feat_chunk(x_train[i : i + 1024])
        zs.append(np.asarray(zb, dtype=np.float64))
        lzs.append(np.asarray(lzb, dtype=np.float64))
    Phi = np.concatenate(zs, axis=0)
    LPhi = np.concatenate(lzs, axis=0)
    N, D_f = Phi.shape
    mu = np.mean(Phi, axis=0)
    Phi_c = Phi - mu[None, :]
    G = (Phi_c.T @ Phi_c) / float(N) + reg * np.eye(D_f)
    A = (Phi_c.T @ LPhi) / float(N)
    # Solve regularized Galerkin G v = lambda ... => K_mat = G^{-1} A
    # Use symmetric whitening G^{-1/2} A G^{-1/2} for orthogonal Ritz basis
    ge, gv = sla.eigh(G)
    keep = ge > 1e-8 * np.max(ge)
    inv_sqrt = gv[:, keep] / np.sqrt(ge[keep])[None, :]
    T_edmd = inv_sqrt.T @ A @ inv_sqrt
    S_edmd, U_edmd, eigs_edmd = ordered_real_schur_desc(T_edmd)
    m_keep = min(k_target + 4, T_edmd.shape[0])
    W_proj = inv_sqrt @ U_edmd[:, :m_keep]  # (D_f, m_keep)
    wall_s = float(time.perf_counter() - t0)

    # Evaluate projected top-(k+4) basis on independent held-out x_test
    zt, lzt = [], []
    for i in range(0, x_test.shape[0], 1024):
        zb, lzb = eval_feat_chunk(x_test[i : i + 1024])
        zt.append((np.asarray(zb, dtype=np.float64) - mu[None, :]) @ W_proj)
        lzt.append(np.asarray(lzb, dtype=np.float64) @ W_proj)
    Z_te = np.concatenate(zt, axis=0)
    LZ_te = np.concatenate(lzt, axis=0)

    eval_res = evaluate_basis_arrays(
        Z_te, LZ_te, bench, k_target, x_test_np=np.asarray(x_test, dtype=np.float64)
    )
    return {
        "arm": f"Steelman_RFF_GenEDMD_D{D_f}",
        "bench": bench.name,
        "seed": seed,
        "config": {"n_rff": n_rff, "D_total": int(D_f), "n_train": n_train, "lengthscale": lengthscale, "reg": reg},
        "timing": {"total_wall_s": wall_s},
        "eval_heldout": eval_res,
    }


# ---------------------------------------------------------------------------
# Differentiable Orthonormalization Helper + Veto-1A / Veto-1B / VEGIS / Veto-1E-Forward
# ---------------------------------------------------------------------------

def _differentiable_orth_center(Z: jax.Array, eps: float = 1e-5) -> Tuple[jax.Array, jax.Array]:
    N = Z.shape[0]
    m = Z.shape[1]
    Z_c = Z - jnp.mean(Z, axis=0, keepdims=True)
    G = (Z_c.T @ Z_c) / jnp.float32(N) + jnp.float32(eps) * jnp.eye(m, dtype=jnp.float32)
    evals, evecs = jnp.linalg.eigh(G)
    inv_sqrt = jax.lax.rsqrt(jnp.maximum(evals, jnp.float32(eps)))
    W_orth = (evecs * inv_sqrt[None, :]) @ evecs.T
    return Z_c @ W_orth, W_orth


def run_veto1a_penalty_schur(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    alpha_rayleigh: float = 0.1,
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    m = k_target + p_guard
    key = jax.random.PRNGKey(seed)
    key, k_init, k_norm, k_test = jax.random.split(key, 4)

    x_norm = bench.sample_nu(k_norm, 8192)
    in_mean, in_W = compute_input_whitener(np.asarray(x_norm, dtype=np.float64))
    params = init_mlp(
        k_init, bench.dim, m, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(p, opt_st, xb):
        def loss_fn(p_curr):
            fn = lambda x: apply_mlp_single(p_curr, x, periodic=bench.periodic, n_harmonics=n_harmonics)
            Z, LZ = bench.apply_L_batch(fn, xb)
            Q, W_orth = _differentiable_orth_center(Z)
            LQ = LZ @ W_orth
            N = jnp.float32(xb.shape[0])
            c = jnp.mean(LQ, axis=0, keepdims=True)
            T = (Q.T @ LQ) / N
            R = LQ - c - Q @ T
            inv_loss = jnp.float32(0.5) * jnp.mean(jnp.sum(R * R, axis=-1))
            rayleigh = jnp.trace(T)
            return -jnp.float32(alpha_rayleigh) * rayleigh + inv_loss

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    key, k_w = jax.random.split(key)
    _, _, _ = train_step(params, opt_state, bench.sample_nu(k_w, batch_size))
    jax.block_until_ready(params["W_out"])

    t_start = time.perf_counter()
    steps_done = 0
    last_loss = 0.0
    for step in range(n_steps):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        key, k_b = jax.random.split(key)
        xb = bench.sample_nu(k_b, batch_size)
        params, opt_state, loss_val = train_step(params, opt_state, xb)
        steps_done += 1
        if step % 250 == 0 or step == n_steps - 1:
            last_loss = float(loss_val)
    jax.block_until_ready(params["W_out"])
    total_wall_s = float(time.perf_counter() - t_start)

    final_eval = evaluate_model_heldout(params, bench, k_target, x_test, n_harmonics=n_harmonics)
    return {
        "arm": f"Veto-1A_PenaltySchur_a{alpha_rayleigh}",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "p_guard": p_guard, "alpha_rayleigh": alpha_rayleigh},
        "timing": {
            "total_wall_s": total_wall_s,
            "total_steps": int(steps_done),
            "ms_per_step": float(1000.0 * total_wall_s / max(steps_done, 1)),
        },
        "last_loss": last_loss,
        "eval_heldout": final_eval,
    }


def run_veto1b_end2end_nostopgrad(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    shift_s: float = 2.0,
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    m = k_target + p_guard
    key = jax.random.PRNGKey(seed)
    key, k_init, k_norm, k_test = jax.random.split(key, 4)

    x_norm = bench.sample_nu(k_norm, 8192)
    in_mean, in_W = compute_input_whitener(np.asarray(x_norm, dtype=np.float64))
    params = init_mlp(
        k_init, bench.dim, m, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(p, opt_st, xb):
        def loss_fn(p_curr):
            fn = lambda x: apply_mlp_single(p_curr, x, periodic=bench.periodic, n_harmonics=n_harmonics)
            Z, LZ = bench.apply_L_batch(fn, xb)
            Q, _ = _differentiable_orth_center(Z)  # NO stop_gradient!
            res = jnp.float32(shift_s) * Z - LZ - Q
            return jnp.mean(jnp.sum(res * res, axis=-1))

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    key, k_w = jax.random.split(key)
    _, _, _ = train_step(params, opt_state, bench.sample_nu(k_w, batch_size))
    jax.block_until_ready(params["W_out"])

    t_start = time.perf_counter()
    steps_done = 0
    last_loss = 0.0
    for step in range(n_steps):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        key, k_b = jax.random.split(key)
        xb = bench.sample_nu(k_b, batch_size)
        params, opt_state, loss_val = train_step(params, opt_state, xb)
        steps_done += 1
        if step % 250 == 0 or step == n_steps - 1:
            last_loss = float(loss_val)
    jax.block_until_ready(params["W_out"])
    total_wall_s = float(time.perf_counter() - t_start)

    final_eval = evaluate_model_heldout(params, bench, k_target, x_test, n_harmonics=n_harmonics)
    return {
        "arm": "Veto-1B_EndToEnd_NoStopGrad",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "p_guard": p_guard, "shift_s": shift_s},
        "timing": {
            "total_wall_s": total_wall_s,
            "total_steps": int(steps_done),
            "ms_per_step": float(1000.0 * total_wall_s / max(steps_done, 1)),
        },
        "last_loss": last_loss,
        "eval_heldout": final_eval,
    }


def run_veto1e_forward_pinn(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """Veto-1E-Forward (P1-5 fair adjoint-free multi-eigenpair PINN, Kreider et al. style).

    Directly optimizes individual complex eigenpairs (lambda_k, v_k) via forward L alone:
      min sum_k ||L v_k - lambda_k v_k||^2 + beta_orth ||Gram(v) - I||_F^2 - gamma_dom sum Re(lambda_k)
    where each complex pair is parameterized by real/imag channels (u_j, w_j) and learnable (alpha_j, omega_j).
    """
    n_pairs = (k_target + p_guard) // 2
    m = 2 * n_pairs
    key = jax.random.PRNGKey(seed)
    key, k_init, k_norm, k_test = jax.random.split(key, 4)

    x_norm = bench.sample_nu(k_norm, 8192)
    in_mean, in_W = compute_input_whitener(np.asarray(x_norm, dtype=np.float64))
    mlp_params = init_mlp(
        k_init, bench.dim, m, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    # Learnable complex eigenvalues alpha_j (negative) + i omega_j
    params = {
        "mlp": mlp_params,
        "alpha": -jnp.linspace(0.5, 2.5, n_pairs, dtype=jnp.float32),
        "omega": jnp.linspace(0.5, 2.0, n_pairs, dtype=jnp.float32),
    }
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(p, opt_st, xb):
        def loss_fn(p_curr):
            fn = lambda x: apply_mlp_single(p_curr["mlp"], x, periodic=bench.periodic, n_harmonics=n_harmonics)
            Z, LZ = bench.apply_L_batch(fn, xb)
            N = jnp.float32(xb.shape[0])
            Z_c = Z - jnp.mean(Z, axis=0, keepdims=True)
            # Normalize each pair so it doesn't collapse to 0
            U = Z_c[:, 0::2]
            W = Z_c[:, 1::2]
            LU = LZ[:, 0::2]
            LW = LZ[:, 1::2]
            # Complex eigenpair residual: L(U+iW) = (a + i w)(U + iW)
            # => LU - a U + w W = 0,  LW - a W - w U = 0 (up to constant offset since Z_c centered)
            a = p_curr["alpha"][None, :]
            w = p_curr["omega"][None, :]
            ru = (LU - jnp.mean(LU, axis=0, keepdims=True)) - (a * U - w * W)
            rw = (LW - jnp.mean(LW, axis=0, keepdims=True)) - (a * W + w * U)
            eig_res = jnp.mean(jnp.sum(ru * ru + rw * rw, axis=-1))

            # Anti-collapse & soft decorrelation penalty (unit norm + small off-diag)
            G = (Z_c.T @ Z_c) / N
            orth_pen = jnp.mean((G - jnp.eye(m, dtype=jnp.float32)) ** 2)
            # Mild preference for slower (larger Re) eigenvalues
            dom_pen = -jnp.float32(0.05) * jnp.mean(p_curr["alpha"])
            return eig_res + jnp.float32(2.0) * orth_pen + dom_pen

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    key, k_w = jax.random.split(key)
    _, _, _ = train_step(params, opt_state, bench.sample_nu(k_w, batch_size))
    jax.block_until_ready(params["alpha"])

    t_start = time.perf_counter()
    steps_done = 0
    last_loss = 0.0
    for step in range(n_steps):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        key, k_b = jax.random.split(key)
        xb = bench.sample_nu(k_b, batch_size)
        params, opt_state, loss_val = train_step(params, opt_state, xb)
        steps_done += 1
        if step % 250 == 0 or step == n_steps - 1:
            last_loss = float(loss_val)
    jax.block_until_ready(params["alpha"])
    total_wall_s = float(time.perf_counter() - t_start)

    # Evaluate learned basis via exact same FP64 held-out Ritz protocol (most favorable to Veto-1E!)
    final_eval = evaluate_model_heldout(params["mlp"], bench, k_target, x_test, n_harmonics=n_harmonics)
    return {
        "arm": "Veto-1E_Forward_MultiEigPINN",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "m": m},
        "timing": {
            "total_wall_s": total_wall_s,
            "total_steps": int(steps_done),
            "ms_per_step": float(1000.0 * total_wall_s / max(steps_done, 1)),
        },
        "last_loss": last_loss,
        "eval_heldout": final_eval,
    }


def run_vegis_spin(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    m = k_target + p_guard
    key = jax.random.PRNGKey(seed)
    key, k_init, k_norm, k_test = jax.random.split(key, 4)

    x_norm = bench.sample_nu(k_norm, 8192)
    in_mean, in_W = compute_input_whitener(np.asarray(x_norm, dtype=np.float64))
    params = init_mlp(
        k_init, bench.dim, m, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(p, opt_st, xb):
        def loss_fn(p_curr):
            fn = lambda x: apply_mlp_single(p_curr, x, periodic=bench.periodic, n_harmonics=n_harmonics)
            Z, LZ = bench.apply_L_batch(fn, xb)
            Q, W_orth = _differentiable_orth_center(Z)
            LQ = LZ @ W_orth
            N = jnp.float32(xb.shape[0])
            return -jnp.sum(Q * LQ) / N

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    key, k_w = jax.random.split(key)
    _, _, _ = train_step(params, opt_state, bench.sample_nu(k_w, batch_size))
    jax.block_until_ready(params["W_out"])

    t_start = time.perf_counter()
    steps_done = 0
    last_loss = 0.0
    for step in range(n_steps):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        key, k_b = jax.random.split(key)
        xb = bench.sample_nu(k_b, batch_size)
        params, opt_state, loss_val = train_step(params, opt_state, xb)
        steps_done += 1
        if step % 250 == 0 or step == n_steps - 1:
            last_loss = float(loss_val)
    jax.block_until_ready(params["W_out"])
    total_wall_s = float(time.perf_counter() - t_start)

    final_eval = evaluate_model_heldout(params, bench, k_target, x_test, n_harmonics=n_harmonics)
    return {
        "arm": "VEGIS_SpIN",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "p_guard": p_guard},
        "timing": {
            "total_wall_s": total_wall_s,
            "total_steps": int(steps_done),
            "ms_per_step": float(1000.0 * total_wall_s / max(steps_done, 1)),
        },
        "last_loss": last_loss,
        "eval_heldout": final_eval,
    }
