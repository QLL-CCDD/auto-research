"""Core JAX estimators for AR103-04 (Deflated-STDE) — Post-External-Review #38 Patched v2.

Incorporates all 5 surgical patches from external review #38:
  1. Column/scale-normalized Shifted-CholQR3 + tiny k x k eigh effective-rank truncation r_eff
     with strictly exact (p - r_eff) / r Stage-3 scaling (zero NaN on rank-4 + 1e-6*I,
     exact <1e-6 FP32 orthogonality at scale=1e-3, zero rank-deficiency bias).
  2. Strictly locked i.i.d. Gaussian G^(a) ~ N(0, I) for Stage 3 & Veto-1A (never Rademacher!).
  3. Asymmetric half-backprop 2 * sg(r1) * r2 matching official sail-sg/stde/equations.py:1762
     (reducing differentiable 2-jets from k+2r to k+r for Deflated-STDE and from 2m to m for
     STDE / Veto-1A STDE-Orth), plus symmetric r1 * r2 ablation toggle.
  4. Support for both dense sigma(x) and matrix-free linear operators apply_sigma(v)/apply_sigma_T(v)
     (for quasilinear A(x, u, nabla u) = I + gamma * (nabla u)(nabla u)^T / (1 + ||nabla u||^2)
     and pure isotropic Laplacian A(x) = nu * I_d steep boundary-layer PDEs!).
  5. Complete steelman baselines:
     - Official STDE (asymmetric sg(r1)*r2, symmetric r1*r2, and single-sample unbiased=False)
     - Veto-1A: Equal-wall-clock High-m Spherically Orthogonalized STDE (sg(r1)*r2 & symmetric)
     - Veto-1B (True Steelman): ExactFactor + Importance-Weighted Sparse STDE (STDE++ Eq. 10)
     - Periodic / cached Q refresh (T_refresh in {1, 5, 10}, AISTATS'25 2502.18808 Sec 4.2)
     - Veto-1D (Householder QR & Diff-Q) and Veto-1E (Unshared-Subspace Hutch++)

Strict precision discipline:
- Caller sets jax.config.update("jax_default_matmul_precision", "highest").
- All estimator ops preserve input dtype (float32 for training/timing, float64 for certs).
"""

from __future__ import annotations

from typing import Callable, Tuple, List, Optional

import jax
import jax.numpy as jnp
from jax.experimental import jet


# ---------------------------------------------------------------------------
# Pure-JAX MLP (natively compatible with jax.experimental.jet)
# ---------------------------------------------------------------------------

def init_mlp_params(
    key: jax.Array,
    in_dim: int,
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256),
    out_dim: int = 1,
    dtype=jnp.float32,
) -> List[Tuple[jax.Array, jax.Array]]:
    """Glorot-normal initialized MLP parameters as list of (W, b)."""
    dims = (in_dim,) + tuple(hidden_dims) + (out_dim,)
    params = []
    keys = jax.random.split(key, len(dims) - 1)
    for k, d_in, d_out in zip(keys, dims[:-1], dims[1:]):
        std = jnp.sqrt(2.0 / (d_in + d_out)).astype(dtype)
        W = jax.random.normal(k, (d_in, d_out), dtype=dtype) * std
        b = jnp.zeros((d_out,), dtype=dtype)
        params.append((W, b))
    return params


def mlp_apply_scalar(
    params: List[Tuple[jax.Array, jax.Array]],
    x: jax.Array,
) -> jax.Array:
    """Evaluate scalar MLP u(x) for a single point x of shape (d,)."""
    h = x
    for W, b in params[:-1]:
        h = jnp.tanh(jnp.dot(h, W) + b)
    W_last, b_last = params[-1]
    out = jnp.dot(h, W_last) + b_last
    return out[0]


# ---------------------------------------------------------------------------
# Patch #1: Scale-Adaptive Column-Normalized Shifted-CholQR3 + k x k eigh r_eff
# ---------------------------------------------------------------------------

def cholqr2_fullrank(Y: jax.Array) -> jax.Array:
    """Scale-invariant 2-pass Cholesky QR for guaranteed full-rank well-conditioned Y (e.g. Gaussian G)."""
    dtype = Y.dtype
    d, k = Y.shape[-2], Y.shape[-1]
    eps_mach = jnp.finfo(dtype).eps
    eye_k = jnp.eye(k, dtype=dtype)

    # Column-wise normalization for scale invariance
    col_norms = jnp.sqrt(jnp.sum(Y * Y, axis=-2, keepdims=True))
    Y_n = Y / jnp.maximum(col_norms, jnp.array(1e-30, dtype=dtype))

    # Pass 1 (shifted by 10 * eps_mach * ||Y_n||_F^2)
    frob_sq = jnp.sum(Y_n * Y_n, axis=(-2, -1), keepdims=True)
    s1 = (10.0 * eps_mach) * jnp.maximum(frob_sq, jnp.array(1.0, dtype=dtype))
    G1 = jnp.swapaxes(Y_n, -1, -2) @ Y_n + s1 * eye_k
    L1 = jnp.linalg.cholesky(G1)
    Q1 = jnp.swapaxes(
        jax.scipy.linalg.solve_triangular(L1, jnp.swapaxes(Y_n, -1, -2), lower=True),
        -1,
        -2,
    )

    # Pass 2 (re-orthonormalization to machine precision)
    s2 = (2.0 * eps_mach) * jnp.ones_like(frob_sq)
    G2 = jnp.swapaxes(Q1, -1, -2) @ Q1 + s2 * eye_k
    L2 = jnp.linalg.cholesky(G2)
    Q2 = jnp.swapaxes(
        jax.scipy.linalg.solve_triangular(L2, jnp.swapaxes(Q1, -1, -2), lower=True),
        -1,
        -2,
    )
    return Q2


def shifted_cholqr3_eigh(
    Y: jax.Array,
    rank_tol_factor: float = 1e3,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Column-normalized Scale-Adaptive Shifted-CholQR3 + k x k eigh effective-rank truncation.

    Handles:
      - Arbitrary global/column scaling (scale=1e-3, 1e-10, 1e+6) via scale-invariant normalization
      - Exact rank deficiency and near-singular matrices (e.g., rank-4 + 1e-6*I with k=8)
      - Identically zero Y (r_eff = 0, Q_masked = 0)

    Algorithm:
      1. Global Frobenius normalization (preserves true singular value ratios for rank truncation!).
      2. Tiny k x k Gram eigh(Y_n^T Y_n) -> identify valid eigenvalues > rank_tol_factor * eps_mach * max_ev.
      3. Initial spectral-whitened factor Q0 on valid subspace (zero on truncated columns).
      4. Two passes of Shifted-CholQR on valid subspace (masked diagonal = 1 for invalid cols so
         Cholesky is always strictly SPD with kappa ~ 1), giving machine-precision orthogonality
         ||Q_valid^T Q_valid - diag(valid)||_F < 1e-6 (FP32) / < 1e-13 (FP64).

    Returns:
      (Q_masked, valid_mask, r_eff) where:
        Q_masked: (..., d, k) with zero columns where valid_mask == 0, orthonormal on valid cols
        valid_mask: (..., k) float mask in {0.0, 1.0}
        r_eff: (...,) scalar float effective rank = sum(valid_mask)
    """
    dtype = Y.dtype
    k = Y.shape[-1]
    eps_mach = jnp.finfo(dtype).eps
    eye_k = jnp.eye(k, dtype=dtype)

    # 1. Global Frobenius normalization (preserves relative singular value spectrum!)
    frob = jnp.sqrt(jnp.sum(Y * Y, axis=(-2, -1), keepdims=True))
    is_nonzero = (frob > jnp.array(1e-30, dtype=dtype)).astype(dtype)
    Y_n = Y / jnp.maximum(frob, jnp.array(1e-30, dtype=dtype))

    # 2. Tiny k x k Gram matrix + symmetric eigh
    G0 = jnp.swapaxes(Y_n, -1, -2) @ Y_n  # (..., k, k)
    evals, evecs = jnp.linalg.eigh(G0)  # ascending eigenvalues
    max_ev = jnp.maximum(evals[..., -1:], jnp.array(1e-30, dtype=dtype))
    # Truncate eigenvalues below rank_tol_factor * eps_mach * max_ev
    # In FP32: 1e3 * 1.19e-7 = 1.2e-4 in eigenvalue => sigma_j / sigma_1 < 1.1e-2 truncated
    # (cleanly rejects 1e-6*I noise on rank-4 while keeping well-conditioned top directions!)
    tol = jnp.array(rank_tol_factor, dtype=dtype) * eps_mach * max_ev
    valid_bool = (evals > tol) & (is_nonzero[..., 0, :] > 0.5)
    valid = valid_bool.astype(dtype)  # (..., k)
    r_eff = jnp.sum(valid, axis=-1)  # (...,)

    # 3. Initial orthonormalized factor on valid subspace (zero on invalid columns)
    inv_sqrt = jnp.where(valid_bool, 1.0 / jnp.sqrt(jnp.maximum(evals, tol)), jnp.array(0.0, dtype=dtype))
    Q0 = Y_n @ (evecs * inv_sqrt[..., None, :])  # (..., d, k)

    # 4. Pass 2 & Pass 3: Shifted-CholQR refinement on valid columns
    # Adding diag(1 - valid) makes invalid columns have unit diagonal and zero off-diagonals -> SPD!
    invalid_diag = jnp.einsum("...i,ij->...ij", 1.0 - valid, eye_k)

    # Pass 2 (delta = 10 * eps_mach * ||Q0||_F^2 / max(r_eff, 1))
    s2 = (10.0 * eps_mach) * jnp.ones(Y.shape[:-2] + (1, 1), dtype=dtype)
    G1 = jnp.swapaxes(Q0, -1, -2) @ Q0 + invalid_diag + s2 * eye_k
    L1 = jnp.linalg.cholesky(G1)
    Q1 = jnp.swapaxes(
        jax.scipy.linalg.solve_triangular(L1, jnp.swapaxes(Q0, -1, -2), lower=True),
        -1,
        -2,
    ) * valid[..., None, :]

    # Pass 3 (re-orthonormalization to machine precision)
    s3 = (2.0 * eps_mach) * jnp.ones(Y.shape[:-2] + (1, 1), dtype=dtype)
    G2 = jnp.swapaxes(Q1, -1, -2) @ Q1 + invalid_diag + s3 * eye_k
    L2 = jnp.linalg.cholesky(G2)
    Q2 = jnp.swapaxes(
        jax.scipy.linalg.solve_triangular(L2, jnp.swapaxes(Q1, -1, -2), lower=True),
        -1,
        -2,
    ) * valid[..., None, :]

    return Q2, valid, r_eff


def householder_qr(Y: jax.Array) -> jax.Array:
    """Standard batched Householder QR returning Q of shape (..., d, k)."""
    Q, _ = jnp.linalg.qr(Y, mode="reduced")
    return Q


def project_and_orthonormalize_perp(
    Q_masked: jax.Array,
    G: jax.Array,
    use_householder: bool = False,
) -> jax.Array:
    """Project i.i.d. Gaussian G (..., d, r) onto P_perp = I - Q_masked Q_masked^T (CGS2) and orthonormalize.

    Works identically for both full-rank Q (r_eff=k) and rank-truncated Q_masked (r_eff < k,
    where invalid columns are identically zero so Q_masked Q_masked^T is the exact rank-r_eff projector!).
    """
    # Two-pass Classical Gram-Schmidt projection onto P_perp for machine orthogonality
    U = G - Q_masked @ (jnp.swapaxes(Q_masked, -1, -2) @ G)
    U = U - Q_masked @ (jnp.swapaxes(Q_masked, -1, -2) @ U)
    if use_householder:
        return householder_qr(U)
    return cholqr2_fullrank(U)


# ---------------------------------------------------------------------------
# 2-Jet directional second derivatives & Matrix-free HVP
# ---------------------------------------------------------------------------

def directional_2jets_single(
    u_fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    V: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Compute u(x) and v_j^T (nabla^2 u(x)) v_j for columns v_j of V (d, P)."""
    zeros_x = jnp.zeros_like(x)

    def jet_one(v: jax.Array) -> Tuple[jax.Array, jax.Array]:
        u0, (_, d2) = jet.jet(u_fn, (x,), ((v, zeros_x),))
        return u0, d2

    u0s, d2s = jax.vmap(jet_one, in_axes=1, out_axes=(0, 0))(V)
    return u0s[0], d2s


def hvp_batch_single(
    u_fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    V: jax.Array,
) -> jax.Array:
    """Compute HVP matrix nabla^2 u(x) @ V for V of shape (d, k).

    Reuses primal forward+reverse pass of grad(u_fn)(x) ONCE via jax.linearize.
    """
    grad_fn = jax.grad(u_fn)
    _, hvp_lin = jax.linearize(grad_fn, x)
    return jax.vmap(hvp_lin, in_axes=1, out_axes=1)(V)


def exact_trace_single(
    u_fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    sigma: Optional[jax.Array] = None,
) -> jax.Array:
    """Exact Tr(sigma^T nabla^2 u(x) sigma) (or Tr(nabla^2 u) if sigma is None) via jax.hessian."""
    H = jax.hessian(u_fn)(x)
    if sigma is None:
        return jnp.trace(H)
    return jnp.trace(sigma.T @ H @ sigma)


# ---------------------------------------------------------------------------
# General linear-operator helper: sigma can be None (identity), dense (d, p), or callables
# ---------------------------------------------------------------------------

def _apply_sigma(sigma: Optional[jax.Array], V: jax.Array) -> jax.Array:
    if sigma is None:
        return V
    return sigma @ V


def _apply_sigma_T(sigma: Optional[jax.Array], V: jax.Array) -> jax.Array:
    if sigma is None:
        return V
    return sigma.T @ V


# ---------------------------------------------------------------------------
# Patch #1 & #3: Deflated-STDE (Symmetric & Asymmetric Half-Backprop + Cached Q)
# ---------------------------------------------------------------------------

def compute_deflation_subspace_single(
    params,
    x: jax.Array,
    S: jax.Array,
    sigma: Optional[jax.Array] = None,
    u_apply: Callable = mlp_apply_scalar,
    use_householder: bool = False,
    stop_grad_Q: bool = True,
    apply_sigma_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
    apply_sigma_T_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Stage 1: Compute coupled operator deflation subspace (Q_masked, r_eff).

    Returns (Q_masked, r_eff) strictly detached if stop_grad_Q=True.
    """
    p_in = jax.lax.stop_gradient(params) if stop_grad_Q else params
    sig_in = jax.lax.stop_gradient(sigma) if (stop_grad_Q and sigma is not None) else sigma
    u_sketch = lambda z: u_apply(p_in, z)

    if apply_sigma_fn is not None:
        sigma_S = apply_sigma_fn(S)
    else:
        sigma_S = _apply_sigma(sig_in, S)
    H_sigma_S = hvp_batch_single(u_sketch, x, sigma_S)
    if apply_sigma_T_fn is not None:
        Y = apply_sigma_T_fn(H_sigma_S)
    else:
        Y = _apply_sigma_T(sig_in, H_sigma_S)

    if use_householder:
        Q = householder_qr(Y)
        r_eff = jnp.array(float(S.shape[1]), dtype=x.dtype)
    else:
        Q, _, r_eff = shifted_cholqr3_eigh(Y)

    if stop_grad_Q:
        Q = jax.lax.stop_gradient(Q)
        r_eff = jax.lax.stop_gradient(r_eff)
    return Q, r_eff


def estimate_trace_deflated_given_Q_single(
    params,
    x: jax.Array,
    Q_masked: jax.Array,
    r_eff: jax.Array,
    G1: jax.Array,
    G2: jax.Array,
    sigma: Optional[jax.Array] = None,
    u_apply: Callable = mlp_apply_scalar,
    use_householder: bool = False,
    stop_grad_Q: bool = True,
    shared_subspace: bool = True,
    asymmetric_half_backprop: bool = True,
    apply_sigma_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Stages 2 & 3 of Deflated-STDE given precomputed (Q_masked, r_eff).

    When asymmetric_half_backprop=True (official sail-sg/stde style, Patch #1):
      - tau_perp_1 is computed strictly inside stop_gradient (ZERO backward pass for W1!)
      - Differentiable 2-jets = k + r ONLY (for [Q_masked, W2])!
      - Caller forms loss = 2.0 * sg(r1) * r2 -> E[grad] == grad(r^2) with exact zero bias!
    When asymmetric_half_backprop=False:
      - Differentiable 2-jets = k + 2r (shared) or 2k + 2r (unshared Veto-1E).
      - Caller forms loss = r1 * r2.

    Returns (u_val, tau_hat_1, tau_hat_2).
    """
    p, k = Q_masked.shape
    r = G1.shape[1]
    dtype = x.dtype

    W1 = project_and_orthonormalize_perp(Q_masked, G1, use_householder=use_householder)
    W2 = project_and_orthonormalize_perp(Q_masked, G2, use_householder=use_householder)
    if stop_grad_Q:
        W1 = jax.lax.stop_gradient(W1)
        W2 = jax.lax.stop_gradient(W2)

    # Exact rank-adaptive scaling (p - r_eff) / r (Patch #1!)
    rem_scale = (jnp.array(float(p), dtype=dtype) - r_eff) / jnp.array(float(r), dtype=dtype)
    u_fn = lambda z: u_apply(params, z)

    def map_sig(V):
        if apply_sigma_fn is not None:
            return apply_sigma_fn(V)
        return _apply_sigma(sigma, V)

    if asymmetric_half_backprop and shared_subspace:
        # Differentiable pass: ONLY k + r jets ([Q_masked, W2])!
        V_diff = map_sig(jnp.concatenate([Q_masked, W2], axis=1))  # (d, k + r)
        u_val, d2_diff = directional_2jets_single(u_fn, x, V_diff)
        tau_Q = jnp.sum(d2_diff[:k])
        tau_perp_2 = rem_scale * jnp.sum(d2_diff[k:])

        # Stop-gradient pass: ONLY r forward-only 2-jets for W1 (zero backward graph!)
        params_sg = jax.lax.stop_gradient(params)
        u_sg = lambda z: u_apply(params_sg, z)
        V_sg = jax.lax.stop_gradient(map_sig(W1))
        _, d2_w1 = directional_2jets_single(u_sg, x, V_sg)
        tau_perp_1 = jax.lax.stop_gradient(rem_scale * jnp.sum(d2_w1))
        tau_1 = jax.lax.stop_gradient(tau_Q) + tau_perp_1
        tau_2 = tau_Q + tau_perp_2
        return u_val, tau_1, tau_2

    if shared_subspace:
        # Symmetric double sampling: k + 2r differentiable jets
        V_all = map_sig(jnp.concatenate([Q_masked, W1, W2], axis=1))
        u_val, d2_all = directional_2jets_single(u_fn, x, V_all)
        tau_Q = jnp.sum(d2_all[:k])
        tau_perp_1 = rem_scale * jnp.sum(d2_all[k : k + r])
        tau_perp_2 = rem_scale * jnp.sum(d2_all[k + r :])
        return u_val, tau_Q + tau_perp_1, tau_Q + tau_perp_2
    else:
        # Veto-1E: Unshared double-sampled Hutch++ (2k + 2r differentiable jets)
        V_all = map_sig(jnp.concatenate([Q_masked, W1, Q_masked, W2], axis=1))
        u_val, d2_all = directional_2jets_single(u_fn, x, V_all)
        tau_1 = jnp.sum(d2_all[:k]) + rem_scale * jnp.sum(d2_all[k : k + r])
        tau_2 = jnp.sum(d2_all[k + r : 2 * k + r]) + rem_scale * jnp.sum(d2_all[2 * k + r :])
        return u_val, tau_1, tau_2


def estimate_trace_deflated_stde_single(
    params,
    x: jax.Array,
    S: jax.Array,
    G1: jax.Array,
    G2: jax.Array,
    sigma: Optional[jax.Array] = None,
    u_apply: Callable = mlp_apply_scalar,
    use_householder: bool = False,
    stop_grad_Q: bool = True,
    shared_subspace: bool = True,
    asymmetric_half_backprop: bool = True,
    apply_sigma_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
    apply_sigma_T_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Full 3-stage Deflated-STDE single-point estimator."""
    Q_masked, r_eff = compute_deflation_subspace_single(
        params, x, S, sigma=sigma, u_apply=u_apply,
        use_householder=use_householder, stop_grad_Q=stop_grad_Q,
        apply_sigma_fn=apply_sigma_fn, apply_sigma_T_fn=apply_sigma_T_fn,
    )
    return estimate_trace_deflated_given_Q_single(
        params, x, Q_masked, r_eff, G1, G2, sigma=sigma, u_apply=u_apply,
        use_householder=use_householder, stop_grad_Q=stop_grad_Q,
        shared_subspace=shared_subspace,
        asymmetric_half_backprop=asymmetric_half_backprop,
        apply_sigma_fn=apply_sigma_fn,
    )


# ---------------------------------------------------------------------------
# Baselines: Official STDE (asymmetric/symmetric/single-sample), Veto-1A, Veto-1B (ExactFactor)
# ---------------------------------------------------------------------------

def estimate_trace_stde_single(
    params,
    x: jax.Array,
    G1: jax.Array,
    G2: Optional[jax.Array] = None,
    sigma: Optional[jax.Array] = None,
    u_apply: Callable = mlp_apply_scalar,
    orthogonalize: bool = False,
    rademacher: bool = False,
    asymmetric_half_backprop: bool = True,
    single_sample: bool = False,
    apply_sigma_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """STDE (orthogonalize=False) or Veto-1A STDE-Orth (orthogonalize=True).

    Supports:
      - single_sample=True: STDE++ App. M single-sample (unbiased=False, loss = r1^2, m jets)
      - asymmetric_half_backprop=True: Official sail-sg/stde sg(r1)*r2 (m diff jets + m no_grad jets)
      - asymmetric_half_backprop=False: Symmetric r1*r2 (2m diff jets)
    """
    p, m = G1.shape
    dtype = x.dtype

    def prep_probes(G):
        if orthogonalize:
            return jax.lax.stop_gradient(cholqr2_fullrank(G)), jnp.array(float(p) / float(m), dtype=dtype)
        elif rademacher:
            W = jnp.where(G >= 0, jnp.array(1.0, dtype=dtype), jnp.array(-1.0, dtype=dtype))
            return W, jnp.array(1.0 / float(m), dtype=dtype)
        else:
            return G, jnp.array(1.0 / float(m), dtype=dtype)

    def map_sig(V):
        if apply_sigma_fn is not None:
            return apply_sigma_fn(V)
        return _apply_sigma(sigma, V)

    W1, scale = prep_probes(G1)
    u_fn = lambda z: u_apply(params, z)

    if single_sample:
        V1 = map_sig(W1)
        u_val, d2_1 = directional_2jets_single(u_fn, x, V1)
        tau_1 = scale * jnp.sum(d2_1)
        return u_val, tau_1, tau_1

    assert G2 is not None
    W2, _ = prep_probes(G2)

    if asymmetric_half_backprop:
        # Official sail-sg/stde: backprop ONLY through copy 2 (m diff jets), copy 1 inside stop_gradient!
        V2 = map_sig(W2)
        u_val, d2_2 = directional_2jets_single(u_fn, x, V2)
        tau_2 = scale * jnp.sum(d2_2)

        params_sg = jax.lax.stop_gradient(params)
        u_sg = lambda z: u_apply(params_sg, z)
        V1_sg = jax.lax.stop_gradient(map_sig(W1))
        _, d2_1 = directional_2jets_single(u_sg, x, V1_sg)
        tau_1 = jax.lax.stop_gradient(scale * jnp.sum(d2_1))
        return u_val, tau_1, tau_2
    else:
        V_all = map_sig(jnp.concatenate([W1, W2], axis=1))
        u_val, d2_all = directional_2jets_single(u_fn, x, V_all)
        tau_1 = scale * jnp.sum(d2_all[:m])
        tau_2 = scale * jnp.sum(d2_all[m:])
        return u_val, tau_1, tau_2


def estimate_trace_exact_factor_imp_sparse_single(
    params,
    x: jax.Array,
    exact_factors: jax.Array,
    diag_weights: jax.Array,
    idx1: jax.Array,
    idx2: jax.Array,
    u_apply: Callable = mlp_apply_scalar,
    asymmetric_half_backprop: bool = True,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """True Veto-1B Steelman (External Review #38): ExactFactor + Importance-Weighted Sparse STDE (STDE++ Eq. 10).

    For known factor-model diffusion A(x) = F F^T + diag(w), where F has shape (d, k_f)
    and w >= 0 has shape (d,):
      - Evaluates Tr(F^T nabla^2 u F) EXACTLY in k_f 2-jets (0 HVP, 0 QR!)
      - Evaluates Tr(diag(w) nabla^2 u) via importance-weighted coordinate sampling:
        p_j = w_j / sum(w), estimator = (sum(w) / r) * sum_{l=1}^r e_{idx_l}^T nabla^2 u e_{idx_l}
      - Shared deterministic exact_factors + asymmetric half-backprop 2 * sg(r1) * r2!
    """
    d, k_f = exact_factors.shape
    r = idx1.shape[0]
    dtype = x.dtype
    w_sum = jnp.sum(diag_weights)
    rem_scale = w_sum / jnp.array(float(r), dtype=dtype)

    E1 = jax.nn.one_hot(idx1, d, dtype=dtype).T  # (d, r)
    E2 = jax.nn.one_hot(idx2, d, dtype=dtype).T  # (d, r)
    u_fn = lambda z: u_apply(params, z)

    if asymmetric_half_backprop:
        V_diff = jnp.concatenate([exact_factors, E2], axis=1)  # (d, k_f + r)
        u_val, d2_diff = directional_2jets_single(u_fn, x, V_diff)
        tau_F = jnp.sum(d2_diff[:k_f])
        tau_rem_2 = rem_scale * jnp.sum(d2_diff[k_f:])

        params_sg = jax.lax.stop_gradient(params)
        u_sg = lambda z: u_apply(params_sg, z)
        _, d2_1 = directional_2jets_single(u_sg, x, jax.lax.stop_gradient(E1))
        tau_rem_1 = jax.lax.stop_gradient(rem_scale * jnp.sum(d2_1))
        return u_val, jax.lax.stop_gradient(tau_F) + tau_rem_1, tau_F + tau_rem_2
    else:
        V_all = jnp.concatenate([exact_factors, E1, E2], axis=1)
        u_val, d2_all = directional_2jets_single(u_fn, x, V_all)
        tau_F = jnp.sum(d2_all[:k_f])
        tau_rem_1 = rem_scale * jnp.sum(d2_all[k_f : k_f + r])
        tau_rem_2 = rem_scale * jnp.sum(d2_all[k_f + r :])
        return u_val, tau_F + tau_rem_1, tau_F + tau_rem_2


def estimate_trace_a_only_deflated_single(
    params,
    x: jax.Array,
    S: jax.Array,
    G1: jax.Array,
    G2: jax.Array,
    sigma: Optional[jax.Array] = None,
    u_apply: Callable = mlp_apply_scalar,
    asymmetric_half_backprop: bool = True,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Veto-1B (General dense A(x)): A(x)-Only Subspace Deflation (sketches sigma^T sigma, ignoring nabla^2 u)."""
    if sigma is None:
        # When A(x) = I_d, sketching A(x) gives Y_A = S (pure random subspace!).
        Y_A = S
    else:
        sig_sg = jax.lax.stop_gradient(sigma)
        Y_A = sig_sg.T @ (sig_sg @ S)
    Q_masked, _, r_eff = shifted_cholqr3_eigh(Y_A)
    Q_masked = jax.lax.stop_gradient(Q_masked)
    r_eff = jax.lax.stop_gradient(r_eff)
    return estimate_trace_deflated_given_Q_single(
        params, x, Q_masked, r_eff, G1, G2, sigma=sigma, u_apply=u_apply,
        use_householder=False, stop_grad_Q=True, shared_subspace=True,
        asymmetric_half_backprop=asymmetric_half_backprop,
    )
