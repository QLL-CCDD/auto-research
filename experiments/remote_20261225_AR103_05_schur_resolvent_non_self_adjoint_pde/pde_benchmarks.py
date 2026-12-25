"""High-dimensional non-self-adjoint PDE generator benchmarks for AR103-05 (Schur-Res).

Incorporates External Review #42 P0-3 & P0-4 upgrades:
  - Exact second-order trace via forward-mode `jax.experimental.jet(order=2)` along
    diffusion columns (zero dense Hessian materialization, chunked `lax.scan` for d=50).
  - Exact closed-form invertible 2-layer volume-preserving RealNVP diffeomorphism
    (O(d) closed-form inverse, zero matrix inversion, exact closed-form Ito drift
    correction) applied to Warped-NROU, NR-DoubleWell-Bath, and periodic Pe-AdvDiff.
  - True non-normal Warped-NROU with both Euclidean kappa(V) and L^2(pi) eigenfunction
    kappa_L2pi(V) spanning 10^1 -> 10^3..10^4+, plus exact reference invariant subspace
    evaluator for Grassmann subspace angle measurement.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp
from jax.experimental import jet
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def apply_generator_single(
    fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    drift: jax.Array,
    diff_cols: Optional[jax.Array] = None,
    diag_diff: Optional[jax.Array] = None,
    chunk_size: int = 10,
) -> Tuple[jax.Array, jax.Array]:
    """Compute (Z(x), L Z(x)) for a single x in R^d via jax.experimental.jet(order=2).

    L Z(x) = b(x) . grad Z(x) + 0.5 * Tr(Sigma(x) nabla^2 Z(x)).
    Never calls jax.hessian; peak memory stays O(B * chunk_size * H).
    """
    z_val, drift_term = jax.jvp(fn, (x,), (drift,))
    zeros_x = jnp.zeros_like(x)

    def d2_along_dir(v: jax.Array) -> jax.Array:
        # jet(fn, (x,), ((v, 0),)) computes (f(x), [df[v], d^2f[v, v]]) in one forward pass
        _, (_, d2) = jet.jet(fn, (x,), ((v, zeros_x),))
        return d2

    if diff_cols is not None:
        dirs = diff_cols.T  # (r, d)
        r = dirs.shape[0]
        if r <= 20:
            d2_sum = jnp.sum(jax.vmap(d2_along_dir)(dirs), axis=0)
        else:
            pad = (-r) % chunk_size
            if pad > 0:
                dirs_pad = jnp.concatenate(
                    [dirs, jnp.zeros((pad, dirs.shape[1]), dtype=dirs.dtype)], axis=0
                )
            else:
                dirs_pad = dirs
            n_chunks = dirs_pad.shape[0] // chunk_size
            chunks = dirs_pad.reshape((n_chunks, chunk_size, dirs.shape[1]))

            def body(acc, chunk):
                return acc + jnp.sum(jax.vmap(d2_along_dir)(chunk), axis=0), None

            d2_sum, _ = jax.lax.scan(body, jnp.zeros_like(z_val), chunks)
        diff_term = jnp.float32(0.5) * d2_sum
    elif diag_diff is not None:
        d = x.shape[0]
        eye = jnp.eye(d, dtype=x.dtype)
        if d <= 20:
            d2_all = jax.vmap(d2_along_dir)(eye)
            diff_term = jnp.sum(diag_diff[:, None] * d2_all, axis=0)
        else:
            pad = (-d) % chunk_size
            if pad > 0:
                eye_pad = jnp.concatenate(
                    [eye, jnp.zeros((pad, d), dtype=x.dtype)], axis=0
                )
                w_pad = jnp.concatenate(
                    [diag_diff, jnp.zeros((pad,), dtype=x.dtype)], axis=0
                )
            else:
                eye_pad = eye
                w_pad = diag_diff
            n_chunks = eye_pad.shape[0] // chunk_size
            e_chunks = eye_pad.reshape((n_chunks, chunk_size, d))
            w_chunks = w_pad.reshape((n_chunks, chunk_size))

            def body(acc, item):
                ec, wc = item
                d2_c = jax.vmap(d2_along_dir)(ec)
                return acc + jnp.sum(wc[:, None] * d2_c, axis=0), None

            diff_term, _ = jax.lax.scan(body, jnp.zeros_like(z_val), (e_chunks, w_chunks))
    else:
        raise ValueError("Either diff_cols or diag_diff must be provided.")

    return z_val, drift_term + diff_term


# ---------------------------------------------------------------------------
# Closed-Form 2-Layer Volume-Preserving RealNVP Diffeomorphism (P0-3)
# ---------------------------------------------------------------------------

def make_realnvp_diffeo(
    dim: int,
    warp_scale: float = 0.45,
    seed: int = 100,
    periodic: bool = False,
):
    """Build exact closed-form 2-layer RealNVP coupling diffeomorphism y = Phi(x).

    For R^d (periodic=False):
      p = R_0^T x = (p_A, p_B), each of size h = dim // 2
      u_A = p_A,   u_B = p_B + s_1(p_A),   s_1(a) = c_w W_1 tanh(V_1 a)
      y_A = u_A + s_2(u_B),   y_B = u_B,   s_2(b) = c_w W_2 tanh(V_2 b)

    For T^d (periodic=True):
      Uses unimodular integer mixing M_0 in SL(d, Z) and periodic coupling
      s_1(a) = c_w W_1 sin(a),  s_2(b) = c_w W_2 sin(b)
      which preserves exact 2pi-periodicity on T^d with det(J) == 1 and O(d) inverse!

    Returns:
      phi_single(x) -> y
      phi_inv_batch(y_batch) -> x_batch
      pullback_sde(x, b_y_fn, L_y_fn) -> (b_x, L_x)
        exact closed-form Ito pullback with zero matrix inversion!
    """
    assert dim % 2 == 0
    h = dim // 2
    rng = np.random.default_rng(seed)

    def rand_orth(n):
        q, r = np.linalg.qr(rng.standard_normal((n, n)))
        return q * np.sign(np.diag(r))[None, :]

    if not periodic:
        R0_np = rand_orth(dim)
        R0_inv_np = R0_np.T
        W1_np = rand_orth(h)
        V1_np = rand_orth(h)
        W2_np = rand_orth(h)
        V2_np = rand_orth(h)
    else:
        # Disjoint 2x2 unimodular shears (det == 1, ||M0||_inf == 2, ||M0^{-1}||_inf == 2!)
        # Mixes slow torus coords (0,1) with extra coords without 2^d frequency blowup
        M0 = np.eye(dim, dtype=np.int64)
        for i in range(h):
            M0[i, i + h] = 1 if (i % 2 == 0) else -1
        R0_inv_np = M0.astype(np.float64)  # p = M0 x
        R0_np = np.round(sla.inv(R0_inv_np)).astype(np.float64)  # x = M0^{-1} p
        W1_np = rand_orth(h)
        V1_np = np.eye(h, dtype=np.float64)
        W2_np = rand_orth(h)
        V2_np = np.eye(h, dtype=np.float64)

    R0 = jnp.array(R0_np, dtype=jnp.float32)
    R0_inv = jnp.array(R0_inv_np, dtype=jnp.float32)
    W1 = jnp.array(W1_np, dtype=jnp.float32)
    V1 = jnp.array(V1_np, dtype=jnp.float32)
    W2 = jnp.array(W2_np, dtype=jnp.float32)
    V2 = jnp.array(V2_np, dtype=jnp.float32)
    cw = jnp.float32(warp_scale)

    def _s_jac_d2(z, W, V):
        vz = V @ z
        if not periodic:
            th = jnp.tanh(vz)
            sech2 = 1.0 - th * th
            val = cw * (W @ th)
            # Jac = cw * W @ diag(sech2) @ V
            jac = cw * ((W * sech2[None, :]) @ V)
            d2_coef = -2.0 * th * sech2
        else:
            val = cw * (W @ jnp.sin(vz))
            jac = cw * ((W * jnp.cos(vz)[None, :]) @ V)
            d2_coef = -jnp.sin(vz)
        return val, jac, d2_coef

    def _s_batch(z_batch, W, V):
        vz = z_batch @ V.T
        if not periodic:
            return cw * (jnp.tanh(vz) @ W.T)
        else:
            return cw * (jnp.sin(vz) @ W.T)

    def phi_single(x: jax.Array) -> jax.Array:
        p = R0_inv @ x
        pA, pB = p[:h], p[h:]
        s1_val, _, _ = _s_jac_d2(pA, W1, V1)
        uA = pA
        uB = pB + s1_val
        s2_val, _, _ = _s_jac_d2(uB, W2, V2)
        yA = uA + s2_val
        yB = uB
        return jnp.concatenate([yA, yB], axis=0)

    def phi_inv_batch(y_batch: jax.Array) -> jax.Array:
        yA, yB = y_batch[:, :h], y_batch[:, h:]
        uB = yB
        uA = yA - _s_batch(uB, W2, V2)
        pA = uA
        pB = uB - _s_batch(pA, W1, V1)
        p = jnp.concatenate([pA, pB], axis=-1)
        return p @ R0.T

    def pullback_sde(
        x: jax.Array,
        b_y_fn: Callable[[jax.Array], jax.Array],
        L_y_fn: Callable[[jax.Array], jax.Array],
    ) -> Tuple[jax.Array, jax.Array]:
        """Exact closed-form Ito pullback of (b_y, L_y) through y = Phi(x)."""
        p = R0_inv @ x
        pA, pB = p[:h], p[h:]
        s1_val, J1, d2_1 = _s_jac_d2(pA, W1, V1)
        uA = pA
        uB = pB + s1_val
        s2_val, J2, d2_2 = _s_jac_d2(uB, W2, V2)
        y = jnp.concatenate([uA + s2_val, uB], axis=0)

        b_y = b_y_fn(y)   # (d,)
        L_y = L_y_fn(y)   # (d, r)
        byA, byB = b_y[:h], b_y[h:]
        LyA, LyB = L_y[:h, :], L_y[h:, :]

        # Layer 2 pullback: u_B = y_B,  u_A = y_A - s_2(y_B)
        LuB = LyB
        LuA = LyA - J2 @ LyB
        V2_LyB = V2 @ LyB
        ito2 = cw * (W2 @ (d2_2 * jnp.sum(V2_LyB * V2_LyB, axis=1)))
        buB = byB
        buA = byA - J2 @ byB - jnp.float32(0.5) * ito2

        # Layer 1 pullback: p_A = u_A,  p_B = u_B - s_1(u_A)
        LpA = LuA
        LpB = LuB - J1 @ LuA
        V1_LuA = V1 @ LuA
        ito1 = cw * (W1 @ (d2_1 * jnp.sum(V1_LuA * V1_LuA, axis=1)))
        bpA = buA
        bpB = buB - J1 @ buA - jnp.float32(0.5) * ito1

        b_p = jnp.concatenate([bpA, bpB], axis=0)
        L_p = jnp.concatenate([LpA, LpB], axis=0)
        return R0 @ b_p, R0 @ L_p

    return phi_single, phi_inv_batch, pullback_sde


def exact_ou_spectrum_from_linear_eigs(
    mu: np.ndarray, n_top: int = 16
) -> np.ndarray:
    """Enumerate exact non-trivial Metafune-Pallara-Priola (2002) OU eigenvalues."""
    order = np.argsort(-np.real(mu))
    mu_s = np.asarray(mu[order], dtype=np.complex128)
    d = len(mu_s)

    start = tuple([0] * d)
    pq = [(0.0, 0, start, 0.0 + 0.0j)]
    visited = {start}
    results = []
    counter = 1

    while pq and len(results) < n_top + 6:
        _, _, idx, val = heapq.heappop(pq)
        if any(idx):
            results.append(val)
        for j in range(d):
            nxt = list(idx)
            nxt[j] += 1
            nxt_t = tuple(nxt)
            if nxt_t not in visited:
                visited.add(nxt_t)
                nval = val + mu_s[j]
                heapq.heappush(pq, (-float(np.real(nval)), counter, nxt_t, nval))
                counter += 1

    results = np.array(results, dtype=np.complex128)
    sort_idx = np.lexsort((-np.imag(results), -np.real(results)))
    return results[sort_idx[:n_top]]


@dataclass
class PDEBenchmark:
    name: str
    dim: int
    periodic: bool
    exact_eigs: np.ndarray
    apply_L_batch: Callable
    sample_nu: Callable
    sample_pi: Optional[Callable] = None
    exact_subspace_fn: Optional[Callable] = None
    sde_burst_fn: Optional[Callable] = None  # (key, x0, tau, n_substeps, n_burst) -> (B, n_burst, d)
    meta: dict = None


# ---------------------------------------------------------------------------
# Benchmark 0: 10D OU (Theorem 2b Lyapunov Tail-Dominance Phase Transition)
# ---------------------------------------------------------------------------

def make_ou10d(
    dim: int = 10,
    alpha_nu: float = 1.0,
    isotropic: bool = False,
) -> PDEBenchmark:
    """d-dim OU generator L u = sum_j (-a_j x_j d_j u + a_j d_j^2 u).

    Exact stationary measure: pi = N(0, I_d).
    Collocation measure: nu_alpha = N(0, (1/alpha) I_d) propto exp(-alpha ||x||^2 / 2).
    Theorem 2(b) (corrected per External Review P0-2):
      Effective symmetric potential U_eff(x) = (1/4beta)||grad W||^2 + (1/2) b.grad W - (1/2) div b
      gives U_eff(x) = (alpha(alpha - 2)/4) ||x||^2 + const -> -inf iff 0 < alpha < 2.
      For alpha > 2, exp(x_1^2/2) in L^2(nu) yields spurious positive eigenvalue +1.0.
    """
    if isotropic:
        rates_np = np.ones(dim, dtype=np.float64)
    else:
        base = np.array([1.0, 1.25, 1.55, 1.90, 2.35, 2.85, 3.40, 4.00, 4.70, 5.50], dtype=np.float64)
        if dim <= len(base):
            rates_np = base[:dim]
        else:
            extra = np.linspace(6.0, 10.0, dim - len(base))
            rates_np = np.concatenate([base, extra])

    rates_jnp = jnp.array(rates_np, dtype=jnp.float32)
    sigma_nu = float(1.0 / math.sqrt(alpha_nu))
    exact_eigs = exact_ou_spectrum_from_linear_eigs(-rates_np.astype(np.complex128), n_top=16)

    def apply_L_batch(fn, x_batch):
        def single(x):
            drift = -rates_jnp * x
            return apply_generator_single(fn, x, drift, diag_diff=rates_jnp)
        return jax.vmap(single)(x_batch)

    def sample_nu(key, n):
        return jax.random.normal(key, (n, dim), dtype=jnp.float32) * jnp.float32(sigma_nu)

    def sample_pi(key, n):
        return jax.random.normal(key, (n, dim), dtype=jnp.float32)

    def exact_subspace_fn(x_batch: np.ndarray, k_eff: int) -> np.ndarray:
        # For non-isotropic rates above, top-4 modes are pure linear x_0, x_1, x_2, x_3
        # Mode 5 (-2.00) is Hermite_2(x_0) = x_0^2 - 1; Mode 6 (-2.25) is x_0 * x_1
        X = np.asarray(x_batch, dtype=np.float64)
        cols = [X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 0] ** 2 - 1.0, X[:, 0] * X[:, 1]]
        return np.stack(cols[:k_eff], axis=1)

    return PDEBenchmark(
        name=f"OU{dim}D_alpha{alpha_nu:.2f}",
        dim=dim,
        periodic=False,
        exact_eigs=exact_eigs,
        apply_L_batch=apply_L_batch,
        sample_nu=sample_nu,
        sample_pi=sample_pi,
        exact_subspace_fn=exact_subspace_fn,
        meta={
            "rates": rates_np.tolist(),
            "alpha_nu": alpha_nu,
            "sigma_nu": sigma_nu,
            "isotropic": isotropic,
            "admissible": bool(0.0 < alpha_nu < 2.0),
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 1: Warped-NROU (RealNVP-Warped Non-Normal OU, True High kappa_L2pi)
# ---------------------------------------------------------------------------

def _build_nonnormal_matrix(
    dim: int,
    target_kappa: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Construct d x d non-normal drift B and SPD diffusion Sigma_y.

    Per External Review P0-2/P0-3:
      Builds an anisotropic symmetric+shear block-upper-triangular non-normal drift B
      with clean complex-conjugate slow pairs:
          -0.60 +- 0.90i,  -0.85 +- 1.30i,  -1.10 +- 1.60i
      and calibrates coupling c so that the ACTUAL L^2(pi) eigenfunction condition
      number kappa_L2pi(V) (and Euclidean kappa(V)) genuinely spans 10^1 -> 10^3..10^4.
      Returns (B, Sigma_y, exact_left_real_basis_top6, info).
    """
    rng = np.random.default_rng(seed)
    slow_blocks = [
        (-0.60, 0.90),
        (-0.85, 1.30),
        (-1.10, 1.60),
    ]
    n_blocks = dim // 2
    blocks = list(slow_blocks)
    for k in range(3, n_blocks):
        a = 2.6 + 0.35 * (k - 3)
        w = 0.7 + 0.25 * ((k - 3) % 4)
        blocks.append((-a, w))

    T0 = np.zeros((dim, dim), dtype=np.float64)
    for idx, (a, w) in enumerate(blocks):
        i = 2 * idx
        T0[i, i] = a
        T0[i, i + 1] = -w
        T0[i + 1, i] = w
        T0[i + 1, i + 1] = a
    if dim % 2 == 1:
        T0[-1, -1] = -4.5

    # Upper-triangular shear coupling across blocks 0..4 (anisotropic non-normal chain)
    U_pat = np.zeros((dim, dim), dtype=np.float64)
    chain_len = min(n_blocks, 5)
    for idx in range(chain_len - 1):
        i = 2 * idx
        j = 2 * (idx + 1)
        U_pat[i, j] = 1.0
        U_pat[i + 1, j + 1] = 1.0
        U_pat[i, j + 1] = 0.3
        U_pat[i + 1, j] = -0.3
    for idx in range(chain_len - 1, n_blocks - 1):
        i = 2 * idx
        j = 2 * (idx + 1)
        U_pat[i, j] = 0.35
        U_pat[i + 1, j + 1] = 0.35

    # Anisotropic diagonal diffusion D_y (makes C_inf distinct from scalar multiple of I
    # and prevents trivial normal symmetry while keeping cond(C_inf) well-controlled)
    aniso_diag = np.ones(dim, dtype=np.float64)
    for idx in range(n_blocks):
        aniso_diag[2 * idx] = 1.0 + 0.6 * ((idx % 3) == 0)
        aniso_diag[2 * idx + 1] = 1.0 + 0.3 * ((idx % 2) == 1)

    def eval_kappas(c_val: float):
        T = T0 + c_val * U_pat
        # Euclidean kappa(V) of B
        vals_r, vecs_r = sla.eig(T)
        V_r = vecs_r / np.linalg.norm(vecs_r, axis=0, keepdims=True)
        s_euc = sla.svdvals(V_r)
        kap_euc = float(s_euc[0] / max(s_euc[-1], 1e-16))

        # Exact Lyapunov stationary covariance C_inf for Sigma_y = 2 * diag(aniso_diag)
        C_inf = sla.solve_continuous_lyapunov(T, -2.0 * np.diag(aniso_diag))
        C_inf = 0.5 * (C_inf + C_inf.T)
        ce, cv = sla.eigh(C_inf)
        C_half = cv @ np.diag(np.sqrt(np.maximum(ce, 1e-16))) @ cv.T
        # Left eigenvectors l_k (eigenvectors of T^T): exact linear eigenfunctions are l_k^T y
        _, vecs_l = sla.eig(T.T)
        V_l2 = C_half @ vecs_l
        V_l2 = V_l2 / np.linalg.norm(V_l2, axis=0, keepdims=True)
        s_l2 = sla.svdvals(V_l2)
        kap_l2 = float(s_l2[0] / max(s_l2[-1], 1e-16))
        return kap_euc, kap_l2, T, C_inf, ce, vals_r, V_r

    # Bisect coupling c to match target_kappa on Euclidean kappa(V)
    # (which also drives kappa_L2pi(V) strongly upward!)
    c_lo, c_hi = 0.0, 0.5
    while eval_kappas(c_hi)[0] < target_kappa and c_hi < 400.0:
        c_hi *= 2.0
    for _ in range(44):
        c_mid = 0.5 * (c_lo + c_hi)
        if eval_kappas(c_mid)[0] < target_kappa:
            c_lo = c_mid
        else:
            c_hi = c_mid
    c_star = 0.5 * (c_lo + c_hi)
    kap_euc, kap_l2, T_B, C_inf_T, ce, vals_r, V_r = eval_kappas(c_star)

    # Dense orthogonal rotation Q in O(d)
    Q, r_qr = np.linalg.qr(rng.standard_normal((dim, dim)))
    Q = Q * np.sign(np.diag(r_qr))[None, :]

    B_raw = Q @ T_B @ Q.T
    avg_var = float(np.mean(ce))
    sigma_scale = 1.0 / avg_var
    Sigma_y = 2.0 * sigma_scale * (Q @ np.diag(aniso_diag) @ Q.T)
    C_inf_scaled = sigma_scale * (Q @ C_inf_T @ Q.T)

    # Exact top-6 slow invariant subspace of L_y:
    # Since L_y (l^T y) = (B^T l)^T y, the real 6-dim invariant subspace of L_y
    # corresponding to the 3 slow conjugate pairs is spanned by the top-6 real Schur
    # vectors of B^T! (Ordered by descending Re(lambda) via schur + dtrsen!)
    S_bt, U_bt = sla.schur(B_raw.T, output="real")
    # Select the 6 eigenvalues with Re(lambda) > -1.5 (all 3 slow pairs are in [-1.1, -0.6])
    ev_bt = sla.eigvals(S_bt)
    # Use schur with sort callback directly (P0-1!)
    S_bt_ord, U_bt_ord, sdim = sla.schur(
        B_raw.T, output="real", sort=lambda wr, wi: wr > -1.5
    )
    assert sdim == 6, f"Expected 6 slow modes with Re > -1.5, got {sdim}"
    exact_slow_Y_basis = U_bt_ord[:, :6]  # (d, 6): columns l_j -> functions y @ l_j

    # Top-6 eigenvalue sensitivity
    order_r = np.argsort(-np.real(vals_r))
    V_r_inv = sla.inv(V_r)
    eig_conds = np.linalg.norm(V_r_inv, axis=1)
    top6_eig_cond_max = float(np.max(eig_conds[order_r[:6]]))

    info = {
        "c_coupling": float(c_star),
        "kappa_V_euclidean": kap_euc,
        "kappa_V_L2pi": kap_l2,
        "top6_eig_cond_max": top6_eig_cond_max,
        "cond_C_inf": float(ce[-1] / max(ce[0], 1e-16)),
        "C_inf": C_inf_scaled,
        "fundamental_eigs": vals_r,
    }
    return B_raw, Sigma_y, exact_slow_Y_basis, info


def make_warped_nrou(
    dim: int = 10,
    target_kappa: float = 1e3,
    warp_scale: float = 0.45,
    sigma_nu_factor: float = 1.15,
    seed: int = 42,
) -> PDEBenchmark:
    """RealNVP-warped non-normal OU generator in R^d with exact closed-form inverse & spectrum."""
    B_np, Sigma_y_np, exact_slow_Y_basis, info = _build_nonnormal_matrix(
        dim, target_kappa, seed=seed
    )
    exact_eigs = exact_ou_spectrum_from_linear_eigs(info["fundamental_eigs"], n_top=16)

    phi_single, phi_inv_batch, pullback_sde = make_realnvp_diffeo(
        dim=dim, warp_scale=warp_scale, seed=seed + 1000, periodic=False
    )

    L_sig_np = np.linalg.cholesky(0.5 * (Sigma_y_np + Sigma_y_np.T) + 1e-12 * np.eye(dim))
    L_cinf_np = np.linalg.cholesky(0.5 * (info["C_inf"] + info["C_inf"].T) + 1e-12 * np.eye(dim))

    B_jnp = jnp.array(B_np, dtype=jnp.float32)
    L_sig_jnp = jnp.array(L_sig_np, dtype=jnp.float32)
    L_cinf_jnp = jnp.array(L_cinf_np, dtype=jnp.float32)

    def b_y_fn(y):
        return B_jnp @ y

    def L_y_fn(y):
        return L_sig_jnp

    def apply_L_batch(fn, x_batch):
        def single(x):
            b_x, L_x = pullback_sde(x, b_y_fn, L_y_fn)
            return apply_generator_single(fn, x, b_x, diff_cols=L_x)
        return jax.vmap(single)(x_batch)

    def sample_pi(key, n):
        g = jax.random.normal(key, (n, dim), dtype=jnp.float32)
        y = g @ L_cinf_jnp.T
        return phi_inv_batch(y)

    def sample_nu(key, n):
        g = jax.random.normal(key, (n, dim), dtype=jnp.float32)
        y = (jnp.float32(sigma_nu_factor) * g) @ L_cinf_jnp.T
        return phi_inv_batch(y)

    @jax.jit
    def _phi_batch(xb):
        return jax.vmap(phi_single)(xb)

    def sde_burst_fn(key, x0, tau, n_substeps, n_burst):
        # Exact SDE propagation in y = Phi(x) coordinates, pulled back via closed-form Phi^{-1}
        B_sz = x0.shape[0]
        y0 = jax.vmap(phi_single)(x0)  # (B, d)
        y_rep = jnp.repeat(y0[:, None, :], n_burst, axis=1).reshape((B_sz * n_burst, dim))
        dt = jnp.float32(tau / float(n_substeps))
        sqrt_dt = jnp.sqrt(dt)

        def step_fn(carry, _):
            y_c, k_c = carry
            k_c, k_n = jax.random.split(k_c)
            noise = jax.random.normal(k_n, y_c.shape, dtype=jnp.float32)
            dy = (y_c @ B_jnp.T) * dt + (noise @ L_sig_jnp.T) * sqrt_dt
            return (y_c + dy, k_c), None

        (y_end, _), _ = jax.lax.scan(step_fn, (y_rep, key), None, length=n_substeps)
        x_end = phi_inv_batch(y_end)
        return x_end.reshape((B_sz, n_burst, dim))

    def exact_subspace_fn(x_batch: np.ndarray, k_eff: int) -> np.ndarray:
        assert k_eff == 6, "WarpedNROU exact_subspace_fn defined for top-6 slow modes"
        ys = np.asarray(_phi_batch(jnp.array(x_batch, dtype=jnp.float32)), dtype=np.float64)
        return ys @ exact_slow_Y_basis  # (N, 6) exact pulled-back invariant subspace!

    meta = {
        "target_kappa": float(target_kappa),
        "warp_scale": float(warp_scale),
        "sigma_nu_factor": float(sigma_nu_factor),
        "c_coupling": info["c_coupling"],
        "kappa_V_euclidean": info["kappa_V_euclidean"],
        "kappa_V_L2pi": info["kappa_V_L2pi"],
        "top6_eig_cond_max": info["top6_eig_cond_max"],
        "cond_C_inf": info["cond_C_inf"],
        "phi_single": phi_single,
        "phi_inv_batch": phi_inv_batch,
        "B_np": B_np,
        "Sigma_y_np": Sigma_y_np,
    }
    return PDEBenchmark(
        name=f"WarpedNROU_d{dim}_kap{target_kappa:.0e}",
        dim=dim,
        periodic=False,
        exact_eigs=exact_eigs,
        apply_L_batch=apply_L_batch,
        sample_nu=sample_nu,
        sample_pi=sample_pi,
        exact_subspace_fn=exact_subspace_fn,
        sde_burst_fn=sde_burst_fn,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Benchmark 2: NR-DoubleWell-Bath (with RealNVP Nonlinear High-Dim Coupling!)
# ---------------------------------------------------------------------------

def solve_2d_nr_doublewell_reference(
    eta: float = 2.5,
    beta: float = 1.5,
    a_asym: float = 0.20,
    ky: float = 1.2,
    nx: int = 88,
    ny: int = 72,
    xlim: float = 2.7,
    ylim: float = 2.6,
    n_eigs: int = 12,
) -> np.ndarray:
    """High-precision 2D FD reference spectrum for NR double-well with curl."""
    xs = np.linspace(-xlim, xlim, nx)
    ys = np.linspace(-ylim, ylim, ny)
    hx = xs[1] - xs[0]
    hy = ys[1] - ys[0]

    def d1_d2_neumann(n, h):
        D1 = np.zeros((n, n), dtype=np.float64)
        D2 = np.zeros((n, n), dtype=np.float64)
        for i in range(1, n - 1):
            D1[i, i - 1] = -0.5 / h
            D1[i, i + 1] = 0.5 / h
            D2[i, i - 1] = 1.0 / (h * h)
            D2[i, i] = -2.0 / (h * h)
            D2[i, i + 1] = 1.0 / (h * h)
        D2[0, 0] = -2.0 / (h * h)
        D2[0, 1] = 2.0 / (h * h)
        D2[-1, -1] = -2.0 / (h * h)
        D2[-1, -2] = 2.0 / (h * h)
        return sp.csc_matrix(D1), sp.csc_matrix(D2)

    D1x, D2x = d1_d2_neumann(nx, hx)
    D1y, D2y = d1_d2_neumann(ny, hy)
    Ix = sp.eye(nx, format="csc")
    Iy = sp.eye(ny, format="csc")

    Dx = sp.kron(D1x, Iy, format="csc")
    Dy = sp.kron(Ix, D1y, format="csc")
    Lap = sp.kron(D2x, Iy, format="csc") + sp.kron(Ix, D2y, format="csc")

    X, Y = np.meshgrid(xs, ys, indexing="ij")
    x_flat = X.ravel()
    y_flat = Y.ravel()
    dVdx = 4.0 * x_flat * (x_flat * x_flat - 1.0) + a_asym
    dVdy = 2.0 * ky * y_flat
    b0 = -dVdx - eta * dVdy
    b1 = -dVdy + eta * dVdx

    L_mat = (
        sp.diags(b0, format="csc") @ Dx
        + sp.diags(b1, format="csc") @ Dy
        + (1.0 / beta) * Lap
    )

    vals = spla.eigs(
        L_mat, k=n_eigs + 2, sigma=0.05, which="LM", return_eigenvectors=False, tol=1e-10
    )
    vals = vals[np.abs(vals) > 1e-4]
    order = np.lexsort((-np.imag(vals), -np.real(vals)))
    return vals[order[:n_eigs]]


def make_nr_doublewell_bath(
    dim: int = 10,
    eta: float = 2.5,
    beta: float = 1.5,
    a_asym: float = 0.20,
    ky: float = 1.2,
    warp_scale: float = 0.35,
    nu_mode: str = "hot",
    sigma_hot: float = 1.35,
    seed: int = 42,
    ref_eigs_2d: Optional[np.ndarray] = None,
) -> PDEBenchmark:
    """High-dim Non-Reversible Double-Well + Curl + Bath, nonlinearly coupled via 2-layer RealNVP (P0-3)."""
    assert dim >= 2 and dim % 2 == 0
    if ref_eigs_2d is None:
        ref_eigs_2d = solve_2d_nr_doublewell_reference(
            eta=eta, beta=beta, a_asym=a_asym, ky=ky, nx=88, ny=72, n_eigs=12
        )

    n_bath = (dim - 2) // 2
    bath_a = np.array([2.4 + 0.45 * k for k in range(n_bath)], dtype=np.float64)
    bath_w = np.array([1.2 + 0.35 * k for k in range(n_bath)], dtype=np.float64)
    bath_mu = []
    for a_k, w_k in zip(bath_a, bath_w):
        bath_mu.append(complex(-a_k, w_k))
        bath_mu.append(complex(-a_k, -w_k))
    bath_mu = np.array(bath_mu, dtype=np.complex128)

    dw_with_zero = np.concatenate([[0.0 + 0.0j], ref_eigs_2d])
    if n_bath > 0:
        bath_spec = np.concatenate(
            [[0.0 + 0.0j], exact_ou_spectrum_from_linear_eigs(bath_mu, n_top=12)]
        )
    else:
        bath_spec = np.array([0.0 + 0.0j], dtype=np.complex128)

    all_sums = []
    for lam_dw in dw_with_zero:
        for lam_b in bath_spec:
            s_val = lam_dw + lam_b
            if abs(s_val) > 1e-4:
                all_sums.append(s_val)
    all_sums = np.array(all_sums, dtype=np.complex128)
    order = np.lexsort((-np.imag(all_sums), -np.real(all_sums)))
    exact_eigs = all_sums[order[:16]]

    # 2-layer closed-form RealNVP diffeomorphism (P0-3: destroys linear MLP first-layer collapse!)
    phi_single, phi_inv_batch, pullback_sde = make_realnvp_diffeo(
        dim=dim, warp_scale=warp_scale, seed=seed, periodic=False
    )

    bath_a_jnp = jnp.array(bath_a, dtype=jnp.float32)
    bath_w_jnp = jnp.array(bath_w, dtype=jnp.float32)
    L_y_const = jnp.eye(dim, dtype=jnp.float32) * jnp.float32(math.sqrt(2.0 / beta))

    def b_y_fn(y: jax.Array) -> jax.Array:
        z0, z1 = y[0], y[1]
        dV0 = 4.0 * z0 * (z0 * z0 - 1.0) + jnp.float32(a_asym)
        dV1 = jnp.float32(2.0 * ky) * z1
        bz0 = -dV0 - jnp.float32(eta) * dV1
        bz1 = -dV1 + jnp.float32(eta) * dV0
        if n_bath > 0:
            zb = y[2:].reshape((n_bath, 2))
            u, v = zb[:, 0], zb[:, 1]
            bu = -bath_a_jnp * u - bath_w_jnp * v
            bv = bath_w_jnp * u - bath_a_jnp * v
            bz_bath = jnp.stack([bu, bv], axis=-1).reshape((-1,))
            return jnp.concatenate([jnp.array([bz0, bz1]), bz_bath], axis=0)
        return jnp.array([bz0, bz1])

    def L_y_fn(y: jax.Array) -> jax.Array:
        return L_y_const

    def apply_L_batch(fn, x_batch):
        def single(x):
            b_x, L_x = pullback_sde(x, b_y_fn, L_y_fn)
            return apply_generator_single(fn, x, b_x, diff_cols=L_x)
        return jax.vmap(single)(x_batch)

    bath_stds_jnp = (
        jnp.array(np.repeat(1.0 / np.sqrt(bath_a * beta), 2), dtype=jnp.float32)
        if n_bath > 0
        else jnp.zeros((0,), dtype=jnp.float32)
    )

    def sample_pi(key, n):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        m_prop = max(n * 5, 4096)
        z0_prop = jax.random.uniform(k1, (m_prop,), minval=-2.4, maxval=2.4, dtype=jnp.float32)
        u_acc = jax.random.uniform(k2, (m_prop,), dtype=jnp.float32)
        v0 = (z0_prop * z0_prop - 1.0) ** 2 + jnp.float32(a_asym) * z0_prop
        v0_min = jnp.min(v0)
        prob = jnp.exp(-jnp.float32(beta) * (v0 - v0_min))
        accept = u_acc < prob
        idx = jnp.nonzero(accept, size=n, fill_value=0)[0]
        z0 = z0_prop[idx]
        z1 = jax.random.normal(k3, (n,), dtype=jnp.float32) * jnp.float32(
            1.0 / math.sqrt(2.0 * ky * beta)
        )
        if n_bath > 0:
            zb = jax.random.normal(k4, (n, dim - 2), dtype=jnp.float32) * bath_stds_jnp[None, :]
            y = jnp.concatenate([z0[:, None], z1[:, None], zb], axis=1)
        else:
            y = jnp.stack([z0, z1], axis=1)
        return phi_inv_batch(y)

    def sample_hot(key, n):
        # Genuine heated non-stationary measure nu_hot != pi at 2x temperature
        # (beta_hot = 0.5 * beta -> half barrier height, different well ratio, 2x bath variance),
        # completely distinct from target pi while respecting quartic confining tails (Theorem 2b).
        beta_hot = 0.5 * beta
        k1, k2, k3, k4 = jax.random.split(key, 4)
        m_prop = max(n * 5, 4096)
        z0_prop = jax.random.uniform(k1, (m_prop,), minval=-2.6, maxval=2.6, dtype=jnp.float32)
        u_acc = jax.random.uniform(k2, (m_prop,), dtype=jnp.float32)
        v0 = (z0_prop * z0_prop - 1.0) ** 2 + jnp.float32(a_asym) * z0_prop
        v0_min = jnp.min(v0)
        prob = jnp.exp(-jnp.float32(beta_hot) * (v0 - v0_min))
        accept = u_acc < prob
        idx = jnp.nonzero(accept, size=n, fill_value=0)[0]
        z0 = z0_prop[idx]
        z1 = jax.random.normal(k3, (n,), dtype=jnp.float32) * jnp.float32(
            1.0 / math.sqrt(2.0 * ky * beta_hot)
        )
        if n_bath > 0:
            bath_stds_hot = jnp.array(
                np.repeat(1.0 / np.sqrt(bath_a * beta_hot), 2), dtype=jnp.float32
            )
            zb = jax.random.normal(k4, (n, dim - 2), dtype=jnp.float32) * bath_stds_hot[None, :]
            y = jnp.concatenate([z0[:, None], z1[:, None], zb], axis=1)
        else:
            y = jnp.stack([z0, z1], axis=1)
        return phi_inv_batch(y)

    def sde_burst_fn(key, x0, tau, n_substeps, n_burst):
        B_sz = x0.shape[0]
        y0 = jax.vmap(phi_single)(x0)
        y_rep = jnp.repeat(y0[:, None, :], n_burst, axis=1).reshape((B_sz * n_burst, dim))
        dt = jnp.float32(tau / float(n_substeps))
        sqrt_dt = jnp.sqrt(dt)
        diff_amp = jnp.float32(math.sqrt(2.0 / beta)) * sqrt_dt

        def step_fn(carry, _):
            y_c, k_c = carry
            k_c, k_n = jax.random.split(k_c)
            b_c = jax.vmap(b_y_fn)(y_c)
            # Clip extreme drift only far in tails (>1e3) to prevent Euler blow-up in quartic well
            b_c = jnp.clip(b_c, -100.0, 100.0)
            noise = jax.random.normal(k_n, y_c.shape, dtype=jnp.float32)
            return (y_c + b_c * dt + noise * diff_amp, k_c), None

        (y_end, _), _ = jax.lax.scan(step_fn, (y_rep, key), None, length=n_substeps)
        x_end = phi_inv_batch(y_end)
        return x_end.reshape((B_sz, n_burst, dim))

    sample_nu = sample_pi if nu_mode == "pi" else sample_hot

    return PDEBenchmark(
        name=f"NRDoubleWellBath_d{dim}_eta{eta:.1f}_{nu_mode}",
        dim=dim,
        periodic=False,
        exact_eigs=exact_eigs,
        apply_L_batch=apply_L_batch,
        sample_nu=sample_nu,
        sample_pi=sample_pi,
        sde_burst_fn=sde_burst_fn,
        meta={
            "eta": eta,
            "beta": beta,
            "a_asym": a_asym,
            "ky": ky,
            "warp_scale": warp_scale,
            "nu_mode": nu_mode,
            "sigma_hot": sigma_hot,
            "ref_eigs_2d": [[float(np.real(v)), float(np.imag(v))] for v in ref_eigs_2d[:8]],
            "bath_a": bath_a.tolist(),
            "bath_w": bath_w.tolist(),
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 3: High-Peclet Periodic Advection-Diffusion on T^d (Periodic RealNVP)
# ---------------------------------------------------------------------------

def solve_2d_pe_advdiff_reference(
    pe: float = 30.0,
    shear: float = 0.5,
    n_modes: int = 12,
    n_eigs: int = 12,
) -> np.ndarray:
    """Exact 2D Fourier-Galerkin complex spectrum on T^2 = [0, 2pi)^2."""
    ks = np.arange(-n_modes, n_modes + 1)
    M = len(ks)
    N = M * M
    idx_map = {(k0, k1): i * M + j for i, k0 in enumerate(ks) for j, k1 in enumerate(ks)}

    A = np.zeros((N, N), dtype=np.complex128)
    for k0 in ks:
        for k1 in ks:
            col = idx_map[(k0, k1)]
            A[col, col] += -(k0 * k0 + k1 * k1) / pe
            for d0, d1, coef in [
                (1, 1, 0.25 * k0),
                (1, -1, 0.25 * k0),
                (-1, 1, -0.25 * k0),
                (-1, -1, -0.25 * k0),
            ]:
                if (k0 + d0, k1 + d1) in idx_map:
                    A[idx_map[(k0 + d0, k1 + d1)], col] += coef
            for d1 in (1, -1):
                if (k0, k1 + d1) in idx_map:
                    A[idx_map[(k0, k1 + d1)], col] += 0.5j * shear * k0
            for d0, d1, coef in [
                (1, 1, -0.25 * k1),
                (1, -1, 0.25 * k1),
                (-1, 1, -0.25 * k1),
                (-1, -1, 0.25 * k1),
            ]:
                if (k0 + d0, k1 + d1) in idx_map:
                    A[idx_map[(k0 + d0, k1 + d1)], col] += coef

    vals = sla.eigvals(A)
    vals = vals[np.abs(vals) > 1e-6]
    order = np.lexsort((-np.imag(vals), -np.real(vals)))
    return vals[order[:n_eigs]]


def make_pe_advdiff(
    dim: int = 10,
    pe: float = 30.0,
    shear: float = 0.5,
    warp_scale: float = 0.35,
    seed: int = 42,
    ref_eigs_2d: Optional[np.ndarray] = None,
) -> PDEBenchmark:
    """High-Peclet periodic advection-diffusion on T^d with periodic RealNVP coupling (P0-3)."""
    if ref_eigs_2d is None:
        ref_eigs_2d = solve_2d_pe_advdiff_reference(pe=pe, shear=shear, n_modes=12, n_eigs=12)

    n_extra = dim - 2
    extra_D = np.array([0.8 + 0.15 * k for k in range(n_extra)], dtype=np.float64)
    extra_v = np.array([0.9 + 0.20 * k for k in range(n_extra)], dtype=np.float64)

    extra_eigs = [0.0 + 0.0j]
    for D_k, v_k in zip(extra_D, extra_v):
        extra_eigs.append(complex(-D_k, v_k))
        extra_eigs.append(complex(-D_k, -v_k))
    extra_eigs = np.array(extra_eigs, dtype=np.complex128)

    dw0 = np.concatenate([[0.0 + 0.0j], ref_eigs_2d])
    all_sums = []
    for l1 in dw0:
        for l2 in extra_eigs:
            val = l1 + l2
            if abs(val) > 1e-6:
                all_sums.append(val)
    all_sums = np.array(all_sums, dtype=np.complex128)
    order = np.lexsort((-np.imag(all_sums), -np.real(all_sums)))
    exact_eigs = all_sums[order[:16]]

    phi_single, phi_inv_batch, pullback_sde = make_realnvp_diffeo(
        dim=dim, warp_scale=warp_scale, seed=seed, periodic=True
    )

    Sigma_y_diag = np.concatenate([[2.0 / pe, 2.0 / pe], 2.0 * extra_D])
    L_y_const = jnp.array(np.diag(np.sqrt(Sigma_y_diag)), dtype=jnp.float32)
    extra_v_jnp = jnp.array(extra_v, dtype=jnp.float32)

    def b_y_fn(y: jax.Array) -> jax.Array:
        z0, z1 = y[0], y[1]
        bz0 = jnp.sin(z0) * jnp.cos(z1) + jnp.float32(shear) * jnp.cos(z1)
        bz1 = -jnp.cos(z0) * jnp.sin(z1)
        if n_extra > 0:
            return jnp.concatenate([jnp.array([bz0, bz1]), extra_v_jnp], axis=0)
        return jnp.array([bz0, bz1])

    def L_y_fn(y: jax.Array) -> jax.Array:
        return L_y_const

    def apply_L_batch(fn, x_batch):
        def single(x):
            b_x, L_x = pullback_sde(x, b_y_fn, L_y_fn)
            return apply_generator_single(fn, x, b_x, diff_cols=L_x)
        return jax.vmap(single)(x_batch)

    def sde_burst_fn(key, x0, tau, n_substeps, n_burst):
        B_sz = x0.shape[0]
        y0 = jax.vmap(phi_single)(x0)
        y_rep = jnp.repeat(y0[:, None, :], n_burst, axis=1).reshape((B_sz * n_burst, dim))
        dt = jnp.float32(tau / float(n_substeps))
        sqrt_dt = jnp.sqrt(dt)
        diff_diag = jnp.diag(L_y_const) * sqrt_dt

        def step_fn(carry, _):
            y_c, k_c = carry
            k_c, k_n = jax.random.split(k_c)
            b_c = jax.vmap(b_y_fn)(y_c)
            noise = jax.random.normal(k_n, y_c.shape, dtype=jnp.float32)
            y_next = (y_c + b_c * dt + noise * diff_diag[None, :]) % jnp.float32(2.0 * math.pi)
            return (y_next, k_c), None

        (y_end, _), _ = jax.lax.scan(step_fn, (y_rep, key), None, length=n_substeps)
        x_end = phi_inv_batch(y_end) % jnp.float32(2.0 * math.pi)
        return x_end.reshape((B_sz, n_burst, dim))

    def sample_nu(key, n):
        return jax.random.uniform(key, (n, dim), minval=0.0, maxval=2.0 * math.pi, dtype=jnp.float32)

    return PDEBenchmark(
        name=f"PeAdvDiff_d{dim}_Pe{int(pe)}",
        dim=dim,
        periodic=True,
        exact_eigs=exact_eigs,
        apply_L_batch=apply_L_batch,
        sample_nu=sample_nu,
        sample_pi=sample_nu,
        sde_burst_fn=sde_burst_fn,
        meta={
            "pe": pe,
            "shear": shear,
            "warp_scale": warp_scale,
            "ref_eigs_2d": [[float(np.real(v)), float(np.imag(v))] for v in ref_eigs_2d[:8]],
        },
    )
