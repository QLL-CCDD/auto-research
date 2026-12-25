"""Stage-0a Proposal B Verification Gate (<= 0.50 GPUh, Pre-Registered Hard Pass/Stop Contract).

Executes the 3 leader-mandated verification experiments on RTX 4090 (strict FP32 highest):
  0. Pre-flight FP64 exactness certs (<1e-12):
     - Exact analytical RHS for PDE-4 (Multi-Peak Coupled Sine-Gordon, non-tanh) vs jax.hessian
     - Exact analytical RHS & sigma_MS^2 == A_MS for PDE-5 (Minimal Surface + Coupled Multi-Lorentzian, non-tanh)
     - Exact unbiasedness & zero-var c*I_d check for Veto-1G (Grad-1-Deflation, 0-HVP 0-QR)
  1. Experiment 1 — pde1_iso (45s equal GPU wall-clock, identical to f92de893 0.00950 baseline):
     4 new steelmen:
       - veto1g_grad1_deflate (1-line Grad-1-Deflation + spherical orth on g_perp, r=15 -> 16 diff jets)
       - stde_asym_m32 (high-m=32 tuned STDE)
       - sdgd_asym_m32 (high-m=32 tuned SDGD)
       - exact_full_laplacian (d=100 deterministic exact Laplacian ceiling)
     Plus d=500 ms/step crossover check: Deflated-STDE vs Exact-Full-Laplacian!
  2. Experiment 2 — pde2_quasi (120s equal GPU wall-clock, fair 1/(1+gamma) residual scaling for ALL arms):
     deflated_asym_T1 vs exact_factor_steelman (ExactFactor(grad u)+Veto1A) vs veto1g_grad1_deflate
     vs veto1a_orth_asym_eq (m=16) vs stde_asym_eq (m=16) vs sdgd_asym_eq (m=16).
  3. Experiment 3 — Two Brand-New Non-tanh 100D Nonlinear Elliptic PDEs (45s equal GPU wall-clock):
     - pde4_multipeak_sg: -Delta u + sin(u) = f(x) with K=6 Haar-rotated anisotropic Gaussian peaks
       + coupled cosine saddles (abundant grad u ~ 0, huge ||nabla^2 u|| regions!)
     - pde5_minimal_surface: -Tr((1+||grad u||^2)^{-1/2}(I - (grad u)(grad u)^T/(1+||grad u||^2)) nabla^2 u) + u^3 = f(x)
       with K=6 Haar-rotated multi-Lorentzian rational peaks + smooth cosine background (0 tanh, 0 Gaussian!).
     All arms: deflated_asym_T1, veto1g_grad1_deflate, veto1a_orth_asym_eq, stde_asym_eq, sdgd_asym_eq
     (+ exact_factor_steelman on pde5_minimal_surface!).

Usage:
  JAX_ENABLE_X64=1 python stage0a_proposalB_verify.py --mode fp64 --out results/proposalB_fp64_certs.json
  JAX_ENABLE_X64=0 python stage0a_proposalB_verify.py --mode fp32 --out results/proposalB_verify_seed0.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_default_matmul_precision", "highest")

from deflated_stde import (
    init_mlp_params,
    mlp_apply_scalar,
    cholqr2_fullrank,
    directional_2jets_single,
    compute_deflation_subspace_single,
    estimate_trace_deflated_given_Q_single,
    estimate_trace_deflated_stde_single,
    estimate_trace_stde_single,
)
from pde_benchmarks import (
    make_multifront_params,
    multifront_u_grad_lap,
    quasilinear_apply_sigma,
    pde1_rhs_exact,
    pde2_rhs_exact,
    sample_ball_interior,
    sample_ball_boundary,
)


# ---------------------------------------------------------------------------
# Brand-New Non-tanh Analytical PDE-4: Multi-Peak Coupled Sine-Gordon (A = I_d)
#   -Delta u + sin(u) = f(x)
#   u*(x) = sum_{j=1}^K c_j exp(-0.5 * (beta_j^2 (w_j^T x - mu_j)^2 + gamma_j^2 (v_j^T x - nu_j)^2))
#         + sum_{m=1}^{K/2} a_m cos(omega_m w_{2m-1}^T x) cos(omega_m w_{2m}^T x)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MultiPeakParams:
    W: jax.Array      # (K, d) orthonormal
    V: jax.Array      # (K, d) orthonormal, orthogonal to W
    c: jax.Array      # (K,)
    beta: jax.Array   # (K,)
    gamma: jax.Array  # (K,)
    mu: jax.Array     # (K,)
    nu: jax.Array     # (K,)
    a_cos: jax.Array  # (K//2,)
    omega: jax.Array  # (K//2,)


def make_multipeak_params(d: int, K: int = 6, seed: int = 202644, dtype=jnp.float64) -> MultiPeakParams:
    assert 2 * K <= d and K % 2 == 0
    key = jax.random.PRNGKey(seed + d)
    G = jax.random.normal(key, (d, 2 * K), dtype=dtype)
    Q, R = jnp.linalg.qr(G, mode="reduced")
    signs = jnp.sign(jnp.diag(R))
    signs = jnp.where(signs == 0, 1.0, signs)
    Q = Q * signs[None, :]
    W = Q[:, :K].T
    V = Q[:, K : 2 * K].T

    return MultiPeakParams(
        W=W.astype(dtype),
        V=V.astype(dtype),
        c=jnp.array([((-1) ** j) * (1.2 - 0.1 * j) for j in range(K)], dtype=dtype),
        beta=jnp.array(np.linspace(3.0, 1.6, K), dtype=dtype),
        gamma=jnp.array(np.linspace(2.2, 1.2, K), dtype=dtype),
        mu=jnp.array(np.linspace(-0.4, 0.4, K), dtype=dtype),
        nu=jnp.array(np.linspace(0.3, -0.3, K), dtype=dtype),
        a_cos=jnp.array([0.45, -0.35, 0.30][: K // 2], dtype=dtype),
        omega=jnp.array([2.2, 1.8, 1.5][: K // 2], dtype=dtype),
    )


def multipeak_u_and_lap(mp: MultiPeakParams, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Exact closed-form u*(x) and Delta u*(x) in O(d K) for PDE-4 (zero tanh!)."""
    # Gaussian peaks: g_j(x) = exp(-0.5 * (beta_j^2 p_j^2 + gamma_j^2 q_j^2))
    # Since w_j, v_j are orthonormal:
    # d^2/d(w_j)^2 g_j = (beta_j^4 p_j^2 - beta_j^2) g_j
    # d^2/d(v_j)^2 g_j = (gamma_j^4 q_j^2 - gamma_j^2) g_j
    p = (mp.W @ x) - mp.mu  # (K,)
    q = (mp.V @ x) - mp.nu  # (K,)
    b2 = mp.beta ** 2
    g2 = mp.gamma ** 2
    e_j = jnp.exp(-0.5 * (b2 * p * p + g2 * q * q))
    u_peaks = jnp.sum(mp.c * e_j)
    lap_peaks = jnp.sum(mp.c * e_j * ((b2 * b2 * p * p - b2) + (g2 * g2 * q * q - g2)))

    # Coupled cosine saddles: h_m(x) = cos(omega_m (w_{2m}^T x)) * cos(omega_m (w_{2m+1}^T x))
    # Since w_{2m} perp w_{2m+1} and unit norm:
    # Delta h_m = -2 * omega_m^2 * h_m !
    wx_all = mp.W @ x
    u1 = wx_all[0::2]  # (K//2,)
    u2 = wx_all[1::2]
    h_m = jnp.cos(mp.omega * u1) * jnp.cos(mp.omega * u2)
    u_cos = jnp.sum(mp.a_cos * h_m)
    lap_cos = jnp.sum(mp.a_cos * (-2.0 * (mp.omega ** 2) * h_m))
    return u_peaks + u_cos, lap_peaks + lap_cos


def pde4_rhs_exact(mp: MultiPeakParams, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """PDE-4: -Delta u + sin(u) = f(x)."""
    u_val, lap_u = multipeak_u_and_lap(mp, x)
    f_val = -lap_u + jnp.sin(u_val)
    return u_val, f_val


# ---------------------------------------------------------------------------
# Brand-New Non-tanh Analytical PDE-5: Quasilinear Minimal Surface + Coupled Multi-Lorentzian
#   -Tr(A_MS(grad u) nabla^2 u) + u^3 = f(x)
#   A_MS(g) = (1 + ||g||^2)^{-1/2} (I_d - g g^T / (1 + ||g||^2))
#   u*(x) = sum_{j=1}^K c_j / (1 + beta_j^2 (w_j^T x - mu_j)^2 + gamma_j^2 (v_j^T x)^2)
#         + 0.15 * cos(sum(x) / sqrt(d))
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MultiLorentzParams:
    W: jax.Array      # (K, d) orthonormal
    V: jax.Array      # (K, d) orthonormal, orthogonal to W
    c: jax.Array      # (K,)
    beta: jax.Array   # (K,)
    gamma: jax.Array  # (K,)
    mu: jax.Array     # (K,)
    bg_amp: float


def make_multilorentz_params(d: int, K: int = 6, seed: int = 202655, dtype=jnp.float64) -> MultiLorentzParams:
    assert 2 * K <= d
    key = jax.random.PRNGKey(seed + d)
    G = jax.random.normal(key, (d, 2 * K), dtype=dtype)
    Q, R = jnp.linalg.qr(G, mode="reduced")
    signs = jnp.sign(jnp.diag(R))
    signs = jnp.where(signs == 0, 1.0, signs)
    Q = Q * signs[None, :]
    return MultiLorentzParams(
        W=Q[:, :K].T.astype(dtype),
        V=Q[:, K : 2 * K].T.astype(dtype),
        c=jnp.array([((-1) ** j) * (1.3 - 0.1 * j) for j in range(K)], dtype=dtype),
        beta=jnp.array(np.linspace(3.2, 1.6, K), dtype=dtype),
        gamma=jnp.array(np.linspace(2.4, 1.2, K), dtype=dtype),
        mu=jnp.array(np.linspace(-0.35, 0.35, K), dtype=dtype),
        bg_amp=0.15,
    )


def multilorentz_u_grad_lap_hvp(ml: MultiLorentzParams, x: jax.Array):
    """Exact closed-form u*(x), grad u*(x), Delta u*(x), and (grad u*)^T H* (grad u*) in O(d K)."""
    d = x.shape[0]
    dtype = x.dtype
    inv_sqrt_d = jnp.array(1.0 / np.sqrt(float(d)), dtype=dtype)

    p = (ml.W @ x) - ml.mu  # (K,)
    q = ml.V @ x            # (K,)
    b2 = ml.beta ** 2
    g2 = ml.gamma ** 2
    D = jnp.array(1.0, dtype=dtype) + b2 * p * p + g2 * q * q  # (K,)
    invD = 1.0 / D
    invD2 = invD * invD
    invD3 = invD2 * invD

    s_bg = jnp.sum(x) * inv_sqrt_d
    u_bg = ml.bg_amp * jnp.cos(s_bg)
    u_val = jnp.sum(ml.c * invD) + u_bg

    # grad(D^{-1}) = -D^{-2} (2 b2 p w + 2 g2 q v)
    gw = ml.c * (-2.0 * b2 * p * invD2)  # (K,)
    gv = ml.c * (-2.0 * g2 * q * invD2)  # (K,)
    grad_bg = (-ml.bg_amp * jnp.sin(s_bg) * inv_sqrt_d) * jnp.ones_like(x)
    grad_u = (gw @ ml.W) + (gv @ ml.V) + grad_bg

    # Delta(D^{-1}) = -2(b2 + g2) D^{-2} + 8 (b2^2 p^2 + g2^2 q^2) D^{-3}
    lap_lor = jnp.sum(ml.c * (-2.0 * (b2 + g2) * invD2 + 8.0 * (b2 * b2 * p * p + g2 * g2 * q * q) * invD3))
    lap_bg = -u_bg
    lap_u = lap_lor + lap_bg

    # Exact H* @ grad_u:
    # For phi = D^{-1}: H_phi @ z = -D^{-2} (2 b2 (w^T z) w + 2 g2 (v^T z) v)
    #                             + 2 D^{-3} (2 b2 p (w^T z) + 2 g2 q (v^T z)) (2 b2 p w + 2 g2 q v)
    wz = ml.W @ grad_u
    vz = ml.V @ grad_u
    dot_dD_z = 2.0 * b2 * p * wz + 2.0 * g2 * q * vz  # (K,)
    cw = ml.c * (-2.0 * b2 * wz * invD2 + 4.0 * b2 * p * dot_dD_z * invD3)
    cv = ml.c * (-2.0 * g2 * vz * invD2 + 4.0 * g2 * q * dot_dD_z * invD3)
    hg_bg = (-ml.bg_amp * jnp.cos(s_bg) * (jnp.sum(grad_u) * inv_sqrt_d) * inv_sqrt_d) * jnp.ones_like(x)
    H_grad = (cw @ ml.W) + (cv @ ml.V) + hg_bg
    gHg = jnp.dot(grad_u, H_grad)
    return u_val, grad_u, lap_u, gHg


def minimal_surface_apply_sigma(g: jax.Array, V: jax.Array) -> jax.Array:
    """Exact symmetric square root sigma_MS(g) @ V in O(d * P) where:
      A_MS(g) = (1 + s)^{-1/2} (I - g g^T / (1 + s)), s = ||g||^2
      sigma_MS(g) = (1 + s)^{-1/4} (I + (((1+s)^{-1/2} - 1) / s) g g^T)
    Smooth formula as s -> 0: ((1+s)^{-1/2} - 1) / s = -1 / (sqrt(1+s) * (1 + sqrt(1+s)))!
    """
    dtype = g.dtype
    one = jnp.array(1.0, dtype=dtype)
    s = jnp.sum(g * g)
    op_s = one + s
    sqrt_ops = jnp.sqrt(op_s)
    pref = op_s ** jnp.array(-0.25, dtype=dtype)
    coeff = -one / (sqrt_ops * (one + sqrt_ops))
    return pref * (V + coeff * jnp.outer(g, g @ V))


def pde5_rhs_exact(ml: MultiLorentzParams, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """PDE-5 (Minimal Surface + u^3): -Tr(A_MS(grad u) nabla^2 u) + u^3 = f(x)."""
    dtype = x.dtype
    u_val, g_val, lap_u, gHg = multilorentz_u_grad_lap_hvp(ml, x)
    s = jnp.sum(g_val * g_val)
    op_s = jnp.array(1.0, dtype=dtype) + s
    tr_ms = (lap_u - gHg / op_s) / jnp.sqrt(op_s)
    f_val = -tr_ms + (u_val ** 3)
    return u_val, f_val


# ---------------------------------------------------------------------------
# Lethal Steelman: Veto-1G (1-Line Grad-1-Deflation, 0 HVP / 0 QR!)
# ---------------------------------------------------------------------------

def estimate_trace_grad1_deflate_single(
    params,
    x: jax.Array,
    G1: jax.Array,
    G2: jax.Array,
    u_apply=mlp_apply_scalar,
    apply_sigma_fn=None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """1-line 0-HVP 0-QR Grad-1-Deflation + spherical orthogonalization on g_perp.

    Deflates ONLY along detached unit gradient q_hat = sg(grad u / ||grad u||) (1 deterministic 2-jet),
    projects i.i.d. Gaussian G1, G2 (d, r_rem) onto I - q_hat q_hat^T, orthonormalizes via CholQR2,
    and rescales by (d - r_eff) / r_rem with official asymmetric half-backprop 2*sg(r1)*r2!
    """
    d, r_rem = G1.shape
    dtype = x.dtype
    p_sg = jax.lax.stop_gradient(params)
    g_sg = jax.lax.stop_gradient(jax.grad(lambda z: u_apply(p_sg, z))(x))
    g_norm = jnp.linalg.norm(g_sg)
    has_g = (g_norm > jnp.array(1e-12, dtype=dtype)).astype(dtype)
    q_hat = jnp.where(g_norm > jnp.array(1e-12, dtype=dtype), g_sg / jnp.maximum(g_norm, jnp.array(1e-30, dtype=dtype)), jnp.zeros_like(g_sg))
    q_col = q_hat[:, None]  # (d, 1)

    # Project G1, G2 onto q_hat^perp (CGS2) and orthonormalize (strictly strongest Grad-1-Deflation!)
    def proj_orth(G):
        U = G - q_col @ (q_col.T @ G)
        U = U - q_col @ (q_col.T @ U)
        return jax.lax.stop_gradient(cholqr2_fullrank(U))

    W1 = proj_orth(G1)
    W2 = proj_orth(G2)
    rem_scale = (jnp.array(float(d), dtype=dtype) - has_g) / jnp.array(float(r_rem), dtype=dtype)

    u_fn = lambda z: u_apply(params, z)
    map_sig = (lambda V: apply_sigma_fn(V)) if apply_sigma_fn is not None else (lambda V: V)

    # Differentiable pass: 1 + r_rem jets ([q_col, W2])
    V_diff = map_sig(jnp.concatenate([q_col, W2], axis=1))
    u_val, d2_diff = directional_2jets_single(u_fn, x, V_diff)
    tau_q = has_g * d2_diff[0]
    tau_rem2 = rem_scale * jnp.sum(d2_diff[1:])

    # Stop-grad pass: r_rem jets (W1)
    u_sg = lambda z: u_apply(p_sg, z)
    V_sg = jax.lax.stop_gradient(map_sig(W1))
    _, d2_1 = directional_2jets_single(u_sg, x, V_sg)
    tau_rem1 = jax.lax.stop_gradient(rem_scale * jnp.sum(d2_1))

    return u_val, jax.lax.stop_gradient(tau_q) + tau_rem1, tau_q + tau_rem2


# ---------------------------------------------------------------------------
# PART A: Exact FP64 Certificates for PDE-4, PDE-5, and Veto-1G
# ---------------------------------------------------------------------------

def run_fp64_certs() -> Dict[str, Any]:
    assert jax.config.jax_enable_x64, "Requires JAX_ENABLE_X64=1"
    dtype = jnp.float64
    d = 30
    x = jax.random.normal(jax.random.PRNGKey(4455), (d,), dtype=dtype) * 0.5

    # PDE-4 exact RHS vs jax.hessian
    mp = make_multipeak_params(d, K=6, dtype=dtype)
    u4_fn = lambda z: multipeak_u_and_lap(mp, z)[0]
    H4 = jax.hessian(u4_fn)(x)
    u4_c, f4_c = pde4_rhs_exact(mp, x)
    f4_ad = -jnp.trace(H4) + jnp.sin(u4_c)
    err_pde4 = float(jnp.abs(f4_c - f4_ad))

    # PDE-5 exact RHS & sigma_MS^2 == A_MS vs jax.hessian
    ml = make_multilorentz_params(d, K=6, dtype=dtype)
    u5_fn = lambda z: multilorentz_u_grad_lap_hvp(ml, z)[0]
    H5 = jax.hessian(u5_fn)(x)
    g5 = jax.grad(u5_fn)(x)
    u5_c, f5_c = pde5_rhs_exact(ml, x)
    s5 = jnp.sum(g5 * g5)
    A_ms = (jnp.eye(d, dtype=dtype) - jnp.outer(g5, g5) / (1.0 + s5)) / jnp.sqrt(1.0 + s5)
    f5_ad = -jnp.trace(A_ms @ H5) + (u5_c ** 3)
    err_pde5 = float(jnp.abs(f5_c - f5_ad))
    sig_ms_mat = minimal_surface_apply_sigma(g5, jnp.eye(d, dtype=dtype))
    err_sig_ms = float(jnp.linalg.norm(sig_ms_mat @ sig_ms_mat.T - A_ms))

    # Veto-1G (Grad-1-Deflation) zero-variance on c*I_d & exact unbiasedness check
    u_quad = lambda p, z: 0.5 * p * jnp.sum(z * z)
    p_c = jnp.array(3.7, dtype=dtype)
    def g1_draw(kk):
        ka, kb = jax.random.split(kk)
        G1 = jax.random.normal(ka, (d, 15), dtype=dtype)
        G2 = jax.random.normal(kb, (d, 15), dtype=dtype)
        _, t1, t2 = estimate_trace_grad1_deflate_single(p_c, x, G1, G2, u_apply=u_quad)
        return t1, t2
    t1s, t2s = jax.jit(jax.vmap(g1_draw))(jax.random.split(jax.random.PRNGKey(901), 32))
    g1_iso_err = float(jnp.max(jnp.abs(t1s - 3.7 * d)))

    # Also check exact Hessian spectrum of u* on PDE-4 & PDE-5 at d=100 (16 random points)
    mp100 = make_multipeak_params(100, K=6, dtype=dtype)
    ml100 = make_multilorentz_params(100, K=6, dtype=dtype)
    X100 = sample_ball_interior(jax.random.PRNGKey(1234), 16, 100, dtype=dtype)
    H4_100 = jax.jit(jax.vmap(jax.hessian(lambda z: multipeak_u_and_lap(mp100, z)[0])))(X100)
    H5_100 = jax.jit(jax.vmap(jax.hessian(lambda z: multilorentz_u_grad_lap_hvp(ml100, z)[0])))(X100)
    sv4 = np.mean(np.asarray(jnp.linalg.svd(H4_100, compute_uv=False)), axis=0)
    sv5 = np.mean(np.asarray(jnp.linalg.svd(H5_100, compute_uv=False)), axis=0)

    out = {
        "mode": "proposalB_fp64_certs",
        "pde4_rhs_abs_err": err_pde4,
        "pde5_rhs_abs_err": err_pde5,
        "pde5_sigma_ms_sqrt_err": err_sig_ms,
        "veto1g_isotropic_max_err": g1_iso_err,
        "pde4_u_star_d100_top8_frob_E": round(float(np.sum(sv4[:8] ** 2) / np.sum(sv4 ** 2)), 5),
        "pde4_u_star_d100_top10_svals": [round(float(v), 4) for v in sv4[:10]],
        "pde5_u_star_d100_top8_frob_E": round(float(np.sum(sv5[:8] ** 2) / np.sum(sv5 ** 2)), 5),
        "pde5_u_star_d100_top10_svals": [round(float(v), 4) for v in sv5[:10]],
        "all_pass": max(err_pde4, err_pde5, err_sig_ms, g1_iso_err) < 1e-11,
    }
    return out


# ---------------------------------------------------------------------------
# PART B: Strict FP32 Equal-Wall-Clock Training Harness for All 3 Proposal B Gates
# ---------------------------------------------------------------------------

def build_test_set(pde_name: str, d: int, n_test: int = 10000) -> Tuple[jax.Array, jax.Array]:
    key = jax.random.PRNGKey(999999 + d)
    X_test = sample_ball_interior(key, n_test, d, dtype=jnp.float32)
    if pde_name in ("pde1_iso", "pde2_quasi"):
        mf = make_multifront_params(d, K=6, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: multifront_u_grad_lap(mf, x)[0])(X_test)
    elif pde_name == "pde4_multipeak_sg":
        mp = make_multipeak_params(d, K=6, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: multipeak_u_and_lap(mp, x)[0])(X_test)
    elif pde_name == "pde5_minimal_surface":
        ml = make_multilorentz_params(d, K=6, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: multilorentz_u_grad_lap_hvp(ml, x)[0])(X_test)
    else:
        raise ValueError(pde_name)
    return X_test, u_true


def train_arm_proposalB(
    pde_name: str,
    arm: str,
    d: int,
    budget_s: float,
    seed: int = 0,
    k: int = 8,
    r: int = 4,
    m_stde: int = 16,
    r_grad1: int = 15,
    B: int = 256,
    B_bc: int = 256,
    lam_bc: float = 20.0,
    lr_init: float = 1e-3,
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256),
    X_test: jax.Array = None,
    u_true_test: jax.Array = None,
) -> Dict[str, Any]:
    dtype = jnp.float32
    key = jax.random.PRNGKey(seed * 1000 + 42)
    k_init, k_train = jax.random.split(key)

    mf = make_multifront_params(d, K=6, dtype=dtype) if pde_name in ("pde1_iso", "pde2_quasi") else None
    mp = make_multipeak_params(d, K=6, dtype=dtype) if pde_name == "pde4_multipeak_sg" else None
    ml = make_multilorentz_params(d, K=6, dtype=dtype) if pde_name == "pde5_minimal_surface" else None

    params = init_mlp_params(k_init, d, hidden_dims=hidden_dims, dtype=dtype)
    # Scale cosine horizon proportionally with budget_s (~600 steps/s)
    est_steps = max(int(budget_s * 600), 5000)
    lr_sched = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=est_steps, alpha=0.02)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=lr_sched))
    opt_state = tx.init(params)

    # Fair uniform PDE residual scaling for pde2_quasi (1 / (1 + gamma) = 1/26, identical across ALL arms!)
    res_scale = jnp.array(1.0 / 26.0, dtype=dtype) if pde_name == "pde2_quasi" else jnp.array(1.0, dtype=dtype)
    eye_d = jnp.eye(d, dtype=dtype)

    def rhs_batch(X_in):
        if pde_name == "pde1_iso":
            return jax.vmap(lambda x: pde1_rhs_exact(mf, x, nu=1.0))(X_in)
        elif pde_name == "pde2_quasi":
            return jax.vmap(lambda x: pde2_rhs_exact(mf, x, gamma=25.0))(X_in)
        elif pde_name == "pde4_multipeak_sg":
            return jax.vmap(lambda x: pde4_rhs_exact(mp, x))(X_in)
        elif pde_name == "pde5_minimal_surface":
            return jax.vmap(lambda x: pde5_rhs_exact(ml, x))(X_in)
        raise ValueError(pde_name)

    def residual_from_trace(t_val, u_val, f_val):
        if pde_name == "pde1_iso":
            raw = -t_val + (u_val ** 3) - u_val - f_val
        elif pde_name == "pde2_quasi":
            raw = -t_val + (u_val ** 3) + u_val - f_val
        elif pde_name == "pde4_multipeak_sg":
            raw = -t_val + jnp.sin(u_val) - f_val
        elif pde_name == "pde5_minimal_surface":
            raw = -t_val + (u_val ** 3) - f_val
        else:
            raise ValueError(pde_name)
        return raw * res_scale

    def make_sigma_fn(p_in, x_i):
        if pde_name in ("pde1_iso", "pde4_multipeak_sg"):
            return None
        elif pde_name == "pde2_quasi":
            g = jax.grad(lambda z: mlp_apply_scalar(p_in, z))(x_i)
            return lambda V: quasilinear_apply_sigma(g, V, gamma=25.0)
        elif pde_name == "pde5_minimal_surface":
            g = jax.grad(lambda z: mlp_apply_scalar(p_in, z))(x_i)
            return lambda V: minimal_surface_apply_sigma(g, V)
        raise ValueError(pde_name)

    def loss_fn(p, X_in, f_in, X_bc, u_bc, step_key):
        u_bc_pred = jax.vmap(lambda x: mlp_apply_scalar(p, x))(X_bc)
        bc_loss = jnp.mean((u_bc_pred - u_bc) ** 2)

        if arm == "deflated_asym_T1":
            ka, kb, kc = jax.random.split(step_key, 3)
            S = jax.random.normal(ka, (B, d, k), dtype=dtype)
            G1 = jax.random.normal(kb, (B, d, r), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, r), dtype=dtype)

            def pp(x_i, Si, g1, g2):
                if pde_name in ("pde2_quasi", "pde5_minimal_surface"):
                    g_df = jax.grad(lambda z: mlp_apply_scalar(p, z))(x_i)
                    g_sg = jax.lax.stop_gradient(g_df)
                    if pde_name == "pde2_quasi":
                        f_sg = lambda V: quasilinear_apply_sigma(g_sg, V, gamma=25.0)
                        f_df = lambda V: quasilinear_apply_sigma(g_df, V, gamma=25.0)
                    else:
                        f_sg = lambda V: minimal_surface_apply_sigma(g_sg, V)
                        f_df = lambda V: minimal_surface_apply_sigma(g_df, V)
                    Qm, rm = compute_deflation_subspace_single(
                        p, x_i, Si, sigma=None, apply_sigma_fn=f_sg, apply_sigma_T_fn=f_sg,
                    )
                    return estimate_trace_deflated_given_Q_single(
                        p, x_i, Qm, rm, g1, g2, sigma=None, asymmetric_half_backprop=True, apply_sigma_fn=f_df,
                    )
                return estimate_trace_deflated_stde_single(
                    p, x_i, Si, g1, g2, sigma=None, asymmetric_half_backprop=True,
                )

            uv, t1, t2 = jax.vmap(pp)(X_in, S, G1, G2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "veto1g_grad1_deflate":
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, r_grad1), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, r_grad1), dtype=dtype)

            def pp(x_i, g1, g2):
                f_df = make_sigma_fn(p, x_i)
                return estimate_trace_grad1_deflate_single(p, x_i, g1, g2, apply_sigma_fn=f_df)

            uv, t1, t2 = jax.vmap(pp)(X_in, G1, G2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm in ("stde_asym_eq", "stde_asym_m32", "veto1a_orth_asym_eq"):
            m_cur = 32 if arm == "stde_asym_m32" else m_stde
            orth = (arm == "veto1a_orth_asym_eq")
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, m_cur), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, m_cur), dtype=dtype)

            def pp(x_i, g1, g2):
                f_df = make_sigma_fn(p, x_i)
                return estimate_trace_stde_single(
                    p, x_i, g1, g2, sigma=None, orthogonalize=orth,
                    asymmetric_half_backprop=True, single_sample=False, apply_sigma_fn=f_df,
                )

            uv, t1, t2 = jax.vmap(pp)(X_in, G1, G2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm in ("sdgd_asym_eq", "sdgd_asym_m32"):
            m_cur = 32 if arm == "sdgd_asym_m32" else m_stde
            kb, kc = jax.random.split(step_key, 2)
            idx1 = jax.random.randint(kb, (B, m_cur), 0, d)
            idx2 = jax.random.randint(kc, (B, m_cur), 0, d)
            scale = jnp.array(float(d) / float(m_cur), dtype=dtype)

            def pp(x_i, i1, i2):
                E1 = jax.nn.one_hot(i1, d, dtype=dtype).T
                E2 = jax.nn.one_hot(i2, d, dtype=dtype).T
                f_df = make_sigma_fn(p, x_i)
                V2 = f_df(E2) if f_df is not None else E2
                V1 = jax.lax.stop_gradient(f_df(E1) if f_df is not None else E1)
                uf = lambda z: mlp_apply_scalar(p, z)
                uv_, d2_2 = directional_2jets_single(uf, x_i, V2)
                t2 = scale * jnp.sum(d2_2)
                p_sg = jax.lax.stop_gradient(p)
                u_sg = lambda z: mlp_apply_scalar(p_sg, z)
                _, d2_1 = directional_2jets_single(u_sg, x_i, V1)
                t1 = jax.lax.stop_gradient(scale * jnp.sum(d2_1))
                return uv_, t1, t2

            uv, t1, t2 = jax.vmap(pp)(X_in, idx1, idx2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "exact_factor_steelman":
            assert pde_name in ("pde2_quasi", "pde5_minimal_surface")
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, m_stde), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, m_stde), dtype=dtype)

            def pp(x_i, g1, g2):
                uf = lambda z: mlp_apply_scalar(p, z)
                gu = jax.grad(uf)(x_i)
                s = jnp.sum(gu * gu)
                W1 = jax.lax.stop_gradient(cholqr2_fullrank(g1))
                W2 = jax.lax.stop_gradient(cholqr2_fullrank(g2))
                sc = jnp.array(float(d) / float(m_stde), dtype=dtype)
                V_d = jnp.concatenate([gu[:, None], W2], axis=1)
                uv_, d2_d = directional_2jets_single(uf, x_i, V_d)
                p_sg = jax.lax.stop_gradient(p)
                u_sg = lambda z: mlp_apply_scalar(p_sg, z)
                _, d2_1 = directional_2jets_single(u_sg, x_i, W1)

                if pde_name == "pde2_quasi":
                    wg = jnp.array(25.0, dtype=dtype) / (jnp.array(1.0, dtype=dtype) + s)
                    tg = wg * d2_d[0]
                    tl2 = sc * jnp.sum(d2_d[1:])
                    tl1 = jax.lax.stop_gradient(sc * jnp.sum(d2_1))
                    return uv_, jax.lax.stop_gradient(tg) + tl1, tg + tl2
                else:
                    # Minimal surface: (1+s)^{-1/2} * (Delta u - (g^T H g)/(1+s))
                    op_s = jnp.array(1.0, dtype=dtype) + s
                    inv_sqrt = jnp.array(1.0, dtype=dtype) / jnp.sqrt(op_s)
                    tg = -inv_sqrt * d2_d[0] / op_s
                    tl2 = inv_sqrt * sc * jnp.sum(d2_d[1:])
                    tl1 = jax.lax.stop_gradient(inv_sqrt * sc * jnp.sum(d2_1))
                    return uv_, jax.lax.stop_gradient(tg) + tl1, tg + tl2

            uv, t1, t2 = jax.vmap(pp)(X_in, G1, G2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "exact_full_laplacian":
            assert pde_name == "pde1_iso"
            # Deterministic exact d=100 Laplacian via all d coordinate 2-jets (zero variance ceiling!)
            def pp(x_i):
                uf = lambda z: mlp_apply_scalar(p, z)
                uv_, d2_all = directional_2jets_single(uf, x_i, eye_d)
                return uv_, jnp.sum(d2_all)
            uv, tr_exact = jax.vmap(pp)(X_in)
            r_ex = residual_from_trace(tr_exact, uv, f_in)
            pde_loss = jnp.mean(r_ex * r_ex)
        else:
            raise ValueError(arm)

        return pde_loss + jnp.array(lam_bc, dtype=dtype) * bc_loss, (pde_loss, bc_loss)

    @jax.jit
    def sample_batch(bk):
        k1, k2 = jax.random.split(bk)
        X_in = sample_ball_interior(k1, B, d, dtype=dtype)
        _, f_in = rhs_batch(X_in)
        X_bc = sample_ball_boundary(k2, B_bc, d, dtype=dtype)
        u_bc, _ = rhs_batch(X_bc)
        return X_in, f_in, X_bc, u_bc

    @jax.jit
    def train_step(p, os_, bk, sk):
        X_in, f_in, X_bc, u_bc = sample_batch(bk)
        (tot, (pl, bcl)), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, X_in, f_in, X_bc, u_bc, sk)
        upd, ns = tx.update(gr, os_, p)
        return optax.apply_updates(p, upd), ns, pl, bcl

    @jax.jit
    def eval_rel_l2(p):
        preds = jax.vmap(lambda x: mlp_apply_scalar(p, x))(X_test)
        return jnp.linalg.norm(preds - u_true_test) / (jnp.linalg.norm(u_true_test) + 1e-12)

    # XLA compile warmup (excluded from equal wall-clock budget)
    kw = jax.random.PRNGKey(7777)
    pw, osw = params, opt_state
    for _ in range(3):
        kw, bk, sk = jax.random.split(kw, 3)
        pw, osw, pl, bcl = train_step(pw, osw, bk, sk)
        jax.block_until_ready(pl)
    _ = float(eval_rel_l2(pw))

    # Reset cleanly so step 0 is identical across ALL arms
    params = init_mlp_params(k_init, d, hidden_dims=hidden_dims, dtype=dtype)
    opt_state = tx.init(params)

    init_l2 = float(eval_rel_l2(params))
    best_l2 = init_l2
    history = [{"wall_s": 0.0, "step": 0, "rel_l2": round(init_l2, 6)}]
    t_1e2 = None
    t_1e3 = None

    step = 0
    wall_s = 0.0
    eval_interval_s = max(budget_s / 12.0, 2.0)
    next_eval_s = eval_interval_s
    chunk = 10 if arm == "exact_full_laplacian" else 25

    while wall_s < budget_s:
        tc0 = time.perf_counter()
        for _ in range(chunk):
            k_train, bk, sk = jax.random.split(k_train, 3)
            params, opt_state, pl, bcl = train_step(params, opt_state, bk, sk)
            step += 1
        jax.block_until_ready(pl)
        wall_s += time.perf_counter() - tc0

        if wall_s >= next_eval_s or wall_s >= budget_s:
            cur_l2 = float(eval_rel_l2(params))
            if not np.isfinite(cur_l2):
                history.append({"wall_s": round(wall_s, 3), "step": step, "rel_l2": None, "diverged": True})
                break
            best_l2 = min(best_l2, cur_l2)
            if t_1e2 is None and cur_l2 <= 0.01:
                t_1e2 = round(wall_s, 3)
            if t_1e3 is None and cur_l2 <= 0.001:
                t_1e3 = round(wall_s, 3)
            history.append({
                "wall_s": round(wall_s, 3),
                "step": step,
                "rel_l2": round(cur_l2, 6),
                "pde_loss": round(float(pl), 6),
                "bc_loss": round(float(bcl), 6),
            })
            next_eval_s += eval_interval_s

    final_l2 = float(eval_rel_l2(params))
    ok = bool(np.isfinite(final_l2))
    return {
        "pde": pde_name,
        "arm": arm,
        "d": d,
        "seed": seed,
        "budget_s": budget_s,
        "actual_train_wall_s": round(wall_s, 3),
        "steps_completed": step,
        "ms_per_step": round(1000.0 * wall_s / max(step, 1), 4),
        "init_rel_l2": round(init_l2, 6),
        "final_rel_l2": round(final_l2, 6) if ok else None,
        "best_rel_l2": round(best_l2, 6),
        "time_to_1e2_s": t_1e2,
        "time_to_1e3_s": t_1e3,
        "diverged": not ok,
        "history": history,
    }


def benchmark_d500_exact_vs_deflated() -> Dict[str, Any]:
    """Direct d=500 RTX 4090 step-time comparison: Deflated-STDE (k=8,r=4) vs Exact-Full-Laplacian (500 jets)."""
    dtype = jnp.float32
    d = 500
    B = 64  # Fits comfortably for exact d=500 full Laplacian without OOM
    key = jax.random.PRNGKey(5001)
    k1, k2 = jax.random.split(key)
    params = init_mlp_params(k1, d, hidden_dims=(256, 256, 256, 256), dtype=dtype)
    X = sample_ball_interior(k2, B, d, dtype=dtype)
    f_rhs = jnp.zeros((B,), dtype=dtype)
    tx = optax.adam(1e-3)
    opt_state = tx.init(params)
    eye_chunks = jnp.eye(d, dtype=dtype).reshape(10, 50, d)  # 10 chunks of 50 coordinate directions

    def loss_defl(p, sk):
        ka, kb, kc = jax.random.split(sk, 3)
        S = jax.random.normal(ka, (B, d, 8), dtype=dtype)
        G1 = jax.random.normal(kb, (B, d, 4), dtype=dtype)
        G2 = jax.random.normal(kc, (B, d, 4), dtype=dtype)
        uv, t1, t2 = jax.vmap(lambda x, Si, g1, g2: estimate_trace_deflated_stde_single(
            p, x, Si, g1, g2, sigma=None, asymmetric_half_backprop=True
        ))(X, S, G1, G2)
        r1 = -t1 + uv ** 3 - uv - f_rhs
        r2 = -t2 + uv ** 3 - uv - f_rhs
        return jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

    def loss_exact_full(p, sk):
        def pp(x_i):
            uf = lambda z: mlp_apply_scalar(p, z)
            # Chunked scan over 10x50 = 500 coordinate 2-jets (memory-safe exact Laplacian)
            def scan_body(acc, E_chunk):
                # E_chunk: (50, d) -> V: (d, 50)
                uv_, d2 = directional_2jets_single(uf, x_i, E_chunk.T)
                return acc + jnp.sum(d2), uv_
            tr, uvs = jax.lax.scan(scan_body, jnp.array(0.0, dtype=dtype), eye_chunks)
            return uvs[0], tr
        uv, tr = jax.vmap(pp)(X)
        r = -tr + uv ** 3 - uv - f_rhs
        return jnp.mean(r * r)

    out = {"d": d, "B": B}
    for name, lfn in [("deflated_asym_k8_r4", loss_defl), ("exact_full_laplacian_d500", loss_exact_full)]:
        @jax.jit
        def step(p, os_, sk):
            v, gr = jax.value_and_grad(lfn)(p, sk)
            u, ns = tx.update(gr, os_, p)
            return optax.apply_updates(p, u), ns, v

        p_cur, os_cur = params, opt_state
        sk_cur = jax.random.PRNGKey(12)
        for _ in range(3):
            sk_cur, s = jax.random.split(sk_cur)
            p_cur, os_cur, v = step(p_cur, os_cur, s)
            jax.block_until_ready(v)
        ts = []
        for _ in range(25):
            sk_cur, s = jax.random.split(sk_cur)
            t0 = time.perf_counter()
            p_cur, os_cur, v = step(p_cur, os_cur, s)
            jax.block_until_ready(v)
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[name] = {"median_ms": round(float(np.median(ts)), 4), "mean_ms": round(float(np.mean(ts)), 4)}
    out["speedup_deflated_over_exact_full_d500"] = round(
        out["exact_full_laplacian_d500"]["median_ms"] / out["deflated_asym_k8_r4"]["median_ms"], 2
    )
    return out


def run_fp32_verify(out_path: str) -> Dict[str, Any]:
    assert not jax.config.jax_enable_x64, "Requires JAX_ENABLE_X64=0"
    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "stage": "stage0a_proposalB_verification_gate",
        "d": 100,
        "seed": 0,
        "jax_version": jax.__version__,
        "devices": [str(dev) for dev in jax.devices()],
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "experiments": {},
    }

    def save_now():
        results["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, out_path)

    # Experiment 1: pde1_iso 4 new steelmen (45s equal wall-clock, identical to f92de893!) + d=500 crossover
    print("\n================ [Exp 1/3] pde1_iso 4 New Steelmen (d=100, 45s) + d=500 Crossover ================", flush=True)
    X_t1, u_t1 = build_test_set("pde1_iso", 100, n_test=10000)
    exp1 = {}
    for arm in ["veto1g_grad1_deflate", "stde_asym_m32", "sdgd_asym_m32", "exact_full_laplacian"]:
        rr = train_arm_proposalB("pde1_iso", arm, d=100, budget_s=45.0, seed=0, X_test=X_t1, u_true_test=u_t1)
        exp1[arm] = rr
        print(f"  pde1_iso | {arm:24s}: steps={rr['steps_completed']:6d} ({rr['ms_per_step']:.3f}ms/st) final_relL2={rr['final_rel_l2']} best={rr['best_rel_l2']} t@1e-2={rr['time_to_1e2_s']}s", flush=True)
    exp1["d500_exact_vs_deflated_ms"] = benchmark_d500_exact_vs_deflated()
    print(f"  d=500 crossover (B=64): Deflated={exp1['d500_exact_vs_deflated_ms']['deflated_asym_k8_r4']['median_ms']:.3f}ms vs ExactFull={exp1['d500_exact_vs_deflated_ms']['exact_full_laplacian_d500']['median_ms']:.3f}ms ({exp1['d500_exact_vs_deflated_ms']['speedup_deflated_over_exact_full_d500']:.2f}x faster!)", flush=True)
    results["experiments"]["exp1_pde1_iso_new_steelmen_45s"] = exp1
    save_now()

    # Experiment 2: pde2_quasi 120s converged duel (fair 1/26 residual scaling for ALL arms!)
    print("\n================ [Exp 2/3] pde2_quasi 120s Converged Duel (d=100, 1/(1+gamma) scaled) ================", flush=True)
    X_t2, u_t2 = build_test_set("pde2_quasi", 100, n_test=10000)
    exp2 = {}
    for arm in ["deflated_asym_T1", "exact_factor_steelman", "veto1g_grad1_deflate", "veto1a_orth_asym_eq", "stde_asym_eq", "sdgd_asym_eq"]:
        rr = train_arm_proposalB("pde2_quasi", arm, d=100, budget_s=120.0, seed=0, X_test=X_t2, u_true_test=u_t2)
        exp2[arm] = rr
        print(f"  pde2_quasi | {arm:24s}: steps={rr['steps_completed']:6d} ({rr['ms_per_step']:.3f}ms/st) final_relL2={rr['final_rel_l2']} best={rr['best_rel_l2']} t@1e-2={rr['time_to_1e2_s']}s", flush=True)
    results["experiments"]["exp2_pde2_quasi_120s"] = exp2
    save_now()

    # Experiment 3A: pde4_multipeak_sg (Non-tanh Multi-Peak Coupled Sine-Gordon, 45s)
    print("\n================ [Exp 3A/3] pde4_multipeak_sg (Non-tanh Multi-Peak Sine-Gordon, d=100, 45s) ================", flush=True)
    X_t4, u_t4 = build_test_set("pde4_multipeak_sg", 100, n_test=10000)
    exp3a = {}
    for arm in ["deflated_asym_T1", "veto1g_grad1_deflate", "veto1a_orth_asym_eq", "stde_asym_eq", "sdgd_asym_eq"]:
        rr = train_arm_proposalB("pde4_multipeak_sg", arm, d=100, budget_s=45.0, seed=0, X_test=X_t4, u_true_test=u_t4)
        exp3a[arm] = rr
        print(f"  pde4_sg    | {arm:24s}: steps={rr['steps_completed']:6d} ({rr['ms_per_step']:.3f}ms/st) final_relL2={rr['final_rel_l2']} best={rr['best_rel_l2']} t@1e-2={rr['time_to_1e2_s']}s", flush=True)
    results["experiments"]["exp3a_pde4_multipeak_sg_45s"] = exp3a
    save_now()

    # Experiment 3B: pde5_minimal_surface (Non-tanh Quasilinear Minimal Surface + Multi-Lorentzian, 45s)
    print("\n================ [Exp 3B/3] pde5_minimal_surface (Non-tanh Minimal Surface + Multi-Lorentzian, d=100, 45s) ================", flush=True)
    X_t5, u_t5 = build_test_set("pde5_minimal_surface", 100, n_test=10000)
    exp3b = {}
    for arm in ["deflated_asym_T1", "exact_factor_steelman", "veto1g_grad1_deflate", "veto1a_orth_asym_eq", "stde_asym_eq", "sdgd_asym_eq"]:
        rr = train_arm_proposalB("pde5_minimal_surface", arm, d=100, budget_s=45.0, seed=0, X_test=X_t5, u_true_test=u_t5)
        exp3b[arm] = rr
        print(f"  pde5_ms    | {arm:24s}: steps={rr['steps_completed']:6d} ({rr['ms_per_step']:.3f}ms/st) final_relL2={rr['final_rel_l2']} best={rr['best_rel_l2']} t@1e-2={rr['time_to_1e2_s']}s", flush=True)
    results["experiments"]["exp3b_pde5_minimal_surface_45s"] = exp3b
    save_now()

    print(f"\n=== ALL PROPOSAL B VERIFICATION EXPERIMENTS DONE ({results['total_wall_seconds']}s) ===", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fp64", "fp32"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.mode == "fp64":
        res = run_fp64_certs()
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2), flush=True)
        assert res["all_pass"], "FP64 cert FAILED!"
    else:
        run_fp32_verify(args.out)


if __name__ == "__main__":
    main()
