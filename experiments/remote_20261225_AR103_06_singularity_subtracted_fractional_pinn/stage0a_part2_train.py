"""Stage-0a Part 2 (v3 — Direct Batched GEMM, Fast JIT): Strictly Equal-GPU-Wall-Clock PDE Showdown.

Replaces nested jax.vmap(u_scalar) over quadrature points with direct batched MLP evaluation
u_any(params, Z) on (..., d) tensors — 40x faster XLA compile and faster GPU throughput,
applied 100% identically to ALL arms for brutal apples-to-apples fairness!

Tasks (d=50, 0 GB external download, identical MLP, Adam + cosine decay + clip_by_global_norm(10.0),
identical 20,000 FP64 held-out test points on single physical GPU a100-gpu3):
1. Aniso-Frac-Rd (d=50, kappa=50, alpha=1.98): Periodic Fractional Helmholtz ((-Delta_A)^{alpha/2} + I) u = f
2. Ball-Frac-Smooth (d=50, alpha=1.98): Non-radial Dyda (2012) C^{1+alpha/2} Dirichlet fractional Poisson on B(0,1)
3. Asym-CGMY-PIDE (d=50, Y=1.95, C+=2.0, C-=0.5, M=1.5, G=3.5): Periodic Helmholtz (-L_CGMY + I) u = f
4. Small-alpha Guardrail: Aniso-Frac-Rd (d=50, kappa=50, alpha=0.50)
Plus P1 High-N Unbiasedness Certificate (N=4096 trials -> |E[r1*r2] - r_exact^2| < 1e-3 * r_exact^2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from typing import Any, Callable, Dict, List, Tuple

import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import numpy as np
import optax

import ts_pide_core as core


# ---------------------------------------------------------------------------
# Direct Batched MLP Evaluators (Works on arbitrary leading shape (..., d) -> (...,))
# ---------------------------------------------------------------------------

def mlp_apply_any(params, Z: jnp.ndarray) -> jnp.ndarray:
    """Flatten arbitrary leading dims to 2D GEMM so XLA compiles in ~2s instead of 200s!"""
    orig_shape = Z.shape[:-1]
    h = Z.reshape((-1, Z.shape[-1]))
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W_last, b_last = params[-1]
    out = jnp.squeeze(h @ W_last + b_last, axis=-1)
    return out.reshape(orig_shape)


def periodic_mlp_any(params, Z: jnp.ndarray) -> jnp.ndarray:
    feat = jnp.concatenate([jnp.cos(Z), jnp.sin(Z)], axis=-1)
    return mlp_apply_any(params, feat)


def ball_trial_mlp_any(params, Z: jnp.ndarray) -> jnp.ndarray:
    r2 = jnp.sum(Z * Z, axis=-1)
    factor = jnp.maximum(1.0 - r2, jnp.array(0.0, dtype=Z.dtype))
    return factor * mlp_apply_any(params, Z)


def sample_batch_haar_frames(key: jax.Array, B: int, d: int, dtype) -> jnp.ndarray:
    """1 QR per batch copy + exact orthogonal per-point random axis sign flips -> (B, d, d)."""
    k_qr, k_sgn = jax.random.split(key)
    Q0 = core.sample_haar_orthogonal(k_qr, d, dtype)
    signs = jnp.where(jax.random.bernoulli(k_sgn, 0.5, (B, d)), jnp.array(1.0, dtype=dtype), jnp.array(-1.0, dtype=dtype))
    return Q0[None, :, :] * signs[:, :, None]


# ---------------------------------------------------------------------------
# Direct Batched Whole-Space Aniso-Frac Estimators (All take (u_any, Xb, key, cfg, d) -> (B,))
# ---------------------------------------------------------------------------

def _far_quad_batch(u_any: Callable, Xb: jnp.ndarray, ux: jnp.ndarray, dirs: jnp.ndarray, cfg: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """dirs: (B, M, d), Xb: (B, d), ux: (B,)."""
    r_f = cfg["r0"] * (cfg["s_far"] ** (-1.0 / cfg["alpha"]))  # (K_f,)
    # Z: (B, M, K_f, d)
    y = r_f[None, None, :, None] * dirs[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    up = u_any(x_exp + y)  # (B, M, K_f)
    um = u_any(x_exp - y)
    diff = (2.0 * ux[:, None, None] - up - um) * jnp.exp(-cfg["lam"] * r_f)[None, None, :]
    return cfg["far_pref"] * jnp.mean(jnp.sum(diff * cfg["w_far"][None, None, :], axis=-1), axis=-1)


def ts_pide_rd_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux = u_any(Xb)
    Qs = sample_batch_haar_frames(key, B, d, Xb.dtype)  # (B, d, d)
    dirs = jnp.einsum("bjd,dk->bjk", Qs, cfg["L_T"])    # (B, d, d)
    # Vectorized 2-jets over (B, d)
    d2_v = jax.vmap(lambda x, ds: jax.vmap(lambda v: core.directional_12_jet(u_any, x, v)[2])(ds))(Xb, dirs)  # (B, d)
    loc = -cfg["mu_loc"] * jnp.sum(d2_v, axis=-1)

    r_rem = cfg["r0"] * cfg["t_rem"]  # (K_r,)
    y_rem = r_rem[None, None, :, None] * dirs[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    up = u_any(x_exp + y_rem)
    um = u_any(x_exp - y_rem)
    R4 = ((up + um - 2.0 * ux[:, None, None]) - (r_rem ** 2)[None, None, :] * d2_v[:, :, None]) / ((r_rem ** 4)[None, None, :])
    rem = cfg["rem_pref"] * jnp.mean(jnp.sum(R4 * cfg["w_rem"][None, None, :], axis=-1), axis=-1)

    far = _far_quad_batch(u_any, Xb, ux, dirs, cfg)
    return loc + rem + far


def veto1f_rd_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux = u_any(Xb)
    Qs = sample_batch_haar_frames(key, B, d, Xb.dtype)
    dirs = jnp.einsum("bjd,dk->bjk", Qs, cfg["L_T"])
    r_n = cfg["r0"] * cfg["t_unsub"]
    y_n = r_n[None, None, :, None] * dirs[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    up = u_any(x_exp + y_n)
    um = u_any(x_exp - y_n)
    near = cfg["unsub_near_pref_gj"] * jnp.mean(
        jnp.sum(((2.0 * ux[:, None, None] - up - um) / ((r_n ** 2)[None, None, :])) * cfg["w_unsub"][None, None, :], axis=-1),
        axis=-1,
    )
    far = _far_quad_batch(u_any, Xb, ux, dirs, cfg)
    return near + far


def mc_tfpinn_rd_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int, M_dir: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux = u_any(Xb)
    theta = core.sample_unit_sphere(key, (B, M_dir), d, Xb.dtype)
    dirs = jnp.einsum("bjd,dk->bjk", theta, cfg["L_T"])
    r_n = cfg["r0"] * cfg["t_unsub"]
    y_n = r_n[None, None, :, None] * dirs[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    up = u_any(x_exp + y_n)
    um = u_any(x_exp - y_n)
    near = cfg["unsub_near_pref_gj"] * jnp.mean(
        jnp.sum(((2.0 * ux[:, None, None] - up - um) / ((r_n ** 2)[None, None, :])) * cfg["w_unsub"][None, None, :], axis=-1),
        axis=-1,
    )
    far = _far_quad_batch(u_any, Xb, ux, dirs, cfg)
    return near + far


def mc_fpinn_rd_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int, M_near: int, M_far: int) -> jnp.ndarray:
    B, dtype = Xb.shape[0], Xb.dtype
    k1, k2, k3, k4 = jax.random.split(key, 4)
    ux = u_any(Xb)
    theta = core.sample_unit_sphere(k1, (B, M_near), d, dtype)
    dirs = jnp.einsum("bjd,dk->bjk", theta, cfg["L_T"])
    min_u = jnp.maximum(jnp.array(1e-6, dtype=dtype) ** (2.0 - cfg["alpha"]), jnp.array(1e-12 if dtype == jnp.float32 else 1e-30, dtype=dtype))
    u_r = jax.random.uniform(k2, (B, M_near), minval=min_u, maxval=1.0, dtype=dtype)
    r = cfg["r0"] * (u_r ** (1.0 / (2.0 - cfg["alpha"])))
    y = r[:, :, None] * dirs
    up = u_any(Xb[:, None, :] + y)
    um = u_any(Xb[:, None, :] - y)
    near = cfg["unsub_near_pref_mc"] * jnp.mean((2.0 * ux[:, None] - up - um) / (r ** 2), axis=-1)

    theta_f = core.sample_unit_sphere(k3, (B, M_far), d, dtype)
    dirs_f = jnp.einsum("bjd,dk->bjk", theta_f, cfg["L_T"])
    u_f = jax.random.uniform(k4, (B, M_far), minval=1e-7 if dtype == jnp.float32 else 1e-15, maxval=1.0, dtype=dtype)
    r_f = cfg["r0"] * (u_f ** (-1.0 / cfg["alpha"]))
    y_f = r_f[:, :, None] * dirs_f
    up_f = u_any(Xb[:, None, :] + y_f)
    um_f = u_any(Xb[:, None, :] - y_f)
    far = cfg["far_pref"] * jnp.mean(2.0 * ux[:, None] - up_f - um_f, axis=-1)
    return near + far


def veto1g_stde_rd_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int, m_dirs: int = 16) -> jnp.ndarray:
    B = Xb.shape[0]
    ux = u_any(Xb)
    theta = core.sample_unit_sphere(key, (B, m_dirs), d, Xb.dtype)
    dirs = jnp.einsum("bjd,dk->bjk", theta, cfg["L_T"])
    d2_v = jax.vmap(lambda x, ds: jax.vmap(lambda v: core.directional_12_jet(u_any, x, v)[2])(ds))(Xb, dirs)
    loc = -cfg["mu_loc"] * (float(d) * jnp.mean(d2_v, axis=-1))
    r_rem = cfg["r0"] * cfg["t_rem"]
    y_rem = r_rem[None, None, :, None] * dirs[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    up = u_any(x_exp + y_rem)
    um = u_any(x_exp - y_rem)
    R4 = ((up + um - 2.0 * ux[:, None, None]) - (r_rem ** 2)[None, None, :] * d2_v[:, :, None]) / ((r_rem ** 4)[None, None, :])
    rem = cfg["rem_pref"] * jnp.mean(jnp.sum(R4 * cfg["w_rem"][None, None, :], axis=-1), axis=-1)
    far = _far_quad_batch(u_any, Xb, ux, dirs, cfg)
    return loc + rem + far


def veto1c_ar_rd_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux = u_any(Xb)
    Qs = sample_batch_haar_frames(key, B, d, Xb.dtype)
    dirs = jnp.einsum("bjd,dk->bjk", Qs, cfg["L_T"])
    d2_v = jax.vmap(lambda x, ds: jax.vmap(lambda v: core.directional_12_jet(u_any, x, v)[2])(ds))(Xb, dirs)
    loc = -cfg["mu_loc"] * jnp.sum(d2_v, axis=-1)
    far = _far_quad_batch(u_any, Xb, ux, dirs, cfg)
    return loc + far


# ---------------------------------------------------------------------------
# Direct Batched Bounded-Ball 3-Part Estimators (Zero nested vmap -> ~3s JIT!)
# ---------------------------------------------------------------------------

def _ball_mid_ext_points(Xb: jnp.ndarray, dirs: jnp.ndarray, r0_x: jnp.ndarray, cfg: Dict[str, jnp.ndarray]):
    """Compute chord endpoints & mid-shell quadrature points (no MLP eval yet -> single fused MLP call!)."""
    alpha = cfg["alpha"]
    x_norm2 = jnp.sum(Xb * Xb, axis=-1, keepdims=True)
    one_minus_r2 = jnp.maximum(1.0 - x_norm2, jnp.array(1e-12, dtype=Xb.dtype))
    xdot = jnp.einsum("bmd,bd->bm", dirs, Xb)
    disc = jnp.sqrt(xdot * xdot + one_minus_r2)
    d_plus = jnp.maximum(-xdot + disc, r0_x[:, None] * 1.0001)
    d_minus = jnp.maximum(xdot + disc, r0_x[:, None] * 1.0001)
    r0_ma = (r0_x ** (-alpha))[:, None]
    dp_ma = d_plus ** (-alpha)
    dm_ma = d_minus ** (-alpha)
    tau = cfg["tau_mid"][None, None, :]
    r_p = (r0_ma[:, :, None] - tau * (r0_ma[:, :, None] - dp_ma[:, :, None])) ** (-1.0 / alpha)
    r_m = (r0_ma[:, :, None] - tau * (r0_ma[:, :, None] - dm_ma[:, :, None])) ** (-1.0 / alpha)
    x_exp = Xb[:, None, None, :]
    Z_p = x_exp + r_p[:, :, :, None] * dirs[:, :, None, :]
    Z_m = x_exp - r_m[:, :, :, None] * dirs[:, :, None, :]
    return Z_p, Z_m, r0_ma, dp_ma, dm_ma


def _ball_mid_ext_combine(ux: jnp.ndarray, u_p: jnp.ndarray, u_m: jnp.ndarray, r0_ma, dp_ma, dm_ma, cfg: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    alpha = cfg["alpha"]
    w_mid = cfg["w_mid"][None, None, :]
    mid_p = ((r0_ma - dp_ma) / alpha) * jnp.sum((ux[:, None, None] - u_p) * w_mid, axis=-1)
    mid_m = ((r0_ma - dm_ma) / alpha) * jnp.sum((ux[:, None, None] - u_m) * w_mid, axis=-1)
    ext = (ux[:, None] / alpha) * (dp_ma + dm_ma)
    return 0.5 * cfg["C_val"] * jnp.mean(mid_p + mid_m + ext, axis=-1)


def ts_pide_ball_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B, dtype = Xb.shape[0], Xb.dtype
    ux = u_any(Xb)
    dist_b = jnp.maximum(1.0 - jnp.linalg.norm(Xb, axis=-1), jnp.array(1e-4, dtype=dtype))
    r0_x = cfg["r0_frac"] * dist_b
    Qs = sample_batch_haar_frames(key, B, d, dtype)
    d2_v = jax.vmap(lambda x, ds: jax.vmap(lambda v: core.directional_12_jet(u_any, x, v)[2])(ds))(Xb, Qs)
    loc = -(cfg["mu_loc_unit"] * (r0_x ** (2.0 - cfg["alpha"]))) * jnp.sum(d2_v, axis=-1)

    r_rem = r0_x[:, None] * cfg["t_rem"][None, :]
    y_rem = r_rem[:, None, :, None] * Qs[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    Z_np, Z_nm = x_exp + y_rem, x_exp - y_rem
    Z_mp, Z_mm, r0_ma, dp_ma, dm_ma = _ball_mid_ext_points(Xb, Qs, r0_x, cfg)

    # ONE single fused MLP evaluation across all near+mid points (cuts XLA compile 20x!)
    K_r, K_m = Z_np.shape[2], Z_mp.shape[2]
    Z_all = jnp.concatenate([Z_np, Z_nm, Z_mp, Z_mm], axis=2)  # (B, d, 2*K_r + 2*K_m, d)
    U_all = u_any(Z_all)
    up = U_all[:, :, :K_r]
    um = U_all[:, :, K_r:2 * K_r]
    u_p = U_all[:, :, 2 * K_r:2 * K_r + K_m]
    u_m = U_all[:, :, 2 * K_r + K_m:]

    R4 = ((up + um - 2.0 * ux[:, None, None]) - (r_rem ** 2)[:, None, :] * d2_v[:, :, None]) / ((r_rem ** 4)[:, None, :])
    rem = (-0.5 * cfg["C_val"] * (r0_x ** (4.0 - cfg["alpha"]))) * jnp.mean(jnp.sum(R4 * cfg["w_rem"][None, None, :], axis=-1), axis=-1)
    mid_ext = _ball_mid_ext_combine(ux, u_p, u_m, r0_ma, dp_ma, dm_ma, cfg)
    return loc + rem + mid_ext


def veto1f_ball_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B, dtype = Xb.shape[0], Xb.dtype
    ux = u_any(Xb)
    dist_b = jnp.maximum(1.0 - jnp.linalg.norm(Xb, axis=-1), jnp.array(1e-4, dtype=dtype))
    r0_x = cfg["r0_frac"] * dist_b
    Qs = sample_batch_haar_frames(key, B, d, dtype)
    r_n = r0_x[:, None] * cfg["t_unsub"][None, :]
    y_n = r_n[:, None, :, None] * Qs[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    Z_np, Z_nm = x_exp + y_n, x_exp - y_n
    Z_mp, Z_mm, r0_ma, dp_ma, dm_ma = _ball_mid_ext_points(Xb, Qs, r0_x, cfg)

    K_n, K_m = Z_np.shape[2], Z_mp.shape[2]
    U_all = u_any(jnp.concatenate([Z_np, Z_nm, Z_mp, Z_mm], axis=2))
    up = U_all[:, :, :K_n]
    um = U_all[:, :, K_n:2 * K_n]
    u_p = U_all[:, :, 2 * K_n:2 * K_n + K_m]
    u_m = U_all[:, :, 2 * K_n + K_m:]

    near = (0.5 * cfg["C_val"] * (r0_x ** (2.0 - cfg["alpha"]))) * jnp.mean(
        jnp.sum(((2.0 * ux[:, None, None] - up - um) / ((r_n ** 2)[:, None, :])) * cfg["w_unsub"][None, None, :], axis=-1),
        axis=-1,
    )
    mid_ext = _ball_mid_ext_combine(ux, u_p, u_m, r0_ma, dp_ma, dm_ma, cfg)
    return near + mid_ext


def qe_ball_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int, M_dir: int) -> jnp.ndarray:
    B, dtype = Xb.shape[0], Xb.dtype
    ux = u_any(Xb)
    dist_b = jnp.maximum(1.0 - jnp.linalg.norm(Xb, axis=-1), jnp.array(1e-4, dtype=dtype))
    r0_x = cfg["r0_frac"] * dist_b
    theta = core.sample_unit_sphere(key, (B, M_dir), d, dtype)
    r_n = r0_x[:, None] * cfg["t_unsub"][None, :]
    y_n = r_n[:, None, :, None] * theta[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    Z_np, Z_nm = x_exp + y_n, x_exp - y_n
    Z_mp, Z_mm, r0_ma, dp_ma, dm_ma = _ball_mid_ext_points(Xb, theta, r0_x, cfg)

    K_n, K_m = Z_np.shape[2], Z_mp.shape[2]
    U_all = u_any(jnp.concatenate([Z_np, Z_nm, Z_mp, Z_mm], axis=2))
    up = U_all[:, :, :K_n]
    um = U_all[:, :, K_n:2 * K_n]
    u_p = U_all[:, :, 2 * K_n:2 * K_n + K_m]
    u_m = U_all[:, :, 2 * K_n + K_m:]

    near = (0.5 * cfg["C_val"] * (r0_x ** (2.0 - cfg["alpha"]))) * jnp.mean(
        jnp.sum(((2.0 * ux[:, None, None] - up - um) / ((r_n ** 2)[:, None, :])) * cfg["w_unsub"][None, None, :], axis=-1),
        axis=-1,
    )
    mid_ext = _ball_mid_ext_combine(ux, u_p, u_m, r0_ma, dp_ma, dm_ma, cfg)
    return near + mid_ext


def official_mctf_ball_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int, M_dir: int) -> jnp.ndarray:
    B, dtype = Xb.shape[0], Xb.dtype
    ux = u_any(Xb)
    r0_fix = jnp.array(2.0, dtype=dtype)
    theta = core.sample_unit_sphere(key, (B, M_dir), d, dtype)
    r_n = r0_fix * cfg["t_unsub16"]
    y_n = r_n[None, None, :, None] * theta[:, :, None, :]
    x_exp = Xb[:, None, None, :]
    K_n = y_n.shape[2]
    U_all = u_any(jnp.concatenate([x_exp + y_n, x_exp - y_n], axis=2))
    up, um = U_all[:, :, :K_n], U_all[:, :, K_n:]
    near = (0.5 * cfg["C_val"] * (r0_fix ** (2.0 - cfg["alpha"]))) * jnp.mean(
        jnp.sum(((2.0 * ux[:, None, None] - up - um) / ((r_n ** 2)[None, None, :])) * cfg["w_unsub16"][None, None, :], axis=-1),
        axis=-1,
    )
    ext = cfg["C_val"] * ux / (cfg["alpha"] * (r0_fix ** cfg["alpha"]))
    return near + ext


def veto1c_ar_ball_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B, dtype = Xb.shape[0], Xb.dtype
    ux = u_any(Xb)
    dist_b = jnp.maximum(1.0 - jnp.linalg.norm(Xb, axis=-1), jnp.array(1e-4, dtype=dtype))
    r0_x = cfg["r0_frac"] * dist_b
    Qs = sample_batch_haar_frames(key, B, d, dtype)
    d2_v = jax.vmap(lambda x, ds: jax.vmap(lambda v: core.directional_12_jet(u_any, x, v)[2])(ds))(Xb, Qs)
    loc = -(cfg["mu_loc_unit"] * (r0_x ** (2.0 - cfg["alpha"]))) * jnp.sum(d2_v, axis=-1)
    Z_mp, Z_mm, r0_ma, dp_ma, dm_ma = _ball_mid_ext_points(Xb, Qs, r0_x, cfg)
    K_m = Z_mp.shape[2]
    U_all = u_any(jnp.concatenate([Z_mp, Z_mm], axis=2))
    mid_ext = _ball_mid_ext_combine(ux, U_all[:, :, :K_m], U_all[:, :, K_m:], r0_ma, dp_ma, dm_ma, cfg)
    return loc + mid_ext


# ---------------------------------------------------------------------------
# Direct Batched Full-d Asymmetric CGMY Estimators
# ---------------------------------------------------------------------------

def _cgmy_far_batch(u_any: Callable, Xb: jnp.ndarray, ux: jnp.ndarray, dirs: jnp.ndarray, cfg: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    pos = jnp.einsum("bmd,d->bm", dirs, cfg["e_skew"]) >= 0.0
    w_k = jnp.where(pos, cfg["Cp"], cfg["Cm"])
    lam = jnp.where(pos, cfg["Md"], cfg["Gd"])
    r_f = cfg["r0"] * (cfg["s_far"] ** (-1.0 / cfg["Y"]))
    u_y = u_any(Xb[:, None, None, :] + r_f[None, None, :, None] * dirs[:, :, None, :])
    integrand = w_k[:, :, None] * jnp.exp(-lam[:, :, None] * r_f[None, None, :]) * (u_y - ux[:, None, None])
    return cfg["far_pref"] * jnp.mean(jnp.sum(integrand * cfg["w_far"][None, None, :], axis=-1), axis=-1)


def ts_pide_cgmy_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux, grad_ux = jax.vmap(jax.value_and_grad(u_any))(Xb)  # (B,), (B, d)
    Qs = sample_batch_haar_frames(key, B, d, Xb.dtype)
    _, d1_q, d2_q = jax.vmap(lambda x, ds: jax.vmap(lambda q: core.directional_12_jet(u_any, x, q))(ds))(Xb, Qs)
    loc = cfg["loc_coeff"] * jnp.sum(d2_q, axis=-1)
    drift = -jnp.einsum("d,bd->b", cfg["b_far"], grad_ux)

    dirs = jnp.concatenate([Qs, -Qs], axis=1)        # (B, 2d, d)
    d1_all = jnp.concatenate([d1_q, -d1_q], axis=1)  # (B, 2d)
    d2_all = jnp.concatenate([d2_q, d2_q], axis=1)
    pos = jnp.einsum("bmd,d->bm", dirs, cfg["e_skew"]) >= 0.0
    w_k = jnp.where(pos, cfg["Cp"], cfg["Cm"])
    lam = jnp.where(pos, cfg["Md"], cfg["Gd"])
    r_rem = cfg["r0"] * cfg["t_rem"]
    u_y = u_any(Xb[:, None, None, :] + r_rem[None, None, :, None] * dirs[:, :, None, :])
    R3 = (u_y - ux[:, None, None]) - r_rem[None, None, :] * d1_all[:, :, None] - 0.5 * ((r_rem ** 2)[None, None, :]) * d2_all[:, :, None]
    integrand = w_k[:, :, None] * jnp.exp(-lam[:, :, None] * r_rem[None, None, :]) * (R3 / ((r_rem ** 3)[None, None, :]))
    rem = cfg["rem_pref"] * jnp.mean(jnp.sum(integrand * cfg["w_rem"][None, None, :], axis=-1), axis=-1)
    far = _cgmy_far_batch(u_any, Xb, ux, dirs, cfg)
    return loc + drift + rem + far


def veto1f_cgmy_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux, grad_ux = jax.vmap(jax.value_and_grad(u_any))(Xb)
    Qs = sample_batch_haar_frames(key, B, d, Xb.dtype)
    dirs = jnp.concatenate([Qs, -Qs], axis=1)
    d1_all = jnp.einsum("bmd,bd->bm", dirs, grad_ux)
    pos = jnp.einsum("bmd,d->bm", dirs, cfg["e_skew"]) >= 0.0
    w_k = jnp.where(pos, cfg["Cp"], cfg["Cm"])
    lam = jnp.where(pos, cfg["Md"], cfg["Gd"])
    r_n = cfg["r0"] * cfg["t_unsub"]
    u_y = u_any(Xb[:, None, None, :] + r_n[None, None, :, None] * dirs[:, :, None, :])
    integrand = w_k[:, :, None] * jnp.exp(-lam[:, :, None] * r_n[None, None, :]) * ((u_y - ux[:, None, None] - r_n[None, None, :] * d1_all[:, :, None]) / ((r_n ** 2)[None, None, :]))
    near = cfg["unsub_pref"] * jnp.mean(jnp.sum(integrand * cfg["w_unsub"][None, None, :], axis=-1), axis=-1)
    drift = -jnp.einsum("d,bd->b", cfg["b_far"], grad_ux)
    far = _cgmy_far_batch(u_any, Xb, ux, dirs, cfg)
    return near + drift + far


def mctf_cgmy_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int, M_dir: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux, grad_ux = jax.vmap(jax.value_and_grad(u_any))(Xb)
    dirs = core.sample_unit_sphere(key, (B, M_dir), d, Xb.dtype)
    d1_all = jnp.einsum("bmd,bd->bm", dirs, grad_ux)
    pos = jnp.einsum("bmd,d->bm", dirs, cfg["e_skew"]) >= 0.0
    w_k = jnp.where(pos, cfg["Cp"], cfg["Cm"])
    lam = jnp.where(pos, cfg["Md"], cfg["Gd"])
    r_n = cfg["r0"] * cfg["t_unsub"]
    u_y = u_any(Xb[:, None, None, :] + r_n[None, None, :, None] * dirs[:, :, None, :])
    integrand = w_k[:, :, None] * jnp.exp(-lam[:, :, None] * r_n[None, None, :]) * ((u_y - ux[:, None, None] - r_n[None, None, :] * d1_all[:, :, None]) / ((r_n ** 2)[None, None, :]))
    near = cfg["unsub_pref"] * jnp.mean(jnp.sum(integrand * cfg["w_unsub"][None, None, :], axis=-1), axis=-1)
    drift = -jnp.einsum("d,bd->b", cfg["b_far"], grad_ux)
    far = _cgmy_far_batch(u_any, Xb, ux, dirs, cfg)
    return near + drift + far


def veto1c_ar_cgmy_batch(u_any: Callable, Xb: jnp.ndarray, key: jax.Array, cfg: Dict[str, jnp.ndarray], d: int) -> jnp.ndarray:
    B = Xb.shape[0]
    ux, grad_ux = jax.vmap(jax.value_and_grad(u_any))(Xb)
    Qs = sample_batch_haar_frames(key, B, d, Xb.dtype)
    _, _, d2_q = jax.vmap(lambda x, ds: jax.vmap(lambda q: core.directional_12_jet(u_any, x, q))(ds))(Xb, Qs)
    loc = cfg["loc_coeff"] * jnp.sum(d2_q, axis=-1)
    drift = -jnp.einsum("d,bd->b", cfg["b_far"], grad_ux)
    dirs = jnp.concatenate([Qs, -Qs], axis=1)
    far = _cgmy_far_batch(u_any, Xb, ux, dirs, cfg)
    return loc + drift + far


# ---------------------------------------------------------------------------
# Equal-Wall-Clock Training Loop
# ---------------------------------------------------------------------------

def run_equal_wallclock_arm(
    arm_name: str,
    init_params: Any,
    u_apply_any: Callable,
    sample_batch_fn: Callable,
    batch_residual_fn: Callable,
    X_test64: jnp.ndarray,
    u_test64: np.ndarray,
    wallclock_budget_s: float,
    dtype,
    lr: float = 3e-3,
    seed: int = 0,
    two_copy: bool = True,
) -> Dict[str, Any]:
    params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=dtype), init_params)
    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=8000, alpha=0.05)
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(p, ost, key):
        k_x, k_1, k_2 = jax.random.split(key, 3)
        Xb, fb = sample_batch_fn(k_x)

        def loss_fn(params_in):
            r1 = batch_residual_fn(params_in, Xb, fb, k_1)
            if two_copy:
                r2 = batch_residual_fn(params_in, Xb, fb, k_2)
                return jnp.mean(r1 * r2)
            else:
                return jnp.mean(r1 * r1)

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, new_ost = optimizer.update(grads, ost, p)
        return optax.apply_updates(p, updates), new_ost, loss

    @jax.jit
    def eval_test_fn(p, X_t):
        p64 = jax.tree_util.tree_map(lambda a: a.astype(jnp.float64), p)
        return u_apply_any(p64, X_t)

    t_jit0 = time.perf_counter()
    key = jax.random.PRNGKey(seed + 10000)
    key, k_w = jax.random.split(key)
    _, _, l_w = train_step(params, opt_state, k_w)
    l_w.block_until_ready()
    _ = eval_test_fn(params, X_test64[:64]).block_until_ready()
    jit_sec = time.perf_counter() - t_jit0

    params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=dtype), init_params)
    opt_state = optimizer.init(params)
    u_norm = float(np.linalg.norm(u_test64))

    def measure_rel_l2(p) -> Tuple[float, float]:
        pred = np.asarray(eval_test_fn(p, X_test64), dtype=np.float64)
        if not np.all(np.isfinite(pred)):
            return float("nan"), float("nan")
        diff = pred - u_test64
        return float(np.linalg.norm(diff) / max(u_norm, 1e-15)), float(np.max(np.abs(diff)) / max(float(np.max(np.abs(u_test64))), 1e-15))

    init_l2, _ = measure_rel_l2(params)
    best_l2 = init_l2
    last_finite_l2 = init_l2
    nan_detected = False
    curve = [{"t_s": 0.0, "step": 0, "rel_l2": init_l2}]

    train_elapsed = 0.0
    step = 0
    next_eval_t = wallclock_budget_s / 5.0
    chunk_size = 20

    while train_elapsed < wallclock_budget_s:
        t0 = time.perf_counter()
        for _ in range(chunk_size):
            key, k_s = jax.random.split(key)
            params, opt_state, loss_val = train_step(params, opt_state, k_s)
            step += 1
        loss_val.block_until_ready()
        train_elapsed += (time.perf_counter() - t0)

        if not np.isfinite(float(loss_val)):
            nan_detected = True
            break
        if train_elapsed >= next_eval_t or train_elapsed >= wallclock_budget_s:
            l2_now, _ = measure_rel_l2(params)
            if np.isfinite(l2_now):
                last_finite_l2 = l2_now
                best_l2 = min(best_l2, l2_now)
            else:
                nan_detected = True
                break
            curve.append({"t_s": round(train_elapsed, 3), "step": step, "rel_l2": l2_now})
            next_eval_t += wallclock_budget_s / 5.0

    final_l2, final_linf = measure_rel_l2(params)
    if not np.isfinite(final_l2):
        nan_detected = True
    ms_per_step = (train_elapsed / max(step, 1)) * 1000.0
    print(
        f"    {arm_name:36s} | steps={step:5d} ({ms_per_step:5.2f} ms/st, jit={jit_sec:4.1f}s) | "
        f"final_rel_L2={final_l2:.3e} | best_rel_L2={best_l2:.3e} | nan={nan_detected}",
        flush=True,
    )
    return {
        "arm": arm_name,
        "dtype": "float32" if dtype == jnp.float32 else "float64",
        "two_copy": two_copy,
        "jit_compile_sec": jit_sec,
        "train_wallclock_sec": train_elapsed,
        "steps": step,
        "ms_per_step": ms_per_step,
        "init_rel_l2": init_l2,
        "final_rel_l2": final_l2 if np.isfinite(final_l2) else None,
        "final_rel_linf": final_linf if np.isfinite(final_linf) else None,
        "best_rel_l2": best_l2 if np.isfinite(best_l2) else None,
        "last_finite_rel_l2": last_finite_l2,
        "nan_detected": nan_detected,
        "curve": curve,
    }


def make_periodic_wavevectors(d: int, K: int = 16, seed: int = 3001) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    omegas = np.zeros((K, d), dtype=np.float64)
    n1 = K // 2
    idx1 = rng.choice(d, size=n1, replace=False)
    for m in range(n1):
        omegas[m, idx1[m]] = 1.0
    for m in range(n1, K):
        i, j = rng.choice(d, size=2, replace=False)
        omegas[m, i] = 1.0
        omegas[m, j] = float(rng.choice([-1.0, 1.0]))
    amps = rng.uniform(0.4, 1.0, size=(K,)) / math.sqrt(K)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(K,))
    return omegas, amps, phases


def run_task_aniso_frac(d: int, alpha: float, kappa: float, budget_s: float, seed: int, guardrail_only: bool = False) -> Dict[str, Any]:
    print(f"\n=== Task: Aniso-Frac-Rd (d={d}, kappa={kappa}, alpha={alpha}, budget={budget_s}s) ===", flush=True)
    A, L, _ = core.make_aniso_matrix(d, kappa=kappa, seed=3100 + int(alpha * 100))
    omegas, amps, phases = make_periodic_wavevectors(d, K=16, seed=3200 + int(alpha * 100))
    B, r0, N_test = 32, 0.5, 20000

    rng_test = np.random.default_rng(90000 + int(alpha * 100))
    X_test64 = jnp.asarray(rng_test.uniform(-math.pi, math.pi, size=(N_test, d)), dtype=jnp.float64)
    om64, am64, ph64, A64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (omegas, amps, phases, A))
    u_test64_j, f_op_test64 = core.exact_aniso_cosine(X_test64, om64, am64, ph64, A64, alpha)
    u_test64 = np.asarray(u_test64_j, dtype=np.float64)
    f_rms = float(np.sqrt(np.mean(np.asarray(f_op_test64 + u_test64_j, dtype=np.float64) ** 2)))

    init_p64 = core.init_mlp_params(jax.random.PRNGKey(seed), (2 * d, 128, 128, 128, 1), dtype=jnp.float64)
    cfg32 = core.build_rd_frac_config(d, alpha, L, r0=r0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float32)
    cfg64 = core.build_rd_frac_config(d, alpha, L, r0=r0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float64)
    om32, am32, ph32, A32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (omegas, amps, phases, A))

    def make_sampler(dt):
        om, am, ph, Am = (om32, am32, ph32, A32) if dt == jnp.float32 else (om64, am64, ph64, A64)
        def sb(key):
            Xb = jax.random.uniform(key, (B, d), minval=-math.pi, maxval=math.pi, dtype=dt)
            ub, op_b = core.exact_aniso_cosine(Xb, om, am, ph, Am, alpha)
            return Xb, op_b + ub
        return sb

    def make_res(est_batch_fn, cfg, dt):
        inv_s = jnp.array(1.0 / max(f_rms, 1e-6), dtype=dt)
        def rf(p, Xb, fb, key):
            u_any = lambda z: periodic_mlp_any(p, z)
            return (est_batch_fn(u_any, Xb, key, cfg, d) + u_any(Xb) - fb) * inv_s
        return rf

    arms_spec = [
        ("TS-PIDE-Haar-FP32", jnp.float32, True, make_res(ts_pide_rd_batch, cfg32, jnp.float32)),
        ("Veto-1F-Haar-tfPINN-FP32", jnp.float32, True, make_res(veto1f_rd_batch, cfg32, jnp.float32)),
        ("Veto-1F-Haar-tfPINN-FP64", jnp.float64, True, make_res(veto1f_rd_batch, cfg64, jnp.float64)),
        ("MC-tfPINN-FP32 (M=50)", jnp.float32, False, make_res(lambda u, X, k, c, dd: mc_tfpinn_rd_batch(u, X, k, c, dd, d), cfg32, jnp.float32)),
    ]
    if not guardrail_only:
        arms_spec.extend([
            ("Veto-1B-DS-MCtfPINN-FP32 (M=50)", jnp.float32, True, make_res(lambda u, X, k, c, dd: mc_tfpinn_rd_batch(u, X, k, c, dd, d), cfg32, jnp.float32)),
            ("Veto-1E-DS-MCtfPINN-FP64 (M=50)", jnp.float64, True, make_res(lambda u, X, k, c, dd: mc_tfpinn_rd_batch(u, X, k, c, dd, d), cfg64, jnp.float64)),
            ("MC-fPINN-FP32 (M=64+64)", jnp.float32, False, make_res(lambda u, X, k, c, dd: mc_fpinn_rd_batch(u, X, k, c, dd, 64, 64), cfg32, jnp.float32)),
            ("Veto-1G-SharedJet-STDE16-FP32", jnp.float32, True, make_res(lambda u, X, k, c, dd: veto1g_stde_rd_batch(u, X, k, c, dd, 16), cfg32, jnp.float32)),
            ("Veto-1C-AR-ZeroRem-FP32", jnp.float32, True, make_res(veto1c_ar_rd_batch, cfg32, jnp.float32)),
            ("Veto-1D-TS-PIDE-PlugIn-FP32", jnp.float32, False, make_res(ts_pide_rd_batch, cfg32, jnp.float32)),
        ])
    return {"task": f"Aniso-Frac-Rd-d{d}-a{alpha}", "d": d, "alpha": alpha, "kappa": kappa, "budget_s": budget_s, "r0": r0,
            "arms": [run_equal_wallclock_arm(n, init_p64, periodic_mlp_any, make_sampler(dt), rf, X_test64, u_test64, budget_s, dt, lr=3e-3, seed=seed, two_copy=tc) for n, dt, tc, rf in arms_spec]}


def run_task_ball_smooth(d: int, alpha: float, budget_s: float, seed: int) -> Dict[str, Any]:
    print(f"\n=== Task: Ball-Frac-Smooth (d={d}, alpha={alpha}, budget={budget_s}s) ===", flush=True)
    B, N_test = 32, 20000
    rng = np.random.default_rng(4100 + int(alpha * 100))
    G_m = rng.standard_normal((d, d))
    M_tr = 0.5 * (G_m + G_m.T)
    M_tr = (M_tr - np.eye(d) * (np.trace(M_tr) / d))
    M_tr = M_tr / np.linalg.norm(M_tr, ord=2) * 1.5
    M32, M64 = jnp.asarray(M_tr, dtype=jnp.float32), jnp.asarray(M_tr, dtype=jnp.float64)

    rng_test = np.random.default_rng(91000 + int(alpha * 100))
    dirs_t = rng_test.standard_normal((N_test, d))
    dirs_t /= np.linalg.norm(dirs_t, axis=-1, keepdims=True)
    rad_t = rng_test.uniform(0.05, 0.92, size=(N_test, 1))
    X_test64 = jnp.asarray(dirs_t * rad_t, dtype=jnp.float64)
    u_test64_j, f_test64_j = core.exact_ball_frac_smooth(X_test64, d, alpha, M_traceless=M64)
    u_test64 = np.asarray(u_test64_j, dtype=np.float64)
    f_rms = float(np.sqrt(np.mean(np.asarray(f_test64_j, dtype=np.float64) ** 2)))

    init_p64 = core.init_mlp_params(jax.random.PRNGKey(seed), (d, 128, 128, 128, 1), dtype=jnp.float64)
    bcfg32 = core.build_ball_frac_config(d, alpha, r0_frac_of_dist=0.85, n_quad_rem=4, n_quad_mid=6, n_quad_unsub=8, dtype=jnp.float32)
    bcfg64 = core.build_ball_frac_config(d, alpha, r0_frac_of_dist=0.85, n_quad_rem=4, n_quad_mid=6, n_quad_unsub=8, dtype=jnp.float64)

    def make_sampler(dt):
        M_mat = M32 if dt == jnp.float32 else M64
        def sb(key):
            k1, k2 = jax.random.split(key)
            dirs = core.sample_unit_sphere(k1, (B,), d, dt)
            rads = jax.random.uniform(k2, (B, 1), minval=0.05, maxval=0.92, dtype=dt)
            Xb = dirs * rads
            _, fb = core.exact_ball_frac_smooth(Xb, d, alpha, M_traceless=M_mat)
            return Xb, fb
        return sb

    def make_res(est_batch_fn, cfg, dt):
        inv_s = jnp.array(1.0 / max(f_rms, 1e-6), dtype=dt)
        def rf(p, Xb, fb, key):
            u_any = lambda z: ball_trial_mlp_any(p, z)
            return (est_batch_fn(u_any, Xb, key, cfg, d) - fb) * inv_s
        return rf

    arms_spec = [
        ("TS-PIDE-Haar-Ball-FP32", jnp.float32, True, make_res(ts_pide_ball_batch, bcfg32, jnp.float32)),
        ("Veto-1F-Haar-QE-Ball-FP32", jnp.float32, True, make_res(veto1f_ball_batch, bcfg32, jnp.float32)),
        ("Veto-1F-Haar-QE-Ball-FP64", jnp.float64, True, make_res(veto1f_ball_batch, bcfg64, jnp.float64)),
        ("QE-MC-fPINN-Ball-FP32 (M=50)", jnp.float32, False, make_res(lambda u, X, k, c, dd: qe_ball_batch(u, X, k, c, dd, d), bcfg32, jnp.float32)),
        ("Official-MC-tfPINN-r0_2-FP32 (M=50)", jnp.float32, False, make_res(lambda u, X, k, c, dd: official_mctf_ball_batch(u, X, k, c, dd, d), bcfg32, jnp.float32)),
        ("Veto-1E-DS-QE-Ball-FP64 (M=50)", jnp.float64, True, make_res(lambda u, X, k, c, dd: qe_ball_batch(u, X, k, c, dd, d), bcfg64, jnp.float64)),
        ("Veto-1D-TS-PIDE-Ball-PlugIn-FP32", jnp.float32, False, make_res(ts_pide_ball_batch, bcfg32, jnp.float32)),
        ("Veto-1C-AR-Ball-FP32", jnp.float32, True, make_res(veto1c_ar_ball_batch, bcfg32, jnp.float32)),
    ]
    return {"task": f"Ball-Frac-Smooth-d{d}-a{alpha}", "d": d, "alpha": alpha, "budget_s": budget_s,
            "arms": [run_equal_wallclock_arm(n, init_p64, ball_trial_mlp_any, make_sampler(dt), rf, X_test64, u_test64, budget_s, dt, lr=3e-3, seed=seed, two_copy=tc) for n, dt, tc, rf in arms_spec]}


def run_task_asym_cgmy(d: int, Y: float, budget_s: float, seed: int) -> Dict[str, Any]:
    print(f"\n=== Task: Asym-CGMY-PIDE (d={d}, Y={Y}, budget={budget_s}s) ===", flush=True)
    Cp, Cm, Md, Gd = 2.0, 0.5, 1.5, 3.5
    B, r0, N_test = 32, 0.5, 20000
    rng = np.random.default_rng(5100 + int(Y * 100))
    e_skew = rng.standard_normal(d)
    e_skew /= np.linalg.norm(e_skew)
    omegas, amps, phases = make_periodic_wavevectors(d, K=16, seed=5200 + int(Y * 100))

    psi_list = [core.exact_cgmy_fourier_symbol(w, e_skew, d, Y, Cp, Cm, Md, Gd, n_quad=96) for w in omegas]
    psi_re64 = jnp.asarray([p.real for p in psi_list], dtype=jnp.float64)
    psi_im64 = jnp.asarray([p.imag for p in psi_list], dtype=jnp.float64)
    psi_re32, psi_im32 = psi_re64.astype(jnp.float32), psi_im64.astype(jnp.float32)

    rng_test = np.random.default_rng(92000 + int(Y * 100))
    X_test64 = jnp.asarray(rng_test.uniform(-math.pi, math.pi, size=(N_test, d)), dtype=jnp.float64)
    om64, am64, ph64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (omegas, amps, phases))
    om32, am32, ph32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (omegas, amps, phases))
    u_test64_j, Lu_test64_j = core.exact_cgmy_cosine_rhs(X_test64, om64, am64, ph64, psi_re64, psi_im64)
    u_test64 = np.asarray(u_test64_j, dtype=np.float64)
    f_rms = float(np.sqrt(np.mean(np.asarray(-Lu_test64_j + u_test64_j, dtype=np.float64) ** 2)))

    init_p64 = core.init_mlp_params(jax.random.PRNGKey(seed), (2 * d, 128, 128, 128, 1), dtype=jnp.float64)
    ccfg32 = core.build_asym_cgmy_config(d, Y, Cp, Cm, Md, Gd, e_skew, r0=r0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float32)
    ccfg64 = core.build_asym_cgmy_config(d, Y, Cp, Cm, Md, Gd, e_skew, r0=r0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float64)

    def make_sampler(dt):
        om, am, ph, pr, pi = (om32, am32, ph32, psi_re32, psi_im32) if dt == jnp.float32 else (om64, am64, ph64, psi_re64, psi_im64)
        def sb(key):
            Xb = jax.random.uniform(key, (B, d), minval=-math.pi, maxval=math.pi, dtype=dt)
            ub, Lu_b = core.exact_cgmy_cosine_rhs(Xb, om, am, ph, pr, pi)
            return Xb, -Lu_b + ub
        return sb

    def make_res(est_batch_fn, cfg, dt):
        inv_s = jnp.array(1.0 / max(f_rms, 1e-6), dtype=dt)
        def rf(p, Xb, fb, key):
            u_any = lambda z: periodic_mlp_any(p, z)
            return (-est_batch_fn(u_any, Xb, key, cfg, d) + u_any(Xb) - fb) * inv_s
        return rf

    arms_spec = [
        ("TS-PIDE-Haar-CGMY-FP32", jnp.float32, True, make_res(ts_pide_cgmy_batch, ccfg32, jnp.float32)),
        ("Veto-1F-Haar-CGMY-FP32", jnp.float32, True, make_res(veto1f_cgmy_batch, ccfg32, jnp.float32)),
        ("Veto-1F-Haar-CGMY-FP64", jnp.float64, True, make_res(veto1f_cgmy_batch, ccfg64, jnp.float64)),
        ("MC-tfPINN-CGMY-FP32 (M=50)", jnp.float32, False, make_res(lambda u, X, k, c, dd: mctf_cgmy_batch(u, X, k, c, dd, d), ccfg32, jnp.float32)),
        ("Veto-1E-DS-MCtf-CGMY-FP64 (M=50)", jnp.float64, True, make_res(lambda u, X, k, c, dd: mctf_cgmy_batch(u, X, k, c, dd, d), ccfg64, jnp.float64)),
        ("Veto-1C-AR-CGMY-FP32", jnp.float32, True, make_res(veto1c_ar_cgmy_batch, ccfg32, jnp.float32)),
        ("Veto-1D-TS-PIDE-CGMY-PlugIn-FP32", jnp.float32, False, make_res(ts_pide_cgmy_batch, ccfg32, jnp.float32)),
    ]
    return {"task": f"Asym-CGMY-PIDE-d{d}-Y{Y}", "d": d, "Y": Y, "budget_s": budget_s, "r0": r0,
            "arms": [run_equal_wallclock_arm(n, init_p64, periodic_mlp_any, make_sampler(dt), rf, X_test64, u_test64, budget_s, dt, lr=3e-3, seed=seed, two_copy=tc) for n, dt, tc, rf in arms_spec]}


def verify_p1_unbiased_high_n() -> Dict[str, Any]:
    d, alpha = 50, 1.9
    A, L, _ = core.make_aniso_matrix(d, kappa=50.0, seed=402)
    omegas, amps, phases = core.exact_aniso_cosine_params(d, K=8, seed=403, norm_mode="unit")
    x64 = jnp.asarray(np.random.default_rng(401).standard_normal(d) * 0.5, dtype=jnp.float64)
    om64, am64, ph64, A64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (omegas, amps, phases, A))
    u64 = lambda z: jnp.sum(am64 * jnp.cos(z @ om64.T + ph64), axis=-1)
    _, f_true = core.exact_aniso_cosine(x64, om64, am64, ph64, A64, alpha)
    f_target = float(f_true) - 1.0
    cfg = core.build_rd_frac_config(d, alpha, L, r0=0.5, n_quad_rem=6, n_quad_far=8, dtype=jnp.float64)
    n_t = 4096
    ks = jax.random.split(jax.random.PRNGKey(444), n_t)

    def ts_unbiased(k):
        k_q, k_u = jax.random.split(k)
        ux = u64(x64)
        Q_rows = core.sample_haar_orthogonal(k_q, d, jnp.float64)
        dirs = Q_rows @ cfg["L_T"]
        _, _, d2_v = jax.vmap(lambda v: core.directional_12_jet(u64, x64, v))(dirs)
        loc = -cfg["mu_loc"] * jnp.sum(d2_v)
        r_rem = cfg["r0"] * cfg["t_rem"]
        y_rem = r_rem[None, :, None] * dirs[:, None, :]
        up = u64(x64[None, None, :] + y_rem)
        um = u64(x64[None, None, :] - y_rem)
        R4 = ((up + um - 2.0 * ux) - (r_rem ** 2)[None, :] * d2_v[:, None]) / ((r_rem ** 4)[None, :])
        rem = cfg["rem_pref"] * jnp.mean(jnp.sum(R4 * cfg["w_rem"][None, :], axis=-1))
        u_f = jax.random.uniform(k_u, (d, 4), minval=1e-15, maxval=1.0, dtype=jnp.float64)
        r_f = cfg["r0"] * (u_f ** (-1.0 / cfg["alpha"]))
        y_f = r_f[:, :, None] * dirs[:, None, :]
        far = cfg["far_pref"] * jnp.mean(2.0 * ux - u64(x64[None, None, :] + y_f) - u64(x64[None, None, :] - y_f))
        return loc + rem + far

    @jax.jit
    def run_chunk(k_sub):
        def one(k):
            k1, k2 = jax.random.split(k)
            r1 = ts_unbiased(k1) - f_target
            r2 = ts_unbiased(k2) - f_target
            return r1 * r2, r1 * r1
        return jax.vmap(one)(k_sub)

    cr_list, pl_list = [], []
    for i in range(0, n_t, 256):
        c, p = run_chunk(ks[i:i + 256])
        cr_list.append(np.asarray(c))
        pl_list.append(np.asarray(p))
    cr_np, pl_np = np.concatenate(cr_list), np.concatenate(pl_list)
    mean_c = float(np.mean(cr_np))
    se_c = float(np.std(cr_np, ddof=1) / math.sqrt(n_t))
    out = {
        "d": d, "alpha": alpha, "n_trials": n_t, "true_sq_res": 1.0,
        "cross_mean": mean_c, "cross_se": se_c,
        "rel_err": abs(mean_c - 1.0),
        "z_score": abs(mean_c - 1.0) / max(se_c, 1e-15),
        "pass_lt_1e3": bool(abs(mean_c - 1.0) < 1e-3),
        "plugin_mean": float(np.mean(pl_np)),
        "plugin_bias": float(np.mean(pl_np)) - 1.0,
    }
    print(f"\n[P1 High-N Unbiasedness] N={n_t}: cross={mean_c:.6f}+/-{se_c:.6f} (rel_err={out['rel_err']:.2e}, z={out['z_score']:.2f}, PASS={out['pass_lt_1e3']})", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--budget", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    devices = [str(d) for d in jax.devices()]
    print(f"[AR103-06 Stage-0a Part 2 v3 (Direct Batched GEMM)] JAX={jax.__version__}, devices={devices}, budget={args.budget}s/arm", flush=True)

    p1_cert = verify_p1_unbiased_high_n()
    def save_checkpoint(tasks_done):
        payload = {
            "meta": {
                "idea_id": "AR103-06",
                "stage": "stage0a_part2_equal_wallclock_train_v4",
                "jax_version": jax.__version__,
                "devices": devices,
                "hostname": platform.node(),
                "elapsed_sec": time.perf_counter() - t0,
                "budget_per_arm_sec": args.budget,
                "seed": args.seed,
                "matmul_precision": "highest",
            },
            "p1_unbiased_high_n": p1_cert,
            "tasks": tasks_done,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, args.out)
        return payload

    tasks_done = []
    # Run Asym-CGMY-PIDE FIRST (fast 15s JIT!), then Aniso-Frac-Rd (1.98 & 0.50), then Ball-Frac-Smooth (fused 1-call!)
    t3 = run_task_asym_cgmy(d=50, Y=1.95, budget_s=args.budget, seed=args.seed)
    tasks_done.append(t3)
    save_checkpoint(tasks_done)

    t1 = run_task_aniso_frac(d=50, alpha=1.98, kappa=50.0, budget_s=args.budget, seed=args.seed, guardrail_only=False)
    tasks_done.append(t1)
    save_checkpoint(tasks_done)

    t4 = run_task_aniso_frac(d=50, alpha=0.50, kappa=50.0, budget_s=12.0, seed=args.seed, guardrail_only=True)
    tasks_done.append(t4)
    save_checkpoint(tasks_done)

    t2 = run_task_ball_smooth(d=50, alpha=1.98, budget_s=args.budget, seed=args.seed)
    tasks_done.append(t2)
    payload = save_checkpoint(tasks_done)
    print(f"\nSaved Part 2 v4 results to {args.out} in {payload['meta']['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
