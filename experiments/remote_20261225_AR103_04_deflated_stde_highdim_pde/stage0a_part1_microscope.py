"""Stage-0a Part 1: 5-Minute Exact Estimator, Unbiasedness & Wall-Clock Microscope.

Tests on real GPU (RTX 4090, strict FP32 matmul_precision='highest', plus FP64 certs):
  1. Exact FP64 mathematical certificates:
     - 2-jet vs exact jax.hessian (< 1e-12)
     - CholQR2 orthogonality ||Q^T Q - I||_F (well-conditioned & exact rank-deficient)
     - Exact unbiasedness of stop_gradient(Q) shared-subspace double-sampling
       (both algebraic conditional identity < 1e-12 and empirical MC z-score check)
     - Exact zero-variance guardrail on isotropic M = c * I_d (< 1e-12 in FP64)
  2. Real JAX jit GPU wall-clock ms/step across d in {50, 100, 500}, k in {4, 8, 16}:
     - Full training step (value_and_grad + optax.adam) on a 4-layer 256-wide MLP, B=256
     - Deflated-STDE (CholQR2) vs Householder QR (Veto-1D) vs Diff-Q (Veto-1D)
       vs Unshared-Subspace (Veto-1E) vs STDE vs Veto-1A STDE-Orth (m sweep to find exact m_eq)
  3. Spectral-decay crossover curve alpha in {0.25, 0.5, 1.0, 1.5, 2.0}:
     - Regime 3A: Controlled spectrum M = U Lambda(alpha) U^T at d in {100, 500}
       (equal-wall-clock trace variance ratio vs STDE & Veto-1A STDE-Orth)
     - Regime 3B: Real MLP coupled operator M(x) = sigma_alpha(x)^T nabla^2 u(x) sigma_alpha(x)
       at exact r(x) == 0 (d=100): exact trace variance AND exact double-sampling
       gradient noise floor E[||grad(r_hat^(1) r_hat^(2))||^2 | r=0] at equal GPU wall-clock
       against STDE, Veto-1A (STDE-Orth), and Veto-1B (A(x)-Only Deflation)!
     - Regime 3C: Isotropic A(x) = I_d with rotated low-rank/anisotropic neural u_theta
       (tests Veto-1B A(x)-Only failure when anisotropy comes from nabla^2 u_theta!).

Usage:
  # FP64 exact mathematical certificates:
  JAX_ENABLE_X64=1 python stage0a_part1_microscope.py --mode fp64 --out results/part1_fp64.json
  # Strict FP32 wall-clock & variance/noise-floor microscope:
  JAX_ENABLE_X64=0 python stage0a_part1_microscope.py --mode fp32 --out results/part1_fp32.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from typing import Dict, Any, List

import jax
import jax.numpy as jnp
import numpy as np
import optax

# Enforce strict FP32 matmul (no TF32 / BF16) BEFORE any jitted computation
jax.config.update("jax_default_matmul_precision", "highest")

from deflated_stde import (
    init_mlp_params,
    mlp_apply_scalar,
    cholqr2,
    cholqr2_safe,
    householder_qr,
    project_and_orthonormalize_perp,
    directional_2jets_single,
    exact_trace_single,
    estimate_trace_deflated_stde_single,
    estimate_trace_stde_single,
    estimate_trace_a_only_deflated_single,
)


def make_rotated_sigma_matrix(
    key: jax.Array,
    d: int,
    alpha: float,
    dtype=jnp.float32,
) -> jax.Array:
    """Create dense rotated diffusion factor sigma = Q diag(lambda_j^{1/2}) where A = sigma sigma^T.

    lambda_j = j^{-alpha}, normalized so sum(lambda_j) = d.
    Q is a Haar-random orthogonal matrix (non-axis-aligned, non-diagonal).
    """
    G = jax.random.normal(key, (d, d), dtype=jnp.float64 if dtype == jnp.float64 else jnp.float32)
    Q, R = jnp.linalg.qr(G)
    signs = jnp.sign(jnp.diag(R))
    signs = jnp.where(signs == 0, 1.0, signs)
    Q = Q * signs[None, :]
    idx = jnp.arange(1, d + 1, dtype=dtype)
    lam = idx ** (-alpha)
    lam = lam * (float(d) / jnp.sum(lam))
    sigma = Q * jnp.sqrt(lam)[None, :]
    return sigma.astype(dtype)


def make_state_dependent_sigma_batch(
    key: jax.Array,
    X: jax.Array,
    alpha: float,
    dtype=jnp.float32,
) -> jax.Array:
    """Create state-dependent rotated diffusion factors sigma(x_i) of shape (B, d, d).

    Uses a base Haar orthogonal rotation Q0 multiplied by x-dependent Householder
    rotations H(v(x)) = I - 2 v(x)v(x)^T / ||v(x)||^2, so eigenvectors rotate with x
    (preventing any constant coordinate whitening A_0^{-1/2} x).
    """
    B, d = X.shape
    k1, k2 = jax.random.split(key)
    G = jax.random.normal(k1, (d, d), dtype=dtype)
    Q0, R = jnp.linalg.qr(G)
    signs = jnp.sign(jnp.diag(R))
    signs = jnp.where(signs == 0, 1.0, signs)
    Q0 = Q0 * signs[None, :]

    # Two state-dependent Householder reflectors per point x
    W_rot1 = jax.random.normal(k2, (d, d), dtype=dtype) / jnp.sqrt(float(d))
    idx = jnp.arange(1, d + 1, dtype=dtype)
    lam = idx ** (-alpha)
    lam = lam * (float(d) / jnp.sum(lam))
    sqrt_lam = jnp.sqrt(lam)

    def sigma_one(x):
        v1 = jnp.tanh(W_rot1 @ x) + 0.1 * x
        v1 = v1 / (jnp.linalg.norm(v1) + jnp.array(1e-8, dtype=dtype))
        # Q(x) = (I - 2 v1 v1^T) Q0
        Qx = Q0 - 2.0 * jnp.outer(v1, v1 @ Q0)
        return Qx * sqrt_lam[None, :]

    return jax.vmap(sigma_one)(X)


# ---------------------------------------------------------------------------
# PART A: Exact FP64 Mathematical Certificates
# ---------------------------------------------------------------------------

def run_fp64_certificates() -> Dict[str, Any]:
    assert jax.config.jax_enable_x64, "FP64 certificate mode requires JAX_ENABLE_X64=1"
    dtype = jnp.float64
    key = jax.random.PRNGKey(20261225)
    res: Dict[str, Any] = {
        "mode": "fp64_certificates",
        "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "matmul_precision": jax.config.jax_default_matmul_precision,
    }

    # 1. 2-jet vs exact jax.hessian
    d_cert = 20
    k1, k2, k3, key = jax.random.split(key, 4)
    params = init_mlp_params(k1, d_cert, hidden_dims=(32, 32), dtype=dtype)
    x = jax.random.normal(k2, (d_cert,), dtype=dtype)
    V = jax.random.normal(k3, (d_cert, 8), dtype=dtype)
    u_fn = lambda z: mlp_apply_scalar(params, z)
    u0, d2_jet = directional_2jets_single(u_fn, x, V)
    H = jax.hessian(u_fn)(x)
    d2_exact = jnp.sum(V * (H @ V), axis=0)
    jet_max_err = float(jnp.max(jnp.abs(d2_jet - d2_exact)))
    res["cert_1_jet_vs_hessian"] = {
        "d": d_cert,
        "max_abs_err": jet_max_err,
        "pass": jet_max_err < 1e-12,
    }

    # 2. CholQR2 orthogonality (well-conditioned & exact rank-deficient)
    k1, k2, key = jax.random.split(key, 3)
    Y_well = jax.random.normal(k1, (100, 8), dtype=dtype)
    Q_well = cholqr2(Y_well)
    orth_err_well = float(jnp.linalg.norm(Q_well.T @ Q_well - jnp.eye(8, dtype=dtype)))

    # Exact rank-2 matrix with k=8
    A_r2 = jax.random.normal(k2, (100, 2), dtype=dtype) @ jax.random.normal(k1, (2, 8), dtype=dtype)
    S_fill = jax.random.normal(key, (100, 8), dtype=dtype)
    Q_r2 = cholqr2_safe(A_r2, S_fill)
    orth_err_r2 = float(jnp.linalg.norm(Q_r2.T @ Q_r2 - jnp.eye(8, dtype=dtype)))

    # Also test P_perp projection orthogonality
    G_test = jax.random.normal(jax.random.PRNGKey(99), (100, 4), dtype=dtype)
    W_test = project_and_orthonormalize_perp(Q_r2, G_test)
    w_orth_err = float(jnp.linalg.norm(W_test.T @ W_test - jnp.eye(4, dtype=dtype)))
    qw_cross_err = float(jnp.linalg.norm(Q_r2.T @ W_test))
    res["cert_2_cholqr2_orthogonality_fp64"] = {
        "well_cond_orth_err": orth_err_well,
        "rank2_k8_orth_err": orth_err_r2,
        "W_orth_err": w_orth_err,
        "QW_cross_err": qw_cross_err,
        "pass": max(orth_err_well, orth_err_r2, w_orth_err, qw_cross_err) < 1e-12,
    }

    # 3. Exact Zero-Variance Isotropic Guardrail (M = c * I_d)
    iso_results = {}
    all_iso_pass = True
    for d_iso in [50, 100, 500]:
        c_val = 3.7
        # Use quadratic function u(x) = 0.5 * c_val * ||x||^2 -> nabla^2 u(x) = c_val * I_d
        u_quad = lambda p, z: 0.5 * p * jnp.sum(z * z)
        p_scalar = jnp.array(c_val, dtype=dtype)
        x_iso = jax.random.normal(jax.random.PRNGKey(d_iso), (d_iso,), dtype=dtype)
        sigma_iso = jnp.eye(d_iso, dtype=dtype)
        exact_tr = c_val * d_iso

        for r_iso in [1, 4]:
            k_iso = 8
            keys_mc = jax.random.split(jax.random.PRNGKey(1000 + d_iso + r_iso), 32)
            def one_draw(kk):
                ka, kb, kc = jax.random.split(kk, 3)
                S = jax.random.normal(ka, (d_iso, k_iso), dtype=dtype)
                G1 = jax.random.normal(kb, (d_iso, r_iso), dtype=dtype)
                G2 = jax.random.normal(kc, (d_iso, r_iso), dtype=dtype)
                _, t1, t2 = estimate_trace_deflated_stde_single(
                    p_scalar, x_iso, sigma_iso, S, G1, G2, u_apply=u_quad
                )
                return t1, t2
            t1s, t2s = jax.jit(jax.vmap(one_draw))(keys_mc)
            max_err = float(jnp.max(jnp.abs(jnp.concatenate([t1s, t2s]) - exact_tr)))
            var_est = float(jnp.var(t1s))
            ok = (max_err < 1e-11) and (var_est < 1e-22)
            all_iso_pass = all_iso_pass and ok
            iso_results[f"d{d_iso}_k{k_iso}_r{r_iso}"] = {
                "exact_trace": exact_tr,
                "max_abs_err": max_err,
                "var": var_est,
                "pass": ok,
            }
    res["cert_3_isotropic_zero_variance_fp64"] = {
        "details": iso_results,
        "pass": all_iso_pass,
    }

    # 4. Exact Unbiasedness under stop_gradient(Q) & Shared-Subspace Double Sampling (Theorem 2)
    # 4a. Algebraic conditional unbiasedness (exact to < 1e-12 in FP64):
    #     For fixed detached Q, exact E[tau_hat | Q] = Tr(Q^T M Q) + Tr(P_perp M P_perp)
    #     and exact E[grad_theta(r1 * r2) | Q] = grad_theta(r^2) where r = tau_Q + tau_perp_exact - f
    k1, k2, k3, key = jax.random.split(key, 4)
    d_unb = 24
    k_unb, r_unb = 6, 4
    params_u = init_mlp_params(k1, d_unb, hidden_dims=(32, 32), dtype=dtype)
    x_u = jax.random.normal(k2, (d_unb,), dtype=dtype)
    sigma_u = make_rotated_sigma_matrix(k3, d_unb, alpha=1.2, dtype=dtype)
    f_target = jnp.array(1.2345, dtype=dtype)  # non-zero residual r != 0

    S_fixed = jax.random.normal(jax.random.PRNGKey(77), (d_unb, k_unb), dtype=dtype)
    # Compute detached Q
    u_sg = lambda z: mlp_apply_scalar(jax.lax.stop_gradient(params_u), z)
    H_sg = jax.hessian(u_sg)(x_u)
    Y_sg = sigma_u.T @ H_sg @ sigma_u @ S_fixed
    Q_fixed = jax.lax.stop_gradient(cholqr2_safe(Y_sg, S_fixed))
    # Build an exact orthonormal basis B_perp (d, d-k) for Range(P_perp)
    P_perp = jnp.eye(d_unb, dtype=dtype) - Q_fixed @ Q_fixed.T
    eigvals, eigvecs = jnp.linalg.eigh(P_perp)
    B_perp = jax.lax.stop_gradient(eigvecs[:, k_unb:])  # eigenvalues == 1

    def exact_loss_fn(p):
        u_f = lambda z: mlp_apply_scalar(p, z)
        tr = exact_trace_single(u_f, x_u, sigma_u)
        r_val = tr - f_target
        return r_val * r_val

    def conditional_mean_loss_fn(p):
        # Exact conditional expectation of tau_Q + tau_perp given detached Q
        u_f = lambda z: mlp_apply_scalar(p, z)
        _, d2_Q = directional_2jets_single(u_f, x_u, sigma_u @ Q_fixed)
        _, d2_perp = directional_2jets_single(u_f, x_u, sigma_u @ B_perp)
        r_val = jnp.sum(d2_Q) + jnp.sum(d2_perp) - f_target
        return r_val * r_val

    loss_exact, grad_exact = jax.value_and_grad(exact_loss_fn)(params_u)
    loss_cond, grad_cond = jax.value_and_grad(conditional_mean_loss_fn)(params_u)
    grad_flat_exact = jnp.concatenate([jnp.ravel(g) for pair in grad_exact for g in pair])
    grad_flat_cond = jnp.concatenate([jnp.ravel(g) for pair in grad_cond for g in pair])
    alg_loss_err = float(jnp.abs(loss_exact - loss_cond))
    alg_grad_max_err = float(jnp.max(jnp.abs(grad_flat_exact - grad_flat_cond)))
    alg_grad_rel_err = float(jnp.linalg.norm(grad_flat_exact - grad_flat_cond) / (jnp.linalg.norm(grad_flat_exact) + 1e-30))

    # 4b. Empirical Monte Carlo unbiasedness over N_mc = 16384 draws (checking BOTH loss & full gradient!)
    N_mc = 16384
    def mc_loss_grad_one(kk):
        ka, kb, kc = jax.random.split(kk, 3)
        S_i = jax.random.normal(ka, (d_unb, k_unb), dtype=dtype)
        G1_i = jax.random.normal(kb, (d_unb, r_unb), dtype=dtype)
        G2_i = jax.random.normal(kc, (d_unb, r_unb), dtype=dtype)
        def loss_one(p):
            _, t1, t2 = estimate_trace_deflated_stde_single(
                p, x_u, sigma_u, S_i, G1_i, G2_i,
                use_householder=False, stop_grad_Q=True, shared_subspace=True,
            )
            return (t1 - f_target) * (t2 - f_target)
        val, gr = jax.value_and_grad(loss_one)(params_u)
        g_flat = jnp.concatenate([jnp.ravel(g) for pair in gr for g in pair])
        return val, g_flat

    # Run in chunks of 512 to keep memory tiny
    mc_fn = jax.jit(jax.vmap(mc_loss_grad_one))
    all_keys = jax.random.split(jax.random.PRNGKey(2026), N_mc)
    chunk = 512
    loss_sum = 0.0
    loss_sq_sum = 0.0
    g_sum = np.zeros(grad_flat_exact.shape[0], dtype=np.float64)
    g_sq_sum = np.zeros(grad_flat_exact.shape[0], dtype=np.float64)
    for start in range(0, N_mc, chunk):
        vals, gs = mc_fn(all_keys[start : start + chunk])
        vals_np = np.asarray(vals, dtype=np.float64)
        gs_np = np.asarray(gs, dtype=np.float64)
        loss_sum += float(np.sum(vals_np))
        loss_sq_sum += float(np.sum(vals_np ** 2))
        g_sum += np.sum(gs_np, axis=0)
        g_sq_sum += np.sum(gs_np ** 2, axis=0)

    loss_mean = loss_sum / N_mc
    loss_se = float(np.sqrt(max(loss_sq_sum / N_mc - loss_mean ** 2, 0.0) / N_mc))
    loss_z = abs(loss_mean - float(loss_exact)) / (loss_se + 1e-30)

    g_mean = g_sum / N_mc
    g_var = np.maximum(g_sq_sum / N_mc - g_mean ** 2, 0.0)
    g_se = np.sqrt(g_var / N_mc)
    g_exact_np = np.asarray(grad_flat_exact, dtype=np.float64)
    # Standardized chi-square / RMS z-score across active coordinates (se > 1e-12)
    active = g_se > 1e-12
    z_coords = (g_mean[active] - g_exact_np[active]) / g_se[active]
    rms_z = float(np.sqrt(np.mean(z_coords ** 2)))
    mc_grad_rel_err = float(np.linalg.norm(g_mean - g_exact_np) / (np.linalg.norm(g_exact_np) + 1e-30))

    res["cert_4_unbiasedness_theorem2_fp64"] = {
        "algebraic_conditional_loss_err": alg_loss_err,
        "algebraic_conditional_grad_max_err": alg_grad_max_err,
        "algebraic_conditional_grad_rel_err": alg_grad_rel_err,
        "algebraic_pass": max(alg_loss_err, alg_grad_max_err) < 1e-12,
        "mc_N": N_mc,
        "mc_loss_exact": float(loss_exact),
        "mc_loss_mean": loss_mean,
        "mc_loss_se": loss_se,
        "mc_loss_z_score": float(loss_z),
        "mc_grad_rel_err": mc_grad_rel_err,
        "mc_grad_rms_z_score": rms_z,
        "mc_pass": (loss_z < 3.5) and (rms_z < 1.5),
    }

    res["all_fp64_certs_pass"] = bool(
        res["cert_1_jet_vs_hessian"]["pass"]
        and res["cert_2_cholqr2_orthogonality_fp64"]["pass"]
        and res["cert_3_isotropic_zero_variance_fp64"]["pass"]
        and res["cert_4_unbiasedness_theorem2_fp64"]["algebraic_pass"]
        and res["cert_4_unbiasedness_theorem2_fp64"]["mc_pass"]
    )
    return res


# ---------------------------------------------------------------------------
# PART B: Strict FP32 GPU Wall-Clock Latency + Variance & r=0 Noise Floor
# ---------------------------------------------------------------------------

def benchmark_training_step_ms(
    d: int,
    B: int,
    method: str,
    k: int = 8,
    r: int = 4,
    m: int = 12,
    n_warmup: int = 5,
    n_steps: int = 40,
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256),
) -> Dict[str, Any]:
    """Measure real GPU jit wall-clock ms/step of a full Adam training step in strict FP32."""
    dtype = jnp.float32
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)
    params = init_mlp_params(k1, d, hidden_dims=hidden_dims, dtype=dtype)
    X = jax.random.normal(k2, (B, d), dtype=dtype)
    # State-dependent dense rotated sigma(x) of shape (B, d, d)
    sigmas = make_state_dependent_sigma_batch(k3, X, alpha=1.2, dtype=dtype)
    f_rhs = jnp.zeros((B,), dtype=dtype)

    tx = optax.adam(1e-3)
    opt_state = tx.init(params)

    def loss_fn(p, step_key):
        if method in ("deflated_cholqr2", "deflated_householder", "deflated_diffq", "veto1e_unshared", "veto1b_a_only"):
            ka, kb, kc = jax.random.split(step_key, 3)
            S = jax.random.normal(ka, (B, d, k), dtype=dtype)
            G1 = jax.random.normal(kb, (B, d, r), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, r), dtype=dtype)
            if method == "deflated_cholqr2":
                fn = lambda x, s, S_i, g1, g2: estimate_trace_deflated_stde_single(
                    p, x, s, S_i, g1, g2, use_householder=False, stop_grad_Q=True, shared_subspace=True
                )
            elif method == "deflated_householder":
                fn = lambda x, s, S_i, g1, g2: estimate_trace_deflated_stde_single(
                    p, x, s, S_i, g1, g2, use_householder=True, stop_grad_Q=True, shared_subspace=True
                )
            elif method == "deflated_diffq":
                fn = lambda x, s, S_i, g1, g2: estimate_trace_deflated_stde_single(
                    p, x, s, S_i, g1, g2, use_householder=False, stop_grad_Q=False, shared_subspace=True
                )
            elif method == "veto1e_unshared":
                fn = lambda x, s, S_i, g1, g2: estimate_trace_deflated_stde_single(
                    p, x, s, S_i, g1, g2, use_householder=False, stop_grad_Q=True, shared_subspace=False
                )
            elif method == "veto1b_a_only":
                fn = lambda x, s, S_i, g1, g2: estimate_trace_a_only_deflated_single(
                    p, x, s, S_i, g1, g2
                )
            u_vals, t1, t2 = jax.vmap(fn)(X, sigmas, S, G1, G2)
        elif method in ("stde_gauss", "stde_rad", "veto1a_orth"):
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, m), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, m), dtype=dtype)
            orth = (method == "veto1a_orth")
            rad = (method == "stde_rad")
            fn = lambda x, s, g1, g2: estimate_trace_stde_single(
                p, x, s, g1, g2, orthogonalize=orth, rademacher=rad
            )
            u_vals, t1, t2 = jax.vmap(fn)(X, sigmas, G1, G2)
        else:
            raise ValueError(f"Unknown method: {method}")
        # Ensure strict FP32
        assert t1.dtype == jnp.float32 and t2.dtype == jnp.float32
        r1 = t1 + u_vals - f_rhs
        r2 = t2 + u_vals - f_rhs
        return jnp.mean(r1 * r2)

    @jax.jit
    def train_step(p, o_state, step_key):
        val, grads = jax.value_and_grad(loss_fn)(p, step_key)
        updates, new_state = tx.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_state, val

    # Compile & warmup
    t_compile_start = time.perf_counter()
    step_key = jax.random.PRNGKey(123)
    for i in range(n_warmup):
        step_key, sk = jax.random.split(step_key)
        params, opt_state, val = train_step(params, opt_state, sk)
        jax.block_until_ready(val)
    compile_plus_warmup_s = time.perf_counter() - t_compile_start

    # Timed steps
    times_ms = []
    has_nan = False
    for i in range(n_steps):
        step_key, sk = jax.random.split(step_key)
        t0 = time.perf_counter()
        params, opt_state, val = train_step(params, opt_state, sk)
        jax.block_until_ready(val)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.isfinite(float(val)):
            has_nan = True

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "d": d,
        "B": B,
        "method": method,
        "k": k if "deflated" in method or "veto1b" in method or "veto1e" in method else 0,
        "r": r if "deflated" in method or "veto1b" in method or "veto1e" in method else 0,
        "m": m if method in ("stde_gauss", "stde_rad", "veto1a_orth") else 0,
        "compile_warmup_s": round(compile_plus_warmup_s, 3),
        "median_ms": round(float(np.median(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p90_ms": round(float(np.percentile(arr, 90)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "has_nan": has_nan,
    }


def run_controlled_spectrum_crossover(
    d_list: List[int],
    alphas: List[float],
    k: int,
    r: int,
    m_eq_by_d: Dict[int, Dict[str, int]],
    ms_by_d: Dict[int, Dict[str, float]],
    n_trials: int = 200,
) -> Dict[str, Any]:
    """Regime 3A: Controlled rotated spectrum M = Q diag(j^{-alpha}) Q^T in strict FP32.

    Compares exact trace variance AND equal-wall-clock variance-time product across
    alpha in {0.25, 0.5, 1.0, 1.5, 2.0}.
    """
    dtype = jnp.float32
    out: Dict[str, Any] = {}

    for d in d_list:
        m_stde_eq = m_eq_by_d[d]["stde_gauss"]
        m_orth_eq = m_eq_by_d[d]["veto1a_orth"]
        ms_defl = ms_by_d[d]["deflated_cholqr2"]
        ms_stde = ms_by_d[d]["stde_gauss_eq"]
        ms_orth = ms_by_d[d]["veto1a_orth_eq"]

        d_res: Dict[str, Any] = {
            "k": k,
            "r": r,
            "m_stde_eq": m_stde_eq,
            "m_orth_eq": m_orth_eq,
            "ms_deflated": ms_defl,
            "ms_stde_eq": ms_stde,
            "ms_orth_eq": ms_orth,
            "alphas": {},
        }

        for alpha in alphas:
            key = jax.random.PRNGKey(int(10000 + d * 10 + alpha * 100))
            k_mat, k_trials = jax.random.split(key)
            # Symmetric PSD rotated M = Q diag(lam) Q^T
            sigma = make_rotated_sigma_matrix(k_mat, d, alpha, dtype=dtype)
            M = sigma @ sigma.T
            exact_tr = float(jnp.trace(M))

            def eval_one(kk):
                k1, k2, k3, k4 = jax.random.split(kk, 4)
                # Deflated-STDE (k, r)
                S = jax.random.normal(k1, (d, k), dtype=dtype)
                G1 = jax.random.normal(k2, (d, r), dtype=dtype)
                Y = M @ S
                Q = cholqr2_safe(Y, S)
                W1 = project_and_orthonormalize_perp(Q, G1)
                tau_Q = jnp.sum(Q * (M @ Q))
                tau_rem = (float(d - k) / float(r)) * jnp.sum(W1 * (M @ W1))
                tau_defl = tau_Q + tau_rem

                # STDE Gaussian (m = m_stde_eq)
                Gs = jax.random.normal(k3, (d, m_stde_eq), dtype=dtype)
                tau_stde = (1.0 / float(m_stde_eq)) * jnp.sum(Gs * (M @ Gs))

                # Veto-1A STDE-Orth (m = m_orth_eq)
                Go = jax.random.normal(k4, (d, m_orth_eq), dtype=dtype)
                Wo = cholqr2(Go)
                tau_orth = (float(d) / float(m_orth_eq)) * jnp.sum(Wo * (M @ Wo))
                return tau_defl, tau_stde, tau_orth

            keys = jax.random.split(k_trials, n_trials)
            t_defl, t_stde, t_orth = jax.jit(jax.vmap(eval_one))(keys)
            t_defl_np = np.asarray(t_defl, dtype=np.float64)
            t_stde_np = np.asarray(t_stde, dtype=np.float64)
            t_orth_np = np.asarray(t_orth, dtype=np.float64)

            v_defl = float(np.var(t_defl_np))
            v_stde = float(np.var(t_stde_np))
            v_orth = float(np.var(t_orth_np))

            # Variance-per-second efficiency ratio (higher = Deflated-STDE wins by more)
            # Also direct equal-wall-clock variance ratio v_orth / v_defl (since m_orth_eq is already matched to wall-clock!)
            # Normalized wall-clock variance product: Var * ms_step
            vp_defl = v_defl * ms_defl
            vp_stde = v_stde * ms_stde
            vp_orth = v_orth * ms_orth

            d_res["alphas"][str(alpha)] = {
                "exact_trace": exact_tr,
                "var_deflated": v_defl,
                "var_stde_eq": v_stde,
                "var_veto1a_orth_eq": v_orth,
                "var_ratio_vs_stde_eq": v_stde / max(v_defl, 1e-30),
                "var_ratio_vs_veto1a_eq": v_orth / max(v_defl, 1e-30),
                "var_time_ratio_vs_stde": vp_stde / max(vp_defl, 1e-30),
                "var_time_ratio_vs_veto1a": vp_orth / max(vp_defl, 1e-30),
                "mean_err_deflated": abs(float(np.mean(t_defl_np)) - exact_tr),
                "mean_err_veto1a": abs(float(np.mean(t_orth_np)) - exact_tr),
            }
        out[f"d{d}"] = d_res
    return out


def run_real_mlp_r0_gradient_noise_floor(
    d: int,
    alphas: List[float],
    k: int,
    r: int,
    m_stde_eq: int,
    m_orth_eq: int,
    ms_defl: float,
    ms_stde: float,
    ms_orth: float,
    ms_a_only: float,
    B: int = 32,
    n_trials: int = 64,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
) -> Dict[str, Any]:
    """Regime 3B & 3C: Real MLP coupled operator M(x) = sigma(x)^T nabla^2 u(x) sigma(x) at EXACT r(x)==0.

    Sets f(x_i) = Tr(M_theta0(x_i)) + u_theta0(x_i) exactly via jax.hessian so that the
    true PDE residual r(x_i) == 0 identically at theta0. Then measures:
      1. Empirical trace variance Var(tau_hat)
      2. Empirical double-sampling gradient noise floor E[||grad_theta(r_hat^(1) r_hat^(2))||_2^2 | r=0]
      3. Empirical singular spectrum sigma_j(M(x)) (top-16 / Frobenius energy captured by top-k)
      4. Direct equal-wall-clock comparison against STDE, Veto-1A (STDE-Orth), Veto-1B (A(x)-Only).
    Also tests Regime 3C: Isotropic A(x) = I_d with rotated anisotropic neural Hessian (structured MLP).
    """
    dtype = jnp.float32
    key = jax.random.PRNGKey(202604)
    k_p, k_x, k_rot, k_eval = jax.random.split(key, 4)
    params = init_mlp_params(k_p, d, hidden_dims=hidden_dims, dtype=dtype)
    X = jax.random.normal(k_x, (B, d), dtype=dtype)
    u_fn = lambda z: mlp_apply_scalar(params, z)

    # Precompute exact Hessians H(x_i) once for x_i in X (B=32, d=100 -> super fast!)
    hess_batch = jax.jit(jax.vmap(jax.hessian(u_fn)))(X)  # (B, d, d)
    u_vals_exact = jax.jit(jax.vmap(u_fn))(X)  # (B,)

    def measure_for_sigmas(
        sigmas: jax.Array,
        label: str,
        trial_key: jax.Array,
        params_cur,
        hess_cur: jax.Array,
        u_vals_cur: jax.Array,
    ) -> Dict[str, Any]:
        # Compute exact M(x_i) = sigma(x_i)^T H(x_i) sigma(x_i) and exact f_rhs so r(x_i) == 0
        M_batch = jnp.einsum("bji,bjk,bkl->bil", sigmas, hess_cur, sigmas)
        exact_traces = jnp.trace(M_batch, axis1=-2, axis2=-1)
        f_rhs = exact_traces + u_vals_cur  # makes r(x_i) == 0 identically!

        # Inspect empirical singular value spectrum of M(x_0..7)
        svals = np.asarray(jnp.linalg.svd(M_batch[:8], compute_uv=False), dtype=np.float64)
        mean_svals = np.mean(svals, axis=0)
        frob_sq_total = float(np.sum(mean_svals ** 2))
        top_k_energy = float(np.sum(mean_svals[:k] ** 2) / max(frob_sq_total, 1e-30))
        tail_energy_ratio = 1.0 - top_k_energy

        def eval_arm(arm_name: str, arm_key: jax.Array) -> Dict[str, float]:
            def single_trial(tk):
                if arm_name == "deflated_cholqr2":
                    ka, kb, kc = jax.random.split(tk, 3)
                    S = jax.random.normal(ka, (B, d, k), dtype=dtype)
                    G1 = jax.random.normal(kb, (B, d, r), dtype=dtype)
                    G2 = jax.random.normal(kc, (B, d, r), dtype=dtype)
                    def loss_and_tau(p):
                        fn = lambda x, s, Si, g1, g2: estimate_trace_deflated_stde_single(
                            p, x, s, Si, g1, g2, use_householder=False, stop_grad_Q=True, shared_subspace=True
                        )
                        uv, t1, t2 = jax.vmap(fn)(X, sigmas, S, G1, G2)
                        r1 = t1 + uv - f_rhs
                        r2 = t2 + uv - f_rhs
                        return jnp.mean(r1 * r2), (t1, t2)
                elif arm_name == "veto1b_a_only":
                    ka, kb, kc = jax.random.split(tk, 3)
                    S = jax.random.normal(ka, (B, d, k), dtype=dtype)
                    G1 = jax.random.normal(kb, (B, d, r), dtype=dtype)
                    G2 = jax.random.normal(kc, (B, d, r), dtype=dtype)
                    def loss_and_tau(p):
                        fn = lambda x, s, Si, g1, g2: estimate_trace_a_only_deflated_single(
                            p, x, s, Si, g1, g2
                        )
                        uv, t1, t2 = jax.vmap(fn)(X, sigmas, S, G1, G2)
                        r1 = t1 + uv - f_rhs
                        r2 = t2 + uv - f_rhs
                        return jnp.mean(r1 * r2), (t1, t2)
                elif arm_name == "stde_gauss_eq":
                    kb, kc = jax.random.split(tk, 2)
                    G1 = jax.random.normal(kb, (B, d, m_stde_eq), dtype=dtype)
                    G2 = jax.random.normal(kc, (B, d, m_stde_eq), dtype=dtype)
                    def loss_and_tau(p):
                        fn = lambda x, s, g1, g2: estimate_trace_stde_single(
                            p, x, s, g1, g2, orthogonalize=False, rademacher=False
                        )
                        uv, t1, t2 = jax.vmap(fn)(X, sigmas, G1, G2)
                        r1 = t1 + uv - f_rhs
                        r2 = t2 + uv - f_rhs
                        return jnp.mean(r1 * r2), (t1, t2)
                elif arm_name == "veto1a_orth_eq":
                    kb, kc = jax.random.split(tk, 2)
                    G1 = jax.random.normal(kb, (B, d, m_orth_eq), dtype=dtype)
                    G2 = jax.random.normal(kc, (B, d, m_orth_eq), dtype=dtype)
                    def loss_and_tau(p):
                        fn = lambda x, s, g1, g2: estimate_trace_stde_single(
                            p, x, s, g1, g2, orthogonalize=True, rademacher=False
                        )
                        uv, t1, t2 = jax.vmap(fn)(X, sigmas, G1, G2)
                        r1 = t1 + uv - f_rhs
                        r2 = t2 + uv - f_rhs
                        return jnp.mean(r1 * r2), (t1, t2)
                else:
                    raise ValueError(arm_name)

                (lval, (t1, t2)), grads = jax.value_and_grad(loss_and_tau, has_aux=True)(params_cur)
                g_sq_norm = sum(jnp.sum(g * g) for pair in grads for g in pair)
                tau_err_sq = jnp.mean((t1 - exact_traces) ** 2)
                return tau_err_sq, g_sq_norm, lval

            trial_fn = jax.jit(single_trial)
            tkeys = jax.random.split(arm_key, n_trials)
            tau_mse_list, gsq_list, loss_list = [], [], []
            for tk in tkeys:
                tmse, gsq, lv = trial_fn(tk)
                tau_mse_list.append(float(tmse))
                gsq_list.append(float(gsq))
                loss_list.append(float(lv))
            return {
                "trace_mse": float(np.mean(tau_mse_list)),
                "grad_noise_floor_r0": float(np.mean(gsq_list)),
                "grad_noise_floor_r0_se": float(np.std(gsq_list) / np.sqrt(n_trials)),
                "mean_double_sample_loss": float(np.mean(loss_list)),
            }

        k_a, k_b, k_c, k_d = jax.random.split(trial_key, 4)
        m_defl = eval_arm("deflated_cholqr2", k_a)
        m_stde = eval_arm("stde_gauss_eq", k_b)
        m_orth = eval_arm("veto1a_orth_eq", k_c)
        m_aonly = eval_arm("veto1b_a_only", k_d)

        return {
            "label": label,
            "top_k_frob_energy_fraction": round(top_k_energy, 6),
            "tail_frob_energy_fraction": round(tail_energy_ratio, 6),
            "top8_singular_values": [round(float(v), 5) for v in mean_svals[:8]],
            "deflated_cholqr2": m_defl,
            "stde_gauss_eq": m_stde,
            "veto1a_orth_eq": m_orth,
            "veto1b_a_only": m_aonly,
            "ratios_equal_wallclock": {
                "trace_mse_vs_stde_eq": m_stde["trace_mse"] / max(m_defl["trace_mse"], 1e-30),
                "trace_mse_vs_veto1a_eq": m_orth["trace_mse"] / max(m_defl["trace_mse"], 1e-30),
                "trace_mse_vs_veto1b_a_only": m_aonly["trace_mse"] / max(m_defl["trace_mse"], 1e-30),
                "grad_noise_vs_stde_eq": m_stde["grad_noise_floor_r0"] / max(m_defl["grad_noise_floor_r0"], 1e-30),
                "grad_noise_vs_veto1a_eq": m_orth["grad_noise_floor_r0"] / max(m_defl["grad_noise_floor_r0"], 1e-30),
                "grad_noise_vs_veto1b_a_only": m_aonly["grad_noise_floor_r0"] / max(m_defl["grad_noise_floor_r0"], 1e-30),
                "grad_noise_time_vs_veto1a": (m_orth["grad_noise_floor_r0"] * ms_orth) / max(m_defl["grad_noise_floor_r0"] * ms_defl, 1e-30),
                "grad_noise_time_vs_veto1b": (m_aonly["grad_noise_floor_r0"] * ms_a_only) / max(m_defl["grad_noise_floor_r0"] * ms_defl, 1e-30),
            },
        }

    results: Dict[str, Any] = {
        "d": d,
        "B": B,
        "k": k,
        "r": r,
        "m_stde_eq": m_stde_eq,
        "m_orth_eq": m_orth_eq,
        "n_trials": n_trials,
        "regime_3b_coupled_alphas": {},
    }

    for alpha in alphas:
        k_sig, k_tr, k_eval = jax.random.split(k_eval, 3)
        sigmas = make_state_dependent_sigma_batch(k_sig, X, alpha=alpha, dtype=dtype)
        results["regime_3b_coupled_alphas"][str(alpha)] = measure_for_sigmas(
            sigmas, f"MLP_coupled_alpha_{alpha}", k_tr, params, hess_batch, u_vals_exact
        )

    # Regime 3C: Isotropic A(x) = I_d, but u_theta has rotated anisotropic structure!
    # Construct a rotated anisotropic MLP by scaling input weights along a rotated spectral profile
    # (emulating a neural PDE solver whose solution u(x) has strong rotated directional curvature).
    k_q, k_tr3c = jax.random.split(k_eval)
    G_q = jax.random.normal(k_q, (d, d), dtype=dtype)
    Q_u, _ = jnp.linalg.qr(G_q)
    idx = jnp.arange(1, d + 1, dtype=dtype)
    spec_u = (idx ** (-1.0)) * jnp.sqrt(float(d) / jnp.sum(idx ** (-2.0)))
    # Transform first-layer weights W0 -> (Q_u diag(spec_u)) @ W0 so nabla^2 u has rotated spectrum
    W0, b0 = params[0]
    W0_aniso = (Q_u * spec_u[None, :]) @ W0
    params_aniso = [(W0_aniso, b0)] + list(params[1:])

    u_aniso_fn = lambda z: mlp_apply_scalar(params_aniso, z)
    hess_aniso = jax.jit(jax.vmap(jax.hessian(u_aniso_fn)))(X)
    u_aniso_vals = jax.jit(jax.vmap(u_aniso_fn))(X)
    sigmas_eye = jnp.broadcast_to(jnp.eye(d, dtype=dtype), (B, d, d))

    results["regime_3c_isotropic_A_anisotropic_u"] = measure_for_sigmas(
        sigmas_eye, "isotropic_A_rotated_aniso_MLP", k_tr3c, params_aniso, hess_aniso, u_aniso_vals
    )

    return results


def run_fp32_microscope() -> Dict[str, Any]:
    assert not jax.config.jax_enable_x64, "FP32 benchmark mode requires JAX_ENABLE_X64=0"
    res: Dict[str, Any] = {
        "mode": "fp32_microscope",
        "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "platform": platform.platform(),
        "matmul_precision": jax.config.jax_default_matmul_precision,
    }

    # 1. FP32 CholQR2 orthogonality & isotropic zero-variance quick check
    dtype = jnp.float32
    key = jax.random.PRNGKey(2026)
    Y_w = jax.random.normal(key, (100, 8), dtype=dtype)
    Q_w = cholqr2(Y_w)
    orth_fp32_well = float(jnp.linalg.norm(Q_w.T @ Q_w - jnp.eye(8, dtype=dtype)))
    A_r2 = jax.random.normal(jax.random.PRNGKey(1), (100, 2), dtype=dtype) @ jax.random.normal(jax.random.PRNGKey(2), (2, 8), dtype=dtype)
    Q_r2 = cholqr2_safe(A_r2, jax.random.normal(jax.random.PRNGKey(3), (100, 8), dtype=dtype))
    orth_fp32_r2 = float(jnp.linalg.norm(Q_r2.T @ Q_r2 - jnp.eye(8, dtype=dtype)))
    res["fp32_cholqr2_orthogonality"] = {
        "well_cond_err": orth_fp32_well,
        "rank2_k8_err": orth_fp32_r2,
        "pass_lt_1e-5": max(orth_fp32_well, orth_fp32_r2) < 1e-5,
    }
    # FP32 isotropic zero-variance check (d=100, k=8, r=1 and r=4)
    u_quad32 = lambda p, z: jnp.array(0.5, dtype=dtype) * p * jnp.sum(z * z)
    p32 = jnp.array(3.7, dtype=dtype)
    x32 = jax.random.normal(jax.random.PRNGKey(100), (100,), dtype=dtype)
    sig32 = jnp.eye(100, dtype=dtype)
    fp32_iso = {}
    for r_iso in [1, 4]:
        def iso_draw(kk):
            ka, kb, kc = jax.random.split(kk, 3)
            S_i = jax.random.normal(ka, (100, 8), dtype=dtype)
            G1_i = jax.random.normal(kb, (100, r_iso), dtype=dtype)
            G2_i = jax.random.normal(kc, (100, r_iso), dtype=dtype)
            _, t1, t2 = estimate_trace_deflated_stde_single(p32, x32, sig32, S_i, G1_i, G2_i, u_apply=u_quad32)
            return t1, t2
        t1s, t2s = jax.jit(jax.vmap(iso_draw))(jax.random.split(jax.random.PRNGKey(500 + r_iso), 32))
        fp32_iso[f"d100_k8_r{r_iso}"] = {
            "exact": 370.0,
            "max_rel_err": float(jnp.max(jnp.abs(t1s - 370.0)) / 370.0),
            "var": float(jnp.var(t1s)),
        }
    res["fp32_isotropic_zero_variance"] = fp32_iso

    # 2. Real RTX 4090 GPU jit wall-clock latency scaling across d in {50, 100, 500}
    print("=== [1/3] Benchmarking real GPU jit ms/step (B=256, 4x256 MLP, strict FP32) ===", flush=True)
    latency_table: Dict[str, Any] = {}
    m_eq_by_d: Dict[int, Dict[str, int]] = {}
    ms_by_d: Dict[int, Dict[str, float]] = {}

    for d in [50, 100, 500]:
        B_bench = 256 if d <= 100 else 128
        d_lat: Dict[str, Any] = {"B": B_bench, "runs": {}}

        # k sweep for CholQR2 vs Householder QR
        for k_val in [4, 8, 16]:
            r_val = 4
            c_res = benchmark_training_step_ms(d, B_bench, "deflated_cholqr2", k=k_val, r=r_val)
            h_res = benchmark_training_step_ms(d, B_bench, "deflated_householder", k=k_val, r=r_val)
            d_lat["runs"][f"deflated_cholqr2_k{k_val}_r{r_val}"] = c_res
            d_lat["runs"][f"deflated_householder_k{k_val}_r{r_val}"] = h_res
            print(
                f"  d={d:3d} k={k_val:2d} r={r_val}: CholQR2={c_res['median_ms']:.3f}ms  "
                f"Householder={h_res['median_ms']:.3f}ms  "
                f"(speedup={h_res['median_ms']/c_res['median_ms']:.2f}x)",
                flush=True,
            )

        # Anchor configuration (k=8, r=4) ablations: Veto-1B (A-only), Veto-1E (unshared), Veto-1D (diff-Q on d=100)
        ms_anchor = d_lat["runs"]["deflated_cholqr2_k8_r4"]["median_ms"]
        a_only_res = benchmark_training_step_ms(d, B_bench, "veto1b_a_only", k=8, r=4)
        unsh_res = benchmark_training_step_ms(d, B_bench, "veto1e_unshared", k=8, r=4)
        d_lat["runs"]["veto1b_a_only_k8_r4"] = a_only_res
        d_lat["runs"]["veto1e_unshared_k8_r4"] = unsh_res
        if d == 100:
            try:
                diffq_res = benchmark_training_step_ms(d, B_bench, "deflated_diffq", k=8, r=4)
                d_lat["runs"]["deflated_diffq_k8_r4"] = diffq_res
                print(
                    f"  d=100 k=8 r=4: A-only={a_only_res['median_ms']:.3f}ms  "
                    f"Unshared={unsh_res['median_ms']:.3f}ms  "
                    f"DiffQ={diffq_res['median_ms']:.3f}ms (nan={diffq_res['has_nan']})",
                    flush=True,
                )
            except Exception as exc:
                d_lat["runs"]["deflated_diffq_k8_r4"] = {"error": repr(exc)}
                print(f"  d=100 k=8 r=4: DiffQ FAILED ({exc!r})", flush=True)

        # Sweep m for STDE & Veto-1A STDE-Orth to find exact equal-wall-clock m_eq matching ms_anchor!
        m_candidates = [8, 12, 16, 20, 24, 28, 32]
        stde_ms = {}
        orth_ms = {}
        for m_val in m_candidates:
            s_res = benchmark_training_step_ms(d, B_bench, "stde_gauss", m=m_val)
            o_res = benchmark_training_step_ms(d, B_bench, "veto1a_orth", m=m_val)
            d_lat["runs"][f"stde_gauss_m{m_val}"] = s_res
            d_lat["runs"][f"veto1a_orth_m{m_val}"] = o_res
            stde_ms[m_val] = s_res["median_ms"]
            orth_ms[m_val] = o_res["median_ms"]
        # Extend m if baseline is still faster than Deflated-STDE anchor
        for extra_m in [40, 48, 64, 96]:
            if extra_m >= d:
                break
            need_s = stde_ms[max(stde_ms.keys())] < ms_anchor
            need_o = orth_ms[max(orth_ms.keys())] < ms_anchor
            if not need_s and not need_o:
                break
            if need_s:
                s_res = benchmark_training_step_ms(d, B_bench, "stde_gauss", m=extra_m)
                d_lat["runs"][f"stde_gauss_m{extra_m}"] = s_res
                stde_ms[extra_m] = s_res["median_ms"]
            if need_o:
                o_res = benchmark_training_step_ms(d, B_bench, "veto1a_orth", m=extra_m)
                d_lat["runs"][f"veto1a_orth_m{extra_m}"] = o_res
                orth_ms[extra_m] = o_res["median_ms"]

        # Pick m_eq: closest m whose median_ms is >= 0.90 * ms_anchor (or largest m <= 1.05 * ms_anchor, favoring baseline slightly!)
        def pick_m_eq(ms_map: Dict[int, float], target_ms: float) -> int:
            # Choose the smallest m with ms >= target_ms so baseline gets >= wall-clock budget (strictly fair / conservative!)
            for mv in sorted(ms_map.keys()):
                if ms_map[mv] >= target_ms:
                    return mv
            return max(ms_map.keys())

        m_stde_eq = pick_m_eq(stde_ms, ms_anchor)
        m_orth_eq = pick_m_eq(orth_ms, ms_anchor)
        m_eq_by_d[d] = {"stde_gauss": m_stde_eq, "veto1a_orth": m_orth_eq}
        ms_by_d[d] = {
            "deflated_cholqr2": ms_anchor,
            "stde_gauss_eq": stde_ms[m_stde_eq],
            "veto1a_orth_eq": orth_ms[m_orth_eq],
            "veto1b_a_only": a_only_res["median_ms"],
        }
        d_lat["equal_wallclock_match"] = {
            "anchor_deflated_k8_r4_ms": ms_anchor,
            "stde_gauss_m_eq": m_stde_eq,
            "stde_gauss_m_eq_ms": stde_ms[m_stde_eq],
            "veto1a_orth_m_eq": m_orth_eq,
            "veto1a_orth_m_eq_ms": orth_ms[m_orth_eq],
        }
        print(
            f"  d={d:3d} Equal-WC match: Deflated(k=8,r=4)={ms_anchor:.3f}ms  "
            f"STDE(m={m_stde_eq})={stde_ms[m_stde_eq]:.3f}ms  "
            f"Veto1A-Orth(m={m_orth_eq})={orth_ms[m_orth_eq]:.3f}ms",
            flush=True,
        )
        latency_table[f"d{d}"] = d_lat

    res["latency_scaling_fp32"] = latency_table

    # 3. Controlled-spectrum crossover curve (Regime 3A)
    alphas = [0.25, 0.5, 1.0, 1.5, 2.0]
    print("=== [2/3] Running Controlled-Spectrum Crossover Curve (d=100, 500) ===", flush=True)
    res["regime_3a_controlled_spectrum"] = run_controlled_spectrum_crossover(
        d_list=[100, 500],
        alphas=alphas,
        k=8,
        r=4,
        m_eq_by_d=m_eq_by_d,
        ms_by_d=ms_by_d,
        n_trials=200,
    )
    for d_key in ["d100", "d500"]:
        print(f"  Controlled spectrum {d_key}:", flush=True)
        for a_str, info in res["regime_3a_controlled_spectrum"][d_key]["alphas"].items():
            print(
                f"    alpha={a_str:4s}: Var_ratio vs STDE={info['var_ratio_vs_stde_eq']:8.2f}x  "
                f"vs Veto1A-Orth={info['var_ratio_vs_veto1a_eq']:8.2f}x  "
                f"(Var*Time vs Veto1A={info['var_time_ratio_vs_veto1a']:8.2f}x)",
                flush=True,
            )

    # 4. Real MLP Coupled Operator r=0 Gradient Noise Floor (Regime 3B & 3C)
    print("=== [3/3] Running Real-MLP r=0 Double-Sampling Gradient Noise Floor (d=100) ===", flush=True)
    res["regime_3bc_real_mlp_r0_noise_floor"] = run_real_mlp_r0_gradient_noise_floor(
        d=100,
        alphas=alphas,
        k=8,
        r=4,
        m_stde_eq=m_eq_by_d[100]["stde_gauss"],
        m_orth_eq=m_eq_by_d[100]["veto1a_orth"],
        ms_defl=ms_by_d[100]["deflated_cholqr2"],
        ms_stde=ms_by_d[100]["stde_gauss_eq"],
        ms_orth=ms_by_d[100]["veto1a_orth_eq"],
        ms_a_only=ms_by_d[100]["veto1b_a_only"],
        B=32,
        n_trials=64,
        hidden_dims=(256, 256, 256, 256),
    )
    for a_str, info in res["regime_3bc_real_mlp_r0_noise_floor"]["regime_3b_coupled_alphas"].items():
        rr = info["ratios_equal_wallclock"]
        print(
            f"  MLP Coupled alpha={a_str:4s} (top-8 E={info['top_k_frob_energy_fraction']:.3f}): "
            f"TraceMSE vs Veto1A={rr['trace_mse_vs_veto1a_eq']:7.2f}x  "
            f"r=0 GradNoise vs STDE={rr['grad_noise_vs_stde_eq']:8.2f}x  "
            f"vs Veto1A={rr['grad_noise_vs_veto1a_eq']:8.2f}x  "
            f"vs Veto1B(A-only)={rr['grad_noise_vs_veto1b_a_only']:7.2f}x",
            flush=True,
        )
    r3c = res["regime_3bc_real_mlp_r0_noise_floor"]["regime_3c_isotropic_A_anisotropic_u"]
    rr3c = r3c["ratios_equal_wallclock"]
    print(
        f"  MLP Iso-A Aniso-u (top-8 E={r3c['top_k_frob_energy_fraction']:.3f}): "
        f"TraceMSE vs Veto1A={rr3c['trace_mse_vs_veto1a_eq']:7.2f}x  "
        f"r=0 GradNoise vs Veto1A={rr3c['grad_noise_vs_veto1a_eq']:8.2f}x  "
        f"vs Veto1B(A-only)={rr3c['grad_noise_vs_veto1b_a_only']:7.2f}x",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fp64", "fp32"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.mode == "fp64":
        result = run_fp64_certificates()
    else:
        result = run_fp32_microscope()
    result["total_wall_seconds"] = round(time.perf_counter() - t0, 2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_path = args.out + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp_path, args.out)
    print(f"Saved {args.mode} microscope results to {args.out} ({result['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
