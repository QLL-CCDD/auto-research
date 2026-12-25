"""Stage-0a Part 2: 100D Real PDE Gauntlet (Post-External-Review #38 Patched Contract).

Runs strictly EQUAL GPU WALL-CLOCK training (strict FP32, jax_default_matmul_precision='highest')
on the identical RTX 4090 GPU across all real 100D PDEs and all patched steelman baselines:
  - PDE-1 (pde1_iso): 100D Pure Isotropic Steep Curved Multi-Front Allen-Cahn (A = I_100, zero A(x) factor!)
  - PDE-2 (pde2_quasi): 100D Quasilinear Solution-Dependent A(x, nabla u) = I + 25*(nabla u)(nabla u)^T/(1+||nabla u||^2)
  - PDE-3 (pde3_aniso): 100D Rotated State-Dependent Anisotropic Allen-Cahn (alpha=1.5)
  - Guardrail (guardrail_smooth): 100D Smooth Isotropic Semilinear Elliptic (non-degradation check)

Arms (strictly matched wall-clock budget_s after XLA compile warmup):
  - deflated_asym_T1: Deflated-STDE (Shifted-CholQR3+eigh, k=8, r=4, 2*sg(r1)*r2, T_refresh=1)
  - deflated_asym_T5: Deflated-STDE with periodic cached Q (T_refresh=5, AISTATS'25 2502.18808 Sec 4.2)
  - stde_asym_eq: Official sail-sg/stde (2*sg(r1)*r2, Gaussian, equal-WC m_eq)
  - stde_single_eq: Single-Sample STDE (unbiased=False, STDE++ App. M, equal-WC m_eq)
  - veto1a_orth_asym_eq: Veto-1A High-m Spherically Orthogonalized STDE (2*sg(r1)*r2, equal-WC m_eq)
  - sdgd_asym_eq: SDGD coordinate subsampling (2*sg(r1)*r2, equal-WC m_eq)
  - exact_factor_steelman: ExactFactor(grad u)+Veto-1A on PDE-2; ExactFactor(8)+ImpSparse(4) on PDE-3
  - veto1c_whitening: Constant-A_0 coordinate whitening + STDE on PDE-3
  - lorfs: LoRFS (ICML'26 Spotlight axis-aligned low-rank Fourier sum)
  - Second-order SOAP (Patch #4, NO L-BFGS!): {deflated_asym_T1, veto1a_orth_asym_eq, stde_asym_eq} x SOAP

Disjointness (G5):
  - Training collocation stream uses seed-dependent PRNG keys.
  - Held-out evaluation set (10,000 points) uses fixed disjoint seed=999999 with exact FP64 reference u*(x).

Usage:
  JAX_ENABLE_X64=0 python stage0a_part2_pde_gauntlet.py --pdes pde1_iso pde2_quasi pde3_aniso guardrail_smooth --budget-s 60 --seed 0 --out results/part2_seed0.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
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
    make_rotated_diff_params,
    multifront_u_grad_lap,
    quasilinear_apply_sigma,
    rotated_diff_sigma_single,
    pde1_rhs_exact,
    pde2_rhs_exact,
    pde3_rhs_exact,
    sample_ball_interior,
    sample_ball_boundary,
)
from soap_optimizer import init_soap_state, soap_update


# ---------------------------------------------------------------------------
# Guardrail Smooth Isotropic PDE: -Delta u + u^3 - u = f(x)
#   u*(x) = sin(sum(x)/sqrt(d)) + 0.5 * cos(||x||^2 / d)  (smooth isotropic)
# ---------------------------------------------------------------------------

def guardrail_u_and_rhs(x: jax.Array) -> Tuple[jax.Array, jax.Array]:
    d = x.shape[0]
    dtype = x.dtype
    inv_sqrt_d = jnp.array(1.0 / np.sqrt(float(d)), dtype=dtype)
    inv_d = jnp.array(1.0 / float(d), dtype=dtype)
    s1 = jnp.sum(x) * inv_sqrt_d
    r2 = jnp.sum(x * x) * inv_d
    u_val = jnp.sin(s1) + jnp.array(0.5, dtype=dtype) * jnp.cos(r2)
    # Delta(sin(s1)) = -sin(s1)
    # grad(cos(r2)) = -sin(r2) * (2/d) x
    # Delta(cos(r2)) = -cos(r2) * (4/d^2) ||x||^2 - sin(r2) * (2/d) * d = -cos(r2)*(4/d)*r2 - 2*sin(r2)
    lap_u = -jnp.sin(s1) + jnp.array(0.5, dtype=dtype) * (
        -jnp.cos(r2) * (jnp.array(4.0, dtype=dtype) * inv_d * r2) - jnp.array(2.0, dtype=dtype) * jnp.sin(r2)
    )
    f_val = -lap_u + (u_val ** 3) - u_val
    return u_val, f_val


# ---------------------------------------------------------------------------
# LoRFS Baseline (ICML'26 Spotlight: Axis-Aligned Low-Rank Fourier Sum)
#   u(x) = sum_{r=1}^R c_r * prod_{j=1}^d (1 + a_{r,j} cos(w_{r,j} x_j) + b_{r,j} sin(w_{r,j} x_j)) / sqrt(norm)
#   Using log-space / bounded Fourier product sum to remain stable in d=100!
# ---------------------------------------------------------------------------

def init_lorfs_params(key: jax.Array, d: int, rank: int = 32, n_freq: int = 4, dtype=jnp.float32):
    """Axis-aligned separable Low-Rank Fourier Sum: u(x) = sum_{r=1}^R c_r * prod_{j=1}^d phi_{r,j}(x_j).
    Uses normalized per-coordinate 1D Fourier factors phi_{r,j}(x_j) = 1 + (1/sqrt(d)) * sum_k (a cos(k x_j) + b sin(k x_j))
    so the d-fold product does not overflow/underflow in d=100 while preserving exact analytical 2nd derivatives!
    """
    k1, k2, k3 = jax.random.split(key, 3)
    scale = jnp.array(0.2 / np.sqrt(float(d)), dtype=dtype)
    a = jax.random.normal(k1, (rank, d, n_freq), dtype=dtype) * scale
    b = jax.random.normal(k2, (rank, d, n_freq), dtype=dtype) * scale
    c = jax.random.normal(k3, (rank,), dtype=dtype) * jnp.array(0.2 / np.sqrt(float(rank)), dtype=dtype)
    bias = jnp.array(0.0, dtype=dtype)
    return (a, b, c, bias)


def lorfs_apply_scalar(params, x: jax.Array) -> jax.Array:
    """Axis-aligned separable Low-Rank Fourier Sum (jet-compatible via exp(sum(log(phi))))."""
    a, b, c, bias = params
    n_freq = a.shape[-1]
    freqs = jnp.arange(1, n_freq + 1, dtype=x.dtype)  # (F,)
    ang = x[:, None] * freqs[None, :]
    cs = jnp.cos(ang)  # (d, F)
    sn = jnp.sin(ang)  # (d, F)
    # Smooth strictly-positive bounded per-coordinate 1D Fourier factors in (0.5, 1.5)
    raw = jnp.einsum("rdf,df->rd", a, cs) + jnp.einsum("rdf,df->rd", b, sn)
    phi = jnp.array(1.0, dtype=x.dtype) + jnp.array(0.5, dtype=x.dtype) * jnp.tanh(raw)
    prod_r = jnp.exp(jnp.sum(jnp.log(phi), axis=-1))  # (R,)
    return jnp.dot(c, prod_r) + bias


# ---------------------------------------------------------------------------
# Held-out exact test set builder (strictly disjoint key = 999999)
# ---------------------------------------------------------------------------

def build_test_set(pde_name: str, d: int, n_test: int = 10000) -> Tuple[jax.Array, jax.Array]:
    key = jax.random.PRNGKey(999999 + d)
    X_test = sample_ball_interior(key, n_test, d, dtype=jnp.float32)
    if pde_name == "guardrail_smooth":
        u_true = jax.vmap(lambda x: guardrail_u_and_rhs(x)[0])(X_test)
    else:
        mf = make_multifront_params(d, K=6, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: multifront_u_grad_lap(mf, x)[0])(X_test)
    return X_test, u_true


# ---------------------------------------------------------------------------
# Single-arm equal-wall-clock trainer
# ---------------------------------------------------------------------------

def train_single_arm(
    pde_name: str,
    arm: str,
    optimizer_name: str,
    d: int,
    budget_s: float,
    seed: int,
    m_eq: int,
    m_single_eq: int,
    k: int = 8,
    r: int = 4,
    T_refresh: int = 1,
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

    mf = make_multifront_params(d, K=6, dtype=dtype)
    rd = make_rotated_diff_params(d, alpha=1.5, dtype=dtype) if pde_name == "pde3_aniso" else None

    # Precompute constant A0^{-1/2} for Veto-1C whitening on PDE-3 (evaluated at origin x=0!)
    if pde_name == "pde3_aniso":
        sig0 = rotated_diff_sigma_single(rd, jnp.zeros((d,), dtype=dtype))
        # A0 = sig0 @ sig0^T -> whitening matrix W0 = Q0 diag(lam^{-1/2}) Q0^T (approx sig0^{-1})
        # Equivalently x_tilde = sig0^{-1} x => u(x) = v(sig0^{-1} x), nabla^2_x u = sig0^{-T} nabla^2_z v sig0^{-1}
        # For PDE-3 we directly feed whitened coordinates z = sig0^{-1} x into MLP (2-line input whitening!)
        sig0_inv = jnp.linalg.pinv(sig0)
        rem_lams = rd.lam[k:]
        rem_sum = jnp.sum(rem_lams)
        rem_probs = rem_lams / rem_sum
    else:
        sig0_inv = None
        rem_lams = None
        rem_sum = None
        rem_probs = None

    # Model & apply function
    if arm == "lorfs":
        params = init_lorfs_params(k_init, d, rank=32, n_freq=4, dtype=dtype)
        u_apply_fn = lorfs_apply_scalar
    elif arm == "veto1c_whitening":
        assert pde_name == "pde3_aniso"
        params = init_mlp_params(k_init, d, hidden_dims=hidden_dims, dtype=dtype)
        u_apply_fn = lambda p, x: mlp_apply_scalar(p, sig0_inv @ x)
    else:
        params = init_mlp_params(k_init, d, hidden_dims=hidden_dims, dtype=dtype)
        u_apply_fn = mlp_apply_scalar

    # Optimizer setup (Adam with cosine decay + grad clip vs SOAP with cosine decay + grad clip)
    # Estimate ~50,000 max steps for smooth cosine decay floor 1e-5 over wall-clock budget
    est_steps = max(int(budget_s * 600), 5000)
    lr_sched = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=est_steps, alpha=0.02)

    if optimizer_name == "adam":
        tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(learning_rate=lr_sched),
        )
        opt_state = tx.init(params)
    elif optimizer_name == "soap":
        assert arm != "lorfs", "SOAP only used on MLP arms"
        opt_state = init_soap_state(params)
    else:
        raise ValueError(optimizer_name)

    def rhs_batch(X_in):
        if pde_name == "pde1_iso":
            return jax.vmap(lambda x: pde1_rhs_exact(mf, x, nu=1.0))(X_in)
        elif pde_name == "pde2_quasi":
            return jax.vmap(lambda x: pde2_rhs_exact(mf, x, gamma=25.0))(X_in)
        elif pde_name == "pde3_aniso":
            return jax.vmap(lambda x: pde3_rhs_exact(mf, rd, x))(X_in)
        elif pde_name == "guardrail_smooth":
            return jax.vmap(guardrail_u_and_rhs)(X_in)
        raise ValueError(pde_name)

    def residual_from_trace(t_val, u_val, f_val):
        if pde_name == "pde2_quasi":
            return -t_val + (u_val ** 3) + u_val - f_val
        else:
            return -t_val + (u_val ** 3) - u_val - f_val

    def compute_Q_batch(p, X_in, sig_in, S_in):
        def q_one(x_i, sg_i, Si):
            if pde_name == "pde2_quasi":
                p_sg = jax.lax.stop_gradient(p)
                g_sg = jax.grad(lambda z: u_apply_fn(p_sg, z))(x_i)
                f_sg = lambda V: quasilinear_apply_sigma(g_sg, V, gamma=25.0)
                return compute_deflation_subspace_single(
                    p, x_i, Si, sigma=None, u_apply=u_apply_fn,
                    apply_sigma_fn=f_sg, apply_sigma_T_fn=f_sg,
                )
            return compute_deflation_subspace_single(
                p, x_i, Si, sigma=sg_i, u_apply=u_apply_fn,
            )
        sig_arg = sig_in if sig_in is not None else jnp.zeros((X_in.shape[0], 1), dtype=dtype)
        return jax.vmap(lambda x_i, sg, Si: q_one(x_i, sg if sig_in is not None else None, Si))(X_in, sig_arg, S_in)

    def loss_fn(p, X_in, f_in, X_bc, u_bc, sig_in, step_key, cached_Q=None, cached_reff=None):
        # Boundary condition loss (identical across all arms!)
        u_bc_pred = jax.vmap(lambda x: u_apply_fn(p, x))(X_bc)
        bc_loss = jnp.mean((u_bc_pred - u_bc) ** 2)

        if arm in ("deflated_asym_T1", "deflated_asym_T5"):
            ka, kb, kc = jax.random.split(step_key, 3)
            S = jax.random.normal(ka, (B, d, k), dtype=dtype)
            G1 = jax.random.normal(kb, (B, d, r), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, r), dtype=dtype)

            def pp(x_i, sg_i, Si, g1, g2, qi, ri):
                if pde_name == "pde2_quasi":
                    g_df = jax.grad(lambda z: u_apply_fn(p, z))(x_i)
                    f_df = lambda V: quasilinear_apply_sigma(g_df, V, gamma=25.0)
                    if cached_Q is not None:
                        return estimate_trace_deflated_given_Q_single(
                            p, x_i, qi, ri, g1, g2, sigma=None, u_apply=u_apply_fn,
                            asymmetric_half_backprop=True, apply_sigma_fn=f_df,
                        )
                    g_sg = jax.lax.stop_gradient(g_df)
                    f_sg = lambda V: quasilinear_apply_sigma(g_sg, V, gamma=25.0)
                    Qm, rm = compute_deflation_subspace_single(
                        p, x_i, Si, sigma=None, u_apply=u_apply_fn,
                        apply_sigma_fn=f_sg, apply_sigma_T_fn=f_sg,
                    )
                    return estimate_trace_deflated_given_Q_single(
                        p, x_i, Qm, rm, g1, g2, sigma=None, u_apply=u_apply_fn,
                        asymmetric_half_backprop=True, apply_sigma_fn=f_df,
                    )
                else:
                    if cached_Q is not None:
                        return estimate_trace_deflated_given_Q_single(
                            p, x_i, qi, ri, g1, g2, sigma=sg_i, u_apply=u_apply_fn,
                            asymmetric_half_backprop=True,
                        )
                    return estimate_trace_deflated_stde_single(
                        p, x_i, Si, g1, g2, sigma=sg_i, u_apply=u_apply_fn,
                        asymmetric_half_backprop=True,
                    )

            sig_arg = sig_in if sig_in is not None else jnp.zeros((B, 1), dtype=dtype)
            q_arg = cached_Q if cached_Q is not None else jnp.zeros((B, d, k), dtype=dtype)
            r_arg = cached_reff if cached_reff is not None else jnp.zeros((B,), dtype=dtype)
            uv, t1, t2 = jax.vmap(
                lambda x_i, sg, Si, g1, g2, qi, ri: pp(x_i, sg if sig_in is not None else None, Si, g1, g2, qi, ri)
            )(X_in, sig_arg, S, G1, G2, q_arg, r_arg)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm in ("stde_asym_eq", "veto1a_orth_asym_eq", "stde_single_eq", "veto1c_whitening", "lorfs"):
            m_cur = m_single_eq if arm == "stde_single_eq" else m_eq
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, m_cur), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, m_cur), dtype=dtype)
            orth = (arm == "veto1a_orth_asym_eq")
            single = (arm == "stde_single_eq")

            def pp(x_i, sg_i, g1, g2):
                if pde_name == "pde2_quasi":
                    g_df = jax.grad(lambda z: u_apply_fn(p, z))(x_i)
                    f_df = lambda V: quasilinear_apply_sigma(g_df, V, gamma=25.0)
                    return estimate_trace_stde_single(
                        p, x_i, g1, g2, sigma=None, u_apply=u_apply_fn,
                        orthogonalize=orth, asymmetric_half_backprop=not single,
                        single_sample=single, apply_sigma_fn=f_df,
                    )
                return estimate_trace_stde_single(
                    p, x_i, g1, g2, sigma=sg_i, u_apply=u_apply_fn,
                    orthogonalize=orth, asymmetric_half_backprop=not single,
                    single_sample=single,
                )

            sig_arg = sig_in if sig_in is not None else jnp.zeros((B, 1), dtype=dtype)
            uv, t1, t2 = jax.vmap(
                lambda x_i, sg, g1, g2: pp(x_i, sg if sig_in is not None else None, g1, g2)
            )(X_in, sig_arg, G1, G2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            if single:
                pde_loss = jnp.mean(r1 * r1)
            else:
                pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "sdgd_asym_eq":
            # Coordinate subsampling (SDGD): sample m_eq coordinate basis vectors e_j (without replacement/uniform)
            kb, kc = jax.random.split(step_key, 2)
            idx1 = jax.random.randint(kb, (B, m_eq), 0, d)
            idx2 = jax.random.randint(kc, (B, m_eq), 0, d)
            scale = jnp.array(float(d) / float(m_eq), dtype=dtype)

            def pp(x_i, sg_i, i1, i2):
                E1 = jax.nn.one_hot(i1, d, dtype=dtype).T  # (d, m_eq)
                E2 = jax.nn.one_hot(i2, d, dtype=dtype).T
                if pde_name == "pde2_quasi":
                    g_df = jax.grad(lambda z: u_apply_fn(p, z))(x_i)
                    f_df = lambda V: quasilinear_apply_sigma(g_df, V, gamma=25.0)
                    V2 = f_df(E2)
                    V1 = jax.lax.stop_gradient(f_df(E1))
                elif sg_i is not None:
                    V2 = sg_i @ E2
                    V1 = jax.lax.stop_gradient(sg_i @ E1)
                else:
                    V2 = E2
                    V1 = E1
                uf = lambda z: u_apply_fn(p, z)
                uv_, d2_2 = directional_2jets_single(uf, x_i, V2)
                t2 = scale * jnp.sum(d2_2)
                p_sg = jax.lax.stop_gradient(p)
                u_sg = lambda z: u_apply_fn(p_sg, z)
                _, d2_1 = directional_2jets_single(u_sg, x_i, V1)
                t1 = jax.lax.stop_gradient(scale * jnp.sum(d2_1))
                return uv_, t1, t2

            sig_arg = sig_in if sig_in is not None else jnp.zeros((B, 1), dtype=dtype)
            uv, t1, t2 = jax.vmap(lambda x_i, sg, i1, i2: pp(x_i, sg if sig_in is not None else None, i1, i2))(X_in, sig_arg, idx1, idx2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "exact_factor_steelman":
            if pde_name == "pde2_quasi":
                kb, kc = jax.random.split(step_key, 2)
                G1 = jax.random.normal(kb, (B, d, m_eq), dtype=dtype)
                G2 = jax.random.normal(kc, (B, d, m_eq), dtype=dtype)
                def pp(x_i, g1, g2):
                    uf = lambda z: u_apply_fn(p, z)
                    gu = jax.grad(uf)(x_i)
                    wg = jnp.array(25.0, dtype=dtype) / (jnp.array(1.0, dtype=dtype) + jnp.sum(gu * gu))
                    W1 = jax.lax.stop_gradient(cholqr2_fullrank(g1))
                    W2 = jax.lax.stop_gradient(cholqr2_fullrank(g2))
                    sc = jnp.array(float(d) / float(m_eq), dtype=dtype)
                    V_d = jnp.concatenate([gu[:, None], W2], axis=1)
                    uv_, d2_d = directional_2jets_single(uf, x_i, V_d)
                    tg = wg * d2_d[0]
                    tl2 = sc * jnp.sum(d2_d[1:])
                    p_sg = jax.lax.stop_gradient(p)
                    u_sg = lambda z: u_apply_fn(p_sg, z)
                    _, d2_1 = directional_2jets_single(u_sg, x_i, W1)
                    tl1 = jax.lax.stop_gradient(sc * jnp.sum(d2_1))
                    return uv_, jax.lax.stop_gradient(tg) + tl1, tg + tl2
                uv, t1, t2 = jax.vmap(pp)(X_in, G1, G2)
            elif pde_name == "pde3_aniso":
                kb, kc = jax.random.split(step_key, 2)
                log_p = jnp.log(rem_probs + 1e-30)
                idx1 = jax.random.categorical(kb, log_p, shape=(B, r))
                idx2 = jax.random.categorical(kc, log_p, shape=(B, r))
                exact_F = sig_in[:, :, :k]
                rem_cols = sig_in[:, :, k:]
                def pp(x_i, Fi, Ri, i1, i2):
                    uf = lambda z: u_apply_fn(p, z)
                    Qr2 = Ri[:, i2] / jnp.sqrt(rem_lams[i2])[None, :]
                    V_d = jnp.concatenate([Fi, Qr2], axis=1)
                    uv_, d2_d = directional_2jets_single(uf, x_i, V_d)
                    tF = jnp.sum(d2_d[:k])
                    tr2 = (rem_sum / float(r)) * jnp.sum(d2_d[k:])
                    p_sg = jax.lax.stop_gradient(p)
                    u_sg = lambda z: u_apply_fn(p_sg, z)
                    Qr1 = jax.lax.stop_gradient(Ri[:, i1] / jnp.sqrt(rem_lams[i1])[None, :])
                    _, d2_1 = directional_2jets_single(u_sg, x_i, Qr1)
                    tr1 = jax.lax.stop_gradient((rem_sum / float(r)) * jnp.sum(d2_1))
                    return uv_, jax.lax.stop_gradient(tF) + tr1, tF + tr2
                uv, t1, t2 = jax.vmap(pp)(X_in, exact_F, rem_cols, idx1, idx2)
            else:
                raise ValueError(f"exact_factor_steelman not defined for {pde_name}")
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)
        else:
            raise ValueError(arm)

        total = pde_loss + jnp.array(lam_bc, dtype=dtype) * bc_loss
        return total, (pde_loss, bc_loss)

    @jax.jit
    def sample_batch(bk):
        k1, k2 = jax.random.split(bk)
        X_in = sample_ball_interior(k1, B, d, dtype=dtype)
        _, f_in = rhs_batch(X_in)
        X_bc = sample_ball_boundary(k2, B_bc, d, dtype=dtype)
        u_bc, _ = rhs_batch(X_bc)
        sig_in = jax.vmap(lambda x: rotated_diff_sigma_single(rd, x))(X_in) if pde_name == "pde3_aniso" else None
        return X_in, f_in, X_bc, u_bc, sig_in

    @jax.jit
    def train_step_fresh(p, o_state, step_idx, bk, sk):
        X_in, f_in, X_bc, u_bc, sig_in = sample_batch(bk)
        (tot, (pl, bcl)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, X_in, f_in, X_bc, u_bc, sig_in, sk)
        if optimizer_name == "adam":
            upd, ns = tx.update(grads, o_state, p)
            np_ = optax.apply_updates(p, upd)
        else:
            lr_now = lr_sched(step_idx)
            np_, ns = soap_update(p, grads, o_state, lr=lr_now)
        return np_, ns, pl, bcl

    @jax.jit
    def train_step_cached_block(p, o_state, step_idx, bk, sk):
        """Runs T_refresh steps on one collocation batch, computing Q ONCE at step 0!"""
        X_in, f_in, X_bc, u_bc, sig_in = sample_batch(bk)
        sk_q, sk_loop = jax.random.split(sk)
        S_q = jax.random.normal(sk_q, (B, d, k), dtype=dtype)
        Q_c, reff_c = compute_Q_batch(p, X_in, sig_in, S_q)
        loop_keys = jax.random.split(sk_loop, T_refresh)

        def body(carry, item):
            pp, os_, s_i = carry
            lk = item
            (tot, (pl, bcl)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                pp, X_in, f_in, X_bc, u_bc, sig_in, lk, cached_Q=Q_c, cached_reff=reff_c
            )
            if optimizer_name == "adam":
                upd, ns = tx.update(grads, os_, pp)
                np_ = optax.apply_updates(pp, upd)
            else:
                lr_now = lr_sched(s_i)
                np_, ns = soap_update(pp, grads, os_, lr=lr_now)
            return (np_, ns, s_i + 1), (pl, bcl)

        (p_end, os_end, _), (pls, bcls) = jax.lax.scan(body, (p, o_state, step_idx), loop_keys)
        return p_end, os_end, pls[-1], bcls[-1]

    @jax.jit
    def eval_rel_l2(p):
        preds = jax.vmap(lambda x: u_apply_fn(p, x))(X_test)
        return jnp.linalg.norm(preds - u_true_test) / (jnp.linalg.norm(u_true_test) + 1e-12)

    # XLA compile warmup (NOT counted toward equal wall-clock budget!)
    use_cached = (arm == "deflated_asym_T5") and (T_refresh > 1)
    k_warm = jax.random.PRNGKey(7777)
    p_warm, os_warm = params, opt_state
    for wi in range(3):
        k_warm, bk, sk = jax.random.split(k_warm, 3)
        if use_cached:
            p_warm, os_warm, pl, bcl = train_step_cached_block(p_warm, os_warm, jnp.array(0, dtype=jnp.int32), bk, sk)
        else:
            p_warm, os_warm, pl, bcl = train_step_fresh(p_warm, os_warm, jnp.array(0, dtype=jnp.int32), bk, sk)
        jax.block_until_ready(pl)
    _ = float(eval_rel_l2(p_warm))

    # Reset params & opt_state cleanly after warmup so step 0 starts identically across ALL arms!
    if arm == "lorfs":
        params = init_lorfs_params(k_init, d, rank=32, n_freq=4, dtype=dtype)
    else:
        params = init_mlp_params(k_init, d, hidden_dims=hidden_dims, dtype=dtype)
    opt_state = tx.init(params) if optimizer_name == "adam" else init_soap_state(params)

    # Strictly equal GPU wall-clock training loop!
    init_rel_l2 = float(eval_rel_l2(params))
    history = [{"wall_s": 0.0, "step": 0, "rel_l2": round(init_rel_l2, 6)}]
    best_rel_l2 = init_rel_l2
    time_to_1e1 = None
    time_to_1e2 = None
    time_to_1e3 = None

    step = 0
    eval_interval_s = max(budget_s / 12.0, 2.0)
    next_eval_s = eval_interval_s
    train_wall_s = 0.0
    chunk_steps = 25 if not use_cached else 5  # 5 blocks * 5 = 25 steps per sync check

    while train_wall_s < budget_s:
        t_chunk0 = time.perf_counter()
        for _ in range(chunk_steps):
            k_train, bk, sk = jax.random.split(k_train, 3)
            if use_cached:
                params, opt_state, pl, bcl = train_step_cached_block(params, opt_state, jnp.array(step, dtype=jnp.int32), bk, sk)
                step += T_refresh
            else:
                params, opt_state, pl, bcl = train_step_fresh(params, opt_state, jnp.array(step, dtype=jnp.int32), bk, sk)
                step += 1
        jax.block_until_ready(pl)
        train_wall_s += time.perf_counter() - t_chunk0

        if train_wall_s >= next_eval_s or train_wall_s >= budget_s:
            # Evaluation time is NOT charged to training wall-clock!
            cur_l2 = float(eval_rel_l2(params))
            if not np.isfinite(cur_l2):
                history.append({"wall_s": round(train_wall_s, 3), "step": step, "rel_l2": None, "diverged": True})
                break
            best_rel_l2 = min(best_rel_l2, cur_l2)
            if time_to_1e1 is None and cur_l2 <= 0.1:
                time_to_1e1 = round(train_wall_s, 3)
            if time_to_1e2 is None and cur_l2 <= 0.01:
                time_to_1e2 = round(train_wall_s, 3)
            if time_to_1e3 is None and cur_l2 <= 0.001:
                time_to_1e3 = round(train_wall_s, 3)
            history.append({
                "wall_s": round(train_wall_s, 3),
                "step": step,
                "rel_l2": round(cur_l2, 6),
                "pde_loss": round(float(pl), 6),
                "bc_loss": round(float(bcl), 6),
            })
            next_eval_s += eval_interval_s

    final_rel_l2 = float(eval_rel_l2(params))
    final_ok = bool(np.isfinite(final_rel_l2))
    return {
        "pde": pde_name,
        "arm": arm,
        "optimizer": optimizer_name,
        "d": d,
        "seed": seed,
        "budget_s": budget_s,
        "actual_train_wall_s": round(train_wall_s, 3),
        "steps_completed": step,
        "ms_per_step": round(1000.0 * train_wall_s / max(step, 1), 4),
        "m_used": m_single_eq if arm == "stde_single_eq" else (m_eq if "eq" in arm or arm in ("veto1c_whitening", "exact_factor_steelman") else 0),
        "k_used": k if ("deflated" in arm or (arm == "exact_factor_steelman" and pde_name == "pde3_aniso")) else 0,
        "r_used": r if ("deflated" in arm or (arm == "exact_factor_steelman" and pde_name == "pde3_aniso")) else 0,
        "init_rel_l2": round(init_rel_l2, 6),
        "final_rel_l2": round(final_rel_l2, 6) if final_ok else None,
        "best_rel_l2": round(best_rel_l2, 6),
        "time_to_1e1_s": time_to_1e1,
        "time_to_1e2_s": time_to_1e2,
        "time_to_1e3_s": time_to_1e3,
        "diverged": not final_ok,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdes", nargs="+", default=["pde1_iso", "pde2_quasi", "pde3_aniso", "guardrail_smooth"])
    parser.add_argument("--d", type=int, default=100)
    parser.add_argument("--budget-s", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--m-eq", type=int, default=16)
    parser.add_argument("--m-single-eq", type=int, default=24)
    parser.add_argument("--include-soap", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "stage": "stage0a_part2_pde_gauntlet",
        "d": args.d,
        "budget_s": args.budget_s,
        "seed": args.seed,
        "m_eq": args.m_eq,
        "m_single_eq": args.m_single_eq,
        "jax_version": jax.__version__,
        "devices": [str(dev) for dev in jax.devices()],
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "pdes": {},
    }

    for pde_name in args.pdes:
        print(f"\n================ PDE: {pde_name} (d={args.d}, budget={args.budget_s}s, seed={args.seed}) ================", flush=True)
        X_test, u_true_test = build_test_set(pde_name, args.d, n_test=10000)

        arm_list: List[Tuple[str, str, int]] = [
            ("deflated_asym_T1", "adam", 1),
            ("deflated_asym_T5", "adam", 5),
            ("stde_asym_eq", "adam", 1),
            ("stde_single_eq", "adam", 1),
            ("veto1a_orth_asym_eq", "adam", 1),
            ("sdgd_asym_eq", "adam", 1),
            ("lorfs", "adam", 1),
        ]
        if pde_name in ("pde2_quasi", "pde3_aniso"):
            arm_list.append(("exact_factor_steelman", "adam", 1))
        if pde_name == "pde3_aniso":
            arm_list.append(("veto1c_whitening", "adam", 1))
        if args.include_soap and pde_name in ("pde1_iso", "pde2_quasi", "pde3_aniso"):
            arm_list.extend([
                ("deflated_asym_T1", "soap", 1),
                ("veto1a_orth_asym_eq", "soap", 1),
                ("stde_asym_eq", "soap", 1),
            ])

        pde_runs = {}
        for arm_name, opt_name, t_ref in arm_list:
            key_name = f"{arm_name}__{opt_name}"
            lr_val = 3e-3 if opt_name == "soap" else (5e-3 if arm_name == "lorfs" else 1e-3)
            run_res = train_single_arm(
                pde_name=pde_name,
                arm=arm_name,
                optimizer_name=opt_name,
                d=args.d,
                budget_s=args.budget_s,
                seed=args.seed,
                m_eq=args.m_eq,
                m_single_eq=args.m_single_eq,
                T_refresh=t_ref,
                lr_init=lr_val,
                X_test=X_test,
                u_true_test=u_true_test,
            )
            pde_runs[key_name] = run_res
            print(
                f"  {key_name:30s}: steps={run_res['steps_completed']:6d} ({run_res['ms_per_step']:.3f}ms/st) "
                f"final_relL2={run_res['final_rel_l2']}  best_relL2={run_res['best_rel_l2']}  "
                f"t@1e-2={run_res['time_to_1e2_s']}s",
                flush=True,
            )
        results["pdes"][pde_name] = pde_runs
        # Incremental atomic save after each PDE finishes
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out)

    results["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\nSaved Part 2 gauntlet results to {args.out} ({results['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
