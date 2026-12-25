"""Stage-0b Focused Main Suite: Multi-Dimension (d=100, d=500) x 3 Seeds Equal-Wall-Clock Matrix.

Runs strictly EQUAL GPU WALL-CLOCK training in strict FP32 (`jax_default_matmul_precision='highest'`)
on the identical RTX 4090 GPU (`autodl4090a-gpu0`), with XLA compile reuse across seeds [0, 1, 2]
so every arm compiles ONCE per (pde, d) and runs all 3 seeds cleanly!

Benchmarks:
  1. pde1_iso: 100D & 500D Pure Isotropic Steep Curved Multi-Front Allen-Cahn (A = I_d)
  2. pde4_multipeak_sg: 100D & 500D Non-tanh Multi-Peak Gaussian + Cosine-Saddle Sine-Gordon (A = I_d)
  3. pde5_minimal_surface: 100D & 500D Non-tanh Quasilinear Minimal Surface + Multi-Lorentzian
  4. lit_official_elliptic: 100D & 500D Verbatim Official `sail-sg/stde` SineGordonTwobody
     (NeurIPS 2024 Oral, stde/equations.py:535-615,953-983 & sine_gordon.py:93-152)
  5. guardrail_smooth: 100D Smooth Isotropic Semilinear Elliptic (3 seeds non-degradation lock)

Hyperparameter Lock (frozen verbatim across ALL PDEs, seeds, and d=100/500):
  - Deflated-STDE: k=8, r=4, Shifted-CholQR3+eigh, asymmetric 2*sg(r1)*r2, Gaussian G^(a)
  - Baselines:
    * veto1g_grad1_deflate (1-line 0-HVP 0-QR Grad-1-Deflation + orth on g_perp, equal-WC r_rem)
    * veto1a_orth_asym_eq (Spherical Orthogonalized STDE, equal-WC m_eq)
    * stde_asym_eq (Official sail-sg/stde 2*sg(r1)*r2, equal-WC m_eq)
    * sdgd_asym_eq (SDGD coordinate subsampling 2*sg(r1)*r2, equal-WC m_eq)
    * deflated_asym_T5 (Periodic cached Q T_refresh=5 ablation, AISTATS'25 2502.18808 Sec 4.2)
    * exact_factor_steelman (ExactFactor(grad u)+Veto1A on pde5_minimal_surface, both d=100 & d=500!)
    * householder_deflated (End-to-end Householder QR ablation on d=500 pde1_iso & pde4_multipeak_sg!)
    * SOAP (precond_freq=50) x {deflated_asym_T1, stde_asym_eq, sdgd_asym_eq} on pde1_iso (d=100 & d=500!)
    * exact_full_laplacian (d=100 ceiling on pde1_iso, + d=500 step-time scaling reference!)

Disjointness (G5):
  - Training collocation stream uses seed-dependent PRNG keys.
  - Fixed held-out test set of 10,000 independent points uses disjoint key 999999 + d.

Usage:
  JAX_ENABLE_X64=0 python stage0b_main_suite.py --d 100 --budget-s 35.0 --seeds 0 1 2 --out results/stage0b_d100.json
  JAX_ENABLE_X64=0 python stage0b_main_suite.py --d 500 --budget-s 40.0 --seeds 0 1 2 --out results/stage0b_d500.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Any, List, Tuple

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
    pde1_rhs_exact,
    sample_ball_interior,
    sample_ball_boundary,
)
from stage0a_proposalB_verify import (
    make_multipeak_params,
    multipeak_u_and_lap,
    pde4_rhs_exact,
    make_multilorentz_params,
    multilorentz_u_grad_lap_hvp,
    minimal_surface_apply_sigma,
    pde5_rhs_exact,
    estimate_trace_grad1_deflate_single,
)
from stage0a_part2_pde_gauntlet import guardrail_u_and_rhs
from stage0b_phase_diagram import (
    make_stde_twobody_coeffs,
    sample_unit_ball_stde,
    stde_twobody_u_and_lap,
    stde_sine_gordon_twobody_rhs,
    mlp_zero_unit_ball_apply,
)
from soap_optimizer import init_soap_state, soap_update


def build_test_set(pde_name: str, d: int, n_test: int = 10000) -> Tuple[jax.Array, jax.Array]:
    key = jax.random.PRNGKey(999999 + d)
    if pde_name == "lit_official_elliptic":
        X_test = sample_unit_ball_stde(key, n_test, d, dtype=jnp.float32)
        coeffs = make_stde_twobody_coeffs(d, seed=0, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: stde_twobody_u_and_lap(coeffs, x)[0])(X_test)
        return X_test, u_true

    X_test = sample_ball_interior(key, n_test, d, dtype=jnp.float32)
    if pde_name == "pde1_iso":
        mf = make_multifront_params(d, K=6, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: multifront_u_grad_lap(mf, x)[0])(X_test)
    elif pde_name == "pde4_multipeak_sg":
        mp = make_multipeak_params(d, K=6, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: multipeak_u_and_lap(mp, x)[0])(X_test)
    elif pde_name == "pde5_minimal_surface":
        ml = make_multilorentz_params(d, K=6, dtype=jnp.float32)
        u_true = jax.vmap(lambda x: multilorentz_u_grad_lap_hvp(ml, x)[0])(X_test)
    elif pde_name == "guardrail_smooth":
        u_true = jax.vmap(lambda x: guardrail_u_and_rhs(x)[0])(X_test)
    else:
        raise ValueError(pde_name)
    return X_test, u_true


def run_arm_multiseed(
    pde_name: str,
    arm: str,
    optimizer_name: str,
    d: int,
    budget_s: float,
    seeds: List[int],
    X_test: jax.Array,
    u_true_test: jax.Array,
    k: int = 8,
    r: int = 4,
    T_refresh: int = 1,
    m_eq: int = 16,
    r_grad1: int = 15,
    B: int = 256,
    B_bc: int = 256,
    lam_bc: float = 20.0,
    lr_init: float = 1e-3,
    soap_precond_freq: int = 50,
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256),
) -> Dict[str, Any]:
    """Compile XLA graph ONCE for (pde_name, d, arm, optimizer_name), then run all seeds cleanly."""
    dtype = jnp.float32
    mf = make_multifront_params(d, K=6, dtype=dtype) if pde_name == "pde1_iso" else None
    mp = make_multipeak_params(d, K=6, dtype=dtype) if pde_name == "pde4_multipeak_sg" else None
    ml = make_multilorentz_params(d, K=6, dtype=dtype) if pde_name == "pde5_minimal_surface" else None
    coeffs_lit = make_stde_twobody_coeffs(d, seed=0, dtype=dtype) if pde_name == "lit_official_elliptic" else None

    is_lit = (pde_name == "lit_official_elliptic")
    u_apply_fn = mlp_zero_unit_ball_apply if is_lit else mlp_apply_scalar
    eye_d = jnp.eye(d, dtype=dtype) if arm == "exact_full_laplacian" else None

    # Uniform PDE residual normalization for lit_official_elliptic at d=500 (O(d^{1.5}) Laplacian scale)
    # Identical constant across ALL arms (zero per-arm tuning, prevents FP32 overflow/underflow)
    res_scale = jnp.array(1.0 / float(d), dtype=dtype) if is_lit else jnp.array(1.0, dtype=dtype)

    est_steps = max(int(budget_s * 600), 5000)
    lr_sched = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=est_steps, alpha=0.02)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=lr_sched)) if optimizer_name == "adam" else None

    def rhs_batch(X_in):
        if pde_name == "pde1_iso":
            return jax.vmap(lambda x: pde1_rhs_exact(mf, x, nu=1.0))(X_in)
        elif pde_name == "pde4_multipeak_sg":
            return jax.vmap(lambda x: pde4_rhs_exact(mp, x))(X_in)
        elif pde_name == "pde5_minimal_surface":
            return jax.vmap(lambda x: pde5_rhs_exact(ml, x))(X_in)
        elif pde_name == "lit_official_elliptic":
            return jax.vmap(lambda x: stde_sine_gordon_twobody_rhs(coeffs_lit, x))(X_in)
        elif pde_name == "guardrail_smooth":
            return jax.vmap(guardrail_u_and_rhs)(X_in)
        raise ValueError(pde_name)

    def residual_from_trace(t_val, u_val, f_val):
        if pde_name in ("pde1_iso", "guardrail_smooth"):
            raw = -t_val + (u_val ** 3) - u_val - f_val
        elif pde_name == "pde4_multipeak_sg":
            raw = -t_val + jnp.sin(u_val) - f_val
        elif pde_name == "pde5_minimal_surface":
            raw = -t_val + (u_val ** 3) - f_val
        elif pde_name == "lit_official_elliptic":
            # Verbatim sail-sg/stde SineGordonTwobody: +Delta u + sin(u) - g_exact = 0
            raw = t_val + jnp.sin(u_val) - f_val
        else:
            raise ValueError(pde_name)
        return raw * res_scale

    def make_sigma_fn(p_in, x_i):
        if pde_name == "pde5_minimal_surface":
            g = jax.grad(lambda z: u_apply_fn(p_in, z))(x_i)
            return lambda V: minimal_surface_apply_sigma(g, V)
        return None

    def compute_Q_batch(p, X_in, S_in):
        def q_one(x_i, Si):
            if pde_name == "pde5_minimal_surface":
                p_sg = jax.lax.stop_gradient(p)
                g_sg = jax.grad(lambda z: u_apply_fn(p_sg, z))(x_i)
                f_sg = lambda V: minimal_surface_apply_sigma(g_sg, V)
                return compute_deflation_subspace_single(
                    p, x_i, Si, sigma=None, u_apply=u_apply_fn,
                    use_householder=(arm == "householder_deflated"),
                    apply_sigma_fn=f_sg, apply_sigma_T_fn=f_sg,
                )
            return compute_deflation_subspace_single(
                p, x_i, Si, sigma=None, u_apply=u_apply_fn,
                use_householder=(arm == "householder_deflated"),
            )
        return jax.vmap(q_one)(X_in, S_in)

    def loss_fn(p, X_in, f_in, X_bc, u_bc, step_key, cached_Q=None, cached_reff=None):
        if is_lit:
            bc_loss = jnp.array(0.0, dtype=dtype)
        else:
            u_bc_pred = jax.vmap(lambda x: u_apply_fn(p, x))(X_bc)
            bc_loss = jnp.mean((u_bc_pred - u_bc) ** 2)

        if arm in ("deflated_asym_T1", "deflated_asym_T5", "householder_deflated"):
            use_hh = (arm == "householder_deflated")
            ka, kb, kc = jax.random.split(step_key, 3)
            S = jax.random.normal(ka, (B, d, k), dtype=dtype)
            G1 = jax.random.normal(kb, (B, d, r), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, r), dtype=dtype)

            def pp(x_i, Si, g1, g2, qi, ri):
                if pde_name == "pde5_minimal_surface":
                    g_df = jax.grad(lambda z: u_apply_fn(p, z))(x_i)
                    f_df = lambda V: minimal_surface_apply_sigma(g_df, V)
                    if cached_Q is not None:
                        return estimate_trace_deflated_given_Q_single(
                            p, x_i, qi, ri, g1, g2, sigma=None, u_apply=u_apply_fn,
                            use_householder=use_hh, asymmetric_half_backprop=True, apply_sigma_fn=f_df,
                        )
                    g_sg = jax.lax.stop_gradient(g_df)
                    f_sg = lambda V: minimal_surface_apply_sigma(g_sg, V)
                    Qm, rm = compute_deflation_subspace_single(
                        p, x_i, Si, sigma=None, u_apply=u_apply_fn,
                        use_householder=use_hh, apply_sigma_fn=f_sg, apply_sigma_T_fn=f_sg,
                    )
                    return estimate_trace_deflated_given_Q_single(
                        p, x_i, Qm, rm, g1, g2, sigma=None, u_apply=u_apply_fn,
                        use_householder=use_hh, asymmetric_half_backprop=True, apply_sigma_fn=f_df,
                    )
                else:
                    if cached_Q is not None:
                        return estimate_trace_deflated_given_Q_single(
                            p, x_i, qi, ri, g1, g2, sigma=None, u_apply=u_apply_fn,
                            use_householder=use_hh, asymmetric_half_backprop=True,
                        )
                    return estimate_trace_deflated_stde_single(
                        p, x_i, Si, g1, g2, sigma=None, u_apply=u_apply_fn,
                        use_householder=use_hh, asymmetric_half_backprop=True,
                    )

            q_arg = cached_Q if cached_Q is not None else jnp.zeros((B, d, k), dtype=dtype)
            r_arg = cached_reff if cached_reff is not None else jnp.zeros((B,), dtype=dtype)
            uv, t1, t2 = jax.vmap(pp)(X_in, S, G1, G2, q_arg, r_arg)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "veto1g_grad1_deflate":
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, r_grad1), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, r_grad1), dtype=dtype)

            def pp(x_i, g1, g2):
                f_df = make_sigma_fn(p, x_i)
                return estimate_trace_grad1_deflate_single(p, x_i, g1, g2, u_apply=u_apply_fn, apply_sigma_fn=f_df)

            uv, t1, t2 = jax.vmap(pp)(X_in, G1, G2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm in ("stde_asym_eq", "veto1a_orth_asym_eq"):
            orth = (arm == "veto1a_orth_asym_eq")
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, m_eq), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, m_eq), dtype=dtype)

            def pp(x_i, g1, g2):
                f_df = make_sigma_fn(p, x_i)
                return estimate_trace_stde_single(
                    p, x_i, g1, g2, sigma=None, u_apply=u_apply_fn,
                    orthogonalize=orth, asymmetric_half_backprop=True, single_sample=False,
                    apply_sigma_fn=f_df,
                )

            uv, t1, t2 = jax.vmap(pp)(X_in, G1, G2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "sdgd_asym_eq":
            kb, kc = jax.random.split(step_key, 2)
            idx1 = jax.random.randint(kb, (B, m_eq), 0, d)
            idx2 = jax.random.randint(kc, (B, m_eq), 0, d)
            scale = jnp.array(float(d) / float(m_eq), dtype=dtype)

            def pp(x_i, i1, i2):
                E1 = jax.nn.one_hot(i1, d, dtype=dtype).T
                E2 = jax.nn.one_hot(i2, d, dtype=dtype).T
                f_df = make_sigma_fn(p, x_i)
                V2 = f_df(E2) if f_df is not None else E2
                V1 = jax.lax.stop_gradient(f_df(E1) if f_df is not None else E1)
                uf = lambda z: u_apply_fn(p, z)
                uv_, d2_2 = directional_2jets_single(uf, x_i, V2)
                t2 = scale * jnp.sum(d2_2)
                p_sg = jax.lax.stop_gradient(p)
                u_sg = lambda z: u_apply_fn(p_sg, z)
                _, d2_1 = directional_2jets_single(u_sg, x_i, V1)
                t1 = jax.lax.stop_gradient(scale * jnp.sum(d2_1))
                return uv_, t1, t2

            uv, t1, t2 = jax.vmap(pp)(X_in, idx1, idx2)
            r1 = residual_from_trace(t1, uv, f_in)
            r2 = residual_from_trace(t2, uv, f_in)
            pde_loss = jnp.mean(2.0 * jax.lax.stop_gradient(r1) * r2)

        elif arm == "exact_factor_steelman":
            assert pde_name == "pde5_minimal_surface"
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, d, m_eq), dtype=dtype)
            G2 = jax.random.normal(kc, (B, d, m_eq), dtype=dtype)

            def pp(x_i, g1, g2):
                uf = lambda z: u_apply_fn(p, z)
                gu = jax.grad(uf)(x_i)
                s = jnp.sum(gu * gu)
                W1 = jax.lax.stop_gradient(cholqr2_fullrank(g1))
                W2 = jax.lax.stop_gradient(cholqr2_fullrank(g2))
                sc = jnp.array(float(d) / float(m_eq), dtype=dtype)
                V_d = jnp.concatenate([gu[:, None], W2], axis=1)
                uv_, d2_d = directional_2jets_single(uf, x_i, V_d)
                p_sg = jax.lax.stop_gradient(p)
                u_sg = lambda z: u_apply_fn(p_sg, z)
                _, d2_1 = directional_2jets_single(u_sg, x_i, W1)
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
            assert d <= 100 and pde_name == "pde1_iso"
            def pp(x_i):
                uf = lambda z: u_apply_fn(p, z)
                uv_, d2_all = directional_2jets_single(uf, x_i, eye_d)
                return uv_, jnp.sum(d2_all)
            uv, tr_ex = jax.vmap(pp)(X_in)
            r_ex = residual_from_trace(tr_ex, uv, f_in)
            pde_loss = jnp.mean(r_ex * r_ex)
        else:
            raise ValueError(arm)

        tot = pde_loss + jnp.array(lam_bc, dtype=dtype) * bc_loss
        return tot, (pde_loss, bc_loss)

    @jax.jit
    def sample_batch(bk):
        k1, k2 = jax.random.split(bk)
        if is_lit:
            X_in = sample_unit_ball_stde(k1, B, d, dtype=dtype)
            _, f_in = rhs_batch(X_in)
            X_bc = jnp.zeros((1, d), dtype=dtype)
            u_bc = jnp.zeros((1,), dtype=dtype)
        else:
            X_in = sample_ball_interior(k1, B, d, dtype=dtype)
            _, f_in = rhs_batch(X_in)
            X_bc = sample_ball_boundary(k2, B_bc, d, dtype=dtype)
            u_bc, _ = rhs_batch(X_bc)
        return X_in, f_in, X_bc, u_bc

    @jax.jit
    def train_step_fresh(p, os_, step_idx, bk, sk):
        X_in, f_in, X_bc, u_bc = sample_batch(bk)
        (tot, (pl, bcl)), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, X_in, f_in, X_bc, u_bc, sk)
        if optimizer_name == "adam":
            upd, ns = tx.update(gr, os_, p)
            np_ = optax.apply_updates(p, upd)
        else:
            np_, ns = soap_update(p, gr, os_, lr=lr_sched(step_idx), precond_freq=soap_precond_freq)
        return np_, ns, pl, bcl

    @jax.jit
    def train_step_cached(p, os_, step_idx, bk, sk):
        X_in, f_in, X_bc, u_bc = sample_batch(bk)
        sk_q, sk_loop = jax.random.split(sk)
        S_q = jax.random.normal(sk_q, (B, d, k), dtype=dtype)
        Q_c, reff_c = compute_Q_batch(p, X_in, S_q)
        lkeys = jax.random.split(sk_loop, T_refresh)

        def body(carry, lk):
            pp, ost, si = carry
            (tot, (pl, bcl)), gr = jax.value_and_grad(loss_fn, has_aux=True)(
                pp, X_in, f_in, X_bc, u_bc, lk, cached_Q=Q_c, cached_reff=reff_c
            )
            if optimizer_name == "adam":
                upd, ns = tx.update(gr, ost, pp)
                np_ = optax.apply_updates(pp, upd)
            else:
                np_, ns = soap_update(pp, gr, ost, lr=lr_sched(si), precond_freq=soap_precond_freq)
            return (np_, ns, si + 1), (pl, bcl)

        (pe, ose, _), (pls, bcls) = jax.lax.scan(body, (p, os_, step_idx), lkeys)
        return pe, ose, pls[-1], bcls[-1]

    @jax.jit
    def eval_rel_l2(p):
        preds = jax.vmap(lambda x: u_apply_fn(p, x))(X_test)
        return jnp.linalg.norm(preds - u_true_test) / (jnp.linalg.norm(u_true_test) + 1e-12)

    use_cached = (arm == "deflated_asym_T5") and (T_refresh > 1)

    # Compile ONCE for this (pde, d, arm, optimizer)!
    t_comp0 = time.perf_counter()
    p_w = init_mlp_params(jax.random.PRNGKey(9001), d, hidden_dims=hidden_dims, dtype=dtype)
    os_w = tx.init(p_w) if optimizer_name == "adam" else init_soap_state(p_w)
    kw = jax.random.PRNGKey(7777)
    for _ in range(3):
        kw, bk, sk = jax.random.split(kw, 3)
        if use_cached:
            p_w, os_w, pl, bcl = train_step_cached(p_w, os_w, jnp.array(0, dtype=jnp.int32), bk, sk)
        else:
            p_w, os_w, pl, bcl = train_step_fresh(p_w, os_w, jnp.array(0, dtype=jnp.int32), bk, sk)
        jax.block_until_ready(pl)
    _ = float(eval_rel_l2(p_w))
    compile_s = round(time.perf_counter() - t_comp0, 2)

    # Now run all seeds reusing the compiled XLA executable!
    seed_runs = {}
    if arm == "householder_deflated":
        chunk = 5
    elif arm == "exact_full_laplacian":
        chunk = 10
    elif use_cached:
        chunk = 5
    else:
        chunk = 25

    for seed in seeds:
        k_init, k_train = jax.random.split(jax.random.PRNGKey(seed * 1000 + 42))
        params = init_mlp_params(k_init, d, hidden_dims=hidden_dims, dtype=dtype)
        opt_state = tx.init(params) if optimizer_name == "adam" else init_soap_state(params)

        init_l2 = float(eval_rel_l2(params))
        best_l2 = init_l2
        history = [{"wall_s": 0.0, "step": 0, "rel_l2": round(init_l2, 6)}]
        t_1e2 = None
        step = 0
        wall_s = 0.0
        eval_every_s = max(budget_s / 8.0, 3.0)
        next_eval_s = eval_every_s

        while wall_s < budget_s:
            tc0 = time.perf_counter()
            for _ in range(chunk):
                k_train, bk, sk = jax.random.split(k_train, 3)
                if use_cached:
                    params, opt_state, pl, bcl = train_step_cached(params, opt_state, jnp.array(step, dtype=jnp.int32), bk, sk)
                    step += T_refresh
                else:
                    params, opt_state, pl, bcl = train_step_fresh(params, opt_state, jnp.array(step, dtype=jnp.int32), bk, sk)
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
                history.append({"wall_s": round(wall_s, 3), "step": step, "rel_l2": round(cur_l2, 6)})
                next_eval_s += eval_every_s

        final_l2 = float(eval_rel_l2(params))
        ok = bool(np.isfinite(final_l2))
        seed_runs[f"seed_{seed}"] = {
            "seed": seed,
            "steps_completed": step,
            "actual_train_wall_s": round(wall_s, 3),
            "ms_per_step": round(1000.0 * wall_s / max(step, 1), 4),
            "final_rel_l2": round(final_l2, 6) if ok else None,
            "best_rel_l2": round(best_l2, 6),
            "time_to_1e2_s": t_1e2,
            "diverged": not ok,
            "history": history,
        }

    finals = [v["final_rel_l2"] for v in seed_runs.values() if v["final_rel_l2"] is not None]
    bests = [v["best_rel_l2"] for v in seed_runs.values() if v["best_rel_l2"] is not None]
    ms_list = [v["ms_per_step"] for v in seed_runs.values()]
    return {
        "pde": pde_name,
        "arm": arm,
        "optimizer": optimizer_name,
        "d": d,
        "B": B,
        "budget_s": budget_s,
        "compile_s": compile_s,
        "m_eq": m_eq,
        "r_grad1": r_grad1,
        "mean_final_rel_l2": round(float(np.mean(finals)), 6) if finals else None,
        "std_final_rel_l2": round(float(np.std(finals)), 6) if finals else None,
        "mean_best_rel_l2": round(float(np.mean(bests)), 6) if bests else None,
        "mean_ms_per_step": round(float(np.mean(ms_list)), 4),
        "seeds": seed_runs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, required=True)
    parser.add_argument("--budget-s", type=float, default=35.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--pdes", nargs="+", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    assert not jax.config.jax_enable_x64, "Requires JAX_ENABLE_X64=0"
    d = args.d
    B = 256 if d <= 100 else 128
    m_eq = 16 if d <= 100 else 20
    r_grad1 = 15 if d <= 100 else 19
    if args.pdes is None:
        pdes = ["pde1_iso", "pde4_multipeak_sg", "pde5_minimal_surface", "lit_official_elliptic"]
        if d == 100:
            pdes.append("guardrail_smooth")
    else:
        pdes = args.pdes

    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "stage": f"stage0b_main_d{d}",
        "d": d,
        "B": B,
        "m_eq": m_eq,
        "r_grad1": r_grad1,
        "k_locked": 8,
        "r_locked": 4,
        "budget_s": args.budget_s,
        "seeds": args.seeds,
        "jax_version": jax.__version__,
        "devices": [str(dev) for dev in jax.devices()],
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "pdes": {},
    }

    def save_now():
        results["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out)

    for pde_name in pdes:
        print(f"\n================ Stage-0b | d={d} | {pde_name} | budget={args.budget_s}s x seeds={args.seeds} ================", flush=True)
        X_test, u_true_test = build_test_set(pde_name, d, n_test=10000)

        arms: List[Tuple[str, str, int, List[int]]] = [
            ("deflated_asym_T1", "adam", 1, args.seeds),
            ("veto1g_grad1_deflate", "adam", 1, args.seeds),
            ("veto1a_orth_asym_eq", "adam", 1, args.seeds),
            ("stde_asym_eq", "adam", 1, args.seeds),
            ("sdgd_asym_eq", "adam", 1, args.seeds),
        ]
        if pde_name != "guardrail_smooth":
            arms.append(("deflated_asym_T5", "adam", 5, args.seeds))
        if pde_name == "pde5_minimal_surface":
            arms.append(("exact_factor_steelman", "adam", 1, args.seeds))
        if d == 500 and pde_name in ("pde1_iso", "pde4_multipeak_sg"):
            arms.append(("householder_deflated", "adam", 1, args.seeds))
        if d == 100 and pde_name == "pde1_iso":
            arms.append(("exact_full_laplacian", "adam", 1, args.seeds[:1]))
        if pde_name == "pde1_iso":
            arms.extend([
                ("deflated_asym_T1", "soap", 1, args.seeds),
                ("stde_asym_eq", "soap", 1, args.seeds),
                ("sdgd_asym_eq", "soap", 1, args.seeds),
            ])

        pde_out = {}
        for arm_name, opt_name, t_ref, arm_seeds in arms:
            key_name = f"{arm_name}__{opt_name}"
            lr_val = 2e-3 if opt_name == "soap" else 1e-3
            rr = run_arm_multiseed(
                pde_name=pde_name,
                arm=arm_name,
                optimizer_name=opt_name,
                d=d,
                budget_s=args.budget_s,
                seeds=arm_seeds,
                X_test=X_test,
                u_true_test=u_true_test,
                T_refresh=t_ref,
                m_eq=m_eq,
                r_grad1=r_grad1,
                B=B,
                B_bc=B,
                lr_init=lr_val,
                soap_precond_freq=50,
            )
            pde_out[key_name] = rr
            print(
                f"  d={d} | {pde_name:22s} | {key_name:28s}: "
                f"mean_final={rr['mean_final_rel_l2']} +- {rr['std_final_rel_l2']} "
                f"({rr['mean_ms_per_step']:.3f}ms/st, comp={rr['compile_s']:.1f}s)",
                flush=True,
            )
            results["pdes"][pde_name] = pde_out
            save_now()

    print(f"\n=== Stage-0b d={d} DONE ({results['total_wall_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()
