"""Stage-0a Part 2 (Suite 1 Parabolic): Correlated BSB-Corr + Isotropic HJB-LQG Guardrail.

Includes ALL External Review #38 Patch #3 Suite 1 steelmen at strictly equal GPU wall-clock:
  - deflated_asym_T1: Deflated-STDE (Shifted-CholQR3+eigh, k=8, r=4, 2*sg(r1)*r2)
  - stde_asym_eq: Official sail-sg/stde (2*sg(r1)*r2, equal-WC m_eq)
  - stde_single_eq: Single-Sample STDE (unbiased=False, STDE++ App. M, equal-WC m_eq)
  - veto1a_orth_asym_eq: Veto-1A Spherically Orthogonalized STDE (2*sg(r1)*r2, equal-WC m_eq)
  - exact_factor_imp_sparse: ExactFactor(4) + Importance-Weighted Sparse STDE(8) (BSB-Corr steelman)
  - un_em_bsde: Un-EM-BSDE (ICML 2026, arXiv:2605.14643) — zero 2nd-order AD antithetic Euler-Maruyama!

Strict FP32 (jax_default_matmul_precision='highest'), disjoint 10,000-point held-out test set.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Any, Tuple, List

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_default_matmul_precision", "highest")

from deflated_stde import (
    init_mlp_params,
    mlp_apply_scalar,
    directional_2jets_single,
    estimate_trace_deflated_stde_single,
    estimate_trace_stde_single,
)
from pde_benchmarks import (
    make_multifront_params,
    multifront_u_grad_lap,
    multifront_hvp,
    sample_ball_interior,
)


def mlp_tx_apply(params, tx: jax.Array) -> jax.Array:
    """Evaluate u(t, x) where tx = concat([t], x) of shape (d + 1,)."""
    return mlp_apply_scalar(params, tx)


# ---------------------------------------------------------------------------
# Parabolic Benchmark 1: Correlated State-Dependent BSB-Corr (d=100, T=0.5)
#   du/dt + 0.5 Tr(A(x) nabla^2_x u) - r_rate * (u - x^T nabla_x u) = f(t, x)
#   A(x) = sigma(x) sigma(x)^T, sigma(x) = diag(0.5 + 0.3 tanh(x)) @ [B_fac, D_diag]
#   Exact solution u*(t, x) = exp(-r_rate*(T-t)) * multifront(x) (non-isotropic coupled payoff!)
# ---------------------------------------------------------------------------

def make_bsb_factor_params(d: int, k_fac: int = 4, seed: int = 202611, dtype=jnp.float32):
    key = jax.random.PRNGKey(seed + d)
    k1, k2 = jax.random.split(key)
    G = jax.random.normal(k1, (d, k_fac), dtype=dtype)
    Q_fac, _ = jnp.linalg.qr(G, mode="reduced")
    # Factor loadings (dominant correlated factors) + heterogeneous diagonal idiosyncratic vol
    fac_scales = jnp.array([2.5, 2.0, 1.5, 1.0][:k_fac], dtype=dtype)
    B_fac = Q_fac * fac_scales[None, :]  # (d, k_fac)
    d_diag = jnp.linspace(0.4, 0.1, d, dtype=dtype)  # (d,)
    return B_fac, d_diag


def bsb_state_scale(x: jax.Array) -> jax.Array:
    # Smooth positive state-dependent volatility multiplier in [0.2, 0.8]
    return jnp.array(0.5, dtype=x.dtype) + jnp.array(0.3, dtype=x.dtype) * jnp.tanh(x)


def bsb_exact_u_and_rhs(mf, B_fac, d_diag, t: jax.Array, x: jax.Array, T: float = 0.5, r_rate: float = 0.05):
    dtype = x.dtype
    decay = jnp.exp(-jnp.array(r_rate, dtype=dtype) * (jnp.array(T, dtype=dtype) - t))
    u0, g0, _ = multifront_u_grad_lap(mf, x)
    u_val = decay * u0
    du_dt = jnp.array(r_rate, dtype=dtype) * u_val
    g_val = decay * g0

    # sigma(x) = diag(s(x)) @ [B_fac, diag(d_diag)]
    s_x = bsb_state_scale(x)
    F_x = s_x[:, None] * B_fac  # (d, k_fac)
    w_x = (s_x * d_diag) ** 2   # (d,)

    # Exact Tr(A(x) nabla^2 u) = sum_{j=1}^{k_fac} f_j^T H f_j + sum_{i=1}^d w_i H_{ii}
    H_F = jax.vmap(lambda col: multifront_hvp(mf, x, col), in_axes=1, out_axes=1)(F_x)
    tr_fac = jnp.sum(F_x * H_F)

    # Exact diagonal of multifront Hessian in O(d K)
    wx = mf.W @ x
    vx = mf.V @ x
    s_mf = wx + mf.curv * (vx * vx) - mf.b
    z_mf = mf.beta * s_mf
    th = jnp.tanh(z_mf)
    sech2 = 1.0 - th * th
    # d^2/dx_i^2 (tanh(beta s_j)) = -2 beta^2 sech2 th (grad_s_{j,i})^2 + beta sech2 * 2*curv * v_{j,i}^2
    grad_s = mf.W + (2.0 * mf.curv * vx)[:, None] * mf.V  # (K, d)
    diag_fronts = jnp.sum(
        (mf.c * (-2.0 * (mf.beta ** 2) * sech2 * th))[:, None] * (grad_s ** 2)
        + (mf.c * (mf.beta * sech2 * 2.0 * mf.curv))[:, None] * (mf.V ** 2),
        axis=0,
    )
    d = x.shape[0]
    inv_sqrt_d = jnp.array(1.0 / np.sqrt(float(d)), dtype=dtype)
    diag_bg = (-mf.bg_amp * jnp.sin(jnp.sum(x) * inv_sqrt_d) * (inv_sqrt_d ** 2)) * jnp.ones_like(x)
    H_diag = diag_fronts + diag_bg
    tr_diag = jnp.sum(w_x * H_diag)

    tr_total = decay * (tr_fac + tr_diag)
    f_val = du_dt + jnp.array(0.5, dtype=dtype) * tr_total - jnp.array(r_rate, dtype=dtype) * (u_val - jnp.dot(x, g_val))
    return u_val, f_val


# ---------------------------------------------------------------------------
# Parabolic Benchmark 2: Standard Isotropic HJB-LQG Guardrail (d=100, T=1.0)
#   du/dt + Delta u - ||nabla u||^2 = 0, u(T, x) = ||x||^2 / d
#   Exact closed-form solution: u*(t, x) = ||x||^2 / (d + 4(T-t)) + (d/2) ln(1 + 4(T-t)/d)
# ---------------------------------------------------------------------------

def hjb_lqg_exact_u(t: jax.Array, x: jax.Array, T: float = 1.0) -> jax.Array:
    d = float(x.shape[0])
    dtype = x.dtype
    dt = jnp.array(T, dtype=dtype) - t
    denom = jnp.array(d, dtype=dtype) + jnp.array(4.0, dtype=dtype) * dt
    return jnp.sum(x * x) / denom + jnp.array(0.5 * d, dtype=dtype) * jnp.log(denom / jnp.array(d, dtype=dtype))


# ---------------------------------------------------------------------------
# Equal-wall-clock trainer for Suite 1 Parabolic PDEs
# ---------------------------------------------------------------------------

def train_parabolic_arm(
    pde_name: str,
    arm: str,
    d: int,
    budget_s: float,
    seed: int,
    m_eq: int = 16,
    m_single_eq: int = 24,
    k: int = 8,
    r: int = 4,
    B: int = 256,
    B_term: int = 256,
    lam_term: float = 20.0,
    lr_init: float = 1e-3,
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256),
    T_test: jax.Array = None,
    X_test: jax.Array = None,
    u_true_test: jax.Array = None,
) -> Dict[str, Any]:
    dtype = jnp.float32
    T_end = 0.5 if pde_name == "bsb_corr" else 1.0
    r_rate = 0.05
    mf = make_multifront_params(d, K=6, dtype=dtype)
    B_fac, d_diag = make_bsb_factor_params(d, k_fac=4, dtype=dtype)

    key = jax.random.PRNGKey(seed * 1000 + 77)
    k_init, k_train = jax.random.split(key)
    params = init_mlp_params(k_init, d + 1, hidden_dims=hidden_dims, dtype=dtype)

    est_steps = max(int(budget_s * 600), 5000)
    lr_sched = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=est_steps, alpha=0.02)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=lr_sched))
    opt_state = tx.init(params)

    # Spatial-only wrapper for fixed t_i
    def u_x_fn_factory(p, t_i):
        return lambda x_in: mlp_tx_apply(p, jnp.concatenate([t_i[None], x_in]))

    def bsb_sigma_apply(x_i, V):
        # sigma(x) has p = d + k_fac columns: [diag(s) B_fac, diag(s * d_diag)]
        # Wait: even cleaner, represent A(x)^{1/2} via exact matrix-free apply_sigma(V) on R^{d+4},
        # OR simply use d x (d+4) factor matrix! For Deflated-STDE, symmetric M = sigma^T H sigma on R^{d}
        # can use exact square root or apply_sigma on R^{d+4}! Wait: p = d+4 works directly in Deflated-STDE!
        # Let's check: V has shape (d + 4, P). Top 4 rows map through F_x, bottom d rows map through diag(s*d_diag)!
        s_x = bsb_state_scale(x_i)
        F_x = s_x[:, None] * B_fac  # (d, 4)
        sd = s_x * d_diag           # (d,)
        return F_x @ V[:4, :] + sd[:, None] * V[4:, :]

    def bsb_sigma_T_apply(x_i, U):
        # U has shape (d, P) -> returns (d + 4, P)
        s_x = bsb_state_scale(x_i)
        F_x = s_x[:, None] * B_fac
        sd = s_x * d_diag
        return jnp.concatenate([F_x.T @ U, sd[:, None] * U], axis=0)

    p_dim = (d + 4) if pde_name == "bsb_corr" else d

    def loss_fn(p, t_in, X_in, f_in, X_term, u_term, step_key):
        # Terminal condition at t = T_end
        t_T = jnp.full((B_term, 1), T_end, dtype=dtype)
        u_term_pred = jax.vmap(lambda tx_v: mlp_tx_apply(p, tx_v))(jnp.concatenate([t_T, X_term], axis=1))
        term_loss = jnp.mean((u_term_pred - u_term) ** 2)

        if arm == "un_em_bsde":
            # ICML'26 arXiv:2605.14643 Un-EM-BSDE: Zero 2nd-order AD via antithetic Euler-Maruyama SDE step!
            # For each collocation point (t, x), draw 2 independent sets of m_em Brownian vectors xi^(1), xi^(2)
            # Antithetic (u(t+dt, x + sqrt(dt) sigma xi) + u(t+dt, x - sqrt(dt) sigma xi) - 2 u(t, x)) / dt
            # approximates du/dt + 0.5 Tr(A nabla^2 u) (BSB) or du/dt + Delta u (HJB with sqrt(2*dt)) with ZERO 2nd-order AD!
            dt = jnp.array(1e-2, dtype=dtype)
            m_em = m_eq  # same sample count (no 2nd-order AD -> even faster per step, gets MORE steps in equal wall-clock!)
            kb, kc = jax.random.split(step_key, 2)
            Xi1 = jax.random.normal(kb, (B, p_dim, m_em), dtype=dtype)
            Xi2 = jax.random.normal(kc, (B, p_dim, m_em), dtype=dtype)

            def pp_em(t_i, x_i, f_i, xi1, xi2):
                def eval_em_branch(p_in, xi):
                    tx0 = jnp.concatenate([t_i[None], x_i])
                    u0, g_tx = jax.value_and_grad(lambda z: mlp_tx_apply(p_in, z))(tx0)
                    g_x = g_tx[1:]
                    if pde_name == "bsb_corr":
                        dx = jnp.sqrt(dt) * bsb_sigma_apply(x_i, xi)  # (d, m_em)
                    else:
                        dx = jnp.sqrt(jnp.array(2.0, dtype=dtype) * dt) * xi  # (d, m_em)
                    t_next = jnp.full((m_em, 1), t_i + dt, dtype=dtype)
                    u_plus = jax.vmap(lambda dxi: mlp_tx_apply(p_in, jnp.concatenate([(t_i + dt)[None], x_i + dxi])))(dx.T)
                    u_minus = jax.vmap(lambda dxi: mlp_tx_apply(p_in, jnp.concatenate([(t_i + dt)[None], x_i - dxi])))(dx.T)
                    # Mean over m_em antithetic pairs: E[(u(t+dt,x+dx)+u(t+dt,x-dx)-2u(t,x))/(2*dt)] = du/dt + 0.5 Tr(sigma sigma^T H)
                    # Note: for HJB dx = sqrt(2*dt)*xi so 0.5*Tr(2*I*H) = Delta u!
                    it_est = jnp.mean((u_plus + u_minus - jnp.array(2.0, dtype=dtype) * u0) / (jnp.array(2.0, dtype=dtype) * dt))
                    if pde_name == "bsb_corr":
                        return it_est - jnp.array(r_rate, dtype=dtype) * (u0 - jnp.dot(x_i, g_x)) - f_i
                    else:
                        return it_est - jnp.sum(g_x * g_x)

                r2 = eval_em_branch(p, xi2)
                p_sg = jax.lax.stop_gradient(p)
                r1 = jax.lax.stop_gradient(eval_em_branch(p_sg, xi1))
                return jnp.array(2.0, dtype=dtype) * r1 * r2

            pde_loss = jnp.mean(jax.vmap(pp_em)(t_in, X_in, f_in, Xi1, Xi2))
            return pde_loss + jnp.array(lam_term, dtype=dtype) * term_loss, (pde_loss, term_loss)

        def eval_du_dt_and_grad_x(p_in, t_i, x_i):
            tx0 = jnp.concatenate([t_i[None], x_i])
            u0, g_tx = jax.value_and_grad(lambda z: mlp_tx_apply(p_in, z))(tx0)
            return u0, g_tx[0], g_tx[1:]

        if arm == "deflated_asym_T1":
            ka, kb, kc = jax.random.split(step_key, 3)
            S = jax.random.normal(ka, (B, p_dim, k), dtype=dtype)
            G1 = jax.random.normal(kb, (B, p_dim, r), dtype=dtype)
            G2 = jax.random.normal(kc, (B, p_dim, r), dtype=dtype)

            def pp(t_i, x_i, f_i, Si, g1, g2):
                u0, du_dt, g_x = eval_du_dt_and_grad_x(p, t_i, x_i)
                u_apply_t = lambda pp_, xx_: mlp_tx_apply(pp_, jnp.concatenate([t_i[None], xx_]))
                if pde_name == "bsb_corr":
                    f_sig = lambda V: bsb_sigma_apply(x_i, V)
                    f_sig_T = lambda U: bsb_sigma_T_apply(x_i, U)
                    _, t1, t2 = estimate_trace_deflated_stde_single(
                        p, x_i, Si, g1, g2, sigma=None, u_apply=u_apply_t,
                        asymmetric_half_backprop=True, apply_sigma_fn=f_sig, apply_sigma_T_fn=f_sig_T,
                    )
                    base = du_dt - jnp.array(r_rate, dtype=dtype) * (u0 - jnp.dot(x_i, g_x)) - f_i
                    r1 = jax.lax.stop_gradient(base + jnp.array(0.5, dtype=dtype) * t1)
                    r2 = base + jnp.array(0.5, dtype=dtype) * t2
                else:
                    _, t1, t2 = estimate_trace_deflated_stde_single(
                        p, x_i, Si, g1, g2, sigma=None, u_apply=u_apply_t,
                        asymmetric_half_backprop=True,
                    )
                    base = du_dt - jnp.sum(g_x * g_x)
                    r1 = jax.lax.stop_gradient(base + t1)
                    r2 = base + t2
                return jnp.array(2.0, dtype=dtype) * r1 * r2

            pde_loss = jnp.mean(jax.vmap(pp)(t_in, X_in, f_in, S, G1, G2))

        elif arm in ("stde_asym_eq", "veto1a_orth_asym_eq", "stde_single_eq"):
            m_cur = m_single_eq if arm == "stde_single_eq" else m_eq
            kb, kc = jax.random.split(step_key, 2)
            G1 = jax.random.normal(kb, (B, p_dim, m_cur), dtype=dtype)
            G2 = jax.random.normal(kc, (B, p_dim, m_cur), dtype=dtype)
            orth = (arm == "veto1a_orth_asym_eq")
            single = (arm == "stde_single_eq")

            def pp(t_i, x_i, f_i, g1, g2):
                u0, du_dt, g_x = eval_du_dt_and_grad_x(p, t_i, x_i)
                u_apply_t = lambda pp_, xx_: mlp_tx_apply(pp_, jnp.concatenate([t_i[None], xx_]))
                f_sig = (lambda V: bsb_sigma_apply(x_i, V)) if pde_name == "bsb_corr" else None
                _, t1, t2 = estimate_trace_stde_single(
                    p, x_i, g1, g2, sigma=None, u_apply=u_apply_t,
                    orthogonalize=orth, asymmetric_half_backprop=not single,
                    single_sample=single, apply_sigma_fn=f_sig,
                )
                if pde_name == "bsb_corr":
                    base = du_dt - jnp.array(r_rate, dtype=dtype) * (u0 - jnp.dot(x_i, g_x)) - f_i
                    r1 = base + jnp.array(0.5, dtype=dtype) * t1
                    r2 = base + jnp.array(0.5, dtype=dtype) * t2
                else:
                    base = du_dt - jnp.sum(g_x * g_x)
                    r1 = base + t1
                    r2 = base + t2
                if single:
                    return r1 * r1
                return jnp.array(2.0, dtype=dtype) * jax.lax.stop_gradient(r1) * r2

            pde_loss = jnp.mean(jax.vmap(pp)(t_in, X_in, f_in, G1, G2))

        elif arm == "exact_factor_imp_sparse":
            assert pde_name == "bsb_corr"
            # ExactFactor(4) + Importance-Weighted Sparse STDE(8) (External Review #38 steelman!)
            r_imp = 8
            kb, kc = jax.random.split(step_key, 2)

            def pp(t_i, x_i, f_i, k1, k2):
                u0, du_dt, g_x = eval_du_dt_and_grad_x(p, t_i, x_i)
                s_x = bsb_state_scale(x_i)
                F_x = s_x[:, None] * B_fac  # (d, 4)
                w_x = (s_x * d_diag) ** 2   # (d,)
                w_sum = jnp.sum(w_x)
                log_p = jnp.log(w_x / w_sum + 1e-30)
                idx1 = jax.random.categorical(k1, log_p, shape=(r_imp,))
                idx2 = jax.random.categorical(k2, log_p, shape=(r_imp,))
                E1 = jax.nn.one_hot(idx1, d, dtype=dtype).T
                E2 = jax.nn.one_hot(idx2, d, dtype=dtype).T

                u_t_fn = lambda xx_: mlp_tx_apply(p, jnp.concatenate([t_i[None], xx_]))
                V_d = jnp.concatenate([F_x, E2], axis=1)
                _, d2_d = directional_2jets_single(u_t_fn, x_i, V_d)
                tau_F = jnp.sum(d2_d[:4])
                tau_rem2 = (w_sum / float(r_imp)) * jnp.sum(d2_d[4:])

                p_sg = jax.lax.stop_gradient(p)
                u_sg_fn = lambda xx_: mlp_tx_apply(p_sg, jnp.concatenate([t_i[None], xx_]))
                _, d2_1 = directional_2jets_single(u_sg_fn, x_i, jax.lax.stop_gradient(E1))
                tau_rem1 = jax.lax.stop_gradient((w_sum / float(r_imp)) * jnp.sum(d2_1))
                t1 = jax.lax.stop_gradient(tau_F) + tau_rem1
                t2 = tau_F + tau_rem2

                base = du_dt - jnp.array(r_rate, dtype=dtype) * (u0 - jnp.dot(x_i, g_x)) - f_i
                r1 = jax.lax.stop_gradient(base + jnp.array(0.5, dtype=dtype) * t1)
                r2 = base + jnp.array(0.5, dtype=dtype) * t2
                return jnp.array(2.0, dtype=dtype) * r1 * r2

            k1s = jax.random.split(kb, B)
            k2s = jax.random.split(kc, B)
            pde_loss = jnp.mean(jax.vmap(pp)(t_in, X_in, f_in, k1s, k2s))
        else:
            raise ValueError(arm)

        return pde_loss + jnp.array(lam_term, dtype=dtype) * term_loss, (pde_loss, term_loss)

    @jax.jit
    def sample_batch(bk):
        k1, k2, k3 = jax.random.split(bk, 3)
        t_in = jax.random.uniform(k1, (B,), minval=0.0, maxval=T_end, dtype=dtype)
        X_in = sample_ball_interior(k2, B, d, dtype=dtype)
        X_term = sample_ball_interior(k3, B_term, d, dtype=dtype)
        if pde_name == "bsb_corr":
            _, f_in = jax.vmap(lambda ti, xi: bsb_exact_u_and_rhs(mf, B_fac, d_diag, ti, xi, T=T_end, r_rate=r_rate))(t_in, X_in)
            u_term = jax.vmap(lambda xi: multifront_u_grad_lap(mf, xi)[0])(X_term)
        else:
            f_in = jnp.zeros((B,), dtype=dtype)
            u_term = jax.vmap(lambda xi: hjb_lqg_exact_u(jnp.array(T_end, dtype=dtype), xi, T=T_end))(X_term)
        return t_in, X_in, f_in, X_term, u_term

    @jax.jit
    def train_step(p, os_, bk, sk):
        t_in, X_in, f_in, X_term, u_term = sample_batch(bk)
        (tot, (pl, tl)), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, t_in, X_in, f_in, X_term, u_term, sk)
        upd, ns = tx.update(gr, os_, p)
        return optax.apply_updates(p, upd), ns, pl, tl

    @jax.jit
    def eval_rel_l2(p):
        TX = jnp.concatenate([T_test[:, None], X_test], axis=1)
        preds = jax.vmap(lambda tx_v: mlp_tx_apply(p, tx_v))(TX)
        return jnp.linalg.norm(preds - u_true_test) / (jnp.linalg.norm(u_true_test) + 1e-12)

    # Compile warmup
    kw = jax.random.PRNGKey(8888)
    pw, osw = params, opt_state
    for _ in range(3):
        kw, bk, sk = jax.random.split(kw, 3)
        pw, osw, pl, tl = train_step(pw, osw, bk, sk)
        jax.block_until_ready(pl)
    _ = float(eval_rel_l2(pw))

    # Fresh start
    params = init_mlp_params(k_init, d + 1, hidden_dims=hidden_dims, dtype=dtype)
    opt_state = tx.init(params)
    init_l2 = float(eval_rel_l2(params))
    best_l2 = init_l2
    history = [{"wall_s": 0.0, "step": 0, "rel_l2": round(init_l2, 6)}]

    step = 0
    wall_s = 0.0
    eval_every_s = max(budget_s / 10.0, 2.0)
    next_eval_s = eval_every_s

    while wall_s < budget_s:
        tc0 = time.perf_counter()
        for _ in range(25):
            k_train, bk, sk = jax.random.split(k_train, 3)
            params, opt_state, pl, tl = train_step(params, opt_state, bk, sk)
            step += 1
        jax.block_until_ready(pl)
        wall_s += time.perf_counter() - tc0
        if wall_s >= next_eval_s or wall_s >= budget_s:
            cur_l2 = float(eval_rel_l2(params))
            if not np.isfinite(cur_l2):
                history.append({"wall_s": round(wall_s, 3), "step": step, "rel_l2": None, "diverged": True})
                break
            best_l2 = min(best_l2, cur_l2)
            history.append({"wall_s": round(wall_s, 3), "step": step, "rel_l2": round(cur_l2, 6), "pde_loss": round(float(pl), 6), "term_loss": round(float(tl), 6)})
            next_eval_s += eval_every_s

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
        "diverged": not ok,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdes", nargs="+", default=["bsb_corr", "hjb_lqg"])
    parser.add_argument("--d", type=int, default=100)
    parser.add_argument("--budget-s", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "stage": "stage0a_part2_suite1_parabolic",
        "d": args.d,
        "budget_s": args.budget_s,
        "seed": args.seed,
        "jax_version": jax.__version__,
        "devices": [str(dev) for dev in jax.devices()],
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "pdes": {},
    }

    for pde_name in args.pdes:
        print(f"\n================ Suite 1 Parabolic: {pde_name} (d={args.d}, budget={args.budget_s}s) ================", flush=True)
        T_end = 0.5 if pde_name == "bsb_corr" else 1.0
        kt1, kt2 = jax.random.split(jax.random.PRNGKey(999998 + args.d))
        T_test = jax.random.uniform(kt1, (10000,), minval=0.0, maxval=T_end, dtype=jnp.float32)
        X_test = sample_ball_interior(kt2, 10000, args.d, dtype=jnp.float32)
        if pde_name == "bsb_corr":
            mf = make_multifront_params(args.d, K=6, dtype=jnp.float32)
            B_fac, d_diag = make_bsb_factor_params(args.d, k_fac=4, dtype=jnp.float32)
            u_true_test = jax.vmap(lambda ti, xi: bsb_exact_u_and_rhs(mf, B_fac, d_diag, ti, xi, T=T_end)[0])(T_test, X_test)
            arms = ["deflated_asym_T1", "stde_asym_eq", "stde_single_eq", "veto1a_orth_asym_eq", "exact_factor_imp_sparse", "un_em_bsde"]
        else:
            u_true_test = jax.vmap(lambda ti, xi: hjb_lqg_exact_u(ti, xi, T=T_end))(T_test, X_test)
            arms = ["deflated_asym_T1", "stde_asym_eq", "stde_single_eq", "veto1a_orth_asym_eq", "un_em_bsde"]

        pde_runs = {}
        for arm in arms:
            rr = train_parabolic_arm(
                pde_name=pde_name, arm=arm, d=args.d, budget_s=args.budget_s, seed=args.seed,
                T_test=T_test, X_test=X_test, u_true_test=u_true_test,
            )
            pde_runs[arm] = rr
            print(
                f"  {arm:28s}: steps={rr['steps_completed']:6d} ({rr['ms_per_step']:.3f}ms/st) "
                f"final_relL2={rr['final_rel_l2']}  best_relL2={rr['best_rel_l2']}",
                flush=True,
            )
        results["pdes"][pde_name] = pde_runs

    results["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\nSaved Suite 1 parabolic results to {args.out} ({results['total_wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
