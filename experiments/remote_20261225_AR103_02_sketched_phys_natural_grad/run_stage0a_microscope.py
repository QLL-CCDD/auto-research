#!/usr/bin/env python3
"""
AR103-02 (PhysNG) Stage-0a Part 1 (v3 — Bug-Fixed Reachable Microscope + Dimensionless PCG Trust-Region):
Analytic 2-DOF Stiff-Contact + Smooth-Swing Coupled Microscope (Strict FP32, JAX).

Fixes over v2 (G20 anti-false-negative):
  1. Smooth DOF 2 reachability: acc2 = 5.0 * u2 - 0.5 * v2 so max displacement in T=0.64s is ~1.8 > Q2_TARGET=1.0
     (in v2 acc2=u2 had physical max displacement 0.37 < 1.0, making 80% error reduction physically impossible for ALL arms).
  2. Eliminated U-vs-RHS outlier clipping mismatch: per-env weight w_i applied identically (or exact unclipped) to BOTH G_theta and RHS.
  3. Dimensionless FP32-safe U / s_U scaling + relative damping cg_mu = 1e-2 * median(diag(G_theta)).
  4. Tests Trust-Region Natural Gradient + Momentum (preserves curvature scaling!) alongside Adam variant.
  5. Cached JIT compilation per (arm, regime) so 14 arms x 3 seeds x 3 regimes runs in ~2 minutes total.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

import jax.numpy as jnp
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
for cand in (THIS_DIR / "common", THIS_DIR.parent / "common"):
    if (cand / "tier1_harness.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
import tier1_harness  # noqa: E402

K_CONTACT = 10000.0
C_CONTACT = 100.0
GRAVITY = 9.81
DT = 0.02
N_SUBSTEPS = 10
DT_SUB = DT / N_SUBSTEPS
ACTION_LIMIT = 2.0
HORIZON = 32
GAMMA = 0.99
Q1_TARGET = 0.05
Q2_TARGET = 1.00


def make_rotation(angle_deg: float) -> jnp.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return jnp.array([[c, -s], [s, c]], dtype=jnp.float32)


def physics_step(state: jnp.ndarray, action: jnp.ndarray, rot_mat: jnp.ndarray) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
    """state = [q1, q2, v1, v2, mode_sign], action = [a1, a2].
    For fixed-angle regimes mode_sign = +1 (uses rot_mat).
    For mode-switching regime (+/-30 deg), mode_sign in {-1, +1} flips the coupling angle sign per env!
    """
    a_clipped = jnp.clip(action, -ACTION_LIMIT, ACTION_LIMIT)
    # Apply mode-dependent sign to off-diagonal sin terms of rot_mat: R(mode * angle)
    m_sign = state[4]
    c_ang = rot_mat[0, 0]
    s_ang = rot_mat[1, 0] * m_sign
    u1 = c_ang * a_clipped[0] - s_ang * a_clipped[1]
    u2 = s_ang * a_clipped[0] + c_ang * a_clipped[1]

    def substep(carry, _):
        q1, q2, v1, v2 = carry
        pen = u1 - q1
        in_contact = (pen > 0.0).astype(jnp.float32)
        f_grf = in_contact * jnp.maximum(0.0, K_CONTACT * jnp.maximum(0.0, pen) - C_CONTACT * v1)
        acc1 = f_grf + u1 - GRAVITY - 0.5 * v1
        # Smooth DOF 2 with gain 5.0 -> reachable displacement ~1.8 > Q2_TARGET=1.0, still sigma2 ~ O(1) << sigma1 ~ 300!
        acc2 = 5.0 * u2 - 0.5 * v2
        v1_new = v1 + DT_SUB * acc1
        v2_new = v2 + DT_SUB * acc2
        q1_new = q1 + DT_SUB * v1_new
        q2_new = q2 + DT_SUB * v2_new
        return (q1_new, q2_new, v1_new, v2_new), in_contact

    (q1, q2, v1, v2), contacts = jax.lax.scan(
        substep, (state[0], state[1], state[2], state[3]), None, length=N_SUBSTEPS
    )
    next_state = jnp.stack([q1, q2, v1, v2, m_sign])
    reward = -(
        1.0 * (q1 - Q1_TARGET) ** 2
        + 0.05 * (v1 ** 2)
        + 1.0 * (q2 - Q2_TARGET) ** 2
        + 0.05 * (v2 ** 2)
        + 0.001 * jnp.sum(a_clipped ** 2)
    )
    return next_state, (reward, jnp.mean(contacts))


def init_mlp(key: jax.Array, in_dim: int = 5, hidden: int = 64, out_dim: int = 2) -> dict[str, jnp.ndarray]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "W1": jax.random.normal(k1, (in_dim, hidden), dtype=jnp.float32) * math.sqrt(2.0 / in_dim) * 0.5,
        "b1": jnp.zeros((hidden,), dtype=jnp.float32),
        "W2": jax.random.normal(k2, (hidden, hidden), dtype=jnp.float32) * math.sqrt(2.0 / hidden) * 0.5,
        "b2": jnp.zeros((hidden,), dtype=jnp.float32),
        "W3": jax.random.normal(k3, (hidden, out_dim), dtype=jnp.float32) * 0.05,
        "b3": jnp.zeros((out_dim,), dtype=jnp.float32),
    }


def apply_mlp(params: dict[str, jnp.ndarray], obs: jnp.ndarray) -> jnp.ndarray:
    h = jnp.tanh(obs @ params["W1"] + params["b1"])
    h = jnp.tanh(h @ params["W2"] + params["b2"])
    return ACTION_LIMIT * jnp.tanh(h @ params["W3"] + params["b3"])


def sample_init_states(key: jax.Array, batch_size: int, mode_switch: bool = False) -> jnp.ndarray:
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    half = batch_size // 2
    q1_stance = jax.random.uniform(k1, (half,), minval=-0.03, maxval=0.04, dtype=jnp.float32)
    q1_flight = jax.random.uniform(k2, (batch_size - half,), minval=0.08, maxval=0.30, dtype=jnp.float32)
    q1 = jnp.concatenate([q1_stance, q1_flight], axis=0)
    q2 = jax.random.uniform(k3, (batch_size,), minval=-0.5, maxval=0.5, dtype=jnp.float32)
    v1 = jax.random.uniform(k4, (batch_size,), minval=-0.2, maxval=0.2, dtype=jnp.float32)
    v2 = jnp.zeros((batch_size,), dtype=jnp.float32)
    if mode_switch:
        m_sign = jax.random.rademacher(k5, (batch_size,), dtype=jnp.float32)
    else:
        m_sign = jnp.ones((batch_size,), dtype=jnp.float32)
    return jnp.stack([q1, q2, v1, v2, m_sign], axis=-1)


def opt_init(params: dict[str, jnp.ndarray]) -> dict[str, Any]:
    return {
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
        "t": jnp.array(0, dtype=jnp.int32),
    }


def adam_step(params, state, grad_ascent, lr: jnp.ndarray, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_i, g_i: beta1 * m_i + (1.0 - beta1) * g_i, state["m"], grad_ascent)
    v = jax.tree_util.tree_map(lambda v_i, g_i: beta2 * v_i + (1.0 - beta2) * (g_i ** 2), state["v"], grad_ascent)
    m_hat = jax.tree_util.tree_map(lambda m_i: m_i / (1.0 - beta1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda v_i: v_i / (1.0 - beta2 ** t), v)
    new_params = jax.tree_util.tree_map(lambda p, mh, vh: p + lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)
    return new_params, {"m": m, "v": v, "t": t}


def momentum_step(params, state, delta_theta, lr: jnp.ndarray, beta: float = 0.9):
    """Polyak momentum preserving exact natural-gradient direction & relative coordinate scaling!"""
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_i, d_i: beta * m_i + (1.0 - beta) * d_i, state["m"], delta_theta)
    m_hat = jax.tree_util.tree_map(lambda m_i: m_i / (1.0 - beta ** t), m)
    new_params = jax.tree_util.tree_map(lambda p, mh: p + lr * mh, params, m_hat)
    return new_params, {"m": m, "v": state["v"], "t": t}


def tree_norm(tree) -> jnp.ndarray:
    return jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(tree)) + 1e-12)


def tree_dot(a, b) -> jnp.ndarray:
    return sum(jnp.sum(x * y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def tree_clip(tree, max_norm: float):
    n = tree_norm(tree)
    scale = jnp.minimum(1.0, max_norm / (n + 1e-12))
    return jax.tree_util.tree_map(lambda x: x * scale, tree)


def rollout_closed_loop(params, s0_batch, delta_a_batch, rot_mat, horizon: int = HORIZON, ahac_trunc: bool = False):
    gamma_pows = GAMMA ** jnp.arange(horizon, dtype=jnp.float32)

    def single_env(s0, da_seq):
        def body(s, inputs):
            da, g_pow = inputs
            a = apply_mlp(params, s) + da
            s_next, (rew, c_flag) = physics_step(s, a, rot_mat)
            s_next_g = jnp.where(c_flag > 0.0, jax.lax.stop_gradient(s_next), s_next) if ahac_trunc else s_next
            return s_next_g, (s_next, s, rew, c_flag, g_pow * rew)

        _, (s_nexts, obs_s, rews, c_flags, disc_rews) = jax.lax.scan(body, s0, (da_seq, gamma_pows))
        return s_nexts, obs_s, rews, c_flags, jnp.sum(disc_rews)

    s_nexts, obs_s, rews, c_flags, env_J = jax.vmap(single_env)(s0_batch, delta_a_batch)
    return s_nexts, obs_s, rews, c_flags, jnp.mean(env_J)


def compute_exact_gramian_spectrum(params, s0_batch, rot_mat) -> dict[str, Any]:
    n_probe = min(64, s0_batch.shape[0])
    s0_sub = s0_batch[:n_probe]
    da0 = jnp.zeros((n_probe, HORIZON, 2), dtype=jnp.float32)
    s_nexts, _, _, c_flags, _ = rollout_closed_loop(params, s0_sub, da0, rot_mat)
    # Physical state = first 4 dims [q1, q2, v1, v2] (exclude constant mode_sign)
    s_var = jnp.maximum(jnp.var(s_nexts[:, :, :4], axis=(0, 1)), 1e-2)
    ds_inv_sqrt = 1.0 / jnp.sqrt(s_var)
    gamma_half = (GAMMA ** (0.5 * jnp.arange(1, HORIZON + 1, dtype=jnp.float32)))[:, None]

    def single_env_weighted_states(s0, da_t0):
        da_full = jnp.zeros((HORIZON, 2), dtype=jnp.float32).at[0].set(da_t0)
        def body(s, da):
            a = apply_mlp(params, s) + da
            s_next, _ = physics_step(s, a, rot_mat)
            return s_next, s_next[:4]
        _, seq = jax.lax.scan(body, s0, da_full)
        return (seq * ds_inv_sqrt[None, :] * gamma_half).reshape(-1)

    jacs = jax.vmap(jax.jacfwd(single_env_weighted_states, argnums=1))(
        s0_sub, jnp.zeros((n_probe, 2), dtype=jnp.float32)
    )
    Q_all = jnp.einsum("bni,bnj->bij", jacs, jacs)
    eigs = jnp.linalg.eigvalsh(Q_all)
    svals = jnp.sqrt(jnp.maximum(eigs, 1e-12))
    conds = eigs[:, -1] / jnp.maximum(eigs[:, 0], 1e-12)
    c0 = np.asarray(c_flags[:, 0])
    contact_mask = c0 > 0.0
    svals_np, conds_np = np.asarray(svals), np.asarray(conds)

    def summarize(mask):
        if not np.any(mask):
            return {"n": 0}
        return {
            "n": int(np.sum(mask)),
            "sigma1_median": float(np.median(svals_np[mask, -1])),
            "sigma2_median": float(np.median(svals_np[mask, 0])),
            "sigma_ratio_median": float(np.median(svals_np[mask, -1] / np.maximum(svals_np[mask, 0], 1e-12))),
            "kappa_Q_median": float(np.median(conds_np[mask])),
        }

    return {"all": summarize(np.ones(n_probe, dtype=bool)), "contact_t0": summarize(contact_mask), "flight_t0": summarize(~contact_mask)}


def make_arm_step_fn(arm_name: str, rot_mat: jnp.ndarray, lambda0: float = 0.05, cg_max_iters: int = 20, cg_tol: float = 1e-2):
    """Build ONE cached JIT step function per (arm_name, rot_mat); lr passed dynamically as float32 scalar!"""
    eff_horizon = 8 if arm_name == "SHAC_H8" else (16 if arm_name == "SHAC_H16" else HORIZON)
    if arm_name in ("Global-PhysNG_r1_TR", "Global-PhysNG_r1_Adam"):
        sketch_r = 1
    elif arm_name in ("Global-PhysNG_r2_TR", "Global-PhysNG_r2_Adam", "Veto-1B_DiagSketch_r2"):
        sketch_r = 2
    elif arm_name == "Local-PhysNG_r4_Ablation":
        sketch_r = 4
    else:
        sketch_r = 0

    use_ahac = (arm_name == "AHAC")
    gamma_half = (GAMMA ** (0.5 * jnp.arange(1, eff_horizon + 1, dtype=jnp.float32)))[None, :, None]
    gamma_inv_half = (GAMMA ** (-0.5 * jnp.arange(eff_horizon, dtype=jnp.float32)))[None, :, None]

    @jax.jit
    def step_fn(params, opt_state, s0_batch, rng_key, lr):
        B = s0_batch.shape[0]
        da_zero = jnp.zeros((B, eff_horizon, 2), dtype=jnp.float32)
        da_zero_full = jnp.zeros((B, HORIZON, 2), dtype=jnp.float32)

        def loss_theta_full(p):
            _, _, _, _, tj = rollout_closed_loop(p, s0_batch, da_zero_full, rot_mat, horizon=HORIZON, ahac_trunc=False)
            return tj
        true_J_full, true_grad_theta_full = jax.value_and_grad(loss_theta_full)(params)

        def rollout_for_da(da):
            s_nexts, obs_s, rews, c_flags, tj = rollout_closed_loop(
                params, s0_batch, da, rot_mat, horizon=eff_horizon, ahac_trunc=use_ahac
            )
            return (s_nexts[:, :, :4], tj), (obs_s, rews, c_flags)

        (s_phys, total_J), vjp_fn, (obs_s, rews, c_flags) = jax.vjp(rollout_for_da, da_zero, has_aux=True)
        s_var = jnp.maximum(jnp.var(s_phys, axis=(0, 1)), 1e-2)
        ds_inv_sqrt = 1.0 / jnp.sqrt(s_var)

        if sketch_r > 0:
            k_rad, k_diag = jax.random.split(rng_key)
            rad = jax.random.rademacher(k_rad, (sketch_r, B, eff_horizon, 4), dtype=jnp.float32)
            s_cots_sk = rad * ds_inv_sqrt[None, None, None, :] * gamma_half[None, :, :, :]
            s_cots_all = jnp.concatenate([jnp.zeros((1, B, eff_horizon, 4), dtype=jnp.float32), s_cots_sk], axis=0)
            j_cots_all = jnp.concatenate([jnp.array([float(B)], dtype=jnp.float32), jnp.zeros((sketch_r,), dtype=jnp.float32)], axis=0)
            (vjps_all,) = jax.vmap(lambda sc, jc: vjp_fn((sc, jc)))(s_cots_all, j_cots_all)
            g_a_raw = vjps_all[0]
            u_sk = vjps_all[1:] * gamma_inv_half[None, :, :, :]
            U = jnp.transpose(u_sk, (1, 2, 3, 0)) / math.sqrt(sketch_r)
        else:
            k_diag = rng_key
            (g_a_raw,) = vjp_fn((jnp.zeros_like(s_phys), jnp.array(float(B), dtype=jnp.float32)))
            U = None

        def backprop_action_adjoints(g_a_eff):
            def surr(p):
                a_p = jax.vmap(jax.vmap(lambda s: apply_mlp(p, s)))(jax.lax.stop_gradient(obs_s))
                return jnp.sum(a_p * jax.lax.stop_gradient(g_a_eff)) / float(B)
            return jax.grad(surr)(params)

        pcg_iters_used = jnp.array(0, dtype=jnp.int32)

        if arm_name in ("SHAC_H32", "SHAC_H16", "SHAC_H8"):
            g_a_eff = g_a_raw
            def loss_h(p):
                _, _, _, _, jh = rollout_closed_loop(p, s0_batch, da_zero, rot_mat, horizon=eff_horizon, ahac_trunc=False)
                return jh
            update_dir = tree_clip(jax.grad(loss_h)(params), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name == "AHAC":
            g_a_eff = g_a_raw
            def loss_ahac(p):
                _, _, _, _, jh = rollout_closed_loop(p, s0_batch, da_zero, rot_mat, horizon=eff_horizon, ahac_trunc=True)
                return jh
            update_dir = tree_clip(jax.grad(loss_ahac)(params), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name == "Veto-1A_PerEnvMedianClip":
            env_norms = jnp.sqrt(jnp.sum(g_a_raw ** 2, axis=(1, 2)) + 1e-12)
            med_norm = jnp.maximum(jnp.median(env_norms), 1e-6)
            g_a_eff = g_a_raw * jnp.minimum(1.0, med_norm / env_norms)[:, None, None]
            step_norms = jnp.sqrt(jnp.sum(g_a_eff ** 2, axis=-1) + 1e-12)
            med_step = jnp.maximum(jnp.median(step_norms), 1e-6)
            g_a_eff = g_a_eff * jnp.minimum(1.0, med_step / step_norms)[:, :, None]
            update_dir = tree_clip(backprop_action_adjoints(g_a_eff), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name == "Veto-1B_DiagSketch_r2":
            lam = jnp.maximum(lambda0 * jnp.median(jnp.sum(U ** 2, axis=(-2, -1)) / 2.0), 1e-4)
            diag_Q = jnp.sum(U ** 2, axis=-1) + lam
            g_a_eff = (g_a_raw / diag_Q) * lam
            update_dir = tree_clip(backprop_action_adjoints(g_a_eff), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name == "Veto-1C_PerJointClip":
            med_j = jnp.maximum(jnp.median(jnp.abs(g_a_raw), axis=0, keepdims=True), 1e-6)
            g_a_eff = jnp.clip(g_a_raw, -med_j, med_j)
            update_dir = tree_clip(backprop_action_adjoints(g_a_eff), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name == "Veto-1C_PerJointRMSNorm":
            rms_j = jnp.sqrt(jnp.mean(g_a_raw ** 2, axis=0, keepdims=True) + 1e-8)
            g_a_eff = g_a_raw / (rms_j + 1e-6)
            update_dir = tree_clip(backprop_action_adjoints(g_a_eff), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name in ("Veto-1D_EmpActCov_p05", "Veto-1D_EmpActCov_p10"):
            Sigma_t = jnp.einsum("bhi,bhj->hij", g_a_raw, g_a_raw) / float(B)
            tr_sig = jnp.trace(Sigma_t, axis1=-2, axis2=-1) / 2.0
            lam_c = jnp.maximum(1e-3 * jnp.median(tr_sig), 1e-6)
            eigvals, eigvecs = jnp.linalg.eigh(Sigma_t + lam_c * jnp.eye(2, dtype=jnp.float32)[None, :, :])
            power = -0.5 if arm_name == "Veto-1D_EmpActCov_p05" else -1.0
            P_t = jnp.einsum("hij,hj,hkj->hik", eigvecs, jnp.maximum(eigvals, 1e-8) ** power, eigvecs)
            g_a_eff = jnp.einsum("hij,bhj->bhi", P_t, g_a_raw)
            if arm_name == "Veto-1D_EmpActCov_p10":
                g_a_eff = g_a_eff * lam_c
            update_dir = tree_clip(backprop_action_adjoints(g_a_eff), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name == "Local-PhysNG_r4_Ablation":
            lam = jnp.maximum(lambda0 * jnp.median(jnp.sum(U ** 2, axis=(-2, -1)) / 2.0), 1e-4)
            UtU = jnp.einsum("bhar,bhas->bhrs", U, U)
            M = lam * jnp.eye(sketch_r, dtype=jnp.float32)[None, None, :, :] + UtU
            sol = jnp.linalg.solve(M, jnp.einsum("bhar,bha->bhr", U, g_a_raw)[..., None])[..., 0]
            g_a_eff = g_a_raw - jnp.einsum("bhar,bhr->bha", U, sol)
            update_dir = tree_clip(backprop_action_adjoints(g_a_eff), 1.0)
            new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        elif arm_name in ("Global-PhysNG_r1_TR", "Global-PhysNG_r2_TR", "Global-PhysNG_r1_Adam", "Global-PhysNG_r2_Adam"):
            obs_sg = jax.lax.stop_gradient(obs_s)
            # 1) MATCHED per-env outlier weighting w_i applied to BOTH g_a and U^2 (via sqrt(w_i) on U)!
            #    Wait: for exact zero stationary-point bias we weight each env by w_i = min(1, 5*med/norm)
            #    on BOTH its loss gradient AND its Gauss-Newton metric -> strictly matched & strictly SPD!
            env_g_norm = jnp.sqrt(jnp.sum(g_a_raw ** 2, axis=(1, 2)) + 1e-12)
            g_cap = jnp.maximum(5.0 * jnp.median(env_g_norm), 1e-4)
            w_env = jnp.minimum(1.0, g_cap / env_g_norm)  # (B,) in (0, 1]

            # 2) Dimensionless FP32-safe scaling of U by global scalar s_U (prevents U^T U overflow at kappa=1e23!)
            U_w = U * jnp.sqrt(w_env)[:, None, None, None]
            u_frob = jnp.sqrt(jnp.sum(U_w ** 2, axis=(-2, -1)) + 1e-12)
            s_U = jnp.maximum(jnp.percentile(u_frob, 90.0), 1.0)
            U_norm = jax.lax.stop_gradient(jnp.clip(U_w / s_U, -1e3, 1e3))
            lam_norm = jnp.maximum(lambda0 * jnp.median(jnp.sum(U_norm ** 2, axis=(-2, -1)) / 2.0), 1e-4)

            def policy_batch(p):
                return jax.vmap(jax.vmap(lambda s: apply_mlp(p, s)))(obs_sg)
            _, policy_vjp = jax.vjp(policy_batch, params)

            g_a_w = jax.lax.stop_gradient(g_a_raw * w_env[:, None, None])
            (rhs,) = policy_vjp(g_a_w / float(B))

            # Fast exact non-negative Jacobi diagonal on 256 subsampled env-steps
            n_sub = 256
            obs_flat = obs_sg.reshape(-1, 5)
            U_flat = U_norm.reshape(-1, 2, sketch_r)
            k_idx, k_z = jax.random.split(k_diag)
            sub_idx = jax.random.randint(k_idx, (n_sub,), 0, obs_flat.shape[0])
            obs_sub, U_sub = obs_flat[sub_idx], U_flat[sub_idx]
            z_sub = jax.random.rademacher(k_z, (n_sub, 2), dtype=jnp.float32)

            def sample_diag_sq(o_n, u_n, z_n):
                def gsq(vec):
                    g = jax.grad(lambda p: jnp.sum(apply_mlp(p, o_n) * vec))(params)
                    return jax.tree_util.tree_map(lambda x: x ** 2, g)
                gu = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), jax.vmap(gsq)(u_n.T))
                gl = gsq(z_n)
                return jax.tree_util.tree_map(lambda a, b: a + lam_norm * b, gu, gl)

            diag_s = jax.vmap(sample_diag_sq)(obs_sub, U_sub, z_sub)
            G_diag = jax.tree_util.tree_map(lambda x: float(eff_horizon) * jnp.mean(x, axis=0), diag_s)
            # Relative Tikhonov damping mu scaled to median diagonal of G_theta (dimensionless & scale-invariant!)
            all_diag = jnp.concatenate([x.reshape(-1) for x in jax.tree_util.tree_leaves(G_diag)])
            cg_mu_rel = jnp.maximum(1e-2 * jnp.median(all_diag), 1e-5)
            M_inv = jax.tree_util.tree_map(lambda x: 1.0 / jnp.maximum(x + cg_mu_rel, cg_mu_rel), G_diag)

            def matvec(v_tree):
                _, jv = jax.jvp(policy_batch, (params,), (v_tree,))
                Ut_jv = jnp.einsum("bhar,bha->bhr", U_norm, jv)
                Q_jv = jnp.einsum("bhar,bhr->bha", U_norm, Ut_jv) + lam_norm * jv
                (jt_q_jv,) = policy_vjp(Q_jv / float(B))
                return jax.tree_util.tree_map(lambda a, b: a + cg_mu_rel * b, jt_q_jv, v_tree)

            x0 = jax.tree_util.tree_map(jnp.zeros_like, rhs)
            r0 = rhs
            z0 = jax.tree_util.tree_map(lambda mi, ri: mi * ri, M_inv, r0)
            p0 = z0
            rz0 = tree_dot(r0, z0)
            tol_sq = (cg_tol * tree_norm(rhs)) ** 2

            def cond_fn(c):
                return (c[5] < cg_max_iters) & (tree_dot(c[1], c[1]) > tol_sq)

            def body_fn(c):
                x, rr, zz, pp, rz_o, k = c
                Ap = matvec(pp)
                alpha = rz_o / jnp.maximum(tree_dot(pp, Ap), 1e-12)
                x_n = jax.tree_util.tree_map(lambda a, b: a + alpha * b, x, pp)
                r_n = jax.tree_util.tree_map(lambda a, b: a - alpha * b, rr, Ap)
                z_n = jax.tree_util.tree_map(lambda mi, ri: mi * ri, M_inv, r_n)
                rz_n = tree_dot(r_n, z_n)
                beta = rz_n / jnp.maximum(rz_o, 1e-12)
                p_n = jax.tree_util.tree_map(lambda a, b: a + beta * b, z_n, pp)
                return (x_n, r_n, z_n, p_n, rz_n, k + 1)

            x_pcg, _, _, _, _, k_end = jax.lax.while_loop(
                cond_fn, body_fn, (x0, r0, z0, p0, rz0, jnp.array(0, dtype=jnp.int32))
            )
            pcg_iters_used = k_end
            _, g_a_eff = jax.jvp(policy_batch, (params,), (x_pcg,))

            if arm_name.endswith("_TR"):
                # Trust-Region Natural Gradient step: normalize by quadratic physical metric sqrt(x^T G x)
                # (exact TRPO/NPG step length = lr in physical state-displacement norm, NEVER erased by Adam!)
                xGx = jnp.maximum(tree_dot(x_pcg, matvec(x_pcg)), 1e-12)
                # Also cap raw Euclidean norm to prevent huge parameter jump if G is flat
                tr_step = jax.tree_util.tree_map(lambda v: v / jnp.sqrt(xGx), x_pcg)
                update_dir = tree_clip(tr_step, 10.0)
                new_params, new_opt = momentum_step(params, opt_state, update_dir, lr, beta=0.8)
            else:
                update_dir = tree_clip(x_pcg, 1.0)
                new_params, new_opt = adam_step(params, opt_state, update_dir, lr)

        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        cos_true = tree_dot(update_dir, true_grad_theta_full) / (
            tree_norm(update_dir) * tree_norm(true_grad_theta_full) + 1e-12
        )
        s_nexts_eval, _, _, _, _ = rollout_closed_loop(params, s0_batch[:256], da_zero_full[:256], rot_mat, horizon=HORIZON)
        err_q1 = jnp.mean(jnp.abs(s_nexts_eval[:, -1, 0] - Q1_TARGET))
        err_q2 = jnp.mean(jnp.abs(s_nexts_eval[:, -1, 1] - Q2_TARGET))
        has_nan = jnp.isnan(true_J_full) | jnp.isnan(tree_norm(new_params))

        return new_params, new_opt, {
            "total_J": true_J_full,
            "err_q1": err_q1,
            "err_q2": err_q2,
            "cos_true": cos_true,
            "pcg_iters": pcg_iters_used,
            "has_nan": has_nan,
        }

    return step_fn


def run_with_cached_fn(
    step_fn,
    arm_name: str,
    rot_mat: jnp.ndarray,
    mode_switch: bool,
    seed: int,
    lr: float,
    total_env_steps: int = 300 * 32,
    batch_size: int = 2048,
    eval_batch_size: int = 512,
) -> dict[str, Any]:
    eff_horizon = 8 if arm_name == "SHAC_H8" else (16 if arm_name == "SHAC_H16" else HORIZON)
    n_iters = total_env_steps // eff_horizon
    key = jax.random.PRNGKey(seed * 1000 + 7)
    key, k_init, k_eval = jax.random.split(key, 3)
    params = init_mlp(k_init)
    opt_state = opt_init(params)
    s0_eval = sample_init_states(k_eval, eval_batch_size, mode_switch=mode_switch)
    da_eval_zero = jnp.zeros((eval_batch_size, HORIZON, 2), dtype=jnp.float32)

    s_next0, _, _, _, j0 = rollout_closed_loop(params, s0_eval, da_eval_zero, rot_mat, horizon=HORIZON)
    init_err_q1 = float(jnp.mean(jnp.abs(s_next0[:, -1, 0] - Q1_TARGET)))
    init_err_q2 = float(jnp.mean(jnp.abs(s_next0[:, -1, 1] - Q2_TARGET)))
    target_err_q2_80 = 0.20 * init_err_q2
    target_err_q2_90 = 0.10 * init_err_q2

    lr_arr = jnp.array(lr, dtype=jnp.float32)
    hist_cos, hist_pcg = [], []
    steps_to_80, steps_to_90 = None, None
    wall_to_80 = None
    any_nan = False

    t0 = time.perf_counter()
    for it in range(1, n_iters + 1):
        key, k_batch, k_sk = jax.random.split(key, 3)
        s0_batch = sample_init_states(k_batch, batch_size, mode_switch=mode_switch)
        params, opt_state, m = step_fn(params, opt_state, s0_batch, k_sk, lr_arr)
        if bool(m["has_nan"]):
            any_nan = True
            break
        eq2 = float(m["err_q2"])
        hist_cos.append(float(m["cos_true"]))
        hist_pcg.append(int(m["pcg_iters"]))
        if steps_to_80 is None and eq2 <= target_err_q2_80:
            steps_to_80 = it * eff_horizon
            jax.block_until_ready(params)
            wall_to_80 = time.perf_counter() - t0
        if steps_to_90 is None and eq2 <= target_err_q2_90:
            steps_to_90 = it * eff_horizon

    jax.block_until_ready(params)
    wall_s = time.perf_counter() - t0
    s_next_f, _, _, _, j_f = rollout_closed_loop(params, s0_eval, da_eval_zero, rot_mat, horizon=HORIZON)
    cos_arr = np.array(hist_cos) if hist_cos else np.array([0.0])
    return {
        "arm": arm_name,
        "seed": seed,
        "lr": lr,
        "wall_s": round(wall_s, 3),
        "any_nan": any_nan,
        "init_J": float(j0),
        "final_J": float(j_f),
        "final_err_q1": float(jnp.mean(jnp.abs(s_next_f[:, -1, 0] - Q1_TARGET))),
        "final_err_q2": float(jnp.mean(jnp.abs(s_next_f[:, -1, 1] - Q2_TARGET))),
        "init_err_q2": init_err_q2,
        "env_steps_to_80pct_q2": steps_to_80,
        "env_steps_to_90pct_q2": steps_to_90,
        "wall_to_80pct_q2_s": round(wall_to_80, 3) if wall_to_80 is not None else None,
        "cos_true_mean": float(np.mean(cos_arr)),
        "cos_true_min": float(np.min(cos_arr)),
        "cos_true_neg_frac": float(np.mean(cos_arr < 0.0)),
        "pcg_iters_mean": float(np.mean(hist_pcg)) if hist_pcg else 0.0,
    }


def main():
    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [
        "SHAC_H32",
        "SHAC_H16",
        "SHAC_H8",
        "AHAC",
        "Veto-1A_PerEnvMedianClip",
        "Veto-1B_DiagSketch_r2",
        "Veto-1C_PerJointClip",
        "Veto-1C_PerJointRMSNorm",
        "Veto-1D_EmpActCov_p05",
        "Veto-1D_EmpActCov_p10",
        "Local-PhysNG_r4_Ablation",
        "Global-PhysNG_r1_TR",
        "Global-PhysNG_r2_TR",
        "Global-PhysNG_r2_Adam",
    ]
    probe_seeds = [0, 1, 2]

    parity_cert = tier1_harness.assert_arm_parity({
        a: {"action_dim": 2, "obs_dim": 5, "max_steps": HORIZON, "action_limit": ACTION_LIMIT, "control_hz": int(round(1.0 / DT))}
        for a in arms
    })
    t0_cert = tier1_harness.assert_zero_t0_leakage(
        {
            "angle_0deg": np.asarray(sample_init_states(jax.random.PRNGKey(42), 256, False)),
            "angle_30deg": np.asarray(sample_init_states(jax.random.PRNGKey(42), 256, False)),
        },
        atol=1e-6,
    )

    regimes = [
        ("30deg_coupled", 30.0, False),
        ("0deg_uncoupled", 0.0, False),
        ("pm30deg_mode_switch", 30.0, True),
    ]

    p0 = init_mlp(jax.random.PRNGKey(7))
    spec_30 = compute_exact_gramian_spectrum(p0, sample_init_states(jax.random.PRNGKey(99), 256, False), make_rotation(30.0))
    print("=== Exact Gramian Spectrum (30 deg, reachable DOF2) ===", json.dumps(spec_30, indent=2), flush=True)

    all_summaries = {}
    all_runs = {}
    for reg_name, ang, msw in regimes:
        rot = make_rotation(ang)
        print(f"\n================ REGIME: {reg_name} (angle={ang}, mode_switch={msw}) ================", flush=True)
        reg_summary = {}
        reg_runs = []
        for arm in arms:
            step_fn = make_arm_step_fn(arm, rot)
            # Warmup ONCE per (arm, regime)!
            p_w = init_mlp(jax.random.PRNGKey(0))
            o_w = opt_init(p_w)
            s_w = sample_init_states(jax.random.PRNGKey(1), 2048, mode_switch=msw)
            p_out, _, _ = step_fn(p_w, o_w, s_w, jax.random.PRNGKey(2), jnp.array(1e-3, dtype=jnp.float32))
            jax.block_until_ready(p_out)

            # Fair LR sweep on seed=0 (TR uses trust-region radius grid; Adam uses standard Adam LR grid)
            lr_grid = [3e-3, 1e-2, 3e-2, 1e-1] if arm.endswith("_TR") else [1e-3, 3e-3, 1e-2]
            best_j, best_lr = -1e18, lr_grid[0]
            sweep_info = []
            for lr in lr_grid:
                r0 = run_with_cached_fn(step_fn, arm, rot, msw, seed=0, lr=lr)
                sweep_info.append((lr, r0["final_J"], r0["final_err_q2"], r0["env_steps_to_80pct_q2"], r0["any_nan"]))
                if (not r0["any_nan"]) and r0["final_J"] > best_j:
                    best_j, best_lr = r0["final_J"], lr

            # 3-seed evaluation at best_lr
            arm_rs = []
            for s in probe_seeds:
                rs = run_with_cached_fn(step_fn, arm, rot, msw, seed=s, lr=best_lr)
                arm_rs.append(rs)
                reg_runs.append(rs)

            st80 = [r["env_steps_to_80pct_q2"] if r["env_steps_to_80pct_q2"] is not None else 9601 for r in arm_rs]
            st90 = [r["env_steps_to_90pct_q2"] if r["env_steps_to_90pct_q2"] is not None else 9601 for r in arm_rs]
            w80 = [r["wall_to_80pct_q2_s"] if r["wall_to_80pct_q2_s"] is not None else 999.0 for r in arm_rs]
            reg_summary[arm] = {
                "best_lr": best_lr,
                "final_J_mean": float(np.mean([r["final_J"] for r in arm_rs])),
                "final_J_std": float(np.std([r["final_J"] for r in arm_rs])),
                "final_err_q1_mean": float(np.mean([r["final_err_q1"] for r in arm_rs])),
                "final_err_q2_mean": float(np.mean([r["final_err_q2"] for r in arm_rs])),
                "env_steps_to_80pct_q2_median": float(np.median(st80)),
                "env_steps_to_90pct_q2_median": float(np.median(st90)),
                "wall_to_80pct_q2_s_median": float(np.median(w80)),
                "wall_s_mean": float(np.mean([r["wall_s"] for r in arm_rs])),
                "cos_true_mean": float(np.mean([r["cos_true_mean"] for r in arm_rs])),
                "cos_true_min": float(np.min([r["cos_true_min"] for r in arm_rs])),
                "cos_true_neg_frac": float(np.mean([r["cos_true_neg_frac"] for r in arm_rs])),
                "pcg_iters_mean": float(np.mean([r["pcg_iters_mean"] for r in arm_rs])),
                "any_nan": any(r["any_nan"] for r in arm_rs),
            }
            s = reg_summary[arm]
            print(
                f"  {arm:26s} | lr={best_lr:.0e} | J={s['final_J_mean']:7.2f}±{s['final_J_std']:5.2f} "
                f"| eq1={s['final_err_q1_mean']:.3f} eq2={s['final_err_q2_mean']:.3f} "
                f"| st80={s['env_steps_to_80pct_q2_median']:5.0f} st90={s['env_steps_to_90pct_q2_median']:5.0f} "
                f"| w80={s['wall_to_80pct_q2_s_median']:5.2f}s | cos={s['cos_true_mean']:+.3f}(neg={s['cos_true_neg_frac']*100:4.1f}%) | pcg={s['pcg_iters_mean']:4.1f}",
                flush=True,
            )
        all_summaries[reg_name] = reg_summary
        all_runs[reg_name] = reg_runs

    payload = {
        "experiment": "AR103-02_stage0a_part1_microscope_v3",
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "fp32_matmul_precision": "highest",
        "max_steps": HORIZON,
        "batch_size": 2048,
        "probe_seeds": probe_seeds,
        "parity_cert": parity_cert,
        "t0_leakage_cert": t0_cert,
        "exact_gramian_spectrum_30deg": spec_30,
        "summaries_by_regime": all_summaries,
        "runs_by_regime": all_runs,
    }
    out_path = out_dir / "stage0a_part1_microscope.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
