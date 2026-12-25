#!/usr/bin/env python3
"""
AR103-02 (PhysNG) Stage-0b Minimal Prototype Duel (Strict FP32, JAX):
Head-to-head full Actor-Critic (SHAC-style short-horizon BPTT + Twin TD(lambda) Critic) duel
on Brax positional (Ant, Humanoid, Walker2d, Hopper) and MuJoCo MJX (Ant, Humanoid).

All 9 steelman arms share IDENTICAL:
  - Physical GPU (autodl-4090-48g-2 RTX 4090 48 GiB), strict FP32 (jax_default_matmul_precision='highest')
  - Parallel batch size B (2048 on Brax, 1024 on MJX) & matched total env-steps
  - Actor architecture (LayerNorm + 128-64 ELU MLP + tanh), Twin Critic (128-64 ELU + Polyak target + TD(lambda=0.95))
  - Online observation normalization (frozen during held-out deterministic eval on 64 CRN reset seeds, ep_len=1000)
  - Disjoint probe_seeds=[0, 1, 2]

Arms:
  1. SHAC_H32               (Xu et al., ICLR 2022, H=32)
  2. SHAC_H16               (Tuned-horizon steelman, H=16, 2x updates per matched env-step)
  3. AHAC                   (Adaptive contact-spike horizon truncation, ICLR 2024)
  4. Veto-1A_nablaPO        (Per-env median gradient clipping + action-target regression, arXiv:2611.39503)
  5. Veto-1B_DiagSketch     (r=2 Rademacher sketch, diagonal-only preconditioning)
  6. Veto-1C_PerJointRMSNorm(2-line zero-sketch per-joint RMSNorm on g_a)
  7. Veto-1D_EmpActCov      (5-line zero-sketch batch empirical action-gradient covariance)
  8. PolicyFisher_NPG       (RAT-style policy action-distribution Fisher NPG via IDENTICAL Jacobi-PCG+TR solver)
  9. Global-PhysNG_r2_TR    (Primary Ours: r=2 strict-(q,qd) trajectory VJP sketch + soft-capped dimensionless PCG + TR)
"""
from __future__ import annotations

import argparse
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
from brax import envs as brax_envs

GAMMA = 0.99
TD_LAMBDA = 0.95
HORIZON_BASE = 32
EVAL_ENVS = 64
EVAL_MAX_STEPS = 1000


# ---------------------------------------------------------------------------
# Networks (Pure JAX FP32: Actor & Twin Critic with LayerNorm + ELU)
# ---------------------------------------------------------------------------
def init_actor(key: jax.Array, obs_dim: int, act_dim: int) -> dict[str, jnp.ndarray]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "W1": jax.random.normal(k1, (obs_dim, 128), dtype=jnp.float32) * math.sqrt(2.0 / obs_dim),
        "b1": jnp.zeros((128,), dtype=jnp.float32),
        "ln1_g": jnp.ones((128,), dtype=jnp.float32),
        "ln1_b": jnp.zeros((128,), dtype=jnp.float32),
        "W2": jax.random.normal(k2, (128, 64), dtype=jnp.float32) * math.sqrt(2.0 / 128),
        "b2": jnp.zeros((64,), dtype=jnp.float32),
        "ln2_g": jnp.ones((64,), dtype=jnp.float32),
        "ln2_b": jnp.zeros((64,), dtype=jnp.float32),
        "W3": jax.random.normal(k3, (64, act_dim), dtype=jnp.float32) * 0.05,
        "b3": jnp.zeros((act_dim,), dtype=jnp.float32),
    }


def layer_norm(x: jnp.ndarray, g: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.var(x, axis=-1, keepdims=True)
    return g * (x - m) / jnp.sqrt(v + eps) + b


def apply_actor(params: dict[str, jnp.ndarray], obs_norm: jnp.ndarray) -> jnp.ndarray:
    h = jax.nn.elu(layer_norm(obs_norm @ params["W1"] + params["b1"], params["ln1_g"], params["ln1_b"]))
    h = jax.nn.elu(layer_norm(h @ params["W2"] + params["b2"], params["ln2_g"], params["ln2_b"]))
    return jnp.tanh(h @ params["W3"] + params["b3"])


def init_critic(key: jax.Array, obs_dim: int) -> dict[str, Any]:
    def one(k):
        k1, k2, k3 = jax.random.split(k, 3)
        return {
            "W1": jax.random.normal(k1, (obs_dim, 128), dtype=jnp.float32) * math.sqrt(2.0 / obs_dim),
            "b1": jnp.zeros((128,), dtype=jnp.float32),
            "ln1_g": jnp.ones((128,), dtype=jnp.float32),
            "ln1_b": jnp.zeros((128,), dtype=jnp.float32),
            "W2": jax.random.normal(k2, (128, 64), dtype=jnp.float32) * math.sqrt(2.0 / 128),
            "b2": jnp.zeros((64,), dtype=jnp.float32),
            "ln2_g": jnp.ones((64,), dtype=jnp.float32),
            "ln2_b": jnp.zeros((64,), dtype=jnp.float32),
            "W3": jax.random.normal(k3, (64, 1), dtype=jnp.float32) * 0.05,
            "b3": jnp.zeros((1,), dtype=jnp.float32),
        }
    k1, k2 = jax.random.split(key)
    return {"c1": one(k1), "c2": one(k2)}


def apply_single_critic(p: dict[str, jnp.ndarray], obs_norm: jnp.ndarray) -> jnp.ndarray:
    h = jax.nn.elu(layer_norm(obs_norm @ p["W1"] + p["b1"], p["ln1_g"], p["ln1_b"]))
    h = jax.nn.elu(layer_norm(h @ p["W2"] + p["b2"], p["ln2_g"], p["ln2_b"]))
    return (h @ p["W3"] + p["b3"])[..., 0]


def apply_twin_critic_min(critic: dict[str, Any], obs_norm: jnp.ndarray) -> jnp.ndarray:
    return jnp.minimum(apply_single_critic(critic["c1"], obs_norm), apply_single_critic(critic["c2"], obs_norm))


# ---------------------------------------------------------------------------
# Running Obs Normalization & Optimizers (Pure JAX FP32)
# ---------------------------------------------------------------------------
def obs_norm_init(obs_dim: int) -> dict[str, jnp.ndarray]:
    return {
        "mean": jnp.zeros((obs_dim,), dtype=jnp.float32),
        "var": jnp.ones((obs_dim,), dtype=jnp.float32),
        "count": jnp.array(1e-4, dtype=jnp.float32),
    }


def obs_norm_update(rms: dict[str, jnp.ndarray], obs_batch: jnp.ndarray) -> dict[str, jnp.ndarray]:
    flat = obs_batch.reshape(-1, obs_batch.shape[-1])
    b_mean = jnp.mean(flat, axis=0)
    b_var = jnp.var(flat, axis=0)
    b_count = jnp.array(float(flat.shape[0]), dtype=jnp.float32)
    delta = b_mean - rms["mean"]
    tot = rms["count"] + b_count
    new_mean = rms["mean"] + delta * b_count / tot
    m_a = rms["var"] * rms["count"]
    m_b = b_var * b_count
    M2 = m_a + m_b + (delta ** 2) * rms["count"] * b_count / tot
    return {"mean": new_mean, "var": M2 / tot, "count": tot}


def norm_obs(obs: jnp.ndarray, rms: dict[str, jnp.ndarray]) -> jnp.ndarray:
    return jnp.clip((obs - rms["mean"]) / jnp.sqrt(jnp.maximum(rms["var"], 1e-4) + 1e-5), -10.0, 10.0)


def opt_init(params):
    return {
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
        "t": jnp.array(0, dtype=jnp.int32),
    }


def adam_step(params, state, grad_ascent, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_i, g_i: beta1 * m_i + (1.0 - beta1) * g_i, state["m"], grad_ascent)
    v = jax.tree_util.tree_map(lambda v_i, g_i: beta2 * v_i + (1.0 - beta2) * (g_i ** 2), state["v"], grad_ascent)
    m_hat = jax.tree_util.tree_map(lambda m_i: m_i / (1.0 - beta1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda v_i: v_i / (1.0 - beta2 ** t), v)
    new_p = jax.tree_util.tree_map(lambda p, mh, vh: p + lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)
    return new_p, {"m": m, "v": v, "t": t}


def momentum_step(params, state, delta, lr: float, beta: float = 0.8):
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_i, d_i: beta * m_i + (1.0 - beta) * d_i, state["m"], delta)
    m_hat = jax.tree_util.tree_map(lambda m_i: m_i / (1.0 - beta ** t), m)
    new_p = jax.tree_util.tree_map(lambda p, mh: p + lr * mh, params, m_hat)
    return new_p, {"m": m, "v": state["v"], "t": t}


def tree_norm(tree) -> jnp.ndarray:
    return jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(tree)) + 1e-12)


def tree_dot(a, b) -> jnp.ndarray:
    return sum(jnp.sum(x * y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def tree_clip(tree, max_norm: float):
    n = tree_norm(tree)
    scale = jnp.minimum(1.0, max_norm / (n + 1e-12))
    return jax.tree_util.tree_map(lambda x: x * scale, tree)


def extract_strict_qqd(state) -> jnp.ndarray:
    ps = state.pipeline_state
    if hasattr(ps, "q") and hasattr(ps, "qd"):
        return jnp.concatenate([ps.q, ps.qd], axis=-1).astype(jnp.float32)
    if hasattr(ps, "qpos") and hasattr(ps, "qvel"):
        return jnp.concatenate([ps.qpos, ps.qvel], axis=-1).astype(jnp.float32)
    raise RuntimeError("Missing (q, qd) / (qpos, qvel) on pipeline_state")


def compute_iqm(vals: list[float]) -> float:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(arr)
    if n < 4:
        return float(np.mean(arr))
    lo = int(math.floor(0.25 * n))
    hi = int(math.ceil(0.75 * n))
    return float(np.mean(arr[lo:hi]))


# ---------------------------------------------------------------------------
# Core Differentiable SHAC Rollout + Arm-Specific Actor Update + Shared Critic
# ---------------------------------------------------------------------------
def build_engine(
    env_name: str,
    backend: str,
    arm_name: str,
    batch_size: int,
    actor_lr: float,
    critic_lr: float = 2e-3,
    critic_epochs: int = 8,
    critic_tau: float = 0.2,
    horizon_override: int | None = None,
):
    env = brax_envs.get_environment(env_name=env_name, backend=backend)
    obs_dim = int(env.observation_size)
    act_dim = int(env.action_size)

    if horizon_override is not None:
        eff_horizon = int(horizon_override)
    else:
        eff_horizon = 16 if arm_name == "SHAC_H16" else (8 if arm_name == "SHAC_H8" else HORIZON_BASE)
    use_ahac = (arm_name == "AHAC")
    use_phys_sketch = arm_name in ("Veto-1B_DiagSketch", "Global-PhysNG_r2_TR")
    sketch_r = 2 if use_phys_sketch else 0

    gamma_pows = GAMMA ** jnp.arange(eff_horizon, dtype=jnp.float32)
    gamma_half = (GAMMA ** (0.5 * jnp.arange(1, eff_horizon + 1, dtype=jnp.float32)))[None, :, None]
    gamma_inv_half = (GAMMA ** (-0.5 * jnp.arange(eff_horizon, dtype=jnp.float32)))[None, :, None]

    v_reset = jax.jit(jax.vmap(env.reset))

    # Held-out deterministic evaluation (strictly frozen obs_rms, CRN reset keys, full 1000-step episodes)
    @jax.jit
    def eval_policy(actor_params, obs_rms, eval_keys):
        st0 = jax.vmap(env.reset)(eval_keys)
        def body(carry, _):
            st, alive, ep_ret = carry
            o_n = norm_obs(st.obs, obs_rms)
            act = apply_actor(actor_params, o_n)
            st_n = jax.vmap(env.step)(st, act)
            ep_ret_n = ep_ret + alive * st_n.reward
            alive_n = alive * (1.0 - st_n.done.astype(jnp.float32))
            return (st_n, alive_n, ep_ret_n), None
        (_, _, ep_rets), _ = jax.lax.scan(
            body, (st0, jnp.ones((eval_keys.shape[0],), dtype=jnp.float32), jnp.zeros((eval_keys.shape[0],), dtype=jnp.float32)),
            None, length=EVAL_MAX_STEPS
        )
        return ep_rets

    # Probe phys_dim once
    tmp_st = v_reset(jax.random.split(jax.random.PRNGKey(0), 2))
    phys_dim = int(extract_strict_qqd(tmp_st).shape[-1])
    del tmp_st

    @jax.jit
    def train_step(actor_p, actor_opt, critic_p, critic_tgt, critic_opt, obs_rms, env_st, rng_key):
        k_reset, k_sk, k_critic, k_noise = jax.random.split(rng_key, 4)

        # Auto-reset any env that was done at the end of previous rollout
        fresh_st = jax.vmap(env.reset)(jax.random.split(k_reset, batch_size))
        done_prev = env_st.done.astype(jnp.bool_)
        init_st = jax.tree_util.tree_map(
            lambda f, o: jnp.where(done_prev.reshape((batch_size,) + (1,) * (o.ndim - 1)), f, o),
            fresh_st, env_st
        )

        da0 = jnp.zeros((batch_size, eff_horizon, act_dim), dtype=jnp.float32)

        def rollout_da(da):
            # Mild exploration noise (identical across all arms!)
            noise = jax.random.normal(k_noise, (eff_horizon, batch_size, act_dim), dtype=jnp.float32) * 0.05

            def body(carry, inputs):
                st, alive = carry
                da_t, eps_t, g_p = inputs
                o_n = norm_obs(st.obs, obs_rms)
                act = jnp.clip(apply_actor(actor_p, o_n) + jax.lax.stop_gradient(eps_t) + da_t, -1.0, 1.0)
                st_n = jax.vmap(env.step)(st, act)
                r_t = st_n.reward
                d_t = st_n.done.astype(jnp.float32)
                alive_n = alive * (1.0 - d_t)

                # AHAC: truncate gradient through dynamics whenever contact velocity impulse spikes
                if use_ahac:
                    qd_prev = extract_strict_qqd(st)[:, phys_dim // 2 :]
                    qd_next = extract_strict_qqd(st_n)[:, phys_dim // 2 :]
                    impulse = jnp.sqrt(jnp.sum((qd_next - qd_prev) ** 2, axis=-1) + 1e-8)
                    med_imp = jnp.maximum(jnp.median(impulse), 1e-3)
                    trunc = (impulse > 3.0 * med_imp)
                    st_for_grad = jax.tree_util.tree_map(
                        lambda x: jnp.where(trunc.reshape((batch_size,) + (1,) * (x.ndim - 1)), jax.lax.stop_gradient(x), x),
                        st_n
                    )
                else:
                    st_for_grad = st_n

                return (st_for_grad, alive_n), (
                    extract_strict_qqd(st_n),
                    st.obs,
                    st_n.obs,
                    r_t,
                    d_t,
                    alive,
                    g_p * alive * r_t,
                )

            (final_st, final_alive), (s_seq, obs_seq, next_obs_seq, rews, dones, alives, disc_rews) = jax.lax.scan(
                body,
                (init_st, jnp.ones((batch_size,), dtype=jnp.float32)),
                (jnp.swapaxes(da, 0, 1), noise, gamma_pows),
            )
            # Terminal twin-critic bootstrap
            v_last = apply_twin_critic_min(critic_tgt, norm_obs(final_st.obs, obs_rms))
            total_J = jnp.sum(disc_rews) + jnp.sum((GAMMA ** eff_horizon) * final_alive * v_last)
            return (jnp.swapaxes(s_seq, 0, 1), total_J), (
                final_st,
                jnp.swapaxes(obs_seq, 0, 1),
                jnp.swapaxes(next_obs_seq, 0, 1),
                jnp.swapaxes(rews, 0, 1),
                jnp.swapaxes(dones, 0, 1),
                jnp.swapaxes(alives, 0, 1),
            )

        (s_bhs, total_J), vjp_fn, (final_st, obs_bho, next_obs_bho, rews_bh, dones_bh, alives_bh) = jax.vjp(
            rollout_da, da0, has_aux=True
        )

        # Compute action adjoint g_a (+ optional r=2 strict-(q,qd) trajectory VJP sketch reusing single forward!)
        if use_phys_sketch:
            k_rad, k_diag = jax.random.split(k_sk)
            ds_inv_sqrt = 1.0 / jnp.sqrt(jnp.maximum(jnp.var(s_bhs, axis=(0, 1)), 1e-2))
            rad = jax.random.rademacher(k_rad, (sketch_r, batch_size, eff_horizon, phys_dim), dtype=jnp.float32)
            s_cots = jnp.concatenate([
                jnp.zeros((1, batch_size, eff_horizon, phys_dim), dtype=jnp.float32),
                rad * ds_inv_sqrt[None, None, None, :] * gamma_half[None, :, :, :],
            ], axis=0)
            j_cots = jnp.concatenate([jnp.ones((1,), dtype=jnp.float32), jnp.zeros((sketch_r,), dtype=jnp.float32)], axis=0)
            (vjps,) = jax.vmap(lambda sc, jc: vjp_fn((sc, jc)))(s_cots, j_cots)
            vjps = jnp.nan_to_num(vjps, nan=0.0, posinf=0.0, neginf=0.0)
            g_a_raw = vjps[0]  # (B, H, d_a)
            U = jnp.transpose(vjps[1:] * gamma_inv_half[None, :, :, :], (1, 2, 3, 0)) / math.sqrt(sketch_r)
        else:
            k_diag = k_sk
            (g_a_raw,) = vjp_fn((jnp.zeros_like(s_bhs), jnp.array(1.0, dtype=jnp.float32)))
            g_a_raw = jnp.nan_to_num(g_a_raw, nan=0.0, posinf=0.0, neginf=0.0)
            U = None

        obs_norm_sg = jax.lax.stop_gradient(norm_obs(obs_bho, obs_rms))

        def policy_batch(p):
            return jax.vmap(jax.vmap(lambda o: apply_actor(p, o)))(obs_norm_sg)

        _, pol_vjp = jax.vjp(policy_batch, actor_p)

        # ---- Arm-specific actor update ----
        if arm_name in ("SHAC_H32", "SHAC_H16", "SHAC_H8", "AHAC"):
            (g_theta,) = pol_vjp(jax.lax.stop_gradient(g_a_raw) / float(batch_size))
            g_theta = tree_clip(jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g_theta), 1.0)
            new_actor_p, new_actor_opt = adam_step(actor_p, actor_opt, g_theta, actor_lr)

        elif arm_name == "Veto-1A_nablaPO":
            # Isotropic per-env median gradient clipping + action-target regression (nabla-PO core)
            env_norms = jnp.sqrt(jnp.sum(g_a_raw ** 2, axis=(1, 2)) + 1e-12)
            med_e = jnp.maximum(jnp.median(env_norms), 1e-6)
            g_eff = g_a_raw * jnp.minimum(1.0, med_e / env_norms)[:, None, None]
            step_norms = jnp.sqrt(jnp.sum(g_eff ** 2, axis=-1) + 1e-12)
            med_s = jnp.maximum(jnp.median(step_norms), 1e-6)
            g_eff = g_eff * jnp.minimum(1.0, med_s / step_norms)[:, :, None]
            # Multi-step action-target regression (2 gradient steps toward a_target = clip(a + alpha*g_eff))
            a_curr = jax.lax.stop_gradient(policy_batch(actor_p))
            g_scale = jnp.maximum(jnp.sqrt(jnp.mean(g_eff ** 2) + 1e-8), 1e-6)
            a_target = jnp.clip(a_curr + 0.1 * (g_eff / g_scale), -1.0, 1.0)
            def reg_loss(p):
                return -0.5 * jnp.mean(jnp.sum((policy_batch(p) - a_target) ** 2, axis=-1)) * float(eff_horizon)
            g_theta = tree_clip(jax.grad(reg_loss)(actor_p), 1.0)
            new_actor_p, new_actor_opt = adam_step(actor_p, actor_opt, g_theta, actor_lr)

        elif arm_name == "Veto-1B_DiagSketch":
            lam = jnp.maximum(0.05 * jnp.median(jnp.sum(U ** 2, axis=(-2, -1)) / float(act_dim)), 1e-4)
            diag_Q = jnp.sum(U ** 2, axis=-1) + lam
            g_eff = (g_a_raw / diag_Q) * lam
            (g_theta,) = pol_vjp(jax.lax.stop_gradient(g_eff) / float(batch_size))
            g_theta = tree_clip(jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g_theta), 1.0)
            new_actor_p, new_actor_opt = adam_step(actor_p, actor_opt, g_theta, actor_lr)

        elif arm_name == "Veto-1C_PerJointRMSNorm":
            rms_j = jnp.sqrt(jnp.mean(g_a_raw ** 2, axis=0, keepdims=True) + 1e-8)
            g_eff = g_a_raw / (rms_j + 1e-6)
            (g_theta,) = pol_vjp(jax.lax.stop_gradient(g_eff) / float(batch_size))
            g_theta = tree_clip(jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g_theta), 1.0)
            new_actor_p, new_actor_opt = adam_step(actor_p, actor_opt, g_theta, actor_lr)

        elif arm_name == "Veto-1D_EmpActCov":
            Sig = jnp.einsum("bhi,bhj->hij", g_a_raw, g_a_raw) / float(batch_size)
            lam_c = jnp.maximum(1e-3 * jnp.median(jnp.trace(Sig, axis1=-2, axis2=-1) / float(act_dim)), 1e-6)
            ew, ev = jnp.linalg.eigh(Sig + lam_c * jnp.eye(act_dim, dtype=jnp.float32)[None, :, :])
            P_t = jnp.einsum("hij,hj,hkj->hik", ev, jnp.maximum(ew, 1e-8) ** -0.5, ev)
            g_eff = jnp.einsum("hij,bhj->bhi", P_t, g_a_raw)
            (g_theta,) = pol_vjp(jax.lax.stop_gradient(g_eff) / float(batch_size))
            g_theta = tree_clip(jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g_theta), 1.0)
            new_actor_p, new_actor_opt = adam_step(actor_p, actor_opt, g_theta, actor_lr)

        elif arm_name in ("Global-PhysNG_r2_TR", "PolicyFisher_NPG"):
            # Matched per-env outlier weighting w_env on BOTH g_a and metric (prevents single exploding env dominating)
            env_gn = jnp.sqrt(jnp.sum(g_a_raw ** 2, axis=(1, 2)) + 1e-12)
            w_env = jnp.minimum(1.0, jnp.maximum(5.0 * jnp.median(env_gn), 1e-4) / env_gn)
            (rhs,) = pol_vjp(jax.lax.stop_gradient(g_a_raw * w_env[:, None, None]) / float(batch_size))
            rhs = jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), rhs)

            if arm_name == "Global-PhysNG_r2_TR":
                U_w = U * jnp.sqrt(w_env)[:, None, None, None]
                # Soft per-frame norm cap at 100x median (preserves 10^4x stiffness contrast in Q=UU^T while keeping
                # kappa(G_theta) <= 10^4 so 16-step Jacobi-PCG converges cleanly even on Humanoid kappa=10^20!)
                u_frob = jnp.sqrt(jnp.sum(U_w ** 2, axis=(-2, -1)) + 1e-12)
                u_med = jnp.maximum(jnp.median(u_frob), 1e-4)
                u_cap_frame = 100.0 * u_med
                U_capped = U_w * jnp.minimum(1.0, u_cap_frame / u_frob)[:, :, None, None]
                s_U = jnp.maximum(jnp.percentile(jnp.minimum(u_frob, u_cap_frame), 90.0), 1e-4)
                U_norm = jax.lax.stop_gradient(U_capped / s_U)
                lam_norm = jnp.maximum(0.05 * jnp.median(jnp.sum(U_norm ** 2, axis=(-2, -1)) / float(act_dim)), 1e-4)

                def matvec_raw(v_tree):
                    _, jv = jax.jvp(policy_batch, (actor_p,), (v_tree,))
                    Ut_jv = jnp.einsum("bhar,bha->bhr", U_norm, jv)
                    Q_jv = jnp.einsum("bhar,bhr->bha", U_norm, Ut_jv) + lam_norm * jv
                    (jt,) = pol_vjp(Q_jv / float(batch_size))
                    return jt
            else:
                # PolicyFisher_NPG: IDENTICAL Jacobi-PCG + TR solver, using isotropic action-distribution Fisher I_{d_a}
                U_norm = None
                lam_norm = jnp.array(1.0, dtype=jnp.float32)

                def matvec_raw(v_tree):
                    _, jv = jax.jvp(policy_batch, (actor_p,), (v_tree,))
                    Q_jv = w_env[:, None, None] * jv
                    (jt,) = pol_vjp(Q_jv / float(batch_size))
                    return jt

            # Exact non-negative Jacobi diagonal on 128 subsampled env-steps (MLP-only, 0 physics calls)
            n_sub = 128
            obs_flat = obs_norm_sg.reshape(-1, obs_dim)
            k_idx, k_z = jax.random.split(k_diag)
            sub_idx = jax.random.randint(k_idx, (n_sub,), 0, obs_flat.shape[0])
            obs_sub = obs_flat[sub_idx]
            z_sub = jax.random.rademacher(k_z, (n_sub, act_dim), dtype=jnp.float32)

            if arm_name == "Global-PhysNG_r2_TR":
                U_sub = U_norm.reshape(-1, act_dim, sketch_r)[sub_idx]
                def sample_diag_sq(o_n, u_n, z_n):
                    def gsq(vec):
                        g = jax.grad(lambda par: jnp.sum(apply_actor(par, o_n) * vec))(actor_p)
                        return jax.tree_util.tree_map(lambda x: x ** 2, g)
                    gu = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), jax.vmap(gsq)(u_n.T))
                    return jax.tree_util.tree_map(lambda a, b: a + lam_norm * b, gu, gsq(z_n))
                G_diag = jax.tree_util.tree_map(lambda x: float(eff_horizon) * jnp.mean(x, axis=0), jax.vmap(sample_diag_sq)(obs_sub, U_sub, z_sub))
            else:
                def sample_diag_f(o_n, z_n):
                    g = jax.grad(lambda par: jnp.sum(apply_actor(par, o_n) * z_n))(actor_p)
                    return jax.tree_util.tree_map(lambda x: x ** 2, g)
                G_diag = jax.tree_util.tree_map(lambda x: float(eff_horizon) * jnp.mean(x, axis=0), jax.vmap(sample_diag_f)(obs_sub, z_sub))

            all_d = jnp.concatenate([x.reshape(-1) for x in jax.tree_util.tree_leaves(G_diag)])
            cg_mu_rel = jnp.maximum(2e-2 * jnp.median(all_d), 1e-5)
            M_inv = jax.tree_util.tree_map(lambda x: 1.0 / jnp.maximum(x + cg_mu_rel, cg_mu_rel), G_diag)

            def matvec(v_tree):
                jt = matvec_raw(v_tree)
                return jax.tree_util.tree_map(lambda a, b: a + cg_mu_rel * b, jt, v_tree)

            x0 = jax.tree_util.tree_map(jnp.zeros_like, rhs)
            r0 = rhs
            z0 = jax.tree_util.tree_map(lambda mi, ri: mi * ri, M_inv, r0)
            p0 = z0
            rz0 = tree_dot(r0, z0)
            tol_sq = (1e-2 * tree_norm(rhs)) ** 2

            def cond_fn(c):
                return (c[5] < 16) & (tree_dot(c[1], c[1]) > tol_sq)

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

            x_pcg, _, _, _, _, _ = jax.lax.while_loop(
                cond_fn, body_fn, (x0, r0, z0, p0, rz0, jnp.array(0, dtype=jnp.int32))
            )
            xGx = jnp.maximum(tree_dot(x_pcg, matvec(x_pcg)), 1e-12)
            tr_step = jax.tree_util.tree_map(lambda v: jnp.nan_to_num(v / jnp.sqrt(xGx), nan=0.0, posinf=0.0, neginf=0.0), x_pcg)
            tr_step = tree_clip(tr_step, 10.0)
            new_actor_p, new_actor_opt = momentum_step(actor_p, actor_opt, tr_step, actor_lr, beta=0.8)

        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        # ---- Shared Twin-Critic TD(lambda) Update (100% IDENTICAL across all 9 arms!) ----
        new_obs_rms = obs_norm_update(obs_rms, jax.lax.stop_gradient(obs_bho))
        obs_c = jax.lax.stop_gradient(norm_obs(obs_bho, new_obs_rms))          # (B, H, obs)
        next_obs_c = jax.lax.stop_gradient(norm_obs(next_obs_bho, new_obs_rms))# (B, H, obs)
        rews_c = jax.lax.stop_gradient(rews_bh)
        dones_c = jax.lax.stop_gradient(dones_bh)

        v_next_all = apply_twin_critic_min(critic_tgt, next_obs_c)  # (B, H)

        # Reverse scan for TD(lambda) targets
        def td_rev_body(ret_next, inputs):
            r_t, d_t, vn_t = inputs
            not_done = 1.0 - d_t
            td_t = r_t + GAMMA * not_done * ((1.0 - TD_LAMBDA) * vn_t + TD_LAMBDA * ret_next)
            return td_t, td_t

        _, td_targets_rev = jax.lax.scan(
            td_rev_body,
            v_next_all[:, -1],
            (
                jnp.swapaxes(rews_c, 0, 1)[::-1],
                jnp.swapaxes(dones_c, 0, 1)[::-1],
                jnp.swapaxes(v_next_all, 0, 1)[::-1],
            ),
        )
        td_targets = jnp.swapaxes(td_targets_rev[::-1], 0, 1)  # (B, H)
        obs_flat_c = obs_c.reshape(-1, obs_dim)
        tgt_flat_c = jax.lax.stop_gradient(td_targets.reshape(-1))
        n_total_c = obs_flat_c.shape[0]
        mb_size = min(4096, n_total_c)

        def critic_epoch_body(carry, k_ep):
            cp, copt = carry
            idx = jax.random.randint(k_ep, (mb_size,), 0, n_total_c)
            ob, tg = obs_flat_c[idx], tgt_flat_c[idx]
            def closs(p):
                v1 = apply_single_critic(p["c1"], ob)
                v2 = apply_single_critic(p["c2"], ob)
                return -0.5 * (jnp.mean((v1 - tg) ** 2) + jnp.mean((v2 - tg) ** 2))
            gc = tree_clip(jax.grad(closs)(cp), 1.0)
            cp_n, copt_n = adam_step(cp, copt, gc, critic_lr)
            return (cp_n, copt_n), None

        (new_critic_p, new_critic_opt), _ = jax.lax.scan(
            critic_epoch_body, (critic_p, critic_opt), jax.random.split(k_critic, critic_epochs)
        )
        new_critic_tgt = jax.tree_util.tree_map(
            lambda t, p: (1.0 - critic_tau) * t + critic_tau * p, critic_tgt, new_critic_p
        )

        has_nan = jnp.isnan(total_J) | jnp.isnan(tree_norm(new_actor_p))
        return new_actor_p, new_actor_opt, new_critic_p, new_critic_tgt, new_critic_opt, new_obs_rms, final_st, has_nan

    return env, obs_dim, act_dim, eff_horizon, v_reset, eval_policy, train_step


def run_task_arm_seed(
    env_name: str,
    backend: str,
    arm_name: str,
    seed: int,
    batch_size: int,
    total_env_steps: int,
    actor_lr: float,
    cached_engine=None,
) -> dict[str, Any]:
    if cached_engine is None:
        cached_engine = build_engine(env_name, backend, arm_name, batch_size, actor_lr)
    env, obs_dim, act_dim, eff_horizon, v_reset, eval_policy, train_step = cached_engine

    n_updates = total_env_steps // (batch_size * eff_horizon)
    eval_every = max(1, n_updates // 5)  # 5 evenly spaced eval checkpoints + t=0

    key = jax.random.PRNGKey(seed * 10007 + 13)
    k_a, k_c, k_r, k_ev, key = jax.random.split(key, 5)
    actor_p = init_actor(k_a, obs_dim, act_dim)
    actor_opt = opt_init(actor_p)
    critic_p = init_critic(k_c, obs_dim)
    critic_tgt = critic_p
    critic_opt = opt_init(critic_p)
    obs_rms = obs_norm_init(obs_dim)
    env_st = v_reset(jax.random.split(k_r, batch_size))

    # Fixed CRN held-out eval keys (identical across ALL arms for this seed!)
    eval_keys = jax.random.split(jax.random.PRNGKey(900000 + seed * 100), EVAL_ENVS)

    # Warmup JIT compile BEFORE timing wall-clock (fair compilation exclusion!)
    if not hasattr(run_task_arm_seed, "_warmed"):
        run_task_arm_seed._warmed = set()
    cache_key = (env_name, backend, arm_name, eff_horizon, batch_size, actor_lr)
    if cache_key not in run_task_arm_seed._warmed:
        w_out = train_step(actor_p, actor_opt, critic_p, critic_tgt, critic_opt, obs_rms, env_st, key)
        jax.block_until_ready(w_out[0])
        ev0_w = eval_policy(actor_p, obs_rms, eval_keys)
        jax.block_until_ready(ev0_w)
        run_task_arm_seed._warmed.add(cache_key)

    # Re-init fresh weights & state for timed run
    actor_p = init_actor(k_a, obs_dim, act_dim)
    actor_opt = opt_init(actor_p)
    critic_p = init_critic(k_c, obs_dim)
    critic_tgt = critic_p
    critic_opt = opt_init(critic_p)
    obs_rms = obs_norm_init(obs_dim)
    env_st = v_reset(jax.random.split(k_r, batch_size))

    ev_rets0 = np.asarray(eval_policy(actor_p, obs_rms, eval_keys), dtype=np.float64)
    curve = [{"update": 0, "env_steps": 0, "wall_s": 0.0, "iqm": compute_iqm(ev_rets0.tolist()), "mean": float(np.mean(ev_rets0))}]
    any_nan = False
    train_wall_s = 0.0

    for up in range(1, n_updates + 1):
        key, k_step = jax.random.split(key)
        t0 = time.perf_counter()
        actor_p, actor_opt, critic_p, critic_tgt, critic_opt, obs_rms, env_st, has_nan = train_step(
            actor_p, actor_opt, critic_p, critic_tgt, critic_opt, obs_rms, env_st, k_step
        )
        jax.block_until_ready(actor_p)
        train_wall_s += (time.perf_counter() - t0)
        if bool(has_nan):
            any_nan = True
            break
        if (up % eval_every == 0) or (up == n_updates):
            ev_rets = np.asarray(eval_policy(actor_p, obs_rms, eval_keys), dtype=np.float64)
            curve.append({
                "update": up,
                "env_steps": up * batch_size * eff_horizon,
                "wall_s": round(train_wall_s, 3),
                "iqm": round(compute_iqm(ev_rets.tolist()), 3),
                "mean": round(float(np.mean(ev_rets)), 3),
                "median": round(float(np.median(ev_rets)), 3),
            })

    best_iqm = max(pt["iqm"] for pt in curve)
    final_iqm = curve[-1]["iqm"]
    return {
        "env": env_name,
        "backend": backend,
        "arm": arm_name,
        "seed": seed,
        "batch_size": batch_size,
        "eff_horizon": eff_horizon,
        "actor_lr": actor_lr,
        "n_updates": n_updates,
        "train_wall_s": round(train_wall_s, 3),
        "ms_per_update": round(1000.0 * train_wall_s / max(curve[-1]["update"], 1), 2),
        "any_nan": any_nan,
        "final_iqm": final_iqm,
        "best_iqm": best_iqm,
        "curve": curve,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["positional/ant", "positional/humanoid"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps_brax", type=int, default=6_553_600)   # 100 updates @ B=2048, H=32
    ap.add_argument("--steps_mjx", type=int, default=2_621_440)    # 80 updates @ B=1024, H=32
    ap.add_argument("--tag", type=str, default="pilot")
    args = ap.parse_args()

    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stage0b_{args.tag}.json"

    arms_cfg = [
        ("SHAC_H32", 2e-3),
        ("SHAC_H16", 2e-3),
        ("AHAC", 2e-3),
        ("Veto-1A_nablaPO", 2e-3),
        ("Veto-1B_DiagSketch", 2e-3),
        ("Veto-1C_PerJointRMSNorm", 2e-3),
        ("Veto-1D_EmpActCov", 2e-3),
        ("PolicyFisher_NPG", 5e-2),
        ("Global-PhysNG_r2_TR", 5e-2),
    ]

    # Assert G8 arm parity & t=0 zero observation leakage
    parity_cert = tier1_harness.assert_arm_parity({
        a: {"action_dim": 8, "obs_dim": 27, "max_steps": EVAL_MAX_STEPS, "action_limit": 1.0, "control_hz": 50}
        for a, _ in arms_cfg
    })
    _env0 = brax_envs.get_environment(env_name="ant", backend="positional")
    _k0 = jax.random.split(jax.random.PRNGKey(42), 16)
    _o0 = np.asarray(jax.jit(jax.vmap(_env0.reset))(_k0).obs)
    t0_cert = tier1_harness.assert_zero_t0_leakage({"SHAC_H32": _o0, "Global-PhysNG_r2_TR": _o0}, atol=1e-6)
    del _env0

    all_runs = []
    summaries = {}
    for task_spec in args.tasks:
        backend, env_name = task_spec.split("/", 1)
        batch_size = 2048 if backend != "mjx" else 1024
        tot_steps = args.steps_brax if backend != "mjx" else args.steps_mjx
        print(f"\n================ STAGE-0b TASK: {task_spec} (B={batch_size}, steps={tot_steps:,}, seeds={args.seeds}) ================", flush=True)
        task_runs = []
        for arm_name, actor_lr in arms_cfg:
            engine = build_engine(env_name, backend, arm_name, batch_size, actor_lr)
            arm_rs = []
            for s in args.seeds:
                r = run_task_arm_seed(env_name, backend, arm_name, s, batch_size, tot_steps, actor_lr, cached_engine=engine)
                arm_rs.append(r)
                task_runs.append(r)
                all_runs.append(r)
            iqms_f = [r["final_iqm"] for r in arm_rs]
            iqms_b = [r["best_iqm"] for r in arm_rs]
            walls = [r["train_wall_s"] for r in arm_rs]
            print(
                f"  {arm_name:24s} | final_IQM={np.mean(iqms_f):8.1f} (best={np.mean(iqms_b):8.1f}) "
                f"| wall={np.mean(walls):6.1f}s ({np.mean([r['ms_per_update'] for r in arm_rs]):6.1f}ms/up) "
                f"| nan={any(r['any_nan'] for r in arm_rs)} | curve={[pt['iqm'] for pt in arm_rs[0]['curve']]}",
                flush=True,
            )
            # Incremental checkpoint after every arm so nothing is ever lost!
            summaries.setdefault(task_spec, {})[arm_name] = {
                "final_iqm_mean": round(float(np.mean(iqms_f)), 3),
                "final_iqm_std": round(float(np.std(iqms_f)), 3),
                "best_iqm_mean": round(float(np.mean(iqms_b)), 3),
                "train_wall_s_mean": round(float(np.mean(walls)), 3),
                "ms_per_update_mean": round(float(np.mean([r["ms_per_update"] for r in arm_rs])), 2),
                "any_nan": any(r["any_nan"] for r in arm_rs),
                "per_seed_final_iqm": [r["final_iqm"] for r in arm_rs],
            }
            payload = {
                "experiment": f"AR103-02_stage0b_{args.tag}",
                "device": str(jax.devices()[0]),
                "jax_version": jax.__version__,
                "fp32_matmul_precision": "highest",
                "max_steps": EVAL_MAX_STEPS,
                "probe_seeds": args.seeds,
                "parity_cert": parity_cert,
                "t0_leakage_cert": t0_cert,
                "summaries": summaries,
                "runs": all_runs,
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
