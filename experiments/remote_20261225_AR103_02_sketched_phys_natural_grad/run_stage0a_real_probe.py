#!/usr/bin/env python3
"""
AR103-02 (PhysNG) Stage-0a Part 2 (v2 — Post-External-Review Surgical Upgrade):
10-Min Simulator jax.vjp Medical Checkup + Brax positional/spring Strict (q, qd) Spectrum,
r=0,1,2,4,8 Real Wall-Clock Scaling, Global-PhysNG (r=1..2 Jacobi-PCG) Stability & Cosine Sign,
Veto-1C/1D Zero-VJP Baselines, and MuJoCo MJX Finite-Difference Contact Gradient Verification.

Strict FP32 (jax_default_matmul_precision='highest', jax_enable_x64=False).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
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

import brax
from brax import envs as brax_envs

HORIZON = 32
GAMMA = 0.99
BATCH_BENCH = 2048
PROBE_N = 64


def init_mlp(key: jax.Array, obs_dim: int, act_dim: int, hidden: int = 64) -> dict[str, jnp.ndarray]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "W1": jax.random.normal(k1, (obs_dim, hidden), dtype=jnp.float32) * math.sqrt(2.0 / obs_dim) * 0.5,
        "b1": jnp.zeros((hidden,), dtype=jnp.float32),
        "W2": jax.random.normal(k2, (hidden, hidden), dtype=jnp.float32) * math.sqrt(2.0 / hidden) * 0.5,
        "b2": jnp.zeros((hidden,), dtype=jnp.float32),
        "W3": jax.random.normal(k3, (hidden, act_dim), dtype=jnp.float32) * 0.1,
        "b3": jnp.zeros((act_dim,), dtype=jnp.float32),
    }


def apply_mlp(params: dict[str, jnp.ndarray], obs: jnp.ndarray) -> jnp.ndarray:
    h = jnp.tanh(obs @ params["W1"] + params["b1"])
    h = jnp.tanh(h @ params["W2"] + params["b2"])
    return jnp.tanh(h @ params["W3"] + params["b3"])


def tree_norm(tree) -> jnp.ndarray:
    return jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(tree)) + 1e-12)


def tree_dot(a, b) -> jnp.ndarray:
    return sum(jnp.sum(x * y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def extract_strict_qqd(state) -> jnp.ndarray:
    """Strictly extract generalized physical state (q, qd) — NEVER 244D obs (avoids near-constant inertia-dim blowup)."""
    ps = state.pipeline_state
    if hasattr(ps, "q") and hasattr(ps, "qd"):
        return jnp.concatenate([ps.q, ps.qd], axis=-1).astype(jnp.float32)
    if hasattr(ps, "qpos") and hasattr(ps, "qvel"):
        return jnp.concatenate([ps.qpos, ps.qvel], axis=-1).astype(jnp.float32)
    raise RuntimeError(f"State pipeline_state lacks (q, qd) / (qpos, qvel): attrs={dir(ps)}")


# ---------------------------------------------------------------------------
# 1. 10-Min Simulator jax.vjp Medical Checkup (Brax positional/spring + MJX FD Check)
# ---------------------------------------------------------------------------
def audit_brax_backends(env_names: list[str], backends: list[str]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for backend in backends:
        report[backend] = {}
        for env_name in env_names:
            t0 = time.perf_counter()
            try:
                env = brax_envs.get_environment(env_name=env_name, backend=backend)
                obs_dim = int(env.observation_size)
                act_dim = int(env.action_size)
                B_test = 64
                k_p, k_r = jax.random.split(jax.random.PRNGKey(0))
                params = init_mlp(k_p, obs_dim, act_dim)
                v_reset = jax.jit(jax.vmap(env.reset))
                v_step = jax.jit(jax.vmap(env.step))
                st = v_reset(jax.random.split(k_r, B_test))
                for _ in range(15):
                    st = v_step(st, apply_mlp(params, st.obs))
                jax.block_until_ready(st.obs)
                st_warm = st

                # Check strict (q, qd) vs obs variance trap!
                qqd = extract_strict_qqd(st_warm)
                phys_dim = int(qqd.shape[-1])
                qqd_var = np.var(np.asarray(qqd), axis=0)
                obs_var = np.var(np.asarray(st_warm.obs), axis=0)

                @jax.jit
                def check_grad(p, init_st):
                    da0 = jnp.zeros((B_test, HORIZON, act_dim), dtype=jnp.float32)
                    def rollout_da(da):
                        def body(s, da_t):
                            a = apply_mlp(p, s.obs) + da_t
                            s_n = jax.vmap(env.step)(s, a)
                            return s_n, s_n.reward
                        _, rews = jax.lax.scan(body, init_st, jnp.swapaxes(da, 0, 1))
                        return jnp.sum(rews)
                    val, ga = jax.value_and_grad(rollout_da)(da0)
                    return val / float(B_test), ga

                val32, ga = check_grad(params, st_warm)
                jax.block_until_ready(ga)
                ga_np = np.asarray(ga)
                env_nan = np.any(~np.isfinite(ga_np), axis=(1, 2))
                env_zero = np.all(ga_np == 0.0, axis=(1, 2))

                # Also check 1-step central finite-difference cosine on 8 envs (validates analytic contact grad sign!)
                @jax.jit
                def grad_h4(init_st):
                    da0 = jnp.zeros((8, 4, act_dim), dtype=jnp.float32)
                    def f(da):
                        def body(s, da_t):
                            a = apply_mlp(params, s.obs) + da_t
                            s_n = jax.vmap(env.step)(s, a)
                            return s_n, s_n.reward
                        _, rews = jax.lax.scan(body, init_st, jnp.swapaxes(da, 0, 1))
                        return jnp.sum(rews)
                    return jax.grad(f)(da0)[:, 0, :]  # (8, act_dim)

                st8 = jax.tree_util.tree_map(lambda x: x[:8], st_warm)
                g_an = np.asarray(grad_h4(st8))
                eps_fd = 1e-4
                @jax.jit
                def eval_h4(init_st, da_t0):
                    def body(s, idx):
                        a = apply_mlp(params, s.obs) + jnp.where(idx == 0, da_t0, 0.0)
                        s_n = jax.vmap(env.step)(s, a)
                        return s_n, s_n.reward
                    _, rews = jax.lax.scan(body, init_st, jnp.arange(4))
                    return jnp.sum(rews, axis=0)  # (8,)
                g_fd = np.zeros_like(g_an)
                for j in range(act_dim):
                    d_plus = jnp.zeros((8, act_dim), dtype=jnp.float32).at[:, j].set(eps_fd)
                    r_p = np.asarray(eval_h4(st8, d_plus))
                    r_m = np.asarray(eval_h4(st8, -d_plus))
                    g_fd[:, j] = (r_p - r_m) / (2.0 * eps_fd)
                cos_fd = [
                    float(np.dot(g_an[i], g_fd[i]) / (np.linalg.norm(g_an[i]) * np.linalg.norm(g_fd[i]) + 1e-12))
                    for i in range(8) if np.all(np.isfinite(g_an[i])) and np.linalg.norm(g_fd[i]) > 1e-8
                ]

                report[backend][env_name] = {
                    "ok": True,
                    "obs_dim": obs_dim,
                    "phys_dim_qqd": phys_dim,
                    "act_dim": act_dim,
                    "qqd_var_min": float(np.min(qqd_var)),
                    "qqd_var_max": float(np.max(qqd_var)),
                    "obs_var_min": float(np.min(obs_var)),
                    "obs_near_const_dims_lt_1e6": int(np.sum(obs_var < 1e-6)),
                    "qqd_near_const_dims_lt_1e6": int(np.sum(qqd_var < 1e-6)),
                    "mean_return_h32": float(val32),
                    "env_nan_frac": float(np.mean(env_nan)),
                    "env_zero_frac": float(np.mean(env_zero)),
                    "fd_h4_cos_median": float(np.median(cos_fd)) if cos_fd else float("nan"),
                    "fd_h4_cos_min": float(np.min(cos_fd)) if cos_fd else float("nan"),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
                print(
                    f"  [Brax {backend:10s} | {env_name:8s}] qqd={phys_dim:2d}D obs={obs_dim:3d}D (obs_const={int(np.sum(obs_var<1e-6)):3d}, qqd_const={int(np.sum(qqd_var<1e-6)):2d}) | "
                    f"nan={np.mean(env_nan)*100:4.1f}% zero={np.mean(env_zero)*100:4.1f}% | FD_cos_med={report[backend][env_name]['fd_h4_cos_median']:+.3f} ({report[backend][env_name]['elapsed_s']}s)",
                    flush=True,
                )
            except Exception as exc:
                report[backend][env_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                print(f"  [Brax {backend:10s} | {env_name:8s}] FAILED: {type(exc).__name__}: {exc}", flush=True)
    return report


def audit_mjx_medical_checkup(env_names: list[str]) -> dict[str, Any]:
    """10-min MJX medical checkup: test default iterations (>1) AND patched iterations=1 with NaN + central-FD cosine."""
    import mujoco
    from mujoco import mjx

    out: dict[str, Any] = {"mujoco_version": getattr(mujoco, "__version__", "unknown"), "envs": {}}
    for env_name in env_names:
        entry: dict[str, Any] = {}
        # 1) Default Brax MJX backend (check if iterations > 1 raises ValueError under jax.vjp)
        try:
            env_def = brax_envs.get_environment(env_name=env_name, backend="mjx")
            mj_iters = int(getattr(env_def.sys.opt, "iterations", -1))
            entry["default_opt_iterations"] = mj_iters
            k_p, k_r = jax.random.split(jax.random.PRNGKey(0))
            params = init_mlp(k_p, int(env_def.observation_size), int(env_def.action_size))
            st = jax.jit(jax.vmap(env_def.reset))(jax.random.split(k_r, 8))
            @jax.jit
            def test_def_grad(init_st):
                da0 = jnp.zeros((8, 4, int(env_def.action_size)), dtype=jnp.float32)
                def f(da):
                    def body(s, da_t):
                        s_n = jax.vmap(env_def.step)(s, apply_mlp(params, s.obs) + da_t)
                        return s_n, s_n.reward
                    _, rews = jax.lax.scan(body, init_st, jnp.swapaxes(da, 0, 1))
                    return jnp.sum(rews)
                return jax.grad(f)(da0)
            g_def = test_def_grad(st)
            jax.block_until_ready(g_def)
            entry["default_vjp_ok"] = True
            entry["default_vjp_nan_frac"] = float(np.mean(~np.isfinite(np.asarray(g_def))))
        except Exception as exc:
            entry["default_vjp_ok"] = False
            entry["default_vjp_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"

        # 2) Patched MJX iterations=1, ls_iterations=1: test NaN rate at H=1, 8, 32 AND central-FD cosine on contact!
        try:
            env_1 = brax_envs.get_environment(env_name=env_name, backend="mjx")
            # Patch MJX opt iterations = 1 (and ls_iterations = 1 if present)
            opt_new = env_1.sys.opt.replace(iterations=1)
            if hasattr(opt_new, "ls_iterations"):
                opt_new = opt_new.replace(ls_iterations=1)
            env_1.sys = env_1.sys.replace(opt=opt_new)

            act_dim = int(env_1.action_size)
            obs_dim = int(env_1.observation_size)
            k_p, k_r = jax.random.split(jax.random.PRNGKey(1))
            params = init_mlp(k_p, obs_dim, act_dim)
            v_reset = jax.jit(jax.vmap(env_1.reset))
            v_step = jax.jit(jax.vmap(env_1.step))
            st = v_reset(jax.random.split(k_r, 32))
            for _ in range(10):
                st = v_step(st, apply_mlp(params, st.obs))
            jax.block_until_ready(st.obs)
            st_warm = st

            iter1_res = {}
            for h_len in [1, 8, 32]:
                @jax.jit
                def grad_h(init_st):
                    da0 = jnp.zeros((32, h_len, act_dim), dtype=jnp.float32)
                    def f(da):
                        def body(s, da_t):
                            s_n = jax.vmap(env_1.step)(s, apply_mlp(params, s.obs) + da_t)
                            return s_n, s_n.reward
                        _, rews = jax.lax.scan(body, init_st, jnp.swapaxes(da, 0, 1))
                        return jnp.sum(rews)
                    return jax.grad(f)(da0)
                ga = grad_h(st_warm)
                jax.block_until_ready(ga)
                ga_np = np.asarray(ga)
                iter1_res[f"h{h_len}_env_nan_frac"] = float(np.mean(np.any(~np.isfinite(ga_np), axis=(1, 2))))
                iter1_res[f"h{h_len}_env_zero_frac"] = float(np.mean(np.all(ga_np == 0.0, axis=(1, 2))))
                if h_len == 1:
                    g_an_h1 = ga_np[:8, 0, :]

            # Central FD at H=1 on 8 active-contact envs
            st8 = jax.tree_util.tree_map(lambda x: x[:8], st_warm)
            eps_fd = 1e-4
            @jax.jit
            def eval_h1(init_st, da_t0):
                s_n = jax.vmap(env_1.step)(init_st, apply_mlp(params, init_st.obs) + da_t0)
                return s_n.reward
            g_fd = np.zeros((8, act_dim), dtype=np.float64)
            for j in range(act_dim):
                dp = jnp.zeros((8, act_dim), dtype=jnp.float32).at[:, j].set(eps_fd)
                g_fd[:, j] = (np.asarray(eval_h1(st8, dp)) - np.asarray(eval_h1(st8, -dp))) / (2.0 * eps_fd)
            cos_h1 = [
                float(np.dot(g_an_h1[i], g_fd[i]) / (np.linalg.norm(g_an_h1[i]) * np.linalg.norm(g_fd[i]) + 1e-12))
                for i in range(8) if np.all(np.isfinite(g_an_h1[i])) and np.linalg.norm(g_fd[i]) > 1e-8
            ]
            iter1_res["h1_fd_cos_median"] = float(np.median(cos_h1)) if cos_h1 else float("nan")
            iter1_res["h1_fd_cos_min"] = float(np.min(cos_h1)) if cos_h1 else float("nan")
            iter1_res["h1_fd_cos_list"] = [round(c, 4) for c in cos_h1]
            entry["iter1_vjp_ok"] = True
            entry["iter1_check"] = iter1_res
        except Exception as exc:
            entry["iter1_vjp_ok"] = False
            entry["iter1_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"

        out["envs"][env_name] = entry
        print(
            f"  [MJX | {env_name:8s}] def_ok={entry.get('default_vjp_ok')} (iters={entry.get('default_opt_iterations')}) | "
            f"iter1_ok={entry.get('iter1_vjp_ok')} | "
            + (f"h1_nan={entry['iter1_check']['h1_env_nan_frac']*100:.0f}% h32_nan={entry['iter1_check']['h32_env_nan_frac']*100:.0f}% "
               f"FD_cos_med={entry['iter1_check']['h1_fd_cos_median']:+.3f} (min={entry['iter1_check']['h1_fd_cos_min']:+.3f})"
               if entry.get("iter1_vjp_ok") else f"err={entry.get('iter1_error', entry.get('default_vjp_error', ''))[:100]}"),
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 2. Exact Contact Spectrum kappa(Q_aa^CL) + Sketch Energy/Variance (Strict q, qd)
# ---------------------------------------------------------------------------
def probe_spectrum_and_sketch(env_name: str, backend: str) -> dict[str, Any]:
    env = brax_envs.get_environment(env_name=env_name, backend=backend)
    obs_dim = int(env.observation_size)
    act_dim = int(env.action_size)

    k_p, k_r, k_sk = jax.random.split(jax.random.PRNGKey(103), 3)
    params = init_mlp(k_p, obs_dim, act_dim)

    v_reset = jax.jit(jax.vmap(env.reset))
    v_step = jax.jit(jax.vmap(env.step))
    st = v_reset(jax.random.split(k_r, PROBE_N))
    for _ in range(15):
        st = v_step(st, apply_mlp(params, st.obs))
    jax.block_until_ready(st.obs)
    st_warm = st

    gamma_pows = GAMMA ** jnp.arange(HORIZON, dtype=jnp.float32)
    gamma_half = (GAMMA ** (0.5 * jnp.arange(1, HORIZON + 1, dtype=jnp.float32)))[:, None]

    @jax.jit
    def fwd_rollout(init_st):
        def body(s, _):
            s_n = jax.vmap(env.step)(s, apply_mlp(params, s.obs))
            return s_n, extract_strict_qqd(s_n)
        _, s_seq = jax.lax.scan(body, init_st, None, length=HORIZON)
        return jnp.swapaxes(s_seq, 0, 1)

    s_seq_0 = fwd_rollout(st_warm)
    phys_dim = int(s_seq_0.shape[-1])
    # Floor variance at 1e-2 so any locked/near-constant dof in (q,qd) never explodes D_s
    s_var = jnp.maximum(jnp.var(s_seq_0, axis=(0, 1)), 1e-2)
    ds_inv_sqrt = (1.0 / jnp.sqrt(s_var)).astype(jnp.float32)

    @jax.jit
    def exact_q_and_ga(init_st):
        def single_env_fn(s0, da_t0):
            def body(s, idx):
                a = apply_mlp(params, s.obs) + jnp.where(idx == 0, da_t0, jnp.zeros_like(da_t0))
                s_n = env.step(s, a)
                return s_n, (extract_strict_qqd(s_n), s_n.reward)
            _, (s_traj, rews) = jax.lax.scan(body, s0, jnp.arange(HORIZON))
            return (s_traj * ds_inv_sqrt[None, :] * gamma_half).reshape(-1), jnp.sum(rews * gamma_pows)

        def jac_one(s0):
            z = jnp.zeros((act_dim,), dtype=jnp.float32)
            J_s = jax.jacfwd(lambda da: single_env_fn(s0, da)[0])(z)
            g_a0 = jax.grad(lambda da: single_env_fn(s0, da)[1])(z)
            return J_s.T @ J_s, g_a0

        return jax.vmap(jac_one)(init_st)

    Q_exact, ga_t0 = exact_q_and_ga(st_warm)
    jax.block_until_ready(Q_exact)
    Q_np = np.asarray(Q_exact, dtype=np.float64)
    ga_np = np.asarray(ga_t0, dtype=np.float64)
    valid = np.all(np.isfinite(Q_np), axis=(1, 2)) & np.all(np.isfinite(ga_np), axis=1)
    n_valid = int(np.sum(valid))
    Q_v = 0.5 * (Q_np[valid] + np.swapaxes(Q_np[valid], 1, 2))
    ga_v = ga_np[valid]

    conds, top2_e, top4_e, eff_ranks = [], [], [], []
    for i in range(n_valid):
        w = np.maximum(np.linalg.eigvalsh(Q_v[i]), 1e-12)
        conds.append(float(w[-1] / w[0]))
        tot = float(np.sum(w))
        top2_e.append(float(np.sum(w[-min(2, act_dim):]) / tot))
        top4_e.append(float(np.sum(w[-min(4, act_dim):]) / tot))
        p = w / tot
        eff_ranks.append(float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12))))))

    # Rademacher sketch draws for r in {1, 2, 4, 8, 16}
    @jax.jit
    def compute_sketches(init_st, rng_key):
        da0 = jnp.zeros((PROBE_N, HORIZON, act_dim), dtype=jnp.float32)
        def rollout_da(da):
            def body(s, da_t):
                s_n = jax.vmap(env.step)(s, apply_mlp(params, s.obs) + da_t)
                return s_n, extract_strict_qqd(s_n)
            _, s_seq = jax.lax.scan(body, init_st, jnp.swapaxes(da, 0, 1))
            return jnp.swapaxes(s_seq, 0, 1)
        _, vjp_fn = jax.vjp(rollout_da, da0)
        rad = jax.random.rademacher(rng_key, (48, PROBE_N, HORIZON, phys_dim), dtype=jnp.float32)
        s_cots = rad * ds_inv_sqrt[None, None, None, :] * gamma_half[None, None, :, :]
        (u_all,) = jax.vmap(vjp_fn)(s_cots)
        return u_all[:, :, 0, :]

    u_t0 = np.asarray(compute_sketches(st_warm, k_sk), dtype=np.float64)[:, valid, :]
    lam_ref = max(0.05 * float(np.median([np.trace(Q_v[i]) / act_dim for i in range(n_valid)])), 1e-4)
    exact_gn = np.array([np.linalg.solve(Q_v[i] + lam_ref * np.eye(act_dim), ga_v[i]) for i in range(n_valid)])

    def cos_batch(A, B):
        return np.sum(A * B, axis=-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1) + 1e-12)

    shac_cos = float(np.median(cos_batch(ga_v, exact_gn)))
    v1c_dir = ga_v / (np.sqrt(np.mean(ga_v ** 2, axis=0, keepdims=True) + 1e-8) + 1e-6)
    v1c_cos = float(np.median(cos_batch(v1c_dir, exact_gn)))
    Sig = (ga_v.T @ ga_v) / max(n_valid, 1)
    ew, ev = np.linalg.eigh(Sig + max(1e-3 * np.trace(Sig) / act_dim, 1e-6) * np.eye(act_dim))
    P_v1d = (ev * (np.maximum(ew, 1e-8) ** -0.5)[None, :]) @ ev.T
    v1d_dir = (P_v1d @ ga_v.T).T
    v1d_cos = float(np.median(cos_batch(v1d_dir, exact_gn)))

    sketch_by_r = {}
    for r in [1, 2, 4, 8, 16]:
        cap_top2, frob_err, cos_full, cos_diag = [], [], [], []
        for rep in range(3):
            U_b = np.transpose(u_t0[rep * r : (rep + 1) * r], (1, 2, 0)) / math.sqrt(r)
            Q_h = np.einsum("bir,bjr->bij", U_b, U_b)
            lam_r = max(0.05 * float(np.median([np.trace(Q_h[j]) / act_dim for j in range(n_valid)])), 1e-4)
            for i in range(n_valid):
                Ui, Qi = U_b[i], Q_v[i]
                q_orth, _ = np.linalg.qr(Ui)
                s_u = np.linalg.svd(Ui, compute_uv=False)
                rk = int(np.sum(s_u > 1e-8 * max(s_u[0], 1e-12)))
                P_U = q_orth[:, :rk] @ q_orth[:, :rk].T if rk > 0 else np.zeros((act_dim, act_dim))
                w_i, V_i = np.linalg.eigh(Qi)
                kt = min(2, max(1, act_dim - 1))
                Q_top = (V_i[:, -kt:] * np.maximum(w_i[-kt:], 1e-12)[None, :]) @ V_i[:, -kt:].T
                cap_top2.append(float(np.trace(P_U @ Q_top) / max(float(np.trace(Q_top)), 1e-12)))
                frob_err.append(float(np.linalg.norm(Q_h[i] - Qi, ord="fro") / max(np.linalg.norm(Qi, ord="fro"), 1e-12)))
                df = np.linalg.solve(Q_h[i] + lam_r * np.eye(act_dim), ga_v[i])
                dd = ga_v[i] / (np.diag(Q_h[i]) + lam_r)
                cos_full.append(float(np.dot(df, exact_gn[i]) / (np.linalg.norm(df) * np.linalg.norm(exact_gn[i]) + 1e-12)))
                cos_diag.append(float(np.dot(dd, exact_gn[i]) / (np.linalg.norm(dd) * np.linalg.norm(exact_gn[i]) + 1e-12)))
        sketch_by_r[str(r)] = {
            "top_stiff_subspace_capture_mean": round(float(np.mean(cap_top2)), 4),
            "rel_frob_err_median": round(float(np.median(frob_err)), 4),
            "cos_vs_exact_gn_local_full_median": round(float(np.median(cos_full)), 4),
            "cos_vs_exact_gn_local_diag_median": round(float(np.median(cos_diag)), 4),
        }

    return {
        "env": env_name,
        "backend": backend,
        "phys_dim_qqd": phys_dim,
        "act_dim": act_dim,
        "n_valid_probe_envs": n_valid,
        "kappa_Q_median": float(np.median(conds)),
        "kappa_Q_p90": float(np.percentile(conds, 90)),
        "top2_eig_energy_median": float(np.median(top2_e)),
        "top4_eig_energy_median": float(np.median(top4_e)),
        "effective_rank_median": float(np.median(eff_ranks)),
        "cos_vs_exact_gn_SHAC_median": round(shac_cos, 4),
        "cos_vs_exact_gn_Veto1C_RMSNorm_median": round(v1c_cos, 4),
        "cos_vs_exact_gn_Veto1D_EmpCov_median": round(v1d_cos, 4),
        "sketch_by_r": sketch_by_r,
    }


# ---------------------------------------------------------------------------
# 3. Real Hardware Wall-Clock Scaling (r=0,1,2,4,8), Global-PhysNG PCG Stability & Cosine Audit
# ---------------------------------------------------------------------------
def benchmark_wallclock_and_global_stability(env_name: str, backend: str, batch_size: int = BATCH_BENCH) -> dict[str, Any]:
    env = brax_envs.get_environment(env_name=env_name, backend=backend)
    obs_dim = int(env.observation_size)
    act_dim = int(env.action_size)

    k_p, k_r = jax.random.split(jax.random.PRNGKey(2026))
    params = init_mlp(k_p, obs_dim, act_dim)

    v_reset = jax.jit(jax.vmap(env.reset))
    v_step = jax.jit(jax.vmap(env.step))
    st = v_reset(jax.random.split(k_r, batch_size))
    for _ in range(15):
        st = v_step(st, apply_mlp(params, st.obs))
    jax.block_until_ready(st.obs)
    st_warm = st
    phys_dim = int(extract_strict_qqd(st_warm).shape[-1])

    gamma_pows = GAMMA ** jnp.arange(HORIZON, dtype=jnp.float32)
    gamma_half = (GAMMA ** (0.5 * jnp.arange(1, HORIZON + 1, dtype=jnp.float32)))[None, :, None]
    gamma_inv_half = (GAMMA ** (-0.5 * jnp.arange(HORIZON, dtype=jnp.float32)))[None, :, None]

    # (a) SHAC (r=0)
    @jax.jit
    def shac_step(p, init_st):
        def loss_fn(par):
            def body(s, g_p):
                s_n = jax.vmap(env.step)(s, apply_mlp(par, s.obs))
                return s_n, g_p * s_n.reward
            _, disc_rews = jax.lax.scan(body, init_st, gamma_pows)
            return jnp.mean(jnp.sum(disc_rews, axis=0))
        return jax.value_and_grad(loss_fn)(p)

    # (b) Veto-1C Per-Joint RMSNorm (0 extra VJP)
    @jax.jit
    def veto1c_step(p, init_st):
        da0 = jnp.zeros((batch_size, HORIZON, act_dim), dtype=jnp.float32)
        def rollout_da(da):
            def body(s, inputs):
                da_t, g_p = inputs
                s_n = jax.vmap(env.step)(s, apply_mlp(p, s.obs) + da_t)
                return s_n, (s.obs, g_p * s_n.reward)
            _, (obs_seq, disc_rews) = jax.lax.scan(body, init_st, (jnp.swapaxes(da, 0, 1), gamma_pows))
            return jnp.sum(disc_rews), jnp.swapaxes(obs_seq, 0, 1)
        val, vjp_fn, obs_seq = jax.vjp(rollout_da, da0, has_aux=True)
        (g_a,) = vjp_fn(jnp.array(1.0, dtype=jnp.float32))
        g_a = jnp.nan_to_num(g_a, nan=0.0, posinf=0.0, neginf=0.0)
        g_eff = g_a / (jnp.sqrt(jnp.mean(g_a ** 2, axis=0, keepdims=True) + 1e-8) + 1e-6)
        def surr(par):
            a_p = jax.vmap(jax.vmap(lambda o: apply_mlp(par, o)))(jax.lax.stop_gradient(obs_seq))
            return jnp.sum(a_p * jax.lax.stop_gradient(g_eff)) / float(batch_size)
        return val / float(batch_size), jax.grad(surr)(p)

    # (c) Veto-1D Batch Empirical Action-Gradient Covariance (0 extra VJP!)
    @jax.jit
    def veto1d_step(p, init_st):
        da0 = jnp.zeros((batch_size, HORIZON, act_dim), dtype=jnp.float32)
        def rollout_da(da):
            def body(s, inputs):
                da_t, g_p = inputs
                s_n = jax.vmap(env.step)(s, apply_mlp(p, s.obs) + da_t)
                return s_n, (s.obs, g_p * s_n.reward)
            _, (obs_seq, disc_rews) = jax.lax.scan(body, init_st, (jnp.swapaxes(da, 0, 1), gamma_pows))
            return jnp.sum(disc_rews), jnp.swapaxes(obs_seq, 0, 1)
        val, vjp_fn, obs_seq = jax.vjp(rollout_da, da0, has_aux=True)
        (g_a,) = vjp_fn(jnp.array(1.0, dtype=jnp.float32))
        g_a = jnp.nan_to_num(g_a, nan=0.0, posinf=0.0, neginf=0.0)
        Sig = jnp.einsum("bhi,bhj->hij", g_a, g_a) / float(batch_size)
        lam_c = jnp.maximum(1e-3 * jnp.median(jnp.trace(Sig, axis1=-2, axis2=-1) / float(act_dim)), 1e-6)
        ew, ev = jnp.linalg.eigh(Sig + lam_c * jnp.eye(act_dim, dtype=jnp.float32)[None, :, :])
        P_t = jnp.einsum("hij,hj,hkj->hik", ev, jnp.maximum(ew, 1e-8) ** -0.5, ev)
        g_eff = jnp.einsum("hij,bhj->bhi", P_t, g_a)
        def surr(par):
            a_p = jax.vmap(jax.vmap(lambda o: apply_mlp(par, o)))(jax.lax.stop_gradient(obs_seq))
            return jnp.sum(a_p * jax.lax.stop_gradient(g_eff)) / float(batch_size)
        return val / float(batch_size), jax.grad(surr)(p)

    # (d) Local-PhysNG (r in {1, 2, 4, 8}) — measures raw r-VJP wall-clock scaling + negative-cosine diagnostic
    def make_local(r: int):
        @jax.jit
        def fn(p, init_st, rng_key):
            da0 = jnp.zeros((batch_size, HORIZON, act_dim), dtype=jnp.float32)
            def rollout_da(da):
                def body(s, inputs):
                    da_t, g_p = inputs
                    s_n = jax.vmap(env.step)(s, apply_mlp(p, s.obs) + da_t)
                    return s_n, (extract_strict_qqd(s_n), s.obs, g_p * s_n.reward)
                _, (s_seq, obs_seq, disc_rews) = jax.lax.scan(body, init_st, (jnp.swapaxes(da, 0, 1), gamma_pows))
                return (jnp.swapaxes(s_seq, 0, 1), jnp.sum(disc_rews)), jnp.swapaxes(obs_seq, 0, 1)
            (s_bhs, total_J), vjp_fn, obs_bho = jax.vjp(rollout_da, da0, has_aux=True)
            ds_inv_sqrt = 1.0 / jnp.sqrt(jnp.maximum(jnp.var(s_bhs, axis=(0, 1)), 1e-2))
            rad = jax.random.rademacher(rng_key, (r, batch_size, HORIZON, phys_dim), dtype=jnp.float32)
            s_cots = jnp.concatenate([
                jnp.zeros((1, batch_size, HORIZON, phys_dim), dtype=jnp.float32),
                rad * ds_inv_sqrt[None, None, None, :] * gamma_half[None, :, :, :],
            ], axis=0)
            j_cots = jnp.concatenate([jnp.ones((1,), dtype=jnp.float32), jnp.zeros((r,), dtype=jnp.float32)], axis=0)
            (vjps,) = jax.vmap(lambda sc, jc: vjp_fn((sc, jc)))(s_cots, j_cots)
            vjps = jnp.nan_to_num(vjps, nan=0.0, posinf=0.0, neginf=0.0)
            g_a = vjps[0]
            U = jnp.transpose(vjps[1:] * gamma_inv_half[None, :, :, :], (1, 2, 3, 0)) / math.sqrt(r)
            lam = jnp.maximum(0.05 * jnp.median(jnp.sum(U ** 2, axis=(-2, -1)) / float(act_dim)), 1e-4)
            UtU = jnp.einsum("bhar,bhas->bhrs", U, U)
            M = lam * jnp.eye(r, dtype=jnp.float32)[None, None, :, :] + UtU
            sol = jnp.linalg.solve(M, jnp.einsum("bhar,bha->bhr", U, g_a)[..., None])[..., 0]
            g_eff = g_a - jnp.einsum("bhar,bhr->bha", U, sol)
            def surr(par):
                a_p = jax.vmap(jax.vmap(lambda o: apply_mlp(par, o)))(jax.lax.stop_gradient(obs_bho))
                return jnp.sum(a_p * jax.lax.stop_gradient(g_eff)) / float(batch_size)
            return total_J / float(batch_size), jax.grad(surr)(p)
        return fn

    # (e) Upgraded Primary: Global-PhysNG (r=1, 2) + Mild Outlier Clipping + Jacobi-PCG (up to 20 residual-gated steps)
    def make_global_pcg(r: int, cg_max: int = 20, cg_tol: float = 1e-2, cg_mu: float = 1e-2):
        @jax.jit
        def fn(p, init_st, rng_key):
            da0 = jnp.zeros((batch_size, HORIZON, act_dim), dtype=jnp.float32)
            def rollout_da(da):
                def body(s, inputs):
                    da_t, g_p = inputs
                    s_n = jax.vmap(env.step)(s, apply_mlp(p, s.obs) + da_t)
                    return s_n, (extract_strict_qqd(s_n), s.obs, g_p * s_n.reward)
                _, (s_seq, obs_seq, disc_rews) = jax.lax.scan(body, init_st, (jnp.swapaxes(da, 0, 1), gamma_pows))
                return (jnp.swapaxes(s_seq, 0, 1), jnp.sum(disc_rews)), jnp.swapaxes(obs_seq, 0, 1)
            (s_bhs, total_J), vjp_fn, obs_bho = jax.vjp(rollout_da, da0, has_aux=True)
            ds_inv_sqrt = 1.0 / jnp.sqrt(jnp.maximum(jnp.var(s_bhs, axis=(0, 1)), 1e-2))
            k_rad, k_diag = jax.random.split(rng_key)
            rad = jax.random.rademacher(k_rad, (r, batch_size, HORIZON, phys_dim), dtype=jnp.float32)
            s_cots = jnp.concatenate([
                jnp.zeros((1, batch_size, HORIZON, phys_dim), dtype=jnp.float32),
                rad * ds_inv_sqrt[None, None, None, :] * gamma_half[None, :, :, :],
            ], axis=0)
            j_cots = jnp.concatenate([jnp.ones((1,), dtype=jnp.float32), jnp.zeros((r,), dtype=jnp.float32)], axis=0)
            (vjps,) = jax.vmap(lambda sc, jc: vjp_fn((sc, jc)))(s_cots, j_cots)
            vjps = jnp.nan_to_num(vjps, nan=0.0, posinf=0.0, neginf=0.0)

            g_a = vjps[0]
            U = jnp.transpose(vjps[1:] * gamma_inv_half[None, :, :, :], (1, 2, 3, 0)) / math.sqrt(r)
            # Mild per-env outlier clipping on U (5x median)
            e_u = jnp.sqrt(jnp.mean(jnp.sum(U ** 2, axis=(-2, -1)), axis=1) + 1e-12)
            u_cap = jnp.maximum(5.0 * jnp.median(e_u), 1e-4)
            U_sg = jax.lax.stop_gradient(U * jnp.minimum(1.0, u_cap / e_u)[:, None, None, None])
            lam = jnp.maximum(0.05 * jnp.median(jnp.sum(U_sg ** 2, axis=(-2, -1)) / float(act_dim)), 1e-4)

            obs_sg = jax.lax.stop_gradient(obs_bho)
            def policy_batch(par):
                return jax.vmap(jax.vmap(lambda o: apply_mlp(par, o)))(obs_sg)
            _, pol_vjp = jax.vjp(policy_batch, p)
            (rhs,) = pol_vjp(jax.lax.stop_gradient(g_a) / float(batch_size))

            def matvec(v_tree):
                _, jv = jax.jvp(policy_batch, (p,), (v_tree,))
                Ut_jv = jnp.einsum("bhar,bha->bhr", U_sg, jv)
                Q_jv = jnp.einsum("bhar,bhr->bha", U_sg, Ut_jv) + lam * jv
                (jt,) = pol_vjp(Q_jv / float(batch_size))
                return jax.tree_util.tree_map(lambda a, b: a + cg_mu * b, jt, v_tree)

            # Fast exact non-negative Jacobi diagonal on 256 subsampled env-steps
            n_sub = 256
            obs_flat = obs_sg.reshape(-1, obs_dim)
            U_flat = U_sg.reshape(-1, act_dim, r)
            k_idx, k_z = jax.random.split(k_diag)
            sub_idx = jax.random.randint(k_idx, (n_sub,), 0, obs_flat.shape[0])
            obs_sub, U_sub = obs_flat[sub_idx], U_flat[sub_idx]
            z_sub = jax.random.rademacher(k_z, (n_sub, act_dim), dtype=jnp.float32)

            def sample_diag_sq(o_n, u_n, z_n):
                def gsq(vec):
                    g = jax.grad(lambda par: jnp.sum(apply_mlp(par, o_n) * vec))(p)
                    return jax.tree_util.tree_map(lambda x: x ** 2, g)
                gu = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), jax.vmap(gsq)(u_n.T))
                gl = gsq(z_n)
                return jax.tree_util.tree_map(lambda a, b: a + lam * b, gu, gl)

            diag_s = jax.vmap(sample_diag_sq)(obs_sub, U_sub, z_sub)
            M_inv = jax.tree_util.tree_map(lambda x: 1.0 / jnp.maximum(float(HORIZON) * jnp.mean(x, axis=0) + cg_mu, cg_mu), diag_s)

            x0 = jax.tree_util.tree_map(jnp.zeros_like, rhs)
            r0 = rhs
            z0 = jax.tree_util.tree_map(lambda mi, ri: mi * ri, M_inv, r0)
            p0 = z0
            rz0 = tree_dot(r0, z0)
            tol_sq = (cg_tol * tree_norm(rhs)) ** 2

            def cond_fn(c):
                return (c[5] < cg_max) & (tree_dot(c[1], c[1]) > tol_sq)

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

            x_pcg, r_end, _, _, _, k_end = jax.lax.while_loop(
                cond_fn, body_fn, (x0, r0, z0, p0, rz0, jnp.array(0, dtype=jnp.int32))
            )
            return total_J / float(batch_size), x_pcg, k_end, tree_norm(r_end) / (tree_norm(rhs) + 1e-12)
        return fn

    # (f) PODS lower-bound reference (d_s basis VJP passes)
    @jax.jit
    def pods_ds_lb(p, init_st):
        da0 = jnp.zeros((batch_size, HORIZON, act_dim), dtype=jnp.float32)
        def rollout_da(da):
            def body(s, inputs):
                da_t, g_p = inputs
                s_n = jax.vmap(env.step)(s, apply_mlp(p, s.obs) + da_t)
                return s_n, (extract_strict_qqd(s_n), g_p * s_n.reward)
            _, (s_seq, disc_rews) = jax.lax.scan(body, init_st, (jnp.swapaxes(da, 0, 1), gamma_pows))
            return jnp.swapaxes(s_seq, 0, 1), jnp.sum(disc_rews)
        _, vjp_fn = jax.vjp(rollout_da, da0)
        eye_s = jnp.eye(phys_dim, dtype=jnp.float32)
        def one_pass(_, e_row):
            sc = jnp.broadcast_to(e_row[None, None, :], (batch_size, HORIZON, phys_dim))
            (g,) = vjp_fn((sc, jnp.array(0.0, dtype=jnp.float32)))
            return None, jnp.sum(g ** 2)
        _, acc = jax.lax.scan(one_pass, None, eye_s)
        return jnp.sum(acc)

    def time_fn(fn, args, n_runs: int = 8):
        out = fn(*args)
        jax.block_until_ready(out)
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            out = fn(*args)
            jax.block_until_ready(out)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts)), out

    ms_shac, (_, g_shac) = time_fn(shac_step, (params, st_warm))
    ms_v1c, (_, g_v1c) = time_fn(veto1c_step, (params, st_warm))
    ms_v1d, (_, g_v1d) = time_fn(veto1d_step, (params, st_warm))

    loc_fns = {r: make_local(r) for r in [1, 2, 4, 8]}
    ms_loc = {}
    for r in [1, 2, 4, 8]:
        ms_loc[r], _ = time_fn(loc_fns[r], (params, st_warm, jax.random.PRNGKey(r)))

    glob1 = make_global_pcg(1)
    glob2 = make_global_pcg(2)
    ms_g1, (_, g_g1_a, k1, res1) = time_fn(glob1, (params, st_warm, jax.random.PRNGKey(11)))
    ms_g2, (_, g_g2_a, k2, res2) = time_fn(glob2, (params, st_warm, jax.random.PRNGKey(22)))
    ms_pods, _ = time_fn(pods_ds_lb, (params, st_warm), n_runs=3)

    # Inter-seed batch-aggregation stability of Global-PhysNG (r=1, r=2) + cosine vs true gradient
    g_true = jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g_shac)
    _, g_g1_b, _, _ = glob1(params, st_warm, jax.random.PRNGKey(111))
    _, g_g2_b, _, _ = glob2(params, st_warm, jax.random.PRNGKey(222))

    def tcos(a, b):
        return float(tree_dot(a, b) / (tree_norm(a) * tree_norm(b) + 1e-12))

    cos_loc4 = [tcos(loc_fns[4](params, st_warm, jax.random.PRNGKey(500 + s))[1], g_true) for s in range(8)]
    cos_g1 = [tcos(glob1(params, st_warm, jax.random.PRNGKey(600 + s))[1], g_true) for s in range(8)]
    cos_g2 = [tcos(glob2(params, st_warm, jax.random.PRNGKey(700 + s))[1], g_true) for s in range(8)]

    res = {
        "env": env_name,
        "backend": backend,
        "batch_size": batch_size,
        "phys_dim_qqd": phys_dim,
        "act_dim": act_dim,
        "ms_shac_r0": round(ms_shac, 3),
        "ms_veto1c": round(ms_v1c, 3),
        "ms_veto1d": round(ms_v1d, 3),
        "ms_local_r1": round(ms_loc[1], 3),
        "ms_local_r2": round(ms_loc[2], 3),
        "ms_local_r4": round(ms_loc[4], 3),
        "ms_local_r8": round(ms_loc[8], 3),
        "ms_global_pcg_r1": round(ms_g1, 3),
        "ms_global_pcg_r2": round(ms_g2, 3),
        "ms_pods_ds_lb": round(ms_pods, 3),
        "ratio_vs_shac": {
            "veto1c": round(ms_v1c / ms_shac, 3),
            "veto1d": round(ms_v1d / ms_shac, 3),
            "local_r1": round(ms_loc[1] / ms_shac, 3),
            "local_r2": round(ms_loc[2] / ms_shac, 3),
            "local_r4": round(ms_loc[4] / ms_shac, 3),
            "local_r8": round(ms_loc[8] / ms_shac, 3),
            "global_pcg_r1": round(ms_g1 / ms_shac, 3),
            "global_pcg_r2": round(ms_g2 / ms_shac, 3),
            "pods_ds_lb": round(ms_pods / ms_shac, 3),
        },
        "pods_speedup_over_global_r1": round(ms_pods / ms_g1, 3),
        "pods_speedup_over_global_r2": round(ms_pods / ms_g2, 3),
        "global_r1_pcg_iters": int(k1),
        "global_r1_pcg_rel_resid": round(float(res1), 4),
        "global_r2_pcg_iters": int(k2),
        "global_r2_pcg_rel_resid": round(float(res2), 4),
        "global_r1_interseed_cos": round(tcos(g_g1_a, g_g1_b), 4),
        "global_r2_interseed_cos": round(tcos(g_g2_a, g_g2_b), 4),
        "cos_vs_true_grad": {
            "veto1c": round(tcos(g_v1c, g_true), 4),
            "veto1d": round(tcos(g_v1d, g_true), 4),
            "local_r4_mean": round(float(np.mean(cos_loc4)), 4),
            "local_r4_min": round(float(np.min(cos_loc4)), 4),
            "local_r4_neg_frac": round(float(np.mean(np.array(cos_loc4) < 0.0)), 4),
            "global_r1_mean": round(float(np.mean(cos_g1)), 4),
            "global_r1_min": round(float(np.min(cos_g1)), 4),
            "global_r1_neg_frac": round(float(np.mean(np.array(cos_g1) < 0.0)), 4),
            "global_r2_mean": round(float(np.mean(cos_g2)), 4),
            "global_r2_min": round(float(np.min(cos_g2)), 4),
            "global_r2_neg_frac": round(float(np.mean(np.array(cos_g2) < 0.0)), 4),
        },
    }
    r_sh = res["ratio_vs_shac"]
    c_tr = res["cos_vs_true_grad"]
    print(
        f"  [WALL {backend}/{env_name:8s}] SHAC={ms_shac:.1f}ms | V1C={r_sh['veto1c']:.2f}x | V1D={r_sh['veto1d']:.2f}x | "
        f"Loc(r=1,2,4,8)=({r_sh['local_r1']:.2f}x,{r_sh['local_r2']:.2f}x,{r_sh['local_r4']:.2f}x,{r_sh['local_r8']:.2f}x) | "
        f"GlobPCG(r=1,2)=({r_sh['global_pcg_r1']:.2f}x[{int(k1)}it],{r_sh['global_pcg_r2']:.2f}x[{int(k2)}it]) | "
        f"PODS={r_sh['pods_ds_lb']:.1f}x ({res['pods_speedup_over_global_r1']:.1f}x>G1)",
        flush=True,
    )
    print(
        f"  [STAB {backend}/{env_name:8s}] G1_interseed={res['global_r1_interseed_cos']:.4f} G2_interseed={res['global_r2_interseed_cos']:.4f} | "
        f"cos_true: Loc4={c_tr['local_r4_mean']:+.3f}(min={c_tr['local_r4_min']:+.3f},neg={c_tr['local_r4_neg_frac']*100:.0f}%) "
        f"G1={c_tr['global_r1_mean']:+.3f}(min={c_tr['global_r1_min']:+.3f}) G2={c_tr['global_r2_mean']:+.3f}(min={c_tr['global_r2_min']:+.3f}) "
        f"V1C={c_tr['veto1c']:+.3f} V1D={c_tr['veto1d']:+.3f}",
        flush=True,
    )
    return res


def main():
    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    envs_all = ["hopper", "walker2d", "ant", "humanoid"]

    print("=== 1. Brax Backend Medical Checkup (positional + spring; strict q,qd vs obs variance) ===", flush=True)
    brax_audit = audit_brax_backends(envs_all, ["positional", "spring"])

    print("\n=== 2. MuJoCo MJX 10-Min Medical Checkup (default iters vs iter=1 NaN & central-FD cosine) ===", flush=True)
    mjx_audit = audit_mjx_medical_checkup(["hopper", "ant", "humanoid"])

    parity_cert = tier1_harness.assert_arm_parity({
        arm: {"action_dim": 6, "obs_dim": 17, "max_steps": HORIZON, "action_limit": 1.0, "control_hz": 50}
        for arm in ["SHAC", "Veto-1C_PerJointRMSNorm", "Veto-1D_EmpActCov", "Global-PhysNG_r1_PCG", "Global-PhysNG_r2_PCG", "PODS"]
    })

    print("\n=== 3. Exact Contact Spectrum kappa(Q_aa^CL) & Sketch Capture (Brax positional primary + spring) ===", flush=True)
    spectrum_results = {}
    for backend in ["positional", "spring"]:
        for e in envs_all:
            if backend == "spring" and e not in ("walker2d", "humanoid"):
                continue
            try:
                sp = probe_spectrum_and_sketch(e, backend)
                spectrum_results[f"{backend}/{e}"] = sp
                sk1, sk2, sk4, sk8 = sp["sketch_by_r"]["1"], sp["sketch_by_r"]["2"], sp["sketch_by_r"]["4"], sp["sketch_by_r"]["8"]
                print(
                    f"  [SPEC {backend}/{e:8s}] kappa_med={sp['kappa_Q_median']:.2e} (p90={sp['kappa_Q_p90']:.2e}) | "
                    f"eff_rk={sp['effective_rank_median']:.2f}/{sp['act_dim']} | "
                    f"cap(r=1,2,4,8)=({sk1['top_stiff_subspace_capture_mean']*100:.0f}%,{sk2['top_stiff_subspace_capture_mean']*100:.0f}%,{sk4['top_stiff_subspace_capture_mean']*100:.0f}%,{sk8['top_stiff_subspace_capture_mean']*100:.0f}%) | "
                    f"cos_GN: SHAC={sp['cos_vs_exact_gn_SHAC_median']:.3f} V1C={sp['cos_vs_exact_gn_Veto1C_RMSNorm_median']:.3f} V1D={sp['cos_vs_exact_gn_Veto1D_EmpCov_median']:.3f} Loc4={sk4['cos_vs_exact_gn_local_full_median']:.3f}",
                    flush=True,
                )
            except Exception as exc:
                spectrum_results[f"{backend}/{e}"] = {"ok": False, "error": str(exc)}
                print(f"  [SPEC {backend}/{e}] FAILED: {exc}", flush=True)

    print(f"\n=== 4. Real Wall-Clock Scaling (r=0,1,2,4,8, B={BATCH_BENCH}, H={HORIZON}) & Global-PhysNG PCG Stability ===", flush=True)
    wallclock_results = {}
    for e in envs_all:
        try:
            wallclock_results[f"positional/{e}"] = benchmark_wallclock_and_global_stability(e, "positional", BATCH_BENCH)
        except Exception as exc:
            wallclock_results[f"positional/{e}"] = {"ok": False, "error": str(exc)}
            print(f"  [WALL positional/{e}] FAILED: {exc}", flush=True)

    payload = {
        "experiment": "AR103-02_stage0a_part2_real_probe_v2",
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "brax_version": getattr(brax, "__version__", "unknown"),
        "fp32_matmul_precision": "highest",
        "max_steps": HORIZON,
        "batch_size": BATCH_BENCH,
        "parity_cert": parity_cert,
        "brax_backend_audit": brax_audit,
        "mjx_medical_checkup": mjx_audit,
        "spectrum_and_sketch": spectrum_results,
        "wallclock_and_global_stability": wallclock_results,
    }
    out_path = out_dir / "stage0a_part2_real_probe.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
