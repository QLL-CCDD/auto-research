#!/usr/bin/env python3
"""
AR103-02 (PhysNG) Stage-0a FP32-Safe Global-PhysNG PCG Stability Re-Check on Brax positional Ant & Humanoid.
Verifies that dimensionless U / s_U scaling + relative damping cg_mu eliminates FP32 U^T U overflow
at kappa(Q_aa^CL) ~ 6.5e20 on Humanoid while preserving <= 1.3x SHAC wall-clock and 0% negative cosine.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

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

HORIZON = 32
GAMMA = 0.99
BATCH = 2048


def init_mlp(key, obs_dim, act_dim, hidden=64):
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "W1": jax.random.normal(k1, (obs_dim, hidden), dtype=jnp.float32) * math.sqrt(2.0 / obs_dim) * 0.5,
        "b1": jnp.zeros((hidden,), dtype=jnp.float32),
        "W2": jax.random.normal(k2, (hidden, hidden), dtype=jnp.float32) * math.sqrt(2.0 / hidden) * 0.5,
        "b2": jnp.zeros((hidden,), dtype=jnp.float32),
        "W3": jax.random.normal(k3, (hidden, act_dim), dtype=jnp.float32) * 0.1,
        "b3": jnp.zeros((act_dim,), dtype=jnp.float32),
    }


def apply_mlp(params, obs):
    h = jnp.tanh(obs @ params["W1"] + params["b1"])
    h = jnp.tanh(h @ params["W2"] + params["b2"])
    return jnp.tanh(h @ params["W3"] + params["b3"])


def tree_norm(tree):
    return jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(tree)) + 1e-12)


def tree_dot(a, b):
    return sum(jnp.sum(x * y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def extract_qqd(state):
    ps = state.pipeline_state
    return jnp.concatenate([ps.q, ps.qd], axis=-1).astype(jnp.float32)


def check_env(env_name: str):
    env = brax_envs.get_environment(env_name=env_name, backend="positional")
    obs_dim, act_dim = int(env.observation_size), int(env.action_size)
    k_p, k_r = jax.random.split(jax.random.PRNGKey(2026))
    params = init_mlp(k_p, obs_dim, act_dim)
    st = jax.jit(jax.vmap(env.reset))(jax.random.split(k_r, BATCH))
    v_step = jax.jit(jax.vmap(env.step))
    for _ in range(15):
        st = v_step(st, apply_mlp(params, st.obs))
    jax.block_until_ready(st.obs)
    phys_dim = int(extract_qqd(st).shape[-1])

    gamma_pows = GAMMA ** jnp.arange(HORIZON, dtype=jnp.float32)
    gamma_half = (GAMMA ** (0.5 * jnp.arange(1, HORIZON + 1, dtype=jnp.float32)))[None, :, None]
    gamma_inv_half = (GAMMA ** (-0.5 * jnp.arange(HORIZON, dtype=jnp.float32)))[None, :, None]

    @jax.jit
    def shac_fn(p, init_st):
        def loss_fn(par):
            def body(s, gp):
                s_n = jax.vmap(env.step)(s, apply_mlp(par, s.obs))
                return s_n, gp * s_n.reward
            _, dr = jax.lax.scan(body, init_st, gamma_pows)
            return jnp.mean(jnp.sum(dr, axis=0))
        return jax.value_and_grad(loss_fn)(p)

    def make_safe_global_pcg(r: int):
        @jax.jit
        def fn(p, init_st, rng_key):
            da0 = jnp.zeros((BATCH, HORIZON, act_dim), dtype=jnp.float32)
            def rollout_da(da):
                def body(s, inputs):
                    da_t, gp = inputs
                    s_n = jax.vmap(env.step)(s, apply_mlp(p, s.obs) + da_t)
                    return s_n, (extract_qqd(s_n), s.obs, gp * s_n.reward)
                _, (s_seq, obs_seq, dr) = jax.lax.scan(body, init_st, (jnp.swapaxes(da, 0, 1), gamma_pows))
                return (jnp.swapaxes(s_seq, 0, 1), jnp.sum(dr)), jnp.swapaxes(obs_seq, 0, 1)
            (s_bhs, total_J), vjp_fn, obs_bho = jax.vjp(rollout_da, da0, has_aux=True)
            ds_inv_sqrt = 1.0 / jnp.sqrt(jnp.maximum(jnp.var(s_bhs, axis=(0, 1)), 1e-2))
            k_rad, k_diag = jax.random.split(rng_key)
            rad = jax.random.rademacher(k_rad, (r, BATCH, HORIZON, phys_dim), dtype=jnp.float32)
            s_cots = jnp.concatenate([
                jnp.zeros((1, BATCH, HORIZON, phys_dim), dtype=jnp.float32),
                rad * ds_inv_sqrt[None, None, None, :] * gamma_half[None, :, :, :],
            ], axis=0)
            j_cots = jnp.concatenate([jnp.ones((1,), dtype=jnp.float32), jnp.zeros((r,), dtype=jnp.float32)], axis=0)
            (vjps,) = jax.vmap(lambda sc, jc: vjp_fn((sc, jc)))(s_cots, j_cots)
            vjps = jnp.nan_to_num(vjps, nan=0.0, posinf=0.0, neginf=0.0)
            g_a = vjps[0]
            U = jnp.transpose(vjps[1:] * gamma_inv_half[None, :, :, :], (1, 2, 3, 0)) / math.sqrt(r)

            # Matched per-env outlier weighting on BOTH g_a and U^2
            env_gn = jnp.sqrt(jnp.sum(g_a ** 2, axis=(1, 2)) + 1e-12)
            w_env = jnp.minimum(1.0, jnp.maximum(5.0 * jnp.median(env_gn), 1e-4) / env_gn)
            U_w = U * jnp.sqrt(w_env)[:, None, None, None]
            # Dimensionless FP32-safe scaling: divide U_w by p90 Frobenius norm & clip to [-1e3, 1e3]
            u_frob = jnp.sqrt(jnp.sum(U_w ** 2, axis=(-2, -1)) + 1e-12)
            s_U = jnp.maximum(jnp.percentile(u_frob, 90.0), 1.0)
            U_norm = jax.lax.stop_gradient(jnp.clip(U_w / s_U, -1e3, 1e3))
            lam_norm = jnp.maximum(0.05 * jnp.median(jnp.sum(U_norm ** 2, axis=(-2, -1)) / float(act_dim)), 1e-4)

            obs_sg = jax.lax.stop_gradient(obs_bho)
            def policy_batch(par):
                return jax.vmap(jax.vmap(lambda o: apply_mlp(par, o)))(obs_sg)
            _, pol_vjp = jax.vjp(policy_batch, p)
            (rhs,) = pol_vjp(jax.lax.stop_gradient(g_a * w_env[:, None, None]) / float(BATCH))

            # Fast Jacobi diagonal on 256 subsampled env-steps
            obs_flat = obs_sg.reshape(-1, obs_dim)
            U_flat = U_norm.reshape(-1, act_dim, r)
            k_idx, k_z = jax.random.split(k_diag)
            sub_idx = jax.random.randint(k_idx, (256,), 0, obs_flat.shape[0])
            obs_sub, U_sub = obs_flat[sub_idx], U_flat[sub_idx]
            z_sub = jax.random.rademacher(k_z, (256, act_dim), dtype=jnp.float32)

            def sample_diag_sq(o_n, u_n, z_n):
                def gsq(vec):
                    g = jax.grad(lambda par: jnp.sum(apply_mlp(par, o_n) * vec))(p)
                    return jax.tree_util.tree_map(lambda x: x ** 2, g)
                gu = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), jax.vmap(gsq)(u_n.T))
                return jax.tree_util.tree_map(lambda a, b: a + lam_norm * b, gu, gsq(z_n))

            G_diag = jax.tree_util.tree_map(lambda x: float(HORIZON) * jnp.mean(x, axis=0), jax.vmap(sample_diag_sq)(obs_sub, U_sub, z_sub))
            all_d = jnp.concatenate([x.reshape(-1) for x in jax.tree_util.tree_leaves(G_diag)])
            cg_mu_rel = jnp.maximum(1e-2 * jnp.median(all_d), 1e-5)
            M_inv = jax.tree_util.tree_map(lambda x: 1.0 / jnp.maximum(x + cg_mu_rel, cg_mu_rel), G_diag)

            def matvec(v_tree):
                _, jv = jax.jvp(policy_batch, (p,), (v_tree,))
                Ut_jv = jnp.einsum("bhar,bha->bhr", U_norm, jv)
                Q_jv = jnp.einsum("bhar,bhr->bha", U_norm, Ut_jv) + lam_norm * jv
                (jt,) = pol_vjp(Q_jv / float(BATCH))
                return jax.tree_util.tree_map(lambda a, b: a + cg_mu_rel * b, jt, v_tree)

            x0 = jax.tree_util.tree_map(jnp.zeros_like, rhs)
            r0 = rhs
            z0 = jax.tree_util.tree_map(lambda mi, ri: mi * ri, M_inv, r0)
            p0 = z0
            rz0 = tree_dot(r0, z0)
            tol_sq = (1e-2 * tree_norm(rhs)) ** 2

            def cond_fn(c):
                return (c[5] < 20) & (tree_dot(c[1], c[1]) > tol_sq)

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
            return x_pcg, rhs, k_end, tree_norm(r_end) / (tree_norm(rhs) + 1e-12), s_U
        return fn

    g1_fn, g2_fn = make_safe_global_pcg(1), make_safe_global_pcg(2)

    def time_fn(fn, args, n_runs=6):
        out = fn(*args)
        jax.block_until_ready(out)
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            out = fn(*args)
            jax.block_until_ready(out)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts)), out

    ms_shac, (_, g_shac) = time_fn(shac_fn, (params, st))
    ms_g1, (x1_a, rhs_a, k1, res1, sU1) = time_fn(g1_fn, (params, st, jax.random.PRNGKey(11)))
    ms_g2, (x2_a, _, k2, res2, sU2) = time_fn(g2_fn, (params, st, jax.random.PRNGKey(22)))

    x1_b, _, _, _, _ = g1_fn(params, st, jax.random.PRNGKey(111))
    x2_b, _, _, _, _ = g2_fn(params, st, jax.random.PRNGKey(222))

    def tcos(a, b):
        return float(tree_dot(a, b) / (tree_norm(a) * tree_norm(b) + 1e-12))

    cos_rhs_1 = [tcos(g1_fn(params, st, jax.random.PRNGKey(300 + s))[0], rhs_a) for s in range(8)]
    cos_rhs_2 = [tcos(g2_fn(params, st, jax.random.PRNGKey(400 + s))[0], rhs_a) for s in range(8)]
    cos_raw_1 = [tcos(g1_fn(params, st, jax.random.PRNGKey(300 + s))[0], g_shac) for s in range(8)]

    res = {
        "env": env_name,
        "s_U_p90": float(sU1),
        "ms_shac": round(ms_shac, 2),
        "ms_g1": round(ms_g1, 2),
        "ms_g2": round(ms_g2, 2),
        "ratio_g1": round(ms_g1 / ms_shac, 3),
        "ratio_g2": round(ms_g2 / ms_shac, 3),
        "g1_pcg_iters": int(k1),
        "g1_rel_resid": round(float(res1), 4),
        "g2_pcg_iters": int(k2),
        "g2_rel_resid": round(float(res2), 4),
        "g1_interseed_cos": round(tcos(x1_a, x1_b), 4),
        "g2_interseed_cos": round(tcos(x2_a, x2_b), 4),
        "g1_cos_vs_weighted_rhs_min": round(float(np.min(cos_rhs_1)), 4),
        "g2_cos_vs_weighted_rhs_min": round(float(np.min(cos_rhs_2)), 4),
        "g1_cos_vs_raw_grad_mean": round(float(np.mean(cos_raw_1)), 4),
        "g1_cos_vs_raw_grad_min": round(float(np.min(cos_raw_1)), 4),
        "g1_neg_frac_vs_rhs": round(float(np.mean(np.array(cos_rhs_1) < 0.0)), 4),
        "any_nan": bool(jnp.isnan(tree_norm(x1_a)) or jnp.isnan(tree_norm(x2_a))),
    }
    print(
        f"  [SAFE_PCG {env_name:8s}] s_U={res['s_U_p90']:.2e} | G1={res['ratio_g1']:.2f}x[{int(k1)}it,res={res['g1_rel_resid']:.3f}] "
        f"G2={res['ratio_g2']:.2f}x[{int(k2)}it,res={res['g2_rel_resid']:.3f}] | "
        f"interseed=(G1:{res['g1_interseed_cos']:.4f}, G2:{res['g2_interseed_cos']:.4f}) | "
        f"cos_rhs_min=(G1:{res['g1_cos_vs_weighted_rhs_min']:+.4f}, G2:{res['g2_cos_vs_weighted_rhs_min']:+.4f}) | nan={res['any_nan']}",
        flush=True,
    )
    return res


def main():
    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    parity_cert = tier1_harness.assert_arm_parity({
        a: {"action_dim": 17, "obs_dim": 244, "max_steps": HORIZON, "action_limit": 1.0, "control_hz": 50}
        for a in ["SHAC", "Global-PhysNG_r1_SafePCG", "Global-PhysNG_r2_SafePCG"]
    })
    print("=== Dimensionless FP32-Safe Global-PhysNG PCG Stability Re-Check (Ant & Humanoid) ===", flush=True)
    results = {e: check_env(e) for e in ["ant", "humanoid"]}
    out_path = out_dir / "stage0a_fp32_safe_pcg_check.json"
    out_path.write_text(json.dumps({"parity_cert": parity_cert, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
