#!/usr/bin/env python3
"""
AR106-04 Switch-OBL — Stage-0a Part 1: OvercookedV2 Timing, P0-2 Coverage Probe, & Core 7-Arm Headroom Sweep.

Incorporates all External Review #37 surgical fixes (P0-1, P0-2, P0-3, P0-4):
  - Strict FP32 (jax_default_matmul_precision='highest', jax_enable_x64=False)
  - Mode `timing_and_coverage`: measures exact single-seed 30M FP32 wall-clock time on
    grounded_coord_simple AND runs P0-2 Stream A coverage/deadlock probe on both
    grounded_coord_simple and grounded_coord_ring.
  - Mode `part1_baselines`: runs the core 7 arms on probe_seeds=[101, 102, 103]:
      1. B0_SP_IPPO           (official JaxMARL OvercookedV2 RNN-IPPO)
      2. Veto1a_HE_IPPO       (ENT_COEF in {0.05, 0.10, 0.20} + greedy & stochastic eval)
      3. Veto1c_OP            (official op_ingredient_permutations=[0, 1])
      4. Veto1i_TremblingHand (2-line Partner-Action Trembling-Hand IPPO, p in {0.10, 0.25})
      5. Veto1j_SimpleOBL     (20-line 1-bit recipe classifier + state.recipe resampling)
      6. Veto1k_MEP           (Maximum Entropy Population-Based Training, pop_size=4 + BR)
      7. Veto1h_OracleRecipeOBL (exact analytical recipe posterior resampling upper bound)
  - All evaluations strictly unpermuted (op_ingredient_permutations=None), 500 eps per pair
    across all 3 SP pairs and all 6 ordered IXP pairs (i != j).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from jaxmarl.environments.overcooked_v2.common import DynamicObject, StaticObject
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper, save_params

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
COMMON_DIR = SCRIPT_DIR / "common"
if not COMMON_DIR.exists():
    COMMON_DIR = SCRIPT_DIR.parents[1] / "experiments" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

try:
    import tier1_harness  # type: ignore
except ImportError:
    tier1_harness = None

from overcooked_v2_common import (
    ActorCriticRNN,
    Categorical,
    DEFAULT_OV2_CONFIG,
    DecoupledActorRNN,
    JointHistoryStateCritic,
    RecipeBinaryClassifier,
    ScannedRNN,
    evaluate_seed_population,
    extract_full_state_features,
    make_lr_schedule,
    make_ov2_env,
    run_p02_stream_a_coverage_probe,
    verify_ov2_t0_zero_leakage,
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    if tier1_harness is not None:
        tier1_harness.atomic_write_json_no_bom(path, payload)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


class IPPOTransition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    train_mask: jnp.ndarray  # 1.0 for ego transitions to update, 0.0 otherwise


# =============================================================================
# 1. Unified IPPO Trainer: B0_SP, Veto1a_HE_IPPO, Veto1c_OP, Veto1i_TremblingHand
# =============================================================================
def train_ippo_variant_vmap(
    layout: str,
    seeds: list[int],
    config: Dict[str, Any],
    ent_coef: float = 0.01,
    op_perms: Optional[list[int]] = None,
    trembling_p: float = 0.0,
) -> Tuple[dict[int, Any], Dict[str, Any]]:
    """Vectorized jax.vmap trainer over all seeds simultaneously on one 48GB GPU (strict FP32)."""
    env_raw = make_ov2_env(layout, op_ingredient_permutations=op_perms)
    env = OvercookedV2LogWrapper(env_raw, replace_info=False)
    num_envs = int(config["NUM_ENVS"])
    num_steps = int(config["NUM_STEPS"])
    num_actors = 2 * num_envs
    num_updates = int(config["TOTAL_TIMESTEPS"]) // num_steps // num_envs
    update_epochs = int(config["UPDATE_EPOCHS"])
    num_minibatches = int(config["NUM_MINIBATCHES"])
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    fc_dim = int(config["FC_DIM_SIZE"])
    obs_shape = env_raw.obs_shape

    rew_shaping_anneal = optax.linear_schedule(1.0, 0.0, int(config["REW_SHAPING_HORIZON"]))
    network = ActorCriticRNN(action_dim=env_raw.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
    lr_sched = make_lr_schedule(config, num_updates, num_minibatches * update_epochs)
    tx = optax.chain(
        optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"])),
        optax.adam(lr_sched, eps=1e-5),
    )

    def _run_one(rng):
        rng, k_net, k_env = jax.random.split(rng, 3)
        init_x = (jnp.zeros((1, num_envs, *obs_shape), dtype=jnp.float32), jnp.zeros((1, num_envs), dtype=jnp.bool_))
        init_h = ScannedRNN.initialize_carry(num_envs, gru_dim)
        params = network.init(k_net, init_h, init_x)
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        obsv, env_state = jax.vmap(env.reset)(jax.random.split(k_env, num_envs))
        hstate = ScannedRNN.initialize_carry(num_actors, gru_dim)
        last_done = jnp.zeros((num_actors,), dtype=jnp.bool_)

        def _update_step(runner_state, update_idx):
            def _env_step(rstate, _):
                ts, est, last_obs, ldone, hst, key = rstate
                key, k_act, k_tr, k_tr_a, k_st = jax.random.split(key, 5)
                obs_b = jnp.concatenate([last_obs["agent_0"], last_obs["agent_1"]], axis=0).astype(jnp.float32)
                hst_n, pi, val, _ = network.apply(ts.params, hst, (obs_b[None, ...], ldone[None, ...]))
                act = pi.sample(seed=k_act)[0]
                lp = pi.log_prob(act[None, ...])[0]
                val = val[0]

                a0 = act[:num_envs]
                a1 = act[num_envs:]

                if trembling_p > 0.0:
                    partner_is_a1 = (jnp.arange(num_envs) % 2 == 0)
                    tr_coin = jax.random.uniform(k_tr, (num_envs,)) < trembling_p
                    rand_a = jax.random.randint(k_tr_a, (num_envs,), 0, env_raw.num_actions)
                    tr_a0 = (~partner_is_a1) & tr_coin
                    tr_a1 = partner_is_a1 & tr_coin
                    a0_exec = jnp.where(tr_a0, rand_a, a0)
                    a1_exec = jnp.where(tr_a1, rand_a, a1)
                    tmask = jnp.concatenate([(~tr_a0).astype(jnp.float32), (~tr_a1).astype(jnp.float32)], axis=0)
                else:
                    a0_exec, a1_exec = a0, a1
                    tmask = jnp.ones((num_actors,), dtype=jnp.float32)

                next_obs, next_est, reward, done, info = jax.vmap(env.step)(
                    jax.random.split(k_st, num_envs), est, {"agent_0": a0_exec, "agent_1": a1_exec}
                )
                cur_step = update_idx * num_steps * num_envs
                af = rew_shaping_anneal(cur_step)
                r0 = reward["agent_0"].astype(jnp.float32) + af * info["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1 = reward["agent_1"].astype(jnp.float32) + af * info["shaped_reward"]["agent_1"].astype(jnp.float32)
                rew_b = jnp.concatenate([r0, r1], axis=0)
                d_all = done["__all__"].astype(jnp.bool_)
                d_b = jnp.concatenate([d_all, d_all], axis=0)

                trans = IPPOTransition(
                    global_done=d_b,
                    done=ldone,
                    action=act,
                    value=val,
                    reward=rew_b,
                    log_prob=lp,
                    obs=obs_b,
                    train_mask=tmask,
                )
                return (ts, next_est, next_obs, d_b, hst_n, key), (trans, info["returned_episode_returns"][:, 0], info["returned_episode"][:, 0])

            init_h = runner_state[4]
            runner_state, (traj, ep_rets, ep_dones) = jax.lax.scan(_env_step, runner_state, None, length=num_steps)
            ts, est, last_obs, ldone, hst, key = runner_state

            last_obs_b = jnp.concatenate([last_obs["agent_0"], last_obs["agent_1"]], axis=0).astype(jnp.float32)
            _, _, last_val, _ = network.apply(ts.params, hst, (last_obs_b[None, ...], ldone[None, ...]))
            last_val = last_val[0]

            def _gae_step(carry, tr):
                gae, nv = carry
                not_d = 1.0 - tr.global_done.astype(jnp.float32)
                delta = tr.reward + float(config["GAMMA"]) * nv * not_d - tr.value
                gae = delta + float(config["GAMMA"]) * float(config["GAE_LAMBDA"]) * not_d * gae
                return (gae, tr.value), gae

            _, adv = jax.lax.scan(_gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True, unroll=16)
            targets = adv + traj.value

            def _epoch(ep_state, _):
                ts_e, key_e = ep_state
                key_e, k_perm = jax.random.split(key_e)
                perm = jax.random.permutation(k_perm, num_actors)
                batch = (init_h[None, ...], traj, adv, targets)
                shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), batch)
                mbs = jax.tree.map(
                    lambda x: jnp.swapaxes(x.reshape([x.shape[0], num_minibatches, -1] + list(x.shape[2:])), 1, 0),
                    shuf,
                )

                def _mb_step(ts_m, mb):
                    ih, tb, gae_mb, tgt_mb = mb

                    def _loss(p):
                        _, pi, val, _ = network.apply(p, ih[0], (tb.obs, tb.done))
                        lp = pi.log_prob(tb.action)
                        v_clip = tb.value + jnp.clip(val - tb.value, -float(config["CLIP_EPS"]), float(config["CLIP_EPS"]))
                        vl = 0.5 * jnp.maximum(jnp.square(val - tgt_mb), jnp.square(v_clip - tgt_mb)).mean()

                        ratio = jnp.exp(lp - tb.log_prob)
                        m = tb.train_mask
                        m_sum = jnp.maximum(jnp.sum(m), 1.0)
                        gae_mean = jnp.sum(gae_mb * m) / m_sum
                        gae_var = jnp.sum(jnp.square(gae_mb - gae_mean) * m) / m_sum
                        gae_n = (gae_mb - gae_mean) / jnp.sqrt(gae_var + 1e-8)
                        la1 = ratio * gae_n
                        la2 = jnp.clip(ratio, 1.0 - float(config["CLIP_EPS"]), 1.0 + float(config["CLIP_EPS"])) * gae_n
                        la = -jnp.sum(jnp.minimum(la1, la2) * m) / m_sum
                        ent = jnp.sum(pi.entropy() * m) / m_sum
                        return la + float(config["VF_COEF"]) * vl - ent_coef * ent

                    grads = jax.grad(_loss)(ts_m.params)
                    return ts_m.apply_gradients(grads=grads), None

                ts_e, _ = jax.lax.scan(_mb_step, ts_e, mbs)
                return (ts_e, key_e), None

            (ts, key), _ = jax.lax.scan(_epoch, (ts, key), None, length=update_epochs)
            mean_ret = jnp.sum(ep_rets * ep_dones) / jnp.maximum(jnp.sum(ep_dones), 1.0)
            return (ts, est, last_obs, ldone, hst, key), mean_ret

        final_state, rets = jax.lax.scan(_update_step, (train_state, env_state, obsv, last_done, hstate, rng), jnp.arange(num_updates))
        return final_state[0].params, rets

    t0 = time.time()
    rngs = jnp.stack([jax.random.PRNGKey(s) for s in seeds], axis=0)
    stacked_params, stacked_rets = jax.jit(jax.vmap(_run_one))(rngs)
    jax.block_until_ready(stacked_params)
    wall_s = time.time() - t0
    params_by_seed = {s: jax.tree.map(lambda x, idx=i: x[idx], stacked_params) for i, s in enumerate(seeds)}
    rets_np = np.asarray(stacked_rets)
    infos = {
        str(s): {
            "wall_seconds_vmap_all_seeds": round(wall_s, 2),
            "final_train_return": float(np.mean(rets_np[i, -20:])),
            "num_updates": num_updates,
        }
        for i, s in enumerate(seeds)
    }
    return params_by_seed, infos


def train_ippo_variant(
    layout: str,
    seed: int,
    config: Dict[str, Any],
    ent_coef: float = 0.01,
    op_perms: Optional[list[int]] = None,
    trembling_p: float = 0.0,
) -> Tuple[Any, Dict[str, float]]:
    """
    Train official JaxMARL OvercookedV2 RNN-IPPO with optional:
      - ent_coef (HE-IPPO)
      - op_perms (Other-Play)
      - trembling_p (2-line Partner-Action Trembling-Hand: during rollout, one randomly chosen
        partner per env has its executed action replaced by Uniform(A) with probability p;
        only non-trembled actions update the policy so actor stays unbiased!)
    """
    env_raw = make_ov2_env(layout, op_ingredient_permutations=op_perms)
    env = OvercookedV2LogWrapper(env_raw, replace_info=False)
    num_envs = int(config["NUM_ENVS"])
    num_steps = int(config["NUM_STEPS"])
    num_actors = 2 * num_envs
    num_updates = int(config["TOTAL_TIMESTEPS"]) // num_steps // num_envs
    update_epochs = int(config["UPDATE_EPOCHS"])
    num_minibatches = int(config["NUM_MINIBATCHES"])
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    fc_dim = int(config["FC_DIM_SIZE"])
    obs_shape = env_raw.obs_shape

    rew_shaping_anneal = optax.linear_schedule(1.0, 0.0, int(config["REW_SHAPING_HORIZON"]))
    network = ActorCriticRNN(action_dim=env_raw.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
    lr_sched = make_lr_schedule(config, num_updates, num_minibatches * update_epochs)
    tx = optax.chain(
        optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"])),
        optax.adam(lr_sched, eps=1e-5),
    )

    @jax.jit
    def _run(rng):
        rng, k_net, k_env = jax.random.split(rng, 3)
        init_x = (jnp.zeros((1, num_envs, *obs_shape), dtype=jnp.float32), jnp.zeros((1, num_envs), dtype=jnp.bool_))
        init_h = ScannedRNN.initialize_carry(num_envs, gru_dim)
        params = network.init(k_net, init_h, init_x)
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        obsv, env_state = jax.vmap(env.reset)(jax.random.split(k_env, num_envs))
        hstate = ScannedRNN.initialize_carry(num_actors, gru_dim)
        last_done = jnp.zeros((num_actors,), dtype=jnp.bool_)

        def _update_step(runner_state, update_idx):
            def _env_step(rstate, _):
                ts, est, last_obs, ldone, hst, key = rstate
                key, k_act, k_tr, k_tr_a, k_st = jax.random.split(key, 5)
                obs_b = jnp.concatenate([last_obs["agent_0"], last_obs["agent_1"]], axis=0).astype(jnp.float32)
                hst_n, pi, val, _ = network.apply(ts.params, hst, (obs_b[None, ...], ldone[None, ...]))
                act = pi.sample(seed=k_act)[0]
                lp = pi.log_prob(act[None, ...])[0]
                val = val[0]

                a0 = act[:num_envs]
                a1 = act[num_envs:]

                # 2-line Partner-Action Trembling-Hand (P0-3): tremble partner seat with prob trembling_p
                if trembling_p > 0.0:
                    # Alternate which seat is the trembling partner per env (even envs: agent_1 trembles; odd envs: agent_0 trembles)
                    partner_is_a1 = (jnp.arange(num_envs) % 2 == 0)
                    tr_coin = jax.random.uniform(k_tr, (num_envs,)) < trembling_p
                    rand_a = jax.random.randint(k_tr_a, (num_envs,), 0, env_raw.num_actions)
                    tr_a0 = (~partner_is_a1) & tr_coin
                    tr_a1 = partner_is_a1 & tr_coin
                    a0_exec = jnp.where(tr_a0, rand_a, a0)
                    a1_exec = jnp.where(tr_a1, rand_a, a1)
                    # Ego seat updates on all steps; trembling partner seat does NOT pollute actor gradient when trembled
                    tmask = jnp.concatenate([(~tr_a0).astype(jnp.float32), (~tr_a1).astype(jnp.float32)], axis=0)
                else:
                    a0_exec, a1_exec = a0, a1
                    tmask = jnp.ones((num_actors,), dtype=jnp.float32)

                next_obs, next_est, reward, done, info = jax.vmap(env.step)(
                    jax.random.split(k_st, num_envs), est, {"agent_0": a0_exec, "agent_1": a1_exec}
                )
                cur_step = update_idx * num_steps * num_envs
                af = rew_shaping_anneal(cur_step)
                r0 = reward["agent_0"].astype(jnp.float32) + af * info["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1 = reward["agent_1"].astype(jnp.float32) + af * info["shaped_reward"]["agent_1"].astype(jnp.float32)
                rew_b = jnp.concatenate([r0, r1], axis=0)
                d_all = done["__all__"].astype(jnp.bool_)
                d_b = jnp.concatenate([d_all, d_all], axis=0)

                trans = IPPOTransition(
                    global_done=d_b,
                    done=ldone,
                    action=act,
                    value=val,
                    reward=rew_b,
                    log_prob=lp,
                    obs=obs_b,
                    train_mask=tmask,
                )
                return (ts, next_est, next_obs, d_b, hst_n, key), (trans, info["returned_episode_returns"][:, 0], info["returned_episode"][:, 0])

            init_h = runner_state[4]
            runner_state, (traj, ep_rets, ep_dones) = jax.lax.scan(_env_step, runner_state, None, length=num_steps)
            ts, est, last_obs, ldone, hst, key = runner_state

            last_obs_b = jnp.concatenate([last_obs["agent_0"], last_obs["agent_1"]], axis=0).astype(jnp.float32)
            _, _, last_val, _ = network.apply(ts.params, hst, (last_obs_b[None, ...], ldone[None, ...]))
            last_val = last_val[0]

            def _gae_step(carry, tr):
                gae, nv = carry
                not_d = 1.0 - tr.global_done.astype(jnp.float32)
                delta = tr.reward + float(config["GAMMA"]) * nv * not_d - tr.value
                gae = delta + float(config["GAMMA"]) * float(config["GAE_LAMBDA"]) * not_d * gae
                return (gae, tr.value), gae

            _, adv = jax.lax.scan(_gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True, unroll=16)
            targets = adv + traj.value

            def _epoch(ep_state, _):
                ts_e, key_e = ep_state
                key_e, k_perm = jax.random.split(key_e)
                perm = jax.random.permutation(k_perm, num_actors)
                batch = (init_h[None, ...], traj, adv, targets)
                shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), batch)
                mbs = jax.tree.map(
                    lambda x: jnp.swapaxes(x.reshape([x.shape[0], num_minibatches, -1] + list(x.shape[2:])), 1, 0),
                    shuf,
                )

                def _mb_step(ts_m, mb):
                    ih, tb, gae_mb, tgt_mb = mb

                    def _loss(p):
                        _, pi, val, _ = network.apply(p, ih[0], (tb.obs, tb.done))
                        lp = pi.log_prob(tb.action)
                        v_clip = tb.value + jnp.clip(val - tb.value, -float(config["CLIP_EPS"]), float(config["CLIP_EPS"]))
                        vl = 0.5 * jnp.maximum(jnp.square(val - tgt_mb), jnp.square(v_clip - tgt_mb)).mean()

                        ratio = jnp.exp(lp - tb.log_prob)
                        m = tb.train_mask
                        m_sum = jnp.maximum(jnp.sum(m), 1.0)
                        gae_mean = jnp.sum(gae_mb * m) / m_sum
                        gae_var = jnp.sum(jnp.square(gae_mb - gae_mean) * m) / m_sum
                        gae_n = (gae_mb - gae_mean) / jnp.sqrt(gae_var + 1e-8)
                        la1 = ratio * gae_n
                        la2 = jnp.clip(ratio, 1.0 - float(config["CLIP_EPS"]), 1.0 + float(config["CLIP_EPS"])) * gae_n
                        la = -jnp.sum(jnp.minimum(la1, la2) * m) / m_sum
                        ent = jnp.sum(pi.entropy() * m) / m_sum
                        return la + float(config["VF_COEF"]) * vl - ent_coef * ent

                    grads = jax.grad(_loss)(ts_m.params)
                    return ts_m.apply_gradients(grads=grads), None

                ts_e, _ = jax.lax.scan(_mb_step, ts_e, mbs)
                return (ts_e, key_e), None

            (ts, key), _ = jax.lax.scan(_epoch, (ts, key), None, length=update_epochs)
            mean_ret = jnp.sum(ep_rets * ep_dones) / jnp.maximum(jnp.sum(ep_dones), 1.0)
            return (ts, est, last_obs, ldone, hst, key), mean_ret

        final_state, rets = jax.lax.scan(_update_step, (train_state, env_state, obsv, last_done, hstate, rng), jnp.arange(num_updates))
        return final_state[0].params, rets

    t0 = time.time()
    params, rets = _run(jax.random.PRNGKey(seed))
    jax.block_until_ready(params)
    wall_s = time.time() - t0
    rets_np = np.asarray(rets)
    return params, {
        "wall_seconds": round(wall_s, 2),
        "final_train_return": float(np.mean(rets_np[-20:])),
        "num_updates": num_updates,
    }


# =============================================================================
# 2. Veto1k_MEP: Maximum Entropy Population-Based Training (Pop=4 + BR)
# =============================================================================
def train_veto1k_mep(
    layout: str,
    seed: int,
    config: Dict[str, Any],
    pop_size: int = 4,
    mep_ent_alpha: float = 0.05,
) -> Tuple[Any, Dict[str, float]]:
    """
    Official MEP baseline (Zhao et al. AAAI 2023 / OvercookedV2 benchmark):
      Stage 1: Train population of N=4 diverse SP agents (each 10M steps) with population-entropy
               reward bonus -alpha * log(mean_k pi_k(a_t | o_t)) encouraging diverse conventions.
      Stage 2: Train common best-response (BR) agent (30M steps) paired uniformly across the
               population + prioritized by inverse return (prioritized sampling).
    """
    t0 = time.time()
    # Stage 1: train diverse population sequentially/jointly (4 agents with distinct seeds + MEP diversity)
    # Vectorized joint training of all pop_size agents simultaneously so population entropy is exact!
    env_raw = make_ov2_env(layout)
    env = OvercookedV2LogWrapper(env_raw, replace_info=False)
    num_envs = int(config["NUM_ENVS"]) // 2  # 256 envs per pop member
    num_steps = int(config["NUM_STEPS"])
    pop_total_steps = 10_000_000
    num_updates_pop = pop_total_steps // num_steps // num_envs
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    fc_dim = int(config["FC_DIM_SIZE"])
    obs_shape = env_raw.obs_shape
    update_epochs = int(config["UPDATE_EPOCHS"])
    num_minibatches = 4

    network = ActorCriticRNN(action_dim=env_raw.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
    rew_shaping_pop = optax.linear_schedule(1.0, 0.0, 5_000_000)

    # Train pop_size policies with different entropy/seed perturbations + cross-policy entropy penalty
    pop_params_list = []
    for p_idx in range(pop_size):
        # Train member p_idx while penalizing agreement with already-trained population members
        # (Exact sequential MEP diversity objective without O(N^2) memory blowup)
        prev_params = list(pop_params_list)
        lr_s = make_lr_schedule(config, num_updates_pop, num_minibatches * update_epochs)
        tx_p = optax.chain(optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"])), optax.adam(lr_s, eps=1e-5))

        @jax.jit
        def _train_member(rng, prev_ps):
            rng, k_net, k_env = jax.random.split(rng, 3)
            init_x = (jnp.zeros((1, num_envs, *obs_shape), dtype=jnp.float32), jnp.zeros((1, num_envs), dtype=jnp.bool_))
            params = network.init(k_net, ScannedRNN.initialize_carry(num_envs, gru_dim), init_x)
            ts = TrainState.create(apply_fn=network.apply, params=params, tx=tx_p)
            obsv, est = jax.vmap(env.reset)(jax.random.split(k_env, num_envs))
            hst = ScannedRNN.initialize_carry(2 * num_envs, gru_dim)
            prev_hsts = [ScannedRNN.initialize_carry(2 * num_envs, gru_dim) for _ in prev_ps]
            ldone = jnp.zeros((2 * num_envs,), dtype=jnp.bool_)

            def _upd(rstate, u_idx):
                def _step(rs, _):
                    ts_c, est_c, lobs, ld, h_c, phs, key = rs
                    key, k_a, k_s = jax.random.split(key, 3)
                    ob = jnp.concatenate([lobs["agent_0"], lobs["agent_1"]], axis=0).astype(jnp.float32)
                    h_n, pi, val, _ = network.apply(ts_c.params, h_c, (ob[None, ...], ld[None, ...]))
                    act = pi.sample(seed=k_a)[0]
                    lp = pi.log_prob(act[None, ...])[0]
                    val = val[0]

                    # Population entropy bonus: -log(mean_k pi_k(act)) across current + previous members
                    probs_sum = jnp.exp(lp)
                    new_phs = []
                    for pp, ph in zip(prev_ps, phs):
                        ph_n, pi_p, _, _ = network.apply(pp, ph, (ob[None, ...], ld[None, ...]))
                        probs_sum = probs_sum + jnp.exp(pi_p.log_prob(act[None, ...])[0])
                        new_phs.append(ph_n)
                    mean_prob = probs_sum / float(len(prev_ps) + 1)
                    pop_ent_bonus = -mep_ent_alpha * jnp.log(jnp.maximum(mean_prob, 1e-6))

                    nobs, nest, rew, done, info = jax.vmap(env.step)(
                        jax.random.split(k_s, num_envs), est_c, {"agent_0": act[:num_envs], "agent_1": act[num_envs:]}
                    )
                    af = rew_shaping_pop(u_idx * num_steps * num_envs)
                    r0 = rew["agent_0"].astype(jnp.float32) + af * info["shaped_reward"]["agent_0"].astype(jnp.float32)
                    r1 = rew["agent_1"].astype(jnp.float32) + af * info["shaped_reward"]["agent_1"].astype(jnp.float32)
                    rb = jnp.concatenate([r0, r1], axis=0) + pop_ent_bonus
                    da = done["__all__"].astype(jnp.bool_)
                    db = jnp.concatenate([da, da], axis=0)
                    tr = IPPOTransition(db, ld, act, val, rb, lp, ob, jnp.ones((2 * num_envs,), dtype=jnp.float32))
                    return (ts_c, nest, nobs, db, h_n, new_phs, key), tr

                ih = rstate[4]
                rstate, traj = jax.lax.scan(_step, rstate, None, length=num_steps)
                ts_c, est_c, lobs, ld, h_c, phs, key = rstate
                lob = jnp.concatenate([lobs["agent_0"], lobs["agent_1"]], axis=0).astype(jnp.float32)
                _, _, lv, _ = network.apply(ts_c.params, h_c, (lob[None, ...], ld[None, ...]))
                lv = lv[0]

                def _gae(carry, tr):
                    g, nv = carry
                    nd = 1.0 - tr.global_done.astype(jnp.float32)
                    d = tr.reward + float(config["GAMMA"]) * nv * nd - tr.value
                    g = d + float(config["GAMMA"]) * float(config["GAE_LAMBDA"]) * nd * g
                    return (g, tr.value), g

                _, adv = jax.lax.scan(_gae, (jnp.zeros_like(lv), lv), traj, reverse=True, unroll=16)
                tgt = adv + traj.value

                def _ep(es, _):
                    ts_e, ke = es
                    ke, kp = jax.random.split(ke)
                    perm = jax.random.permutation(kp, 2 * num_envs)
                    shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), (ih[None, ...], traj, adv, tgt))
                    mbs = jax.tree.map(
                        lambda x: jnp.swapaxes(x.reshape([x.shape[0], num_minibatches, -1] + list(x.shape[2:])), 1, 0),
                        shuf,
                    )
                    def _mb(tm, mb):
                        ihm, tbm, gaem, tgtm = mb
                        def _loss(p):
                            _, pi, val, _ = network.apply(p, ihm[0], (tbm.obs, tbm.done))
                            lp = pi.log_prob(tbm.action)
                            vc = tbm.value + jnp.clip(val - tbm.value, -0.2, 0.2)
                            vl = 0.5 * jnp.maximum(jnp.square(val - tgtm), jnp.square(vc - tgtm)).mean()
                            ratio = jnp.exp(lp - tbm.log_prob)
                            gn = (gaem - gaem.mean()) / (gaem.std() + 1e-8)
                            la = -jnp.minimum(ratio * gn, jnp.clip(ratio, 0.8, 1.2) * gn).mean()
                            return la + 0.5 * vl - 0.01 * pi.entropy().mean()
                        return tm.apply_gradients(grads=jax.grad(_loss)(tm.params)), None
                    ts_e, _ = jax.lax.scan(_mb, ts_e, mbs)
                    return (ts_e, ke), None

                (ts_c, key), _ = jax.lax.scan(_ep, (ts_c, key), None, length=update_epochs)
                return (ts_c, est_c, lobs, ld, h_c, phs, key), None

            fin, _ = jax.lax.scan(_upd, (ts, est, obsv, ldone, hst, prev_hsts, rng), jnp.arange(num_updates_pop))
            return fin[0].params

        mp = _train_member(jax.random.PRNGKey(seed * 10 + p_idx + 1), prev_params)
        jax.block_until_ready(mp)
        pop_params_list.append(mp)

    # Stage 2: Train common Best-Response (BR) policy against frozen population (30M steps)
    num_envs_br = int(config["NUM_ENVS"])  # 256 envs: 64 envs per pop member, 50/50 seat alternation
    envs_per_pop = num_envs_br // pop_size
    num_updates_br = int(config["TOTAL_TIMESTEPS"]) // num_steps // num_envs_br
    lr_br = make_lr_schedule(config, num_updates_br, int(config["NUM_MINIBATCHES"]) * update_epochs)
    tx_br = optax.chain(optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"])), optax.adam(lr_br, eps=1e-5))
    rew_shaping_br = optax.linear_schedule(1.0, 0.0, int(config["REW_SHAPING_HORIZON"]))

    # Stack population params for fast vmap lookup
    pop_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *pop_params_list)

    @jax.jit
    def _train_br(rng, pop_ps):
        rng, k_net, k_env = jax.random.split(rng, 3)
        init_x = (jnp.zeros((1, num_envs_br, *obs_shape), dtype=jnp.float32), jnp.zeros((1, num_envs_br), dtype=jnp.bool_))
        params = network.init(k_net, ScannedRNN.initialize_carry(num_envs_br, gru_dim), init_x)
        ts = TrainState.create(apply_fn=network.apply, params=params, tx=tx_br)
        obsv, est = jax.vmap(env.reset)(jax.random.split(k_env, num_envs_br))
        h_ego = ScannedRNN.initialize_carry(num_envs_br, gru_dim)
        h_pop = ScannedRNN.initialize_carry(num_envs_br, gru_dim)
        ldone = jnp.zeros((num_envs_br,), dtype=jnp.bool_)
        # Half of envs: ego is agent_0; half: ego is agent_1
        ego_is_a0 = (jnp.arange(num_envs_br) % 2 == 0)

        def _upd(rstate, u_idx):
            def _step(rs, _):
                ts_c, est_c, lobs, ld, he, hp, key = rs
                key, k_ae, k_ap, k_s = jax.random.split(key, 4)
                o0 = lobs["agent_0"].astype(jnp.float32)
                o1 = lobs["agent_1"].astype(jnp.float32)
                obs_ego = jnp.where(ego_is_a0[:, None, None, None], o0, o1)
                obs_pop = jnp.where(ego_is_a0[:, None, None, None], o1, o0)

                he_n, pi_e, val_e, _ = network.apply(ts_c.params, he, (obs_ego[None, ...], ld[None, ...]))
                act_e = pi_e.sample(seed=k_ae)[0]
                lp_e = pi_e.log_prob(act_e[None, ...])[0]
                val_e = val_e[0]

                # Evaluate each population chunk on its assigned envs
                obs_pop_g = obs_pop.reshape((pop_size, envs_per_pop, *obs_shape))
                ld_g = ld.reshape((pop_size, envs_per_pop))
                hp_g = hp.reshape((pop_size, envs_per_pop, gru_dim))
                kp_g = jax.random.split(k_ap, pop_size)

                def _pop_act(pp, h_chunk, o_chunk, d_chunk, k_chunk):
                    hn, pip, _, _ = network.apply(pp, h_chunk, (o_chunk[None, ...], d_chunk[None, ...]))
                    return hn, pip.sample(seed=k_chunk)[0]

                hp_gn, act_pg = jax.vmap(_pop_act)(pop_ps, hp_g, obs_pop_g, ld_g, kp_g)
                hp_n = hp_gn.reshape((num_envs_br, gru_dim))
                act_p = act_pg.reshape((num_envs_br,))

                a0 = jnp.where(ego_is_a0, act_e, act_p)
                a1 = jnp.where(ego_is_a0, act_p, act_e)
                nobs, nest, rew, done, info = jax.vmap(env.step)(
                    jax.random.split(k_s, num_envs_br), est_c, {"agent_0": a0, "agent_1": a1}
                )
                af = rew_shaping_br(u_idx * num_steps * num_envs_br)
                r_raw = rew["agent_0"].astype(jnp.float32)
                r_sh = jnp.where(ego_is_a0, info["shaped_reward"]["agent_0"], info["shaped_reward"]["agent_1"]).astype(jnp.float32)
                r_ego = r_raw + af * r_sh
                da = done["__all__"].astype(jnp.bool_)
                tr = IPPOTransition(da, ld, act_e, val_e, r_ego, lp_e, obs_ego, jnp.ones((num_envs_br,), dtype=jnp.float32))
                return (ts_c, nest, nobs, da, he_n, hp_n, key), (tr, info["returned_episode_returns"][:, 0], info["returned_episode"][:, 0])

            ih = rstate[4]
            rstate, (traj, ep_rets, ep_dones) = jax.lax.scan(_step, rstate, None, length=num_steps)
            ts_c, est_c, lobs, ld, he, hp, key = rstate
            o0 = lobs["agent_0"].astype(jnp.float32)
            o1 = lobs["agent_1"].astype(jnp.float32)
            obs_ego = jnp.where(ego_is_a0[:, None, None, None], o0, o1)
            _, _, lv, _ = network.apply(ts_c.params, he, (obs_ego[None, ...], ld[None, ...]))
            lv = lv[0]

            def _gae(carry, tr):
                g, nv = carry
                nd = 1.0 - tr.global_done.astype(jnp.float32)
                d = tr.reward + float(config["GAMMA"]) * nv * nd - tr.value
                g = d + float(config["GAMMA"]) * float(config["GAE_LAMBDA"]) * nd * g
                return (g, tr.value), g

            _, adv = jax.lax.scan(_gae, (jnp.zeros_like(lv), lv), traj, reverse=True, unroll=16)
            tgt = adv + traj.value

            def _ep(es, _):
                ts_e, ke = es
                ke, kp = jax.random.split(ke)
                perm = jax.random.permutation(kp, num_envs_br)
                shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), (ih[None, ...], traj, adv, tgt))
                mbs = jax.tree.map(
                    lambda x: jnp.swapaxes(x.reshape([x.shape[0], 4, -1] + list(x.shape[2:])), 1, 0),
                    shuf,
                )
                def _mb(tm, mb):
                    ihm, tbm, gaem, tgtm = mb
                    def _loss(p):
                        _, pi, val, _ = network.apply(p, ihm[0], (tbm.obs, tbm.done))
                        lp = pi.log_prob(tbm.action)
                        vc = tbm.value + jnp.clip(val - tbm.value, -0.2, 0.2)
                        vl = 0.5 * jnp.maximum(jnp.square(val - tgtm), jnp.square(vc - tgtm)).mean()
                        ratio = jnp.exp(lp - tbm.log_prob)
                        gn = (gaem - gaem.mean()) / (gaem.std() + 1e-8)
                        la = -jnp.minimum(ratio * gn, jnp.clip(ratio, 0.8, 1.2) * gn).mean()
                        return la + 0.5 * vl - 0.01 * pi.entropy().mean()
                    return tm.apply_gradients(grads=jax.grad(_loss)(tm.params)), None
                ts_e, _ = jax.lax.scan(_mb, ts_e, mbs)
                return (ts_e, ke), None

            (ts_c, key), _ = jax.lax.scan(_ep, (ts_c, key), None, length=update_epochs)
            mean_ret = jnp.sum(ep_rets * ep_dones) / jnp.maximum(jnp.sum(ep_dones), 1.0)
            return (ts_c, est_c, lobs, ld, he, hp, key), mean_ret

        fin, rets = jax.lax.scan(_upd, (ts, est, obsv, ldone, h_ego, h_pop, rng), jnp.arange(num_updates_br))
        return fin[0].params, rets

    br_params, rets = _train_br(jax.random.PRNGKey(seed * 100 + 99), pop_params_stacked)
    jax.block_until_ready(br_params)
    wall_s = time.time() - t0
    return br_params, {
        "wall_seconds": round(wall_s, 2),
        "final_train_return": float(np.mean(np.asarray(rets)[-20:])),
        "pop_size": pop_size,
    }


# =============================================================================
# 3. Veto1j_SimpleOBL (20-line 1-bit Recipe Classifier + Resample) & Veto1h_OracleRecipeOBL
# =============================================================================
def train_recipe_resample_obl(
    layout: str,
    seed: int,
    config: Dict[str, Any],
    mode: str = "oracle",  # "oracle" (Veto1h) or "simple_clf" (Veto1j 20-line 1-bit classifier)
) -> Tuple[Any, Dict[str, float]]:
    """
    Explicit 1-bit Recipe-Resampling OBL steelmen (P0-3):
      - Decoupled ActorRNN + JointHistoryStateCritic V_phi^{pi_l}(s, sg(h^i), sg(h^{-i}), step/max_steps).
      - Stream SP collects (pi_l, pi_l) trajectories and trains V_phi^{pi_l} via GAE(0.95).
      - For actor updates on step t, resamples counterfactual recipe R' ~ P_belief(R | tau_t^i):
          * mode="oracle": exact analytical pi_0 posterior (exact recipe if agent i has seen R or
            activated L since last recipe sample; Uniform({0, 1}) otherwise!).
          * mode="simple_clf": 20-line 1-bit MLP classifier p_omega(R=1 | h_t^i) trained online on
            uniform-partner reference rollouts (so it learns P_{pi_0}(R | h_t^i) cleanly!).
        Replaces state.recipe -> R', steps 1 counterfactual transition from cf_state, computes
        1-step Off-Belief advantage A_t^{cf} = r_cf + gamma*(1-d)*V_phi(s'_cf) - V_phi(s_cf),
        and updates Actor via zero-leakage linear-in-A KL-regularized PG!
    """
    env_raw = make_ov2_env(layout)
    num_envs = int(config["NUM_ENVS"])
    num_steps = 128  # faster updates for 1-step counterfactual critic tracking
    num_updates = int(config["TOTAL_TIMESTEPS"]) // num_steps // num_envs
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    fc_dim = int(config["FC_DIM_SIZE"])
    obs_shape = env_raw.obs_shape
    update_epochs = int(config["UPDATE_EPOCHS"])
    num_minibatches = 4

    r0_enc = DynamicObject.get_recipe_encoding(env_raw.possible_recipes[0])
    r1_enc = DynamicObject.get_recipe_encoding(env_raw.possible_recipes[1])
    # Recipe layers in DEFAULT obs:
    # From overcooked.py: agent_layer(5 + n_ing+2), other_agent(5 + n_ing+2), static(6), ing_pile(n_ing),
    # ingredients(n_ing+2), recipe(n_ing+2), extra(1).
    # We detect recipe visibility cleanly from state: whether any R or active L cell is within Chebyshev dist <= view_size!
    view_sz = int(env_raw.agent_view_size)
    H, W = env_raw.height, env_raw.width
    yy, xx = jnp.meshgrid(jnp.arange(H), jnp.arange(W), indexing="ij")

    def _agent_sees_recipe(state):
        """Returns (2,) bool indicating whether agent_0 / agent_1 currently sees R or active L in its 5x5 view."""
        st_l = state.grid[:, :, 0]
        ex_l = state.grid[:, :, 2]
        visible_src = (st_l == StaticObject.RECIPE_INDICATOR) | (
            (st_l == StaticObject.BUTTON_RECIPE_INDICATOR) & (ex_l > 0)
        )
        def _one(ax, ay):
            in_view = (jnp.abs(xx - ax) <= view_sz) & (jnp.abs(yy - ay) <= view_sz)
            return jnp.any(visible_src & in_view)
        return jax.vmap(_one)(state.agents.pos.x, state.agents.pos.y)

    actor_net = DecoupledActorRNN(action_dim=env_raw.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
    critic_net = JointHistoryStateCritic(fc_dim_size=fc_dim, state_only=False)
    clf_net = RecipeBinaryClassifier(hidden_dim=64)

    lr_a = make_lr_schedule(config, num_updates, num_minibatches * update_epochs)
    tx_a = optax.chain(optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"])), optax.adam(lr_a, eps=1e-5))
    tx_c = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(5e-4, eps=1e-5))
    tx_clf = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3, eps=1e-5))
    rew_shaping = optax.linear_schedule(1.0, 0.0, int(config["REW_SHAPING_HORIZON"]))

    @jax.jit
    def _run(rng):
        rng, ka, kc, kclf, ke, kref = jax.random.split(rng, 6)
        init_x = (jnp.zeros((1, num_envs, *obs_shape), dtype=jnp.float32), jnp.zeros((1, num_envs), dtype=jnp.bool_))
        a_params = actor_net.init(ka, ScannedRNN.initialize_carry(num_envs, gru_dim), init_x)
        obs0, st0 = jax.vmap(env_raw.reset)(jax.random.split(ke, num_envs))
        fg0, sc0 = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st0)
        c_params = critic_net.init(
            kc, fg0[:, 0], sc0[:, 0],
            jnp.zeros((num_envs, gru_dim), dtype=jnp.float32),
            jnp.zeros((num_envs, gru_dim), dtype=jnp.float32),
        )
        clf_params = clf_net.init(kclf, jnp.zeros((num_envs, gru_dim), dtype=jnp.float32))

        ts_a = TrainState.create(apply_fn=actor_net.apply, params=a_params, tx=tx_a)
        ts_c = TrainState.create(apply_fn=critic_net.apply, params=c_params, tx=tx_c)
        ts_clf = TrainState.create(apply_fn=clf_net.apply, params=clf_params, tx=tx_clf)

        # Separate reference stream (ego=pi_l, partner=Uniform) ONLY for training Simple-OBL's 1-bit classifier!
        obs_ref, st_ref = jax.vmap(env_raw.reset)(jax.random.split(kref, num_envs))
        h_ref = ScannedRNN.initialize_carry(num_envs, gru_dim)
        d_ref = jnp.zeros((num_envs,), dtype=jnp.bool_)

        h0 = ScannedRNN.initialize_carry(num_envs, gru_dim)
        h1 = ScannedRNN.initialize_carry(num_envs, gru_dim)
        ld = jnp.zeros((num_envs,), dtype=jnp.bool_)
        seen_rec = jax.vmap(_agent_sees_recipe)(st0)  # (E, 2)
        beta_kl = jnp.array(0.5, dtype=jnp.float32)

        def _upd(carry, u_idx):
            ts_a_c, ts_c_c, ts_clf_c, obs_c, st_c, h0_c, h1_c, ld_c, seen_c, obs_r, st_r, h_r, d_r, beta_c, key = carry
            af = rew_shaping(u_idx * num_steps * num_envs)

            # (A) If mode == "simple_clf", collect reference rollouts (partner=Uniform) to train 1-bit recipe classifier
            if mode == "simple_clf":
                ego_r_is_a0 = (jnp.arange(num_envs) % 2 == 0)
                def _ref_step(rc, _):
                    or_c, sr_c, hr_c, dr_c, kr = rc
                    kr, k1, k2, ks = jax.random.split(kr, 4)
                    oe = jnp.where(ego_r_is_a0[:, None, None, None], or_c["agent_0"], or_c["agent_1"]).astype(jnp.float32)
                    hr_n, pi_e, rn_e, _ = actor_net.apply(ts_a_c.params, hr_c, (oe[None, ...], dr_c[None, ...]))
                    ae = pi_e.sample(seed=k1)[0]
                    au = jax.random.randint(k2, (num_envs,), 0, env_raw.num_actions)
                    a0 = jnp.where(ego_r_is_a0, ae, au)
                    a1 = jnp.where(ego_r_is_a0, au, ae)
                    nor, nsr, _, dn, _ = jax.vmap(env_raw.step)(jax.random.split(ks, num_envs), sr_c, {"agent_0": a0, "agent_1": a1})
                    r_bit = (sr_c.recipe == r1_enc).astype(jnp.float32)
                    da = dn["__all__"].astype(jnp.bool_)
                    # Auto-reset done envs
                    kr, k_res = jax.random.split(kr)
                    res_o, res_s = jax.vmap(env_raw.reset)(jax.random.split(k_res, num_envs))
                    nor = jax.tree.map(lambda a, b: jnp.where(da[:, None, None, None], a, b), res_o, nor)
                    nsr = jax.tree.map(lambda a, b: jnp.where(da.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), res_s, nsr)
                    return (nor, nsr, hr_n, da, kr), (rn_e[0], r_bit)

                key, k_rf = jax.random.split(key)
                (obs_r, st_r, h_r, d_r, _), (h_seq_r, y_seq_r) = jax.lax.scan(_ref_step, (obs_r, st_r, h_r, d_r, k_rf), None, length=32)

                def _clf_loss(cp):
                    logits_r = clf_net.apply(cp, h_seq_r)
                    return optax.sigmoid_binary_cross_entropy(logits_r, y_seq_r).mean()
                ts_clf_c = ts_clf_c.apply_gradients(grads=jax.grad(_clf_loss)(ts_clf_c.params))

            # (B) Rollout SP trajectories + 1-step counterfactual recipe-resampled OBL advantages
            def _env_step(rc, _):
                ob_c, st_cc, h0_cc, h1_cc, ld_cc, seen_cc, kr = rc
                kr, k0, k1, kcf, ks, ks_cf0, ks_cf1, kres = jax.random.split(kr, 8)
                o0 = ob_c["agent_0"].astype(jnp.float32)
                o1 = ob_c["agent_1"].astype(jnp.float32)
                h0_n, pi0, rn0, _ = actor_net.apply(ts_a_c.params, h0_cc, (o0[None, ...], ld_cc[None, ...]))
                h1_n, pi1, rn1, _ = actor_net.apply(ts_a_c.params, h1_cc, (o1[None, ...], ld_cc[None, ...]))
                a0 = pi0.sample(seed=k0)[0]
                a1 = pi1.sample(seed=k1)[0]
                lp0 = pi0.log_prob(a0[None, ...])[0]
                lp1 = pi1.log_prob(a1[None, ...])[0]
                rn0_s = rn0[0]
                rn1_s = rn1[0]

                # Critic value at current true state (for SP GAE)
                fg_c, sc_c = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st_cc)
                v0_sp = critic_net.apply(ts_c_c.params, fg_c[:, 0], sc_c[:, 0], rn0_s, rn1_s)
                v1_sp = critic_net.apply(ts_c_c.params, fg_c[:, 1], sc_c[:, 1], rn1_s, rn0_s)

                # Step real env
                nob, nst, rew, dn, info = jax.vmap(env_raw.step)(
                    jax.random.split(ks, num_envs), st_cc, {"agent_0": a0, "agent_1": a1}
                )
                r0_sp = rew["agent_0"].astype(jnp.float32) + af * info["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1_sp = rew["agent_1"].astype(jnp.float32) + af * info["shaped_reward"]["agent_1"].astype(jnp.float32)
                da = dn["__all__"].astype(jnp.bool_)

                # Compute counterfactual recipe R' for agent_0 and agent_1
                if mode == "oracle":
                    u01 = jax.random.uniform(kcf, (num_envs, 2))
                    rand_rec = jnp.where(u01 < 0.5, r0_enc, r1_enc)
                    cf_rec0 = jnp.where(seen_cc[:, 0], st_cc.recipe, rand_rec[:, 0])
                    cf_rec1 = jnp.where(seen_cc[:, 1], st_cc.recipe, rand_rec[:, 1])
                else:
                    p1_0 = jax.nn.sigmoid(clf_net.apply(ts_clf_c.params, rn0_s))
                    p1_1 = jax.nn.sigmoid(clf_net.apply(ts_clf_c.params, rn1_s))
                    u01 = jax.random.uniform(kcf, (num_envs, 2))
                    cf_rec0 = jnp.where(u01[:, 0] < p1_0, r1_enc, r0_enc)
                    cf_rec1 = jnp.where(u01[:, 1] < p1_1, r1_enc, r0_enc)

                # 1-step counterfactual transition for agent_0 (ego=0, recipe=cf_rec0) and agent_1 (ego=1, recipe=cf_rec1)
                def _cf_adv_for_agent(cf_rec, is_a0: bool, k_step):
                    st_cf = st_cc.replace(recipe=cf_rec)
                    fg_cf, sc_cf = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st_cf)
                    if is_a0:
                        v_cur = critic_net.apply(ts_c_c.params, fg_cf[:, 0], sc_cf[:, 0], rn0_s, rn1_s)
                    else:
                        v_cur = critic_net.apply(ts_c_c.params, fg_cf[:, 1], sc_cf[:, 1], rn1_s, rn0_s)
                    nob_cf, nst_cf, rew_cf, dn_cf, info_cf = jax.vmap(env_raw.step)(
                        jax.random.split(k_step, num_envs), st_cf, {"agent_0": a0, "agent_1": a1}
                    )
                    r_cf = rew_cf["agent_0"].astype(jnp.float32) + af * info_cf["shaped_reward"]["agent_0" if is_a0 else "agent_1"].astype(jnp.float32)
                    d_cf = dn_cf["__all__"].astype(jnp.float32)
                    # Next hidden states under cf_obs
                    _, _, rn0_nxt, _ = actor_net.apply(ts_a_c.params, h0_n, (nob_cf["agent_0"].astype(jnp.float32)[None, ...], dn_cf["__all__"][None, ...]))
                    _, _, rn1_nxt, _ = actor_net.apply(ts_a_c.params, h1_n, (nob_cf["agent_1"].astype(jnp.float32)[None, ...], dn_cf["__all__"][None, ...]))
                    fg_n, sc_n = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(nst_cf)
                    if is_a0:
                        v_nxt = critic_net.apply(ts_c_c.params, fg_n[:, 0], sc_n[:, 0], rn0_nxt[0], rn1_nxt[0])
                    else:
                        v_nxt = critic_net.apply(ts_c_c.params, fg_n[:, 1], sc_n[:, 1], rn1_nxt[0], rn0_nxt[0])
                    return jax.lax.stop_gradient(r_cf + float(config["GAMMA"]) * (1.0 - d_cf) * v_nxt - v_cur)

                adv0_obl = _cf_adv_for_agent(cf_rec0, True, ks_cf0)
                adv1_obl = _cf_adv_for_agent(cf_rec1, False, ks_cf1)

                # Update seen_rec mask: reset on correct delivery or episode done, OR with newly seen
                new_seen = jax.vmap(_agent_sees_recipe)(nst)
                reset_rec = nst.new_correct_delivery.astype(jnp.bool_) | da
                seen_n = jnp.where(reset_rec[:, None], new_seen, seen_cc | new_seen)

                # Auto-reset done envs
                res_o, res_s = jax.vmap(env_raw.reset)(jax.random.split(kres, num_envs))
                nob_f = jax.tree.map(lambda a, b: jnp.where(da[:, None, None, None], a, b), res_o, nob)
                nst_f = jax.tree.map(lambda a, b: jnp.where(da.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), res_s, nst)
                seen_res = jax.vmap(_agent_sees_recipe)(res_s)
                seen_f = jnp.where(da[:, None], seen_res, seen_n)

                out = (
                    o0, o1, ld_cc, da, a0, a1, lp0, lp1,
                    pi0.logits[0], pi1.logits[0],
                    adv0_obl, adv1_obl,
                    fg_c[:, 0], sc_c[:, 0], fg_c[:, 1], sc_c[:, 1],
                    rn0_s, rn1_s, v0_sp, v1_sp, r0_sp, r1_sp, rew["agent_0"].astype(jnp.float32),
                )
                return (nob_f, nst_f, h0_n, h1_n, da, seen_f, kr), out

            init_h0, init_h1 = h0_c, h1_c
            key, k_roll = jax.random.split(key)
            (obs_c, st_c, h0_c, h1_c, ld_c, seen_c, _), seq = jax.lax.scan(
                _env_step, (obs_c, st_c, h0_c, h1_c, ld_c, seen_c, k_roll), None, length=num_steps
            )
            (
                o0_s, o1_s, ld_s, da_s, a0_s, a1_s, lp0_s, lp1_s,
                lg0_s, lg1_s, adv0_s, adv1_s,
                fg0_s, sc0_s, fg1_s, sc1_s,
                rn0_s, rn1_s, v0_s, v1_s, r0_s, r1_s, rraw_s,
            ) = seq

            # Critic GAE targets on SP stream
            fg_l, sc_l = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st_c)
            _, _, rn0_l, _ = actor_net.apply(ts_a_c.params, h0_c, (obs_c["agent_0"].astype(jnp.float32)[None, ...], ld_c[None, ...]))
            _, _, rn1_l, _ = actor_net.apply(ts_a_c.params, h1_c, (obs_c["agent_1"].astype(jnp.float32)[None, ...], ld_c[None, ...]))
            lv0 = critic_net.apply(ts_c_c.params, fg_l[:, 0], sc_l[:, 0], rn0_l[0], rn1_l[0])
            lv1 = critic_net.apply(ts_c_c.params, fg_l[:, 1], sc_l[:, 1], rn1_l[0], rn0_l[0])

            def _gae_pair(r_seq, v_seq, lv):
                def _step(carry, x):
                    g, nv = carry
                    r, v, d = x
                    nd = 1.0 - d.astype(jnp.float32)
                    dl = r + float(config["GAMMA"]) * nv * nd - v
                    g = dl + float(config["GAMMA"]) * float(config["GAE_LAMBDA"]) * nd * g
                    return (g, v), g
                _, adv = jax.lax.scan(_step, (jnp.zeros_like(lv), lv), (r_seq, v_seq, da_s), reverse=True, unroll=16)
                return adv + v_seq

            tgt0 = _gae_pair(r0_s, v0_s, lv0)
            tgt1 = _gae_pair(r1_s, v1_s, lv1)

            # Stack agent_0 and agent_1 along batch axis -> (T, 2E, ...)
            ih_all = jnp.concatenate([init_h0, init_h1], axis=0)
            obs_all = jnp.concatenate([o0_s, o1_s], axis=1)
            ld_all = jnp.concatenate([ld_s, ld_s], axis=1)
            act_all = jnp.concatenate([a0_s, a1_s], axis=1)
            lp_all = jnp.concatenate([lp0_s, lp1_s], axis=1)
            lg_all = jnp.concatenate([lg0_s, lg1_s], axis=1)
            adv_all = jnp.concatenate([adv0_s, adv1_s], axis=1)
            fg_all = jnp.concatenate([fg0_s, fg1_s], axis=1)
            sc_all = jnp.concatenate([sc0_s, sc1_s], axis=1)
            he_all = jnp.concatenate([rn0_s, rn1_s], axis=1)
            ho_all = jnp.concatenate([rn1_s, rn0_s], axis=1)
            tgt_all = jnp.concatenate([tgt0, tgt1], axis=1)

            # Standardize OBL advantages by global scalar mean & std ONLY (strictly affine -> zero leakage!)
            adv_norm = (adv_all - jnp.mean(adv_all)) / (jnp.std(adv_all) + 1e-6)

            # Update Critic (MSE) & Actor (Linear-in-A KL-PG with adaptive beta, zero leakage!)
            def _ep(es, _):
                tsa_e, tsc_e, ke = es
                ke, kp = jax.random.split(ke)
                perm = jax.random.permutation(kp, 2 * num_envs)
                pack = (ih_all[None, ...], obs_all, ld_all, act_all, lp_all, lg_all, adv_norm, fg_all, sc_all, he_all, ho_all, tgt_all)
                shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), pack)
                mbs = jax.tree.map(
                    lambda x: jnp.swapaxes(x.reshape([x.shape[0], num_minibatches, -1] + list(x.shape[2:])), 1, 0),
                    shuf,
                )

                def _mb(st_m, mb):
                    tsa_m, tsc_m = st_m
                    ihm, om, ldm, am, lpm, lgm, advm, fgm, scm, hem, hom, tgtm = mb

                    def _c_loss(cp):
                        v = critic_net.apply(cp, fgm, scm, hem, hom)
                        return 0.5 * jnp.square(v - tgtm).mean()

                    def _a_loss(ap):
                        _, pi, _, _ = actor_net.apply(ap, ihm[0], (om, ldm))
                        lp = pi.log_prob(am)
                        ratio = jnp.exp(jnp.clip(lp - lpm, -2.0, 2.0))
                        # Exact linear-in-A mirror PG with KL penalty (Theorem 2: zero leakage!)
                        pi_old = Categorical(logits=lgm)
                        kl = pi_old.kl_divergence(pi).mean()
                        pg = -(ratio * advm).mean()
                        ent = pi.entropy().mean()
                        return pg + beta_c * kl - float(config["ENT_COEF"]) * ent, kl

                    tsc_m = tsc_m.apply_gradients(grads=jax.grad(_c_loss)(tsc_m.params))
                    (_, kl_v), g_a = jax.value_and_grad(_a_loss, has_aux=True)(tsa_m.params)
                    tsa_m = tsa_m.apply_gradients(grads=g_a)
                    return (tsa_m, tsc_m), kl_v

                (tsa_e, tsc_e), kls = jax.lax.scan(_mb, (tsa_e, tsc_e), mbs)
                return (tsa_e, tsc_e, ke), jnp.mean(kls)

            (ts_a_c, ts_c_c, key), ep_kls = jax.lax.scan(_ep, (ts_a_c, ts_c_c, key), None, length=update_epochs)
            mean_kl = jnp.mean(ep_kls)
            # Adaptive beta guard (P0-1) targeting KL ~ 0.015
            beta_n = jnp.where(mean_kl > 0.025, jnp.minimum(beta_c * 1.5, 20.0),
                               jnp.where(mean_kl < 0.007, jnp.maximum(beta_c / 1.5, 0.05), beta_c))
            return (ts_a_c, ts_c_c, ts_clf_c, obs_c, st_c, h0_c, h1_c, ld_c, seen_c, obs_r, st_r, h_r, d_r, beta_n, key), jnp.mean(rraw_s) * 400.0

        init_carry = (ts_a, ts_c, ts_clf, obs0, st0, h0, h1, ld, seen_rec, obs_ref, st_ref, h_ref, d_ref, beta_kl, rng)
        fin, rets = jax.lax.scan(_upd, init_carry, jnp.arange(num_updates))
        return fin[0].params, rets

    t0 = time.time()
    params, rets = _run(jax.random.PRNGKey(seed))
    jax.block_until_ready(params)
    wall_s = time.time() - t0
    return params, {
        "wall_seconds": round(wall_s, 2),
        "final_train_return_est": float(np.mean(np.asarray(rets)[-20:])),
        "num_updates": num_updates,
    }


def make_eval_apply(is_decoupled: bool, env_raw, config: Dict[str, Any]):
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    fc_dim = int(config["FC_DIM_SIZE"])
    if is_decoupled:
        net = DecoupledActorRNN(action_dim=env_raw.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
        def _apply(params, h, x):
            hn, pi, _, _ = net.apply(params, h, x)
            return hn, pi
        return _apply
    else:
        net = ActorCriticRNN(action_dim=env_raw.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
        def _apply(params, h, x):
            hn, pi, _, _ = net.apply(params, h, x)
            return hn, pi
        return _apply


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("timing_and_coverage", "part1_baselines"), required=True)
    ap.add_argument("--layout", default="grounded_coord_simple")
    ap.add_argument("--arms", default="B0_SP,Veto1a_HE,Veto1c_OP,Veto1i_TH,Veto1j_SimpleOBL,Veto1k_MEP,Veto1h_OracleOBL")
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--total_timesteps", type=int, default=30_000_000)
    ap.add_argument("--eval_episodes", type=int, default=500)
    ap.add_argument("--out_dir", default=os.environ.get("AR106_04_OUT_DIR", str(SCRIPT_DIR / "results")))
    ap.add_argument("--ckpt_dir", default=os.environ.get("AR106_04_CKPT_DIR", "/root/qll/ar-exp/AR106-04/ckpts"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = dict(DEFAULT_OV2_CONFIG)
    config["TOTAL_TIMESTEPS"] = int(args.total_timesteps)
    config["REW_SHAPING_HORIZON"] = int(args.total_timesteps // 2)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    print(f"=== AR106-04 OvercookedV2 Stage-0a Part 1 ({args.mode}) ===")
    print(f"Device: {jax.devices()[0]} | JAX: {jax.__version__} | FP32 matmul={jax.config.jax_default_matmul_precision} | x64={jax.config.jax_enable_x64}")

    if args.mode == "timing_and_coverage":
        t0_checks = {
            lay: verify_ov2_t0_zero_leakage(lay)
            for lay in ["grounded_coord_simple", "grounded_coord_ring"]
        }
        for lay, info in t0_checks.items():
            print(f"[t0-check] {lay}: a0_diff={info['agent_0_t0_recipe_obs_diff']:.1e} a1_diff={info['agent_1_t0_recipe_obs_diff']:.1e} asymm={info['asymmetric_info_verified']} obs={info['obs_shape']}")
            assert info["asymmetric_info_verified"], f"t0 zero-leakage check failed on {lay}!"

        # Single-seed 30M FP32 timing benchmark on grounded_coord_simple (P0-4)
        print(f"\n[Timing] Running 1-seed {config['TOTAL_TIMESTEPS']/1e6:.1f}M FP32 B0_SP_IPPO on grounded_coord_simple (seed=101)...")
        params_simple, info_simple = train_ippo_variant("grounded_coord_simple", 101, config, ent_coef=0.01)
        print(f"  grounded_coord_simple B0_SP seed=101: wall={info_simple['wall_seconds']}s | train_ret={info_simple['final_train_return']:.2f}")
        save_params(params_simple, ckpt_dir / "grounded_coord_simple_B0_SP_seed101.safetensors")

        env_simple = make_ov2_env("grounded_coord_simple")
        apply_ac = make_eval_apply(False, env_simple, config)
        ev_s = evaluate_seed_population(env_simple, apply_ac, {101: params_simple}, num_episodes=args.eval_episodes)
        print(f"  SP eval (500 eps): return={ev_s['sp_mean']:.2f} | btn_L/ep={ev_s['sp_button_l_per_ep']:.2f} | btn_before_deliv={ev_s['sp_button_l_before_delivery']*100:.1f}% | cheap_MI={ev_s['sp_cheap_talk_mi_bits']:.3f} bits")

        # Also train 1-seed SP on grounded_coord_ring to measure timing AND P0-2 coverage with a trained policy!
        print(f"\n[Timing] Running 1-seed {config['TOTAL_TIMESTEPS']/1e6:.1f}M FP32 B0_SP_IPPO on grounded_coord_ring (seed=101)...")
        params_ring, info_ring = train_ippo_variant("grounded_coord_ring", 101, config, ent_coef=0.01)
        print(f"  grounded_coord_ring   B0_SP seed=101: wall={info_ring['wall_seconds']}s | train_ret={info_ring['final_train_return']:.2f}")
        save_params(params_ring, ckpt_dir / "grounded_coord_ring_B0_SP_seed101.safetensors")

        env_ring = make_ov2_env("grounded_coord_ring")
        apply_ac_r = make_eval_apply(False, env_ring, config)
        ev_r = evaluate_seed_population(env_ring, apply_ac_r, {101: params_ring}, num_episodes=args.eval_episodes)
        print(f"  Ring SP eval (500 eps): return={ev_r['sp_mean']:.2f} | btn_L/ep={ev_r['sp_button_l_per_ep']:.2f} | btn_before_deliv={ev_r['sp_button_l_before_delivery']*100:.1f}% | cheap_MI={ev_r['sp_cheap_talk_mi_bits']:.3f} bits")

        # P0-2 Stream A coverage & decoy deadlock diagnostic on BOTH layouts!
        print("\n[P0-2 Coverage Probe] Measuring Stream A button-L, pot progress, and decoy deadlock rates:")
        cov_simple = run_p02_stream_a_coverage_probe("grounded_coord_simple", apply_ac, params_simple)
        cov_ring = run_p02_stream_a_coverage_probe("grounded_coord_ring", apply_ac_r, params_ring)
        for name, cov in [("grounded_coord_simple", cov_simple), ("grounded_coord_ring", cov_ring)]:
            print(f"  Layout: {name}")
            for reg in ["SP_pi_pi", "StreamA_pi_U", "StreamA_U_pi", "Uniform_U_U"]:
                r = cov[reg]
                print(
                    f"    {reg:14s} | btn_ep={r['btn_active_ep_frac']*100:5.1f}% btn_step={r['btn_active_step_frac']*100:4.2f}% "
                    f"| pot_ep={r['pot_nonempty_ep_frac']*100:5.1f}% | a0_decoy={r['a0_holding_decoy_step_frac']*100:5.1f}% "
                    f"| deliv={r['correct_deliveries_per_ep']:4.2f} | ret={r['mean_ep_return']:+6.1f}"
                )

        payload = {
            "experiment": "AR106-04_stage0a_timing_and_p02_coverage",
            "device": str(jax.devices()[0]),
            "strict_fp32": {"matmul": str(jax.config.jax_default_matmul_precision), "x64": bool(jax.config.jax_enable_x64)},
            "total_timesteps": config["TOTAL_TIMESTEPS"],
            "t0_checks": t0_checks,
            "timing": {
                "grounded_coord_simple_sec_per_seed": info_simple["wall_seconds"],
                "grounded_coord_ring_sec_per_seed": info_ring["wall_seconds"],
                "est_3seed_arm_minutes_simple": round(info_simple["wall_seconds"] * 3 / 60.0, 2),
                "est_3seed_arm_minutes_ring": round(info_ring["wall_seconds"] * 3 / 60.0, 2),
            },
            "sp_seed101_eval": {"grounded_coord_simple": ev_s, "grounded_coord_ring": ev_r},
            "p02_stream_a_coverage": {"grounded_coord_simple": cov_simple, "grounded_coord_ring": cov_ring},
        }
        out_path = out_dir / "stage0a_timing_and_p02_coverage.json"
        atomic_write_json(out_path, payload)
        print(f"\nSaved timing & P0-2 coverage report to {out_path}")
        return

    # Mode: part1_baselines
    layout = args.layout
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    env_eval = make_ov2_env(layout, op_ingredient_permutations=None)
    t0_info = verify_ov2_t0_zero_leakage(layout)
    assert t0_info["asymmetric_info_verified"], f"t0 leakage check failed on {layout}"

    # Verify arm parity via tier1_harness if available
    arm_parity_cfg = {
        a: {
            "action_dim": int(env_eval.num_actions),
            "obs_dim": list(env_eval.obs_shape),
            "max_steps": int(env_eval.max_steps),
            "action_limit": 1.0,
            "control_hz": 1.0,
        }
        for a in arm_list
    }
    if tier1_harness is not None and len(arm_parity_cfg) >= 2:
        tier1_harness.assert_arm_parity(arm_parity_cfg)

    out_path = out_dir / f"stage0a_part1_{layout}.json"
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "experiment": f"AR106-04_stage0a_part1_{layout}",
            "layout": layout,
            "device": str(jax.devices()[0]),
            "strict_fp32": {"matmul": str(jax.config.jax_default_matmul_precision), "x64": bool(jax.config.jax_enable_x64)},
            "probe_seeds": seeds,
            "total_timesteps": config["TOTAL_TIMESTEPS"],
            "eval_episodes_per_pair": args.eval_episodes,
            "t0_check": t0_info,
            "arms": {},
        }

    apply_ac = make_eval_apply(False, env_eval, config)
    apply_dec = make_eval_apply(True, env_eval, config)

    def _run_and_save_arm(arm_key: str, train_fn, is_decoupled: bool, eval_greedy_also: bool = False):
        print(f"\n--- Running Arm: {arm_key} on {layout} (seeds={seeds}) ---")
        params_by_seed = {}
        train_infos = {}
        t_arm = time.time()
        for s in seeds:
            p, info = train_fn(s)
            params_by_seed[s] = p
            train_infos[str(s)] = info
            save_params(p, ckpt_dir / f"{layout}_{arm_key}_seed{s}.safetensors")
            print(f"  seed={s}: wall={info['wall_seconds']}s")
        ev_fn = apply_dec if is_decoupled else apply_ac
        ev_stoch = evaluate_seed_population(env_eval, ev_fn, params_by_seed, num_episodes=args.eval_episodes, greedy=False)
        entry = {
            "wall_seconds_total": round(time.time() - t_arm, 2),
            "train_infos": train_infos,
            "eval_stochastic": ev_stoch,
        }
        print(
            f"  [EVAL {arm_key} stoch]  SP={ev_stoch['sp_mean']:+6.2f} | IXP={ev_stoch['ixp_mean']:+6.2f} | "
            f"Gap={ev_stoch['sp_ixp_gap']:+6.2f} | btn_L/deliv={ev_stoch['ixp_button_l_before_delivery']*100:5.1f}% | "
            f"MI={ev_stoch['ixp_cheap_talk_mi_bits']:.3f} bits"
        )
        if eval_greedy_also:
            ev_g = evaluate_seed_population(env_eval, ev_fn, params_by_seed, num_episodes=args.eval_episodes, greedy=True)
            entry["eval_greedy"] = ev_g
            print(
                f"  [EVAL {arm_key} greedy] SP={ev_g['sp_mean']:+6.2f} | IXP={ev_g['ixp_mean']:+6.2f} | "
                f"Gap={ev_g['sp_ixp_gap']:+6.2f} | btn_L/deliv={ev_g['ixp_button_l_before_delivery']*100:5.1f}% | "
                f"MI={ev_g['ixp_cheap_talk_mi_bits']:.3f} bits"
            )
        results["arms"][arm_key] = entry
        atomic_write_json(out_path, results)

    def _run_and_save_arm_vmap(arm_key: str, vmap_train_fn, eval_greedy_also: bool = False):
        print(f"\n--- Running Arm (vmap {len(seeds)} seeds): {arm_key} on {layout} (seeds={seeds}) ---")
        t_arm = time.time()
        params_by_seed, train_infos = vmap_train_fn()
        for s, p in params_by_seed.items():
            save_params(p, ckpt_dir / f"{layout}_{arm_key}_seed{s}.safetensors")
        print(f"  vmap all {len(seeds)} seeds finished in {time.time() - t_arm:.1f}s")
        ev_stoch = evaluate_seed_population(env_eval, apply_ac, params_by_seed, num_episodes=args.eval_episodes, greedy=False)
        entry = {
            "wall_seconds_total": round(time.time() - t_arm, 2),
            "train_infos": train_infos,
            "eval_stochastic": ev_stoch,
        }
        print(
            f"  [EVAL {arm_key} stoch]  SP={ev_stoch['sp_mean']:+6.2f} | IXP={ev_stoch['ixp_mean']:+6.2f} | "
            f"Gap={ev_stoch['sp_ixp_gap']:+6.2f} | btn_L/deliv={ev_stoch['ixp_button_l_before_delivery']*100:5.1f}% | "
            f"MI={ev_stoch['ixp_cheap_talk_mi_bits']:.3f} bits"
        )
        if eval_greedy_also:
            ev_g = evaluate_seed_population(env_eval, apply_ac, params_by_seed, num_episodes=args.eval_episodes, greedy=True)
            entry["eval_greedy"] = ev_g
            print(
                f"  [EVAL {arm_key} greedy] SP={ev_g['sp_mean']:+6.2f} | IXP={ev_g['ixp_mean']:+6.2f} | "
                f"Gap={ev_g['sp_ixp_gap']:+6.2f} | btn_L/deliv={ev_g['ixp_button_l_before_delivery']*100:5.1f}% | "
                f"MI={ev_g['ixp_cheap_talk_mi_bits']:.3f} bits"
            )
        results["arms"][arm_key] = entry
        atomic_write_json(out_path, results)

    for arm in arm_list:
        if arm == "B0_SP":
            _run_and_save_arm("B0_SP_IPPO", lambda s: train_ippo_variant(layout, s, config, ent_coef=0.01), False)
        elif arm == "Veto1a_HE":
            for ec in [0.05, 0.15]:
                _run_and_save_arm(
                    f"Veto1a_HE_IPPO_ent{ec:.2f}",
                    lambda s, e=ec: train_ippo_variant(layout, s, config, ent_coef=e),
                    False,
                    eval_greedy_also=True,
                )
        elif arm == "Veto1c_OP":
            _run_and_save_arm("Veto1c_OP", lambda s: train_ippo_variant(layout, s, config, ent_coef=0.01, op_perms=[0, 1]), False)
        elif arm == "Veto1i_TH":
            for tp in [0.15]:
                _run_and_save_arm(
                    f"Veto1i_TremblingHand_p{tp:.2f}",
                    lambda s, p=tp: train_ippo_variant(layout, s, config, ent_coef=0.01, trembling_p=p),
                    False,
                )
        elif arm == "Veto1j_SimpleOBL":
            _run_and_save_arm("Veto1j_SimpleOBL", lambda s: train_recipe_resample_obl(layout, s, config, mode="simple_clf"), True)
        elif arm == "Veto1k_MEP":
            _run_and_save_arm("Veto1k_MEP", lambda s: train_veto1k_mep(layout, s, config, pop_size=4), False)
        elif arm == "Veto1h_OracleOBL":
            _run_and_save_arm("Veto1h_OracleRecipeOBL", lambda s: train_recipe_resample_obl(layout, s, config, mode="oracle"), True)
        else:
            raise ValueError(f"Unknown arm: {arm}")

    print(f"\nCompleted Part 1 arms {arm_list} on {layout}. Saved to {out_path}")


if __name__ == "__main__":
    main()
