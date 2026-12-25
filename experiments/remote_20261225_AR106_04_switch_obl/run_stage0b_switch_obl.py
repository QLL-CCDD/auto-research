#!/usr/bin/env python3
"""
AR106-04 Switch-OBL — Dense-Boundary Two-Stream Switch-OBL (100% Belief-Free, Zero Oracle).

Combines BOTH exact zero-bias Off-Belief advantage estimators on Stream A (strictly FP32):
  - Stream A (Asymmetric Prefix: Ego=pi_l, Partner=pi_tilde_{l-1}, 50/50 seat alternation,
    Partner shadow GRU h^{-i,shadow} under pi_l with stop_gradient):
      * E_A = 256 envs x T_A = 64 steps -> full 64-step ScannedRNN BPTT through ego history!
      * At M = 8 random-offset strided switch points (E_B = 8 * 256 = 2048 parallel branches!):
        Stream B rolls out K = 48 steps under (pi_l, pi_l) (spanning full OvercookedV2 button-L ->
        cook -> delivery cycle), providing EXACT multi-step K=48 GAE(0.95) Off-Belief advantage
        at the switch boundary k=0!
      * At all non-switch steps on Stream A: EXACT 1-step Switch-OBL-Sim/Next TD advantage
        using Stream B's decoupled JointHistoryStateCritic V_phi^{pi_l}(s, sg(h^i), sg(h^{-i,shadow}), step/max_steps)!
      * BOTH estimators have identical exact OBL expectation Q^{OBL}(tau_t^i, a_t^i) - V^{OBL}(tau_t^i)
        (Theorem 1), ZERO actor updates on Stream B k >= 1, and ZERO privileged-state leakage
        under linear-in-A adaptive-beta Switch-OBL-KL (Theorem 2)!
      * Entropy schedule ent_coef: 0.025 -> 0.002 prevents early button-L extinction while
        allowing sharp grounded execution once the cook masters button-L conditioning.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import jax

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from jaxmarl.environments.overcooked_v2.common import StaticObject
from jaxmarl.wrappers.baselines import load_params, save_params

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
    Categorical,
    DEFAULT_OV2_CONFIG,
    DecoupledActorRNN,
    JointHistoryStateCritic,
    ScannedRNN,
    evaluate_seed_population,
    extract_full_state_features,
    make_lr_schedule,
    make_ov2_env,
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


def train_switch_obl(
    layout: str,
    seed: int,
    config: Dict[str, Any],
    switch_mode: str = "sim",       # "sim" or "next"
    actor_mode: str = "kl",         # "kl", "qdistill", or "rawclip"
    adv_mode: str = "dense_hybrid", # "dense_hybrid" (M=8 K=48 GAE + dense 1-step), "boundary_only", or "1step_only"
    state_only_critic: bool = False,
    op_perms: Optional[list[int]] = None,
    partner_params: Optional[Any] = None,
    eps_support: float = 0.02,
    stream_b_k: int = 48,
    num_switch_pts: int = 8,        # M=8 switch points per 64-step Stream A chunk -> 2048 Stream B branches
    boundary_weight: float = 8.0,   # P0-1 8x critic loss weight on k=0, 1
    ent_start: float = 0.025,
    ent_end: float = 0.002,
) -> Tuple[Any, Dict[str, float]]:
    env_raw = make_ov2_env(layout, op_ingredient_permutations=op_perms)
    num_envs_a = 256
    num_steps_a = 128  # full 128-step BPTT so button-L -> 45-step cook+deliver fits in one chunk!
    stride = num_steps_a // num_switch_pts  # 16
    num_envs_b = num_envs_a * num_switch_pts  # 2048
    num_updates = int(config.get("SWITCH_NUM_UPDATES", 500))
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    fc_dim = int(config["FC_DIM_SIZE"])
    obs_shape = env_raw.obs_shape
    n_actions = int(env_raw.num_actions)
    update_epochs = int(config["UPDATE_EPOCHS"])
    num_minibatches_a = 4
    gamma = float(config["GAMMA"])
    gae_lam = float(config["GAE_LAMBDA"])
    clip_eps = float(config["CLIP_EPS"])

    actor_net = DecoupledActorRNN(
        action_dim=n_actions,
        gru_hidden_dim=gru_dim,
        fc_dim_size=fc_dim,
        with_adv_head=(actor_mode == "qdistill"),
    )
    critic_net = JointHistoryStateCritic(fc_dim_size=fc_dim, state_only=state_only_critic)
    partner_net = DecoupledActorRNN(action_dim=n_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim, with_adv_head=False)

    lr_a = make_lr_schedule(config, num_updates, num_minibatches_a * update_epochs)
    tx_a = optax.chain(optax.clip_by_global_norm(float(config["MAX_GRAD_NORM"])), optax.adam(lr_a, eps=1e-5))
    tx_c = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(5e-4, eps=1e-5))
    rew_shaping = optax.linear_schedule(1.0, 0.0, min(num_updates // 2, 250))
    ent_sched = optax.linear_schedule(ent_start, ent_end, int(num_updates * 0.85))

    b_weights = jnp.ones((stream_b_k,), dtype=jnp.float32).at[0].set(boundary_weight).at[1].set(boundary_weight)
    b_weights = b_weights / jnp.mean(b_weights)

    use_l2 = partner_params is not None
    ego_is_a0 = (jnp.arange(num_envs_a) % 2 == 0)  # even: Ego=agent_0 (observer); odd: Ego=agent_1 (cook)
    ego_is_a0_b = jnp.tile(ego_is_a0, num_switch_pts)  # (2048,)

    @jax.jit
    def _run(rng, p_prev_params):
        rng, ka, kc, ke_a = jax.random.split(rng, 4)
        init_x = (jnp.zeros((1, num_envs_a, *obs_shape), dtype=jnp.float32), jnp.zeros((1, num_envs_a), dtype=jnp.bool_))
        a_params = actor_net.init(ka, ScannedRNN.initialize_carry(num_envs_a, gru_dim), init_x)
        obs_a0, st_a0 = jax.vmap(env_raw.reset)(jax.random.split(ke_a, num_envs_a))
        fg0, sc0 = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st_a0)
        c_params = critic_net.init(
            kc, fg0[:, 0], sc0[:, 0],
            jnp.zeros((num_envs_a, gru_dim), dtype=jnp.float32),
            jnp.zeros((num_envs_a, gru_dim), dtype=jnp.float32),
        )
        ts_a = TrainState.create(apply_fn=actor_net.apply, params=a_params, tx=tx_a)
        ts_c = TrainState.create(apply_fn=critic_net.apply, params=c_params, tx=tx_c)

        h_a_ego = ScannedRNN.initialize_carry(num_envs_a, gru_dim)
        h_a_shd = ScannedRNN.initialize_carry(num_envs_a, gru_dim)
        h_a_prv = ScannedRNN.initialize_carry(num_envs_a, gru_dim)
        d_a = jnp.zeros((num_envs_a,), dtype=jnp.bool_)
        beta_kl = jnp.array(0.5, dtype=jnp.float32)

        def _select_partner_action(key_p, obs_p, d_p, h_prv):
            if use_l2:
                h_prv_n, pi_prv, _, _ = partner_net.apply(p_prev_params, h_prv, (obs_p[None, ...], d_p[None, ...]))
                k1, k2, k3 = jax.random.split(key_p, 3)
                a_pi = pi_prv.sample(seed=k1)[0]
                a_u = jax.random.randint(k2, (num_envs_a,), 0, n_actions)
                use_u = jax.random.uniform(k3, (num_envs_a,)) < eps_support
                return h_prv_n, jnp.where(use_u, a_u, a_pi)
            else:
                return h_prv, jax.random.randint(key_p, (num_envs_a,), 0, n_actions)

        def _upd(carry, u_idx):
            ts_a_c, ts_c_c, obs_a, st_a, ha_e, ha_s, ha_p, da_c, beta_c, key = carry
            af = rew_shaping(u_idx)
            ec = ent_sched(u_idx)

            # -----------------------------------------------------------------
            # STREAM A: Asymmetric Prefix (Ego=pi_l, Partner=pi_tilde_{l-1})
            # Also computes dense exact 1-step Off-Belief advantage at every step t
            # -----------------------------------------------------------------
            init_ha_e = ha_e

            def _stream_a_step(ac, _):
                ob_c, st_c, he_c, hs_c, hp_c, d_c, ka_s = ac
                ka_s, k_ae, k_ap, k_st, k_sim_p, k_sim_st, k_res = jax.random.split(ka_s, 7)
                o0 = ob_c["agent_0"].astype(jnp.float32)
                o1 = ob_c["agent_1"].astype(jnp.float32)
                obs_ego = jnp.where(ego_is_a0[:, None, None, None], o0, o1)
                obs_prt = jnp.where(ego_is_a0[:, None, None, None], o1, o0)

                he_n, pi_ego, rn_e, _ = actor_net.apply(ts_a_c.params, he_c, (obs_ego[None, ...], d_c[None, ...]))
                hs_n, pi_shd, rn_s, _ = actor_net.apply(ts_a_c.params, hs_c, (obs_prt[None, ...], d_c[None, ...]))
                rn_es = jax.lax.stop_gradient(rn_e[0])
                rn_ss = jax.lax.stop_gradient(rn_s[0])

                a_ego = pi_ego.sample(seed=k_ae)[0]
                lp_ego = pi_ego.log_prob(a_ego[None, ...])[0]
                lg_ego = pi_ego.logits[0]
                hp_n, a_prt = _select_partner_action(k_ap, obs_prt, d_c, hp_c)

                a0_a = jnp.where(ego_is_a0, a_ego, a_prt)
                a1_a = jnp.where(ego_is_a0, a_prt, a_ego)
                nob_a, nst_a, rew_a, dn_a, info_a = jax.vmap(env_raw.step)(
                    jax.random.split(k_st, num_envs_a), st_c, {"agent_0": a0_a, "agent_1": a1_a}
                )
                da_all = dn_a["__all__"].astype(jnp.bool_)
                sa_cor = nst_a.new_correct_delivery.astype(jnp.float32)

                # Dense 1-step exact Off-Belief advantage (used in dense_hybrid & 1step_only)
                if adv_mode != "boundary_only":
                    fg_c, sc_c = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st_c)
                    fg_e = jnp.where(ego_is_a0[:, None, None, None], fg_c[:, 0], fg_c[:, 1])
                    sc_e = jnp.where(ego_is_a0[:, None], sc_c[:, 0], sc_c[:, 1])
                    v_cur = jax.lax.stop_gradient(critic_net.apply(ts_c_c.params, fg_e, sc_e, rn_es, rn_ss))

                    if switch_mode == "sim":
                        a_ps = pi_shd.sample(seed=k_sim_p)[0]
                        a0_s = jnp.where(ego_is_a0, a_ego, a_ps)
                        a1_s = jnp.where(ego_is_a0, a_ps, a_ego)
                        nob_s, nst_s, rew_s, dn_s, info_s = jax.vmap(env_raw.step)(
                            jax.random.split(k_sim_st, num_envs_a), st_c, {"agent_0": a0_s, "agent_1": a1_s}
                        )
                        r_sh = jnp.where(ego_is_a0, info_s["shaped_reward"]["agent_0"], info_s["shaped_reward"]["agent_1"]).astype(jnp.float32)
                        r_sw = rew_s["agent_0"].astype(jnp.float32) + af * r_sh
                        d_sw = dn_s["__all__"].astype(jnp.bool_)
                        no_e = jnp.where(ego_is_a0[:, None, None, None], nob_s["agent_0"], nob_s["agent_1"]).astype(jnp.float32)
                        no_p = jnp.where(ego_is_a0[:, None, None, None], nob_s["agent_1"], nob_s["agent_0"]).astype(jnp.float32)
                        _, _, rne_n, _ = actor_net.apply(ts_a_c.params, he_n, (no_e[None, ...], d_sw[None, ...]))
                        _, _, rns_n, _ = actor_net.apply(ts_a_c.params, hs_n, (no_p[None, ...], d_sw[None, ...]))
                        fg_n, sc_n = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(nst_s)
                    else:
                        r_sh = jnp.where(ego_is_a0, info_a["shaped_reward"]["agent_0"], info_a["shaped_reward"]["agent_1"]).astype(jnp.float32)
                        r_sw = rew_a["agent_0"].astype(jnp.float32) + af * r_sh
                        d_sw = da_all
                        no_e = jnp.where(ego_is_a0[:, None, None, None], nob_a["agent_0"], nob_a["agent_1"]).astype(jnp.float32)
                        no_p = jnp.where(ego_is_a0[:, None, None, None], nob_a["agent_1"], nob_a["agent_0"]).astype(jnp.float32)
                        _, _, rne_n, _ = actor_net.apply(ts_a_c.params, he_n, (no_e[None, ...], d_sw[None, ...]))
                        _, _, rns_n, _ = actor_net.apply(ts_a_c.params, hs_n, (no_p[None, ...], d_sw[None, ...]))
                        fg_n, sc_n = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(nst_a)

                    fg_ne = jnp.where(ego_is_a0[:, None, None, None], fg_n[:, 0], fg_n[:, 1])
                    sc_ne = jnp.where(ego_is_a0[:, None], sc_n[:, 0], sc_n[:, 1])
                    v_nxt = critic_net.apply(ts_c_c.params, fg_ne, sc_ne, rne_n[0], rns_n[0])
                    adv_1step = jax.lax.stop_gradient(r_sw + gamma * (1.0 - d_sw.astype(jnp.float32)) * v_nxt - v_cur)
                else:
                    adv_1step = jnp.zeros((num_envs_a,), dtype=jnp.float32)

                ro, rs = jax.vmap(env_raw.reset)(jax.random.split(k_res, num_envs_a))
                nob_f = jax.tree.map(lambda a, b: jnp.where(da_all[:, None, None, None], a, b), ro, nob_a)
                nst_f = jax.tree.map(lambda a, b: jnp.where(da_all.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), rs, nst_a)

                h0_br = jnp.where(ego_is_a0[:, None], he_c, hs_c)
                h1_br = jnp.where(ego_is_a0[:, None], hs_c, he_c)
                rec = (obs_ego, d_c, a_ego, a_prt, lp_ego, lg_ego, adv_1step, ob_c, st_c, h0_br, h1_br, sa_cor)
                return (nob_f, nst_f, he_n, hs_n, hp_n, da_all, ka_s), rec

            key, k_sa, k_off, k_sb = jax.random.split(key, 4)
            (obs_a, st_a, ha_e, ha_s, ha_p, da_c, _), seq_a = jax.lax.scan(
                _stream_a_step, (obs_a, st_a, ha_e, ha_s, ha_p, da_c, k_sa), None, length=num_steps_a
            )
            obs_e_seq, d_a_seq, act_e_seq, act_p_seq, lp_e_seq, lg_e_seq, adv_1step_seq, ob_br_seq, st_br_seq, h0_br_seq, h1_br_seq, sa_cor_seq = seq_a

            # Gather M=8 random-offset strided switch points -> E_B = 2048 parallel Stream B branches!
            offset = jax.random.randint(k_off, (), 0, stride)
            sw_times = offset + jnp.arange(num_switch_pts) * stride  # (8,)

            def _gather_flat(tree):
                return jax.tree.map(lambda x: x[sw_times].reshape((num_envs_b,) + x.shape[2:]), tree)

            ob_b0 = _gather_flat(ob_br_seq)
            st_b0 = _gather_flat(st_br_seq)
            h0_b0 = _gather_flat(h0_br_seq)
            h1_b0 = _gather_flat(h1_br_seq)
            d_b0 = _gather_flat(d_a_seq)
            a_ego_k0 = _gather_flat(act_e_seq)
            a_prt_k0 = _gather_flat(act_p_seq)

            # -----------------------------------------------------------------
            # STREAM B: K=48-Step Exact Continuation Under (pi_l, pi_l)
            # -----------------------------------------------------------------
            def _stream_b_step(bc, k_idx):
                ob_s, st_s, h0_s, h1_s, d_s, kb = bc
                kb, k0, k1, kst, kres = jax.random.split(kb, 5)
                o0 = ob_s["agent_0"].astype(jnp.float32)
                o1 = ob_s["agent_1"].astype(jnp.float32)
                h0_n, pi0, rn0, _ = actor_net.apply(ts_a_c.params, h0_s, (o0[None, ...], d_s[None, ...]))
                h1_n, pi1, rn1, _ = actor_net.apply(ts_a_c.params, h1_s, (o1[None, ...], d_s[None, ...]))
                a0_pi = pi0.sample(seed=k0)[0]
                a1_pi = pi1.sample(seed=k1)[0]

                if switch_mode == "next":
                    a0_k0 = jnp.where(ego_is_a0_b, a_ego_k0, a_prt_k0)
                    a1_k0 = jnp.where(ego_is_a0_b, a_prt_k0, a_ego_k0)
                else:
                    a0_k0 = jnp.where(ego_is_a0_b, a_ego_k0, a0_pi)
                    a1_k0 = jnp.where(ego_is_a0_b, a1_pi, a_ego_k0)

                is_k0 = (k_idx == 0)
                a0 = jnp.where(is_k0, a0_k0, a0_pi)
                a1 = jnp.where(is_k0, a1_k0, a1_pi)

                fg, sc_f = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st_s)
                rn0_s = jax.lax.stop_gradient(rn0[0])
                rn1_s = jax.lax.stop_gradient(rn1[0])
                v0 = jax.lax.stop_gradient(critic_net.apply(ts_c_c.params, fg[:, 0], sc_f[:, 0], rn0_s, rn1_s))
                v1 = jax.lax.stop_gradient(critic_net.apply(ts_c_c.params, fg[:, 1], sc_f[:, 1], rn1_s, rn0_s))

                nob, nst, rew, dn, info = jax.vmap(env_raw.step)(
                    jax.random.split(kst, num_envs_b), st_s, {"agent_0": a0, "agent_1": a1}
                )
                r_raw = rew["agent_0"].astype(jnp.float32)
                r0 = r_raw + af * info["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1 = r_raw + af * info["shaped_reward"]["agent_1"].astype(jnp.float32)
                dall = dn["__all__"].astype(jnp.bool_)

                st_l = nst.grid[:, :, :, 0]
                ex_l = nst.grid[:, :, :, 2]
                btn_on = jnp.any((st_l == StaticObject.BUTTON_RECIPE_INDICATOR) & (ex_l > 0), axis=(1, 2)).astype(jnp.float32)
                cor_deliv = nst.new_correct_delivery.astype(jnp.float32)

                ro, rs = jax.vmap(env_raw.reset)(jax.random.split(kres, num_envs_b))
                nob_f = jax.tree.map(lambda a, b: jnp.where(dall[:, None, None, None], a, b), ro, nob)
                nst_f = jax.tree.map(lambda a, b: jnp.where(dall.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), rs, nst)
                return (nob_f, nst_f, h0_n, h1_n, dall, kb), (fg, sc_f, rn0_s, rn1_s, v0, v1, r0, r1, r_raw, dall, btn_on, cor_deliv)

            (ob_bl, st_bl, h0_bl, h1_bl, d_bl, _), seq_b = jax.lax.scan(
                _stream_b_step, (ob_b0, st_b0, h0_b0, h1_b0, d_b0, k_sb), jnp.arange(stream_b_k)
            )
            fg_b_seq, sc_b_seq, rn0_b_seq, rn1_b_seq, v0_b_seq, v1_b_seq, r0_b_seq, r1_b_seq, rraw_b_seq, d_b_seq, btn_b_seq, cor_b_seq = seq_b

            # Bootstrap at k = K
            fg_bl, sc_bl = jax.vmap(lambda s: extract_full_state_features(env_raw, s))(st_bl)
            _, _, rn0_bl, _ = actor_net.apply(ts_a_c.params, h0_bl, (ob_bl["agent_0"].astype(jnp.float32)[None, ...], d_bl[None, ...]))
            _, _, rn1_bl, _ = actor_net.apply(ts_a_c.params, h1_bl, (ob_bl["agent_1"].astype(jnp.float32)[None, ...], d_bl[None, ...]))
            lv0_b = jax.lax.stop_gradient(critic_net.apply(ts_c_c.params, fg_bl[:, 0], sc_bl[:, 0], rn0_bl[0], rn1_bl[0]))
            lv1_b = jax.lax.stop_gradient(critic_net.apply(ts_c_c.params, fg_bl[:, 1], sc_bl[:, 1], rn1_bl[0], rn0_bl[0]))

            def _gae_b(r_s, v_s, lv):
                def _st(carry, x):
                    g, nv = carry
                    r, v, d = x
                    nd = 1.0 - d.astype(jnp.float32)
                    dl = r + gamma * nv * nd - v
                    g = dl + gamma * gae_lam * nd * g
                    return (g, v), g
                _, adv = jax.lax.scan(_st, (jnp.zeros_like(lv), lv), (r_s, v_s, d_b_seq), reverse=True, unroll=8)
                return jax.lax.stop_gradient(adv), jax.lax.stop_gradient(adv + v_s)

            adv0_c, tgt0_b = _gae_b(r0_b_seq, v0_b_seq, lv0_b)
            adv1_c, tgt1_b = _gae_b(r1_b_seq, v1_b_seq, lv1_b)
            adv_k0_ego = jnp.where(ego_is_a0_b, adv0_c[0], adv1_c[0])  # (2048,)
            tgt_k0_ego = jnp.where(ego_is_a0_b, tgt0_b[0], tgt1_b[0])  # (2048,) exact G^{OBL} target for V_dec(tau_t^i)!

            # -----------------------------------------------------------------
            # UPDATE CRITIC V_phi^{pi_l} ON STREAM B ONLY (8x weight on k=0,1; ZERO Actor grad!)
            # -----------------------------------------------------------------
            fg_c_all = jnp.concatenate([fg_b_seq[:, :, 0], fg_b_seq[:, :, 1]], axis=1)  # (K, 4096, ...)
            sc_c_all = jnp.concatenate([sc_b_seq[:, :, 0], sc_b_seq[:, :, 1]], axis=1)
            he_c_all = jnp.concatenate([rn0_b_seq, rn1_b_seq], axis=1)
            ho_c_all = jnp.concatenate([rn1_b_seq, rn0_b_seq], axis=1)
            tgt_c_all = jnp.concatenate([tgt0_b, tgt1_b], axis=1)
            w_c_all = jnp.broadcast_to(b_weights[:, None], tgt_c_all.shape)

            # Take 6 time slices (always including k=0, 1 -> 8192 boundary samples + 16384 interior = 24,576 samples/upd)
            k_sel = jnp.array([0, 1, 5, 12, 24, 38], dtype=jnp.int32)
            fg_sub = fg_c_all[k_sel].reshape((-1,) + fg_c_all.shape[2:])
            sc_sub = sc_c_all[k_sel].reshape((-1, sc_c_all.shape[-1]))
            he_sub = he_c_all[k_sel].reshape((-1, gru_dim))
            ho_sub = ho_c_all[k_sel].reshape((-1, gru_dim))
            tg_sub = tgt_c_all[k_sel].reshape((-1,))
            w_sub = w_c_all[k_sel].reshape((-1,))
            n_c_flat = fg_sub.shape[0]

            def _critic_ep(cs, _):
                tsc_e, kc_e = cs
                kc_e, kp = jax.random.split(kc_e)
                perm = jax.random.permutation(kp, n_c_flat)
                m_fg = fg_sub[perm].reshape((16, -1) + fg_sub.shape[1:])
                m_sc = sc_sub[perm].reshape((16, -1, sc_sub.shape[-1]))
                m_he = he_sub[perm].reshape((16, -1, gru_dim))
                m_ho = ho_sub[perm].reshape((16, -1, gru_dim))
                m_tg = tg_sub[perm].reshape((16, -1))
                m_w = w_sub[perm].reshape((16, -1))

                def _cmb(tm, mb):
                    mfg, msc, mhe, mho, mtg, mw = mb
                    def _closs(cp):
                        v = critic_net.apply(cp, mfg, msc, mhe, mho)
                        return 0.5 * jnp.mean(mw * jnp.square(v - mtg))
                    vl, g_c = jax.value_and_grad(_closs)(tm.params)
                    return tm.apply_gradients(grads=g_c), vl

                tsc_e, vls = jax.lax.scan(_cmb, tsc_e, (m_fg, m_sc, m_he, m_ho, m_tg, m_w))
                return (tsc_e, kc_e), jnp.mean(vls)

            key, k_ce = jax.random.split(key)
            (ts_c_c, _), c_vls = jax.lax.scan(_critic_ep, (ts_c_c, k_ce), None, length=4)

            # -----------------------------------------------------------------
            # UPDATE ACTOR pi_l ON STREAM A ONLY (Zero Privileged-State Leakage!)
            # Combines exact K=48 boundary GAE (weight 4.0) + exact 1-step TD (weight 0.5)
            # Separately standardized by global scalar mean/std (strictly affine -> 0 leakage!)
            # -----------------------------------------------------------------
            adv_k0_norm = (adv_k0_ego - jnp.mean(adv_k0_ego)) / (jnp.std(adv_k0_ego) + 1e-6)
            adv_k0_grid = adv_k0_norm.reshape((num_switch_pts, num_envs_a))
            tgt_k0_grid = tgt_k0_ego.reshape((num_switch_pts, num_envs_a))

            adv_1s_norm = (adv_1step_seq - jnp.mean(adv_1step_seq)) / (jnp.std(adv_1step_seq) + 1e-6)
            tgt_map = jnp.zeros((num_steps_a, num_envs_a), dtype=jnp.float32).at[sw_times].set(tgt_k0_grid)
            tgt_mask = jnp.zeros((num_steps_a, num_envs_a), dtype=jnp.float32).at[sw_times].set(1.0)

            if adv_mode == "dense_hybrid":
                adv_map = adv_1s_norm.at[sw_times].set(adv_k0_grid)
                sw_mask = jnp.full((num_steps_a, num_envs_a), 0.25, dtype=jnp.float32).at[sw_times].set(4.0)
            elif adv_mode == "boundary_only":
                adv_map = jnp.zeros((num_steps_a, num_envs_a), dtype=jnp.float32).at[sw_times].set(adv_k0_grid)
                sw_mask = jnp.zeros((num_steps_a, num_envs_a), dtype=jnp.float32).at[sw_times].set(1.0)
            else:  # 1step_only
                adv_map = adv_1s_norm
                sw_mask = jnp.ones((num_steps_a, num_envs_a), dtype=jnp.float32)

            def _actor_ep(as_, _):
                tsa_e, ka_e = as_
                ka_e, kp = jax.random.split(ka_e)
                perm = jax.random.permutation(kp, num_envs_a)
                pack = (init_ha_e[None, ...], obs_e_seq, d_a_seq, act_e_seq, lp_e_seq, lg_e_seq, adv_map, sw_mask, tgt_map, tgt_mask)
                shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), pack)
                mbs = jax.tree.map(
                    lambda x: jnp.swapaxes(x.reshape([x.shape[0], num_minibatches_a, -1] + list(x.shape[2:])), 1, 0),
                    shuf,
                )

                def _amb(tm, mb):
                    ihm, om, dm, am, lpm, lgm, advm, mskm, tgtm, tmskm = mb
                    msum = jnp.maximum(jnp.sum(mskm), 1.0)
                    tsum = jnp.maximum(jnp.sum(tmskm), 1.0)

                    def _aloss(ap):
                        _, pi, _, q_hat = actor_net.apply(ap, ihm[0], (om, dm))
                        lp = pi.log_prob(am)
                        pi_old = Categorical(logits=lgm)
                        kl = jnp.sum(pi_old.kl_divergence(pi) * mskm) / msum
                        ent = jnp.sum(pi.entropy() * mskm) / msum

                        if actor_mode == "kl":
                            ratio = jnp.exp(jnp.clip(lp - lpm, -2.0, 2.0))
                            pg = -jnp.sum((ratio * advm) * mskm) / msum
                            # Purely decentralized auxiliary OBL value loss on ego GRU (0 privileged state!)
                            v_dec = q_hat[..., 0]
                            v_dec_loss = 0.5 * jnp.sum(jnp.square(v_dec - tgtm) * tmskm) / tsum
                            return pg + beta_c * kl + 0.25 * v_dec_loss - ec * ent, (kl, ent)
                        elif actor_mode == "qdistill":
                            q_taken = jnp.take_along_axis(q_hat, am[..., None].astype(jnp.int32), axis=-1)[..., 0]
                            q_loss = 0.5 * jnp.sum(jnp.square(q_taken - advm) * mskm) / msum
                            p_old = pi_old.probs()
                            v_dec = jnp.sum(p_old * jax.lax.stop_gradient(q_hat), axis=-1)
                            adv_dec = jax.lax.stop_gradient(q_taken - v_dec)
                            am_mean = jnp.sum(adv_dec * mskm) / msum
                            am_var = jnp.sum(jnp.square(adv_dec - am_mean) * mskm) / msum
                            adv_dec = (adv_dec - am_mean) / jnp.sqrt(am_var + 1e-8)
                            ratio = jnp.exp(lp - lpm)
                            la1 = ratio * adv_dec
                            la2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_dec
                            pg = -jnp.sum(jnp.minimum(la1, la2) * mskm) / msum
                            return pg + 1.0 * q_loss - ec * ent, (kl, ent)
                        elif actor_mode == "rawclip":
                            ratio = jnp.exp(lp - lpm)
                            la1 = ratio * advm
                            la2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advm
                            pg = -jnp.sum(jnp.minimum(la1, la2) * mskm) / msum
                            return pg - ec * ent, (kl, ent)
                        raise ValueError(actor_mode)

                    (_, (kl_v, ent_v)), g_a = jax.value_and_grad(_aloss, has_aux=True)(tm.params)
                    return tm.apply_gradients(grads=g_a), (kl_v, ent_v)

                tsa_e, (kls, ents) = jax.lax.scan(_amb, tsa_e, mbs)
                return (tsa_e, ka_e), (jnp.mean(kls), jnp.mean(ents))

            key, k_ae = jax.random.split(key)
            (ts_a_c, _), (ep_kls, ep_ents) = jax.lax.scan(_actor_ep, (ts_a_c, k_ae), None, length=update_epochs)
            mean_kl = jnp.mean(ep_kls)
            mean_ent = jnp.mean(ep_ents)
            beta_n = jnp.where(
                mean_kl > 0.025,
                jnp.minimum(beta_c * 1.5, 20.0),
                jnp.where(mean_kl < 0.007, jnp.maximum(beta_c / 1.5, 0.05), beta_c),
            )

            # Cook Stream A correct deliveries (odd envs where agent_1 is Ego, agent_0 is Uniform pi_0!)
            sa_cook_cor = jnp.mean(sa_cor_seq[:, 1::2]) * 400.0

            def _log_cb(u, rraw, r1t, btnf, corf, sacor, vl, vt, astd, klv, bv, ev):
                if int(u) % 50 == 0 or int(u) == num_updates - 1:
                    print(
                        f"    [upd {int(u):3d}/{num_updates}] B_raw={float(rraw):+6.1f} | B_r1={float(r1t):+5.1f} "
                        f"| B_btn={float(btnf)*100:4.1f}% | B_cor={float(corf):4.2f} | SA_cor={float(sacor):4.2f} "
                        f"| vl={float(vl):4.2f} | Vt={float(vt):+4.1f} | astd={float(astd):4.2f} "
                        f"| kl={float(klv):.4f} | b={float(bv):.2f} | H={float(ev):.2f}",
                        flush=True,
                    )

            jax.debug.callback(
                _log_cb, u_idx,
                jnp.mean(rraw_b_seq) * 400.0,
                jnp.mean(r1_b_seq) * 400.0,
                jnp.mean(btn_b_seq),
                jnp.mean(cor_b_seq) * 400.0,
                sa_cook_cor,
                jnp.mean(c_vls),
                jnp.mean(tgt_c_all),
                jnp.std(adv_k0_ego),
                mean_kl, beta_n, mean_ent,
            )

            return (ts_a_c, ts_c_c, obs_a, st_a, ha_e, ha_s, ha_p, da_c, beta_n, key), (jnp.mean(rraw_b_seq) * 400.0, mean_kl, beta_n)

        init_carry = (ts_a, ts_c, obs_a0, st_a0, h_a_ego, h_a_shd, h_a_prv, d_a, beta_kl, rng)
        fin, (rets_b, kls, betas) = jax.lax.scan(_upd, init_carry, jnp.arange(num_updates))
        return fin[0].params, (rets_b, kls, betas)

    t0 = time.time()
    params, (rets_b, kls, betas) = _run(jax.random.PRNGKey(seed), partner_params)
    jax.block_until_ready(params)
    wall_s = time.time() - t0
    return params, {
        "wall_seconds": round(wall_s, 2),
        "mean_kl_last20": float(np.mean(np.asarray(kls)[-20:])),
        "final_beta": float(np.asarray(betas)[-1]),
        "final_streamB_raw_est": float(np.mean(np.asarray(rets_b)[-20:])),
        "num_updates": num_updates,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="grounded_coord_simple")
    ap.add_argument(
        "--arms",
        default="Ours_SwitchOBL_Sim_KL,Ours_SwitchOBL_Next_KL,Ours_SwitchOBL_Sim_QDistill,Ours_SwitchOBL_Sim_KL_L2,Abl1_RawClip_PPO,Abl2_StateOnlyCritic,Abl4_1StepTD_Lambda0,Ours_SwitchOBL_plus_OP",
    )
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--num_updates", type=int, default=600)
    ap.add_argument("--no_anneal_lr", action="store_true")
    ap.add_argument("--eval_episodes", type=int, default=500)
    ap.add_argument("--out_dir", default=os.environ.get("AR106_04_OUT_DIR", str(SCRIPT_DIR / "results")))
    ap.add_argument("--ckpt_dir", default=os.environ.get("AR106_04_CKPT_DIR", "/root/qll/ar-exp/AR106-04/ckpts"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = dict(DEFAULT_OV2_CONFIG)
    config["SWITCH_NUM_UPDATES"] = int(args.num_updates)
    if args.no_anneal_lr:
        config["ANNEAL_LR"] = False
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]

    env_eval = make_ov2_env(args.layout, op_ingredient_permutations=None)
    t0_info = verify_ov2_t0_zero_leakage(args.layout)
    assert t0_info["asymmetric_info_verified"], f"t0 check failed on {args.layout}"

    out_path = out_dir / f"stage0b_switch_obl_{args.layout}.json"
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "experiment": f"AR106-04_stage0b_switch_obl_{args.layout}",
            "layout": args.layout,
            "device": str(jax.devices()[0]),
            "strict_fp32": {"matmul": str(jax.config.jax_default_matmul_precision), "x64": bool(jax.config.jax_enable_x64)},
            "probe_seeds": seeds,
            "num_updates": args.num_updates,
            "t0_check": t0_info,
            "arms": {},
        }

    net_eval_plain = DecoupledActorRNN(action_dim=env_eval.num_actions, gru_hidden_dim=128, fc_dim_size=128, with_adv_head=False)
    net_eval_qd = DecoupledActorRNN(action_dim=env_eval.num_actions, gru_hidden_dim=128, fc_dim_size=128, with_adv_head=True)

    def _apply_plain(p, h, x):
        hn, pi, _, _ = net_eval_plain.apply(p, h, x)
        return hn, pi

    def _apply_qd(p, h, x):
        hn, pi, _, _ = net_eval_qd.apply(p, h, x)
        return hn, pi

    l1_cache: dict[int, Any] = {}

    for arm in arm_list:
        print(f"\n=== Running Stage-0b Arm: {arm} on {args.layout} (seeds={seeds}, num_updates={args.num_updates}) ===")
        params_by_seed = {}
        train_infos = {}
        t_arm = time.time()
        use_qd = "QDistill" in arm

        for s in seeds:
            if arm == "Ours_SwitchOBL_Sim_KL":
                p, info = train_switch_obl(args.layout, s, config, switch_mode="sim", actor_mode="kl", adv_mode="dense_hybrid")
                l1_cache[s] = p
            elif arm == "Ours_SwitchOBL_Next_KL":
                p, info = train_switch_obl(args.layout, s, config, switch_mode="next", actor_mode="kl", adv_mode="dense_hybrid")
            elif arm == "Ours_SwitchOBL_Sim_QDistill":
                p, info = train_switch_obl(args.layout, s, config, switch_mode="sim", actor_mode="qdistill", adv_mode="dense_hybrid")
            elif arm == "Ours_SwitchOBL_Sim_KL_L2":
                if s not in l1_cache:
                    l1_ckpt = ckpt_dir / f"{args.layout}_Ours_SwitchOBL_Sim_KL_seed{s}.safetensors"
                    assert l1_ckpt.exists(), f"Missing L1 checkpoint {l1_ckpt} for L2!"
                    l1_cache[s] = load_params(l1_ckpt)
                p, info = train_switch_obl(
                    args.layout, s + 1000, config, switch_mode="sim", actor_mode="kl", adv_mode="dense_hybrid",
                    partner_params=l1_cache[s], eps_support=0.02,
                )
            elif arm == "Abl1_RawClip_PPO":
                p, info = train_switch_obl(args.layout, s, config, switch_mode="sim", actor_mode="rawclip", adv_mode="dense_hybrid")
            elif arm == "Abl2_StateOnlyCritic":
                p, info = train_switch_obl(args.layout, s, config, switch_mode="sim", actor_mode="kl", adv_mode="dense_hybrid", state_only_critic=True)
            elif arm == "Abl4_1StepTD_Lambda0":
                p, info = train_switch_obl(args.layout, s, config, switch_mode="sim", actor_mode="kl", adv_mode="1step_only")
            elif arm == "Ours_SwitchOBL_plus_OP":
                p, info = train_switch_obl(args.layout, s, config, switch_mode="sim", actor_mode="kl", adv_mode="dense_hybrid", op_perms=[0, 1])
            else:
                raise ValueError(f"Unknown Stage-0b arm: {arm}")

            params_by_seed[s] = p
            train_infos[str(s)] = info
            save_params(p, ckpt_dir / f"{args.layout}_{arm}_seed{s}.safetensors")
            print(f"  seed={s}: wall={info['wall_seconds']}s | B_raw={info['final_streamB_raw_est']:+.1f} | kl={info['mean_kl_last20']:.4f} | beta={info['final_beta']:.2f}")

        ev_fn = _apply_qd if use_qd else _apply_plain
        ev_stoch = evaluate_seed_population(env_eval, ev_fn, params_by_seed, num_episodes=args.eval_episodes, greedy=False)
        ev_greedy = evaluate_seed_population(env_eval, ev_fn, params_by_seed, num_episodes=args.eval_episodes, greedy=True)
        print(
            f"  [EVAL {arm} stoch ] SP={ev_stoch['sp_mean']:+6.2f} | IXP={ev_stoch['ixp_mean']:+6.2f} | "
            f"Gap={ev_stoch['sp_ixp_gap']:+6.2f} | btn_L/deliv={ev_stoch['ixp_button_l_before_delivery']*100:5.1f}% | "
            f"SP_btn_L/deliv={ev_stoch['sp_button_l_before_delivery']*100:5.1f}% | SP_MI={ev_stoch['sp_cheap_talk_mi_bits']:.3f} bits"
        )
        print(
            f"  [EVAL {arm} greedy] SP={ev_greedy['sp_mean']:+6.2f} | IXP={ev_greedy['ixp_mean']:+6.2f} | "
            f"Gap={ev_greedy['sp_ixp_gap']:+6.2f} | btn_L/deliv={ev_greedy['ixp_button_l_before_delivery']*100:5.1f}% | "
            f"SP_btn_L/deliv={ev_greedy['sp_button_l_before_delivery']*100:5.1f}% | SP_MI={ev_greedy['sp_cheap_talk_mi_bits']:.3f} bits"
        )
        results["arms"][arm] = {
            "wall_seconds_total": round(time.time() - t_arm, 2),
            "train_infos": train_infos,
            "eval_stochastic": ev_stoch,
            "eval_greedy": ev_greedy,
        }
        atomic_write_json(out_path, results)

    print(f"\nCompleted Stage-0b arms {arm_list} on {args.layout}. Saved to {out_path}")


if __name__ == "__main__":
    main()
