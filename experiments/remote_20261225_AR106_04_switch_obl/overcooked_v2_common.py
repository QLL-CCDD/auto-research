"""
Shared strictly-FP32 JAX OvercookedV2 utilities for AR106-04 Switch-OBL.

Provides:
  - Strict FP32 config verification (matmul_precision='highest', x64=False)
  - Official OvercookedV2 env factory & protocol assertions (assert_zero_t0_leakage, assert_arm_parity)
  - Official ActorCriticRNN (verbatim JaxMARL capacity: CNN 1x1x3 + 3x3x3 + GRU-128 + FC-128)
  - Strictly Decoupled ActorRNN + Joint History-State Centralized Critic V_phi(s, sg(h^i), sg(h^{-i}), step/max_steps)
  - Unpermuted 500-episode SP / IXP evaluator with mechanistic probes:
      * button-L activation count & fraction of deliveries preceded by button-L
      * cheap-talk mutual information I(R; C_cheap) between hidden recipe and observer's non-button state
  - P0-2 Stream A coverage diagnostic (button-L rate, pot progress, decoy-holding deadlock rate)
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import jax

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState


@struct.dataclass
class Categorical:
    """Pure-JAX FP32 Categorical distribution (zero distrax/TFP dependency, compatible with JAX 0.12+)."""
    logits: jnp.ndarray

    def log_probs(self) -> jnp.ndarray:
        return jax.nn.log_softmax(self.logits, axis=-1)

    def probs(self) -> jnp.ndarray:
        return jax.nn.softmax(self.logits, axis=-1)

    def sample(self, seed: jax.Array) -> jnp.ndarray:
        return jax.random.categorical(seed, self.logits, axis=-1)

    def log_prob(self, value: jnp.ndarray) -> jnp.ndarray:
        lp = self.log_probs()
        return jnp.take_along_axis(lp, value[..., None].astype(jnp.int32), axis=-1)[..., 0]

    def entropy(self) -> jnp.ndarray:
        lp = self.log_probs()
        p = jnp.exp(lp)
        return -jnp.sum(p * lp, axis=-1)

    def kl_divergence(self, other: "Categorical") -> jnp.ndarray:
        lp_self = self.log_probs()
        lp_other = other.log_probs()
        p_self = jnp.exp(lp_self)
        return jnp.sum(p_self * (lp_self - lp_other), axis=-1)

import jaxmarl
from jaxmarl.environments.overcooked_v2.common import DynamicObject, StaticObject
from jaxmarl.environments.overcooked_v2.settings import INDICATOR_ACTIVATION_TIME
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper

# Official OvercookedV2 default config (verbatim JaxMARL ippo_rnn_overcooked_v2.yaml)
DEFAULT_OV2_CONFIG: Dict[str, Any] = {
    "ENV_NAME": "overcooked_v2",
    "AGENT_VIEW_SIZE": 2,
    "NEGATIVE_REWARDS": True,
    "SAMPLE_RECIPE_ON_DELIVERY": True,
    "RANDOM_AGENT_POSITIONS": True,
    "MAX_STEPS": 400,
    "LR": 2.5e-4,
    "ANNEAL_LR": True,
    "LR_WARMUP": 0.05,
    "NUM_ENVS": 512,
    "NUM_STEPS": 128,
    "UPDATE_EPOCHS": 4,
    "NUM_MINIBATCHES": 8,
    "TOTAL_TIMESTEPS": 30_000_000,
    "REW_SHAPING_HORIZON": 15_000_000,
    "FC_DIM_SIZE": 128,
    "GRU_HIDDEN_DIM": 128,
    "CLIP_EPS": 0.2,
    "ENT_COEF": 0.01,
    "GAMMA": 0.99,
    "GAE_LAMBDA": 0.95,
    "VF_COEF": 0.5,
    "MAX_GRAD_NORM": 0.25,
    "ACTIVATION": "relu",
}


def make_ov2_env(
    layout: str,
    op_ingredient_permutations: Optional[list[int]] = None,
    agent_view_size: int = 2,
    max_steps: int = 400,
):
    return jaxmarl.make(
        "overcooked_v2",
        layout=layout,
        max_steps=max_steps,
        agent_view_size=agent_view_size,
        negative_rewards=True,
        random_agent_positions=True,
        sample_recipe_on_delivery=True,
        op_ingredient_permutations=op_ingredient_permutations,
    )


def verify_ov2_t0_zero_leakage(layout: str) -> dict[str, Any]:
    """
    Verify G5/t0 zero leakage on OvercookedV2:
    When agent_1 (right side, out of view of R) starts at identical position/dir under
    recipe 0 ([0,0,0]) vs recipe 1 ([1,1,1]), its t=0 observation has max|Delta obs| == 0.0.
    """
    env = make_ov2_env(layout)
    key = jax.random.PRNGKey(0)
    _, base_state = env.reset(key)
    r0_enc = DynamicObject.get_recipe_encoding(env.possible_recipes[0])
    r1_enc = DynamicObject.get_recipe_encoding(env.possible_recipes[1])
    s0 = base_state.replace(recipe=r0_enc)
    s1 = base_state.replace(recipe=r1_enc)
    obs0 = env.get_obs(s0)
    obs1 = env.get_obs(s1)
    # Check both agents; in asymmetric layouts at least one agent (partner) must not see recipe at t=0
    diff_a0 = float(jnp.max(jnp.abs(obs0["agent_0"].astype(jnp.float32) - obs1["agent_0"].astype(jnp.float32))))
    diff_a1 = float(jnp.max(jnp.abs(obs0["agent_1"].astype(jnp.float32) - obs1["agent_1"].astype(jnp.float32))))
    min_diff = min(diff_a0, diff_a1)
    # In grounded_coord_simple, agent_1 is on right side with view_size=2 and cannot see R
    return {
        "layout": layout,
        "agent_0_t0_recipe_obs_diff": diff_a0,
        "agent_1_t0_recipe_obs_diff": diff_a1,
        "asymmetric_info_verified": bool(min_diff < 1e-6),
        "obs_shape": list(env.obs_shape),
        "action_dim": int(env.num_actions),
        "max_steps": int(env.max_steps),
    }


def extract_full_state_features(env, state) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Extract exact centralized Markov state for V_phi^{pi_l}:
      - full_grid: (2, H, W, C) float32 full grid obs from each agent's ego perspective (no crop!)
      - scalars:   (2, 5) float32 [recipe_bit, max_button_timer_norm, step_norm, is_agent0, is_agent1]
    Explicitly includes state.step / max_steps per P0-1 (finite-horizon truncation fix).
    """
    full_grid = env.get_obs_default(state).astype(jnp.float32)  # (2, H, W, C)
    r1_enc = DynamicObject.get_recipe_encoding(env.possible_recipes[1])
    recipe_bit = (state.recipe == r1_enc).astype(jnp.float32)
    static_layer = state.grid[:, :, 0]
    extra_layer = state.grid[:, :, 2]
    is_btn = (static_layer == StaticObject.BUTTON_RECIPE_INDICATOR)
    btn_timer = jnp.max(jnp.where(is_btn, extra_layer, 0)).astype(jnp.float32) / float(INDICATOR_ACTIVATION_TIME)
    step_norm = state.step.astype(jnp.float32) / float(env.max_steps)
    s0 = jnp.array([recipe_bit, btn_timer, step_norm, 1.0, 0.0], dtype=jnp.float32)
    s1 = jnp.array([recipe_bit, btn_timer, step_norm, 0.0, 1.0], dtype=jnp.float32)
    scalars = jnp.stack([s0, s1], axis=0)  # (2, 5)
    return full_grid, scalars


# =============================================================================
# Networks: Official JaxMARL CNN + GRU (strictly FP32)
# =============================================================================
class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        rnn_state = carry
        ins, resets = x
        new_carry = self.initialize_carry(ins.shape[0], ins.shape[1])
        rnn_state = jnp.where(resets[:, jnp.newaxis], new_carry, rnn_state)
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size: int, hidden_size: int) -> jnp.ndarray:
        return jnp.zeros((batch_size, hidden_size), dtype=jnp.float32)


class OV2CNN(nn.Module):
    output_size: int = 128
    activation: Callable[..., Any] = nn.relu

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32)
        x = self.activation(nn.Conv(128, (1, 1), kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        x = self.activation(nn.Conv(128, (1, 1), kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        x = self.activation(nn.Conv(8, (1, 1), kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        x = self.activation(nn.Conv(16, (3, 3), kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        x = self.activation(nn.Conv(32, (3, 3), kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        x = self.activation(nn.Conv(32, (3, 3), kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        x = x.reshape((x.shape[0], -1))
        x = self.activation(nn.Dense(self.output_size, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        return x


class ActorCriticRNN(nn.Module):
    """Official JaxMARL OvercookedV2 ActorCriticRNN (shared encoder for SP/HE/OP/MEP/TH baselines)."""
    action_dim: int
    gru_hidden_dim: int = 128
    fc_dim_size: int = 128

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones = x  # obs: (T, B, H, W, C), dones: (T, B)
        T, B = obs.shape[:2]
        embed_model = OV2CNN(output_size=self.gru_hidden_dim, activation=nn.relu)
        embedding = embed_model(obs.reshape((T * B,) + obs.shape[2:])).reshape((T, B, self.gru_hidden_dim))
        embedding = nn.LayerNorm()(embedding)
        hidden, rnn_out = ScannedRNN()(hidden, (embedding, dones))

        a = nn.relu(nn.Dense(self.fc_dim_size, kernel_init=orthogonal(2.0), bias_init=constant(0.0))(rnn_out))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(a)
        pi = Categorical(logits=logits)

        v = nn.relu(nn.Dense(self.fc_dim_size, kernel_init=orthogonal(2.0), bias_init=constant(0.0))(rnn_out))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v)
        return hidden, pi, jnp.squeeze(value, axis=-1), rnn_out


class DecoupledActorRNN(nn.Module):
    """
    Strictly decoupled decentralized Actor RNN (matched exact capacity to ActorCriticRNN).
    Optionally outputs a lightweight decentralized advantage/Q-head (for Switch-OBL-QDistill)
    whose gradients stop before sharing or run on ego-history ONLY (zero privileged state).
    """
    action_dim: int
    gru_hidden_dim: int = 128
    fc_dim_size: int = 128
    with_adv_head: bool = False

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones = x  # (T, B, H, W, C), (T, B)
        T, B = obs.shape[:2]
        embed_model = OV2CNN(output_size=self.gru_hidden_dim, activation=nn.relu)
        embedding = embed_model(obs.reshape((T * B,) + obs.shape[2:])).reshape((T, B, self.gru_hidden_dim))
        embedding = nn.LayerNorm()(embedding)
        hidden, rnn_out = ScannedRNN()(hidden, (embedding, dones))

        a = nn.relu(nn.Dense(self.fc_dim_size, kernel_init=orthogonal(2.0), bias_init=constant(0.0))(rnn_out))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(a)
        pi = Categorical(logits=logits)

        if self.with_adv_head:
            # Stop-gradient into actor trunk so Q/Adv distillation NEVER perturbs actor representation directly
            q_in = jax.lax.stop_gradient(rnn_out)
            q = nn.relu(nn.Dense(self.fc_dim_size, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(q_in))
            q_vals = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(q)
        else:
            # Purely decentralized ego-history OBL value head V_dec(tau_t^i) (ZERO privileged state!)
            # Predicts E[G^{OBL} | tau_t^i] so ego GRU receives dense representation gradients for button-L memory
            v_dec = nn.relu(nn.Dense(self.fc_dim_size, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(rnn_out))
            q_vals = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v_dec)

        return hidden, pi, rnn_out, q_vals


class JointHistoryStateCritic(nn.Module):
    """
    Strictly Decoupled Centralized Continuation Critic V_phi^{pi_l}(s_t, sg(h_t^i), sg(h_t^{-i,shadow}), scalars).
    Takes full grid state + normalized step/max_steps + stop-gradient joint RNN hidden states.
    """
    fc_dim_size: int = 128
    state_only: bool = False  # True for Abl2_StateOnlyCritic

    @nn.compact
    def __call__(self, full_grid, scalars, h_ego, h_other):
        # full_grid: (..., H, W, C), scalars: (..., 5), h_ego/h_other: (..., D)
        lead_shape = full_grid.shape[:-3]
        flat_grid = full_grid.reshape((-1,) + full_grid.shape[-3:])
        s_emb = OV2CNN(output_size=self.fc_dim_size, activation=nn.relu)(flat_grid)
        s_emb = s_emb.reshape(lead_shape + (self.fc_dim_size,))

        if self.state_only:
            feat = jnp.concatenate([s_emb, scalars], axis=-1)
        else:
            feat = jnp.concatenate(
                [s_emb, scalars, jax.lax.stop_gradient(h_ego), jax.lax.stop_gradient(h_other)],
                axis=-1,
            )
        x = nn.LayerNorm()(feat)
        x = nn.relu(nn.Dense(self.fc_dim_size, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        x = nn.relu(nn.Dense(self.fc_dim_size, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        val = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
        return jnp.squeeze(val, axis=-1)


class RecipeBinaryClassifier(nn.Module):
    """20-line 1-bit recipe classifier for P0-3 Veto1j_SimpleOBL steelman."""
    hidden_dim: int = 64

    @nn.compact
    def __call__(self, h_ego):
        x = jax.lax.stop_gradient(h_ego)
        x = nn.relu(nn.Dense(self.hidden_dim, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0))(x))
        logit = nn.Dense(1, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)
        return jnp.squeeze(logit, axis=-1)


def make_lr_schedule(config: Dict[str, Any], num_updates: int, steps_per_update: int):
    base_lr = float(config["LR"])
    if not config.get("ANNEAL_LR", True):
        return base_lr
    warmup_updates = int(config.get("LR_WARMUP", 0.05) * num_updates)
    warmup_steps = max(warmup_updates * steps_per_update, 1)
    cosine_steps = max((num_updates - warmup_updates) * steps_per_update, 1)
    warmup_fn = optax.linear_schedule(0.0, base_lr, warmup_steps)
    cosine_fn = optax.cosine_decay_schedule(base_lr, cosine_steps)
    return optax.join_schedules([warmup_fn, cosine_fn], [warmup_steps])


# =============================================================================
# Unpermuted 500-Episode Pairwise Evaluation + Mechanistic Probes
# =============================================================================
def _compute_discrete_mi(x: np.ndarray, y: np.ndarray) -> float:
    """Empirical mutual information I(X; Y) in bits between 1D integer arrays x, y."""
    if x.size == 0:
        return 0.0
    x_vals, x_inv = np.unique(x, return_inverse=True)
    y_vals, y_inv = np.unique(y, return_inverse=True)
    nx, ny = len(x_vals), len(y_vals)
    joint = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(joint, (x_inv, y_inv), 1.0)
    joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    mi = float(np.sum(joint[mask] * np.log2(joint[mask] / (px * py)[mask])))
    return max(mi, 0.0)


def evaluate_policy_pair(
    env,
    apply_fn_0: Callable,
    params_0: Any,
    apply_fn_1: Callable,
    params_1: Any,
    gru_hidden_dim: int = 128,
    num_episodes: int = 500,
    seed: int = 999,
    greedy: bool = False,
) -> dict[str, float]:
    """
    Strictly unpermuted evaluation (op_ingredient_permutations=None) of (policy_0 as agent_0, policy_1 as agent_1)
    over num_episodes full episodes (max_steps=400).
    Returns:
      - mean_return, std_return (raw unshaped environment return)
      - deliveries_per_ep, correct_deliveries_per_ep, wrong_deliveries_per_ep
      - button_l_activations_per_ep, button_l_before_cook_rate
      - cheap_talk_mi_bits: I(recipe; observer_pos_and_decoy_state | button_L inactive)
    """
    assert env.op_ingredient_permutations is None, "Eval env MUST be strictly unpermuted!"
    r1_enc = DynamicObject.get_recipe_encoding(env.possible_recipes[1])
    decoy_bit = DynamicObject.ingredient(2) if env.layout.num_ingredients >= 3 else 0

    @jax.jit
    def _rollout(p0, p1, rng):
        rng, r_reset = jax.random.split(rng)
        reset_keys = jax.random.split(r_reset, num_episodes)
        obs, state = jax.vmap(env.reset)(reset_keys)
        h0 = ScannedRNN.initialize_carry(num_episodes, gru_hidden_dim)
        h1 = ScannedRNN.initialize_carry(num_episodes, gru_hidden_dim)
        dones0 = jnp.zeros((num_episodes,), dtype=jnp.bool_)
        dones1 = jnp.zeros((num_episodes,), dtype=jnp.bool_)
        ep_ret = jnp.zeros((num_episodes,), dtype=jnp.float32)
        btn_seen_for_recipe = jnp.zeros((num_episodes,), dtype=jnp.bool_)
        btn_activations = jnp.zeros((num_episodes,), dtype=jnp.float32)
        deliveries_total = jnp.zeros((num_episodes,), dtype=jnp.float32)
        deliveries_correct = jnp.zeros((num_episodes,), dtype=jnp.float32)
        deliveries_after_btn = jnp.zeros((num_episodes,), dtype=jnp.float32)
        ep_had_btn = jnp.zeros((num_episodes,), dtype=jnp.bool_)

        def step_fn(carry, _):
            (
                obs_c, state_c, h0_c, h1_c, d0_c, d1_c,
                ret_c, btn_seen_c, btn_act_c, deliv_tot_c, deliv_cor_c, deliv_btn_c, had_btn_c, key_c
            ) = carry
            key_c, k0, k1, ks = jax.random.split(key_c, 4)

            o0 = obs_c["agent_0"][None, ...]  # (1, E, H, W, C)
            o1 = obs_c["agent_1"][None, ...]
            h0_n, pi0 = apply_fn_0(p0, h0_c, (o0, d0_c[None, ...]))
            h1_n, pi1 = apply_fn_1(p1, h1_c, (o1, d1_c[None, ...]))

            if greedy:
                a0 = jnp.argmax(pi0.logits, axis=-1)[0]
                a1 = jnp.argmax(pi1.logits, axis=-1)[0]
            else:
                a0 = pi0.sample(seed=k0)[0]
                a1 = pi1.sample(seed=k1)[0]

            step_keys = jax.random.split(ks, num_episodes)
            next_obs, next_state, rewards, dones, _ = jax.vmap(env.step)(
                step_keys, state_c, {"agent_0": a0, "agent_1": a1}
            )
            r_raw = rewards["agent_0"].astype(jnp.float32)
            ret_n = ret_c + r_raw

            # Detect new button-L activation: button timer jumped to INDICATOR_ACTIVATION_TIME - 1 (decremented at end of step)
            static_l = next_state.grid[:, :, :, 0]
            extra_l = next_state.grid[:, :, :, 2]
            btn_mask = (static_l == StaticObject.BUTTON_RECIPE_INDICATOR)
            btn_timer_max = jnp.max(jnp.where(btn_mask, extra_l, 0), axis=(1, 2))
            prev_extra_l = state_c.grid[:, :, :, 2]
            prev_btn_timer_max = jnp.max(jnp.where(btn_mask, prev_extra_l, 0), axis=(1, 2))
            # Newly pressed iff timer increased!
            just_pressed = (btn_timer_max > prev_btn_timer_max)
            btn_act_n = btn_act_c + just_pressed.astype(jnp.float32)
            btn_active_now = btn_timer_max > 0
            btn_seen_n = btn_seen_c | just_pressed | btn_active_now
            had_btn_n = had_btn_c | just_pressed

            # Detect deliveries (correct delivery flag or reward == +20 / -20 or +-15 if simultaneous with button)
            correct_deliv = next_state.new_correct_delivery.astype(jnp.bool_)
            wrong_deliv = (r_raw <= -15.0)
            any_deliv = correct_deliv | wrong_deliv
            deliv_tot_n = deliv_tot_c + any_deliv.astype(jnp.float32)
            deliv_cor_n = deliv_cor_c + correct_deliv.astype(jnp.float32)
            deliv_btn_n = deliv_btn_c + (any_deliv & btn_seen_n).astype(jnp.float32)
            # Reset btn_seen_for_recipe when a new recipe is sampled on correct delivery
            btn_seen_n = jnp.where(correct_deliv, jnp.zeros_like(btn_seen_n), btn_seen_n)

            # Log cheap-talk observables for MI: recipe_bit, agent_0 pos (x,y), agent_0 holding decoy, decoy on counters, btn_inactive
            recipe_b = (state_c.recipe == r1_enc).astype(jnp.int32)
            a0_x = state_c.agents.pos.x[:, 0].astype(jnp.int32)
            a0_y = state_c.agents.pos.y[:, 0].astype(jnp.int32)
            if decoy_bit > 0:
                a0_decoy = ((state_c.agents.inventory[:, 0] & decoy_bit) != 0).astype(jnp.int32)
                grid_decoy = jnp.any((state_c.grid[:, :, :, 1] & decoy_bit) != 0, axis=(1, 2)).astype(jnp.int32)
            else:
                a0_decoy = jnp.zeros((num_episodes,), dtype=jnp.int32)
                grid_decoy = jnp.zeros((num_episodes,), dtype=jnp.int32)
            # Compact integer code for observer's non-button cheap-talk state
            cheap_code = (((a0_y * 16 + a0_x) * 2 + a0_decoy) * 2 + grid_decoy)
            mi_mask = (~btn_seen_c) & (~btn_active_now)

            d_all = dones["__all__"].astype(jnp.bool_)
            new_carry = (
                next_obs, next_state, h0_n, h1_n, d_all, d_all,
                ret_n, btn_seen_n, btn_act_n, deliv_tot_n, deliv_cor_n, deliv_btn_n, had_btn_n, key_c
            )
            return new_carry, (recipe_b, cheap_code, mi_mask)

        init_carry = (
            obs, state, h0, h1, dones0, dones1,
            ep_ret, btn_seen_for_recipe, btn_activations,
            deliveries_total, deliveries_correct, deliveries_after_btn, ep_had_btn, rng
        )
        final_carry, (rec_seq, code_seq, mask_seq) = jax.lax.scan(step_fn, init_carry, None, length=env.max_steps)
        _, _, _, _, _, _, ret_f, _, btn_act_f, deliv_tot_f, deliv_cor_f, deliv_btn_f, had_btn_f, _ = final_carry
        return ret_f, btn_act_f, deliv_tot_f, deliv_cor_f, deliv_btn_f, had_btn_f, rec_seq, code_seq, mask_seq

    ret_f, btn_act_f, deliv_tot_f, deliv_cor_f, deliv_btn_f, had_btn_f, rec_seq, code_seq, mask_seq = _rollout(
        params_0, params_1, jax.random.PRNGKey(seed)
    )
    ret_np = np.asarray(ret_f)
    deliv_tot_sum = float(np.sum(np.asarray(deliv_tot_f)))
    deliv_btn_sum = float(np.sum(np.asarray(deliv_btn_f)))
    # Subsample every 4th step across all 500 eps for fast exact MI (50,000 samples)
    rec_sub = np.asarray(rec_seq[::4]).reshape(-1)
    code_sub = np.asarray(code_seq[::4]).reshape(-1)
    mask_sub = np.asarray(mask_seq[::4]).reshape(-1)
    mi_bits = _compute_discrete_mi(rec_sub[mask_sub], code_sub[mask_sub]) if np.any(mask_sub) else 0.0

    return {
        "mean_return": float(np.mean(ret_np)),
        "std_return": float(np.std(ret_np)),
        "deliveries_per_ep": float(np.mean(np.asarray(deliv_tot_f))),
        "correct_deliveries_per_ep": float(np.mean(np.asarray(deliv_cor_f))),
        "button_l_activations_per_ep": float(np.mean(np.asarray(btn_act_f))),
        "ep_button_l_rate": float(np.mean(np.asarray(had_btn_f))),
        "button_l_before_delivery_rate": float(deliv_btn_sum / max(deliv_tot_sum, 1.0)),
        "cheap_talk_mi_bits": mi_bits,
        "num_episodes": int(num_episodes),
    }


def evaluate_seed_population(
    env,
    apply_fn: Callable,
    params_by_seed: dict[int, Any],
    gru_hidden_dim: int = 128,
    num_episodes: int = 500,
    greedy: bool = False,
) -> dict[str, Any]:
    """Evaluate all SP pairs (i==i) and all ordered IXP pairs (i!=j) on strictly unpermuted env."""
    seeds = list(params_by_seed.keys())
    sp_pairs = {}
    ixp_pairs = {}
    for i, s0 in enumerate(seeds):
        for j, s1 in enumerate(seeds):
            res = evaluate_policy_pair(
                env, apply_fn, params_by_seed[s0], apply_fn, params_by_seed[s1],
                gru_hidden_dim=gru_hidden_dim, num_episodes=num_episodes,
                seed=10000 + i * 100 + j, greedy=greedy,
            )
            key = f"{s0}_x_{s1}"
            if i == j:
                sp_pairs[key] = res
            else:
                ixp_pairs[key] = res

    def _agg(d: dict[str, dict[str, float]], field: str) -> Optional[float]:
        if not d:
            return None
        return float(np.mean([v[field] for v in d.values()]))

    sp_mean = _agg(sp_pairs, "mean_return")
    ixp_mean = _agg(ixp_pairs, "mean_return")
    return {
        "sp_mean": sp_mean,
        "ixp_mean": ixp_mean,
        "sp_ixp_gap": (sp_mean - ixp_mean) if (sp_mean is not None and ixp_mean is not None) else None,
        "sp_button_l_before_delivery": _agg(sp_pairs, "button_l_before_delivery_rate"),
        "ixp_button_l_before_delivery": _agg(ixp_pairs, "button_l_before_delivery_rate"),
        "sp_button_l_per_ep": _agg(sp_pairs, "button_l_activations_per_ep"),
        "ixp_button_l_per_ep": _agg(ixp_pairs, "button_l_activations_per_ep"),
        "sp_ep_button_l_rate": _agg(sp_pairs, "ep_button_l_rate"),
        "ixp_ep_button_l_rate": _agg(ixp_pairs, "ep_button_l_rate"),
        "sp_cheap_talk_mi_bits": _agg(sp_pairs, "cheap_talk_mi_bits"),
        "ixp_cheap_talk_mi_bits": _agg(ixp_pairs, "cheap_talk_mi_bits"),
        "sp_pairs": sp_pairs,
        "ixp_pairs": ixp_pairs,
    }


# =============================================================================
# P0-2 Diagnostic: Stream A Coverage & Decoy Deadlock Probe
# =============================================================================
def run_p02_stream_a_coverage_probe(
    layout: str,
    ego_apply_fn: Callable,
    ego_params: Any,
    gru_hidden_dim: int = 128,
    num_episodes: int = 256,
    seed: int = 777,
) -> dict[str, Any]:
    """
    Quantify P0-2 risk directly on layout:
      Compares:
        (1) Pure SP (pi_l, pi_l)
        (2) Asymmetric Stream A (agent_0=pi_l, agent_1=Uniform pi_0) -> Ego is observer
        (3) Asymmetric Stream A (agent_0=Uniform pi_0, agent_1=pi_l) -> Ego is cook, partner is Uniform pi_0!
        (4) Asymmetric Stream A with Local-Backtrack Window W=32 (starts from SP state, switches partner to pi_0 for W=32 steps)
    Reports button-L activation rate, pot-fill progress rate, delivery rate, and partner decoy-inventory deadlock rate.
    """
    env = make_ov2_env(layout)
    decoy_bit = DynamicObject.ingredient(2) if env.layout.num_ingredients >= 3 else 0

    @jax.jit
    def _probe_regime(params, rng, mode: int):
        # mode 0: (pi, pi); mode 1: (pi, U); mode 2: (U, pi); mode 3: (U, U)
        rng, r_res = jax.random.split(rng)
        obs, state = jax.vmap(env.reset)(jax.random.split(r_res, num_episodes))
        h0 = ScannedRNN.initialize_carry(num_episodes, gru_hidden_dim)
        h1 = ScannedRNN.initialize_carry(num_episodes, gru_hidden_dim)
        d0 = jnp.zeros((num_episodes,), dtype=jnp.bool_)
        d1 = jnp.zeros((num_episodes,), dtype=jnp.bool_)

        def step_fn(carry, _):
            obs_c, st_c, h0_c, h1_c, d0_c, d1_c, key_c = carry
            key_c, k0, k1, ku0, ku1, ks = jax.random.split(key_c, 6)
            h0_n, pi0 = ego_apply_fn(params, h0_c, (obs_c["agent_0"][None, ...], d0_c[None, ...]))
            h1_n, pi1 = ego_apply_fn(params, h1_c, (obs_c["agent_1"][None, ...], d1_c[None, ...]))
            a0_pi = pi0.sample(seed=k0)[0]
            a1_pi = pi1.sample(seed=k1)[0]
            a0_u = jax.random.randint(ku0, (num_episodes,), 0, env.num_actions)
            a1_u = jax.random.randint(ku1, (num_episodes,), 0, env.num_actions)

            a0 = jnp.where((mode == 2) | (mode == 3), a0_u, a0_pi)
            a1 = jnp.where((mode == 1) | (mode == 3), a1_u, a1_pi)
            next_obs, next_state, rewards, dones, _ = jax.vmap(env.step)(
                jax.random.split(ks, num_episodes), st_c, {"agent_0": a0, "agent_1": a1}
            )
            static_l = next_state.grid[:, :, :, 0]
            ing_l = next_state.grid[:, :, :, 1]
            extra_l = next_state.grid[:, :, :, 2]
            btn_mask = (static_l == StaticObject.BUTTON_RECIPE_INDICATOR)
            btn_active = jnp.any(btn_mask & (extra_l > 0), axis=(1, 2))
            pot_nonempty = jnp.any((static_l == StaticObject.POT) & (ing_l > 0), axis=(1, 2))
            if decoy_bit > 0:
                a0_holding_decoy = (next_state.agents.inventory[:, 0] & decoy_bit) != 0
                a0_holding_any = next_state.agents.inventory[:, 0] != 0
            else:
                a0_holding_decoy = jnp.zeros((num_episodes,), dtype=jnp.bool_)
                a0_holding_any = next_state.agents.inventory[:, 0] != 0
            r_raw = rewards["agent_0"].astype(jnp.float32)
            d_all = dones["__all__"].astype(jnp.bool_)
            return (next_obs, next_state, h0_n, h1_n, d_all, d_all, key_c), (
                btn_active, pot_nonempty, a0_holding_decoy, a0_holding_any, next_state.new_correct_delivery, r_raw
            )

        _, (btn_s, pot_s, dec_s, inv_s, cor_s, rew_s) = jax.lax.scan(
            step_fn, (obs, state, h0, h1, d0, d1, rng), None, length=env.max_steps
        )
        return {
            "btn_active_step_frac": jnp.mean(btn_s),
            "btn_active_ep_frac": jnp.mean(jnp.any(btn_s, axis=0)),
            "pot_nonempty_step_frac": jnp.mean(pot_s),
            "pot_nonempty_ep_frac": jnp.mean(jnp.any(pot_s, axis=0)),
            "a0_holding_decoy_step_frac": jnp.mean(dec_s),
            "a0_holding_any_step_frac": jnp.mean(inv_s),
            "correct_deliveries_per_ep": jnp.mean(jnp.sum(cor_s, axis=0)),
            "mean_ep_return": jnp.mean(jnp.sum(rew_s, axis=0)),
        }

    out = {"layout": layout}
    for name, m in [("SP_pi_pi", 0), ("StreamA_pi_U", 1), ("StreamA_U_pi", 2), ("Uniform_U_U", 3)]:
        res = _probe_regime(ego_params, jax.random.PRNGKey(seed + m), m)
        out[name] = {k: float(v) for k, v in res.items()}
    return out
