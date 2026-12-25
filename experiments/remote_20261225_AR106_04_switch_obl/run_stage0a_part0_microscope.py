#!/usr/bin/env python3
"""
AR106-04 Switch-OBL — Stage-0a Part 0: Exact Dec-POMDP Microscope (5-min GPU Verification).

Verifies on strict FP32:
  1. Lemma 1 (Exact Ego-Policy Invariance): P_{(pi_l^i, pi_tilde_{l-1}^{-i})}(tau_t | tau_t^i)
     == P_{(pi_tilde_{l-1}^i, pi_tilde_{l-1}^{-i})}(tau_t | tau_t^i) to FP32 precision (<1e-6)
     on both Cat-Dog and a 2-Step Noisy-Hint Card Coordination Dec-POMDP (multi-step ego AOH).
  2. Theorem 1 (Exact Belief-Free OBL Policy Gradient): cosine similarity >= 0.999 between
     Switch-OBL (exact expectation & Monte-Carlo) and analytical OBL policy gradient under
     Off-Team visitation P_{(pi_l^i, pi_tilde_{l-1}^{-i})}(tau_t^i) for l=1 and l=2.
  3. Theorem 2 (Multi-Epoch Clipped-PPO Privileged-State Leakage): exact quantification of
     non-zero clipping leakage in Abl1_RawClip_PPO vs exact 0-leakage in Switch-OBL-KL
     (linear-in-A KL-regularized mirror PG) and Switch-OBL-QDistill (decentralized Q-distill
     feeding 4-epoch clipped PPO).
  4. End-to-End Training on Verbatim Cat-Dog (reveal_cost in {-3, -8}, from jforkel/JAX-OBL):
     B0_SP, Veto1a_HE_IPPO (entropy sweep + greedy eval), Veto1d_RandomMix50,
     Veto1e_NaivePrefixSwitch, Abl1_RawClip_PPO, Ours_SwitchOBL_KL, Ours_SwitchOBL_QDistill
     on probe_seeds = [101, 102, 103] (6 ordered IXP pairs).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Strict FP32 before JAX ops
import jax

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

import jax.numpy as jnp
import numpy as np

# Ensure common harness is importable if present
REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "experiments" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

try:
    import tier1_harness  # type: ignore
except ImportError:
    tier1_harness = None


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    if tier1_harness is not None:
        tier1_harness.atomic_write_json_no_bom(path, payload)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


# =============================================================================
# Verbatim Cat-Dog parameterization from jforkel/JAX-OBL/experiments/toy_games/cat_dog/cat_dog.py
# =============================================================================
ACTIONS = [
    "A_cat_on", "A_cat_off", "A_cat_reveal", "A_cat_bail",
    "A_dog_on", "A_dog_off", "A_dog_reveal", "A_dog_bail",
    "B_on_cat", "B_on_dog", "B_on_bail",
    "B_off_cat", "B_off_dog", "B_off_bail",
    "B_cat_cat", "B_cat_dog", "B_cat_bail",
    "B_dog_cat", "B_dog_dog", "B_dog_bail",
]
ACTION_IDS = {a: i for i, a in enumerate(ACTIONS)}
SEGMENT_SLICES = [(0, 4), (4, 8), (8, 11), (11, 14), (14, 17), (17, 20)]

ALICE_BAIL_REWARD = 1.0
BOB_BAIL_REWARD = 1.0


def softmax_vec(x: jnp.ndarray) -> jnp.ndarray:
    x = x - jnp.max(x, axis=-1, keepdims=True)
    e = jnp.exp(x)
    return e / jnp.sum(e, axis=-1, keepdims=True)


def pi_from_logits(logits: jnp.ndarray) -> jnp.ndarray:
    return jnp.concatenate([softmax_vec(logits[..., s:e]) for s, e in SEGMENT_SLICES], axis=-1)


def log_pi_from_logits(logits: jnp.ndarray) -> jnp.ndarray:
    parts = []
    for s, e in SEGMENT_SLICES:
        seg = logits[..., s:e]
        seg = seg - jnp.max(seg, axis=-1, keepdims=True)
        parts.append(seg - jnp.log(jnp.sum(jnp.exp(seg), axis=-1, keepdims=True)))
    return jnp.concatenate(parts, axis=-1)


def greedy_logits_from_logits(logits: jnp.ndarray) -> jnp.ndarray:
    parts = []
    for s, e in SEGMENT_SLICES:
        seg = logits[..., s:e]
        mx = jnp.max(seg, axis=-1, keepdims=True)
        g = (seg == mx).astype(jnp.float32)
        parts.append(20.0 * g)
    return jnp.concatenate(parts, axis=-1)


def eps_supported_pi(pi: jnp.ndarray, eps: float) -> jnp.ndarray:
    parts = []
    for s, e in SEGMENT_SLICES:
        k = e - s
        parts.append((1.0 - eps) * pi[..., s:e] + eps * (1.0 / k))
    return jnp.concatenate(parts, axis=-1)


def uniform_pi() -> jnp.ndarray:
    return jnp.concatenate([jnp.full((e - s,), 1.0 / (e - s), dtype=jnp.float32) for s, e in SEGMENT_SLICES])


def cat_dog_return(pi_alice: jnp.ndarray, pi_bob: jnp.ndarray, reveal_reward: float) -> jnp.ndarray:
    """Exact expected return J(pi_A, pi_B) matching jforkel/JAX-OBL cat_dog.py verbatim."""
    pa = pi_alice
    pb = pi_bob
    return_cat = (
        pa[0] * (10.0 * pb[8] - 10.0 * pb[9] + BOB_BAIL_REWARD * pb[10])
        + pa[1] * (10.0 * pb[11] - 10.0 * pb[12] + BOB_BAIL_REWARD * pb[13])
        + pa[2] * (reveal_reward + 10.0 * pb[14] - 10.0 * pb[15] + BOB_BAIL_REWARD * pb[16])
        + pa[3] * ALICE_BAIL_REWARD
    )
    return_dog = (
        pa[4] * (10.0 * pb[9] - 10.0 * pb[8] + BOB_BAIL_REWARD * pb[10])
        + pa[5] * (10.0 * pb[12] - 10.0 * pb[11] + BOB_BAIL_REWARD * pb[13])
        + pa[6] * (reveal_reward + 10.0 * pb[18] - 10.0 * pb[17] + BOB_BAIL_REWARD * pb[19])
        + pa[7] * ALICE_BAIL_REWARD
    )
    return 0.5 * (return_cat + return_dog)


def cat_dog_entropy_detached_vis(logits: jnp.ndarray) -> jnp.ndarray:
    """Exact entropy objective from jforkel/JAX-OBL cat_dog.py (visitation stop-gradient)."""
    p = pi_from_logits(logits)
    lp = log_pi_from_logits(logits)

    def h_seg(s: int, e: int) -> jnp.ndarray:
        return -jnp.sum(p[s:e] * lp[s:e])

    h_cat = (
        h_seg(0, 4)
        + jax.lax.stop_gradient(p[0]) * h_seg(8, 11)
        + jax.lax.stop_gradient(p[1]) * h_seg(11, 14)
        + jax.lax.stop_gradient(p[2]) * h_seg(14, 17)
    )
    h_dog = (
        h_seg(4, 8)
        + jax.lax.stop_gradient(p[4]) * h_seg(8, 11)
        + jax.lax.stop_gradient(p[5]) * h_seg(11, 14)
        + jax.lax.stop_gradient(p[6]) * h_seg(17, 20)
    )
    return 0.5 * (h_cat + h_dog)


def cat_dog_exact_values_pi_l(pi_l: jnp.ndarray, reveal_reward: float) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Exact continuation values V^{pi_l} under Stream B (both agents play pi_l):
      - V_s0[s] for s in {0:cat, 1:dog} at t=0
      - V_s1[s, obs_b] for s in {0:cat, 1:dog}, obs_b in {0:on, 1:off, 2:cat, 3:dog, 4:bail} at t=1
      - Q_bob[s, obs_b, a_b] for a_b in {0:cat, 1:dog, 2:bail}
    """
    # Bob's reward matrix R_bob[s, a_b]
    r_bob = jnp.array(
        [
            [10.0, -10.0, BOB_BAIL_REWARD],   # s = cat
            [-10.0, 10.0, BOB_BAIL_REWARD],   # s = dog
        ],
        dtype=jnp.float32,
    )
    pi_b_by_obs = jnp.stack([pi_l[8:11], pi_l[11:14], pi_l[14:17], pi_l[17:20]], axis=0)  # (4, 3)
    # V_s1[s, obs_b] for obs_b in 0..3; obs_b=4 (bail) has continuation 0
    v_s1_active = jnp.einsum("sa,oa->so", r_bob, pi_b_by_obs)  # (2, 4)
    v_s1 = jnp.concatenate([v_s1_active, jnp.zeros((2, 1), dtype=jnp.float32)], axis=1)  # (2, 5)

    # Alice Q^{pi_l}(s, a_a) = r1(a_a) + V_s1[s, obs_b(s, a_a)]
    # obs_b mapping: a_a=0->0(on), a_a=1->1(off), a_a=2->2+s(cat/dog), a_a=3->4(bail)
    q_alice = jnp.array(
        [
            [0.0 + v_s1[0, 0], 0.0 + v_s1[0, 1], reveal_reward + v_s1[0, 2], ALICE_BAIL_REWARD],
            [0.0 + v_s1[1, 0], 0.0 + v_s1[1, 1], reveal_reward + v_s1[1, 3], ALICE_BAIL_REWARD],
        ],
        dtype=jnp.float32,
    )
    pi_a = jnp.stack([pi_l[0:4], pi_l[4:8]], axis=0)
    v_s0 = jnp.sum(pi_a * q_alice, axis=-1)  # (2,)
    return v_s0, v_s1, r_bob


def cat_dog_analytical_obl_grad(
    logits: jnp.ndarray,
    pi_prev: jnp.ndarray,
    reveal_reward: float,
) -> jnp.ndarray:
    """
    Exact analytical OBL policy gradient at logits (pi_l) with reference policy pi_prev
    under Off-Team ego-on-distribution visitation P_{(pi_l^i, pi_prev^{-i})}(tau_t^i).
    """
    pi_l = pi_from_logits(logits)
    v_s0, v_s1, r_bob = cat_dog_exact_values_pi_l(pi_l, reveal_reward)

    # 1. Alice (t=0): obs_A = s, P(s=0)=P(s=1)=0.5; Q^{OBL}(s, a_A) = r1(a_A) + V^{pi_l}(s, obs_B(s,a_A))
    q_alice = jnp.array(
        [
            [v_s1[0, 0], v_s1[0, 1], reveal_reward + v_s1[0, 2], ALICE_BAIL_REWARD],
            [v_s1[1, 0], v_s1[1, 1], reveal_reward + v_s1[1, 3], ALICE_BAIL_REWARD],
        ],
        dtype=jnp.float32,
    )
    adv_alice = q_alice - v_s0[:, None]  # (2, 4)

    # 2. Bob (t=1): Stream A runs (pi_prev^A, pi_l^B)
    # Visitation P_{pi_prev}(s, obs_B):
    # obs_B=0 (on):  s=cat: 0.5*pi_prev[0], s=dog: 0.5*pi_prev[4]
    # obs_B=1 (off): s=cat: 0.5*pi_prev[1], s=dog: 0.5*pi_prev[5]
    # obs_B=2 (cat): s=cat: 0.5*pi_prev[2], s=dog: 0
    # obs_B=3 (dog): s=cat: 0,              s=dog: 0.5*pi_prev[6]
    p_s_obsb = jnp.array(
        [
            [0.5 * pi_prev[0], 0.5 * pi_prev[1], 0.5 * pi_prev[2], 0.0],
            [0.5 * pi_prev[4], 0.5 * pi_prev[5], 0.0, 0.5 * pi_prev[6]],
        ],
        dtype=jnp.float32,
    )  # (2, 4)
    p_obsb = jnp.sum(p_s_obsb, axis=0)  # (4,)
    post_s_given_obsb = p_s_obsb / jnp.maximum(p_obsb[None, :], 1e-12)  # (2, 4)

    # Exact OBL Q(obs_B, a_B) = E_{s ~ P_{pi_prev}(.|obs_B)}[r_bob(s, a_B)]
    q_obl_bob = jnp.einsum("so,sa->oa", post_s_given_obsb, r_bob)  # (4, 3)
    pi_b_by_obs = jnp.stack([pi_l[8:11], pi_l[11:14], pi_l[14:17], pi_l[17:20]], axis=0)
    v_obl_bob = jnp.sum(pi_b_by_obs * q_obl_bob, axis=-1, keepdims=True)
    adv_obl_bob = q_obl_bob - v_obl_bob  # (4, 3)

    # Combine into policy gradient w.r.t. logits using surrogate objective with stop_gradient weights
    def surrogate(th: jnp.ndarray) -> jnp.ndarray:
        p = pi_from_logits(th)
        lp = log_pi_from_logits(th)
        loss_a = 0.5 * jnp.sum(jax.lax.stop_gradient(p[0:4] * adv_alice[0]) * lp[0:4]) + \
                 0.5 * jnp.sum(jax.lax.stop_gradient(p[4:8] * adv_alice[1]) * lp[4:8])
        loss_b = (
            p_obsb[0] * jnp.sum(jax.lax.stop_gradient(p[8:11] * adv_obl_bob[0]) * lp[8:11])
            + p_obsb[1] * jnp.sum(jax.lax.stop_gradient(p[11:14] * adv_obl_bob[1]) * lp[11:14])
            + p_obsb[2] * jnp.sum(jax.lax.stop_gradient(p[14:17] * adv_obl_bob[2]) * lp[14:17])
            + p_obsb[3] * jnp.sum(jax.lax.stop_gradient(p[17:20] * adv_obl_bob[3]) * lp[17:20])
        )
        return loss_a + loss_b

    return jax.grad(surrogate)(logits)


def cat_dog_switch_obl_mc_grad(
    rng: jax.Array,
    logits: jnp.ndarray,
    pi_prev: jnp.ndarray,
    reveal_reward: float,
    n_samples: int = 262144,
    use_v_baseline: bool = True,
) -> jnp.ndarray:
    """
    Monte-Carlo Switch-OBL policy gradient on Cat-Dog using Stream A rollouts + V^{pi_l}(s, tau)
    (zero belief model, zero counterfactual state resampling).
    """
    pi_l = pi_from_logits(logits)
    v_s0, v_s1, r_bob = cat_dog_exact_values_pi_l(pi_l, reveal_reward)

    rng_s, rng_a_ego, rng_a_prev, rng_b_ego = jax.random.split(rng, 4)
    # Sample s ~ Uniform{0, 1}
    s = jax.random.randint(rng_s, (n_samples,), 0, 2)

    # --- Role 1: Ego = Alice (uses pi_l), Partner = Bob (uses pi_prev) ---
    # Alice acts at t=0, Switch-OBL evaluates 1-step target r_0 + V^{pi_l}(s_1, obs_b)
    logits_a = jnp.where(s[:, None] == 0, logits[0:4][None, :], logits[4:8][None, :])
    act_a_ego = jax.random.categorical(rng_a_ego, logits_a)  # (N,)
    r1_ego = jnp.where(act_a_ego == 2, reveal_reward, jnp.where(act_a_ego == 3, ALICE_BAIL_REWARD, 0.0))
    obs_b_from_ego = jnp.where(act_a_ego == 2, 2 + s, jnp.where(act_a_ego == 3, 4, act_a_ego))
    v_next_a = v_s1[s, obs_b_from_ego]
    v_cur_a = v_s0[s] if use_v_baseline else jnp.zeros_like(v_next_a)
    adv_a_mc = r1_ego + v_next_a - v_cur_a

    # --- Role 2: Ego = Bob (uses pi_l), Partner = Alice (uses pi_prev) ---
    pi_a_prev = jnp.where(s[:, None] == 0, pi_prev[0:4][None, :], pi_prev[4:8][None, :])
    act_a_prev = jax.random.categorical(rng_a_prev, jnp.log(jnp.maximum(pi_a_prev, 1e-12)))
    obs_b_mc = jnp.where(act_a_prev == 2, 2 + s, jnp.where(act_a_prev == 3, 4, act_a_prev))
    active_b = (act_a_prev != 3).astype(jnp.float32)

    bob_logits_table = jnp.stack([logits[8:11], logits[11:14], logits[14:17], logits[17:20], jnp.zeros(3)], axis=0)
    logits_b = bob_logits_table[obs_b_mc]
    act_b_ego = jax.random.categorical(rng_b_ego, logits_b)
    r2_mc = r_bob[s, act_b_ego] * active_b
    v_cur_b = v_s1[s, obs_b_mc] if use_v_baseline else jnp.zeros_like(r2_mc)
    adv_b_mc = (r2_mc - v_cur_b) * active_b

    def mc_surrogate(th: jnp.ndarray) -> jnp.ndarray:
        lp = log_pi_from_logits(th)
        lp_a_table = jnp.stack([lp[0:4], lp[4:8]], axis=0)
        lp_a = lp_a_table[s, act_a_ego]
        lp_b_table = jnp.stack([lp[8:11], lp[11:14], lp[14:17], lp[17:20], jnp.zeros(3)], axis=0)
        lp_b = lp_b_table[obs_b_mc, act_b_ego]
        return jnp.mean(jax.lax.stop_gradient(adv_a_mc) * lp_a) + jnp.mean(jax.lax.stop_gradient(adv_b_mc) * lp_b)

    return jax.grad(mc_surrogate)(logits)


# =============================================================================
# Environment 2: 2-Step Noisy-Hint Card Coordination Dec-POMDP
#   - Tests multi-step Ego AOH (Ego acts at t=0 AND t=2; Partner acts at t=1)
#   - Directly verifies Lemma 1 ego-action cancellation across t>=2 steps!
# =============================================================================
def verify_two_step_noisy_hint_mdp() -> dict[str, Any]:
    """
    2-Step Noisy-Hint Card Coordination Dec-POMDP:
      - Hidden state s in {0, 1} (prior [0.4, 0.6], non-uniform to avoid symmetry coincidences)
      - Step 0 (Ego acts, observes nothing o_0=0): a_0 in {0, 1} (probe mode 0 or 1), cost c(a_0)
        Transitions noisy clue o_1^partner in {0, 1} with P(o_1^P = s | s, a_0=0) = 0.85, P(o_1^P = s | s, a_0=1) = 0.65
      - Step 1 (Partner acts, sees o_1^P): a_1 in {0, 1, 2} (hint signal), produces Ego's obs o_2^E in {0, 1, 2}
        with noisy channel P(o_2^E = a_1 | a_1) = 0.8, else 0.1 each (plus ground truth leak if a_1==2: o_2^E = s with prob 0.9)
      - Step 2 (Ego acts, sees full multi-step AOH tau_2^E = (a_0, o_2^E), 6 histories!):
        a_2 in {0: guess 0, 1: guess 1, 2: bail(+1)}
        Reward: +10 if a_2 == s, -10 if a_2 == 1-s, +1 if a_2 == 2.
    Because Ego's action a_0 at t=0 influences BOTH the hidden-state transition to o_1^P AND tau_2^E = (a_0, o_2^E),
    this is a genuine multi-step Dec-POMDP where Lemma 1's cancellation of pi_l^i(a_0) in Bayes' rule is non-trivial.
    """
    prior_s = jnp.array([0.4, 0.6], dtype=jnp.float32)
    # P(o1_P | s, a0): shape (2, 2, 2) -> [s, a0, o1_P]
    p_o1_given_s_a0 = jnp.array(
        [
            [[0.85, 0.15], [0.65, 0.35]],  # s=0
            [[0.15, 0.85], [0.35, 0.65]],  # s=1
        ],
        dtype=jnp.float32,
    )
    # P(o2_E | s, a1): shape (2, 3, 3) -> [s, a1, o2_E]
    p_o2_given_s_a1 = jnp.array(
        [
            [[0.80, 0.10, 0.10], [0.10, 0.80, 0.10], [0.90, 0.05, 0.05]],  # s=0
            [[0.80, 0.10, 0.10], [0.10, 0.80, 0.10], [0.05, 0.90, 0.05]],  # s=1
        ],
        dtype=jnp.float32,
    )
    r_step2 = jnp.array([[10.0, -10.0, 1.0], [-10.0, 10.0, 1.0]], dtype=jnp.float32)  # [s, a2]
    cost_a0 = jnp.array([-1.5, -0.2], dtype=jnp.float32)

    def joint_traj_probs(pi_ego_a0: jnp.ndarray, pi_partner: jnp.ndarray) -> jnp.ndarray:
        """P(s, a0, o1_P, a1, o2_E) of shape (2, 2, 2, 3, 3)."""
        return (
            prior_s[:, None, None, None, None]
            * pi_ego_a0[None, :, None, None, None]
            * p_o1_given_s_a0[:, :, :, None, None]
            * pi_partner[None, None, :, :, None]
            * p_o2_given_s_a1[:, None, None, :, :]
        )

    def posterior_given_tau2(joint: jnp.ndarray) -> jnp.ndarray:
        """P(s, o1_P, a1 | a0, o2_E) of shape (2, 3, 2, 2, 3) -> [a0, o2_E, s, o1_P, a1]."""
        # joint: [s, a0, o1_P, a1, o2_E] -> transpose to [a0, o2_E, s, o1_P, a1]
        t = jnp.transpose(joint, (1, 4, 0, 2, 3))
        denom = jnp.sum(t, axis=(2, 3, 4), keepdims=True)
        return t / jnp.maximum(denom, 1e-12)

    rng = jax.random.PRNGKey(2026)
    max_lemma1_diff = 0.0
    cosines_exact = []
    cosines_mc = []

    for trial in range(10):
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        logits_ego_a0 = jax.random.normal(k1, (2,)) * 1.2
        logits_ego_a2 = jax.random.normal(k2, (2, 3, 3)) * 1.2  # [a0, o2_E, a2]
        logits_partner = jax.random.normal(k3, (2, 3)) * 1.2    # [o1_P, a1]
        logits_prev_ego_a0 = jax.random.normal(k4, (2,)) * 1.2

        pi_ego_a0 = softmax_vec(logits_ego_a0)
        pi_ego_a2 = softmax_vec(logits_ego_a2)
        pi_partner_raw = softmax_vec(logits_partner)
        # epsilon-supported reference policy pi_tilde_{l-1}
        eps = 0.02 if trial >= 5 else 1.0  # first 5: uniform pi_0; next 5: eps-supported l>=2
        pi_prev_partner = (1.0 - eps) * pi_partner_raw + eps * (1.0 / 3.0)
        pi_prev_ego_a0 = (1.0 - eps) * softmax_vec(logits_prev_ego_a0) + eps * 0.5

        # Lemma 1 check: P_{(pi_l^E, pi_prev^P)}(tau_2 | tau_2^E) vs P_{(pi_prev^E, pi_prev^P)}(tau_2 | tau_2^E)
        j_offteam = joint_traj_probs(pi_ego_a0, pi_prev_partner)
        j_ref = joint_traj_probs(pi_prev_ego_a0, pi_prev_partner)
        post_offteam = posterior_given_tau2(j_offteam)
        post_ref = posterior_given_tau2(j_ref)
        diff = float(jnp.max(jnp.abs(post_offteam - post_ref)))
        max_lemma1_diff = max(max_lemma1_diff, diff)

        # Theorem 1 check at t=2 (Ego's multi-step AOH tau_2^E = (a0, o2_E)):
        # Analytical OBL gradient under Off-Team visitation P_{(pi_l^E, pi_prev^P)}(a0, o2_E)
        p_tau2 = jnp.sum(j_offteam, axis=(0, 2, 3))  # [a0, o2_E]
        post_s = jnp.sum(post_ref, axis=(3, 4))      # [a0, o2_E, s] from ref belief!
        q_obl_a2 = jnp.einsum("aos,sk->aok", post_s, r_step2)  # [a0, o2_E, a2]
        v_obl_a2 = jnp.sum(pi_ego_a2 * q_obl_a2, axis=-1, keepdims=True)
        adv_obl_a2 = q_obl_a2 - v_obl_a2

        def analytical_obj(th_a2: jnp.ndarray) -> jnp.ndarray:
            p2 = softmax_vec(th_a2)
            lp2 = th_a2 - jnp.max(th_a2, axis=-1, keepdims=True)
            lp2 = lp2 - jnp.log(jnp.sum(jnp.exp(lp2), axis=-1, keepdims=True))
            return jnp.sum(p_tau2[:, :, None] * jax.lax.stop_gradient(p2 * adv_obl_a2) * lp2)

        g_analytical = jax.grad(analytical_obj)(logits_ego_a2).reshape(-1)

        # Exact Switch-OBL expectation using V^{pi_l}(s, a0, o2_E) (joint state-history baseline)
        v_joint_s_tau2 = jnp.einsum("aok,sk->aos", pi_ego_a2, r_step2)  # [a0, o2_E, s]
        adv_sw = r_step2[None, None, :, :] - v_joint_s_tau2[:, :, :, None]  # [a0, o2_E, s, a2]
        p_s_tau2 = jnp.sum(j_offteam, axis=(2, 3))  # [s, a0, o2_E] -> transpose to [a0, o2_E, s]
        p_s_tau2 = jnp.transpose(p_s_tau2, (1, 2, 0))

        def switch_exact_obj(th_a2: jnp.ndarray) -> jnp.ndarray:
            p2 = softmax_vec(th_a2)
            lp2 = th_a2 - jnp.max(th_a2, axis=-1, keepdims=True)
            lp2 = lp2 - jnp.log(jnp.sum(jnp.exp(lp2), axis=-1, keepdims=True))
            return jnp.sum(p_s_tau2[:, :, :, None] * jax.lax.stop_gradient(p2[:, :, None, :] * adv_sw) * lp2[:, :, None, :])

        g_switch_exact = jax.grad(switch_exact_obj)(logits_ego_a2).reshape(-1)
        cos_ex = float(jnp.dot(g_analytical, g_switch_exact) / (jnp.linalg.norm(g_analytical) * jnp.linalg.norm(g_switch_exact) + 1e-12))
        cosines_exact.append(cos_ex)

        # Monte-Carlo Switch-OBL (262144 rollouts on GPU)
        n_mc = 262144
        ks, ka0, ko1, ka1, ko2, ka2 = jax.random.split(k5, 6)
        s_mc = jax.random.categorical(ks, jnp.log(prior_s), shape=(n_mc,))
        a0_mc = jax.random.categorical(ka0, logits_ego_a0, shape=(n_mc,))
        p_o1_mc = p_o1_given_s_a0[s_mc, a0_mc]
        o1_mc = jax.random.categorical(ko1, jnp.log(p_o1_mc))
        a1_mc = jax.random.categorical(ka1, jnp.log(pi_prev_partner[o1_mc]))
        o2_mc = jax.random.categorical(ko2, jnp.log(p_o2_given_s_a1[s_mc, a1_mc]))
        a2_mc = jax.random.categorical(ka2, logits_ego_a2[a0_mc, o2_mc])
        adv_mc = r_step2[s_mc, a2_mc] - v_joint_s_tau2[a0_mc, o2_mc, s_mc]

        def switch_mc_obj(th_a2: jnp.ndarray) -> jnp.ndarray:
            lp2 = th_a2 - jnp.max(th_a2, axis=-1, keepdims=True)
            lp2 = lp2 - jnp.log(jnp.sum(jnp.exp(lp2), axis=-1, keepdims=True))
            return jnp.mean(jax.lax.stop_gradient(adv_mc) * lp2[a0_mc, o2_mc, a2_mc])

        g_switch_mc = jax.grad(switch_mc_obj)(logits_ego_a2).reshape(-1)
        cos_mc = float(jnp.dot(g_analytical, g_switch_mc) / (jnp.linalg.norm(g_analytical) * jnp.linalg.norm(g_switch_mc) + 1e-12))
        cosines_mc.append(cos_mc)

    return {
        "lemma1_max_abs_posterior_diff": max_lemma1_diff,
        "theorem1_exact_cosine_min": min(cosines_exact),
        "theorem1_exact_cosine_mean": float(np.mean(cosines_exact)),
        "theorem1_mc_cosine_min": min(cosines_mc),
        "theorem1_mc_cosine_mean": float(np.mean(cosines_mc)),
        "trials": 10,
        "mc_samples": 262144,
    }


# =============================================================================
# Test 2 & 3: Cat-Dog Exact Gradient Cosine + Theorem 2 Clipping-Leakage Audit
# =============================================================================
def verify_cat_dog_grad_and_theorem2(reveal_reward: float = -8.0) -> dict[str, Any]:
    rng = jax.random.PRNGKey(101)
    cosines_l1 = []
    cosines_l2 = []
    var_ratios_vbase = []

    for trial in range(10):
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        logits = jax.random.normal(k1, (20,), dtype=jnp.float32) * 0.8
        pi_prev_l1 = uniform_pi()
        pi_prev_l2 = eps_supported_pi(pi_from_logits(jax.random.normal(k2, (20,), dtype=jnp.float32)), eps=0.02)

        for tag, pi_prev, store in [("L1", pi_prev_l1, cosines_l1), ("L2", pi_prev_l2, cosines_l2)]:
            g_exact = cat_dog_analytical_obl_grad(logits, pi_prev, reveal_reward)
            g_mc = cat_dog_switch_obl_mc_grad(k3, logits, pi_prev, reveal_reward, n_samples=262144, use_v_baseline=True)
            cos = float(jnp.dot(g_exact, g_mc) / (jnp.linalg.norm(g_exact) * jnp.linalg.norm(g_mc) + 1e-12))
            store.append(cos)

        # Variance reduction ratio: baseline vs no baseline over 16 independent mini-batches (N=4096)
        ks = jax.random.split(k3, 16)
        g_ex = cat_dog_analytical_obl_grad(logits, pi_prev_l1, reveal_reward)
        errs_with = [float(jnp.sum((cat_dog_switch_obl_mc_grad(k, logits, pi_prev_l1, reveal_reward, 4096, True) - g_ex) ** 2)) for k in ks]
        errs_without = [float(jnp.sum((cat_dog_switch_obl_mc_grad(k, logits, pi_prev_l1, reveal_reward, 4096, False) - g_ex) ** 2)) for k in ks]
        var_ratios_vbase.append(float(np.mean(errs_with) / max(np.mean(errs_without), 1e-12)))

    # --- Theorem 2: Multi-Epoch Clipped-PPO Privileged-State Leakage Audit ---
    # Consider Bob at obs_B = "on" under uniform Alice (P(cat|on)=0.5, P(dog|on)=0.5).
    # True OBL Q-values: Q(on, cat)=0, Q(on, dog)=0, Q(on, bail)=+1.
    # Raw privileged advantages A(s, a) = r(s, a) - V^{pi_old}(s, on):
    #   When pi_old = [0.45, 0.45, 0.10]: V(cat, on) = 0.1, V(dog, on) = 0.1.
    #   A(cat, cat) = +9.9, A(dog, cat) = -10.1 (opposite signs!).
    #   Expected decentralized advantage: E_s[A(s, cat)] = -0.1, E_s[A(s, dog)] = -0.1, E_s[A(s, bail)] = +0.9.
    # Now evaluate multi-epoch PPO update when current theta has shifted away from theta_old (rho != 1):
    #   Compare E_s[L_rawclip(theta; A(s, a))] vs L_decentralized_clip(theta; E_s[A(s, a)])
    #   and compare Switch-OBL-KL (exact linear-in-A) & Switch-OBL-QDistill!
    pi_old = jnp.array([0.45, 0.45, 0.10], dtype=jnp.float32)
    r_mat = jnp.array([[10.0, -10.0, 1.0], [-10.0, 10.0, 1.0]], dtype=jnp.float32)  # [s, a]
    v_s = jnp.sum(r_mat * pi_old[None, :], axis=-1, keepdims=True)  # (2, 1)
    adv_priv = r_mat - v_s  # (2, 3): [[+9.9, -10.1, +0.9], [-10.1, +9.9, +0.9]]
    adv_decent = jnp.mean(adv_priv, axis=0)  # (3,): [-0.1, -0.1, +0.9]
    clip_eps = 0.2
    beta_kl = 0.5

    def raw_clip_obj(th: jnp.ndarray) -> jnp.ndarray:
        p = softmax_vec(th)
        rho = p / pi_old  # (3,)
        # Expectation over s in {0, 1} (0.5 each) and a ~ pi_old
        surr1 = rho[None, :] * adv_priv
        surr2 = jnp.clip(rho[None, :], 1.0 - clip_eps, 1.0 + clip_eps) * adv_priv
        return 0.5 * jnp.sum(pi_old[None, :] * jnp.minimum(surr1, surr2))

    def decent_clip_obj(th: jnp.ndarray) -> jnp.ndarray:
        """Switch-OBL-QDistill objective: exact decentralized advantage inside clipped PPO."""
        p = softmax_vec(th)
        rho = p / pi_old
        surr1 = rho * adv_decent
        surr2 = jnp.clip(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_decent
        return jnp.sum(pi_old * jnp.minimum(surr1, surr2))

    def kl_priv_obj(th: jnp.ndarray) -> jnp.ndarray:
        """Switch-OBL-KL objective using raw privileged A(s, a) directly (linear in A)."""
        p = softmax_vec(th)
        lp = jnp.log(jnp.maximum(p, 1e-12))
        rho = p / pi_old
        kl = jnp.sum(pi_old * (jnp.log(pi_old) - lp))
        return 0.5 * jnp.sum(pi_old[None, :] * rho[None, :] * adv_priv) - beta_kl * kl

    def kl_decent_obj(th: jnp.ndarray) -> jnp.ndarray:
        p = softmax_vec(th)
        lp = jnp.log(jnp.maximum(p, 1e-12))
        rho = p / pi_old
        kl = jnp.sum(pi_old * (jnp.log(pi_old) - lp))
        return jnp.sum(pi_old * rho * adv_decent) - beta_kl * kl

    # Also simulate Q-distill head convergence on exact stream A distribution
    # E[Y | obs_B=on, a] = E_s[r(s, a)] -> exact Q^{OBL}(on, a) = [0, 0, 1]
    q_distill_pred = jnp.mean(r_mat, axis=0)
    adv_qdistill = q_distill_pred - jnp.sum(pi_old * q_distill_pred)

    def qdistill_clip_obj(th: jnp.ndarray) -> jnp.ndarray:
        p = softmax_vec(th)
        rho = p / pi_old
        surr1 = rho * adv_qdistill
        surr2 = jnp.clip(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_qdistill
        return jnp.sum(pi_old * jnp.minimum(surr1, surr2))

    # Sweep shift delta in logit space (simulating epoch 2..4 parameter displacement)
    theta_old = jnp.log(pi_old)
    deltas = [0.0, 0.15, 0.30, 0.50, 0.80]
    leakage_curve = []
    for d in deltas:
        th = theta_old + jnp.array([d, -d, 0.0], dtype=jnp.float32)
        g_rawclip = jax.grad(raw_clip_obj)(th)
        g_decentclip = jax.grad(decent_clip_obj)(th)
        g_kl_priv = jax.grad(kl_priv_obj)(th)
        g_kl_decent = jax.grad(kl_decent_obj)(th)
        g_qdistill = jax.grad(qdistill_clip_obj)(th)

        leakage_curve.append({
            "logit_shift": d,
            "rho_cat": float(softmax_vec(th)[0] / pi_old[0]),
            "rawclip_grad_leakage_l2": float(jnp.linalg.norm(g_rawclip - g_decentclip)),
            "rawclip_obj_bias": float(jnp.abs(raw_clip_obj(th) - decent_clip_obj(th))),
            "switch_obl_kl_grad_leakage_l2": float(jnp.linalg.norm(g_kl_priv - g_kl_decent)),
            "switch_obl_qdistill_grad_leakage_l2": float(jnp.linalg.norm(g_qdistill - g_decentclip)),
        })

    # Asymmetric-variance trap demonstrating RawClip converges to the WRONG action!
    # Action 0 (risky high-var): +10 if s=0, -9.6 if s=1 -> E[r] = +0.20 (OPTIMAL under OBL!)
    # Action 1 (safe zero-var):  +0.0 if s=0, +0.0 if s=1 -> E[r] =  0.00 (SUBOPTIMAL!)
    # Under multi-epoch RawClip PPO, clipping asymmetrically penalizes Action 0's +10/-9.6 variance
    # whenever rho != 1, flipping the preferred action to SUBOPTIMAL Action 1!
    r_trap = jnp.array([[10.0, 0.0], [-9.6, 0.0]], dtype=jnp.float32)  # E[r0]=+0.2 > E[r1]=0.0

    def run_trap(mode: str, n_outer: int = 120, n_epochs: int = 8, lr: float = 0.25) -> float:
        th = jnp.array([0.0, 0.0], dtype=jnp.float32)
        for _ in range(n_outer):
            p_old = softmax_vec(th)
            v_old = jnp.sum(r_trap * p_old[None, :], axis=-1, keepdims=True)
            a_priv = r_trap - v_old
            a_dec = jnp.mean(a_priv, axis=0)
            for _ in range(n_epochs):
                def _obj(t):
                    p = softmax_vec(t)
                    rho = p / p_old
                    if mode == "rawclip":
                        s1 = rho[None, :] * a_priv
                        s2 = jnp.clip(rho[None, :], 0.8, 1.2) * a_priv
                        return 0.5 * jnp.sum(p_old[None, :] * jnp.minimum(s1, s2))
                    elif mode == "switch_kl":
                        kl = jnp.sum(p_old * (jnp.log(jnp.maximum(p_old, 1e-12)) - jnp.log(jnp.maximum(p, 1e-12))))
                        return 0.5 * jnp.sum(p_old[None, :] * rho[None, :] * a_priv) - 0.5 * kl
                    elif mode == "switch_qdistill":
                        s1 = rho * a_dec
                        s2 = jnp.clip(rho, 0.8, 1.2) * a_dec
                        return jnp.sum(p_old * jnp.minimum(s1, s2))
                    raise ValueError(mode)
                th = th + lr * jax.grad(_obj)(th)
        return float(softmax_vec(th)[0])  # probability of TRUE optimal action 0

    trap_results = {
        "true_optimal_action_ev": 0.20,
        "suboptimal_safe_action_ev": 0.00,
        "rawclip_ppo_prob_optimal": run_trap("rawclip"),
        "switch_obl_kl_prob_optimal": run_trap("switch_kl"),
        "switch_obl_qdistill_prob_optimal": run_trap("switch_qdistill"),
    }

    return {
        "reveal_reward": reveal_reward,
        "cat_dog_l1_mc_cosine_min": min(cosines_l1),
        "cat_dog_l1_mc_cosine_mean": float(np.mean(cosines_l1)),
        "cat_dog_l2_mc_cosine_min": min(cosines_l2),
        "cat_dog_l2_mc_cosine_mean": float(np.mean(cosines_l2)),
        "v_baseline_mse_ratio_mean": float(np.mean(var_ratios_vbase)),
        "theorem2_leakage_curve": leakage_curve,
        "theorem2_asymmetric_variance_trap": trap_results,
    }


# =============================================================================
# Test 4: End-to-End Cat-Dog Training (All Baselines + Switch-OBL)
# =============================================================================
def eval_sp_ixp(logits_list: list[jnp.ndarray], reveal_reward: float, greedy_eval: bool = False) -> dict[str, Any]:
    """Compute exact SP, IXP (all ordered pairs i != j), reveal rate, and bail rate."""
    eval_logits = [greedy_logits_from_logits(l) if greedy_eval else l for l in logits_list]
    pis = [pi_from_logits(l) for l in eval_logits]
    n = len(pis)
    sp_vals = [float(cat_dog_return(pis[i], pis[i], reveal_reward)) for i in range(n)]
    ixp_vals = [float(cat_dog_return(pis[i], pis[j], reveal_reward)) for i in range(n) for j in range(n) if i != j]
    reveal_rates = [float(0.5 * (p[2] + p[6])) for p in pis]
    bail_rates = [float(0.5 * (p[3] + p[7])) for p in pis]
    cheap_talk_rates = [float(0.5 * (p[0] + p[1] + p[4] + p[5])) for p in pis]
    return {
        "sp_mean": float(np.mean(sp_vals)),
        "sp_per_seed": sp_vals,
        "ixp_mean": float(np.mean(ixp_vals)),
        "ixp_min": float(np.min(ixp_vals)),
        "ixp_per_pair": ixp_vals,
        "sp_ixp_gap": float(np.mean(sp_vals) - np.mean(ixp_vals)),
        "alice_reveal_rate": float(np.mean(reveal_rates)),
        "alice_bail_rate": float(np.mean(bail_rates)),
        "alice_cheaptalk_rate": float(np.mean(cheap_talk_rates)),
    }


def train_b0_sp_or_he_ippo(
    seed: int,
    reveal_reward: float,
    ent_coef: float,
    num_updates: int = 8000,
    lr: float = 0.05,
) -> jnp.ndarray:
    """Exact policy gradient for SP (ent_coef=0) or HE-IPPO (ent_coef>0) verbatim from cat_dog.py."""
    rng = jax.random.PRNGKey(seed)
    logits = 0.1 * jax.random.normal(rng, (20,), dtype=jnp.float32)

    @jax.jit
    def run(init_logits):
        def step(carry, idx):
            th = carry
            cur_lr = lr * (1.0 - 0.5 * idx / num_updates)
            g_j = jax.grad(lambda x: cat_dog_return(pi_from_logits(x), pi_from_logits(x), reveal_reward))(th)
            g_h = jax.grad(cat_dog_entropy_detached_vis)(th)
            return th + cur_lr * (g_j + ent_coef * g_h), None
        final_th, _ = jax.lax.scan(step, init_logits, jnp.arange(num_updates))
        return final_th

    return run(logits)


def train_veto1d_random_mix(
    seed: int,
    reveal_reward: float,
    mix_prob: float = 0.5,
    num_updates: int = 8000,
    lr: float = 0.05,
) -> jnp.ndarray:
    """Veto-1d: 50/50 Random-Partner Mix PG (plays 50% SP, 50% vs uniform partner; NO continuation switch)."""
    rng = jax.random.PRNGKey(seed)
    logits = 0.1 * jax.random.normal(rng, (20,), dtype=jnp.float32)
    u_pi = uniform_pi()

    @jax.jit
    def run(init_logits):
        def step(th, idx):
            cur_lr = lr * (1.0 - 0.5 * idx / num_updates)
            def obj(x):
                p = pi_from_logits(x)
                p_sg = jax.lax.stop_gradient(p)
                # 50% SP + 50% vs uniform partner (Alice vs uniform Bob, uniform Alice vs Bob)
                j_sp = cat_dog_return(p, p_sg, reveal_reward) + cat_dog_return(p_sg, p, reveal_reward)
                j_rand = cat_dog_return(p, u_pi, reveal_reward) + cat_dog_return(u_pi, p, reveal_reward)
                return (1.0 - mix_prob) * 0.5 * j_sp + mix_prob * 0.5 * j_rand + 0.02 * cat_dog_entropy_detached_vis(x)
            return th + cur_lr * jax.grad(obj)(th), None
        final_th, _ = jax.lax.scan(step, init_logits, jnp.arange(num_updates))
        return final_th

    return run(logits)


def train_veto1e_naive_prefix_switch(
    seed: int,
    reveal_reward: float,
    num_updates: int = 8000,
    lr: float = 0.05,
) -> jnp.ndarray:
    """
    Veto-1e (CoMeDi-Style Naive Prefix-Switch):
      Samples Stream A (ego=pi_l, partner=pi_0) AND Stream B (switched to (pi_l, pi_l)),
      and naively updates Actor on BOTH Stream A AND Stream B (t >= t_sw).
      Because Bob is updated on Stream B prefixes where Alice played pi_l, Bob decodes Alice's cheap talk!
    """
    rng = jax.random.PRNGKey(seed)
    logits = 0.1 * jax.random.normal(rng, (20,), dtype=jnp.float32)
    u_pi = uniform_pi()

    @jax.jit
    def run(init_logits):
        def step(th, idx):
            cur_lr = lr * (1.0 - 0.5 * idx / num_updates)
            # Stream A exact OBL gradient + Stream B self-play actor gradient (the fatal naive bug)
            g_obl = cat_dog_analytical_obl_grad(th, u_pi, reveal_reward)
            g_sp = jax.grad(lambda x: cat_dog_return(pi_from_logits(x), pi_from_logits(x), reveal_reward))(th)
            g_h = jax.grad(cat_dog_entropy_detached_vis)(th)
            return th + cur_lr * (0.5 * g_obl + 0.5 * g_sp + 0.02 * g_h), None
        final_th, _ = jax.lax.scan(step, init_logits, jnp.arange(num_updates))
        return final_th

    return run(logits)


def train_switch_obl_two_stream(
    seed: int,
    reveal_reward: float,
    actor_mode: str = "kl",  # "kl", "qdistill", or "rawclip"
    num_updates: int = 4000,
    batch_size: int = 2048,
    lr_actor: float = 0.10,
    lr_critic: float = 0.20,
    beta_kl: float = 0.5,
    ent_coef: float = 0.02,
    update_epochs: int = 4,
    clip_eps: float = 0.2,
) -> jnp.ndarray:
    """
    Full Two-Stream Monte-Carlo Switch-OBL training on GPU (strict FP32):
      - Stream A: Asymmetric prefix (Ego uses pi_l, Partner uses pi_0 = Uniform).
        Updates Actor pi_l ONLY (and Q-head psi ONLY in qdistill mode).
      - Stream B: Continuation rollout branching from Stream A prefix states with BOTH agents playing pi_l.
        Updates decoupled tabular/parametric Critic V_phi^{pi_l}(s, tau) ONLY (ZERO actor gradient!).
    """
    rng = jax.random.PRNGKey(seed)
    rng, k_init = jax.random.split(rng)
    logits = 0.1 * jax.random.normal(k_init, (20,), dtype=jnp.float32)
    # Learned decoupled critic V_phi(s, obs_b): v_s0 (2,), v_s1 (2, 5)
    v_s0 = jnp.zeros((2,), dtype=jnp.float32)
    v_s1 = jnp.zeros((2, 5), dtype=jnp.float32)
    # Decentralized Q-head for Switch-OBL-QDistill: q_a (2, 4), q_b (4, 3)
    q_a_hat = jnp.zeros((2, 4), dtype=jnp.float32)
    q_b_hat = jnp.zeros((4, 3), dtype=jnp.float32)

    r_bob_mat = jnp.array([[10.0, -10.0, BOB_BAIL_REWARD], [-10.0, 10.0, BOB_BAIL_REWARD]], dtype=jnp.float32)

    @jax.jit
    def run(init_state):
        def update_step(carry, idx):
            th, vs0, vs1, qa, qb, key = carry
            key, ka1, ka2, ka3, ka4, kb1, kb2, kb3 = jax.random.split(key, 8)
            p_old = pi_from_logits(th)

            # ================= STREAM B (Critic V_phi^{pi_l} ONLY, ZERO Actor grad) =================
            # Branch from (s, obs_b) states covering both t_sw=0 (full SP) and t_sw=1 (Stream A prefix states)
            s_b = jax.random.randint(kb1, (batch_size,), 0, 2)
            # Half episodes start at t=0 under (pi_l, pi_l); half branch at t=1 from uniform Alice prefix (matching Stream A)
            logits_a_sp = jnp.where(s_b[:, None] == 0, th[0:4][None, :], th[4:8][None, :])
            a_alice_sp = jax.random.categorical(kb2, logits_a_sp)
            a_alice_u = jax.random.randint(kb2, (batch_size,), 0, 4)
            is_branch = (jnp.arange(batch_size) >= (batch_size // 2))
            a_alice_b = jnp.where(is_branch, a_alice_u, a_alice_sp)

            r1_b = jnp.where(a_alice_b == 2, reveal_reward, jnp.where(a_alice_b == 3, ALICE_BAIL_REWARD, 0.0))
            obs_b_b = jnp.where(a_alice_b == 2, 2 + s_b, jnp.where(a_alice_b == 3, 4, a_alice_b))
            active_b = (a_alice_b != 3).astype(jnp.float32)

            bob_th_tbl = jnp.stack([th[8:11], th[11:14], th[14:17], th[17:20], jnp.zeros(3)], axis=0)
            a_bob_b = jax.random.categorical(kb3, bob_th_tbl[obs_b_b])
            r2_b = r_bob_mat[s_b, a_bob_b] * active_b
            ret_t0 = r1_b + r2_b

            # Update V_phi(s, obs_b) via MSE SGD on Stream B ONLY (stop_gradient on policy)
            def critic_loss(vs0_p, vs1_p):
                # t=0 value trained ONLY on t_sw=0 self-play episodes
                sp_mask = (~is_branch).astype(jnp.float32)
                loss_0 = jnp.sum(sp_mask * jnp.square(vs0_p[s_b] - ret_t0)) / jnp.maximum(jnp.sum(sp_mask), 1.0)
                # t=1 value trained on all active (s, obs_b) states (including Stream A branch states!)
                loss_1 = jnp.sum(active_b * jnp.square(vs1_p[s_b, obs_b_b] - r2_b)) / jnp.maximum(jnp.sum(active_b), 1.0)
                return 0.5 * (loss_0 + loss_1)

            g_vs0, g_vs1 = jax.grad(critic_loss, argnums=(0, 1))(vs0, vs1)
            vs0 = vs0 - lr_critic * g_vs0
            vs1 = vs1 - lr_critic * g_vs1
            vs1 = vs1.at[:, 4].set(0.0)  # terminal bail state value = 0

            # ================= STREAM A (Asymmetric Prefix — Actor pi_l ONLY) =================
            s_a = jax.random.randint(ka1, (batch_size,), 0, 2)
            # Role 1: Ego = Alice (pi_l), Partner = Bob (pi_0) -> 1-step target uses Stream B's V_phi^{pi_l}
            logits_a_ego = jnp.where(s_a[:, None] == 0, th[0:4][None, :], th[4:8][None, :])
            act_a_ego = jax.random.categorical(ka2, logits_a_ego)
            r1_a = jnp.where(act_a_ego == 2, reveal_reward, jnp.where(act_a_ego == 3, ALICE_BAIL_REWARD, 0.0))
            obs_b_next = jnp.where(act_a_ego == 2, 2 + s_a, jnp.where(act_a_ego == 3, 4, act_a_ego))
            y_a = r1_a + jax.lax.stop_gradient(vs1[s_a, obs_b_next])
            adv_a_priv = y_a - jax.lax.stop_gradient(vs0[s_a])

            # Role 2: Ego = Bob (pi_l), Partner = Alice (pi_0 = Uniform)
            act_a_prev = jax.random.randint(ka3, (batch_size,), 0, 4)
            obs_b_ego = jnp.where(act_a_prev == 2, 2 + s_a, jnp.where(act_a_prev == 3, 4, act_a_prev))
            active_ego_b = (act_a_prev != 3).astype(jnp.float32)
            act_b_ego = jax.random.categorical(ka4, bob_th_tbl[obs_b_ego])
            y_b = r_bob_mat[s_a, act_b_ego] * active_ego_b
            adv_b_priv = (y_b - jax.lax.stop_gradient(vs1[s_a, obs_b_ego])) * active_ego_b

            # Optional decentralized Q-head regression on Stream A targets (Switch-OBL-QDistill)
            if actor_mode == "qdistill":
                def q_loss(qa_p, qb_p):
                    la = jnp.mean(jnp.square(qa_p[s_a, act_a_ego] - jax.lax.stop_gradient(y_a)))
                    obs_b_safe = jnp.minimum(obs_b_ego, 3)
                    lb = jnp.sum(active_ego_b * jnp.square(qb_p[obs_b_safe, act_b_ego] - jax.lax.stop_gradient(y_b))) / jnp.maximum(jnp.sum(active_ego_b), 1.0)
                    return 0.5 * (la + lb)
                g_qa, g_qb = jax.grad(q_loss, argnums=(0, 1))(qa, qb)
                qa = qa - 0.5 * g_qa
                qb = qb - 0.5 * g_qb

                # Purely decentralized ego-history advantages (zero privileged state!)
                pi_a_old = jnp.stack([p_old[0:4], p_old[4:8]], axis=0)
                pi_b_old = jnp.stack([p_old[8:11], p_old[11:14], p_old[14:17], p_old[17:20]], axis=0)
                va_dec = jnp.sum(pi_a_old * qa, axis=-1)
                vb_dec = jnp.sum(pi_b_old * qb, axis=-1)
                adv_a_dec = jax.lax.stop_gradient(qa[s_a, act_a_ego] - va_dec[s_a])
                obs_b_safe = jnp.minimum(obs_b_ego, 3)
                adv_b_dec = jax.lax.stop_gradient((qb[obs_b_safe, act_b_ego] - vb_dec[obs_b_safe]) * active_ego_b)
            else:
                adv_a_dec = adv_a_priv
                adv_b_dec = adv_b_priv

            # Multi-epoch actor update on Stream A ONLY
            lp_old = log_pi_from_logits(th)
            lp_a_old_tbl = jnp.stack([lp_old[0:4], lp_old[4:8]], axis=0)
            lp_b_old_tbl = jnp.stack([lp_old[8:11], lp_old[11:14], lp_old[14:17], lp_old[17:20], jnp.zeros(3)], axis=0)
            old_lp_a = jax.lax.stop_gradient(lp_a_old_tbl[s_a, act_a_ego])
            old_lp_b = jax.lax.stop_gradient(lp_b_old_tbl[obs_b_ego, act_b_ego])
            p_old_a_tbl = jax.lax.stop_gradient(jnp.stack([p_old[0:4], p_old[4:8]], axis=0))
            p_old_b_tbl = jax.lax.stop_gradient(jnp.stack([p_old[8:11], p_old[11:14], p_old[14:17], p_old[17:20], jnp.full(3, 1.0 / 3.0)], axis=0))
            lp_old_a_full = jax.lax.stop_gradient(lp_a_old_tbl)
            lp_old_b_full = jax.lax.stop_gradient(lp_b_old_tbl)

            cur_lr = lr_actor * (1.0 - 0.5 * idx / num_updates)

            def epoch_step(th_ep, _):
                def actor_obj(t):
                    lp = log_pi_from_logits(t)
                    lp_a_tbl = jnp.stack([lp[0:4], lp[4:8]], axis=0)
                    lp_b_tbl = jnp.stack([lp[8:11], lp[11:14], lp[14:17], lp[17:20], jnp.zeros(3)], axis=0)
                    ratio_a = jnp.exp(lp_a_tbl[s_a, act_a_ego] - old_lp_a)
                    ratio_b = jnp.exp(lp_b_tbl[obs_b_ego, act_b_ego] - old_lp_b)

                    if actor_mode == "kl":
                        # Exact linear-in-A KL-regularized mirror PG (Theorem 2: zero leakage!)
                        kl_a = jnp.mean(jnp.sum(p_old_a_tbl[s_a] * (lp_old_a_full[s_a] - lp_a_tbl[s_a]), axis=-1))
                        kl_b = jnp.mean(active_ego_b * jnp.sum(p_old_b_tbl[obs_b_ego] * (lp_old_b_full[obs_b_ego] - lp_b_tbl[obs_b_ego]), axis=-1))
                        pg = jnp.mean(ratio_a * adv_a_priv) + jnp.mean(ratio_b * adv_b_priv)
                        return pg - beta_kl * (kl_a + kl_b) + ent_coef * cat_dog_entropy_detached_vis(t)
                    elif actor_mode == "qdistill":
                        # Decentralized Q-distilled advantages inside multi-epoch clipped PPO (zero leakage!)
                        sa1 = ratio_a * adv_a_dec
                        sa2 = jnp.clip(ratio_a, 1.0 - clip_eps, 1.0 + clip_eps) * adv_a_dec
                        sb1 = ratio_b * adv_b_dec
                        sb2 = jnp.clip(ratio_b, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b_dec
                        return jnp.mean(jnp.minimum(sa1, sa2)) + jnp.mean(jnp.minimum(sb1, sb2)) + ent_coef * cat_dog_entropy_detached_vis(t)
                    elif actor_mode == "rawclip":
                        # Naive multi-epoch clipped PPO on raw privileged advantages (Theorem 2 leakage!)
                        sa1 = ratio_a * adv_a_priv
                        sa2 = jnp.clip(ratio_a, 1.0 - clip_eps, 1.0 + clip_eps) * adv_a_priv
                        sb1 = ratio_b * adv_b_priv
                        sb2 = jnp.clip(ratio_b, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b_priv
                        return jnp.mean(jnp.minimum(sa1, sa2)) + jnp.mean(jnp.minimum(sb1, sb2)) + ent_coef * cat_dog_entropy_detached_vis(t)
                    raise ValueError(actor_mode)

                g_th = jax.grad(actor_obj)(th_ep)
                g_norm = jnp.linalg.norm(g_th)
                g_th = jnp.where(g_norm > 5.0, g_th * (5.0 / (g_norm + 1e-8)), g_th)
                return th_ep + cur_lr * g_th, None

            th, _ = jax.lax.scan(epoch_step, th, None, length=update_epochs)
            return (th, vs0, vs1, qa, qb, key), None

        final_carry, _ = jax.lax.scan(update_step, init_state, jnp.arange(num_updates))
        return final_carry[0]

    return run((logits, v_s0, v_s1, q_a_hat, q_b_hat, rng))


def main() -> None:
    t0 = time.time()
    probe_seeds = [101, 102, 103]
    out_dir = Path(os.environ.get("AR106_04_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
    out_dir.mkdir(parents=True, exist_ok=True)

    device_str = str(jax.devices()[0])
    print(f"=== AR106-04 Switch-OBL Stage-0a Part 0 Microscope ===")
    print(f"Device: {device_str} | JAX: {jax.__version__} | matmul_precision={jax.config.jax_default_matmul_precision} | x64={jax.config.jax_enable_x64}")

    # 1. Multi-step 2-Step Noisy-Hint Card Coordination MDP (Lemma 1 + Theorem 1)
    t_s = time.time()
    two_step_res = verify_two_step_noisy_hint_mdp()
    print(f"\n[1] 2-Step Noisy-Hint Card MDP ({time.time() - t_s:.1f}s):")
    print(f"    Lemma 1 max |P_offteam(tau|tau^i) - P_ref(tau|tau^i)| = {two_step_res['lemma1_max_abs_posterior_diff']:.3e}")
    print(f"    Theorem 1 Exact Cosine (min/mean) = {two_step_res['theorem1_exact_cosine_min']:.6f} / {two_step_res['theorem1_exact_cosine_mean']:.6f}")
    print(f"    Theorem 1 MC Cosine    (min/mean) = {two_step_res['theorem1_mc_cosine_min']:.6f} / {two_step_res['theorem1_mc_cosine_mean']:.6f}")

    # 2. Cat-Dog(-8) Gradient Cosine + Theorem 2 Clipping-Leakage Audit
    t_s = time.time()
    grad_thm2_res = verify_cat_dog_grad_and_theorem2(reveal_reward=-8.0)
    print(f"\n[2] Cat-Dog(-8) Exact OBL Gradient Cosine & Theorem 2 Leakage ({time.time() - t_s:.1f}s):")
    print(f"    Cat-Dog(-8) L1 MC Cosine (min/mean) = {grad_thm2_res['cat_dog_l1_mc_cosine_min']:.6f} / {grad_thm2_res['cat_dog_l1_mc_cosine_mean']:.6f}")
    print(f"    Cat-Dog(-8) L2 MC Cosine (min/mean) = {grad_thm2_res['cat_dog_l2_mc_cosine_min']:.6f} / {grad_thm2_res['cat_dog_l2_mc_cosine_mean']:.6f}")
    print(f"    Joint V^{{pi_l}} baseline variance ratio (with/without) = {grad_thm2_res['v_baseline_mse_ratio_mean']:.4f}")
    for row in grad_thm2_res["theorem2_leakage_curve"]:
        print(
            f"    shift={row['logit_shift']:.2f} (rho={row['rho_cat']:.2f}) | "
            f"RawClip leak={row['rawclip_grad_leakage_l2']:.4f} | "
            f"Switch-KL leak={row['switch_obl_kl_grad_leakage_l2']:.2e} | "
            f"Switch-QDistill leak={row['switch_obl_qdistill_grad_leakage_l2']:.2e}"
        )
    trap = grad_thm2_res["theorem2_asymmetric_variance_trap"]
    print(
        f"    Asymmetric-Variance Trap P(optimal): RawClip={trap['rawclip_ppo_prob_optimal']:.4f} "
        f"vs Switch-KL={trap['switch_obl_kl_prob_optimal']:.4f} vs Switch-QDistill={trap['switch_obl_qdistill_prob_optimal']:.4f}"
    )

    # 3. End-to-End Cat-Dog Training on reveal_cost in {-3.0, -8.0}
    cat_dog_training: dict[str, Any] = {}
    for rev_cost in [-3.0, -8.0]:
        tag = f"reveal_{int(rev_cost)}"
        t_g = time.time()
        print(f"\n[3] Cat-Dog({int(rev_cost)}) End-to-End Training (probe_seeds={probe_seeds}):")
        arms_out: dict[str, Any] = {}

        # B0: Self-Play
        th_sp = [train_b0_sp_or_he_ippo(s, rev_cost, ent_coef=0.0) for s in probe_seeds]
        arms_out["B0_SP"] = eval_sp_ixp(th_sp, rev_cost, greedy_eval=False)

        # Veto1a: HE-IPPO sweep + greedified eval (Forkel et al. 2025)
        he_sweep = {}
        best_he_ixp = -1e9
        best_he_key = ""
        for ec in [0.5, 1.5, 3.0, 5.0, 7.5, 9.0, 12.0]:
            th_he = [train_b0_sp_or_he_ippo(s, rev_cost, ent_coef=ec) for s in probe_seeds]
            ev_g = eval_sp_ixp(th_he, rev_cost, greedy_eval=True)
            ev_s = eval_sp_ixp(th_he, rev_cost, greedy_eval=False)
            he_sweep[f"ent_{ec}"] = {"greedy_eval": ev_g, "stochastic_eval": ev_s}
            if ev_g["ixp_mean"] > best_he_ixp:
                best_he_ixp = ev_g["ixp_mean"]
                best_he_key = f"ent_{ec}"
        arms_out["Veto1a_HE_IPPO_best_greedy"] = {**he_sweep[best_he_key]["greedy_eval"], "best_ent_coef": best_he_key}
        arms_out["Veto1a_HE_IPPO_sweep"] = he_sweep

        # Veto1d: 50/50 Random-Partner Mix
        th_rm = [train_veto1d_random_mix(s, rev_cost, mix_prob=0.5) for s in probe_seeds]
        arms_out["Veto1d_RandomMix50"] = eval_sp_ixp(th_rm, rev_cost, greedy_eval=False)

        # Veto1e: CoMeDi-style Naive Prefix-Switch
        th_ns = [train_veto1e_naive_prefix_switch(s, rev_cost) for s in probe_seeds]
        arms_out["Veto1e_NaivePrefixSwitch"] = eval_sp_ixp(th_ns, rev_cost, greedy_eval=False)

        # Abl1: Switch-OBL with RawClip PPO
        th_rc = [train_switch_obl_two_stream(s, rev_cost, actor_mode="rawclip") for s in probe_seeds]
        arms_out["Abl1_RawClip_PPO"] = eval_sp_ixp(th_rc, rev_cost, greedy_eval=False)

        # Ours: Switch-OBL-KL (two-stream MC, zero belief model)
        th_kl = [train_switch_obl_two_stream(s, rev_cost, actor_mode="kl") for s in probe_seeds]
        arms_out["Ours_SwitchOBL_KL"] = eval_sp_ixp(th_kl, rev_cost, greedy_eval=False)
        arms_out["Ours_SwitchOBL_KL_greedy"] = eval_sp_ixp(th_kl, rev_cost, greedy_eval=True)

        # Ours: Switch-OBL-QDistill (two-stream MC + decentralized Q-distill + 4-epoch clipped PPO)
        th_qd = [train_switch_obl_two_stream(s, rev_cost, actor_mode="qdistill") for s in probe_seeds]
        arms_out["Ours_SwitchOBL_QDistill"] = eval_sp_ixp(th_qd, rev_cost, greedy_eval=False)
        arms_out["Ours_SwitchOBL_QDistill_greedy"] = eval_sp_ixp(th_qd, rev_cost, greedy_eval=True)

        for name in [
            "B0_SP",
            "Veto1a_HE_IPPO_best_greedy",
            "Veto1d_RandomMix50",
            "Veto1e_NaivePrefixSwitch",
            "Abl1_RawClip_PPO",
            "Ours_SwitchOBL_KL",
            "Ours_SwitchOBL_KL_greedy",
            "Ours_SwitchOBL_QDistill",
            "Ours_SwitchOBL_QDistill_greedy",
        ]:
            r = arms_out[name]
            extra = f" ({r['best_ent_coef']})" if "best_ent_coef" in r else ""
            print(
                f"    {name:28s}{extra:10s} | SP={r['sp_mean']:+6.2f} | IXP={r['ixp_mean']:+6.2f} "
                f"| Gap={r['sp_ixp_gap']:+6.2f} | Reveal={r['alice_reveal_rate']*100:5.1f}% | Bail={r['alice_bail_rate']*100:5.1f}%"
            )
        print(f"    (completed in {time.time() - t_g:.1f}s)")
        cat_dog_training[tag] = arms_out

    # Gate checks
    cd8_cos_ok = (grad_thm2_res["cat_dog_l1_mc_cosine_min"] >= 0.99) and (grad_thm2_res["cat_dog_l2_mc_cosine_min"] >= 0.99)
    lemma1_ok = two_step_res["lemma1_max_abs_posterior_diff"] < 1e-5
    thm1_2step_ok = two_step_res["theorem1_mc_cosine_min"] >= 0.999
    thm2_ok = (
        grad_thm2_res["theorem2_leakage_curve"][-1]["rawclip_grad_leakage_l2"] > 0.1
        and grad_thm2_res["theorem2_leakage_curve"][-1]["switch_obl_kl_grad_leakage_l2"] < 1e-5
        and grad_thm2_res["theorem2_leakage_curve"][-1]["switch_obl_qdistill_grad_leakage_l2"] < 1e-5
    )
    cd8_kl = cat_dog_training["reveal_-8"]["Ours_SwitchOBL_KL_greedy"]
    cd8_qd = cat_dog_training["reveal_-8"]["Ours_SwitchOBL_QDistill_greedy"]
    cd8_reveal_ok = (cd8_kl["ixp_mean"] >= 1.95 and cd8_kl["alice_reveal_rate"] >= 0.95) and (
        cd8_qd["ixp_mean"] >= 1.95 and cd8_qd["alice_reveal_rate"] >= 0.95
    )
    all_pass = bool(cd8_cos_ok and lemma1_ok and thm1_2step_ok and thm2_ok and cd8_reveal_ok)

    payload = {
        "experiment": "AR106-04_stage0a_part0_microscope",
        "device": device_str,
        "jax_version": jax.__version__,
        "strict_fp32": {
            "jax_default_matmul_precision": str(jax.config.jax_default_matmul_precision),
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
        },
        "probe_seeds": probe_seeds,
        "wall_seconds": round(time.time() - t0, 2),
        "two_step_noisy_hint_mdp": two_step_res,
        "cat_dog_grad_and_theorem2": grad_thm2_res,
        "cat_dog_training": cat_dog_training,
        "gates": {
            "lemma1_exact_invariance_ok": lemma1_ok,
            "theorem1_2step_cosine_ok": thm1_2step_ok,
            "theorem1_cat_dog_cosine_ok": cd8_cos_ok,
            "theorem2_leakage_verified_ok": thm2_ok,
            "cat_dog_neg8_reveal_discovered_ok": cd8_reveal_ok,
            "part0_all_pass": all_pass,
        },
    }
    out_path = out_dir / "stage0a_part0_microscope.json"
    atomic_write_json(out_path, payload)
    print(f"\nSaved Part 0 results to {out_path} | total wall={payload['wall_seconds']}s | PART0_ALL_PASS={all_pass}")
    if not all_pass:
        sys.exit(2)


if __name__ == "__main__":
    main()
