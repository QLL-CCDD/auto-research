"""Part 0 Verification & Microscope Suite for AR109-05 (DR-RepVal).

Incorporates ALL External Review #88 P0-1..P0-6 + P1 patches.
Strict torch.float32, allow_tf32=False, compile=False, probe_seed=101, <= 0.50 GPUh.
Strictly non-maze discrete-action benchmarks (Atari-100k Seaquest & Breakout; Crafter unit test only).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

SCRIPT_DIR = Path(__file__).resolve().parent
R2D_ROOT = Path(os.environ.get("R2DREAMER_ROOT", "/root/qll/ar-exp/AR109-05/r2dreamer"))
sys.path.insert(0, str(R2D_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import buffer as buffer_mod
import dreamer as dreamer_mod
import envs.atari as atari_mod
import envs.crafter as crafter_mod
import envs.wrappers as wrappers_mod
import tools

from dr_repval_core import (
    VALID_ARMS,
    _cached_deter_multi_action,
    act_with_logprob,
    assert_arm_parity,
    assert_zero_t0_leakage,
    compute_importance_weights,
    compute_onestep_wm_advantage_cv,
    compute_onestep_wm_qhat_all_actions,
    compute_vtrace_targets,
    make_dr_repval_cal_grad,
    patch_r2dreamer_fp32,
)


# ---------------------------------------------------------------------------
# Helpers: Environment & Config Construction (strictly non-maze discrete)
# ---------------------------------------------------------------------------

def make_env(suite: str, task: str, seed: int):
    if suite == "atari":
        raw = atari_mod.Atari(
            task,
            action_repeat=4,
            size=(64, 64),
            gray=False,
            noops=30,
            lives="unused",
            sticky=False,
            actions="needed",
            length=108000,
            pooling=2,
            aggregate="max",
            resize="pillow",
            autostart=False,
            clip_reward=False,
            seed=seed,
        )
        env = wrappers_mod.OneHotAction(raw)
        env = wrappers_mod.TimeLimit(env, 108000 // 4)
        env = wrappers_mod.Dtype(env)
        return env, raw
    elif suite == "crafter":
        raw = crafter_mod.Crafter("reward", size=(64, 64), seed=seed)
        env = wrappers_mod.OneHotAction(raw)
        env = wrappers_mod.TimeLimit(env, 1000)
        env = wrappers_mod.Dtype(env)
        return env, raw
    raise ValueError(f"Unsupported suite: {suite}")


def load_r2d_config(
    suite: str,
    task_name: str,
    rep_loss: str = "r2dreamer",
    seed: int = 101,
    buffer_max_size: int = 100000,
):
    env_yaml = "atari100k.yaml" if suite == "atari" else "crafter.yaml"
    base_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/configs.yaml")
    env_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/env/{env_yaml}")
    m_base = OmegaConf.load(f"{R2D_ROOT}/configs/model/_base_.yaml")
    m_size = OmegaConf.load(f"{R2D_ROOT}/configs/model/size12M.yaml")
    cfg = OmegaConf.merge(base_cfg, {"env": env_cfg, "model": OmegaConf.merge(m_base, m_size)})
    cfg.env.task = task_name
    cfg.model.compile = False
    cfg.model.rep_loss = str(rep_loss)
    cfg.device = "cuda:0"
    cfg.seed = int(seed)
    cfg.logdir = "/root/qll/ar-exp/AR109-05/logs/tmp_cfg"
    cfg.buffer.device = "cuda:0"
    cfg.buffer.storage_device = "cpu"
    cfg.buffer.max_size = int(buffer_max_size)
    OmegaConf.resolve(cfg)
    return cfg


def obs_to_tensordict(obs: Dict[str, Any], reward: float, device: torch.device) -> TensorDict:
    return TensorDict(
        {
            "image": torch.from_numpy(np.asarray(obs["image"], dtype=np.uint8)).unsqueeze(0).to(device),
            "is_first": torch.tensor([[bool(obs["is_first"])]], dtype=torch.bool, device=device),
            "is_last": torch.tensor([[bool(obs["is_last"])]], dtype=torch.bool, device=device),
            "is_terminal": torch.tensor([[bool(obs["is_terminal"])]], dtype=torch.bool, device=device),
            "reward": torch.tensor([[float(reward)]], dtype=torch.float32, device=device),
        },
        batch_size=(1,),
    )


def clone_atari_full_state(raw_atari: atari_mod.Atari, timelimit_wrapper) -> Dict[str, Any]:
    return {
        "ale_state": raw_atari.ale.cloneState(),
        "buffers": [b.copy() for b in raw_atari._buffers],
        "last_lives": raw_atari._last_lives,
        "done": raw_atari._done,
        "raw_step": raw_atari._step,
        "tl_step": timelimit_wrapper._step,
    }


def restore_atari_full_state(raw_atari: atari_mod.Atari, timelimit_wrapper, snap: Dict[str, Any]) -> None:
    raw_atari.ale.restoreState(snap["ale_state"])
    raw_atari._buffers = collections.deque([b.copy() for b in snap["buffers"]], maxlen=raw_atari._pooling)
    raw_atari._last_lives = snap["last_lives"]
    raw_atari._done = snap["done"]
    raw_atari._step = snap["raw_step"]
    timelimit_wrapper._step = snap["tl_step"]


def find_timelimit_wrapper(env):
    cur = env
    while cur is not None:
        if isinstance(cur, wrappers_mod.TimeLimit):
            return cur
        cur = getattr(cur, "env", None)
    raise RuntimeError("TimeLimit wrapper not found")


# ---------------------------------------------------------------------------
# Section 1: Exact FP64 Tabular Proof (Theorems 1, 2, Corrected 3 + P0-1/P0-2)
# ---------------------------------------------------------------------------

def run_fp64_theory_checks(seed: int = 101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    S, A = 12, 18  # A=18 matches Seaquest to stress-test Stratified Top-K + 1 Tail!
    gamma = 0.95
    lamb = 0.95
    rho_bar = 1.0
    T = 32

    logits_p = rng.normal(0.0, 1.0, size=(S, A, S))
    P = np.exp(logits_p - logits_p.max(axis=-1, keepdims=True))
    P /= P.sum(axis=-1, keepdims=True)
    R_mean = rng.normal(0.0, 1.5, size=(S, A))
    R_var = rng.uniform(0.05, 0.35, size=(S, A))

    pi_logits = 2.0 * R_mean + rng.normal(0.0, 0.5, size=(S, A))
    pi = np.exp(pi_logits - pi_logits.max(axis=-1, keepdims=True))
    pi /= pi.sum(axis=-1, keepdims=True)

    mu_logits = -0.6 * R_mean + rng.normal(0.0, 0.7, size=(S, A))
    mu = np.exp(mu_logits - mu_logits.max(axis=-1, keepdims=True))
    mu /= mu.sum(axis=-1, keepdims=True)

    P_pi = np.sum(pi[:, :, None] * P, axis=1)
    r_pi = np.sum(pi * R_mean, axis=1)
    V_pi = np.linalg.solve(np.eye(S, dtype=np.float64) - gamma * P_pi, r_pi)
    Q_pi = R_mean + gamma * np.einsum("sat,t->sa", P, V_pi)
    A_pi = Q_pi - V_pi[:, None]

    # Imperfect anchor B != V^pi
    B = V_pi + rng.normal(0.0, 1.2, size=(S,))
    Q_B = R_mean + gamma * np.einsum("sat,t->sa", P, B)
    Tpi_B = np.sum(pi * Q_B, axis=1)
    A_B = Q_B - Tpi_B[:, None]
    c0 = Tpi_B - B  # Bellman residual of anchor B

    Q_hat_bad = Q_B + rng.normal(0.0, 2.0, size=(S, A))
    V_hat_bad = np.sum(pi * Q_hat_bad, axis=1)
    A_hat_bad = Q_hat_bad - V_hat_bad[:, None]

    def eval_onestep_dr(mu_pol, Q_hat_mat):
        V_hat = np.sum(pi * Q_hat_mat, axis=1)
        A_hat = Q_hat_mat - V_hat[:, None]
        w = pi / mu_pol
        rho = np.minimum(rho_bar, w)
        Z = np.sum(np.minimum(mu_pol, pi), axis=1)
        lhs = np.sum(mu_pol * rho * (Q_B - B[:, None] - A_hat), axis=1)
        rhs = Z * (Tpi_B - B) + np.sum(
            (np.minimum(mu_pol, pi) - Z[:, None] * pi) * (A_B - A_hat), axis=1
        )
        return lhs, rhs, Z

    # Theorem 1 checks
    lhs_gen, rhs_gen, Z_stale = eval_onestep_dr(mu, Q_hat_bad)
    t1_gen_err = float(np.max(np.abs(lhs_gen - rhs_gen)))
    lhs_on, _, _ = eval_onestep_dr(pi, Q_hat_bad)
    t1_on_err = float(np.max(np.abs(lhs_on - c0)))
    lhs_exact_wm, _, _ = eval_onestep_dr(mu, Q_B)
    t1_off_dr_err = float(np.max(np.abs(lhs_exact_wm - Z_stale * c0)))

    lhs_v1b, _, _ = eval_onestep_dr(mu, np.zeros_like(Q_B))
    v1b_clip_bias = lhs_v1b - Z_stale * c0
    b0_onestep_bias = np.sum(mu * (Q_B - B[:, None]), axis=1) - c0

    # P0-2 FP64 Verification: Stratified Top-K + 1 Tail vs Biased Top-K Renorm vs K1Reuse
    K = 2
    strat_bias_errs = []
    strat_vars = []
    k1_vars = []
    biased_topk_renorm_bias_near_on = []
    v1b_bias_near_on = []
    # Near-on-policy mu_near = 0.85 * pi + 0.15 * uniform
    mu_near = 0.85 * pi + 0.15 * (1.0 / A)
    w_near = pi / mu_near
    rho_near = np.minimum(1.0, w_near)
    Z_near = np.sum(np.minimum(mu_near, pi), axis=1)

    for s in range(S):
        order = np.argsort(-pi[s])
        topk_idx = order[:K]
        tail_idx = order[K:]
        p_topk = pi[s, topk_idx]
        p_tail_vec = pi[s, tail_idx]
        p_tail_sum = float(np.sum(p_tail_vec))
        tail_cond = p_tail_vec / p_tail_sum

        v_exact = float(np.sum(pi[s] * Q_B[s]))
        # Exact expectation & variance of V_strat over a_tail ~ tail_cond
        v_strat_vals = float(np.sum(p_topk * Q_B[s, topk_idx])) + p_tail_sum * Q_B[s, tail_idx]
        e_v_strat = float(np.sum(tail_cond * v_strat_vals))
        var_v_strat = float(np.sum(tail_cond * (v_strat_vals - e_v_strat) ** 2))
        var_k1 = float(np.sum(pi[s] * (Q_B[s] - v_exact) ** 2))
        strat_bias_errs.append(abs(e_v_strat - v_exact))
        strat_vars.append(var_v_strat)
        k1_vars.append(var_k1)

        # Compare biased Top-K renormalization (without tail) vs Veto1b under near-on-policy mu_near
        v_renorm = float(np.sum(p_topk * Q_B[s, topk_idx]) / np.sum(p_topk))
        adv_biased = Q_B[s] - v_renorm
        lhs_biased = float(np.sum(mu_near[s] * rho_near[s] * (Q_B[s] - B[s] - adv_biased)))
        lhs_v1b_near = float(np.sum(mu_near[s] * rho_near[s] * (Q_B[s] - B[s])))
        biased_topk_renorm_bias_near_on.append(abs(lhs_biased - Z_near[s] * c0[s]))
        v1b_bias_near_on.append(abs(lhs_v1b_near - Z_near[s] * c0[s]))

    p0_2_strat_bias_max_err = float(np.max(strat_bias_errs))
    p0_2_strat_var_over_k1 = float(np.mean(strat_vars) / max(np.mean(k1_vars), 1e-18))
    p0_2_biased_renorm_over_v1b_bias_ratio = float(
        np.mean(biased_topk_renorm_bias_near_on) / max(np.mean(v1b_bias_near_on), 1e-18)
    )

    # Theorem 2 (honestly scoped to action-independent state bias Delta(s), P1!)
    delta_s = rng.normal(0.0, 10.0, size=(S,))
    delta_s[0] += 50.0
    Q_hat_biased = Q_B + delta_s[:, None]
    A_hat_clean = Q_B - np.sum(pi * Q_B, axis=1, keepdims=True)
    A_hat_biased = Q_hat_biased - np.sum(pi * Q_hat_biased, axis=1, keepdims=True)
    t2_delta_s_adv_err = float(np.max(np.abs(A_hat_biased - A_hat_clean)))

    def exact_multistep_expectation(mu_pol, anchor_vec, A_hat_mat, use_vtrace: bool):
        if use_vtrace:
            w = pi / mu_pol
            rho = np.minimum(rho_bar, w)
            c = lamb * np.minimum(1.0, w)
        else:
            rho = np.ones_like(mu_pol)
            c = lamb * np.ones_like(mu_pol)
        E_next = anchor_vec.copy()
        E_all = np.zeros((T, S), dtype=np.float64)
        E_all[T - 1] = E_next
        exp_anchor_next = np.einsum("sat,t->sa", P, anchor_vec)
        delta_sa = R_mean + gamma * exp_anchor_next - anchor_vec[:, None] - A_hat_mat
        for t in reversed(range(T - 1)):
            exp_diff_next = np.einsum("sat,t->sa", P, E_next - anchor_vec)
            E_cur = anchor_vec + np.sum(mu_pol * (rho * delta_sa + gamma * c * exp_diff_next), axis=1)
            E_all[t] = E_cur
            E_next = E_cur
        return E_all

    t2_delta_s_multi_err = float(np.max(np.abs(
        exact_multistep_expectation(mu, B, A_hat_biased, True)
        - exact_multistep_expectation(mu, B, A_hat_clean, True)
    )))
    t2_fp_on_err = float(np.max(np.abs(exact_multistep_expectation(pi, V_pi, A_hat_bad, True) - V_pi[None, :])))
    t2_fp_off_dr_err = float(np.max(np.abs(exact_multistep_expectation(mu, V_pi, A_pi, True) - V_pi[None, :])))
    E_v1b_off_fp = exact_multistep_expectation(mu, V_pi, np.zeros_like(A_pi), True)
    E_b0_off_fp = exact_multistep_expectation(mu, V_pi, np.zeros_like(A_pi), False)

    # P0-1: Corrected Theorem 3 — Exact 4-Term Conditional Variance Decomposition & Counterexample
    w_stale = pi / mu
    rho_stale = np.minimum(rho_bar, w_stale)
    exp_B_next = np.einsum("sat,t->sa", P, B)
    var_B_next = np.einsum("sat,t->sa", P, B ** 2) - exp_B_next ** 2
    env_var_sa = R_var + (gamma ** 2) * var_B_next

    def exact_cond_var_4term(B_vec, A_hat_mat):
        Q_b = R_mean + gamma * np.einsum("sat,t->sa", P, B_vec)
        Tpi_b = np.sum(pi * Q_b, axis=1)
        c0_v = Tpi_b - B_vec
        A_b = Q_b - Tpi_b[:, None]
        # Direct conditional variance
        mean_sa = rho_stale * (c0_v[:, None] + A_b - A_hat_mat)
        mean_s = np.sum(mu * mean_sa, axis=1)
        var_direct = np.sum(mu * (mean_sa - mean_s[:, None]) ** 2, axis=1) + np.sum(mu * (rho_stale ** 2) * env_var_sa, axis=1)
        # 4-term exact algebraic decomposition (P0-1!)
        r_mean = np.sum(mu * rho_stale, axis=1)
        var_rho = np.sum(mu * (rho_stale - r_mean[:, None]) ** 2, axis=1)
        Y = rho_stale * (A_b - A_hat_mat)
        Y_mean = np.sum(mu * Y, axis=1)
        var_Y = np.sum(mu * (Y - Y_mean[:, None]) ** 2, axis=1)
        cov_rho_Y = np.sum(mu * (rho_stale - r_mean[:, None]) * (Y - Y_mean[:, None]), axis=1)
        var_4term = (c0_v ** 2) * var_rho + 2.0 * c0_v * cov_rho_Y + var_Y + np.sum(mu * (rho_stale ** 2) * env_var_sa, axis=1)
        return var_direct, var_4term

    v_dir_dr, v_4t_dr = exact_cond_var_4term(B, A_hat_bad)
    p0_1_4term_decomp_max_err = float(np.max(np.abs(v_dir_dr - v_4t_dr)))

    # At fixed point c0 == 0 (B = V^pi): DR with exact A_pi strictly cuts conditional variance!
    v_fp_v1b, _ = exact_cond_var_4term(V_pi, np.zeros_like(A_pi))
    v_fp_dr_oracle, _ = exact_cond_var_4term(V_pi, A_pi)
    p0_1_fixed_point_var_ratio = float(np.mean(v_fp_dr_oracle) / np.mean(v_fp_v1b))

    # Counterexample at large nonzero c0 = -4.0 (verifying P0-1 finding why marginal gate was invalid!)
    B_shift = V_pi + 4.0 / (1.0 - gamma)  # Wait: set exact T^pi B - B = -4.0 via B = V_pi + 4/(1-gamma)
    # Check: (T^pi (V_pi + k) - (V_pi + k)) = (gamma - 1) * k = -4.0!
    Q_b_ce = R_mean + gamma * np.einsum("sat,t->sa", P, B_shift)
    A_b_ce = Q_b_ce - np.sum(pi * Q_b_ce, axis=1, keepdims=True)
    v_ce_v1b, _ = exact_cond_var_4term(B_shift, np.zeros_like(A_b_ce))
    v_ce_dr_oracle, _ = exact_cond_var_4term(B_shift, A_b_ce)
    p0_1_counterexample_c0_neg4_var_ratio = float(np.mean(v_ce_dr_oracle) / np.mean(v_ce_v1b))

    pass_all = (
        t1_gen_err < 1e-13
        and t1_on_err < 1e-13
        and t1_off_dr_err < 1e-13
        and p0_2_strat_bias_max_err < 1e-13
        and t2_delta_s_adv_err < 1e-13
        and t2_delta_s_multi_err < 1e-13
        and t2_fp_on_err < 1e-13
        and t2_fp_off_dr_err < 1e-13
        and p0_1_4term_decomp_max_err < 1e-13
    )

    return {
        "mdp_dims": {"S": S, "A": A, "gamma": gamma, "lamb": lamb, "T": T, "strat_K": K},
        "stale_Z_min": float(Z_stale.min()),
        "stale_Z_mean": float(Z_stale.mean()),
        "stale_Z_max": float(Z_stale.max()),
        "theorem1_general_max_err": t1_gen_err,
        "theorem1_on_policy_bad_wm_max_err": t1_on_err,
        "theorem1_off_policy_exact_wm_dr_max_err": t1_off_dr_err,
        "theorem1_off_policy_exact_wm_veto1b_bias_mean": float(np.mean(v1b_clip_bias)),
        "theorem1_off_policy_exact_wm_veto1b_bias_max_abs": float(np.max(np.abs(v1b_clip_bias))),
        "theorem1_off_policy_b0_bias_mean": float(np.mean(b0_onestep_bias)),
        "theorem1_off_policy_b0_bias_max_abs": float(np.max(np.abs(b0_onestep_bias))),
        "p0_2_strat_topk_tail_exact_bias_max_err": p0_2_strat_bias_max_err,
        "p0_2_strat_topk_tail_var_over_k1reuse": p0_2_strat_var_over_k1,
        "p0_2_biased_topk_renorm_over_v1b_near_on_bias_ratio": p0_2_biased_renorm_over_v1b_bias_ratio,
        "theorem2_delta_s_adv_invariance_max_err": t2_delta_s_adv_err,
        "theorem2_delta_s_multistep_invariance_max_err": t2_delta_s_multi_err,
        "theorem2_fixed_point_on_policy_max_err": t2_fp_on_err,
        "theorem2_fixed_point_off_policy_exact_wm_dr_max_err": t2_fp_off_dr_err,
        "theorem2_fixed_point_off_policy_veto1b_max_err": float(np.max(np.abs(E_v1b_off_fp - V_pi[None, :]))),
        "theorem2_fixed_point_off_policy_veto1b_t0_signed_bias": float(np.mean(E_v1b_off_fp[0] - V_pi)),
        "theorem2_fixed_point_off_policy_b0_max_err": float(np.max(np.abs(E_b0_off_fp - V_pi[None, :]))),
        "theorem2_fixed_point_off_policy_b0_t0_signed_bias": float(np.mean(E_b0_off_fp[0] - V_pi)),
        "p0_1_theorem3_4term_decomp_max_err": p0_1_4term_decomp_max_err,
        "p0_1_theorem3_fixed_point_c0_zero_var_ratio": p0_1_fixed_point_var_ratio,
        "p0_1_theorem3_counterexample_c0_neg4_var_ratio": p0_1_counterexample_c0_neg4_var_ratio,
        "pass_all": bool(pass_all),
    }


# ---------------------------------------------------------------------------
# Section 2: Real NM512/r2dreamer Alignment, P0-3 Boundary & Parity Unit Tests
# ---------------------------------------------------------------------------

def run_alignment_and_engineering_checks(seed: int = 101) -> Dict[str, Any]:
    device = torch.device("cuda:0")
    per_env_results: Dict[str, Any] = {}

    for suite, task, task_name in [
        ("atari", "seaquest", "atari_seaquest"),
        ("atari", "breakout", "atari_breakout"),
        ("crafter", "reward", "crafter_reward"),
    ]:
        tools.set_seed_everywhere(seed)
        cfg = load_r2d_config(suite, task_name, rep_loss="r2dreamer", seed=seed, buffer_max_size=10000)
        cfg.buffer.batch_size = 4
        cfg.buffer.batch_length = 32
        env, _ = make_env(suite, task, seed=seed)
        agent = dreamer_mod.Dreamer(cfg.model, env.observation_space, env.action_space).to(device)
        # Sharpen initial actor head (default outscale=0.01 is near-uniform) so off-by-1 unit test
        # exercises genuine non-uniform discrete distributions where any 1-step shift causes >> 0.1 error.
        with torch.no_grad():
            agent.actor.last.weight.mul_(50.0)
            agent.actor.last.bias.copy_(torch.linspace(-1.5, 1.5, agent.actor.last.bias.numel(), device=device))
        agent.clone_and_freeze()
        agent.eval()
        buf = buffer_mod.Buffer(cfg.buffer)

        agent_state = agent.get_initial_state(1)
        obs = env.reset()
        reward = 0.0
        episode_id = torch.tensor([0], dtype=torch.int32, device=device)

        # Collect 420 steps, forcing an episode boundary every 20 steps so P0-3 boundary logic is ALWAYS hit!
        for k in range(420):
            td = obs_to_tensordict(obs, reward, device)
            act, agent_state, log_prob_mu, _ = act_with_logprob(agent, td, agent_state, eval=False)
            is_last_flag = bool(obs["is_last"]) or ((k > 0) and (k % 20 == 19))
            td_store = td.clone()
            td_store["is_last"] = torch.tensor([[is_last_flag]], dtype=torch.bool, device=device)
            # Exact verbatim trainer.py:L169 zero-action masking at episode end
            td_store["action"] = act * (0.0 if is_last_flag else 1.0)
            td_store["log_prob_mu"] = log_prob_mu.unsqueeze(-1)
            td_store["collect_step"] = torch.tensor([[float(k)]], dtype=torch.float32, device=device)
            td_store["stoch"] = agent_state["stoch"]
            td_store["deter"] = agent_state["deter"]
            td_store["episode"] = episode_id
            buf.add_transition(td_store.detach().cpu())

            if is_last_flag:
                obs = env.reset()
                reward = 0.0
            else:
                obs, reward, _, _ = env.step(act[0].cpu().numpy())

        batch_errs = {}
        for batch_kind, prefer_online in [("online", True), ("replay", False)]:
            data, _, initial = buf.sample(prefer_online=prefer_online)
            p_data = agent.preprocess(data.clone())
            with torch.no_grad():
                embed = agent._frozen_encoder(p_data)
                post_stoch, post_deter, _ = agent._frozen_rssm.observe(
                    embed, p_data["action"], initial, p_data["is_first"]
                )
                feat = agent._frozen_rssm.get_feat(post_stoch, post_deter)
                actor_dist = agent._frozen_actor(feat[:, :-1])
                iw = compute_importance_weights(
                    actor_dist,
                    p_data["action"][:, 1:],
                    p_data["log_prob_mu"][:, :-1],
                    p_data["is_last"],
                    p_data["is_first"],
                    rho_bar=1.0,
                    lamb=agent.lamb,
                )
                valid_mask = iw["valid_t"].squeeze(-1) > 0.5
                invalid_mask = ~valid_mask
                assert valid_mask.any(), "No valid steps in unit test batch"
                assert invalid_mask.any(), "Forced episode boundaries must appear in unit test batch"

                aligned_err = (iw["log_pi"].squeeze(-1)[valid_mask] - iw["log_mu"].squeeze(-1)[valid_mask]).abs()
                max_aligned_err = float(aligned_err.max().item())

                # P0-3 Boundary & Zero-Action Contamination Assertions
                boundary_rho_max = float(iw["rho"].squeeze(-1)[invalid_mask].abs().max().item())
                boundary_c_max = float(iw["c"].squeeze(-1)[invalid_mask].abs().max().item())
                boundary_w_max = float(iw["w"].squeeze(-1)[invalid_mask].abs().max().item())
                valid_w_finite = bool(torch.isfinite(iw["w"][valid_mask]).all().item())
                valid_w_max = float(iw["w"].squeeze(-1)[valid_mask].max().item())

                # Verify cross-episode ZERO leakage: perturb reward/boot AFTER a boundary and check pre-boundary G!
                disc = 1.0 - 1.0 / agent.horizon
                B_sz, T_len = p_data.shape
                boot_clean = agent._frozen_value(feat).mode()
                ret_clean, delta_clean = compute_vtrace_targets(
                    p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot_clean,
                    iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=None,
                )
                boundary_delta_max = float(delta_clean.squeeze(-1)[invalid_mask].abs().max().item())

                # Find first boundary in row 0 at t_b >= 1 and perturb everything strictly after t_b
                cross_ep_leak_max = 0.0
                for b_i in range(B_sz):
                    b_indices = torch.where(invalid_mask[b_i])[0]
                    for t_b_t in b_indices:
                        t_b = int(t_b_t.item())
                        if t_b >= 1 and t_b + 1 < T_len:
                            rew_pert = p_data["reward"].clone()
                            boot_pert = boot_clean.clone()
                            rew_pert[b_i, t_b + 1:] += 1000.0
                            boot_pert[b_i, t_b + 1:] += 1000.0
                            ret_pert, _ = compute_vtrace_targets(
                                p_data["is_last"], p_data["is_terminal"], rew_pert, boot_pert,
                                iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=None,
                            )
                            diff_pre = float((ret_pert[b_i, :t_b] - ret_clean[b_i, :t_b]).abs().max().item())
                            cross_ep_leak_max = max(cross_ep_leak_max, diff_pre)
                            break

                is_first_violations = int((p_data["is_first"][:, 1:].squeeze(-1)[valid_mask]).sum().item())
                oh_violations = int(((p_data["action"][:, 1:].sum(dim=-1)[valid_mask] - 1.0).abs() > 1e-5).sum().item())

                # Deliberate off-by-1 bug proof
                wrong_act = p_data["action"][:, :-1]
                wrong_valid = valid_mask & (wrong_act.sum(dim=-1) > 0.5)
                wrong_log_pi = (wrong_act * actor_dist.logits.to(torch.float32)).sum(dim=-1)
                misaligned_err = float((wrong_log_pi[wrong_valid] - iw["log_mu"].squeeze(-1)[wrong_valid]).abs().max().item())

                # On-policy Veto1b == B0_Default_RepVal
                ret_b0 = agent._lambda_return(
                    p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot_clean, boot_clean, disc, agent.lamb
                )
                v1b_vs_b0_err = float((ret_clean[valid_mask] - ret_b0[valid_mask]).abs().max().item())

                # Cached Deter equivalence
                n_check = min(16, B_sz * (T_len - 1))
                st_c = post_stoch[:, :-1].reshape(-1, *post_stoch.shape[2:])[:n_check]
                dt_c = post_deter[:, :-1].reshape(-1, post_deter.shape[-1])[:n_check]
                cached_nd = _cached_deter_multi_action(agent._frozen_rssm._deter_net, st_c, dt_c, action_indices=None)
                act_dim = p_data["action"].shape[-1]
                loop_nd = torch.stack([
                    agent._frozen_rssm._deter_net(
                        st_c, dt_c, torch.nn.functional.one_hot(torch.full((n_check,), a_i, device=device), act_dim).to(torch.float32)
                    ) for a_i in range(act_dim)
                ], dim=1)
                cached_deter_err = float((cached_nd - loop_nd).abs().max().item())

                # ExactCached E_pi[A_hat] == 0 & Stratified Top-2+1 Tail smoke
                _, stats_exact = compute_onestep_wm_advantage_cv(
                    agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="exact_cached"
                )
                _, stats_strat = compute_onestep_wm_advantage_cv(
                    agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="strat_topk_tail", topk=2
                )

                batch_errs[batch_kind] = {
                    "n_boundary_steps_tested": int(invalid_mask.sum().item()),
                    "max_abs_logprob_err": max_aligned_err,
                    "deliberate_offby1_bug_max_err": misaligned_err,
                    "p0_3_boundary_rho_max": boundary_rho_max,
                    "p0_3_boundary_c_max": boundary_c_max,
                    "p0_3_boundary_w_max": boundary_w_max,
                    "p0_3_boundary_delta_max": boundary_delta_max,
                    "p0_3_cross_episode_leak_max": cross_ep_leak_max,
                    "p0_3_valid_w_finite": valid_w_finite,
                    "p0_3_valid_w_max": valid_w_max,
                    "boundary_is_first_next_violations": is_first_violations,
                    "boundary_valid_onehot_violations": oh_violations,
                    "on_policy_veto1b_vs_b0_max_err": v1b_vs_b0_err,
                    "cached_deter_vs_loop_max_err": cached_deter_err,
                    "exact_cached_max_abs_Epi_Ahat": stats_exact["max_abs_Epi_Ahat"],
                    "strat_top2_mass_mean": stats_strat.get("topk_mass_mean", 1.0),
                }

        per_env_results[task_name] = batch_errs
        env.close()

    # Zero t=0 leakage & 5-key arm parity check across all 12 arms
    obs_by_arm = {}
    arm_configs = {}
    for arm in VALID_ARMS:
        e_check, _ = make_env("atari", "seaquest", seed=seed)
        obs0 = e_check.reset()
        obs_by_arm[arm] = obs0["image"]
        arm_configs[arm] = {
            "action_dim": int(e_check.action_space.shape[0]),
            "obs_dim": list(obs0["image"].shape),
            "max_steps": 108000 // 4,
            "action_limit": [0.0, 1.0],
            "control_hz": 15.0,
        }
        e_check.close()
    t0_diff = assert_zero_t0_leakage(obs_by_arm, atol=1e-6)
    parity_5keys = assert_arm_parity(arm_configs)

    pass_all = True
    failed_checks = []
    for env_name, env_res in per_env_results.items():
        for b_kind, b_res in env_res.items():
            checks = {
                "max_abs_logprob_err<1e-5": b_res["max_abs_logprob_err"] < 1e-5,
                "deliberate_offby1_bug>1e-2": b_res["deliberate_offby1_bug_max_err"] > 1e-2,
                "p0_3_boundary_rho==0": b_res["p0_3_boundary_rho_max"] == 0.0,
                "p0_3_boundary_c==0": b_res["p0_3_boundary_c_max"] == 0.0,
                "p0_3_boundary_delta==0": b_res["p0_3_boundary_delta_max"] == 0.0,
                "p0_3_cross_episode_leak==0": b_res["p0_3_cross_episode_leak_max"] == 0.0,
                "p0_3_valid_w_finite": b_res["p0_3_valid_w_finite"],
                "is_first_violations==0": b_res["boundary_is_first_next_violations"] == 0,
                "onehot_violations==0": b_res["boundary_valid_onehot_violations"] == 0,
                "on_policy_v1b_vs_b0<1e-5": b_res["on_policy_veto1b_vs_b0_max_err"] < 1e-5,
                "cached_deter_vs_loop<1e-5": b_res["cached_deter_vs_loop_max_err"] < 1e-5,
                "exact_Epi_Ahat<1e-5": b_res["exact_cached_max_abs_Epi_Ahat"] < 1e-5,
            }
            for cname, ok in checks.items():
                if not ok:
                    pass_all = False
                    failed_checks.append(f"{env_name}/{b_kind}:{cname}={b_res}")
    if failed_checks:
        print("[Sec2] FAILED CHECKS:", failed_checks[:5])

    return {
        "per_env": per_env_results,
        "zero_t0_leakage_max_diff": t0_diff,
        "arm_parity_5keys": parity_5keys,
        "pass_all": bool(pass_all),
    }


# ---------------------------------------------------------------------------
# Section 3: Real NM512/r2dreamer Microscope (P0-1, P0-4, P0-6, P1)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_true_mc_rollouts(
    agent,
    eval_env,
    raw_atari: atari_mod.Atari,
    tl_wrapper,
    ale_snap: Dict[str, Any],
    init_stoch: torch.Tensor,
    init_deter: torch.Tensor,
    disc: float,
    n_rollouts: int = 8,
    mc_horizon: int = 500,
) -> Dict[str, float]:
    """Run M independent real Atari MC rollouts under CURRENT policy pi from exact restored ALE state."""
    device = agent.device
    raw_returns, boot_returns, term_flags, lengths = [], [], [], []
    init_feat = agent._frozen_rssm.get_feat(init_stoch, init_deter)

    for _ in range(n_rollouts):
        restore_atari_full_state(raw_atari, tl_wrapper, ale_snap)
        stoch, deter, feat = init_stoch.clone(), init_deter.clone(), init_feat
        g_raw = 0.0
        discount_pow = 1.0
        terminated = False
        steps_taken = 0

        for _ in range(mc_horizon):
            act = agent._frozen_actor(feat).rsample()
            obs, r, _, _ = eval_env.step(act[0].cpu().numpy())
            g_raw += discount_pow * float(r)
            steps_taken += 1
            is_term = bool(obs["is_terminal"])
            is_last = bool(obs["is_last"])
            if is_term:
                terminated = True
                discount_pow = 0.0
                break
            discount_pow *= disc
            td = obs_to_tensordict(obs, float(r), device)
            embed = agent._frozen_encoder(agent.preprocess(td))
            stoch, deter, _ = agent._frozen_rssm.obs_step(stoch, deter, act, embed, td["is_first"])
            feat = agent._frozen_rssm.get_feat(stoch, deter)
            if is_last:
                break

        g_boot = g_raw if terminated else (g_raw + discount_pow * float(agent._frozen_value(feat).mode().item()))
        raw_returns.append(g_raw)
        boot_returns.append(g_boot)
        term_flags.append(1.0 if terminated else 0.0)
        lengths.append(float(steps_taken))

    raw_arr = np.asarray(raw_returns, dtype=np.float64)
    boot_arr = np.asarray(boot_returns, dtype=np.float64)
    return {
        "mc_raw_mean": float(raw_arr.mean()),
        "mc_boot_mean": float(boot_arr.mean()),
        "mc_boot_se": float(boot_arr.std(ddof=1) / math.sqrt(max(len(boot_arr), 1))),
        "term_frac": float(np.mean(term_flags)),
        "mean_len": float(np.mean(lengths)),
    }


@torch.no_grad()
def eval_fixed_state_all_actions_real_env(
    agent,
    eval_env,
    raw_atari: atari_mod.Atari,
    tl_wrapper,
    ale_snap: Dict[str, Any],
    init_stoch: torch.Tensor,
    init_deter: torch.Tensor,
    boot_t: float,
    pi_probs_s: np.ndarray,
    mu_probs_s: np.ndarray,
    disc: float,
) -> Dict[str, float]:
    """P0-1 & P1 Exact Fixed-State Multi-Action Conditional Variance + Soft-vs-Hard Prior Audit in REAL Atari!

    Steps EVERY discrete action a in {0..|A|-1} from the exact restored ALE state to obtain
    the EXACT real-environment 1-step delta_B(s, a), exact fixed-state conditional variance
    Var(delta_DR | s) / Var(delta_B | s), and exact correlation of model A_hat (soft vs hard,
    frozen_value vs frozen_slow_value) against true 1-step A_B^pi(s, a)!
    """
    device = agent.device
    A = len(pi_probs_s)
    real_q_b = np.zeros(A, dtype=np.float64)

    for a_i in range(A):
        restore_atari_full_state(raw_atari, tl_wrapper, ale_snap)
        oh = np.zeros(A, dtype=np.float32)
        oh[a_i] = 1.0
        obs, r, _, _ = eval_env.step(oh)
        is_term = bool(obs["is_terminal"])
        if is_term:
            real_q_b[a_i] = float(r)
        else:
            td = obs_to_tensordict(obs, float(r), device)
            embed = agent._frozen_encoder(agent.preprocess(td))
            act_t = torch.from_numpy(oh).unsqueeze(0).to(device)
            st_next, dt_next, _ = agent._frozen_rssm.obs_step(init_stoch, init_deter, act_t, embed, td["is_first"])
            # 15-step on-policy imagined return anchor B(s'_{t+1}^a)
            im_f, _ = agent._imagine((st_next, dt_next), agent.imag_horizon + 1)
            im_r = agent._frozen_reward(im_f).mode()
            im_c = agent._frozen_cont(im_f).mean
            im_v = agent._frozen_value(im_f).mode()
            im_ret = agent._lambda_return(
                torch.zeros_like(im_c), 1.0 - im_c, im_r, im_v, im_v, disc, agent.lamb
            )
            b_next = float(im_ret[0, 0, 0].item())
            real_q_b[a_i] = float(r) + disc * b_next

    real_delta_b = real_q_b - boot_t
    real_v_b = float(np.sum(pi_probs_s * real_q_b))
    real_adv_b = real_q_b - real_v_b

    # Model 1-step Q_hat under soft prior + frozen_value (locked), hard prior (P1), and slow_value (P0-3)
    q_soft_val = compute_onestep_wm_qhat_all_actions(agent, init_stoch, init_deter, disc, "frozen_value", "soft")[0].cpu().numpy().astype(np.float64)
    q_hard_val = compute_onestep_wm_qhat_all_actions(agent, init_stoch, init_deter, disc, "frozen_value", "hard_mode")[0].cpu().numpy().astype(np.float64)
    q_soft_slow = compute_onestep_wm_qhat_all_actions(agent, init_stoch, init_deter, disc, "frozen_slow_value", "soft")[0].cpu().numpy().astype(np.float64)

    a_soft_val = q_soft_val - float(np.sum(pi_probs_s * q_soft_val))
    a_hard_val = q_hard_val - float(np.sum(pi_probs_s * q_hard_val))
    a_soft_slow = q_soft_slow - float(np.sum(pi_probs_s * q_soft_slow))

    w_s = pi_probs_s / np.maximum(mu_probs_s, 1e-12)
    rho_s = np.minimum(1.0, w_s)

    def _wvar(probs, vals):
        m = float(np.sum(probs * vals))
        return float(np.sum(probs * (vals - m) ** 2))

    # Fixed-state conditional variances under pi (on-policy) and under mu with rho (off-policy)
    var_pi_b = _wvar(pi_probs_s, real_delta_b)
    var_pi_dr = _wvar(pi_probs_s, real_delta_b - a_soft_val)
    var_mu_rho_b = _wvar(mu_probs_s, rho_s * real_delta_b)
    var_mu_rho_dr = _wvar(mu_probs_s, rho_s * (real_delta_b - a_soft_val))

    def _corr(x, y):
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    return {
        "var_pi_b": var_pi_b,
        "var_pi_dr": var_pi_dr,
        "var_mu_rho_b": var_mu_rho_b,
        "var_mu_rho_dr": var_mu_rho_dr,
        "corr_true_vs_soft_val": _corr(real_adv_b, a_soft_val),
        "corr_true_vs_hard_val": _corr(real_adv_b, a_hard_val),
        "corr_true_vs_soft_slow": _corr(real_adv_b, a_soft_slow),
        "corr_soft_vs_hard": _corr(a_soft_val, a_hard_val),
        "corr_val_vs_slow": _corr(a_soft_val, a_soft_slow),
        "mae_soft_vs_hard": float(np.mean(np.abs(a_soft_val - a_hard_val))),
    }


def _measure_repval_grad_attribution(agent, buf, n_batches: int = 8) -> Dict[str, float]:
    """P0-6: Measure exact repval Critic loss share & RSSM/encoder gradient norm vs WM loss."""
    agent.train()
    disc = 1.0 - 1.0 / agent.horizon
    rssm_enc_params = list(agent.rssm.parameters()) + list(agent.encoder.parameters())
    critic_shares, rssm_repval_norms, rssm_wm_norms, rssm_cos_sims = [], [], [], []
    loss_val_list, loss_repval_list = [], []

    for _ in range(n_batches):
        data, _, initial = buf.sample(prefer_online=False)
        p_data = agent.preprocess(data.clone())
        B, T = p_data.shape
        agent._optimizer.zero_grad(set_to_none=True)

        embed = agent.encoder(p_data)
        post_stoch, post_deter, post_logit = agent.rssm.observe(embed, p_data["action"], initial, p_data["is_first"])
        _, prior_logit = agent.rssm.prior(post_deter)
        dyn_loss, rep_loss = agent.rssm.kl_loss(post_logit, prior_logit, agent.kl_free)
        feat = agent.rssm.get_feat(post_stoch, post_deter)

        x1 = agent.prj(feat.reshape(B * T, -1))
        x2 = embed.reshape(B * T, -1).detach()
        x1_n = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
        x2_n = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
        c_mat = torch.mm(x1_n.T, x2_n) / (B * T)
        barlow = (torch.diagonal(c_mat) - 1.0).pow(2).sum() + agent.barlow_lambd * c_mat[~torch.eye(x1.shape[-1], dtype=torch.bool, device=x1.device)].pow(2).sum()
        rew_l = torch.mean(-agent.reward(feat).log_prob(tools.to_f32(p_data["reward"])))
        con_l = torch.mean(-agent.cont(feat).log_prob(1.0 - tools.to_f32(p_data["is_terminal"])))
        wm_loss = (
            agent._loss_scales["dyn"] * dyn_loss.mean()
            + agent._loss_scales["rep"] * rep_loss.mean()
            + agent._loss_scales["barlow"] * barlow
            + agent._loss_scales["rew"] * rew_l
            + agent._loss_scales["con"] * con_l
        )

        # Imagination value loss
        with torch.no_grad():
            start = (post_stoch.reshape(-1, *post_stoch.shape[2:]), post_deter.reshape(-1, *post_deter.shape[2:]))
            im_f, _ = agent._imagine(start, agent.imag_horizon + 1)
            im_r = agent._frozen_reward(im_f).mode()
            im_c = agent._frozen_cont(im_f).mean
            im_v = agent._frozen_value(im_f).mode()
            im_sv = agent._frozen_slow_value(im_f).mode()
            w_im = torch.cumprod(im_c * disc, dim=1)
            ret_im = agent._lambda_return(torch.zeros_like(im_c), 1.0 - im_c, im_r, im_v, im_v, disc, agent.lamb)
            tar_pad = torch.cat([ret_im, 0 * ret_im[:, -1:]], 1)
            val_loss = torch.mean(
                w_im[:, :-1] * (-agent.value(im_f).log_prob(tar_pad) - agent.value(im_f).log_prob(im_sv))[:, :-1].unsqueeze(-1)
            )
            boot = ret_im[:, 0].reshape(B, T, 1)
            val = agent._frozen_value(feat).mode()
            sval = agent._frozen_slow_value(feat).mode()
            ret_rep = agent._lambda_return(p_data["is_last"], p_data["is_terminal"], p_data["reward"], val, boot, disc, agent.lamb)
            ret_rep_pad = torch.cat([ret_rep, 0 * ret_rep[:, -1:]], 1)

        repval_dist = agent.value(feat)
        repval_l = torch.mean(
            (1.0 - tools.to_f32(p_data["is_last"]))[:, :-1]
            * (-repval_dist.log_prob(ret_rep_pad.detach()) - repval_dist.log_prob(sval.detach()))[:, :-1].unsqueeze(-1)
        )
        scaled_repval = agent._loss_scales["repval"] * repval_l
        scaled_val = agent._loss_scales["value"] * val_loss

        g_rep = torch.autograd.grad(scaled_repval, rssm_enc_params, retain_graph=True, allow_unused=True)
        g_wm = torch.autograd.grad(wm_loss, rssm_enc_params, retain_graph=False, allow_unused=True)

        v_rep = torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(g_rep, rssm_enc_params)
        ])
        v_wm = torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(g_wm, rssm_enc_params)
        ])
        n_rep = float(v_rep.norm().item())
        n_wm = float(v_wm.norm().item())
        cos = float(torch.dot(v_rep, v_wm).item() / max(n_rep * n_wm, 1e-12))

        loss_val_list.append(float(scaled_val.item()))
        loss_repval_list.append(float(scaled_repval.item()))
        critic_shares.append(float(scaled_repval.item() / max(scaled_val.item() + scaled_repval.item(), 1e-12)))
        rssm_repval_norms.append(n_rep)
        rssm_wm_norms.append(n_wm)
        rssm_cos_sims.append(cos)

    agent._optimizer.zero_grad(set_to_none=True)
    return {
        "mean_scaled_value_loss": float(np.mean(loss_val_list)),
        "mean_scaled_repval_loss": float(np.mean(loss_repval_list)),
        "repval_share_of_total_critic_loss": float(np.mean(critic_shares)),
        "rssm_enc_grad_norm_from_repval": float(np.mean(rssm_repval_norms)),
        "rssm_enc_grad_norm_from_wm": float(np.mean(rssm_wm_norms)),
        "rssm_enc_grad_ratio_repval_over_wm": float(np.mean(rssm_repval_norms) / max(np.mean(rssm_wm_norms), 1e-12)),
        "rssm_enc_grad_cosine_repval_vs_wm": float(np.mean(rssm_cos_sims)),
    }


def _summarize_error_metrics(preds: np.ndarray, targets: np.ndarray, weights: Optional[np.ndarray] = None) -> Dict[str, float]:
    if len(preds) == 0:
        return {"n": 0, "signed_bias": float("nan"), "abs_bias": float("nan"), "rmse": float("nan"), "mae": float("nan"), "effective_coverage": 0.0}
    diff = preds - targets
    return {
        "n": int(len(preds)),
        "signed_bias": float(np.mean(diff)),
        "abs_bias": float(abs(np.mean(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "effective_coverage": float(np.mean(weights)) if weights is not None else 1.0,
    }


def _weighted_error_metrics(preds: np.ndarray, targets: np.ndarray, sample_w: np.ndarray) -> Dict[str, float]:
    w = sample_w / max(float(np.sum(sample_w)), 1e-12)
    diff = preds - targets
    sb = float(np.sum(w * diff))
    return {
        "n": int(len(preds)),
        "signed_bias": sb,
        "abs_bias": abs(sb),
        "rmse": float(np.sqrt(np.sum(w * (diff ** 2)))),
        "mae": float(np.sum(w * np.abs(diff))),
    }


def run_single_game_microscope(
    task: str,
    env_steps: int = 64000,
    seed: int = 101,
    n_diag_batches: int = 48,
    n_mc_states_target: int = 32,
    mc_rollouts: int = 8,
    mc_horizon: int = 500,
    train_arm: str = "B0_Default_RepVal",
) -> Dict[str, Any]:
    """Train NM512/r2dreamer on a non-maze Atari-100k game and run full P0-1/P0-4/P0-6/P1 microscope."""
    device = torch.device("cuda:0")
    tools.set_seed_everywhere(seed)
    t_start = time.perf_counter()

    task_name = f"atari_{task}"
    cfg = load_r2d_config("atari", task_name, rep_loss="r2dreamer", seed=seed, buffer_max_size=100000)
    env, raw_atari = make_env("atari", task, seed=seed)
    tl_wrapper = find_timelimit_wrapper(env)
    eval_env, eval_raw_atari = make_env("atari", task, seed=seed + 1000)
    eval_env.reset()
    eval_tl = find_timelimit_wrapper(eval_env)

    agent = dreamer_mod.Dreamer(cfg.model, env.observation_space, env.action_space).to(device)
    step_box = [0.0]
    if train_arm != "B0_Default_RepVal":
        agent._cal_grad = types.MethodType(
            make_dr_repval_cal_grad(train_arm, current_env_step_getter=lambda: step_box[0]),
            agent,
        )
    buf = buffer_mod.Buffer(cfg.buffer)

    action_repeat = int(cfg.env.action_repeat)
    batch_length = int(cfg.batch_length)
    batch_steps = int(cfg.batch_size * cfg.batch_length)
    updates_needed = tools.Every(batch_steps / float(cfg.env.train_ratio) * action_repeat)

    recent_ring = collections.deque(maxlen=batch_length + 1)
    saved_snapshots: List[Dict[str, Any]] = []
    target_snap_interval = max(env_steps // 40, 1000)
    next_snap_step = 4000

    agent_state = agent.get_initial_state(1)
    obs = env.reset()
    reward = 0.0
    ep_ret = 0.0
    ep_returns: List[float] = []
    ep_idx = 0
    mid_checkpoint_stats: Dict[str, Any] = {}
    episode_id = torch.tensor([0], dtype=torch.int32, device=device)

    step = 0
    data_step = 0
    total_updates = 0
    online_batches = 0
    replay_batches = 0

    while step < env_steps:
        step_box[0] = float(step)
        ale_snap = clone_atari_full_state(raw_atari, tl_wrapper)

        td = obs_to_tensordict(obs, reward, device)
        act, agent_state, log_prob_mu, mu_probs = act_with_logprob(agent, td, agent_state, eval=False)
        is_last_flag = bool(obs["is_last"])

        td_store = td.clone()
        td_store["action"] = act * (0.0 if is_last_flag else 1.0)
        td_store["log_prob_mu"] = log_prob_mu.unsqueeze(-1)
        td_store["collect_step"] = torch.tensor([[float(step)]], dtype=torch.float32, device=device)
        td_store["stoch"] = agent_state["stoch"]
        td_store["deter"] = agent_state["deter"]
        td_store["episode"] = episode_id
        td_cpu = td_store.detach().cpu()
        buf.add_transition(td_cpu)
        recent_ring.append((td_cpu.clone(), ale_snap, mu_probs[0].cpu().numpy().copy(), ep_idx))

        if step >= next_snap_step and len(recent_ring) == batch_length + 1:
            ring_list = list(recent_ring)
            snap_entries = []
            for t_off in (12, 32, 48):
                td_k, st_k, mup_k, ep_k = ring_list[t_off + 1]
                td_next, _, _, _ = ring_list[t_off + 2]
                if not bool(td_k["is_last"].item()) and not bool(td_next["is_first"].item()):
                    snap_entries.append({
                        "t_off": t_off,
                        "ale_snap": st_k,
                        "mu_probs": mup_k,
                        "ep_idx": ep_k,
                        "collect_step": float(td_k["collect_step"].item()),
                    })
            if snap_entries:
                win_tds = torch.stack([x[0] for x in ring_list], dim=1)
                saved_snapshots.append({"window_td": win_tds, "snap_step": int(step), "entries": snap_entries})
                next_snap_step += target_snap_interval

        if is_last_flag:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            ep_idx += 1
            obs = env.reset()
            reward = 0.0
        else:
            step += action_repeat
            data_step += 1
            obs, reward, _, _ = env.step(act[0].cpu().numpy())
            ep_ret += float(reward)

        if (not mid_checkpoint_stats) and step >= (env_steps // 2):
            mid_checkpoint_stats = {
                "step": int(step),
                "updates": int(total_updates),
                "episodes": int(len(ep_returns)),
                "return_mean_all": float(np.mean(ep_returns)) if ep_returns else 0.0,
                "return_last10_mean": float(np.mean(ep_returns[-10:])) if ep_returns else 0.0,
            }

        if data_step > batch_length + 2:
            n_upd = updates_needed(step)
            for _ in range(n_upd):
                will_be_online = (buf._online is not None and len(buf._online.queue) >= buf.batch_size)
                if will_be_online:
                    online_batches += 1
                else:
                    replay_batches += 1
                agent.update(buf)
                total_updates += 1

    train_wall_s = time.perf_counter() - t_start
    total_batches = max(online_batches + replay_batches, 1)
    stale_replay_frac = float(replay_batches / total_batches)
    print(
        f"[Part0:{task}:{train_arm}] Trained {step} frames ({total_updates} updates) in {train_wall_s:.1f}s | "
        f"stale={stale_replay_frac*100:.2f}% | eps={len(ep_returns)} | "
        f"ret_all={np.mean(ep_returns) if ep_returns else 0.0:.2f} | "
        f"ret_last10={np.mean(ep_returns[-10:]) if ep_returns else 0.0:.2f}"
    )

    if train_arm != "B0_Default_RepVal":
        # Lightweight attribution-only run (e.g. Veto1a_NoRepVal comparison)
        env.close()
        eval_env.close()
        return {
            "task": task_name,
            "train_arm": train_arm,
            "env_steps": int(step),
            "total_updates": int(total_updates),
            "train_episodes": int(len(ep_returns)),
            "train_return_all_mean": float(np.mean(ep_returns)) if ep_returns else 0.0,
            "train_return_last10_mean": float(np.mean(ep_returns[-10:])) if ep_returns else 0.0,
            "train_wall_s": float(train_wall_s),
        }

    # P0-6: Measure repval_grad & Critic loss share attribution
    grad_attribution = _measure_repval_grad_attribution(agent, buf, n_batches=8)

    # ------------------------------------------------------------------
    # Part 3A: Uniform Replay Batch Audit (rho_t, H_eff, 15-step trace, variance)
    # ------------------------------------------------------------------
    agent.eval()
    disc = 1.0 - 1.0 / agent.horizon
    all_rho, all_w, all_age_frac = [], [], []
    all_G_B0_minus_B, all_delta_B = [], []
    all_trace15_prod = []
    cv_deltas = {m: [] for m in ("exact_cached", "strat_topk_tail", "k1_reuse")}
    cv_advs = {m: [] for m in ("exact_cached", "strat_topk_tail", "k1_reuse")}
    strat_top2_masses = []

    with torch.no_grad():
        for _ in range(n_diag_batches):
            data, _, initial = buf.sample(prefer_online=False)
            p_data = agent.preprocess(data.clone())
            B_sz, T_len = p_data.shape
            embed = agent._frozen_encoder(p_data)
            post_stoch, post_deter, _ = agent._frozen_rssm.observe(
                embed, p_data["action"], initial, p_data["is_first"]
            )
            feat = agent._frozen_rssm.get_feat(post_stoch, post_deter)
            start = (
                post_stoch.reshape(-1, *post_stoch.shape[2:]),
                post_deter.reshape(-1, *post_deter.shape[2:]),
            )
            imag_feat, _ = agent._imagine(start, agent.imag_horizon + 1)
            imag_rew = agent._frozen_reward(imag_feat).mode()
            imag_cont = agent._frozen_cont(imag_feat).mean
            imag_val = agent._frozen_value(imag_feat).mode()
            ret_imag = agent._lambda_return(
                torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_rew, imag_val, imag_val, disc, agent.lamb
            )
            boot = ret_imag[:, 0].reshape(B_sz, T_len, 1)
            val = agent._frozen_value(feat).mode()
            ret_b0 = agent._lambda_return(
                p_data["is_last"], p_data["is_terminal"], p_data["reward"], val, boot, disc, agent.lamb
            )

            actor_dist = agent._frozen_actor(feat[:, :-1])
            iw = compute_importance_weights(
                actor_dist, p_data["action"][:, 1:], p_data["log_prob_mu"][:, :-1],
                p_data["is_last"], p_data["is_first"], rho_bar=1.0, lamb=agent.lamb
            )
            valid = iw["valid_t"].squeeze(-1) > 0.5
            live = (1.0 - tools.to_f32(p_data["is_terminal"][:, 1:])) * disc
            delta_B = tools.to_f32(p_data["reward"][:, 1:]) + live * boot[:, 1:] - boot[:, :-1]
            age_frac = torch.clamp((float(step) - tools.to_f32(p_data["collect_step"][:, :-1])) / max(float(step), 1.0), 0.0, 1.0)

            all_rho.append(iw["rho"].squeeze(-1)[valid].cpu().numpy())
            all_w.append(iw["w"].squeeze(-1)[valid].cpu().numpy())
            all_age_frac.append(age_frac.squeeze(-1)[valid].cpu().numpy())
            all_G_B0_minus_B.append((ret_b0 - boot[:, :-1]).squeeze(-1)[valid].cpu().numpy())
            all_delta_B.append(delta_B.squeeze(-1)[valid].cpu().numpy())

            # P0-6: 15-step trace product prod_{k=0}^{14} (gamma * c_{t+k}) on non-boundary 15-step windows
            gc = (live * iw["c"]).squeeze(-1)  # (B, T-1)
            v_np = valid.cpu().numpy()
            gc_np = gc.cpu().numpy()
            for b_i in range(B_sz):
                for t0 in range(0, T_len - 16, 4):
                    if np.all(v_np[b_i, t0:t0 + 15]):
                        all_trace15_prod.append(float(np.prod(gc_np[b_i, t0:t0 + 15])))

            q1_step0 = (imag_rew[:, 1] + disc * imag_cont[:, 1] * imag_val[:, 1]).reshape(B_sz, T_len)[:, :-1]
            for cv_mode in ("exact_cached", "strat_topk_tail", "k1_reuse"):
                adv_cv, cv_st = compute_onestep_wm_advantage_cv(
                    agent, post_stoch[:, :-1], post_deter[:, :-1],
                    iw["safe_act"], iw["pi_probs"], disc=disc,
                    mode=cv_mode, topk=2, cv_stride=1,
                    imag_q1_step0=q1_step0 if cv_mode == "k1_reuse" else None,
                )
                cv_deltas[cv_mode].append((delta_B - adv_cv).squeeze(-1)[valid].cpu().numpy())
                cv_advs[cv_mode].append(adv_cv.squeeze(-1)[valid].cpu().numpy())
                if cv_mode == "strat_topk_tail":
                    strat_top2_masses.append(cv_st.get("topk_mass_mean", 1.0))

    rho_arr = np.concatenate(all_rho).astype(np.float64)
    w_arr = np.concatenate(all_w).astype(np.float64)
    age_arr = np.concatenate(all_age_frac).astype(np.float64)
    g_minus_b_arr = np.concatenate(all_G_B0_minus_B).astype(np.float64)
    delta_B_arr = np.concatenate(all_delta_B).astype(np.float64)
    trace15_arr = np.asarray(all_trace15_prod, dtype=np.float64)

    def _ess(x: np.ndarray) -> float:
        d = float(np.mean(x ** 2))
        return float((np.mean(x) ** 2) / d) if d > 1e-18 else 0.0

    e_rho = float(np.mean(rho_arr))
    h_eff = float(1.0 / max(1.0 - disc * agent.lamb * e_rho, 1e-12))
    h_b0 = float(1.0 / max(1.0 - disc * agent.lamb, 1e-12))

    age_bins = {}
    for bname, lo, hi in [
        ("recent_top10pct", 0.0, 0.10),
        ("age_10_25pct", 0.10, 0.25),
        ("age_25_50pct", 0.25, 0.50),
        ("age_50_75pct", 0.50, 0.75),
        ("oldest_75_100pct", 0.75, 1.01),
    ]:
        m = (age_arr >= lo) & (age_arr < hi)
        if np.any(m):
            er_b = float(np.mean(rho_arr[m]))
            age_bins[bname] = {
                "n": int(np.sum(m)),
                "p_rho_gt_0_1": float(np.mean(rho_arr[m] > 0.1)),
                "p_rho_gt_0_5": float(np.mean(rho_arr[m] > 0.5)),
                "rho_mean": er_b,
                "h_eff": float(1.0 / max(1.0 - disc * agent.lamb * er_b, 1e-12)),
                "kish_ess_rho": _ess(rho_arr[m]),
                "mean_G_B0_minus_B": float(np.mean(g_minus_b_arr[m])),
            }

    rho_survival = {
        "n_valid_transitions": int(len(rho_arr)),
        "e_rho": e_rho,
        "p_rho_gt_0_1": float(np.mean(rho_arr > 0.1)),
        "p_rho_gt_0_5": float(np.mean(rho_arr > 0.5)),
        "p_rho_eq_1_0": float(np.mean(rho_arr >= 0.9999)),
        "rho_median": float(np.median(rho_arr)),
        "rho_p10": float(np.percentile(rho_arr, 10)),
        "rho_p25": float(np.percentile(rho_arr, 25)),
        "rho_p75": float(np.percentile(rho_arr, 75)),
        "rho_p90": float(np.percentile(rho_arr, 90)),
        "kish_ess_rho": _ess(rho_arr),
        "kish_ess_w": _ess(w_arr),
        "p0_6_h_eff": h_eff,
        "p0_6_h_b0_uncorrected": h_b0,
        "p0_6_imag_horizon": int(agent.imag_horizon),
        "p0_6_trace15_n": int(len(trace15_arr)),
        "p0_6_trace15_median": float(np.median(trace15_arr)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_mean": float(np.mean(trace15_arr)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_p75": float(np.percentile(trace15_arr, 75)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_p90": float(np.percentile(trace15_arr, 90)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_gt_0_01_frac": float(np.mean(trace15_arr > 0.01)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_gt_0_10_frac": float(np.mean(trace15_arr > 0.10)) if len(trace15_arr) else float("nan"),
        "mean_G_B0_minus_B": float(np.mean(g_minus_b_arr)),
        "pass_rho_survival_gt_35pct": bool(np.mean(rho_arr > 0.1) > 0.35),
        "by_age_bin": age_bins,
    }

    # Descriptive marginal variance (NOT a kill gate per P0-1!)
    var_delta_B = float(np.var(delta_B_arr))
    var_rho_delta_B = float(np.var(rho_arr * delta_B_arr))
    marginal_var_descriptive = {"var_delta_B": var_delta_B, "var_rho_delta_B": var_rho_delta_B, "variants": {}}
    for cv_mode in ("exact_cached", "strat_topk_tail", "k1_reuse"):
        d_dr = np.concatenate(cv_deltas[cv_mode]).astype(np.float64)
        a_hat = np.concatenate(cv_advs[cv_mode]).astype(np.float64)
        entry = {
            "ratio_var_delta_DR_over_B": float(np.var(d_dr) / max(var_delta_B, 1e-12)),
            "ratio_var_rho_delta_DR_over_B": float(np.var(rho_arr * d_dr) / max(var_rho_delta_B, 1e-12)),
            "corr_delta_B_vs_adv_hat": float(np.corrcoef(delta_B_arr, a_hat)[0, 1]) if np.std(a_hat) > 1e-12 else 0.0,
        }
        if cv_mode == "strat_topk_tail":
            entry["top2_mass_mean"] = float(np.mean(strat_top2_masses))
        marginal_var_descriptive["variants"][cv_mode] = entry

    # ------------------------------------------------------------------
    # Part 3B: Fixed-State All-Action Conditional Variance (P0-1 + P1) &
    #          True Ground-Truth MC Value Calibration Audit Across ALL 12 Arms (P0-4)
    # ------------------------------------------------------------------
    cand_items = [(s_idx, ent) for s_idx, snap in enumerate(saved_snapshots) for ent in snap["entries"]]
    if len(cand_items) > n_mc_states_target:
        pick_idx = np.linspace(0, len(cand_items) - 1, n_mc_states_target, dtype=int)
        selected_items = [cand_items[i] for i in pick_idx]
    else:
        selected_items = cand_items

    by_snap: Dict[int, List[Dict[str, Any]]] = {}
    for s_idx, ent in selected_items:
        by_snap.setdefault(s_idx, []).append(ent)

    arm_preds: Dict[str, List[float]] = {a: [] for a in VALID_ARMS}
    arm_weights: Dict[str, List[float]] = {a: [] for a in VALID_ARMS}
    mc_targets_boot, mc_targets_raw, mc_se_list, mc_term_list = [], [], [], []
    state_ages, state_rhos, state_is_recent20ep = [], [], []
    fixed_state_rows: List[Dict[str, float]] = []
    # Also compare DR_RepVal with frozen_slow_value (P0-3 V_bar ablation)
    dr_exact_slow_preds: List[float] = []

    recency_tau = 15000.0
    recent10_cutoff = 0.10 * float(step)
    recent20ep_cutoff = max(ep_idx - 20, 0)

    for s_idx, entries in by_snap.items():
        snap = saved_snapshots[s_idx]
        win_td = snap["window_td"].to(device)
        initial = (win_td["stoch"][:, 0], win_td["deter"][:, 0])
        data = win_td[:, 1:].clone()
        data.set_("action", win_td["action"][:, :-1].clone())
        p_data = agent.preprocess(data)

        with torch.no_grad():
            embed = agent._frozen_encoder(p_data)
            post_stoch, post_deter, _ = agent._frozen_rssm.observe(embed, p_data["action"], initial, p_data["is_first"])
            feat = agent._frozen_rssm.get_feat(post_stoch, post_deter)
            B_sz, T_len = p_data.shape
            start = (post_stoch.reshape(-1, *post_stoch.shape[2:]), post_deter.reshape(-1, *post_deter.shape[2:]))
            imag_feat, _ = agent._imagine(start, agent.imag_horizon + 1)
            imag_rew = agent._frozen_reward(imag_feat).mode()
            imag_cont = agent._frozen_cont(imag_feat).mean
            imag_val = agent._frozen_value(imag_feat).mode()
            ret_imag = agent._lambda_return(
                torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_rew, imag_val, imag_val, disc, agent.lamb
            )
            boot = ret_imag[:, 0].reshape(B_sz, T_len, 1)
            val = agent._frozen_value(feat).mode()
            ret_b0 = agent._lambda_return(p_data["is_last"], p_data["is_terminal"], p_data["reward"], val, boot, disc, agent.lamb)

            actor_dist = agent._frozen_actor(feat[:, :-1])
            iw = compute_importance_weights(
                actor_dist, p_data["action"][:, 1:], p_data["log_prob_mu"][:, :-1],
                p_data["is_last"], p_data["is_first"], rho_bar=1.0, lamb=agent.lamb
            )
            ret_v1b, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=None)
            ret_v1b2, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], val, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=None)

            q1_step0 = (imag_rew[:, 1] + disc * imag_cont[:, 1] * imag_val[:, 1]).reshape(B_sz, T_len)[:, :-1]
            adv_exact, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="exact_cached", value_head="frozen_value")
            adv_exact_slow, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="exact_cached", value_head="frozen_slow_value")
            adv_strat1, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="strat_topk_tail", topk=2, cv_stride=1)
            adv_strat2, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="strat_topk_tail", topk=2, cv_stride=2)
            adv_k1, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="k1_reuse", imag_q1_step0=q1_step0)

            ret_dr_exact, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_exact)
            ret_dr_exact_slow, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_exact_slow)
            ret_dr_strat1, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_strat1)
            ret_dr_strat2, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_strat2)
            ret_dr_k1, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_k1)

        for ent in entries:
            t_off = int(ent["t_off"])
            age_steps = max(float(step) - float(ent["collect_step"]), 0.0)
            age_f = age_steps / max(float(step), 1.0)
            is_rec20 = 1.0 if int(ent["ep_idx"]) >= recent20ep_cutoff else 0.0

            mc_res = run_true_mc_rollouts(
                agent, eval_env, eval_raw_atari, eval_tl,
                ent["ale_snap"], post_stoch[:, t_off], post_deter[:, t_off],
                disc=disc, n_rollouts=mc_rollouts, mc_horizon=mc_horizon,
            )
            fs_res = eval_fixed_state_all_actions_real_env(
                agent, eval_env, eval_raw_atari, eval_tl,
                ent["ale_snap"], post_stoch[:, t_off], post_deter[:, t_off],
                boot_t=float(boot[0, t_off, 0].item()),
                pi_probs_s=iw["pi_probs"][0, t_off].cpu().numpy().astype(np.float64),
                mu_probs_s=np.asarray(ent["mu_probs"], dtype=np.float64),
                disc=disc,
            )
            fixed_state_rows.append(fs_res)

            mc_targets_boot.append(mc_res["mc_boot_mean"])
            mc_targets_raw.append(mc_res["mc_raw_mean"])
            mc_se_list.append(mc_res["mc_boot_se"])
            mc_term_list.append(mc_res["term_frac"])
            state_ages.append(age_f)
            state_rhos.append(float(iw["rho"][0, t_off, 0].item()))
            state_is_recent20ep.append(is_rec20)

            g_b0 = float(ret_b0[0, t_off, 0].item())
            b_t = float(boot[0, t_off, 0].item())
            g_v1b = float(ret_v1b[0, t_off, 0].item())
            g_v1b2 = float(ret_v1b2[0, t_off, 0].item())
            w_rec = math.exp(-age_steps / recency_tau)
            w_recent10 = 1.0 if age_steps <= recent10_cutoff else 0.0

            arm_preds["B0_Default_RepVal"].append(g_b0)
            arm_weights["B0_Default_RepVal"].append(1.0)
            arm_preds["Veto1a_NoRepVal"].append(b_t)
            arm_weights["Veto1a_NoRepVal"].append(0.0)
            arm_preds["Veto1b_Plain_BootVTrace"].append(g_v1b)
            arm_weights["Veto1b_Plain_BootVTrace"].append(1.0)
            arm_preds["Veto1b2_2611.19969_Uniform"].append(g_v1b2)
            arm_weights["Veto1b2_2611.19969_Uniform"].append(1.0)
            arm_preds["Veto1b2_2611.19969_Recent75"].append(g_v1b2)
            arm_weights["Veto1b2_2611.19969_Recent75"].append(is_rec20)
            arm_preds["Veto1c_Recency_RepVal"].append(w_rec * g_b0 + (1.0 - w_rec) * b_t)
            arm_weights["Veto1c_Recency_RepVal"].append(w_rec)
            arm_preds["Veto1e_RecentOnly_RepVal"].append(w_recent10 * g_b0 + (1.0 - w_recent10) * b_t)
            arm_weights["Veto1e_RecentOnly_RepVal"].append(w_recent10)
            arm_preds["Veto1f_BootVTrace_Recent"].append(w_recent10 * g_v1b + (1.0 - w_recent10) * b_t)
            arm_weights["Veto1f_BootVTrace_Recent"].append(w_recent10)
            arm_preds["DR_RepVal_ExactCached"].append(float(ret_dr_exact[0, t_off, 0].item()))
            arm_weights["DR_RepVal_ExactCached"].append(1.0)
            arm_preds["DR_RepVal_StratTopK2Tail"].append(float(ret_dr_strat1[0, t_off, 0].item()))
            arm_weights["DR_RepVal_StratTopK2Tail"].append(1.0)
            arm_preds["DR_RepVal_StratTopK2Tail_S2"].append(float(ret_dr_strat2[0, t_off, 0].item()))
            arm_weights["DR_RepVal_StratTopK2Tail_S2"].append(1.0)
            arm_preds["DR_RepVal_K1Reuse"].append(float(ret_dr_k1[0, t_off, 0].item()))
            arm_weights["DR_RepVal_K1Reuse"].append(1.0)
            dr_exact_slow_preds.append(float(ret_dr_exact_slow[0, t_off, 0].item()))

    # Summarize P0-1 Fixed-State Conditional Variance & P1 Soft-vs-Hard / V_bar Audit
    def _nanmean(k):
        vals = [r[k] for r in fixed_state_rows if not math.isnan(r[k])]
        return float(np.mean(vals)) if vals else float("nan")

    v_pi_b_mean = _nanmean("var_pi_b")
    v_pi_dr_mean = _nanmean("var_pi_dr")
    v_mu_b_mean = _nanmean("var_mu_rho_b")
    v_mu_dr_mean = _nanmean("var_mu_rho_dr")
    fixed_state_audit = {
        "n_states": len(fixed_state_rows),
        "mean_fixed_state_var_pi_B": v_pi_b_mean,
        "mean_fixed_state_var_pi_DR": v_pi_dr_mean,
        "ratio_fixed_state_var_pi_DR_over_B": float(v_pi_dr_mean / max(v_pi_b_mean, 1e-12)),
        "mean_fixed_state_var_mu_rho_B": v_mu_b_mean,
        "mean_fixed_state_var_mu_rho_DR": v_mu_dr_mean,
        "ratio_fixed_state_var_mu_rho_DR_over_B": float(v_mu_dr_mean / max(v_mu_b_mean, 1e-12)),
        "frac_states_pi_var_reduced": float(np.mean([r["var_pi_dr"] < r["var_pi_b"] for r in fixed_state_rows])),
        "frac_states_mu_rho_var_reduced": float(np.mean([r["var_mu_rho_dr"] < r["var_mu_rho_b"] for r in fixed_state_rows])),
        "corr_true_A_vs_model_soft_val": _nanmean("corr_true_vs_soft_val"),
        "corr_true_A_vs_model_hard_val": _nanmean("corr_true_vs_hard_val"),
        "corr_true_A_vs_model_soft_slow": _nanmean("corr_true_vs_soft_slow"),
        "p1_corr_soft_vs_hard_prior_Ahat": _nanmean("corr_soft_vs_hard"),
        "p1_mae_soft_vs_hard_prior_Ahat": _nanmean("mae_soft_vs_hard"),
        "p0_3_corr_frozen_value_vs_slow_value_Ahat": _nanmean("corr_val_vs_slow"),
    }

    mc_boot_arr = np.asarray(mc_targets_boot, dtype=np.float64)
    mc_raw_arr = np.asarray(mc_targets_raw, dtype=np.float64)
    st_age_arr = np.asarray(state_ages, dtype=np.float64)
    rec20_arr = np.asarray(state_is_recent20ep, dtype=np.float64)
    stale90_mask = st_age_arr > 0.10
    recent10_mask = st_age_arr <= 0.10

    # Faithful 75% recent-20-ep / 25% uniform sampling weights (P0-4 arXiv:2611.19969 §IV.D)
    n_tot = max(len(mc_boot_arr), 1)
    n_rec20 = float(np.sum(rec20_arr))
    if n_rec20 > 0:
        w_recent75 = 0.25 / n_tot + 0.75 * (rec20_arr / n_rec20)
    else:
        w_recent75 = np.full(n_tot, 1.0 / n_tot, dtype=np.float64)

    arm_mc_table = {}
    for arm in VALID_ARMS:
        p_arr = np.asarray(arm_preds[arm], dtype=np.float64)
        w_arr_a = np.asarray(arm_weights[arm], dtype=np.float64)
        entry = {
            "overall": _summarize_error_metrics(p_arr, mc_boot_arr, w_arr_a),
            "stale_90pct": _summarize_error_metrics(p_arr[stale90_mask], mc_boot_arr[stale90_mask], w_arr_a[stale90_mask]),
            "recent_10pct": _summarize_error_metrics(p_arr[recent10_mask], mc_boot_arr[recent10_mask], w_arr_a[recent10_mask]),
            "recent75_sampling_weighted": _weighted_error_metrics(p_arr, mc_boot_arr, w_recent75),
            "overall_vs_raw_mc": _summarize_error_metrics(p_arr, mc_raw_arr, w_arr_a),
        }
        arm_mc_table[arm] = entry

    arm_mc_table["DR_RepVal_ExactCached_SlowVal_Ablation"] = {
        "overall": _summarize_error_metrics(np.asarray(dr_exact_slow_preds, dtype=np.float64), mc_boot_arr),
        "stale_90pct": _summarize_error_metrics(np.asarray(dr_exact_slow_preds, dtype=np.float64)[stale90_mask], mc_boot_arr[stale90_mask]),
    }

    paired_vs = {}
    for dr_arm in ("DR_RepVal_ExactCached", "DR_RepVal_StratTopK2Tail", "DR_RepVal_StratTopK2Tail_S2", "DR_RepVal_K1Reuse"):
        paired_vs[dr_arm] = {}
        dr_ov = arm_mc_table[dr_arm]["overall"]
        dr_st = arm_mc_table[dr_arm]["stale_90pct"]
        for base_arm in (
            "B0_Default_RepVal",
            "Veto1a_NoRepVal",
            "Veto1b_Plain_BootVTrace",
            "Veto1b2_2611.19969_Uniform",
            "Veto1b2_2611.19969_Recent75",
            "Veto1c_Recency_RepVal",
            "Veto1e_RecentOnly_RepVal",
            "Veto1f_BootVTrace_Recent",
        ):
            b_ov = arm_mc_table[base_arm]["overall"]
            b_st = arm_mc_table[base_arm]["stale_90pct"]
            paired_vs[dr_arm][f"vs_{base_arm}"] = {
                "overall_rmse_delta": float(dr_ov["rmse"] - b_ov["rmse"]),
                "overall_abs_bias_delta": float(dr_ov["abs_bias"] - b_ov["abs_bias"]),
                "stale90_rmse_delta": float(dr_st["rmse"] - b_st["rmse"]),
                "stale90_abs_bias_delta": float(dr_st["abs_bias"] - b_st["abs_bias"]),
            }

    mc_audit = {
        "n_states": int(len(mc_boot_arr)),
        "n_stale_90pct": int(np.sum(stale90_mask)),
        "n_recent_10pct": int(np.sum(recent10_mask)),
        "n_recent_20ep": int(n_rec20),
        "mc_rollouts_per_state": int(mc_rollouts),
        "mc_horizon_data_steps": int(mc_horizon),
        "mc_boot_mean": float(np.mean(mc_boot_arr)) if len(mc_boot_arr) else float("nan"),
        "mc_boot_se_mean": float(np.mean(mc_se_list)) if mc_se_list else float("nan"),
        "mc_natural_termination_frac": float(np.mean(mc_term_list)) if mc_term_list else float("nan"),
        "evaluated_states_mean_rho": float(np.mean(state_rhos)) if state_rhos else float("nan"),
        "per_arm": arm_mc_table,
        "paired_deltas": paired_vs,
    }

    env.close()
    eval_env.close()

    return {
        "task": task_name,
        "action_dim": int(agent.act_dim),
        "env_steps": int(step),
        "data_steps": int(data_step),
        "total_updates": int(total_updates),
        "online_batches": int(online_batches),
        "replay_batches": int(replay_batches),
        "stale_replay_batch_frac": stale_replay_frac,
        "train_episodes": int(len(ep_returns)),
        "train_return_all_mean": float(np.mean(ep_returns)) if ep_returns else 0.0,
        "train_return_last10_mean": float(np.mean(ep_returns[-10:])) if ep_returns else 0.0,
        "mid_checkpoint": mid_checkpoint_stats,
        "train_wall_s": float(train_wall_s),
        "total_game_wall_s": float(time.perf_counter() - t_start),
        "p0_6_repval_grad_attribution": grad_attribution,
        "rho_survival": rho_survival,
        "p0_1_fixed_state_all_action_audit": fixed_state_audit,
        "marginal_variance_descriptive_only": marginal_var_descriptive,
        "mc_value_audit": mc_audit,
    }


# ---------------------------------------------------------------------------
# Section 4: Strict FP32 End-to-End Training Wall-Clock Gate (P0-2)
# ---------------------------------------------------------------------------

def run_wallclock_benchmark(seed: int = 101, warmup_updates: int = 3, timed_updates: int = 10, rounds: int = 2) -> Dict[str, Any]:
    device = torch.device("cuda:0")
    arms_to_time = [
        "B0_Default_RepVal",
        "Veto1b_Plain_BootVTrace",
        "Veto1e_RecentOnly_RepVal",
        "DR_RepVal_ExactCached",
        "DR_RepVal_StratTopK2Tail",
        "DR_RepVal_StratTopK2Tail_S2",
        "DR_RepVal_K1Reuse",
    ]
    results = {}

    for cfg_name, suite, task, task_name, rep_loss in [
        ("seaquest_A18_r2dreamer", "atari", "seaquest", "atari_seaquest", "r2dreamer"),
        ("seaquest_A18_dreamer", "atari", "seaquest", "atari_seaquest", "dreamer"),
        ("breakout_A4_r2dreamer", "atari", "breakout", "atari_breakout", "r2dreamer"),
    ]:
        tools.set_seed_everywhere(seed)
        cfg = load_r2d_config(suite, task_name, rep_loss=rep_loss, seed=seed, buffer_max_size=10000)
        env, _ = make_env(suite, task, seed=seed)
        agent = dreamer_mod.Dreamer(cfg.model, env.observation_space, env.action_space).to(device)
        buf = buffer_mod.Buffer(cfg.buffer)

        obs = env.reset()
        reward = 0.0
        agent_state = agent.get_initial_state(1)
        ep_id = torch.tensor([0], dtype=torch.int32, device=device)
        for k in range(300):
            td = obs_to_tensordict(obs, reward, device)
            act, agent_state, log_prob_mu, _ = act_with_logprob(agent, td, agent_state, eval=False)
            is_last_flag = bool(obs["is_last"])
            td_store = td.clone()
            td_store["action"] = act * (0.0 if is_last_flag else 1.0)
            td_store["log_prob_mu"] = log_prob_mu.unsqueeze(-1)
            td_store["collect_step"] = torch.tensor([[float(k * 4)]], dtype=torch.float32, device=device)
            td_store["stoch"] = agent_state["stoch"]
            td_store["deter"] = agent_state["deter"]
            td_store["episode"] = ep_id
            buf.add_transition(td_store.detach().cpu())
            if is_last_flag:
                obs = env.reset()
                reward = 0.0
            else:
                obs, reward, _, _ = env.step(act[0].cpu().numpy())
        env.close()

        step_ref = [1200.0]
        ms_per_arm: Dict[str, List[float]] = {a: [] for a in arms_to_time}

        for r_idx in range(rounds):
            order = arms_to_time if (r_idx % 2 == 0) else list(reversed(arms_to_time))
            for arm in order:
                agent._cal_grad = types.MethodType(
                    make_dr_repval_cal_grad(arm, current_env_step_getter=lambda: step_ref[0]),
                    agent,
                )
                for _ in range(warmup_updates):
                    agent.update(buf)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(timed_updates):
                    agent.update(buf)
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) / float(timed_updates) * 1000.0
                ms_per_arm[arm].append(dt_ms)

        b0_ms = float(np.mean(ms_per_arm["B0_Default_RepVal"]))
        arm_summary = {}
        for arm in arms_to_time:
            m_ms = float(np.mean(ms_per_arm[arm]))
            arm_summary[arm] = {
                "ms_per_update_mean": m_ms,
                "ms_per_update_rounds": [float(x) for x in ms_per_arm[arm]],
                "ratio_vs_B0": float(m_ms / b0_ms),
                "pass_le_1_08x": bool(m_ms / b0_ms <= 1.08),
                "pass_target_le_1_05x": bool(m_ms / b0_ms <= 1.05),
            }
        results[cfg_name] = {
            "action_dim": int(agent.act_dim),
            "rep_loss": rep_loss,
            "warmup_updates": warmup_updates,
            "timed_updates_per_round": timed_updates,
            "rounds": rounds,
            "arms": arm_summary,
        }
        print(
            f"[WallClock:{cfg_name}] B0={b0_ms:.2f}ms | "
            + " | ".join(f"{a}={arm_summary[a]['ratio_vs_B0']:.3f}x" for a in arms_to_time[1:])
        )

    return results


# ---------------------------------------------------------------------------
# Main Entry
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--env_steps", type=int, default=64000)
    parser.add_argument("--veto1a_probe_steps", type=int, default=32000)
    parser.add_argument("--n_diag_batches", type=int, default=48)
    parser.add_argument("--n_mc_states", type=int, default=32)
    parser.add_argument("--mc_rollouts", type=int, default=8)
    parser.add_argument("--mc_horizon", type=int, default=500)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t_global = time.perf_counter()
    fp32_info = patch_r2dreamer_fp32(dreamer_mod)

    print("=== [Section 1] Exact FP64 Theorem 1/2/Corrected-3 + P0-1/P0-2 Checks ===")
    sec1 = run_fp64_theory_checks(seed=args.seed)
    print(
        f"[Sec1] pass={sec1['pass_all']} | T1={sec1['theorem1_general_max_err']:.2e} | "
        f"StratBias={sec1['p0_2_strat_topk_tail_exact_bias_max_err']:.2e} | "
        f"StratVar/K1={sec1['p0_2_strat_topk_tail_var_over_k1reuse']:.4f} | "
        f"T2_Delta_s={sec1['theorem2_delta_s_adv_invariance_max_err']:.2e} | "
        f"T3_4term={sec1['p0_1_theorem3_4term_decomp_max_err']:.2e} | "
        f"T3_CE(c0=-4)={sec1['p0_1_theorem3_counterexample_c0_neg4_var_ratio']:.2f}x"
    )

    print("=== [Section 2] NM512/r2dreamer Off-by-1 Alignment, P0-3 Boundary & Parity Unit Tests ===")
    sec2 = run_alignment_and_engineering_checks(seed=args.seed)
    print(f"[Sec2] pass={sec2['pass_all']} | t0_diff={sec2['zero_t0_leakage_max_diff']:.2e}")

    print("=== [Section 3] Real NM512/r2dreamer Microscope (Atari-100k Seaquest & Breakout) ===")
    sec3 = {}
    for game in ("seaquest", "breakout"):
        sec3[f"atari_{game}"] = run_single_game_microscope(
            task=game,
            env_steps=args.env_steps,
            seed=args.seed,
            n_diag_batches=args.n_diag_batches,
            n_mc_states_target=args.n_mc_states,
            mc_rollouts=args.mc_rollouts,
            mc_horizon=args.mc_horizon,
            train_arm="B0_Default_RepVal",
        )

    # P0-6: Matched Veto1a_NoRepVal short live probe on Breakout (same seed=101, 32k frames)
    print(f"=== [Section 3b] P0-6 Matched Veto1a_NoRepVal Live Probe (Breakout, {args.veto1a_probe_steps} frames) ===")
    sec3_veto1a_probe = run_single_game_microscope(
        task="breakout",
        env_steps=args.veto1a_probe_steps,
        seed=args.seed,
        train_arm="Veto1a_NoRepVal",
    )

    print("=== [Section 4] Strict FP32 Wall-Clock Benchmark (P0-2) ===")
    sec4 = run_wallclock_benchmark(seed=args.seed)

    total_wall_s = time.perf_counter() - t_global
    total_gpuh = total_wall_s / 3600.0

    rho_pass_all = all(v["rho_survival"]["pass_rho_survival_gt_35pct"] for v in sec3.values())
    strat_s1_wall_pass = all(v["arms"]["DR_RepVal_StratTopK2Tail"]["pass_le_1_08x"] for v in sec4.values())
    strat_s2_wall_pass = all(v["arms"]["DR_RepVal_StratTopK2Tail_S2"]["pass_le_1_08x"] for v in sec4.values())
    exact_wall_pass = all(v["arms"]["DR_RepVal_ExactCached"]["pass_le_1_08x"] for v in sec4.values())
    k1_wall_pass = all(v["arms"]["DR_RepVal_K1Reuse"]["pass_le_1_08x"] for v in sec4.values())

    gate_summary = {
        "gate_fp64_theorem1_2_corrected3_and_strat_lt_1e13": bool(sec1["pass_all"]),
        "gate_offby1_alignment_p0_3_boundary_and_parity": bool(sec2["pass_all"]),
        "gate_rho_survival_gt_35pct_all_games": bool(rho_pass_all),
        "gate_wallclock_strat_top2_tail_s1_le_1_08x_all": bool(strat_s1_wall_pass),
        "gate_wallclock_strat_top2_tail_s2_le_1_08x_all": bool(strat_s2_wall_pass),
        "gate_wallclock_exact_cached_le_1_08x_all": bool(exact_wall_pass),
        "gate_wallclock_k1reuse_le_1_08x_all": bool(k1_wall_pass),
        "budget_within_0_50_gpuh": bool(total_gpuh <= 0.50),
    }

    payload = {
        "meta": {
            "idea_id": "AR109-05",
            "slug": "dr_repval",
            "stage": "part0_microscope_p0_patched",
            "external_review_patches_applied": ["P0-1", "P0-2", "P0-3", "P0-4", "P0-5", "P0-6", "P1_soft_hard_prior"],
            "locked_v_bar_semantics": "_frozen_value (matching imag_value in dreamer.py:L498; ablated vs _frozen_slow_value)",
            "probe_seed": int(args.seed),
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "r2dreamer_commit": "becf3387a495e5291d2fc7af94763bebc2f9afef",
            "fp32_policy": fp32_info,
            "compile_flag": False,
            "total_wall_clock_s": float(total_wall_s),
            "total_gpuh": float(total_gpuh),
        },
        "section_1_fp64_theory": sec1,
        "section_2_alignment_and_parity": sec2,
        "section_3_real_r2dreamer_microscope": sec3,
        "section_3b_p0_6_veto1a_live_probe": sec3_veto1a_probe,
        "section_4_wallclock_fp32": sec4,
        "gate_summary": gate_summary,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    print(f"=== DONE Part 0 in {total_wall_s:.1f}s ({total_gpuh:.4f} GPUh) -> {out_path} ===")
    print("GATE SUMMARY:", json.dumps(gate_summary, indent=2))


if __name__ == "__main__":
    main()
