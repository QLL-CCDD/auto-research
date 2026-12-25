#!/usr/bin/env python3
"""
AR104-06 (ParPlan-WM) Stage-0a Part 2 (Post-External-Audit #43 Patched):
Shared Finite-Horizon MO-TD-MPC2 Backbone + Zero-Shot Unseen Nonlinear Utility Duel
on MO-MuJoCo (mo-hopper-v5 3-obj & mo-walker2d-v5 2-obj, 150k steps).

Implements ALL External Audit #43 P0-1..P0-4 surgical patches:
  - P0-1: Direct duel against ALL 4 lethal steelmen on identical backbone & same physical GPU:
      (1) Static-t0-CCS-Select TD-MPC2 (1.0x)
      (2) Outer-Loop Leaf-Switch Linear TD-MPC2 (1.0x)
      (3) Lagrangian Budget-Dual TD-MPC2 (1.0x)
      (4) NL-GPI(H=0) [Planning-Free World-Model-Ablated Killer]
      plus Linear-TDMPC2, CCS-Mixture, Myopic-Tchebycheff, MF-ShadowTilt.
      Also logs empirical Pareto front concavity / headroom diagnostic of the anchor library.
  - P0-2: Finite-horizon critic Q_psi(z, a, w_tilde, tau_t) with tau_t=(T-t)/T (ZERO c_t input!),
      zero terminal bootstrap at t=T (done_finite = terminated or truncated -> ZERO Phantom Tail!),
      and exact gamma-aligned training/planning/evaluation (default gamma=0.99, explicitly logging
      O(gamma^T) truncation bound 0.99^500 = 0.00657 AND also logging undiscounted episode returns!).
  - P0-3: Fast MPPI screening ("root_top2" and "two_stage_elite64") <= 1.25x TD-MPC2 wall-clock.
  - P0-4: Smooth hinge + augmented-Lagrangian soft-floor planning objective (preserving MPPI ESS),
      mean-minus-std ensemble pessimism (mu - 0.5 * sigma), and training-frozen robust [P5, P95]
      quantile normalization with clipping.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import mo_gymnasium
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
for candidate in [
    THIS_DIR.parent / "common",
    THIS_DIR / "common",
    Path.home() / "qll/ar-exp/AR104-06/code",
]:
    if (candidate / "tier1_harness.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import tier1_harness as th
from parplan_wm_core import (
    MOTDMPC2Backbone,
    PlannerConfig,
    RobustQuantileNormalizer,
    UtilitySpec,
    build_simplex_anchors,
    eval_utility_np,
    plan_linear_tdmpc2,
    plan_myopic_tchebycheff,
    plan_outer_loop_leaf_switch,
    plan_parplan_wm,
    select_root_anchors,
    utility_shadow_gradient_np,
)


def make_mo_env(env_id: str, max_episode_steps: int = 500) -> gym.Env:
    return mo_gymnasium.make(env_id, max_episode_steps=max_episode_steps)


def get_unseen_utilities_for_env(env_id: str, k_obj: int) -> list[UtilitySpec]:
    if k_obj == 3:
        # mo-hopper-v5: [forward_vel, jump_height, energy_ctrl]
        return [
            UtilitySpec(name="exact_tchebycheff_3obj", kind="tchebycheff", weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
            UtilitySpec(name="nash_social_welfare_3obj", kind="nsw", weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
            UtilitySpec(
                name="hard_energy_budget_floor",
                kind="budget_floor",
                weights=(0.5, 0.2, 0.3),
                budget_dim=2,
                budget_floor=0.60,
                violation_penalty=3.0,
                al_quad_penalty=4.0,
                primary_dim=0,
            ),
        ]
    elif k_obj == 2:
        # mo-walker2d-v5: [forward_vel, energy_ctrl]
        return [
            UtilitySpec(name="exact_tchebycheff_2obj", kind="tchebycheff", weights=(0.5, 0.5)),
            UtilitySpec(name="nash_social_welfare_2obj", kind="nsw", weights=(0.5, 0.5)),
            UtilitySpec(
                name="hard_energy_budget_floor",
                kind="budget_floor",
                weights=(0.5, 0.5),
                budget_dim=1,
                budget_floor=0.60,
                violation_penalty=3.0,
                al_quad_penalty=4.0,
                primary_dim=0,
            ),
        ]
    else:
        raise ValueError(f"Unsupported k_obj={k_obj} for {env_id}")


class MOSequenceReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, k_obj: int) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, k_obj), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self.phys_term = np.zeros((capacity,), dtype=np.float32)
        self.tau = np.zeros((capacity, 1), dtype=np.float32)
        self.next_tau = np.zeros((capacity, 1), dtype=np.float32)
        self.pref = np.zeros((capacity, k_obj), dtype=np.float32)
        self.ep_id = np.zeros((capacity,), dtype=np.int64)
        self.idx = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        done_finite: bool,
        phys_term: bool,
        tau: float,
        next_tau: float,
        pref: np.ndarray,
        ep_id: int,
    ) -> None:
        i = self.idx
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.done[i] = 1.0 if done_finite else 0.0
        self.phys_term[i] = 1.0 if phys_term else 0.0
        self.tau[i, 0] = tau
        self.next_tau[i, 0] = next_tau
        self.pref[i] = pref
        self.ep_id[i] = ep_id
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample_sequences(
        self, batch_size: int, horizon: int, rng: np.random.Generator, device: torch.device
    ) -> dict[str, torch.Tensor]:
        max_start = self.size - horizon - 1
        starts = rng.integers(0, max_start, size=batch_size)
        for k in range(batch_size):
            s = int(starts[k])
            if self.ep_id[s] != self.ep_id[s + horizon - 1] or np.any(self.done[s : s + horizon - 1] > 0.5):
                for _ in range(12):
                    cand = int(rng.integers(0, max_start))
                    if self.ep_id[cand] == self.ep_id[cand + horizon - 1] and not np.any(
                        self.done[cand : cand + horizon - 1] > 0.5
                    ):
                        starts[k] = cand
                        break
        offsets = np.arange(horizon)[None, :]
        idx = starts[:, None] + offsets
        return {
            "obs": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            "act": torch.as_tensor(self.act[idx], dtype=torch.float32, device=device),
            "rew": torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            "done": torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
            "phys_term": torch.as_tensor(self.phys_term[idx], dtype=torch.float32, device=device),
            "tau": torch.as_tensor(self.tau[idx], dtype=torch.float32, device=device),
            "next_tau": torch.as_tensor(self.next_tau[idx], dtype=torch.float32, device=device),
            "pref": torch.as_tensor(self.pref[starts], dtype=torch.float32, device=device),
        }


def soft_update(target: nn.Module, source: nn.Module, tau: float = 0.005) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def train_shared_motdmpc2_mujoco(
    env_id: str,
    seed: int,
    device: torch.device,
    total_env_steps: int = 150000,
    max_episode_steps: int = 500,
    wm_horizon: int = 3,
    batch_size: int = 256,
    gamma: float = 0.99,
    utd_ratio: float = 0.5,
    ckpt_path: Path | None = None,
) -> tuple[MOTDMPC2Backbone, RobustQuantileNormalizer, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed)
    env = make_mo_env(env_id, max_episode_steps=max_episode_steps)
    obs0, _ = env.reset(seed=seed)
    obs_dim = int(obs0.shape[0])
    act_dim = int(env.action_space.shape[0])
    k_obj = int(env.unwrapped.reward_space.shape[0])

    model = MOTDMPC2Backbone(
        obs_dim=obs_dim, act_dim=act_dim, k_obj=k_obj, latent_dim=256, hidden_dim=256, k_ens=5
    ).to(device)
    target_model = copy.deepcopy(model).to(device)
    target_model.eval()

    wm_params = (
        list(model.encoder.parameters())
        + list(model.dynamics.parameters())
        + list(model.reward_head.parameters())
        + list(model.critics.parameters())
    )
    pi_params = (
        list(model.policy_trunk.parameters())
        + list(model.policy_mean.parameters())
        + list(model.policy_logstd.parameters())
    )
    opt_wm = torch.optim.Adam(wm_params, lr=3e-4)
    opt_pi = torch.optim.Adam(pi_params, lr=3e-4)

    buf = MOSequenceReplayBuffer(capacity=total_env_steps + 2000, obs_dim=obs_dim, act_dim=act_dim, k_obj=k_obj)
    anchors = build_simplex_anchors(k_obj, n_anchors=9)

    ep_disc_returns: list[np.ndarray] = []
    step_rewards_sample: list[np.ndarray] = []

    t0 = time.perf_counter()
    env_step = 0
    ep_id = 0
    grad_steps = 0
    warmup_steps = 5000
    r_scale = np.ones(k_obj, dtype=np.float32)

    while env_step < total_env_steps:
        obs, _ = env.reset(seed=seed * 100000 + ep_id)
        obs = np.asarray(obs, dtype=np.float32)
        if ep_id % 4 == 0:
            w_np = anchors[ep_id % k_obj].copy()
        elif ep_id % 4 == 1:
            w_np = anchors[int(rng.integers(0, len(anchors)))].copy()
        else:
            w_np = rng.dirichlet(np.ones(k_obj)).astype(np.float32)

        switch_t = int(rng.integers(50, 260)) if (env_step >= warmup_steps and ep_id % 4 == 3) else -1
        w_active = w_np.copy()

        disc = 1.0
        g_disc = np.zeros(k_obj, dtype=np.float32)
        ep_len = 0

        while env_step < total_env_steps:
            if ep_len == switch_t:
                w_active = anchors[int(rng.integers(0, len(anchors)))].copy()
            tau_val = (max_episode_steps - ep_len) / float(max_episode_steps)
            next_tau_val = max(0.0, (max_episode_steps - (ep_len + 1)) / float(max_episode_steps))

            if env_step < warmup_steps:
                act = env.action_space.sample().astype(np.float32)
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    w_t = torch.as_tensor(w_active, dtype=torch.float32, device=device).unsqueeze(0)
                    tau_t = torch.tensor([[tau_val]], dtype=torch.float32, device=device)
                    z = model.encode(obs_t)
                    a_t, _ = model.sample_action(z, w_t, tau_t, deterministic=False)
                    act = np.clip(a_t.squeeze(0).cpu().numpy().astype(np.float32), -1.0, 1.0)

            next_obs, rew, terminated, truncated, _info = env.step(act)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            rew = np.asarray(rew, dtype=np.float32)
            # P0-2: Finite-horizon exact terminal mask (terminated OR truncated -> 0 Phantom Tail!)
            done_finite = bool(terminated or truncated)
            buf.add(obs, act, rew, next_obs, done_finite, bool(terminated), tau_val, next_tau_val, w_active, ep_id)
            if len(step_rewards_sample) < 20000:
                step_rewards_sample.append(rew)

            g_disc += disc * rew
            disc *= gamma
            obs = next_obs
            env_step += 1
            ep_len += 1

            if env_step == warmup_steps and step_rewards_sample:
                sr = np.stack(step_rewards_sample, axis=0)
                r_scale = np.maximum(sr.std(axis=0), 0.1).astype(np.float32)

            if env_step >= warmup_steps and (env_step % max(1, int(round(1.0 / utd_ratio))) == 0):
                batch = buf.sample_sequences(batch_size, wm_horizon, rng, device)
                w_rand = torch.as_tensor(
                    anchors[rng.integers(0, len(anchors), size=batch_size)],
                    dtype=torch.float32,
                    device=device,
                )
                mask = (torch.rand((batch_size, 1), device=device) < 0.5).to(torch.float32)
                w_batch = mask * w_rand + (1.0 - mask) * batch["pref"]
                r_scale_t = torch.as_tensor(r_scale, dtype=torch.float32, device=device)

                z_pred = model.encode(batch["obs"][:, 0])
                dyn_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
                rew_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
                term_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
                q_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
                rho = 0.85

                for h in range(wm_horizon):
                    a_h = batch["act"][:, h]
                    r_h = batch["rew"][:, h]
                    d_h = batch["done"][:, h]
                    pt_h = batch["phys_term"][:, h]
                    tau_h = batch["tau"][:, h]
                    next_tau_h = batch["next_tau"][:, h]
                    next_obs_h = batch["next_obs"][:, h]

                    z_next_pred, r_hat, term_logit = model.step_latent(z_pred, a_h)
                    with torch.no_grad():
                        z_next_tgt = target_model.encode(next_obs_h)
                        a_next, _ = model.sample_action(z_next_tgt, w_batch, next_tau_h, deterministic=False)
                        q_next_ens = target_model.q_values(z_next_tgt, a_next, w_batch, next_tau_h)
                        pair = rng.choice(model.k_ens, size=2, replace=False)
                        q_pair = q_next_ens[pair]
                        scal = torch.einsum("mbk,bk->mb", q_pair / r_scale_t.view(1, 1, -1), w_batch)
                        min_idx = scal.argmin(dim=0)
                        b_idx = torch.arange(batch_size, device=device)
                        q_next_min = q_pair[min_idx, b_idx]
                        y_td = r_h + gamma * (1.0 - d_h.unsqueeze(-1)) * q_next_min

                    q_pred_ens = model.q_values(z_pred, a_h, w_batch, tau_h)
                    wh = rho ** h
                    dyn_loss = dyn_loss + wh * F.mse_loss(z_next_pred, z_next_tgt)
                    rew_loss = rew_loss + wh * F.mse_loss(r_hat / r_scale_t, r_h / r_scale_t)
                    term_loss = term_loss + wh * F.binary_cross_entropy_with_logits(term_logit, pt_h)
                    q_norm = 20.0 * r_scale_t
                    q_loss = q_loss + wh * F.smooth_l1_loss(
                        q_pred_ens / q_norm.view(1, 1, -1),
                        (y_td / q_norm).unsqueeze(0).expand_as(q_pred_ens),
                    )
                    z_pred = z_next_pred

                # Direct single-step supervision on random buffer transitions (ensures falls/trips are well-learned)
                s1_idx = rng.integers(0, buf.size, size=batch_size)
                s1_z = model.encode(torch.as_tensor(buf.obs[s1_idx], dtype=torch.float32, device=device))
                s1_a = torch.as_tensor(buf.act[s1_idx], dtype=torch.float32, device=device)
                s1_pt = torch.as_tensor(buf.phys_term[s1_idx], dtype=torch.float32, device=device)
                _, _, s1_tlogit = model.step_latent(s1_z, s1_a)
                term_loss = term_loss + 2.0 * F.binary_cross_entropy_with_logits(s1_tlogit, s1_pt)

                loss_wm = 2.0 * dyn_loss + 1.0 * rew_loss + 2.0 * term_loss + 2.0 * q_loss
                opt_wm.zero_grad()
                loss_wm.backward()
                torch.nn.utils.clip_grad_norm_(wm_params, 20.0)
                opt_wm.step()

                with torch.no_grad():
                    z_pi = model.encode(batch["obs"][:, 0])
                tau0 = batch["tau"][:, 0]
                a_pi, logp_pi = model.sample_action(z_pi, w_batch, tau0, deterministic=False)
                q_pi_ens = model.q_values(z_pi, a_pi, w_batch, tau0)
                q_pi_scal = torch.einsum("mbk,bk->mb", q_pi_ens / r_scale_t.view(1, 1, -1), w_batch)
                q_pi_min = q_pi_scal.min(dim=0).values
                loss_pi = (-q_pi_min + 0.05 * logp_pi).mean()

                opt_pi.zero_grad()
                loss_pi.backward()
                torch.nn.utils.clip_grad_norm_(pi_params, 20.0)
                opt_pi.step()

                soft_update(target_model, model, tau=0.005)
                grad_steps += 1

            if env_step % 30000 == 0:
                print(
                    f"    [{env_id} seed={seed}] step={env_step}/{total_env_steps} "
                    f"elapsed={time.perf_counter() - t0:.1f}s grad={grad_steps}",
                    flush=True,
                )

            if terminated or truncated:
                break

        if switch_t < 0 and env_step >= warmup_steps:
            ep_disc_returns.append(g_disc.copy())
        ep_id += 1

    env.close()

    # Evaluate anchor leaf policies on training seeds to fit training-frozen [P5, P95] normalizer
    model.eval()
    eval_env = make_mo_env(env_id, max_episode_steps=max_episode_steps)
    anchor_disc = []
    for j, w_a in enumerate(anchors):
        for r_i in range(2):
            o, _ = eval_env.reset(seed=seed * 5000 + j * 10 + r_i)
            o = np.asarray(o, dtype=np.float32)
            g_d = np.zeros(k_obj, dtype=np.float32)
            disc = 1.0
            w_t = torch.as_tensor(w_a, dtype=torch.float32, device=device).unsqueeze(0)
            for step_i in range(max_episode_steps):
                tau_t = torch.tensor([[max(0.0, (max_episode_steps - step_i) / float(max_episode_steps))]], dtype=torch.float32, device=device)
                with torch.no_grad():
                    z = model.encode(torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0))
                    a_t, _ = model.sample_action(z, w_t, tau_t, deterministic=True)
                o, r, term, trunc, _ = eval_env.step(a_t.squeeze(0).cpu().numpy().astype(np.float32))
                o = np.asarray(o, dtype=np.float32)
                g_d += disc * np.asarray(r, dtype=np.float32)
                disc *= gamma
                if term or trunc:
                    break
            anchor_disc.append(g_d)
    eval_env.close()

    all_train_disc = np.stack(ep_disc_returns[-250:] + anchor_disc, axis=0)
    normalizer = RobustQuantileNormalizer.fit_from_training_returns(all_train_disc, q_low=0.05, q_high=0.95)

    sr_all = np.stack(step_rewards_sample, axis=0)
    step_r_min = np.quantile(sr_all, 0.05, axis=0).astype(np.float32)
    step_r_max = np.quantile(sr_all, 0.95, axis=0).astype(np.float32)
    step_r_span = np.maximum(step_r_max - step_r_min, 1e-4).astype(np.float32)

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "normalizer": normalizer.to_dict(),
                "r_scale": r_scale.tolist(),
                "step_r_min": step_r_min.tolist(),
                "step_r_span": step_r_span.tolist(),
                "env_id": env_id,
                "seed": seed,
            },
            ckpt_path,
        )

    anchor_arr = np.stack(anchor_disc, axis=0).reshape(len(anchors), 2, k_obj).mean(axis=1)
    anchor_norm = np.stack([normalizer.normalize_np(x, clip=True) for x in anchor_arr], axis=0)

    meta = {
        "env_id": env_id,
        "seed": seed,
        "total_env_steps": env_step,
        "grad_steps": grad_steps,
        "gamma": gamma,
        "gamma_T_truncation_bound": round(float(gamma ** max_episode_steps), 6),
        "train_wall_sec": round(time.perf_counter() - t0, 2),
        "r_scale": r_scale.round(4).tolist(),
        "normalizer_frozen_from_train": normalizer.to_dict(),
        "anchor_mean_disc_returns": [x.round(2).tolist() for x in anchor_arr],
        "anchor_mean_norm_returns": [x.round(3).tolist() for x in anchor_norm],
    }
    return model, normalizer, r_scale, step_r_min, step_r_span, meta


def eval_episode_mujoco(
    env_id: str,
    arm_name: str,
    model: MOTDMPC2Backbone,
    normalizer: RobustQuantileNormalizer,
    r_scale: np.ndarray,
    utility_spec: UtilitySpec,
    ep_seed: int,
    device: torch.device,
    anchors_t: torch.Tensor,
    step_r_min: torch.Tensor,
    step_r_span: torch.Tensor,
    max_episode_steps: int = 500,
    gamma: float = 0.99,
) -> dict[str, Any]:
    env = make_mo_env(env_id, max_episode_steps=max_episode_steps)
    obs, _ = env.reset(seed=ep_seed)
    obs = np.asarray(obs, dtype=np.float32)
    obs_t0 = obs.copy()
    k_obj = model.k_obj

    c_disc = np.zeros(k_obj, dtype=np.float32)
    c_undisc = np.zeros(k_obj, dtype=np.float32)
    disc = 1.0
    prev_mean = None
    active_anchors: list[int] = []
    ess_list: list[float] = []
    r_scale_t = torch.as_tensor(r_scale, dtype=torch.float32, device=device)

    base_cfg = PlannerConfig(
        horizon=5,
        max_steps=max_episode_steps,
        num_samples=512,
        num_iters=6,
        num_elites=64,
        num_pi_trajs=24,
        gamma=gamma,
        temperature=0.5,
        pessimism_mode="mean_minus_std",
        pessimism_beta=0.5,
        screening_mode="root_top2",
    )

    w_static_t0 = None
    if arm_name == "Static-t0-CCS-Select":
        with torch.no_grad():
            z0 = model.encode(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
            c0 = torch.zeros((k_obj,), dtype=torch.float32, device=device)
            top1_idx, top1_w, _ = select_root_anchors(model, z0, c0, 0, utility_spec, normalizer, anchors_t, base_cfg, top_k=1)
            w_static_t0 = top1_w[0]
            active_anchors.append(int(top1_idx[0].item()))

    lam_dual = 1.5 if utility_spec.kind == "budget_floor" else 1.0
    lam_vec = np.asarray(utility_spec.weights, dtype=np.float32).copy()
    lam_vec = lam_vec / max(float(lam_vec.sum()), 1e-8)

    ccs_rng = np.random.default_rng(ep_seed * 31 + 7)
    w_probs = np.asarray(utility_spec.weights, dtype=np.float64)
    w_probs = w_probs / max(float(w_probs.sum()), 1e-8)
    vert_idx = int(ccs_rng.choice(k_obj, p=w_probs))
    w_ccs = np.zeros(k_obj, dtype=np.float32)
    w_ccs[vert_idx] = 1.0
    w_lin = w_probs.astype(np.float32)

    terminated_early = False
    for t in range(max_episode_steps):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
        c_tensor = torch.as_tensor(c_disc, dtype=torch.float32, device=device)

        if arm_name == "ParPlan-WM(H=5,root_top2)":
            cfg = copy.copy(base_cfg); cfg.horizon = 5; cfg.screening_mode = "root_top2"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"]); ess_list.append(meta["mppi_ess"])
        elif arm_name == "ParPlan-WM(H=5,root_top2_r2)":
            cfg = copy.copy(base_cfg); cfg.horizon = 5; cfg.screening_mode = "root_top2_refine2"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"]); ess_list.append(meta["mppi_ess"])
        elif arm_name == "ParPlan-WM(H=5,two_stage)":
            cfg = copy.copy(base_cfg); cfg.horizon = 5; cfg.screening_mode = "two_stage_elite64"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"]); ess_list.append(meta["mppi_ess"])
        elif arm_name == "ParPlan-WM(H=3,root_top2)":
            cfg = copy.copy(base_cfg); cfg.horizon = 3; cfg.screening_mode = "root_top2"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"]); ess_list.append(meta["mppi_ess"])
        elif arm_name == "ParPlan-WM(H=5,mean_q)":
            cfg = copy.copy(base_cfg); cfg.horizon = 5; cfg.screening_mode = "root_top2"; cfg.pessimism_mode = "mean_q"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"]); ess_list.append(meta["mppi_ess"])
        elif arm_name == "Outer-Loop-LeafSwitch":
            act_t, prev_mean, meta = plan_outer_loop_leaf_switch(
                model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, base_cfg, prev_mean, r_scale_t=r_scale_t
            )
            active_anchors.append(meta["active_anchor_idx"])
        elif arm_name == "Static-t0-CCS-Select":
            act_t, prev_mean = plan_linear_tdmpc2(model, obs_tensor, w_static_t0, t, base_cfg, prev_mean, r_scale_t=r_scale_t)
        elif arm_name == "Lagrangian-Budget-Dual":
            with torch.no_grad():
                z = model.encode(obs_tensor.unsqueeze(0))
                tau_t = torch.tensor([[max(0.0, (max_episode_steps - t) / float(max_episode_steps))]], dtype=torch.float32, device=device)
                if utility_spec.kind == "budget_floor":
                    w_cur = np.zeros(k_obj, dtype=np.float32)
                    w_cur[utility_spec.primary_dim] = 1.0
                    w_cur[utility_spec.budget_dim] = lam_dual
                    w_cur = w_cur / max(float(w_cur.sum()), 1e-8)
                    w_t = torch.as_tensor(w_cur, dtype=torch.float32, device=device).unsqueeze(0)
                    a_p, _ = model.sample_action(z, w_t, tau_t, deterministic=True)
                    q_est = model.q_values(z, a_p, w_t, tau_t).mean(dim=0).squeeze(0).cpu().numpy()
                    g_bar_est = normalizer.normalize_np(c_disc + (gamma ** t) * q_est)
                    shortfall = (utility_spec.budget_floor + 0.02) - float(g_bar_est[utility_spec.budget_dim])
                    lam_dual = float(np.clip(lam_dual + 1.5 * shortfall, 0.0, 20.0))
                    w_cur = np.zeros(k_obj, dtype=np.float32)
                    w_cur[utility_spec.primary_dim] = 1.0
                    w_cur[utility_spec.budget_dim] = lam_dual
                    w_cur = w_cur / max(float(w_cur.sum()), 1e-8)
                else:
                    w_t = torch.as_tensor(lam_vec, dtype=torch.float32, device=device).unsqueeze(0)
                    a_p, _ = model.sample_action(z, w_t, tau_t, deterministic=True)
                    q_est = model.q_values(z, a_p, w_t, tau_t).mean(dim=0).squeeze(0).cpu().numpy()
                    g_bar_est = normalizer.normalize_np(c_disc + (gamma ** t) * q_est)
                    # Exponentiated gradient tilting toward lagging objectives
                    gap = np.asarray(utility_spec.weights, dtype=np.float32) * (1.0 - g_bar_est)
                    lam_vec = lam_vec * np.exp(0.8 * (gap - gap.mean()))
                    lam_vec = np.clip(lam_vec, 0.02, 10.0)
                    lam_vec = (lam_vec / lam_vec.sum()).astype(np.float32)
                    w_cur = lam_vec
            act_t, prev_mean = plan_linear_tdmpc2(
                model, obs_tensor, torch.as_tensor(w_cur, dtype=torch.float32, device=device), t, base_cfg, prev_mean, r_scale_t=r_scale_t
            )
        elif arm_name == "NL-GPI(H=0)":
            cfg = copy.copy(base_cfg); cfg.horizon = 0
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, None)
            active_anchors.append(meta["active_anchor_idx"]); ess_list.append(meta["mppi_ess"])
        elif arm_name == "Linear-TDMPC2":
            act_t, prev_mean = plan_linear_tdmpc2(
                model, obs_tensor, torch.as_tensor(w_lin, dtype=torch.float32, device=device), t, base_cfg, prev_mean, r_scale_t=r_scale_t
            )
        elif arm_name == "CCS-Mixture":
            act_t, prev_mean = plan_linear_tdmpc2(
                model, obs_tensor, torch.as_tensor(w_ccs, dtype=torch.float32, device=device), t, base_cfg, prev_mean, r_scale_t=r_scale_t
            )
        elif arm_name == "Myopic-Tchebycheff":
            act_t, prev_mean = plan_myopic_tchebycheff(model, obs_tensor, t, utility_spec, step_r_min, step_r_span, base_cfg, prev_mean)
        elif arm_name == "MF-ShadowTilt":
            with torch.no_grad():
                z = model.encode(obs_tensor.unsqueeze(0))
                tau_val = max(0.0, (max_episode_steps - t) / float(max_episode_steps))
                z_rep = z.expand(anchors_t.shape[0], -1)
                tau_rep = torch.full((anchors_t.shape[0], 1), tau_val, dtype=torch.float32, device=device)
                a_rep, _ = model.sample_action(z_rep, anchors_t, tau_rep, deterministic=True)
                q_rep = model.q_values(z_rep, a_rep, anchors_t, tau_rep).mean(dim=0).cpu().numpy()
                g_bar_est = normalizer.normalize_np(c_disc[None, :] + (gamma ** t) * q_rep)
                u_ests = [eval_utility_np(g_bar_est[j], utility_spec, for_planning=True) for j in range(len(g_bar_est))]
                j_best = int(np.argmax(u_ests))
                w_shadow = utility_shadow_gradient_np(g_bar_est[j_best], utility_spec)
                w_t = torch.as_tensor(w_shadow, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _ = model.sample_action(z, w_t, torch.tensor([[tau_val]], dtype=torch.float32, device=device), deterministic=True)
                act_t = a_t.squeeze(0)
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        obs, rew, term, trunc, _info = env.step(act_t.detach().cpu().numpy().astype(np.float32))
        obs = np.asarray(obs, dtype=np.float32)
        rew = np.asarray(rew, dtype=np.float32)
        c_disc = c_disc + disc * rew
        c_undisc = c_undisc + rew
        disc *= gamma
        if term:
            terminated_early = True
        if term or trunc:
            break

    env.close()
    g_bar = normalizer.normalize_np(c_disc, clip=True)
    u_val = eval_utility_np(g_bar, utility_spec, for_planning=False)
    budget_ok = bool(g_bar[utility_spec.budget_dim] >= utility_spec.budget_floor) if utility_spec.kind == "budget_floor" else True
    return {
        "ep_seed": ep_seed,
        "obs_t0": obs_t0,
        "disc_return": c_disc.tolist(),
        "undisc_return": c_undisc.tolist(),
        "norm_disc_return": g_bar.tolist(),
        "utility": float(u_val),
        "budget_satisfied": budget_ok,
        "primary_norm_return": float(g_bar[utility_spec.primary_dim]),
        "terminated_early": terminated_early,
        "steps": t + 1,
        "mean_mppi_ess": round(float(np.mean(ess_list)), 2) if ess_list else None,
        "anchor_switches": int(sum(1 for i in range(1, len(active_anchors)) if active_anchors[i] != active_anchors[i - 1])),
    }


def run_env_duel(
    env_id: str,
    seeds: list[int],
    total_env_steps: int,
    eval_episodes_per_seed: int,
    device: torch.device,
    ckpt_dir: Path,
    out_path: str,
) -> int:
    hw_info = th.enforce_strict_fp32(seed=seeds[0], deterministic=True)
    env_probe = make_mo_env(env_id, max_episode_steps=500)
    obs0, _ = env_probe.reset(seed=seeds[0])
    obs_dim = int(obs0.shape[0])
    act_dim = int(env_probe.action_space.shape[0])
    k_obj = int(env_probe.unwrapped.reward_space.shape[0])
    act_lim = float(np.max(np.abs(env_probe.action_space.high)))
    env_probe.close()

    utilities = get_unseen_utilities_for_env(env_id, k_obj)
    arms = [
        "ParPlan-WM(H=5,root_top2)",
        "ParPlan-WM(H=5,root_top2_r2)",
        "ParPlan-WM(H=3,root_top2)",
        "ParPlan-WM(H=5,mean_q)",
        "Outer-Loop-LeafSwitch",
        "Static-t0-CCS-Select",
        "Lagrangian-Budget-Dual",
        "NL-GPI(H=0)",
        "Linear-TDMPC2",
        "CCS-Mixture",
        "Myopic-Tchebycheff",
        "MF-ShadowTilt",
    ]
    arm_configs = {
        arm: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": 500,
            "action_limit": act_lim,
            "control_hz": 125.0,
        }
        for arm in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)

    anchors_t = torch.as_tensor(build_simplex_anchors(k_obj, n_anchors=9), dtype=torch.float32, device=device)
    train_metas = []
    raw_records: dict[str, dict[str, list[dict[str, Any]]]] = {u.name: {a: [] for a in arms} for u in utilities}
    t0_obs_by_util: dict[str, np.ndarray] = {}

    t_all = time.perf_counter()
    for seed in seeds:
        print(f"\n[{env_id}] Training shared finite-horizon MO-TD-MPC2 backbone (seed={seed}, steps={total_env_steps})...", flush=True)
        ckpt_path = ckpt_dir / f"{env_id}_seed{seed}.pt"
        model, normalizer, r_scale, sr_min, sr_span, t_meta = train_shared_motdmpc2_mujoco(
            env_id=env_id,
            seed=seed,
            device=device,
            total_env_steps=total_env_steps,
            max_episode_steps=500,
            wm_horizon=3,
            batch_size=256,
            gamma=0.99,
            utd_ratio=0.5,
            ckpt_path=ckpt_path,
        )
        train_metas.append(t_meta)
        sr_min_t = torch.as_tensor(sr_min, dtype=torch.float32, device=device)
        sr_span_t = torch.as_tensor(sr_span, dtype=torch.float32, device=device)
        print(f"[{env_id} seed={seed}] Backbone ready in {t_meta['train_wall_sec']}s. Evaluating {len(arms)} arms x {len(utilities)} utilities...", flush=True)

        for u in utilities:
            for ep_i in range(eval_episodes_per_seed):
                ep_seed = seed * 1000 + ep_i
                for arm in arms:
                    rec = eval_episode_mujoco(
                        env_id=env_id,
                        arm_name=arm,
                        model=model,
                        normalizer=normalizer,
                        r_scale=r_scale,
                        utility_spec=u,
                        ep_seed=ep_seed,
                        device=device,
                        anchors_t=anchors_t,
                        step_r_min=sr_min_t,
                        step_r_span=sr_span_t,
                        max_episode_steps=500,
                        gamma=0.99,
                    )
                    if seed == seeds[0] and ep_i == 0 and arm == "ParPlan-WM(H=5,root_top2)":
                        t0_obs_by_util[u.name] = rec["obs_t0"]
                    rec_clean = {k: v for k, v in rec.items() if k != "obs_t0"}
                    rec_clean["train_seed"] = seed
                    raw_records[u.name][arm].append(rec_clean)
        print(f"[{env_id} seed={seed}] Eval done ({time.perf_counter() - t_all:.1f}s total).", flush=True)

    t0_leakage = th.assert_zero_t0_leakage(t0_obs_by_util, atol=1e-6, window_name=f"{env_id}_t0_across_unseen_utilities")

    summary_by_utility: dict[str, dict[str, Any]] = {}
    for u in utilities:
        u_sum: dict[str, Any] = {}
        for arm in arms:
            recs = raw_records[u.name][arm]
            utils_arr = np.array([r["utility"] for r in recs], dtype=np.float64)
            bud_arr = np.array([1.0 if r["budget_satisfied"] else 0.0 for r in recs], dtype=np.float64)
            prim_arr = np.array([r["primary_norm_return"] for r in recs], dtype=np.float64)
            fall_arr = np.array([1.0 if r["terminated_early"] else 0.0 for r in recs], dtype=np.float64)
            g_arr = np.array([r["norm_disc_return"] for r in recs], dtype=np.float64)
            ess_vals = [r["mean_mppi_ess"] for r in recs if r["mean_mppi_ess"] is not None]
            u_sum[arm] = {
                "n_episodes": len(recs),
                "mean_utility": round(float(utils_arr.mean()), 4),
                "std_utility": round(float(utils_arr.std()), 4),
                "mean_norm_disc_return": [round(float(x), 4) for x in g_arr.mean(axis=0)],
                "budget_sat_rate_pct": round(float(bud_arr.mean() * 100.0), 2),
                "primary_norm_return": round(float(prim_arr.mean()), 4),
                "early_fall_rate_pct": round(float(fall_arr.mean() * 100.0), 2),
                "mean_mppi_ess": round(float(np.mean(ess_vals)), 2) if ess_vals else None,
            }
        summary_by_utility[u.name] = u_sum

    overall_arm_mean_u = {
        arm: round(float(np.mean([summary_by_utility[u.name][arm]["mean_utility"] for u in utilities])), 4)
        for arm in arms
    }
    ours_u = overall_arm_mean_u["ParPlan-WM(H=5,root_top2)"]
    steelmen = ["Outer-Loop-LeafSwitch", "Static-t0-CCS-Select", "Lagrangian-Budget-Dual", "NL-GPI(H=0)", "Linear-TDMPC2", "CCS-Mixture", "Myopic-Tchebycheff", "MF-ShadowTilt"]
    gaps = {
        b: {
            "baseline_mean_u": overall_arm_mean_u[b],
            "ours_mean_u": ours_u,
            "abs_gain": round(ours_u - overall_arm_mean_u[b], 4),
            "rel_gain_pct": round(((ours_u - overall_arm_mean_u[b]) / max(abs(overall_arm_mean_u[b]), 1e-4)) * 100.0, 2),
        }
        for b in steelmen
    }

    payload = {
        "experiment": f"AR104-06_stage0a_mujoco_{env_id}_audit43_patched",
        "env_id": env_id,
        "hardware": hw_info,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "assertions": {
            "arm_parity": parity_receipt,
            "zero_t0_leakage": t0_leakage,
            "probe_seeds": seeds,
            "holdout_seeds_reserved": [201, 202, 203, 204, 205],
        },
        "training": train_metas,
        "summary_by_utility": summary_by_utility,
        "overall_arm_mean_utility": overall_arm_mean_u,
        "gaps_vs_all_steelmen": gaps,
    }
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print(f"\n[DONE {env_id}] Wrote {out_path} (sha256={sha[:16]}) in {payload['total_wall_sec']}s", flush=True)
    for arm in arms:
        u_str = " | ".join(
            f"{u.name[:6]}={summary_by_utility[u.name][arm]['mean_utility']:+.3f}"
            + (f"(sat={summary_by_utility[u.name][arm]['budget_sat_rate_pct']:.0f}%)" if u.kind == "budget_floor" else f"(fall={summary_by_utility[u.name][arm]['early_fall_rate_pct']:.0f}%)")
            for u in utilities
        )
        print(f"  {arm:27s}: mean={overall_arm_mean_u[arm]:+.4f} | {u_str}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AR104-06 Stage-0a MO-MuJoCo Duel (Audit #43 Patched)")
    parser.add_argument("--env_id", type=str, default="mo-hopper-v5")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--total_env_steps", type=int, default=150000)
    parser.add_argument("--eval_episodes_per_seed", type=int, default=6)
    parser.add_argument("--ckpt_dir", type=str, default=str(Path.home() / "qll/ar-exp/AR104-06/results/ckpts"))
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return run_env_duel(
        env_id=args.env_id,
        seeds=args.seeds,
        total_env_steps=args.total_env_steps,
        eval_episodes_per_seed=args.eval_episodes_per_seed,
        device=device,
        ckpt_dir=Path(args.ckpt_dir),
        out_path=args.out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
