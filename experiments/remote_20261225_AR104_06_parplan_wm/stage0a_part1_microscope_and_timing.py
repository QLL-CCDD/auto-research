#!/usr/bin/env python3
"""
AR104-06 (ParPlan-WM) Stage-0a Part 1 (Post-External-Audit #43 Patched):
1. Same-GPU Real MPPI Wall-Clock Benchmark (P0-3):
   - Compares ParPlan-WM("full" |W|=9), ParPlan-WM("root_top2"), ParPlan-WM("two_stage_elite64"),
     Outer-Loop-LeafSwitch, and NL-GPI(H=0) vs architecture-matched Single-Obj TD-MPC2
     in strict torch.float32 (allow_tf32=False) on mo-hopper-v5, mo-walker2d-v5, metaworld-push-v3.
2. Analytical 2-Phase Non-Convex Inertial Control Microscope (P0-1, P0-2, P0-4):
   - Exact finite-horizon undiscounted gamma=1.0, T=40, critic Q(z,a,w,tau_t) with tau_t=(T-t)/T
     and zero terminal bootstrap at t=T (ZERO Phantom Tail, ZERO c_t state augmentation).
   - Trains ONE shared MO-TD-MPC2 backbone per seed on linear preferences only.
   - Evaluates zero-shot unseen nonlinear single-episode utilities (Exact Tchebycheff mu=0,
     Nash Social Welfare, Hard Episode Budget Floor b_2=0.40) against ALL P0-1 steelmen:
       * ParPlan-WM(H=5,root_top2)
       * ParPlan-WM(H=5,two_stage)
       * ParPlan-WM(H=3,root_top2)
       * ParPlan-WM(H=5,mean_q)
       * Outer-Loop-LeafSwitch  [P0-1 Steelman #3, 1.0x]
       * Static-t0-CCS-Select   [P0-1 Steelman #1, 1.0x]
       * Lagrangian-Budget-Dual [P0-1 Steelman #2, 1.0x]
       * NL-GPI(H=0)            [Planning-Free World-Model-Ablated Killer]
       * Linear-TDMPC2
       * CCS-Mixture
       * Myopic-Tchebycheff
       * MF-ShadowTilt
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
    SingleObjTDMPC2Reference,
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


# ---------------------------------------------------------------------------
# 1. Analytical 2-Phase Non-Convex Inertial Control Environment (T=40, gamma=1.0)
# ---------------------------------------------------------------------------
class TwoPhaseConcaveEnv:
    """
    Deterministic 2-phase inertial continuous control system:
      - Mode A at p = -1 (Obj 1), Mode B at p = +1 (Obj 2), deep concave valley at p = 0
      - Velocity inertia v_{t+1} = clip(0.85 v_t + 0.35 a_t), p_{t+1} = clip(p_t + 0.28 v_{t+1})
      - Physical stability load e_t: abrupt unbraked reversals or high-speed valley transit
        causes stability trip (early episode termination), analogous to Hopper/Walker falls.
    100% shared across all arms; zero utility or accrued-return info in observation.
    """

    obs_dim: int = 4  # [p, v, e, t_norm]
    act_dim: int = 1
    k_obj: int = 2
    max_steps: int = 40
    action_limit: float = 1.0
    control_hz: float = 5.0
    gamma: float = 1.0  # Exact finite-horizon undiscounted (P0-2)

    def __init__(self, seed: int = 101) -> None:
        self.rng = np.random.default_rng(seed)
        self.p = 0.0
        self.v = 0.0
        self.e = 0.0
        self.t = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.p = float(self.rng.uniform(-0.15, 0.15))
        self.v = float(self.rng.uniform(-0.10, 0.10))
        self.e = 0.0
        self.t = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array([self.p, self.v, self.e, self.t / float(self.max_steps)], dtype=np.float32)

    def step(self, action: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        a = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
        v_prev = self.v
        p_prev = self.p

        v_next = float(np.clip(0.85 * v_prev + 0.35 * a, -1.0, 1.0))
        p_next = float(np.clip(p_prev + 0.28 * v_next, -1.2, 1.2))

        in_valley = 1.0 if abs(p_prev) < 0.45 else 0.0
        speed_excess = max(0.0, abs(v_prev) - 0.48)
        sharp_reversal = max(0.0, (-v_prev * a) - 0.20)
        e_next = float(np.clip(
            0.78 * self.e + 0.22 * (a * a) + 0.85 * in_valley * speed_excess + 0.70 * sharp_reversal,
            0.0,
            1.5,
        ))

        tripped = e_next > 1.0
        r1 = math.exp(-4.5 * (p_next + 1.0) ** 2) - 0.03 * (a * a)
        r2 = math.exp(-4.5 * (p_next - 1.0) ** 2) - 0.03 * (a * a)
        if tripped:
            r1 = -0.25
            r2 = -0.25

        self.p = p_next
        self.v = v_next
        self.e = e_next
        self.t += 1
        done = tripped or (self.t >= self.max_steps)
        return self._obs(), np.array([r1, r2], dtype=np.float32), done, {"tripped": tripped}


# ---------------------------------------------------------------------------
# 2. Finite-Horizon Sequence Replay Buffer & Trainer (P0-2: tau_t + Zero Phantom Tail)
# ---------------------------------------------------------------------------
class SequenceReplayBuffer:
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
                for _ in range(10):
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


def soft_update(target: nn.Module, source: nn.Module, tau: float = 0.01) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def train_shared_motdmpc2_microscope(
    seed: int,
    device: torch.device,
    total_episodes: int = 320,
    wm_horizon: int = 5,
    batch_size: int = 128,
) -> tuple[MOTDMPC2Backbone, RobustQuantileNormalizer, dict[str, Any]]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed)
    env = TwoPhaseConcaveEnv(seed=seed)

    model = MOTDMPC2Backbone(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        k_obj=env.k_obj,
        latent_dim=128,
        hidden_dim=128,
        k_ens=5,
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

    buf = SequenceReplayBuffer(capacity=50000, obs_dim=env.obs_dim, act_dim=env.act_dim, k_obj=env.k_obj)
    anchors = build_simplex_anchors(env.k_obj, n_anchors=9)
    ep_returns_log: list[np.ndarray] = []

    t0 = time.perf_counter()
    total_steps = 0
    last_dyn = 0.0
    last_rew = 0.0
    last_q = 0.0

    for ep in range(total_episodes):
        obs = env.reset(seed=seed * 10000 + ep)
        if ep % 3 == 0:
            w_np = np.array([1.0, 0.0], dtype=np.float32)
        elif ep % 3 == 1:
            w_np = np.array([0.0, 1.0], dtype=np.float32)
        else:
            w_np = rng.dirichlet(np.ones(env.k_obj)).astype(np.float32)

        switch_step = int(rng.integers(10, 28)) if (ep >= 40 and ep % 4 == 0) else -1
        w_active = w_np.copy()

        g_ep = np.zeros(env.k_obj, dtype=np.float32)
        for step in range(env.max_steps):
            if step == switch_step:
                w_active = (1.0 - w_active).astype(np.float32)
            tau_val = (env.max_steps - step) / float(env.max_steps)
            next_tau_val = max(0.0, (env.max_steps - (step + 1)) / float(env.max_steps))

            if ep < 40:
                act = np.array([float(rng.uniform(-0.85, 0.85))], dtype=np.float32)
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    w_t = torch.as_tensor(w_active, dtype=torch.float32, device=device).unsqueeze(0)
                    tau_t = torch.tensor([[tau_val]], dtype=torch.float32, device=device)
                    z = model.encode(obs_t)
                    a_t, _ = model.sample_action(z, w_t, tau_t, deterministic=False)
                    act = a_t.squeeze(0).cpu().numpy().astype(np.float32)
                    if rng.random() < 0.12:
                        act = np.clip(act + rng.normal(0.0, 0.25, size=act.shape), -1.0, 1.0).astype(np.float32)

            next_obs, rew, done, _info = env.step(act)
            # P0-2: Finite-horizon terminal boundary + physical trip supervision for world-model survival head!
            buf.add(obs, act, rew, next_obs, done, bool(_info.get("tripped", False)), tau_val, next_tau_val, w_active, ep)
            g_ep += rew  # gamma = 1.0 exact undiscounted
            obs = next_obs
            total_steps += 1
            if done:
                break

        if switch_step < 0:
            ep_returns_log.append(g_ep.copy())

        if buf.size >= 600:
            for _ in range(20):
                batch = buf.sample_sequences(batch_size, wm_horizon, rng, device)
                w_rand = torch.as_tensor(
                    anchors[rng.integers(0, len(anchors), size=batch_size)],
                    dtype=torch.float32,
                    device=device,
                )
                mask = (torch.rand((batch_size, 1), device=device) < 0.5).to(torch.float32)
                w_batch = mask * w_rand + (1.0 - mask) * batch["pref"]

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
                        scal = torch.einsum("mbk,bk->mb", q_pair, w_batch)
                        min_idx = scal.argmin(dim=0)
                        b_idx = torch.arange(batch_size, device=device)
                        q_next_min = q_pair[min_idx, b_idx]
                        # Finite-horizon exact Bellman backup (gamma=1.0, 0 bootstrap when done_finite=1)
                        y_td = r_h + env.gamma * (1.0 - d_h.unsqueeze(-1)) * q_next_min

                    q_pred_ens = model.q_values(z_pred, a_h, w_batch, tau_h)
                    wh = rho ** h
                    dyn_loss = dyn_loss + wh * F.mse_loss(z_next_pred, z_next_tgt)
                    rew_loss = rew_loss + wh * F.mse_loss(r_hat, r_h)
                    term_loss = term_loss + wh * F.binary_cross_entropy_with_logits(term_logit, pt_h)
                    q_loss = q_loss + wh * F.smooth_l1_loss(q_pred_ens / 10.0, (y_td / 10.0).unsqueeze(0).expand_as(q_pred_ens))
                    z_pred = z_next_pred

                # Also supervise terminal/trip transitions directly on single-step samples (prevents missing rare trips!)
                s1_idx = rng.integers(0, buf.size, size=batch_size)
                s1_z = model.encode(torch.as_tensor(buf.obs[s1_idx], dtype=torch.float32, device=device))
                s1_a = torch.as_tensor(buf.act[s1_idx], dtype=torch.float32, device=device)
                s1_pt = torch.as_tensor(buf.phys_term[s1_idx], dtype=torch.float32, device=device)
                s1_r = torch.as_tensor(buf.rew[s1_idx], dtype=torch.float32, device=device)
                _, s1_rhat, s1_tlogit = model.step_latent(s1_z, s1_a)
                term_loss = term_loss + 2.0 * F.binary_cross_entropy_with_logits(s1_tlogit, s1_pt)
                rew_loss = rew_loss + F.mse_loss(s1_rhat, s1_r)

                loss_wm = 2.0 * dyn_loss + 2.0 * rew_loss + 2.0 * term_loss + 2.0 * q_loss
                opt_wm.zero_grad()
                loss_wm.backward()
                torch.nn.utils.clip_grad_norm_(wm_params, 10.0)
                opt_wm.step()

                with torch.no_grad():
                    z_pi = model.encode(batch["obs"][:, 0])
                tau0 = batch["tau"][:, 0]
                a_pi, logp_pi = model.sample_action(z_pi, w_batch, tau0, deterministic=False)
                q_pi_ens = model.q_values(z_pi, a_pi, w_batch, tau0)
                q_pi_scal = torch.einsum("mbk,bk->mb", q_pi_ens, w_batch)
                q_pi_min = q_pi_scal.min(dim=0).values
                loss_pi = (-q_pi_min + 0.05 * logp_pi).mean()

                opt_pi.zero_grad()
                loss_pi.backward()
                torch.nn.utils.clip_grad_norm_(pi_params, 10.0)
                opt_pi.step()

                soft_update(target_model, model, tau=0.01)
                last_dyn = float(dyn_loss.item())
                last_rew = float(rew_loss.item())
                last_q = float(q_loss.item())

    # P0-4: Freeze robust [P5, P95] quantile normalizer strictly from training rollouts
    ret_arr = np.stack(ep_returns_log, axis=0) if ep_returns_log else np.array([[0.0, 0.0], [30.0, 30.0]], dtype=np.float32)
    normalizer = RobustQuantileNormalizer.fit_from_training_returns(ret_arr, q_low=0.05, q_high=0.95)

    model.eval()
    val_batch = buf.sample_sequences(256, wm_horizon, rng, device)
    with torch.no_grad():
        z_cur = model.encode(val_batch["obs"][:, 0])
        r_errs = []
        for h in range(wm_horizon):
            z_cur, r_hat, _ = model.step_latent(z_cur, val_batch["act"][:, h])
            r_errs.append(float(F.mse_loss(r_hat, val_batch["rew"][:, h]).item()))

    meta = {
        "seed": seed,
        "total_episodes": total_episodes,
        "total_env_steps": total_steps,
        "train_wall_sec": round(time.perf_counter() - t0, 3),
        "final_dyn_loss": round(last_dyn, 6),
        "final_rew_loss": round(last_rew, 6),
        "final_q_loss": round(last_q, 6),
        "wm_5step_rew_mse_by_h": [round(x, 6) for x in r_errs],
        "normalizer_frozen_from_train": normalizer.to_dict(),
    }
    return model, normalizer, meta


# ---------------------------------------------------------------------------
# 3. Episode Evaluator for ALL Arms Including P0-1 Steelmen
# ---------------------------------------------------------------------------
def run_episode_arm(
    arm_name: str,
    model: MOTDMPC2Backbone,
    normalizer: RobustQuantileNormalizer,
    utility_spec: UtilitySpec,
    ep_seed: int,
    device: torch.device,
    anchors_t: torch.Tensor,
    step_r_min: torch.Tensor,
    step_r_span: torch.Tensor,
) -> dict[str, Any]:
    env = TwoPhaseConcaveEnv(seed=ep_seed)
    obs = env.reset(seed=ep_seed)
    obs_t0 = obs.copy()

    c_t = np.zeros(env.k_obj, dtype=np.float32)
    prev_mean = None
    tripped = False
    active_anchors: list[int] = []
    ess_list: list[float] = []

    base_cfg = PlannerConfig(
        horizon=5,
        max_steps=env.max_steps,
        num_samples=512,
        num_iters=6,
        num_elites=64,
        num_pi_trajs=24,
        gamma=env.gamma,
        temperature=0.5,
        pessimism_mode="mean_minus_std",
        pessimism_beta=0.5,
        screening_mode="root_top2",
    )

    # P0-1 Steelman #1: Static-t0-CCS-Select chooses best w_tilde^* ONCE at t=0
    w_static_t0 = None
    if arm_name == "Static-t0-CCS-Select":
        with torch.no_grad():
            z0 = model.encode(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
            c0 = torch.zeros((env.k_obj,), dtype=torch.float32, device=device)
            top1_idx, top1_w, _ = select_root_anchors(model, z0, c0, 0, utility_spec, normalizer, anchors_t, base_cfg, top_k=1)
            w_static_t0 = top1_w[0]
            active_anchors.append(int(top1_idx[0].item()))

    # P0-1 Steelman #2: Lagrangian Budget-Dual online multiplier lambda_t
    lam_dual = 1.0
    if arm_name == "Lagrangian-Budget-Dual":
        # Start slightly conservative on budget dim so it respects b_2, adapt online via projected shortfall
        lam_dual = 1.5 if utility_spec.kind == "budget_floor" else 1.0

    ccs_rng = np.random.default_rng(ep_seed * 31 + 7)
    w_ccs = np.array([1.0, 0.0], dtype=np.float32) if ccs_rng.random() < utility_spec.weights[0] else np.array([0.0, 1.0], dtype=np.float32)
    w_lin = np.asarray(utility_spec.weights, dtype=np.float32)
    w_lin = w_lin / max(float(w_lin.sum()), 1e-8)

    for t in range(env.max_steps):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
        c_tensor = torch.as_tensor(c_t, dtype=torch.float32, device=device)

        if arm_name == "ParPlan-WM(H=5,root_top2)":
            cfg = copy.copy(base_cfg)
            cfg.horizon = 5
            cfg.screening_mode = "root_top2"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"])
            ess_list.append(meta["mppi_ess"])
        elif arm_name == "ParPlan-WM(H=5,two_stage)":
            cfg = copy.copy(base_cfg)
            cfg.horizon = 5
            cfg.screening_mode = "two_stage_elite64"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"])
            ess_list.append(meta["mppi_ess"])
        elif arm_name == "ParPlan-WM(H=3,root_top2)":
            cfg = copy.copy(base_cfg)
            cfg.horizon = 3
            cfg.screening_mode = "root_top2"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"])
            ess_list.append(meta["mppi_ess"])
        elif arm_name == "ParPlan-WM(H=5,mean_q)":
            cfg = copy.copy(base_cfg)
            cfg.horizon = 5
            cfg.screening_mode = "root_top2"
            cfg.pessimism_mode = "mean_q"
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, prev_mean)
            active_anchors.append(meta["active_anchor_idx"])
            ess_list.append(meta["mppi_ess"])
        elif arm_name == "Outer-Loop-LeafSwitch":
            act_t, prev_mean, meta = plan_outer_loop_leaf_switch(
                model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, base_cfg, prev_mean
            )
            active_anchors.append(meta["active_anchor_idx"])
        elif arm_name == "Static-t0-CCS-Select":
            act_t, prev_mean = plan_linear_tdmpc2(model, obs_tensor, w_static_t0, t, base_cfg, prev_mean)
        elif arm_name == "Lagrangian-Budget-Dual":
            # 3-line primal-dual online weight update using critic projection of remaining return
            with torch.no_grad():
                z = model.encode(obs_tensor.unsqueeze(0))
                tau_t = torch.tensor([[max(0.0, (env.max_steps - t) / float(env.max_steps))]], dtype=torch.float32, device=device)
                if utility_spec.kind == "budget_floor":
                    w_cur = np.zeros(env.k_obj, dtype=np.float32)
                    w_cur[utility_spec.primary_dim] = 1.0
                    w_cur[utility_spec.budget_dim] = lam_dual
                    w_cur = w_cur / max(float(w_cur.sum()), 1e-8)
                    w_t = torch.as_tensor(w_cur, dtype=torch.float32, device=device).unsqueeze(0)
                    a_p, _ = model.sample_action(z, w_t, tau_t, deterministic=True)
                    q_est = model.q_values(z, a_p, w_t, tau_t).mean(dim=0).squeeze(0).cpu().numpy()
                    g_bar_est = normalizer.normalize_np(c_t + q_est)
                    shortfall = (utility_spec.budget_floor + 0.02) - float(g_bar_est[utility_spec.budget_dim])
                    lam_dual = float(np.clip(lam_dual + 3.0 * shortfall, 0.0, 20.0))
                    w_cur = np.zeros(env.k_obj, dtype=np.float32)
                    w_cur[utility_spec.primary_dim] = 1.0
                    w_cur[utility_spec.budget_dim] = lam_dual
                    w_cur = w_cur / max(float(w_cur.sum()), 1e-8)
                else:
                    # Dual weight update balancing normalized objectives toward equalized Tchebycheff/NSW
                    w_cur = np.array([1.0, lam_dual], dtype=np.float32)
                    w_cur = w_cur / max(float(w_cur.sum()), 1e-8)
                    w_t = torch.as_tensor(w_cur, dtype=torch.float32, device=device).unsqueeze(0)
                    a_p, _ = model.sample_action(z, w_t, tau_t, deterministic=True)
                    q_est = model.q_values(z, a_p, w_t, tau_t).mean(dim=0).squeeze(0).cpu().numpy()
                    g_bar_est = normalizer.normalize_np(c_t + q_est)
                    diff = float(g_bar_est[0] - g_bar_est[1])
                    lam_dual = float(np.clip(lam_dual * math.exp(1.5 * diff), 0.05, 20.0))
                    w_cur = np.array([1.0, lam_dual], dtype=np.float32)
                    w_cur = w_cur / max(float(w_cur.sum()), 1e-8)
            act_t, prev_mean = plan_linear_tdmpc2(
                model, obs_tensor, torch.as_tensor(w_cur, dtype=torch.float32, device=device), t, base_cfg, prev_mean
            )
        elif arm_name == "NL-GPI(H=0)":
            cfg = copy.copy(base_cfg)
            cfg.horizon = 0
            act_t, prev_mean, meta = plan_parplan_wm(model, obs_tensor, c_tensor, t, utility_spec, normalizer, anchors_t, cfg, None)
            active_anchors.append(meta["active_anchor_idx"])
            ess_list.append(meta["mppi_ess"])
        elif arm_name == "Linear-TDMPC2":
            act_t, prev_mean = plan_linear_tdmpc2(
                model, obs_tensor, torch.as_tensor(w_lin, dtype=torch.float32, device=device), t, base_cfg, prev_mean
            )
        elif arm_name == "CCS-Mixture":
            act_t, prev_mean = plan_linear_tdmpc2(
                model, obs_tensor, torch.as_tensor(w_ccs, dtype=torch.float32, device=device), t, base_cfg, prev_mean
            )
        elif arm_name == "Myopic-Tchebycheff":
            act_t, prev_mean = plan_myopic_tchebycheff(model, obs_tensor, t, utility_spec, step_r_min, step_r_span, base_cfg, prev_mean)
        elif arm_name == "MF-ShadowTilt":
            with torch.no_grad():
                z = model.encode(obs_tensor.unsqueeze(0))
                tau_val = max(0.0, (env.max_steps - t) / float(env.max_steps))
                z_rep = z.expand(anchors_t.shape[0], -1)
                tau_rep = torch.full((anchors_t.shape[0], 1), tau_val, dtype=torch.float32, device=device)
                a_rep, _ = model.sample_action(z_rep, anchors_t, tau_rep, deterministic=True)
                q_rep = model.q_values(z_rep, a_rep, anchors_t, tau_rep).mean(dim=0).cpu().numpy()
                g_bar_est = normalizer.normalize_np(c_t[None, :] + q_rep)
                u_ests = [eval_utility_np(g_bar_est[j], utility_spec, for_planning=True) for j in range(len(g_bar_est))]
                j_best = int(np.argmax(u_ests))
                w_shadow = utility_shadow_gradient_np(g_bar_est[j_best], utility_spec)
                w_t = torch.as_tensor(w_shadow, dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _ = model.sample_action(z, w_t, torch.tensor([[tau_val]], dtype=torch.float32, device=device), deterministic=True)
                act_t = a_t.squeeze(0)
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        act_np = act_t.detach().cpu().numpy().astype(np.float32)
        obs, rew, done, info = env.step(act_np)
        c_t = c_t + rew  # exact undiscounted gamma=1.0
        if info.get("tripped", False):
            tripped = True
        if done:
            break

    g_bar = normalizer.normalize_np(c_t, clip=True)
    u_val = eval_utility_np(g_bar, utility_spec, for_planning=False)
    budget_ok = bool(g_bar[utility_spec.budget_dim] >= utility_spec.budget_floor) if utility_spec.kind == "budget_floor" else True
    return {
        "ep_seed": ep_seed,
        "obs_t0": obs_t0,
        "raw_return": c_t.tolist(),
        "norm_return": g_bar.tolist(),
        "utility": float(u_val),
        "budget_satisfied": budget_ok,
        "primary_norm_return": float(g_bar[utility_spec.primary_dim]),
        "tripped": tripped,
        "steps": t + 1,
        "mean_mppi_ess": round(float(np.mean(ess_list)), 2) if ess_list else None,
        "anchor_switches": int(sum(1 for i in range(1, len(active_anchors)) if active_anchors[i] != active_anchors[i - 1])),
    }


# ---------------------------------------------------------------------------
# 4. Real GPU Wall-Clock MPPI Benchmark (P0-3: Before vs After Screening Patch!)
# ---------------------------------------------------------------------------
def benchmark_mppi_wall_clock(device: torch.device, seed: int = 101) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    configs = [
        ("mo-hopper-v5", 11, 3, 3, 9),
        ("mo-walker2d-v5", 17, 6, 2, 9),
        ("metaworld-push-v3", 39, 4, 3, 9),
    ]
    results: dict[str, Any] = {}
    warmup_steps = 40
    measure_steps = 160

    for env_name, obs_dim, act_dim, k_obj, n_anchors in configs:
        ref_model = SingleObjTDMPC2Reference(
            obs_dim=obs_dim, act_dim=act_dim, latent_dim=256, hidden_dim=256, k_ens=5
        ).to(device).eval()
        pp_model = MOTDMPC2Backbone(
            obs_dim=obs_dim, act_dim=act_dim, k_obj=k_obj, latent_dim=256, hidden_dim=256, k_ens=5
        ).to(device).eval()

        obs_t = torch.randn((obs_dim,), dtype=torch.float32, device=device)
        c_t = torch.zeros((k_obj,), dtype=torch.float32, device=device)
        anchors_t = torch.as_tensor(build_simplex_anchors(k_obj, n_anchors), dtype=torch.float32, device=device)
        normalizer = RobustQuantileNormalizer(z_p05=np.zeros(k_obj, dtype=np.float32), z_p95=np.ones(k_obj, dtype=np.float32) * 100.0)
        util_spec = UtilitySpec(name="tch", kind="tchebycheff", weights=tuple([1.0 / k_obj] * k_obj))
        base_cfg = PlannerConfig(horizon=5, max_steps=500, num_samples=512, num_iters=6, num_elites=64, num_pi_trajs=24, gamma=0.99)

        def time_fn(fn):
            for i in range(warmup_steps):
                fn(i)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(measure_steps):
                fn(i)
            if device.type == "cuda":
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / measure_steps

        tdmpc2_ms = time_fn(lambda i: ref_model.plan_mppi(obs_t, step_t=i % 400, max_steps=500, horizon=5, num_samples=512, num_iters=6, num_elites=64, num_pi_trajs=24))

        cfg_full = copy.copy(base_cfg); cfg_full.screening_mode = "full"
        full_ms = time_fn(lambda i: plan_parplan_wm(pp_model, obs_t, c_t, i % 400, util_spec, normalizer, anchors_t, cfg_full))

        cfg_top2 = copy.copy(base_cfg); cfg_top2.screening_mode = "root_top2"
        top2_ms = time_fn(lambda i: plan_parplan_wm(pp_model, obs_t, c_t, i % 400, util_spec, normalizer, anchors_t, cfg_top2))

        cfg_2s = copy.copy(base_cfg); cfg_2s.screening_mode = "two_stage_elite64"
        twostage_ms = time_fn(lambda i: plan_parplan_wm(pp_model, obs_t, c_t, i % 400, util_spec, normalizer, anchors_t, cfg_2s))

        outer_ms = time_fn(lambda i: plan_outer_loop_leaf_switch(pp_model, obs_t, c_t, i % 400, util_spec, normalizer, anchors_t, base_cfg))

        cfg_h0 = copy.copy(base_cfg); cfg_h0.horizon = 0
        h0_ms = time_fn(lambda i: plan_parplan_wm(pp_model, obs_t, c_t, i % 400, util_spec, normalizer, anchors_t, cfg_h0))

        results[env_name] = {
            "obs_dim": obs_dim, "act_dim": act_dim, "k_obj": k_obj, "n_anchors": n_anchors,
            "tdmpc2_ms": round(tdmpc2_ms, 4),
            "parplan_full_w9_ms": round(full_ms, 4),
            "parplan_full_w9_ratio": round(full_ms / tdmpc2_ms, 4),
            "parplan_root_top2_ms": round(top2_ms, 4),
            "parplan_root_top2_ratio": round(top2_ms / tdmpc2_ms, 4),
            "parplan_two_stage_ms": round(twostage_ms, 4),
            "parplan_two_stage_ratio": round(twostage_ms / tdmpc2_ms, 4),
            "outer_loop_leaf_switch_ms": round(outer_ms, 4),
            "outer_loop_leaf_switch_ratio": round(outer_ms / tdmpc2_ms, 4),
            "nlgpi_h0_ms": round(h0_ms, 4),
            "nlgpi_h0_ratio": round(h0_ms / tdmpc2_ms, 4),
            "root_top2_passes_1p25x": bool(top2_ms / tdmpc2_ms <= 1.25),
            "root_top2_passes_1p35x": bool(top2_ms / tdmpc2_ms <= 1.35),
            "two_stage_passes_1p25x": bool(twostage_ms / tdmpc2_ms <= 1.25),
            "two_stage_passes_1p35x": bool(twostage_ms / tdmpc2_ms <= 1.35),
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="AR104-06 Stage-0a Part 1 (Audit #43 Patched)")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--episodes_per_seed", type=int, default=8)
    parser.add_argument("--train_episodes", type=int, default=320)
    args = parser.parse_args()

    hw_info = th.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AR104-06 Part 1 v2 (Audit #43 Patched)] Device={device} ({hw_info.get('gpu_name')}), FP32 tf32={hw_info['tf32_matmul']}", flush=True)

    probe_seeds = [101, 102, 103]
    holdout_seeds = [201, 202, 203, 204, 205]
    assert set(probe_seeds).isdisjoint(set(holdout_seeds))

    utilities = [
        UtilitySpec(name="exact_tchebycheff", kind="tchebycheff", weights=(0.5, 0.5)),
        UtilitySpec(name="nash_social_welfare", kind="nsw", weights=(0.5, 0.5)),
        UtilitySpec(name="hard_budget_floor_b040", kind="budget_floor", weights=(0.5, 0.5), budget_dim=1, budget_floor=0.40, violation_penalty=3.0, al_quad_penalty=4.0, primary_dim=0),
    ]
    arms = [
        "ParPlan-WM(H=5,root_top2)",
        "ParPlan-WM(H=5,two_stage)",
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
            "action_dim": TwoPhaseConcaveEnv.act_dim,
            "obs_dim": TwoPhaseConcaveEnv.obs_dim,
            "max_steps": TwoPhaseConcaveEnv.max_steps,
            "action_limit": TwoPhaseConcaveEnv.action_limit,
            "control_hz": TwoPhaseConcaveEnv.control_hz,
        }
        for arm in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)
    print(f"[Assertion] 5-key Arm parity verified for {len(arms)} arms.", flush=True)

    probe_state_ids = [hashlib.sha256(TwoPhaseConcaveEnv(seed=s).reset(seed=s).tobytes()).hexdigest()[:16] for s in probe_seeds]
    holdout_state_ids = [hashlib.sha256(TwoPhaseConcaveEnv(seed=s).reset(seed=s).tobytes()).hexdigest()[:16] for s in holdout_seeds]
    utility_fp = hashlib.sha256(json.dumps([u.to_dict() for u in utilities], sort_keys=True).encode("utf-8")).hexdigest()[:16]

    print("[Part 1B] Benchmarking true GPU MPPI wall-clock (full vs root_top2 vs two_stage vs Single-Obj TD-MPC2)...", flush=True)
    timing_results = benchmark_mppi_wall_clock(device=device, seed=101)
    for k, v in timing_results.items():
        print(
            f"  {k:18s}: TD-MPC2={v['tdmpc2_ms']:.3f}ms | "
            f"full(|W|=9)={v['parplan_full_w9_ratio']:.3f}x | "
            f"root_top2={v['parplan_root_top2_ratio']:.3f}x | "
            f"two_stage={v['parplan_two_stage_ratio']:.3f}x | "
            f"outer_switch={v['outer_loop_leaf_switch_ratio']:.3f}x | "
            f"H=0={v['nlgpi_h0_ratio']:.3f}x",
            flush=True,
        )

    print("[Part 1A] Running Analytical 2-Phase Concave Control Microscope (gamma=1.0 finite-horizon, tau_t, ALL P0-1 steelmen)...", flush=True)
    anchors_t = torch.as_tensor(build_simplex_anchors(2, n_anchors=9), dtype=torch.float32, device=device)
    step_r_min = torch.tensor([-0.03, -0.03], dtype=torch.float32, device=device)
    step_r_span = torch.tensor([1.03, 1.03], dtype=torch.float32, device=device)

    per_seed_train: list[dict[str, Any]] = []
    raw_records: dict[str, dict[str, list[dict[str, Any]]]] = {u.name: {a: [] for a in arms} for u in utilities}
    t0_obs_by_utility: dict[str, np.ndarray] = {}

    for seed in probe_seeds:
        print(f"  [seed={seed}] Training shared finite-horizon MO-TD-MPC2 backbone...", flush=True)
        model, normalizer, train_meta = train_shared_motdmpc2_microscope(
            seed=seed, device=device, total_episodes=args.train_episodes
        )
        per_seed_train.append(train_meta)
        print(
            f"  [seed={seed}] Trained in {train_meta['train_wall_sec']}s | 5-step rew MSE={train_meta['wm_5step_rew_mse_by_h']} | "
            f"[P5,P95]=[{normalizer.z_p05.round(2)}, {normalizer.z_p95.round(2)}]",
            flush=True,
        )

        for u in utilities:
            for ep_i in range(args.episodes_per_seed):
                ep_seed = seed * 1000 + ep_i
                for arm in arms:
                    rec = run_episode_arm(
                        arm_name=arm,
                        model=model,
                        normalizer=normalizer,
                        utility_spec=u,
                        ep_seed=ep_seed,
                        device=device,
                        anchors_t=anchors_t,
                        step_r_min=step_r_min,
                        step_r_span=step_r_span,
                    )
                    if seed == probe_seeds[0] and ep_i == 0 and arm == "ParPlan-WM(H=5,root_top2)":
                        t0_obs_by_utility[u.name] = rec["obs_t0"]
                    rec_clean = {k: v for k, v in rec.items() if k != "obs_t0"}
                    rec_clean["train_seed"] = seed
                    raw_records[u.name][arm].append(rec_clean)
        print(f"  [seed={seed}] Completed all {len(arms)} arms x {len(utilities)} unseen utilities.", flush=True)

    t0_leakage_receipt = th.assert_zero_t0_leakage(t0_obs_by_utility, atol=1e-6, window_name="t=0_across_unseen_utilities")

    summary_by_utility: dict[str, dict[str, Any]] = {}
    for u in utilities:
        u_sum: dict[str, Any] = {}
        for arm in arms:
            recs = raw_records[u.name][arm]
            utils_arr = np.array([r["utility"] for r in recs], dtype=np.float64)
            trip_arr = np.array([1.0 if r["tripped"] else 0.0 for r in recs], dtype=np.float64)
            bud_arr = np.array([1.0 if r["budget_satisfied"] else 0.0 for r in recs], dtype=np.float64)
            prim_arr = np.array([r["primary_norm_return"] for r in recs], dtype=np.float64)
            g_arr = np.array([r["norm_return"] for r in recs], dtype=np.float64)
            ess_vals = [r["mean_mppi_ess"] for r in recs if r["mean_mppi_ess"] is not None]
            u_sum[arm] = {
                "n_episodes": len(recs),
                "mean_utility": round(float(utils_arr.mean()), 4),
                "std_utility": round(float(utils_arr.std()), 4),
                "mean_norm_return": [round(float(x), 4) for x in g_arr.mean(axis=0)],
                "budget_sat_rate_pct": round(float(bud_arr.mean() * 100.0), 2),
                "primary_norm_return": round(float(prim_arr.mean()), 4),
                "trip_rate_pct": round(float(trip_arr.mean() * 100.0), 2),
                "mean_mppi_ess": round(float(np.mean(ess_vals)), 2) if ess_vals else None,
            }
        summary_by_utility[u.name] = u_sum

    overall_arm_mean_u = {
        arm: round(float(np.mean([summary_by_utility[u.name][arm]["mean_utility"] for u in utilities])), 4)
        for arm in arms
    }
    ours_key = "ParPlan-WM(H=5,root_top2)"
    ours_u = overall_arm_mean_u[ours_key]
    steelmen = [
        "Outer-Loop-LeafSwitch",
        "Static-t0-CCS-Select",
        "Lagrangian-Budget-Dual",
        "NL-GPI(H=0)",
        "Linear-TDMPC2",
        "CCS-Mixture",
        "Myopic-Tchebycheff",
        "MF-ShadowTilt",
    ]
    gaps = {}
    for b in steelmen:
        bu = overall_arm_mean_u[b]
        diff = ours_u - bu
        gaps[b] = {
            "baseline_mean_u": bu,
            "ours_mean_u": ours_u,
            "abs_gain": round(diff, 4),
            "rel_gain_pct": round((diff / max(abs(bu), 1e-4)) * 100.0, 2),
        }

    max_top2_ratio = max(v["parplan_root_top2_ratio"] for v in timing_results.values())
    max_2s_ratio = max(v["parplan_two_stage_ratio"] for v in timing_results.values())
    max_full_ratio = max(v["parplan_full_w9_ratio"] for v in timing_results.values())

    payload = {
        "experiment": "AR104-06_stage0a_part1_microscope_and_timing_v2_audit43_patched",
        "audit43_patches_applied": ["P0-1_three_1x_steelmen", "P0-2_finite_horizon_tau_t_gamma1", "P0-3_root_top2_and_two_stage_screening", "P0-4_smooth_hinge_al_mean_minus_std_p05_p95"],
        "hardware": hw_info,
        "assertions": {
            "arm_parity": parity_receipt,
            "zero_t0_leakage": t0_leakage_receipt,
            "probe_seeds": probe_seeds,
            "holdout_seeds": holdout_seeds,
            "probe_state_ids": probe_state_ids,
            "holdout_state_ids": holdout_state_ids,
            "utility_spec_sha256_16": utility_fp,
        },
        "part1b_mppi_wall_clock": timing_results,
        "part1a_training": per_seed_train,
        "part1a_summary_by_utility": summary_by_utility,
        "part1_gate_verdict": {
            "max_full_w9_ratio": round(max_full_ratio, 4),
            "max_root_top2_ratio": round(max_top2_ratio, 4),
            "max_two_stage_ratio": round(max_2s_ratio, 4),
            "root_top2_passes_1p25x": bool(max_top2_ratio <= 1.25),
            "root_top2_passes_1p35x": bool(max_top2_ratio <= 1.35),
            "overall_arm_mean_utility": overall_arm_mean_u,
            "gaps_vs_all_steelmen": gaps,
        },
    }

    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[DONE] Wrote {args.out} (sha256={sha[:16]})", flush=True)
    print("=== Part 1A Summary (Mean Single-Episode ESR across 3 Unseen Utilities, T=40 gamma=1.0) ===", flush=True)
    for arm in arms:
        u_str = " | ".join(
            f"{u.name[:6]}={summary_by_utility[u.name][arm]['mean_utility']:+.3f}"
            + (f"(sat={summary_by_utility[u.name][arm]['budget_sat_rate_pct']:.0f}%)" if u.kind == "budget_floor" else f"(trip={summary_by_utility[u.name][arm]['trip_rate_pct']:.0f}%)")
            for u in utilities
        )
        print(f"  {arm:27s}: mean={overall_arm_mean_u[arm]:+.4f} | {u_str}", flush=True)
    print(f"=== Part 1B Wall-Clock Ratios vs TD-MPC2: full={max_full_ratio:.3f}x, root_top2={max_top2_ratio:.3f}x, two_stage={max_2s_ratio:.3f}x ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
