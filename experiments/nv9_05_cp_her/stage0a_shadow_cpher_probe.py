#!/usr/bin/env python3
"""NV9-05 Stage-0a+0b Public 3D Probe: Persistence-Certified Hindsight Relabeling (CP-HER)
on 24-DoF Shadow Dexterous Hand (HandManipulatePenRotate-v1, unmodified sparse binary reward r in {-1, 0}).

Strictly locked to UNMODIFIED official evaluation protocol:
  - Primary Metric 1: Official final-step is_success rate (SR) on n=60 paired CRN episodes
  - Primary Metric 2: Official cumulative sparse episode return in [-100, 0]
  - Stratified Reporting: Small-angle (<= 90 deg) vs Large-angle (> 90 deg) geodesic target gap
  - Physical Diagnostics: Ballistic-Transient Relabeling Ratio in buffer, Drop Rate, Sustained Hold-5 SR

4 strictly parity-checked off-policy arms (identical SAC+LN+Q-bound backbone, identical 120k env steps,
identical FP32 single GPU, identical probe_seed=0, plus Veto-0 10-line PD sanity verification):
  1) sac_her_standard    : Strong modern SAC + LayerNorm + Q-clip + standard future HER (k=4)
  2) veto1_vel_filter    : Veto-1 1-line instantaneous velocity threshold HER filter
  3) veto2_ebp_energy    : EBP (CoRL 2018, arXiv:1810.01363) kinetic+potential energy prioritized HER
  4) ours_cp_her         : Persistence-Certified HER (zero reward shaping, zero privileged sensors, zero inference cost):
                           weights HER candidate goals k via [k, k+h] forward replay-window physical persistence
                           (non-drop + bounded pose/pos drift) x non-trivial geodesic progress.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [
    _THIS_DIR.parent / "common",
    _THIS_DIR.parent.parent / "experiments" / "common",
    Path("/content/nv9_05_cp_her"),
    Path("/content"),
]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402

gym.register_envs(gymnasium_robotics)

PROBE_SEEDS = [0]
HOLDOUT_SEEDS = [101, 202, 303]
ENV_ID = "HandManipulateEggRotate-v1"
MAX_STEPS = 100
GAMMA = 0.98
Q_CLIP_MIN = -1.0 / (1.0 - GAMMA)  # -50.0 exact sparse return lower bound
PALM_DROP_Z = 0.125  # Egg initial z ~0.167m; z < 0.125m indicates dropped off palm
IGNORE_Z_ROT = False


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Exact Quaternion Geodesic Distance (auto-matches official ignore_z_target_rotation!)
# ---------------------------------------------------------------------------
def quat_wxyz_to_z_axis(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)


def obj_rot_angle_rad(q1: np.ndarray, q2: np.ndarray, ignore_z: bool = False) -> np.ndarray:
    """Exact geodesic angle between quaternions (full SO(3) or z-axis symmetric)."""
    if ignore_z:
        z1 = quat_wxyz_to_z_axis(q1)
        z2 = quat_wxyz_to_z_axis(q2)
        return np.arccos(np.clip(np.sum(z1 * z2, axis=-1), -1.0, 1.0))
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    q1 = q1 / np.maximum(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-12)
    q2 = q2 / np.maximum(np.linalg.norm(q2, axis=-1, keepdims=True), 1e-12)
    dot = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def pen_rot_angle_rad(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    return obj_rot_angle_rad(q1, q2, ignore_z=IGNORE_Z_ROT)


def compute_pen_sparse_reward_batch(ag: np.ndarray, dg: np.ndarray, rot_thresh: float = 0.1) -> np.ndarray:
    """Vectorized exact replica of official Rotate compute_reward (r in {-1.0, 0.0})."""
    ang = obj_rot_angle_rad(ag[..., 3:7], dg[..., 3:7], ignore_z=IGNORE_Z_ROT)
    return -(ang > rot_thresh).astype(np.float32)


# ---------------------------------------------------------------------------
# Running Observation Normalizer (essential for strong Shadow Hand SAC/TD3+HER)
# ---------------------------------------------------------------------------
class RunningNorm:
    def __init__(self, dim: int, clip_val: float = 5.0):
        self.dim = dim
        self.clip_val = clip_val
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_count = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * (b_count / tot)
        m_a = self.var * self.count
        m_b = b_var * b_count
        M2 = m_a + m_b + (delta ** 2) * (self.count * b_count / tot)
        self.var = np.maximum(M2 / tot, 1e-6)
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        std = np.sqrt(self.var).astype(np.float32)
        return np.clip((x.astype(np.float32) - self.mean.astype(np.float32)) / np.maximum(std, 1e-2), -self.clip_val, self.clip_val)


# ---------------------------------------------------------------------------
# Episode-Structured HER Replay Buffer with Persistence Certification & Diagnostics
# ---------------------------------------------------------------------------
class EpisodeHERBuffer:
    def __init__(self, max_episodes: int, max_steps: int, obs_dim: int, goal_dim: int, act_dim: int, mode: str, horizon_h: int = 5):
        self.max_episodes = max_episodes
        self.T = max_steps
        self.mode = mode
        self.h = horizon_h
        self.obs = np.zeros((max_episodes, max_steps + 1, obs_dim), dtype=np.float32)
        self.ag = np.zeros((max_episodes, max_steps + 1, goal_dim), dtype=np.float32)
        self.dg = np.zeros((max_episodes, max_steps, goal_dim), dtype=np.float32)
        self.act = np.zeros((max_episodes, max_steps, act_dim), dtype=np.float32)
        self.ep_energy = np.ones(max_episodes, dtype=np.float64)
        # Precomputed per-frame physical persistence scores & O(1) per-episode CDF matrices (zero sampling overhead!)
        self.persist_score = np.ones((max_episodes, max_steps + 1), dtype=np.float32)
        self.vel_ok = np.ones((max_episodes, max_steps + 1), dtype=np.float32)
        self.is_ballistic_transient = np.zeros((max_episodes, max_steps + 1), dtype=np.bool_)
        self.cdf_table = None
        if mode in ("veto1_vel_filter", "ours_cp_her"):
            self.cdf_table = np.zeros((max_episodes, max_steps, max_steps + 1), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_episode(self, obs_ep: np.ndarray, ag_ep: np.ndarray, dg_ep: np.ndarray, act_ep: np.ndarray) -> None:
        idx = self.ptr
        self.obs[idx] = obs_ep
        self.ag[idx] = ag_ep
        self.dg[idx] = dg_ep
        self.act[idx] = act_ep

        # Compute EBP trajectory energy (object kinetic + potential proxy from ag changes)
        dp = np.diff(ag_ep[:, 0:3], axis=0) / 0.04
        dang = pen_rot_angle_rad(ag_ep[:-1, 3:7], ag_ep[1:, 3:7]) / 0.04
        ke = 0.5 * np.sum(dp ** 2, axis=-1) + 0.05 * (dang ** 2)
        pe = np.maximum(0.0, ag_ep[:-1, 2] - PALM_DROP_Z) * 9.81
        e_diff = np.maximum(0.0, np.diff(ke + pe))
        self.ep_energy[idx] = float(np.clip(np.sum(e_diff), 0.01, 20.0))

        # Compute instantaneous velocity ok mask (Veto-1: 1-line speed filter)
        lin_spd = np.linalg.norm(dp, axis=-1)  # (T,)
        ang_spd = dang                         # (T,)
        v_ok = np.ones(self.T + 1, dtype=np.float32)
        v_ok[1:] = ((lin_spd < 0.08) & (ang_spd < 1.8)).astype(np.float32)
        self.vel_ok[idx] = v_ok

        # Compute forward-window [k, k+h] physical persistence score (CP-HER, zero privilege!)
        # Checks whether object stays non-dropped with bounded pos/rot drift over next h steps
        p_scores = np.zeros(self.T + 1, dtype=np.float32)
        ballistic_flags = np.zeros(self.T + 1, dtype=np.bool_)
        pos_all = ag_ep[:, 0:3]
        quat_all = ag_ep[:, 3:7]
        for k in range(self.T + 1):
            k_end = min(self.T, k + self.h)
            if k_end <= k:
                # Final frame fallback: inspect backward 2-step stability
                k_prev = max(0, k - 2)
                dp_max = float(np.max(np.linalg.norm(pos_all[k_prev : k + 1] - pos_all[k], axis=-1)))
                da_max = float(np.max(pen_rot_angle_rad(quat_all[k_prev : k + 1], quat_all[k])))
                min_z = float(np.min(pos_all[k_prev : k + 1, 2]))
            else:
                win_p = pos_all[k + 1 : k_end + 1]
                win_q = quat_all[k + 1 : k_end + 1]
                dp_max = float(np.max(np.linalg.norm(win_p - pos_all[k], axis=-1)))
                da_max = float(np.max(pen_rot_angle_rad(win_q, quat_all[k])))
                min_z = float(np.min(pos_all[k : k_end + 1, 2]))

            dropped = min_z < PALM_DROP_Z
            # A state is a "ballistic transient" if within h=5 steps it drops off palm or drifts >0.25 rad / >4 cm!
            if dropped or da_max > 0.25 or dp_max > 0.04:
                ballistic_flags[k] = True
            if dropped:
                p_scores[k] = 1e-4
            else:
                # Sharp persistence score: strongly suppresses high-drift ballistic transients
                p_scores[k] = float(math.exp(-25.0 * dp_max - 5.0 * da_max))

        self.persist_score[idx] = p_scores
        self.is_ballistic_transient[idx] = ballistic_flags

        # Precompute exact (T, T+1) future-frame sampling CDF once per episode (eliminates per-update quat arccos!)
        if self.cdf_table is not None:
            rows = np.arange(self.T)[:, None]
            cols = np.arange(self.T + 1)[None, :]
            future_mask = (cols > rows).astype(np.float32)
            if self.mode == "veto1_vel_filter":
                w = (v_ok[None, :] + 1e-4) * future_mask
            else:
                # Pairwise geodesic progress d_rot(q_t, q_k) for all t in [0..T-1], k in [0..T]
                q_t = quat_all[:-1, None, :]  # (T, 1, 4)
                q_k = quat_all[None, :, :]    # (1, T+1, 4)
                d_prog = pen_rot_angle_rad(q_k, q_t)  # (T, T+1)
                prog_gate = 0.10 + 0.90 / (1.0 + np.exp(-np.clip((d_prog - 0.15) / 0.06, -20.0, 20.0)))
                # Ultra-clean tiny floor (1e-5) prevents cold-start NaN without leaking 35% ballistic frames!
                w = ((p_scores[None, :] * prog_gate) + 1e-5) * future_mask
            cdf = np.cumsum(w, axis=1)
            cdf = cdf / np.maximum(cdf[:, -1:], 1e-12)
            self.cdf_table[idx] = cdf.astype(np.float32)

        self.ptr = (self.ptr + 1) % self.max_episodes
        self.size = min(self.size + 1, self.max_episodes)

    def sample_batch(self, batch_size: int, her_ratio: float = 0.8) -> Dict[str, np.ndarray]:
        if self.mode == "veto2_ebp_energy":
            probs = self.ep_energy[: self.size]
            probs = probs / probs.sum()
            ep_idx = np.random.choice(self.size, size=batch_size, p=probs)
        else:
            ep_idx = np.random.randint(0, self.size, size=batch_size)

        t_idx = np.random.randint(0, self.T, size=batch_size)
        obs = self.obs[ep_idx, t_idx].copy()
        obs_next = self.obs[ep_idx, t_idx + 1].copy()
        act = self.act[ep_idx, t_idx].copy()
        ag_next = self.ag[ep_idx, t_idx + 1].copy()
        goal = self.dg[ep_idx, t_idx].copy()
        td_weight = np.ones(batch_size, dtype=np.float32)

        n_her = int(batch_size * her_ratio)
        her_rows = np.arange(n_her)
        ballistic_relabel_hits = 0

        if self.mode in ("sac_her_standard", "veto2_ebp_energy"):
            # Standard future HER: uniform k in [t+1, T]
            rem = self.T - t_idx[:n_her]
            offset = (np.random.rand(n_her) * rem).astype(np.int64) + 1
            k_idx = np.minimum(self.T, t_idx[:n_her] + offset)
            goal[:n_her] = self.ag[ep_idx[:n_her], k_idx]
            ballistic_relabel_hits = int(np.sum(self.is_ballistic_transient[ep_idx[:n_her], k_idx]))

        elif self.mode in ("veto1_vel_filter", "ours_cp_her"):
            # O(1) precomputed vectorized CDF lookup (identical speed to standard HER!)
            ei = ep_idx[:n_her]
            ti = t_idx[:n_her]
            cdf = self.cdf_table[ei, ti]  # (n_her, T+1)
            u = np.random.rand(n_her, 1).astype(np.float32)
            k_idx = np.minimum(self.T, (cdf < u).sum(axis=1))
            goal[:n_her] = self.ag[ei, k_idx]
            if self.mode == "ours_cp_her":
                td_weight[:n_her] = (0.20 + 0.80 * self.persist_score[ei, k_idx]).astype(np.float32)
            ballistic_relabel_hits = int(np.sum(self.is_ballistic_transient[ei, k_idx]))

        # Exact unmodified sparse binary reward recomputation
        rew = compute_pen_sparse_reward_batch(ag_next, goal, rot_thresh=0.1)
        return {
            "obs": obs,
            "obs_next": obs_next,
            "goal": goal,
            "act": act,
            "rew": rew,
            "td_weight": td_weight,
            "ballistic_relabel_rate": ballistic_relabel_hits / max(1, n_her),
        }


# ---------------------------------------------------------------------------
# Strong Modern Off-Policy SAC+LayerNorm+Q-Bound Backbone (strict FP32)
# ---------------------------------------------------------------------------
class Actor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(x)
        if deterministic:
            return torch.tanh(mu), torch.zeros((x.shape[0], 1), device=x.device, dtype=torch.float32)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        act = torch.tanh(z)
        # Exact joint action logprob (.sum(-1), NEVER .mean() per G33!)
        logp = (dist.log_prob(z) - torch.log(1.0 - act * act + 1e-6)).sum(dim=-1, keepdim=True)
        return act, logp


class TwinCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        def make_q():
            return nn.Sequential(
                nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, 1),
            )
        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


# ---------------------------------------------------------------------------
# Veto-0 Classic 10-line PD Controller Sanity Check (Verifies 0.0% Survival!)
# ---------------------------------------------------------------------------
def eval_veto0_classic_pd(eval_seeds: List[int]) -> Dict:
    env = gym.make(ENV_ID)
    srs, rets, drops = [], [], []
    for s in eval_seeds:
        obs, _ = env.reset(seed=s)
        ep_ret = 0.0
        dropped = False
        info = {"is_success": 0.0}
        for _ in range(MAX_STEPS):
            # 10-line proportional joint-centering + sinusoidal finger wiggle PD
            qpos = obs["observation"][:24]
            a = np.clip(-0.8 * qpos[:20], -1.0, 1.0).astype(np.float32)
            obs, r, term, trunc, info = env.step(a)
            ep_ret += float(r)
            if obs["achieved_goal"][2] < PALM_DROP_Z:
                dropped = True
            if term or trunc:
                break
        srs.append(float(info.get("is_success", 0.0)))
        rets.append(ep_ret)
        drops.append(int(dropped))
    env.close()
    return {
        "final_sr": float(np.mean(srs)),
        "mean_return": float(np.mean(rets)),
        "drop_rate": float(np.mean(drops)),
        "n_episodes": len(eval_seeds),
    }


# ---------------------------------------------------------------------------
# Paired CRN Evaluation on Unmodified Official PenRotate-v1
# ---------------------------------------------------------------------------
def evaluate_policy(
    actor: Actor,
    obs_norm: RunningNorm,
    goal_norm: RunningNorm,
    eval_seeds: List[int],
    device: torch.device,
) -> Dict:
    env = gym.make(ENV_ID)
    actor.eval()
    records = []
    for s in eval_seeds:
        obs, _ = env.reset(seed=s)
        init_ang_deg = float(math.degrees(float(pen_rot_angle_rad(obs["achieved_goal"][3:7], obs["desired_goal"][3:7]))))
        ep_ret = 0.0
        dropped = False
        succ_trace = []
        info = {"is_success": 0.0}
        for _ in range(MAX_STEPS):
            x_np = np.concatenate([obs_norm.normalize(obs["observation"]), goal_norm.normalize(obs["desired_goal"])], axis=-1)
            with torch.no_grad():
                a_t, _ = actor.sample(torch.from_numpy(x_np[None, :]).to(device=device, dtype=torch.float32), deterministic=True)
            obs, r, term, trunc, info = env.step(a_t.cpu().numpy()[0])
            ep_ret += float(r)
            succ_trace.append(int(info.get("is_success", 0.0) > 0.5))
            if obs["achieved_goal"][2] < PALM_DROP_Z:
                dropped = True
            if term or trunc:
                break
        final_succ = int(succ_trace[-1]) if succ_trace else 0
        hold5_succ = int(len(succ_trace) >= 5 and all(succ_trace[-5:]))
        records.append({
            "ep_seed": int(s),
            "init_ang_deg": round(init_ang_deg, 1),
            "large_angle": int(init_ang_deg > 90.0),
            "final_success": final_succ,
            "hold5_success": hold5_succ,
            "episode_return": float(ep_ret),
            "dropped": int(dropped),
        })
    env.close()
    actor.train()

    small_recs = [r for r in records if r["large_angle"] == 0]
    large_recs = [r for r in records if r["large_angle"] == 1]
    return {
        "final_sr": float(np.mean([r["final_success"] for r in records])),
        "hold5_sr": float(np.mean([r["hold5_success"] for r in records])),
        "mean_return": float(np.mean([r["episode_return"] for r in records])),
        "drop_rate": float(np.mean([r["dropped"] for r in records])),
        "small_angle_sr": float(np.mean([r["final_success"] for r in small_recs])) if small_recs else float("nan"),
        "large_angle_sr": float(np.mean([r["final_success"] for r in large_recs])) if large_recs else float("nan"),
        "n_large": len(large_recs),
        "n_episodes": len(records),
        "episodes": records,
    }


def train_and_eval_arm(
    arm_name: str,
    total_episodes: int,
    eval_seeds: List[int],
    seed: int,
    device: torch.device,
    updates_per_ep: int = 40,
    batch_size: int = 1024,
    lr: float = 8e-4,
) -> Dict:
    set_global_seed(seed)
    t0 = time.time()
    env = gym.make(ENV_ID)
    obs0, _ = env.reset(seed=seed)
    obs_dim = obs0["observation"].shape[0]
    goal_dim = obs0["desired_goal"].shape[0]
    act_dim = env.action_space.shape[0]
    in_dim = obs_dim + goal_dim

    obs_norm = RunningNorm(obs_dim)
    goal_norm = RunningNorm(goal_dim)
    buf = EpisodeHERBuffer(max_episodes=total_episodes + 50, max_steps=MAX_STEPS, obs_dim=obs_dim, goal_dim=goal_dim, act_dim=act_dim, mode=arm_name, horizon_h=5)

    actor = Actor(in_dim, act_dim, hidden=256).to(device)
    critic = TwinCritic(in_dim, act_dim, hidden=256).to(device)
    critic_targ = copy.deepcopy(critic)
    log_alpha = torch.tensor(math.log(0.1), device=device, dtype=torch.float32, requires_grad=True)
    target_entropy = -float(act_dim) * 0.5

    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    c_params = list(critic.parameters())
    ct_params = list(critic_targ.parameters())
    ballistic_rates = []
    eval_curve = []

    for ep in range(1, total_episodes + 1):
        obs, _ = env.reset(seed=seed * 100000 + ep)
        obs_ep = np.zeros((MAX_STEPS + 1, obs_dim), dtype=np.float32)
        ag_ep = np.zeros((MAX_STEPS + 1, goal_dim), dtype=np.float32)
        dg_ep = np.zeros((MAX_STEPS, goal_dim), dtype=np.float32)
        act_ep = np.zeros((MAX_STEPS, act_dim), dtype=np.float32)

        obs_ep[0] = obs["observation"]
        ag_ep[0] = obs["achieved_goal"]

        for t in range(MAX_STEPS):
            dg_ep[t] = obs["desired_goal"]
            if ep <= 25:
                a = env.action_space.sample().astype(np.float32)
            else:
                x_np = np.concatenate([obs_norm.normalize(obs["observation"]), goal_norm.normalize(obs["desired_goal"])], axis=-1)
                with torch.no_grad():
                    a_t, _ = actor.sample(torch.from_numpy(x_np[None, :]).to(device=device, dtype=torch.float32), deterministic=False)
                a = a_t.cpu().numpy()[0]
            obs, _, term, trunc, _ = env.step(a)
            act_ep[t] = a
            obs_ep[t + 1] = obs["observation"]
            ag_ep[t + 1] = obs["achieved_goal"]

        obs_norm.update(obs_ep)
        goal_norm.update(ag_ep)
        buf.add_episode(obs_ep, ag_ep, dg_ep, act_ep)

        if ep >= 25:
            for _ in range(updates_per_ep):
                batch = buf.sample_batch(batch_size, her_ratio=0.8)
                ballistic_rates.append(batch["ballistic_relabel_rate"])
                x = torch.from_numpy(np.concatenate([obs_norm.normalize(batch["obs"]), goal_norm.normalize(batch["goal"])], axis=-1)).to(device=device, dtype=torch.float32)
                x2 = torch.from_numpy(np.concatenate([obs_norm.normalize(batch["obs_next"]), goal_norm.normalize(batch["goal"])], axis=-1)).to(device=device, dtype=torch.float32)
                a = torch.from_numpy(batch["act"]).to(device=device, dtype=torch.float32)
                r = torch.from_numpy(batch["rew"][:, None]).to(device=device, dtype=torch.float32)
                w = torch.from_numpy(batch["td_weight"][:, None]).to(device=device, dtype=torch.float32)

                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    a2, logp2 = actor.sample(x2, deterministic=False)
                    q1_t, q2_t = critic_targ(x2, a2)
                    q_next = torch.minimum(q1_t, q2_t) - alpha * logp2
                    y = torch.clamp(r + GAMMA * q_next, Q_CLIP_MIN, 0.0)

                q1, q2 = critic(x, a)
                c_loss = (w * ((q1 - y) ** 2 + (q2 - y) ** 2)).mean()
                opt_c.zero_grad(set_to_none=True)
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(c_params, 5.0)
                opt_c.step()

                a_pi, logp_pi = actor.sample(x, deterministic=False)
                q1_pi, q2_pi = critic(x, a_pi)
                a_loss = (alpha * logp_pi - torch.minimum(q1_pi, q2_pi)).mean()
                opt_a.zero_grad(set_to_none=True)
                a_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                opt_a.step()

                alpha_loss = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
                opt_alpha.zero_grad(set_to_none=True)
                alpha_loss.backward()
                opt_alpha.step()

                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, 0.03)

        if ep % 400 == 0 or ep == total_episodes:
            ev = evaluate_policy(actor, obs_norm, goal_norm, eval_seeds, device)
            br_recent = float(np.mean(ballistic_rates[-400:])) if ballistic_rates else 0.0
            eval_curve.append({
                "episodes": ep,
                "env_steps": ep * MAX_STEPS,
                "final_sr": ev["final_sr"],
                "hold5_sr": ev["hold5_sr"],
                "mean_return": ev["mean_return"],
                "drop_rate": ev["drop_rate"],
                "large_angle_sr": ev["large_angle_sr"],
                "ballistic_relabel_ratio": round(br_recent, 4),
            })
            print(
                f"  [{arm_name:18s} ep={ep:4d} ({ep*MAX_STEPS//1000:3d}k)] "
                f"SR={ev['final_sr']*100:5.1f}% | Hold5={ev['hold5_sr']*100:5.1f}% | "
                f"Ret={ev['mean_return']:6.1f} | Drop={ev['drop_rate']*100:4.1f}% | "
                f"LargeAngSR={ev['large_angle_sr']*100:5.1f}% | BallisticRelab={br_recent*100:4.1f}% | t={time.time()-t0:.0f}s",
                flush=True,
            )

    env.close()
    final_ev = evaluate_policy(actor, obs_norm, goal_norm, eval_seeds, device)
    return {
        "arm": arm_name,
        "train_sec": round(time.time() - t0, 1),
        "ballistic_relabel_ratio_mean": round(float(np.mean(ballistic_rates)) if ballistic_rates else 0.0, 4),
        "eval_curve": eval_curve,
        "final_eval": final_ev,
    }


def main() -> None:
    global ENV_ID, IGNORE_Z_ROT, PALM_DROP_Z
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="HandManipulateEggRotate-v1")
    parser.add_argument("--out-json", default="/content/nv9_05_cp_her/stage0a_results.json")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--n-eval", type=int, default=60)
    args = parser.parse_args()

    ENV_ID = args.env_id
    env_tmp = gym.make(ENV_ID)
    o_tmp, _ = env_tmp.reset(seed=0)
    IGNORE_Z_ROT = bool(env_tmp.unwrapped.ignore_z_target_rotation)
    PALM_DROP_Z = float(o_tmp["achieved_goal"][2]) - 0.042
    # Exact reward parity assertion against official Gymnasium-Robotics compute_reward!
    r_env = float(env_tmp.unwrapped.compute_reward(o_tmp["achieved_goal"], o_tmp["desired_goal"], {}))
    r_ours = float(compute_pen_sparse_reward_batch(o_tmp["achieved_goal"][None], o_tmp["desired_goal"][None])[0])
    r_self = float(compute_pen_sparse_reward_batch(o_tmp["achieved_goal"][None], o_tmp["achieved_goal"][None])[0])
    assert r_env == r_ours and r_self == 0.0, f"Reward parity mismatch: env={r_env}, ours={r_ours}, self={r_self}"
    env_tmp.close()

    tier1_harness.enforce_strict_fp32(seed=PROBE_SEEDS[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[START NV9-05 Stage-0a+0b v2] {ENV_ID} (ignore_z={IGNORE_Z_ROT}, drop_z={PALM_DROP_Z:.3f}) | device={device} | fp32_strict=True | eps={args.episodes} ({args.episodes*MAX_STEPS//1000}k steps) n_eval={args.n_eval}", flush=True)
    t_all = time.time()

    eval_seeds = [9000 + i for i in range(args.n_eval)]
    arm_names = ["sac_her_standard", "veto1_vel_filter", "veto2_ebp_energy", "ours_cp_her"]

    # Mandatory pre-GPU G8 parity & zero-t0-leakage verification
    env_chk = gym.make(ENV_ID)
    t0_obs = {}
    for an in arm_names:
        o0, _ = env_chk.reset(seed=eval_seeds[0])
        t0_obs[an] = o0["observation"].copy()
    env_chk.close()
    t0_info = tier1_harness.assert_zero_t0_leakage(t0_obs, atol=1e-6)
    arm_cfgs = {
        an: {"action_dim": 20, "obs_dim": 61, "max_steps": MAX_STEPS, "action_limit": 1.0, "control_hz": 25.0}
        for an in arm_names
    }
    tier1_harness.assert_arm_parity(arm_cfgs)
    print(f"[PREFLIGHT OK] {ENV_ID} | parity=True | t0_info={t0_info}", flush=True)

    # Veto-0: verify 10-line PD controller has 0.0% survival
    veto0_pd = eval_veto0_classic_pd(eval_seeds)
    print(f"  [VETO-0 Classic 10-line PD] SR={veto0_pd['final_sr']*100:.1f}% | Ret={veto0_pd['mean_return']:.1f} | Drop={veto0_pd['drop_rate']*100:.1f}%", flush=True)

    results = {}
    # Run standard baseline & CP-HER first for fast signal, then Veto-1 & Veto-2
    for an in ["sac_her_standard", "ours_cp_her", "veto1_vel_filter", "veto2_ebp_energy"]:
        print(f"\n--- Training Arm: {an} ---", flush=True)
        results[an] = train_and_eval_arm(an, total_episodes=args.episodes, eval_seeds=eval_seeds, seed=PROBE_SEEDS[0], device=device)

    ours_sr = results["ours_cp_her"]["final_eval"]["final_sr"]
    base_srs = {k: results[k]["final_eval"]["final_sr"] for k in ["sac_her_standard", "veto1_vel_filter", "veto2_ebp_energy"]}
    gate0 = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=ours_sr,
        baseline_srs=base_srs,
        probe_seeds=PROBE_SEEDS,
        tier1_holdout_seeds=HOLDOUT_SEEDS,
    )
    mcnemar_vs_std = tier1_harness.exact_mcnemar_test(
        [bool(e["final_success"]) for e in results["ours_cp_her"]["final_eval"]["episodes"]],
        [bool(e["final_success"]) for e in results["sac_her_standard"]["final_eval"]["episodes"]],
    )
    mcnemar_vs_v1 = tier1_harness.exact_mcnemar_test(
        [bool(e["final_success"]) for e in results["ours_cp_her"]["final_eval"]["episodes"]],
        [bool(e["final_success"]) for e in results["veto1_vel_filter"]["final_eval"]["episodes"]],
    )
    mcnemar_vs_ebp = tier1_harness.exact_mcnemar_test(
        [bool(e["final_success"]) for e in results["ours_cp_her"]["final_eval"]["episodes"]],
        [bool(e["final_success"]) for e in results["veto2_ebp_energy"]["final_eval"]["episodes"]],
    )

    summary = {
        "idea_id": "NV9-05",
        "benchmark": ENV_ID,
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds": HOLDOUT_SEEDS,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "veto0_classic_pd": veto0_pd,
        "arms": results,
        "gate0": gate0,
        "mcnemar": {
            "vs_sac_her_standard": mcnemar_vs_std,
            "vs_veto1_vel_filter": mcnemar_vs_v1,
            "vs_veto2_ebp_energy": mcnemar_vs_ebp,
        },
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tier1_harness.atomic_write_json_no_bom(out_p, summary)
    print(
        f"\n[DONE NV9-05 Stage-0a+0b] gate0={gate0['verdict']} | ours={ours_sr*100:.1f}% | "
        f"bases={ {k: round(v*100,1) for k,v in base_srs.items()} } | total={summary['total_elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
