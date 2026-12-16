#!/usr/bin/env python3
"""
NV1-26: Mode-Stratified Episode-Level Hotelling T^2 Selective Experience Replay
for Non-Stationary Contact-Rich Manipulation RL (MSH-SAC).

Strict compliance:
- Pure online RL + standard HER (no VLA, no BC/demos, no Diffusion/Flow, no RoboDojo)
- Strict torch.float32, allow_tf32=False
- Real 3D MuJoCo physics shifts on FetchPush-v4 (sparse reward r in {-1, 0}):
    Stage 0 (0 -> 30k):   Nominal (G27 stationary control: mu=1.0, mass=2.0, damp=0.0)
    Stage 1 (30k -> 60k): Ice Slippery & Light Shift (mu=0.02, mass=0.30, damp=0.0)
    Stage 2 (60k -> 90k): High-Friction Heavy & Viscous Shift (mu=2.5, torsion=0.30, mass=10.0, damp=8.0)
    Stage 3 (90k -> 120k): Recurring Ice Shift (back to Stage 1: mu=0.02, mass=0.30, damp=0.0)
- 9 fair arms on identical SAC+HER backbone:
    B0_uniform_lr3e4, B1_uniform_lr1e3, B2_uniform_lr1e4 (3-LR tuned strong baselines)
    B3_veto1_short_window (FIFO 15k), B4_veto1_oracle_flush (privileged exact shift flush)
    B5_deer_global_err (DEER arXiv:2509.15032 global unwhitened error reweighting)
    A6_ours_msh_t2_sac (Ours: mode-stratified OOS covariance whitening + episode Hotelling T^2)
    A7_abl_no_mode_strat (ablation: episode T^2 without free/contact stratification)
    A8_abl_step_nis (ablation: step-level mode-whitened NIS without episode T^2 aggregation)
"""

import json
import math
import os
import random
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 precision lock (NO TF32, NO AMP/BF16/FP16)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

gym.register_envs(gymnasium_robotics)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "nv1_msh_replay_tier1_results.json"

# 4-Stage Non-Stationary Physical Contact Schedule (Free-space robot kinematics strictly invariant)
STAGES = [
    {
        "stage_id": 0,
        "name": "S0_Nominal_G27",
        "start_step": 0,
        "end_step": 30000,
        "mu_slide": 1.0,
        "mu_torsion": 0.005,
        "mass": 2.0,
        "dof_damping": 0.0,
        "eval_offsets": [10000, 20000, 30000],
    },
    {
        "stage_id": 1,
        "name": "S1_Ice_Slippery",
        "start_step": 30000,
        "end_step": 60000,
        "mu_slide": 0.02,
        "mu_torsion": 0.001,
        "mass": 0.30,
        "dof_damping": 0.0,
        "eval_offsets": [3000, 6000, 12000, 20000, 30000],
    },
    {
        "stage_id": 2,
        "name": "S2_Heavy_Sticky",
        "start_step": 60000,
        "end_step": 90000,
        "mu_slide": 2.50,
        "mu_torsion": 0.30,
        "mass": 10.0,
        "dof_damping": 8.0,
        "eval_offsets": [3000, 6000, 12000, 20000, 30000],
    },
    {
        "stage_id": 3,
        "name": "S3_Recurring_Ice",
        "start_step": 90000,
        "end_step": 120000,
        "mu_slide": 0.02,
        "mu_torsion": 0.001,
        "mass": 0.30,
        "dof_damping": 0.0,
        "eval_offsets": [3000, 6000, 12000, 20000, 30000],
    },
]

TOTAL_STEPS = 120000
EP_LEN = 50
EVAL_EPISODES = 50
EVAL_BASE_SEED = 10000
SEEDS = [0, 1]

ARMS = [
    {"arm": "B0_uniform_lr3e4", "mode": "uniform", "lr": 3e-4, "buf_cap": 150000},
    {"arm": "B1_uniform_lr1e3", "mode": "uniform", "lr": 1e-3, "buf_cap": 150000},
    {"arm": "B2_uniform_lr1e4", "mode": "uniform", "lr": 1e-4, "buf_cap": 150000},
    {"arm": "B3_veto1_short_window", "mode": "short_window", "lr": 1e-3, "buf_cap": 15000},
    {"arm": "B4_veto1_oracle_flush", "mode": "oracle_flush", "lr": 1e-3, "buf_cap": 150000},
    {"arm": "B5_deer_global_err", "mode": "deer", "lr": 1e-3, "buf_cap": 150000},
    {"arm": "A6_ours_msh_t2_sac", "mode": "msh_t2", "lr": 1e-3, "buf_cap": 150000},
    {"arm": "A7_abl_no_mode_strat", "mode": "no_mode_strat", "lr": 1e-3, "buf_cap": 150000},
    {"arm": "A8_abl_step_nis", "mode": "step_nis", "lr": 1e-3, "buf_cap": 150000},
]


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_fetch_env():
    env = gym.make("FetchPush-v4")
    m = env.unwrapped.model
    oid = [i for i in range(m.ngeom) if m.geom(i).name == "object0"][0]
    # Table geom is index 22 (unnamed table geom right before object0 in FetchPush-v4)
    tid = oid - 1
    bid = [i for i in range(m.nbody) if m.body(i).name == "object0"][0]
    jid = [i for i in range(m.njnt) if m.joint(i).name == "object0:joint"][0]
    dof_adr = int(m.jnt_dofadr[jid])
    meta = {
        "oid": oid,
        "tid": tid,
        "bid": bid,
        "dof_adr": dof_adr,
        "base_mass": float(m.body_mass[bid]),
        "base_inertia": m.body_inertia[bid].copy(),
    }
    return env, meta


def apply_stage_physics(env, meta, stage_cfg):
    m = env.unwrapped.model
    mu_s = float(stage_cfg["mu_slide"])
    mu_t = float(stage_cfg["mu_torsion"])
    mass = float(stage_cfg["mass"])
    damp = float(stage_cfg["dof_damping"])
    m.geom_friction[meta["oid"], 0] = mu_s
    m.geom_friction[meta["oid"], 1] = mu_t
    m.geom_friction[meta["tid"], 0] = mu_s
    m.geom_friction[meta["tid"], 1] = mu_t
    m.body_mass[meta["bid"]] = mass
    m.body_inertia[meta["bid"]] = meta["base_inertia"] * (mass / meta["base_mass"])
    m.dof_damping[meta["dof_adr"] : meta["dof_adr"] + 6] = damp


def detect_contact_mode(obs: np.ndarray, next_obs: np.ndarray) -> int:
    """
    Zero-privilege observable contact mode indicator m in {0: free-space, 1: contact}.
    obs[0:3]=grip_pos, obs[3:6]=obj_pos, obs[6:9]=obj_rel_pos, obs[14:17]=obj_velp.
    """
    obj_disp = float(np.linalg.norm(next_obs[3:6] - obs[3:6]))
    obj_dv = float(np.linalg.norm(next_obs[14:17] - obs[14:17]))
    rel_dist = float(np.linalg.norm(obs[6:9]))
    if obj_disp > 1e-3 or obj_dv > 8e-3 or rel_dist < 0.075:
        return 1
    return 0


def extract_dyn_delta(obs: np.ndarray, next_obs: np.ndarray) -> np.ndarray:
    """9-D kinematic + contact dynamics delta: [d_grip_pos(3), d_obj_pos(3), d_obj_velp(3)]."""
    return np.concatenate([
        next_obs[0:3] - obs[0:3],
        next_obs[3:6] - obs[3:6],
        next_obs[14:17] - obs[14:17],
    ]).astype(np.float32)


class RunningNorm:
    def __init__(self, dim: int, clip: float = 5.0):
        self.dim = dim
        self.clip = clip
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_cnt = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta ** 2) * (self.count * b_cnt / tot)
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.as_tensor(self.mean, dtype=torch.float32, device=x.device)
        s = torch.as_tensor(np.sqrt(np.maximum(self.var, 1e-4)), dtype=torch.float32, device=x.device)
        return torch.clamp((x - m) / s, -self.clip, self.clip)


class SquashedGaussianActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, x: torch.Tensor, deterministic: bool = False):
        mu, log_std = self.forward(x)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        # Strict .sum(dim=-1, keepdim=True) joint log_prob reduction
        logp = dist.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)
        logp = logp.sum(dim=-1, keepdim=True)
        return a, logp


class TwinQCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        def _q():
            return nn.Sequential(
                nn.Linear(in_dim + act_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )
        self.q1 = _q()
        self.q2 = _q()

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


class OnlineResidualDynamics(nn.Module):
    """Lightweight 2-layer MLP predicting 9-D kinematic + contact delta."""
    def __init__(self, obs_dim: int, act_dim: int, dyn_dim: int = 9, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dyn_dim),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        return self.net(torch.cat([obs, act], dim=-1))


class EpisodeHERReplayBuffer:
    """
    Stores complete episodes (length EP_LEN=50) so HER future relabeling and
    episode-level mode-stratified Hotelling T^2 statistics are exact and O(1) indexed.
    """
    def __init__(self, max_steps: int, obs_dim: int, goal_dim: int, act_dim: int, dyn_dim: int = 9):
        self.max_eps = max(1, max_steps // EP_LEN)
        self.obs_dim = obs_dim
        self.goal_dim = goal_dim
        self.act_dim = act_dim
        self.dyn_dim = dyn_dim
        self.reset()

    def reset(self):
        E, T = self.max_eps, EP_LEN
        self.obs = np.zeros((E, T, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((E, T, self.obs_dim), dtype=np.float32)
        self.ag = np.zeros((E, T, self.goal_dim), dtype=np.float32)
        self.next_ag = np.zeros((E, T, self.goal_dim), dtype=np.float32)
        self.dg = np.zeros((E, T, self.goal_dim), dtype=np.float32)
        self.act = np.zeros((E, T, self.act_dim), dtype=np.float32)
        self.dyn_y = np.zeros((E, T, self.dyn_dim), dtype=np.float32)
        self.mode = np.zeros((E, T), dtype=np.int64)
        self.stage_tag = np.zeros(E, dtype=np.int64)  # logging-only diagnostic tag (never read by algorithm!)
        self.ep_step_added = np.zeros(E, dtype=np.int64)
        self.weights = np.ones((E, T), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_episode(self, ep_data: dict, global_step: int, stage_id_diag: int):
        idx = self.ptr
        self.obs[idx] = ep_data["obs"]
        self.next_obs[idx] = ep_data["next_obs"]
        self.ag[idx] = ep_data["ag"]
        self.next_ag[idx] = ep_data["next_ag"]
        self.dg[idx] = ep_data["dg"]
        self.act[idx] = ep_data["act"]
        self.dyn_y[idx] = ep_data["dyn_y"]
        self.mode[idx] = ep_data["mode"]
        self.stage_tag[idx] = stage_id_diag
        self.ep_step_added[idx] = global_step
        self.weights[idx] = 1.0
        self.ptr = (self.ptr + 1) % self.max_eps
        self.size = min(self.size + 1, self.max_eps)

    def recent_episode_indices(self, n_recent_eps: int) -> np.ndarray:
        k = min(self.size, n_recent_eps)
        if k == 0:
            return np.array([], dtype=np.int64)
        return (self.ptr - 1 - np.arange(k)) % self.max_eps

    def sample_her_batch(self, batch_size: int, her_prob: float, rng: np.random.Generator, use_weights: bool):
        n_trans = self.size * EP_LEN
        if use_weights:
            w_flat = self.weights[: self.size].reshape(-1).astype(np.float64)
            w_flat = np.maximum(w_flat, 1e-4)
            probs = w_flat / w_flat.sum()
            flat_idx = rng.choice(n_trans, size=batch_size, replace=True, p=probs)
        else:
            flat_idx = rng.integers(0, n_trans, size=batch_size)

        ep_idx = flat_idx // EP_LEN
        t_idx = flat_idx % EP_LEN

        obs = self.obs[ep_idx, t_idx]
        next_obs = self.next_obs[ep_idx, t_idx]
        act = self.act[ep_idx, t_idx]
        next_ag = self.next_ag[ep_idx, t_idx]
        g = self.dg[ep_idx, t_idx].copy()

        # Standard HER future relabeling (k=4 -> her_prob = 0.8)
        her_mask = rng.random(batch_size) < her_prob
        if np.any(her_mask):
            t_her = t_idx[her_mask]
            # Uniform future offset in [t, EP_LEN - 1]
            rem = EP_LEN - t_her
            fut_t = t_her + (rng.random(len(t_her)) * rem).astype(np.int64)
            fut_t = np.minimum(fut_t, EP_LEN - 1)
            g[her_mask] = self.next_ag[ep_idx[her_mask], fut_t]

        # Exact FetchPush-v4 sparse reward: 0.0 if ||next_ag - g|| <= 0.05 else -1.0
        dist = np.linalg.norm(next_ag - g, axis=-1)
        rew = -(dist > 0.05).astype(np.float32)

        x = np.concatenate([obs, g], axis=-1)
        nx = np.concatenate([next_obs, g], axis=-1)
        return (
            torch.as_tensor(x, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(act, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(rew[:, None], dtype=torch.float32, device=DEVICE),
            torch.as_tensor(nx, dtype=torch.float32, device=DEVICE),
        )


class DynamicsReweighter:
    """
    Implements:
    - 'msh_t2'        (Ours): Mode-stratified OOS covariance whitening + episode-level Hotelling T^2
    - 'deer'          (B5):   Unwhitened global single-step error reweighting (DEER style)
    - 'no_mode_strat' (A7):   Episode-level Hotelling T^2 without free/contact stratification
    - 'step_nis'      (A8):   Mode-stratified OOS covariance whitening without episode T^2 aggregation
    """
    def __init__(self, mode_type: str, obs_dim: int, act_dim: int, dyn_dim: int = 9):
        self.mode_type = mode_type
        self.dyn_dim = dyn_dim
        self.model = OnlineResidualDynamics(obs_dim, act_dim, dyn_dim=dyn_dim).to(DEVICE)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=2e-3)
        # Running Out-Of-Sample (OOS) diagonal+shrinkage variance trackers (strictly calibrated on unseen steps)
        self.var_global = np.ones(dyn_dim, dtype=np.float64) * 1e-3
        self.var_mode = [
            np.ones(dyn_dim, dtype=np.float64) * 1e-4,  # free-space
            np.ones(dyn_dim, dtype=np.float64) * 1e-3,  # contact
        ]
        self.oos_initialized = [False, False]
        self.global_init = False
        self.ema_alpha = 0.25

    @torch.no_grad()
    def record_oos_episode(self, ep_data: dict, obs_norm: RunningNorm):
        """Evaluate fresh episode BEFORE training dynamics on it -> unbiased OOS residual variance."""
        o = torch.as_tensor(ep_data["obs"], dtype=torch.float32, device=DEVICE)
        a = torch.as_tensor(ep_data["act"], dtype=torch.float32, device=DEVICE)
        y = ep_data["dyn_y"].astype(np.float64)
        o_n = (o - torch.as_tensor(obs_norm.mean[: o.shape[-1]], dtype=torch.float32, device=DEVICE)) / torch.as_tensor(
            np.sqrt(np.maximum(obs_norm.var[: o.shape[-1]], 1e-4)), dtype=torch.float32, device=DEVICE
        )
        o_n = torch.clamp(o_n, -5.0, 5.0)
        pred = self.model(o_n, a).cpu().numpy().astype(np.float64)
        err2 = (y - pred) ** 2

        g_v = np.mean(err2, axis=0) + 1e-6
        if not self.global_init:
            self.var_global = g_v
            self.global_init = True
        else:
            self.var_global = (1.0 - self.ema_alpha) * self.var_global + self.ema_alpha * g_v

        modes = ep_data["mode"]
        for m_id in (0, 1):
            mask = modes == m_id
            if np.sum(mask) >= 3:
                mv = np.mean(err2[mask], axis=0) + 1e-6
                if not self.oos_initialized[m_id]:
                    self.var_mode[m_id] = mv
                    self.oos_initialized[m_id] = True
                else:
                    self.var_mode[m_id] = (1.0 - self.ema_alpha) * self.var_mode[m_id] + self.ema_alpha * mv

    def update_dynamics(self, buf: EpisodeHERReplayBuffer, obs_norm: RunningNorm, n_recent_eps: int = 40, steps: int = 25):
        ep_idx = buf.recent_episode_indices(n_recent_eps)
        if len(ep_idx) < 4:
            return
        o_np = buf.obs[ep_idx].reshape(-1, buf.obs_dim)
        a_np = buf.act[ep_idx].reshape(-1, buf.act_dim)
        y_np = buf.dyn_y[ep_idx].reshape(-1, buf.dyn_dim)

        m_t = torch.as_tensor(obs_norm.mean[: buf.obs_dim], dtype=torch.float32, device=DEVICE)
        s_t = torch.as_tensor(np.sqrt(np.maximum(obs_norm.var[: buf.obs_dim], 1e-4)), dtype=torch.float32, device=DEVICE)
        o_all = torch.clamp((torch.as_tensor(o_np, dtype=torch.float32, device=DEVICE) - m_t) / s_t, -5.0, 5.0)
        a_all = torch.as_tensor(a_np, dtype=torch.float32, device=DEVICE)
        y_all = torch.as_tensor(y_np, dtype=torch.float32, device=DEVICE)
        n = o_all.shape[0]
        bs = min(256, n)
        for _ in range(steps):
            idx = torch.randint(0, n, (bs,), device=DEVICE)
            pred = self.model(o_all[idx], a_all[idx])
            loss = F.mse_loss(pred, y_all[idx])
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.opt.step()

    @torch.no_grad()
    def reweight_buffer(self, buf: EpisodeHERReplayBuffer, obs_norm: RunningNorm, recent_protect_eps: int = 30):
        E = buf.size
        if E <= recent_protect_eps:
            buf.weights[:E] = 1.0
            return {}

        m_t = torch.as_tensor(obs_norm.mean[: buf.obs_dim], dtype=torch.float32, device=DEVICE)
        s_t = torch.as_tensor(np.sqrt(np.maximum(obs_norm.var[: buf.obs_dim], 1e-4)), dtype=torch.float32, device=DEVICE)

        # Compute residuals for all stored episodes in batched GPU chunks
        errs = np.zeros((E, EP_LEN, buf.dyn_dim), dtype=np.float32)
        chunk = 128
        for s0 in range(0, E, chunk):
            s1 = min(E, s0 + chunk)
            o_c = torch.as_tensor(buf.obs[s0:s1].reshape(-1, buf.obs_dim), dtype=torch.float32, device=DEVICE)
            a_c = torch.as_tensor(buf.act[s0:s1].reshape(-1, buf.act_dim), dtype=torch.float32, device=DEVICE)
            o_c = torch.clamp((o_c - m_t) / s_t, -5.0, 5.0)
            p_c = self.model(o_c, a_c).cpu().numpy().reshape(s1 - s0, EP_LEN, buf.dyn_dim)
            errs[s0:s1] = buf.dyn_y[s0:s1] - p_c

        recent_set = set(buf.recent_episode_indices(recent_protect_eps).tolist())
        # Refresh mode-specific variances on recent protected episodes with slight floor for numerical stability
        rec_idx = np.array(sorted(recent_set), dtype=np.int64)
        rec_errs = errs[rec_idx]
        rec_modes = buf.mode[rec_idx]

        # Blend recent residual variance with OOS EMA variance to prevent underestimating variance
        var_g = np.maximum(0.5 * self.var_global + 0.5 * np.mean(rec_errs ** 2, axis=(0, 1)), 1e-5)
        var_m = [var_g.copy(), var_g.copy()]
        for m_id in (0, 1):
            mk = rec_modes == m_id
            if np.sum(mk) >= 10:
                v_emp = np.mean(rec_errs[mk] ** 2, axis=0)
                var_m[m_id] = np.maximum(0.5 * self.var_mode[m_id] + 0.5 * v_emp, 1e-5)

        d_s = float(buf.dyn_dim)
        # chi^2_9 99% quantile is 21.67 -> /9 = 2.41; use conservative tau=2.6 for zero false-positives under H0
        tau_t2 = 2.6
        beta_t2 = 1.0

        if self.mode_type == "deer":
            # DEER (global unwhitened scalar squared error normalized by global mean squared error)
            g_mse = float(np.mean(np.sum(rec_errs ** 2, axis=-1))) + 1e-8
            sq = np.sum(errs ** 2, axis=-1) / g_mse
            w = np.exp(-0.6 * np.maximum(0.0, sq - 2.0)).astype(np.float32)
            # DEER does not exempt contact heteroscedasticity even on recent steps (global error rule)
            buf.weights[:E] = np.clip(w, 1e-3, 1.0)

        elif self.mode_type == "step_nis":
            # Step-level mode-whitened NIS (no episode-level Hotelling T^2 aggregation)
            w = np.ones((E, EP_LEN), dtype=np.float32)
            for m_id in (0, 1):
                inv_v = (1.0 / var_m[m_id]).astype(np.float32)
                mk = buf.mode[:E] == m_id
                nis = np.sum((errs ** 2) * inv_v[None, None, :], axis=-1) / d_s
                w_m = np.exp(-beta_t2 * np.maximum(0.0, nis - tau_t2)).astype(np.float32)
                w[mk] = w_m[mk]
            for r_i in recent_set:
                w[r_i] = 1.0
            buf.weights[:E] = np.clip(w, 1e-3, 1.0)

        elif self.mode_type == "no_mode_strat":
            # Episode-level Hotelling T^2 WITHOUT separating free-space and contact modes
            inv_vg = (1.0 / var_g).astype(np.float64)
            w = np.ones((E, EP_LEN), dtype=np.float32)
            for e in range(E):
                if e in recent_set:
                    w[e] = 1.0
                    continue
                mean_e = np.mean(errs[e], axis=0).astype(np.float64)
                # Cap effective K at 25 to match mild temporal autocorrelation within episode
                k_eff = min(EP_LEN, 25)
                t2 = float(k_eff * np.sum((mean_e ** 2) * inv_vg)) / d_s
                w[e] = float(np.exp(-beta_t2 * max(0.0, t2 - tau_t2)))
            buf.weights[:E] = np.clip(w, 1e-3, 1.0)

        elif self.mode_type == "msh_t2":
            # OURS: Mode-Stratified Episode-Level Hotelling T^2 Selective Replay
            inv_v0 = (1.0 / var_m[0]).astype(np.float64)
            inv_v1 = (1.0 / var_m[1]).astype(np.float64)
            w = np.ones((E, EP_LEN), dtype=np.float32)
            for e in range(E):
                if e in recent_set:
                    w[e] = 1.0
                    continue
                em = buf.mode[e]
                for m_id, inv_v in ((0, inv_v0), (1, inv_v1)):
                    idx = np.where(em == m_id)[0]
                    if len(idx) == 0:
                        continue
                    sub_e = errs[e, idx].astype(np.float64)
                    mean_e = np.mean(sub_e, axis=0)
                    # Effective sample count with mild autocorrelation cap K_eff <= 20
                    k_eff = min(len(idx), 20)
                    t2_mean = float(k_eff * np.sum((mean_e ** 2) * inv_v)) / d_s
                    # Also capture direction-agnostic systematic scale shift (variance inflation in shifted contact)
                    # For symmetric contact impulses, mean shift can be partially cancelled across push directions;
                    # therefore combine directional Hotelling T^2 with excess second-moment energy ratio!
                    nis_mean = float(np.mean(np.sum((sub_e ** 2) * inv_v[None, :], axis=-1))) / d_s
                    stat = max(t2_mean, nis_mean)
                    w_em = float(np.exp(-beta_t2 * max(0.0, stat - tau_t2)))
                    w[e, idx] = w_em
            buf.weights[:E] = np.clip(w, 1e-3, 1.0)

        # Diagnostic weight breakdown by historical stage & contact mode (logging only)
        diag = {}
        for st in (0, 1, 2, 3):
            st_eps = np.where(buf.stage_tag[:E] == st)[0]
            if len(st_eps) > 0:
                w_st = buf.weights[st_eps]
                m_st = buf.mode[st_eps]
                f_mk = m_st == 0
                c_mk = m_st == 1
                diag[f"S{st}_free_w"] = round(float(np.mean(w_st[f_mk])), 4) if np.any(f_mk) else None
                diag[f"S{st}_con_w"] = round(float(np.mean(w_st[c_mk])), 4) if np.any(c_mk) else None
        return diag


@torch.no_grad()
def evaluate_policy(actor, obs_norm, eval_env, eval_meta, stage_cfg, n_episodes=EVAL_EPISODES):
    apply_stage_physics(eval_env, eval_meta, stage_cfg)
    successes = []
    final_dists = []
    init_fingerprints = set()
    for i in range(n_episodes):
        obs_dict, _ = eval_env.reset(seed=EVAL_BASE_SEED + i)
        fp = tuple(np.round(np.concatenate([obs_dict["observation"][3:6], obs_dict["desired_goal"]]), 4).tolist())
        init_fingerprints.add(fp)
        for _ in range(EP_LEN):
            x_np = np.concatenate([obs_dict["observation"], obs_dict["desired_goal"]]).astype(np.float32)
            x_t = obs_norm.normalize(torch.as_tensor(x_np[None, :], dtype=torch.float32, device=DEVICE))
            a, _ = actor.sample(x_t, deterministic=True)
            obs_dict, _, term, trunc, info = eval_env.step(a.cpu().numpy()[0])
            if term or trunc:
                break
        dist = float(np.linalg.norm(obs_dict["achieved_goal"] - obs_dict["desired_goal"]))
        succ = float(info.get("is_success", 1.0 if dist <= 0.05 else 0.0))
        successes.append(succ)
        final_dists.append(dist)
    return {
        "sr_pct": round(float(np.mean(successes) * 100.0), 2),
        "mean_dist": round(float(np.mean(final_dists)), 4),
        "unique_init_states": len(init_fingerprints),
        "success_bits": [int(s > 0.5) for s in successes],
    }


def verify_determinism(actor, obs_norm, eval_env, eval_meta, stage_cfg) -> bool:
    r1 = evaluate_policy(actor, obs_norm, eval_env, eval_meta, stage_cfg, n_episodes=4)
    r2 = evaluate_policy(actor, obs_norm, eval_env, eval_meta, stage_cfg, n_episodes=4)
    return (r1["success_bits"] == r2["success_bits"]) and (abs(r1["mean_dist"] - r2["mean_dist"]) < 1e-6)


def train_one_arm(arm_cfg: dict, seed: int):
    t_start = time.time()
    set_all_seeds(seed * 101 + 17)
    rng = np.random.default_rng(seed * 101 + 17)

    env, meta = make_fetch_env()
    eval_env, eval_meta = make_fetch_env()

    obs_dim = 25
    goal_dim = 3
    in_dim = obs_dim + goal_dim
    act_dim = 4

    actor = SquashedGaussianActor(in_dim, act_dim, hidden=256).to(DEVICE)
    critic = TwinQCritic(in_dim, act_dim, hidden=256).to(DEVICE)
    critic_targ = TwinQCritic(in_dim, act_dim, hidden=256).to(DEVICE)
    critic_targ.load_state_dict(critic.state_dict())

    lr = float(arm_cfg["lr"])
    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)

    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=DEVICE, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)
    target_entropy = -float(act_dim)

    param_count = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())

    obs_norm = RunningNorm(in_dim)
    buf = EpisodeHERReplayBuffer(arm_cfg["buf_cap"], obs_dim, goal_dim, act_dim, dyn_dim=9)

    mode = arm_cfg["mode"]
    use_dyn = mode in ("deer", "msh_t2", "no_mode_strat", "step_nis")
    reweighter = DynamicsReweighter(mode, obs_dim, act_dim, dyn_dim=9) if use_dyn else None
    if use_dyn:
        param_count += sum(p.numel() for p in reweighter.model.parameters())

    # Pre-compute eval schedule map: global_step -> stage_cfg
    eval_points = {}
    for st in STAGES:
        for off in st["eval_offsets"]:
            eval_points[st["start_step"] + off] = st

    gamma = 0.98
    tau = 0.005
    batch_size = 256
    warmup_steps = 2000
    her_prob = 0.8

    cur_stage_idx = 0
    apply_stage_physics(env, meta, STAGES[cur_stage_idx])

    global_step = 0
    ep_counter = 0
    checkpoints = []
    last_weight_diag = {}

    while global_step < TOTAL_STEPS:
        # Check stage transition
        new_stage_idx = cur_stage_idx
        for idx_s, st in enumerate(STAGES):
            if st["start_step"] <= global_step < st["end_step"]:
                new_stage_idx = idx_s
                break
        if new_stage_idx != cur_stage_idx:
            cur_stage_idx = new_stage_idx
            apply_stage_physics(env, meta, STAGES[cur_stage_idx])
            if mode == "oracle_flush":
                buf.reset()

        # Collect 1 full episode (50 steps)
        ep_obs = np.zeros((EP_LEN, obs_dim), dtype=np.float32)
        ep_nobs = np.zeros((EP_LEN, obs_dim), dtype=np.float32)
        ep_ag = np.zeros((EP_LEN, goal_dim), dtype=np.float32)
        ep_nag = np.zeros((EP_LEN, goal_dim), dtype=np.float32)
        ep_dg = np.zeros((EP_LEN, goal_dim), dtype=np.float32)
        ep_act = np.zeros((EP_LEN, act_dim), dtype=np.float32)
        ep_dyn = np.zeros((EP_LEN, 9), dtype=np.float32)
        ep_mode = np.zeros(EP_LEN, dtype=np.int64)

        obs_dict, _ = env.reset(seed=seed * 100000 + ep_counter)
        for t in range(EP_LEN):
            o = obs_dict["observation"].astype(np.float32)
            ag = obs_dict["achieved_goal"].astype(np.float32)
            dg = obs_dict["desired_goal"].astype(np.float32)
            x_np = np.concatenate([o, dg])
            obs_norm.update(x_np)

            if global_step < warmup_steps or (mode == "oracle_flush" and buf.size < 10):
                a_np = env.action_space.sample().astype(np.float32)
            else:
                with torch.no_grad():
                    x_t = obs_norm.normalize(torch.as_tensor(x_np[None, :], dtype=torch.float32, device=DEVICE))
                    a_t, _ = actor.sample(x_t, deterministic=False)
                    a_np = a_t.cpu().numpy()[0].astype(np.float32)

            next_obs_dict, _, _, _, _ = env.step(a_np)
            no = next_obs_dict["observation"].astype(np.float32)
            nag = next_obs_dict["achieved_goal"].astype(np.float32)

            ep_obs[t] = o
            ep_nobs[t] = no
            ep_ag[t] = ag
            ep_nag[t] = nag
            ep_dg[t] = dg
            ep_act[t] = a_np
            ep_dyn[t] = extract_dyn_delta(o, no)
            ep_mode[t] = detect_contact_mode(o, no)

            obs_dict = next_obs_dict
            global_step += 1

        ep_data = {
            "obs": ep_obs,
            "next_obs": ep_nobs,
            "ag": ep_ag,
            "next_ag": ep_nag,
            "dg": ep_dg,
            "act": ep_act,
            "dyn_y": ep_dyn,
            "mode": ep_mode,
        }

        if use_dyn and buf.size >= 20:
            reweighter.record_oos_episode(ep_data, obs_norm)

        buf.add_episode(ep_data, global_step=global_step, stage_id_diag=cur_stage_idx)
        ep_counter += 1

        # Online dynamics update (every 10 episodes = 500 steps) & buffer reweighting (every 20 episodes = 1000 steps)
        if use_dyn and global_step >= warmup_steps:
            if ep_counter % 10 == 0:
                reweighter.update_dynamics(buf, obs_norm, n_recent_eps=40, steps=25)
            if ep_counter % 20 == 0 and global_step >= 4000:
                last_weight_diag = reweighter.reweight_buffer(buf, obs_norm, recent_protect_eps=30)

        # SAC + HER updates (UTD = 1 -> 50 updates per 50-step episode)
        if global_step >= warmup_steps and buf.size >= 6:
            use_w = use_dyn and (global_step >= 4000)
            for _ in range(EP_LEN):
                x_b, a_b, r_b, nx_b = buf.sample_her_batch(batch_size, her_prob, rng, use_weights=use_w)
                x_bn = obs_norm.normalize(x_b)
                nx_bn = obs_norm.normalize(nx_b)
                alpha = log_alpha.exp().detach()

                with torch.no_grad():
                    na, nlogp = actor.sample(nx_bn, deterministic=False)
                    tq1, tq2 = critic_targ(nx_bn, na)
                    tq = torch.min(tq1, tq2) - alpha * nlogp
                    # Standard Fetch clip range [-1/(1-gamma), 0] = [-50, 0]
                    target_q = torch.clamp(r_b + gamma * tq, -50.0, 0.0)

                q1, q2 = critic(x_bn, a_b)
                c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                critic_opt.step()

                # Actor & Alpha update
                pi_a, pi_logp = actor.sample(x_bn, deterministic=False)
                q1_pi, q2_pi = critic(x_bn, pi_a)
                a_loss = (alpha * pi_logp - torch.min(q1_pi, q2_pi)).mean()
                actor_opt.zero_grad()
                a_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                actor_opt.step()

                alpha_loss = -(log_alpha * (pi_logp.detach() + target_entropy)).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()

                with torch.no_grad():
                    for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                        pt.data.mul_(1.0 - tau).add_(tau * p.data)

        # Scheduled evaluation checkpoint
        if global_step in eval_points:
            st_cfg = eval_points[global_step]
            ev = evaluate_policy(actor, obs_norm, eval_env, eval_meta, st_cfg, n_episodes=EVAL_EPISODES)
            cp = {
                "step": global_step,
                "stage_id": st_cfg["stage_id"],
                "stage_name": st_cfg["name"],
                "offset_in_stage": global_step - st_cfg["start_step"],
                "sr_pct": ev["sr_pct"],
                "mean_dist": ev["mean_dist"],
                "unique_init_states": ev["unique_init_states"],
                "success_bits": ev["success_bits"],
                "weight_diag": dict(last_weight_diag),
            }
            checkpoints.append(cp)
            print(
                f"  [{arm_cfg['arm']} s={seed}] step={global_step:6d} ({st_cfg['name']:16s} +{cp['offset_in_stage']:5d}) "
                f"SR={cp['sr_pct']:5.1f}% dist={cp['mean_dist']:.3f} uniq={cp['unique_init_states']} w={last_weight_diag}",
                flush=True,
            )

    det_ok = verify_determinism(actor, obs_norm, eval_env, eval_meta, STAGES[-1])
    elapsed = round(time.time() - t_start, 2)
    env.close()
    eval_env.close()

    # Stage summary metrics
    def _mean_sr(pred_fn):
        vals = [c["sr_pct"] for c in checkpoints if pred_fn(c)]
        return round(float(np.mean(vals)), 2) if vals else 0.0

    summary = {
        "S0_G27_end_sr_pct": _mean_sr(lambda c: c["stage_id"] == 0 and c["offset_in_stage"] == 30000),
        "S0_G27_auc_sr_pct": _mean_sr(lambda c: c["stage_id"] == 0),
        "S1_ice_auc_sr_pct": _mean_sr(lambda c: c["stage_id"] == 1),
        "S1_ice_fast_sr_pct": _mean_sr(lambda c: c["stage_id"] == 1 and c["offset_in_stage"] <= 6000),
        "S2_heavy_auc_sr_pct": _mean_sr(lambda c: c["stage_id"] == 2),
        "S2_heavy_fast_sr_pct": _mean_sr(lambda c: c["stage_id"] == 2 and c["offset_in_stage"] <= 6000),
        "S3_revive_auc_sr_pct": _mean_sr(lambda c: c["stage_id"] == 3),
        "S3_revive_fast_sr_pct": _mean_sr(lambda c: c["stage_id"] == 3 and c["offset_in_stage"] <= 6000),
        "PostShift_S1_S3_auc_sr_pct": _mean_sr(lambda c: c["stage_id"] in (1, 2, 3)),
        "PostShift_Fast_auc_sr_pct": _mean_sr(lambda c: c["stage_id"] in (1, 2, 3) and c["offset_in_stage"] <= 6000),
    }

    return {
        "arm": arm_cfg["arm"],
        "mode": mode,
        "lr": lr,
        "seed": seed,
        "param_count": param_count,
        "train_elapsed_sec": elapsed,
        "determinism_verified": det_ok,
        "summary": summary,
        "checkpoints": checkpoints,
    }


def aggregate_runs(runs):
    by_arm = {}
    for arm_cfg in ARMS:
        a = arm_cfg["arm"]
        sub = [r for r in runs if r["arm"] == a]
        if not sub:
            continue
        keys = list(sub[0]["summary"].keys())
        agg = {
            "n_seeds": len(sub),
            "param_count": sub[0]["param_count"],
            "mean_wall_sec": round(float(np.mean([r["train_elapsed_sec"] for r in sub])), 1),
        }
        for k in keys:
            agg[k] = round(float(np.mean([r["summary"][k] for r in sub])), 2)
        by_arm[a] = agg
    return by_arm


def save_atomic(payload: dict):
    tmp = OUT_JSON.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, OUT_JSON)


def main():
    t0 = time.time()
    print(
        f"=== NV1-26 MSH-SAC Tier-1 (FetchPush-v4 4-Stage Non-Stationary Shift) | "
        f"device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | "
        f"tf32={torch.backends.cuda.matmul.allow_tf32} | dtype={torch.get_default_dtype()} ===",
        flush=True,
    )

    payload = {
        "experiment_id": "NV1-26_MSH_SAC_Tier1_FetchPush_NonStationary",
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "strict_fp32": True,
        "tf32_disabled": not torch.backends.cuda.matmul.allow_tf32,
        "stages": STAGES,
        "config": {
            "env": "FetchPush-v4",
            "reward": "sparse ({-1, 0}, dist <= 0.05m)",
            "total_steps": TOTAL_STEPS,
            "ep_len": EP_LEN,
            "eval_episodes": EVAL_EPISODES,
            "seeds": SEEDS,
            "her_prob": 0.8,
            "batch_size": 256,
            "gamma": 0.98,
        },
        "runs": [],
        "fuse1_early_stopped": False,
        "fuse1_note": "",
        "summary_by_arm": {},
        "total_wall_sec": 0.0,
    }

    for seed in SEEDS:
        for arm_cfg in ARMS:
            print(f"\n--- Running {arm_cfg['arm']} | seed={seed} ---", flush=True)
            res = train_one_arm(arm_cfg, seed)
            payload["runs"].append(res)
            payload["summary_by_arm"] = aggregate_runs(payload["runs"])
            payload["total_wall_sec"] = round(time.time() - t0, 2)
            save_atomic(payload)
            print(
                f"DONE {arm_cfg['arm']} s={seed} ({res['train_elapsed_sec']}s) | "
                f"S0_G27={res['summary']['S0_G27_end_sr_pct']:.1f}% | "
                f"PostShift_AUC={res['summary']['PostShift_S1_S3_auc_sr_pct']:.1f}% | "
                f"Fast_AUC={res['summary']['PostShift_Fast_auc_sr_pct']:.1f}% | "
                f"S3_Revive_Fast={res['summary']['S3_revive_fast_sr_pct']:.1f}%",
                flush=True,
            )

        # Fuse-1 check after Seed 0 completes all 9 arms
        if seed == 0:
            s0_runs = {r["arm"]: r["summary"] for r in payload["runs"] if r["seed"] == 0}
            ours_ps = s0_runs["A6_ours_msh_t2_sac"]["PostShift_S1_S3_auc_sr_pct"]
            best_base = max(
                s0_runs[k]["PostShift_S1_S3_auc_sr_pct"]
                for k in ("B0_uniform_lr3e4", "B1_uniform_lr1e3", "B2_uniform_lr1e4", "B3_veto1_short_window", "B4_veto1_oracle_flush", "B5_deer_global_err")
            )
            max_s0_end = max(v["S0_G27_end_sr_pct"] for v in s0_runs.values())
            print(
                f"\n[FUSE-1 Seed 0 Check] Ours_PostShift={ours_ps:.2f}% vs BestBase={best_base:.2f}% (delta={ours_ps-best_base:+.2f}pp) | max_S0_end={max_s0_end:.1f}%",
                flush=True,
            )
            if max_s0_end < 10.0:
                payload["fuse1_early_stopped"] = True
                payload["fuse1_note"] = f"Fuse-1 triggered: Stage 0 all arms < 10% (max={max_s0_end:.1f}%)"
                save_atomic(payload)
                break
            if ours_ps < best_base - 6.0:
                payload["fuse1_early_stopped"] = True
                payload["fuse1_note"] = f"Fuse-1 triggered after Seed 0: Ours ({ours_ps:.2f}%) trails BestBase ({best_base:.2f}%) by >6pp"
                save_atomic(payload)
                break

    payload["summary_by_arm"] = aggregate_runs(payload["runs"])
    payload["total_wall_sec"] = round(time.time() - t0, 2)
    save_atomic(payload)
    print("\n=== FINAL SUMMARY BY ARM ===", flush=True)
    print(json.dumps(payload["summary_by_arm"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
