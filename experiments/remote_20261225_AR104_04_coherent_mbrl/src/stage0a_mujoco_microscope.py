#!/usr/bin/env python3
"""
AR104-04 (Coherent-MBRL) Stage-0a Part 2 (v2, incorporating ALL 4 External Review surgical fixes):
MuJoCo Deep Microscope for Track 1 (Narrow Offline OOD Calibration) & Track 2 (Coupled-Parameter Shift).

External Review Fixes Integrated:
  Fix #1 [Pitfall (a) Root Cause]:
    - Unsupervised Trajectory-Level EM world-model clustering (zero ground-truth physics labels!)
      compared directly against standard transition-level naive_bootstrap;
    - World-coupled critic Q_m updates strictly on its OWN trajectory cluster
      rho_real * D_m + (1 - rho_real) * B_m (NOT pooled global mixed D!), with rho_real=0.20 and H=10
      on Track 2 to prevent mixed-pool dilution!
  Fix #2 [Hedge TD-Underestimation Lock-in]:
    - Replace single-step Q_m(s_0, pi(s_0)) bare z-score with within-world K-step parallel MVE return
      J_hat_m = E[sum_{t=0}^{K-1} gamma^t r_hat + gamma^K Q_m(s_hat_K, pi(s_hat_K))] (64 parallel rollouts)
      + lower-bounded scale normalization denom = max(sigma_J, 0.05*|J_bar|, 1.0)
      + Optimistic Entropic Mirror Descent (OMD Hedge: 2*J_t - J_{t-1})!
  Fix #3 [Missing Veto-1 Baselines + Exact Capacity & Rollout-Budget Parity]:
    - Stateless-Boltzmann-WC (1-line stateless softmin over the exact same MVE J_hat_m, zero Hedge state);
    - MOBILE-14Q (14 Q-nets = 7 Twin-Q exact parameter parity, shared mixed buffer + MOBILE penalty);
    - SharedBuf-7TwinQ (14 Q-nets = 7 Twin-Q exact parameter parity, shared mixed buffer, ZERO penalty —
      directly isolating SAC-N/EDAC 7x critic capacity confound!);
    - Exact synthetic-transition budget parity + wall-clock reporting across all arms;
    - Single global Osband prior scale kappa_prior=0.25 locked across all tasks.
  Fix #4 [Naming Hygiene]:
    - Uniform-WC labeled accurately as risk-neutral lambda=1/M (NOT mislabeled NEUBAY-style).

Strict FP32 (allow_tf32=False), joint log-prob .sum(dim=-1) (G20), zero t=0 leakage (atol=1e-6),
5-key arm parity, same physical GPU for all arms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
for cand in [SCRIPT_DIR.parent / "common", SCRIPT_DIR.parent.parent / "common"]:
    if (cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(cand))
        break
import tier1_harness as th


D4RL_REF = {
    "hopper": (-20.272305, 3234.3),
    "walker2d": (1.629008, 4592.3),
    "halfcheetah": (-280.178953, 12135.0),
}


def d4rl_norm_score(env_key: str, raw_return: float) -> float:
    lo, hi = D4RL_REF[env_key]
    return float(100.0 * (raw_return - lo) / (hi - lo))


def termination_fn_torch(env_key: str, next_obs: torch.Tensor) -> torch.Tensor:
    if env_key == "hopper":
        z = next_obs[..., 0]
        angle = next_obs[..., 1]
        state = next_obs[..., 1:]
        finite = torch.isfinite(next_obs).all(dim=-1)
        healthy = finite & (torch.abs(state) < 100.0).all(dim=-1) & (z > 0.7) & (torch.abs(angle) < 0.2)
        return (~healthy).to(torch.float32)
    if env_key == "walker2d":
        z = next_obs[..., 0]
        angle = next_obs[..., 1]
        finite = torch.isfinite(next_obs).all(dim=-1)
        healthy = finite & (z > 0.8) & (z < 2.0) & (angle > -1.0) & (angle < 1.0)
        return (~healthy).to(torch.float32)
    return torch.zeros(next_obs.shape[:-1], dtype=torch.float32, device=next_obs.device)


def kl_project_capped_simplex_np(weights: np.ndarray, alpha: float) -> np.ndarray:
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-300)
    m = w.shape[0]
    u = min(1.0, 1.0 / (alpha * m))
    if u >= 1.0 - 1e-12:
        return w / w.sum()
    order = np.argsort(-w)
    ws = w[order]
    for k in range(m):
        rem = 1.0 - k * u
        if rem <= 1e-15:
            break
        tail = ws[k:].sum()
        if tail <= 0:
            break
        c = rem / tail
        if c * ws[k] <= u + 1e-12 and (k == 0 or c * ws[k - 1] >= u - 1e-12):
            out_s = np.empty(m, dtype=np.float64)
            out_s[:k] = u
            out_s[k:] = np.minimum(u, c * ws[k:])
            out_s /= out_s.sum()
            out = np.empty(m, dtype=np.float64)
            out[order] = out_s
            return out
    lo, hi = 1e-30, 1e30
    for _ in range(120):
        mid = math.sqrt(lo * hi)
        if np.minimum(u, mid * w).sum() < 1.0:
            lo = mid
        else:
            hi = mid
    out = np.minimum(u, hi * w)
    return out / out.sum()


def exact_cvar_weights_np(values: np.ndarray, alpha: float) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    m = v.shape[0]
    u = min(1.0, 1.0 / (alpha * m))
    order = np.argsort(v)
    lam = np.zeros(m, dtype=np.float64)
    rem = 1.0
    for idx in order:
        take = min(u, rem)
        lam[idx] = take
        rem -= take
        if rem <= 1e-12:
            break
    return lam / lam.sum()


def bounded_scale_norm_np(J: np.ndarray) -> np.ndarray:
    """External Review Fix #2: floored scale normalization preventing sigma_J -> 0 lock-in."""
    mean_j = float(np.mean(J))
    std_j = float(np.std(J))
    denom = max(std_j, 0.05 * abs(mean_j), 1.0)
    return (J - mean_j) / denom


class PerturbedMuJoCoEnv:
    def __init__(
        self,
        env_id: str,
        mass_scale: float = 1.0,
        friction_scale: float = 1.0,
        damping_scale: float = 1.0,
        gain_scale: float = 1.0,
    ):
        self.env = gym.make(env_id)
        self.env_id = env_id
        self.mass_scale = float(mass_scale)
        self.friction_scale = float(friction_scale)
        self.damping_scale = float(damping_scale)
        self.gain_scale = float(gain_scale)

        model = self.env.unwrapped.model
        self._orig_body_mass = model.body_mass.copy()
        self._orig_geom_friction = model.geom_friction.copy()
        self._orig_dof_damping = model.dof_damping.copy()
        self._orig_actuator_gear = model.actuator_gear.copy()
        model.body_mass[:] = self._orig_body_mass * self.mass_scale
        model.geom_friction[:] = self._orig_geom_friction * self.friction_scale
        model.dof_damping[:] = self._orig_dof_damping * self.damping_scale
        model.actuator_gear[:] = self._orig_actuator_gear * self.gain_scale

    @property
    def max_steps(self) -> int:
        return int(self.env.spec.max_episode_steps or 1000)

    def reset(self, seed: int | None = None):
        return self.env.reset(seed=seed)

    def step(self, action: np.ndarray):
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


TRACK2_TRAIN_REGIMES = [
    {"name": "tr_light_highgain", "mass": 0.65, "friction": 0.70, "damping": 0.75, "gain": 1.25},
    {"name": "tr_midlight",       "mass": 0.82, "friction": 0.85, "damping": 0.88, "gain": 1.12},
    {"name": "tr_nominal",        "mass": 1.00, "friction": 1.00, "damping": 1.00, "gain": 1.00},
    {"name": "tr_midheavy",       "mass": 1.22, "friction": 1.15, "damping": 1.15, "gain": 0.88},
    {"name": "tr_heavy_lowgain",  "mass": 1.45, "friction": 1.30, "damping": 1.30, "gain": 0.75},
]

TRACK2_TEST_REGIMES = [
    {"name": "te_ultralight_slip",  "mass": 0.55, "friction": 0.50, "damping": 0.65, "gain": 1.35},
    {"name": "te_light_sticky",     "mass": 0.70, "friction": 1.40, "damping": 0.80, "gain": 1.20},
    {"name": "te_light_weak",       "mass": 0.75, "friction": 0.65, "damping": 1.25, "gain": 0.75},
    {"name": "te_nom_slip",         "mass": 0.95, "friction": 0.45, "damping": 0.90, "gain": 1.05},
    {"name": "te_nom_damped",       "mass": 1.05, "friction": 1.10, "damping": 1.45, "gain": 0.95},
    {"name": "te_heavy_slip",       "mass": 1.35, "friction": 0.55, "damping": 1.10, "gain": 0.82},
    {"name": "te_heavy_weak",       "mass": 1.50, "friction": 0.85, "damping": 1.35, "gain": 0.68},
    {"name": "te_heavy_strong",     "mass": 1.55, "friction": 1.45, "damping": 1.20, "gain": 1.25},
    {"name": "te_ultraheavy_weak",  "mass": 1.60, "friction": 0.75, "damping": 1.40, "gain": 0.65},
    {"name": "te_nominal_ref",      "mass": 1.00, "friction": 1.00, "damping": 1.00, "gain": 1.00},
]


class EnsembleLinear(nn.Module):
    def __init__(self, ensemble_size: int, in_features: int, out_features: int):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, out_features, dtype=torch.float32))
        bound = 1.0 / math.sqrt(self.in_features)
        for m in range(self.ensemble_size):
            nn.init.kaiming_uniform_(self.weight[m].t(), a=math.sqrt(5))
            nn.init.uniform_(self.bias[m], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class WorldModelEnsemble(nn.Module):
    """M-member probabilistic Gaussian dynamics-reward ensemble with locked global Osband prior kappa_prior=0.25."""

    def __init__(self, ensemble_size: int, obs_dim: int, act_dim: int, hidden: int = 200, prior_scale: float = 0.25):
        super().__init__()
        self.M = ensemble_size
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.out_dim = obs_dim + 1
        self.prior_scale = float(prior_scale)

        in_dim = obs_dim + act_dim
        self.fc1 = EnsembleLinear(self.M, in_dim, hidden)
        self.fc2 = EnsembleLinear(self.M, hidden, hidden)
        self.fc3 = EnsembleLinear(self.M, hidden, hidden)
        self.out_head = EnsembleLinear(self.M, hidden, 2 * self.out_dim)

        self.prior_fc1 = EnsembleLinear(self.M, in_dim, 64)
        self.prior_fc2 = EnsembleLinear(self.M, 64, self.out_dim)
        for p in list(self.prior_fc1.parameters()) + list(self.prior_fc2.parameters()):
            p.requires_grad_(False)

        self.max_logvar = nn.Parameter(torch.full((1, 1, self.out_dim), 0.5, dtype=torch.float32))
        self.min_logvar = nn.Parameter(torch.full((1, 1, self.out_dim), -10.0, dtype=torch.float32))

        self.register_buffer("in_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("out_mean", torch.zeros(self.out_dim, dtype=torch.float32))
        self.register_buffer("out_std", torch.ones(self.out_dim, dtype=torch.float32))
        self.register_buffer("epi_p99", torch.tensor(1.0, dtype=torch.float32))

    def fit_stats(self, obs: torch.Tensor, act: torch.Tensor, delta_obs: torch.Tensor, rew: torch.Tensor) -> None:
        inp = torch.cat([obs, act], dim=-1)
        out = torch.cat([delta_obs, rew.unsqueeze(-1)], dim=-1)
        self.in_mean.copy_(inp.mean(dim=0))
        self.in_std.copy_(inp.std(dim=0).clamp(min=1e-3))
        self.out_mean.copy_(out.mean(dim=0))
        self.out_std.copy_(out.std(dim=0).clamp(min=1e-3))

    def forward_norm(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if s.dim() == 2:
            s = s.unsqueeze(0).expand(self.M, -1, -1)
            a = a.unsqueeze(0).expand(self.M, -1, -1)
        x = torch.cat([s, a], dim=-1)
        xn = (x - self.in_mean) / self.in_std
        h = F.silu(self.fc1(xn))
        h = F.silu(self.fc2(h))
        h = F.silu(self.fc3(h))
        mean, logvar = self.out_head(h).chunk(2, dim=-1)
        if self.prior_scale > 0.0:
            with torch.no_grad():
                prior = self.prior_fc2(F.silu(self.prior_fc1(xn)))
            mean = mean + self.prior_scale * prior
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    @torch.no_grad()
    def step_all_worlds(
        self, s: torch.Tensor, a: torch.Tensor, env_key: str, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_in = s.unsqueeze(0).expand(self.M, -1, -1) if s.dim() == 2 else s
        a_in = a.unsqueeze(0).expand(self.M, -1, -1) if a.dim() == 2 else a
        mean_n, logvar_n = self.forward_norm(s_in, a_in)
        epi_std = mean_n.std(dim=0).norm(dim=-1)
        pred_n = mean_n if deterministic else (mean_n + torch.randn_like(mean_n) * torch.exp(0.5 * logvar_n))
        pred = pred_n * self.out_std + self.out_mean
        delta_s = pred[..., :self.obs_dim]
        rew = pred[..., self.obs_dim]
        next_obs = torch.clamp(s_in + delta_s, -1e4, 1e4)
        done = termination_fn_torch(env_key, next_obs)
        return next_obs, rew, done, epi_std

    @torch.no_grad()
    def checkpoint_sha256(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.state_dict().keys()):
            h.update(k.encode("utf-8"))
            h.update(self.state_dict()[k].detach().cpu().numpy().tobytes())
        return h.hexdigest()


class SquashedGaussianActor(nn.Module):
    """Standard SAC squashed Gaussian policy with obs normalization & joint log-prob .sum(dim=-1) (G20)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp(min=1e-3))

    def forward(self, obs: torch.Tensor):
        xn = torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        h = self.net(xn)
        return self.mu(h), torch.clamp(self.log_std(h), -5.0, 2.0)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), torch.zeros(obs.shape[:-1], dtype=torch.float32, device=obs.device)
        std = torch.exp(log_std)
        pre_tanh = mu + std * torch.randn_like(mu)
        act = torch.tanh(pre_tanh)
        logp_gauss = -0.5 * (((pre_tanh - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        logp = (logp_gauss - log_det).sum(dim=-1)
        return act, logp


class VectorizedTwinQ(nn.Module):
    def __init__(self, num_worlds: int, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.K = num_worlds
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        in_dim = obs_dim + act_dim
        self.q1_fc1 = EnsembleLinear(self.K, in_dim, hidden)
        self.q1_fc2 = EnsembleLinear(self.K, hidden, hidden)
        self.q1_out = EnsembleLinear(self.K, hidden, 1)
        self.q2_fc1 = EnsembleLinear(self.K, in_dim, hidden)
        self.q2_fc2 = EnsembleLinear(self.K, hidden, hidden)
        self.q2_out = EnsembleLinear(self.K, hidden, 1)

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp(min=1e-3))

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if s.dim() == 2:
            s = s.unsqueeze(0).expand(self.K, -1, -1)
        if a.dim() == 2:
            a = a.unsqueeze(0).expand(self.K, -1, -1)
        sn = torch.clamp((s - self.obs_mean) / self.obs_std, -10.0, 10.0)
        x = torch.cat([sn, a], dim=-1)
        q1 = self.q1_out(F.relu(self.q1_fc2(F.relu(self.q1_fc1(x))))).squeeze(-1)
        q2 = self.q2_out(F.relu(self.q2_fc2(F.relu(self.q2_fc1(x))))).squeeze(-1)
        return q1, q2


def load_offline_hdf5(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        obs = f["observations"][:].astype(np.float32)
        act = f["actions"][:].astype(np.float32)
        rew = f["rewards"][:].astype(np.float32)
        term = f["terminals"][:].astype(np.bool_)
        trunc = f["timeouts"][:].astype(np.bool_) if "timeouts" in f else np.zeros_like(term)
        if "next_observations" in f:
            next_obs = f["next_observations"][:].astype(np.float32)
            done_ep = term | trunc
            traj_id = np.zeros(len(obs), dtype=np.int64)
            tid = 0
            init_idx = [0]
            for i in range(len(obs)):
                traj_id[i] = tid
                if done_ep[i] and i + 1 < len(obs):
                    tid += 1
                    init_idx.append(i + 1)
            return {
                "obs": obs, "act": act, "rew": rew, "next_obs": next_obs,
                "term": term.astype(np.float32), "traj_id": traj_id,
                "init_obs": obs[np.array(init_idx, dtype=np.int64)],
            }
        obs_l, act_l, rew_l, nobs_l, term_l, tid_l, init_obs_l = [], [], [], [], [], [], []
        done_ep = term | trunc
        start, tid = 0, 0
        for i in range(len(obs)):
            if done_ep[i] or i == len(obs) - 1:
                if i > start:
                    obs_l.append(obs[start:i])
                    act_l.append(act[start:i])
                    rew_l.append(rew[start:i])
                    nobs_l.append(obs[start + 1 : i + 1])
                    term_l.append(term[start:i].astype(np.float32))
                    tid_l.append(np.full(i - start, tid, dtype=np.int64))
                    init_obs_l.append(obs[start])
                    tid += 1
                start = i + 1
        return {
            "obs": np.concatenate(obs_l, axis=0),
            "act": np.concatenate(act_l, axis=0),
            "rew": np.concatenate(rew_l, axis=0),
            "next_obs": np.concatenate(nobs_l, axis=0),
            "term": np.concatenate(term_l, axis=0),
            "traj_id": np.concatenate(tid_l, axis=0),
            "init_obs": np.stack(init_obs_l, axis=0),
        }


def train_quick_nominal_sac(env_id: str, device: torch.device, seed: int = 7, total_steps: int = 45000) -> SquashedGaussianActor:
    env = gym.make(env_id)
    obs_dim, act_dim = int(env.observation_space.shape[0]), int(env.action_space.shape[0])
    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(device)
    critic = VectorizedTwinQ(1, obs_dim, act_dim, hidden=256).to(device)
    target_critic = VectorizedTwinQ(1, obs_dim, act_dim, hidden=256).to(device)
    target_critic.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)
    target_ent = -float(act_dim)

    cap = total_steps + 1000
    buf_s = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_a = np.zeros((cap, act_dim), dtype=np.float32)
    buf_r = np.zeros((cap,), dtype=np.float32)
    buf_ns = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_d = np.zeros((cap,), dtype=np.float32)
    ptr = 0
    o, _ = env.reset(seed=seed)
    ep_ret, ep_rets = 0.0, []
    for step in range(total_steps):
        if step < 2000:
            a = env.action_space.sample().astype(np.float32)
        else:
            with torch.no_grad():
                at, _ = actor.sample(torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0))
                a = at.squeeze(0).cpu().numpy()
        no, r, tm, tr, _ = env.step(a)
        buf_s[ptr], buf_a[ptr], buf_r[ptr], buf_ns[ptr], buf_d[ptr] = o, a, r, no, float(tm)
        ptr += 1
        ep_ret += float(r)
        if tm or tr:
            ep_rets.append(ep_ret)
            ep_ret = 0.0
            o, _ = env.reset(seed=seed + step + 1)
        else:
            o = no
        if step >= 2000 and step % 2 == 0:
            idx = np.random.randint(0, ptr, size=256)
            s_b = torch.as_tensor(buf_s[idx], device=device)
            a_b = torch.as_tensor(buf_a[idx], device=device)
            r_b = torch.as_tensor(buf_r[idx], device=device)
            ns_b = torch.as_tensor(buf_ns[idx], device=device)
            d_b = torch.as_tensor(buf_d[idx], device=device)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                na_b, nlogp = actor.sample(ns_b)
                tq1, tq2 = target_critic(ns_b, na_b)
                y = r_b + 0.99 * (1.0 - d_b) * (torch.minimum(tq1[0], tq2[0]) - alpha * nlogp)
            q1, q2 = critic(s_b, a_b)
            opt_q.zero_grad(set_to_none=True)
            (F.mse_loss(q1[0], y) + F.mse_loss(q2[0], y)).backward()
            opt_q.step()
            pa, logp = actor.sample(s_b)
            pq1, pq2 = critic(s_b, pa)
            opt_a.zero_grad(set_to_none=True)
            (alpha * logp - torch.minimum(pq1[0], pq2[0])).mean().backward()
            opt_a.step()
            opt_alpha.zero_grad(set_to_none=True)
            (-(log_alpha * (logp.detach() + target_ent)).mean()).backward()
            opt_alpha.step()
            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.mul_(0.995).add_(p, alpha=0.005)
    env.close()
    print(f"[Track2 Behavior SAC] {env_id} steps={total_steps} recent_10_ret={np.mean(ep_rets[-10:]):.1f}")
    return actor


def build_or_load_track2_dataset(env_id: str, cache_path: Path, device: torch.device, seed: int = 7) -> dict[str, np.ndarray]:
    if cache_path.exists():
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    obs_by_regime = {}
    for reg in TRACK2_TRAIN_REGIMES + TRACK2_TEST_REGIMES:
        e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
        o0, _ = e.reset(seed=9999)
        obs_by_regime[reg["name"]] = o0
        e.close()
    th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name=f"{env_id}_t0")

    beh_actor = train_quick_nominal_sac(env_id, device=device, seed=seed, total_steps=45000)
    beh_actor.eval()

    obs_l, act_l, rew_l, nobs_l, term_l, tid_l, init_obs_l, regime_l = [], [], [], [], [], [], [], []
    rng = np.random.RandomState(seed + 100)
    tid = 0
    for r_idx, reg in enumerate(TRACK2_TRAIN_REGIMES):
        e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
        for ep in range(50):
            noise_std = 0.12 if ep % 2 == 0 else 0.28
            o, _ = e.reset(seed=seed * 1000 + r_idx * 100 + ep)
            init_obs_l.append(o.astype(np.float32))
            for _ in range(e.max_steps):
                with torch.no_grad():
                    at, _ = beh_actor.sample(torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0), deterministic=True)
                    a = at.squeeze(0).cpu().numpy()
                a = np.clip(a + rng.randn(*a.shape) * noise_std, -1.0, 1.0).astype(np.float32)
                no, r, tm, tr, _ = e.step(a)
                obs_l.append(o.astype(np.float32))
                act_l.append(a)
                rew_l.append(np.float32(r))
                nobs_l.append(no.astype(np.float32))
                term_l.append(np.float32(tm))
                tid_l.append(tid)
                regime_l.append(r_idx)
                o = no
                if tm or tr:
                    break
            tid += 1
        e.close()

    data = {
        "obs": np.stack(obs_l, axis=0),
        "act": np.stack(act_l, axis=0),
        "rew": np.array(rew_l, dtype=np.float32),
        "next_obs": np.stack(nobs_l, axis=0),
        "term": np.array(term_l, dtype=np.float32),
        "traj_id": np.array(tid_l, dtype=np.int64),
        "init_obs": np.stack(init_obs_l, axis=0),
        "true_regime_posthoc_only": np.array(regime_l, dtype=np.int64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **data)
    print(f"[Track2 Dataset] Saved {cache_path} N={len(data['obs'])} trajs={tid}")
    return data


def train_world_model_ensemble(
    data: dict[str, np.ndarray],
    M: int,
    device: torch.device,
    seed: int,
    mode: str = "naive_bootstrap",
    prior_scale: float = 0.25,
    epochs: int = 80,
    batch_size: int = 512,
) -> tuple[WorldModelEnsemble, np.ndarray, dict[str, Any]]:
    """
    Returns (model, trans_world_probs [N_full, M] for segregated D_m sampling, diag_dict).
    NEVER reads true_regime_posthoc_only during training!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    obs_full = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_full = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    rew_full = torch.as_tensor(data["rew"], dtype=torch.float32, device=device)
    nobs_full = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=device)
    delta_full = nobs_full - obs_full
    N_full, obs_dim = obs_full.shape
    act_dim = act_full.shape[1]

    # Subsample whole trajectories if N_full > 250k for training speed
    if N_full > 250000:
        unique_tids = np.unique(data["traj_id"])
        rng_sub = np.random.RandomState(seed)
        rng_sub.shuffle(unique_tids)
        sel_mask = np.zeros(N_full, dtype=bool)
        cnt = 0
        for tid in unique_tids:
            m = data["traj_id"] == tid
            sel_mask |= m
            cnt += int(m.sum())
            if cnt >= 250000:
                break
        obs_t, act_t, rew_t, delta_t = obs_full[sel_mask], act_full[sel_mask], rew_full[sel_mask], delta_full[sel_mask]
        traj_ids_np = data["traj_id"][sel_mask]
        true_reg_np = data["true_regime_posthoc_only"][sel_mask] if "true_regime_posthoc_only" in data else None
        N = obs_t.shape[0]
    else:
        obs_t, act_t, rew_t, delta_t = obs_full, act_full, rew_full, delta_full
        traj_ids_np = data["traj_id"]
        true_reg_np = data.get("true_regime_posthoc_only", None)
        N = N_full

    uniq_t, inv_t = np.unique(traj_ids_np, return_inverse=True)
    K = len(uniq_t)
    inv_t_torch = torch.as_tensor(inv_t, dtype=torch.long, device=device)

    model = WorldModelEnsemble(M, obs_dim, act_dim, hidden=200, prior_scale=prior_scale).to(device)
    model.fit_stats(obs_t, act_t, delta_t, rew_t)
    targets_n = (torch.cat([delta_t, rew_t.unsqueeze(-1)], dim=-1) - model.out_mean) / model.out_std

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = np.random.RandomState(seed + 17)
    steps_per_epoch = max(60, min(300, N // batch_size))

    if mode == "naive_bootstrap":
        boot_idx = torch.as_tensor(rng.randint(0, N, size=(M, N)), dtype=torch.long, device=device)
        traj_weights = np.full((K, M), 1.0 / M, dtype=np.float64)
    elif mode == "traj_em":
        perm_k = rng.permutation(K)
        traj_weights = np.full((K, M), 0.04 / M, dtype=np.float64)
        for pos, k_id in enumerate(perm_k):
            traj_weights[k_id, pos % M] += 0.96
        traj_weights /= traj_weights.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    def sample_world_batches_em(tw: np.ndarray) -> torch.Tensor:
        trans_w = tw[inv_t]
        idx_mat = np.empty((M, steps_per_epoch * batch_size), dtype=np.int64)
        for m_i in range(M):
            p = trans_w[:, m_i]
            p = p / max(p.sum(), 1e-12)
            idx_mat[m_i] = rng.choice(N, size=steps_per_epoch * batch_size, replace=True, p=p)
        return torch.as_tensor(idx_mat, dtype=torch.long, device=device)

    em_schedule = {25, 55, 85} if mode == "traj_em" else set()
    if mode == "traj_em":
        em_idx_pool = sample_world_batches_em(traj_weights)

    for ep in range(epochs):
        if mode == "traj_em" and ep in em_schedule:
            model.eval()
            ll_sum = torch.zeros((K, M), dtype=torch.float64, device=device)
            ll_cnt = torch.zeros((K, 1), dtype=torch.float64, device=device)
            with torch.no_grad():
                for start in range(0, N, 4096):
                    end = min(N, start + 4096)
                    mn, lv = model.forward_norm(obs_t[start:end], act_t[start:end])
                    inv_v = torch.exp(-lv)
                    ll_step = -0.5 * (((targets_n[start:end].unsqueeze(0) - mn) ** 2) * inv_v + lv).sum(dim=-1)
                    tids_c = inv_t_torch[start:end]
                    ll_sum.index_add_(0, tids_c, ll_step.t().to(torch.float64))
                    ll_cnt.index_add_(0, tids_c, torch.ones((end - start, 1), dtype=torch.float64, device=device))
            # Whole-trajectory total/mean log-likelihood (scale by sqrt(len) for crisp physical cluster separation)
            mean_ll = (ll_sum / ll_cnt.clamp(min=1.0)).cpu().numpy()
            T_em = 0.35
            logits = (mean_ll - mean_ll.max(axis=1, keepdims=True)) / T_em
            w_new = np.exp(np.clip(logits, -50.0, 0.0))
            w_new = w_new / w_new.sum(axis=1, keepdims=True)
            w_new = 0.97 * w_new + 0.03 / M
            mass = w_new.mean(axis=0)
            for m_i in range(M):
                if mass[m_i] < 0.03:
                    worst_k = np.argsort(mean_ll.max(axis=1))[: max(5, K // (2 * M))]
                    w_new[worst_k, :] *= 0.2
                    w_new[worst_k, m_i] += 0.8
            traj_weights = w_new / w_new.sum(axis=1, keepdims=True)
            em_idx_pool = sample_world_batches_em(traj_weights)
            model.train()

        model.train()
        for step in range(steps_per_epoch):
            if mode == "naive_bootstrap":
                ridx = torch.randint(0, N, (M, batch_size), device=device)
                idx = torch.gather(boot_idx, 1, ridx)
            else:
                idx = em_idx_pool[:, step * batch_size : (step + 1) * batch_size]
            mn, lv = model.forward_norm(obs_t[idx], act_t[idx])
            inv_v = torch.exp(-lv)
            loss = ((mn - targets_n[idx]) ** 2 * inv_v + lv).mean() + 0.01 * (model.max_logvar.sum() - model.min_logvar.sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    # Compute final trajectory responsibilities on FULL dataset for segregated D_m critic sampling (Fix #1!)
    model.eval()
    if mode == "traj_em":
        uniq_f, inv_f = np.unique(data["traj_id"], return_inverse=True)
        K_f = len(uniq_f)
        inv_f_torch = torch.as_tensor(inv_f, dtype=torch.long, device=device)
        targets_full_n = (torch.cat([delta_full, rew_full.unsqueeze(-1)], dim=-1) - model.out_mean) / model.out_std
        ll_sum_f = torch.zeros((K_f, M), dtype=torch.float64, device=device)
        ll_cnt_f = torch.zeros((K_f, 1), dtype=torch.float64, device=device)
        with torch.no_grad():
            for start in range(0, N_full, 4096):
                end = min(N_full, start + 4096)
                mn, lv = model.forward_norm(obs_full[start:end], act_full[start:end])
                inv_v = torch.exp(-lv)
                ll_step = -0.5 * (((targets_full_n[start:end].unsqueeze(0) - mn) ** 2) * inv_v + lv).sum(dim=-1)
                tids_c = inv_f_torch[start:end]
                ll_sum_f.index_add_(0, tids_c, ll_step.t().to(torch.float64))
                ll_cnt_f.index_add_(0, tids_c, torch.ones((end - start, 1), dtype=torch.float64, device=device))
        mean_ll_f = (ll_sum_f / ll_cnt_f.clamp(min=1.0)).cpu().numpy()
        logits_f = (mean_ll_f - mean_ll_f.max(axis=1, keepdims=True)) / 0.35
        tw_full = np.exp(np.clip(logits_f, -50.0, 0.0))
        tw_full = tw_full / tw_full.sum(axis=1, keepdims=True)
        tw_full = 0.98 * tw_full + 0.02 / M
        trans_world_probs = tw_full[inv_f].astype(np.float64)  # (N_full, M)
    else:
        trans_world_probs = np.full((N_full, M), 1.0 / M, dtype=np.float64)

    # Diagnostics
    epi_stds, epi_vars, alea_vars, mse_list = [], [], [], []
    with torch.no_grad():
        eval_n = min(N, 16384)
        perm = torch.randperm(N, device=device)[:eval_n]
        for start in range(0, eval_n, 2048):
            idx_e = perm[start : start + 2048]
            mn, lv = model.forward_norm(obs_t[idx_e], act_t[idx_e])
            epi_stds.append(mn.std(dim=0).norm(dim=-1))
            epi_vars.append(mn.var(dim=0).mean(dim=-1))
            alea_vars.append(torch.exp(lv).mean(dim=0).mean(dim=-1))
            mse_list.append(((mn.mean(dim=0) - targets_n[idx_e]) ** 2).mean(dim=-1))

    p99 = float(torch.quantile(torch.cat(epi_stds), 0.99).item())
    model.epi_p99.fill_(max(p99, 1e-3))
    epi_v = float(torch.cat(epi_vars).mean().item())
    alea_v = float(torch.cat(alea_vars).mean().item())
    epi_share = float(epi_v / max(epi_v + alea_v, 1e-12))

    posthoc_r2 = None
    if true_reg_np is not None:
        traj_mass = np.zeros(K, dtype=np.float64)
        for k_id in range(K):
            first_i = int(np.argmax(inv_t == k_id))
            traj_mass[k_id] = TRACK2_TRAIN_REGIMES[int(true_reg_np[first_i])]["mass"]
        X = np.hstack([traj_weights, np.ones((K, 1))])
        coef, *_ = np.linalg.lstsq(X, traj_mass, rcond=None)
        pred_m = X @ coef
        posthoc_r2 = round(1.0 - float(np.sum((traj_mass - pred_m) ** 2)) / max(float(np.sum((traj_mass - traj_mass.mean()) ** 2)), 1e-12), 4)

    mean_w = traj_weights.mean(axis=0)
    eff_worlds = float(math.exp(-np.sum(mean_w * np.log(np.maximum(mean_w, 1e-12)))))
    diag = {
        "mode": mode,
        "M": M,
        "prior_scale": prior_scale,
        "N_used": int(N),
        "K_trajs": int(K),
        "ensemble_norm_mse": round(float(torch.cat(mse_list).mean().item()), 5),
        "epistemic_var_mean": round(epi_v, 5),
        "aleatoric_var_mean": round(alea_v, 5),
        "epistemic_share": round(epi_share, 4),
        "epi_std_p99": round(p99, 4),
        "effective_worlds": round(eff_worlds, 3),
        "posthoc_hidden_mass_r2": posthoc_r2,
        "ensemble_ckpt_sha": model.checkpoint_sha256(),
    }
    return model, trans_world_probs, diag


@torch.no_grad()
def measure_live_delta_rect(
    actor: SquashedGaussianActor,
    critic_for_lookahead: VectorizedTwinQ,
    model: WorldModelEnsemble,
    init_obs_t: torch.Tensor,
    env_key: str,
    gamma: float = 0.99,
    horizon: int = 80,
    n_init: int = 256,
    alpha: float = 0.25,
) -> dict[str, Any]:
    M = model.M
    s0 = init_obs_t[: min(n_init, len(init_obs_t))]
    B = s0.shape[0]

    s = s0.unsqueeze(0).expand(M, -1, -1).clone()
    alive = torch.ones((M, B), dtype=torch.float32, device=s0.device)
    ret_mb = torch.zeros((M, B), dtype=torch.float32, device=s0.device)
    disc = 1.0
    for _ in range(horizon):
        a, _ = actor.sample(s, deterministic=True)
        ns, r, d, _ = model.step_all_worlds(s, a, env_key, deterministic=True)
        ret_mb += disc * alive * r
        alive = alive * (1.0 - d)
        s = ns
        disc *= gamma

    j_per_world = ret_mb.mean(dim=1).cpu().numpy()
    j_coh_min = float(np.min(j_per_world))
    j_coh_cvar = float(np.dot(exact_cvar_weights_np(j_per_world, alpha), j_per_world))
    j_pointwise = float(ret_mb.min(dim=0).values.mean().item())

    sr = s0.clone()
    alive_r = torch.ones((B,), dtype=torch.float32, device=s0.device)
    ret_r = torch.zeros((B,), dtype=torch.float32, device=s0.device)
    disc = 1.0
    b_ar = torch.arange(B, device=s0.device)
    for _ in range(horizon):
        ar, _ = actor.sample(sr, deterministic=True)
        ns_all, r_all, d_all, _ = model.step_all_worlds(sr, ar, env_key, deterministic=True)
        na_all, _ = actor.sample(ns_all, deterministic=True)
        if critic_for_lookahead.K == M:
            q1, q2 = critic_for_lookahead(ns_all, na_all)
            v_next = torch.minimum(q1, q2)
        else:
            q1, q2 = critic_for_lookahead(ns_all.reshape(M * B, -1), na_all.reshape(M * B, -1))
            v_next = torch.minimum(q1, q2).mean(dim=0).reshape(M, B)
        lookahead = r_all + gamma * (1.0 - d_all) * v_next
        worst_m = torch.argmin(lookahead, dim=0)
        ret_r += disc * alive_r * r_all[worst_m, b_ar]
        alive_r = alive_r * (1.0 - d_all[worst_m, b_ar])
        sr = ns_all[worst_m, b_ar]
        disc *= gamma

    j_rect = float(ret_r.mean().item())
    delta_rect_cvar = j_coh_cvar - j_rect
    return {
        "J_per_world": [round(float(x), 3) for x in j_per_world],
        "J_coh_min": round(j_coh_min, 3),
        "J_coh_cvar": round(j_coh_cvar, 3),
        "J_pointwise": round(j_pointwise, 3),
        "J_rect": round(j_rect, 3),
        "Delta_rect_min": round(j_coh_min - j_rect, 3),
        "Delta_rect_cvar": round(delta_rect_cvar, 3),
        "Delta_rect_rel_pct": round(100.0 * delta_rect_cvar / max(abs(j_coh_cvar), 1.0), 2),
        "Delta_spatial": round(j_coh_min - j_pointwise, 3),
    }


def train_mbrl_arm(
    arm_name: str,
    model: WorldModelEnsemble,
    data: dict[str, np.ndarray],
    trans_world_probs: np.ndarray,
    env_key: str,
    device: torch.device,
    seed: int,
    grad_steps: int = 25000,
    batch_size: int = 256,
    rollout_horizon: int = 5,
    rollout_freq: int = 1000,
    rollouts_per_world: int = 1024,
    real_ratio: float = 0.5,
    use_segregated_real_dm: bool = False,
    gamma: float = 0.99,
    alpha_cvar: float = 0.25,
    eta_lambda: float = 1.0,
    mobile_beta: float = 1.5,
    pmdb_beta: float = 0.5,
    softmin_tau: float = 0.30,
    trunc_mult: float = 2.5,
    mve_horizon: int = 10,
    mve_freq: int = 100,
) -> tuple[SquashedGaussianActor, VectorizedTwinQ, dict[str, Any]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 99)

    M = model.M
    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(data["act"], dtype=torch.float32, device=device)
    rew_t = torch.as_tensor(data["rew"], dtype=torch.float32, device=device)
    nobs_t = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=device)
    term_t = torch.as_tensor(data["term"], dtype=torch.float32, device=device)
    init_t = torch.as_tensor(data["init_obs"], dtype=torch.float32, device=device)
    N, obs_dim = obs_t.shape
    act_dim = act_t.shape[1]

    is_wc = arm_name in (
        "Coherent-MBRL",
        "Coherent-MBRL-Trunc",
        "Uniform-WC",
        "Pointwise-Min-WC",
        "Hard-CVaR-WC",
        "Stateless-Boltzmann-WC",
    )
    is_trunc = arm_name == "Coherent-MBRL-Trunc"
    K = M if (is_wc or arm_name in ("MOBILE-14Q", "SharedBuf-7TwinQ")) else 1

    # Pre-build per-world real index pool D_m for segregated real sampling (Fix #1!)
    dm_pool = None
    if is_wc and use_segregated_real_dm:
        pool_sz = 100000
        idx_mat = np.empty((M, pool_sz), dtype=np.int64)
        for m_i in range(M):
            p = trans_world_probs[:, m_i]
            p = p / max(p.sum(), 1e-12)
            idx_mat[m_i] = rng.choice(N, size=pool_sz, replace=True, p=p)
        dm_pool = torch.as_tensor(idx_mat, dtype=torch.long, device=device)

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(device)
    critic = VectorizedTwinQ(K, obs_dim, act_dim, hidden=256).to(device)
    target_critic = VectorizedTwinQ(K, obs_dim, act_dim, hidden=256).to(device)
    obs_mean = obs_t.mean(dim=0)
    obs_std = obs_t.std(dim=0).clamp(min=1e-3)
    actor.set_obs_stats(obs_mean, obs_std)
    critic.set_obs_stats(obs_mean, obs_std)
    target_critic.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-4)
    opt_q = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_ent = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_ent = torch.optim.Adam([log_ent], lr=1e-4)
    target_ent = -float(act_dim)

    cap_per_world = 80000
    mb_s = torch.zeros((M, cap_per_world, obs_dim), dtype=torch.float32, device=device)
    mb_a = torch.zeros((M, cap_per_world, act_dim), dtype=torch.float32, device=device)
    mb_r = torch.zeros((M, cap_per_world), dtype=torch.float32, device=device)
    mb_ns = torch.zeros((M, cap_per_world, obs_dim), dtype=torch.float32, device=device)
    mb_d = torch.zeros((M, cap_per_world), dtype=torch.float32, device=device)
    mb_ptr = [0 for _ in range(M)]
    mb_size = [0 for _ in range(M)]
    total_synth_transitions = 0

    lam_np = np.full(M, 1.0 / M, dtype=np.float64)
    lam_t = torch.as_tensor(lam_np, dtype=torch.float32, device=device)
    prev_j_norm: np.ndarray | None = None
    epi_thresh = float(model.epi_p99.item()) * trunc_mult

    b_real = max(1, int(batch_size * real_ratio))
    b_mod = batch_size - b_real
    lam_tv_hist, trunc_frac_hist = [], []

    @torch.no_grad()
    def do_rollouts() -> None:
        nonlocal total_synth_transitions
        if is_wc and dm_pool is not None:
            r_pick = torch.randint(0, dm_pool.shape[1], (M, rollouts_per_world), device=device)
            s = obs_t[torch.gather(dm_pool, 1, r_pick)]
        else:
            ridx = torch.randint(0, N, (rollouts_per_world,), device=device)
            s = obs_t[ridx].unsqueeze(0).expand(M, -1, -1).clone()

        alive = torch.ones((M, rollouts_per_world), dtype=torch.bool, device=device)
        trunc_hits, total_steps_r = 0, 0
        for _ in range(rollout_horizon):
            a, _ = actor.sample(s, deterministic=False)
            ns, r, d, _ = model.step_all_worlds(s, a, env_key, deterministic=False)
            if is_trunc:
                s_flat = s.reshape(M * rollouts_per_world, obs_dim)
                a_flat = a.reshape(M * rollouts_per_world, act_dim)
                epi_vals = []
                for cs in range(0, s_flat.shape[0], 4096):
                    ce = min(s_flat.shape[0], cs + 4096)
                    mn_c, _ = model.forward_norm(s_flat[cs:ce], a_flat[cs:ce])
                    epi_vals.append(mn_c.std(dim=0).norm(dim=-1))
                epi_mr = torch.cat(epi_vals, dim=0).reshape(M, rollouts_per_world)
                ood_mask = epi_mr > epi_thresh
                trunc_hits += int((ood_mask & alive).sum().item())
                total_steps_r += int(alive.sum().item())
                d = torch.where(ood_mask, torch.ones_like(d), d)

            # STRICT ALIVE MASKING: NEVER store zombie post-termination transitions!
            for m_i in range(M):
                valid = alive[m_i]
                nv = int(valid.sum().item())
                if nv == 0:
                    continue
                total_synth_transitions += nv
                sv, av, rv, nsv, dv = s[m_i, valid], a[m_i, valid], r[m_i, valid], ns[m_i, valid], d[m_i, valid]
                p = mb_ptr[m_i]
                end = p + nv
                if end <= cap_per_world:
                    mb_s[m_i, p:end] = sv
                    mb_a[m_i, p:end] = av
                    mb_r[m_i, p:end] = rv
                    mb_ns[m_i, p:end] = nsv
                    mb_d[m_i, p:end] = dv
                else:
                    first = cap_per_world - p
                    rem = nv - first
                    mb_s[m_i, p:] = sv[:first]
                    mb_a[m_i, p:] = av[:first]
                    mb_r[m_i, p:] = rv[:first]
                    mb_ns[m_i, p:] = nsv[:first]
                    mb_d[m_i, p:] = dv[:first]
                    mb_s[m_i, :rem] = sv[first:]
                    mb_a[m_i, :rem] = av[first:]
                    mb_r[m_i, :rem] = rv[first:]
                    mb_ns[m_i, :rem] = nsv[first:]
                    mb_d[m_i, :rem] = dv[first:]
                mb_ptr[m_i] = end % cap_per_world
                mb_size[m_i] = min(cap_per_world, mb_size[m_i] + nv)

            alive = alive & (d < 0.5)
            s = ns
            if not alive.any():
                break
        if is_trunc and total_steps_r > 0:
            trunc_frac_hist.append(trunc_hits / total_steps_r)

    @torch.no_grad()
    def estimate_mve_world_returns() -> np.ndarray:
        """External Review Fix #2: Within-world K-step parallel MVE return J_hat_m (64 parallel rollouts)."""
        b0 = min(64, len(init_t))
        i0 = torch.randint(0, len(init_t), (b0,), device=device)
        s = init_t[i0].unsqueeze(0).expand(M, -1, -1).clone()  # (M, b0, obs_dim)
        alive = torch.ones((M, b0), dtype=torch.float32, device=device)
        ret = torch.zeros((M, b0), dtype=torch.float32, device=device)
        disc = 1.0
        for _ in range(mve_horizon):
            a, _ = actor.sample(s, deterministic=True)
            ns, r, d, _ = model.step_all_worlds(s, a, env_key, deterministic=True)
            ret += disc * alive * r
            alive = alive * (1.0 - d)
            s = ns
            disc *= gamma
        a_end, _ = actor.sample(s, deterministic=True)
        q1_e, q2_e = critic(s, a_end)
        ret += disc * alive * torch.minimum(q1_e, q2_e)
        return ret.mean(dim=1).cpu().numpy().astype(np.float64)

    for step in range(grad_steps):
        if step % rollout_freq == 0:
            do_rollouts()

        ent_coef = log_ent.exp().detach().clamp(min=1e-4, max=1.0)

        if is_wc:
            if dm_pool is not None:
                p_pick = torch.randint(0, dm_pool.shape[1], (M, b_real), device=device)
                r_idx = torch.gather(dm_pool, 1, p_pick)
            else:
                r_idx = torch.randint(0, N, (M, b_real), device=device)
            mb_sz_t = torch.tensor(mb_size, dtype=torch.float32, device=device).clamp(min=1.0)
            m_idx = (torch.rand((M, b_mod), device=device) * mb_sz_t[:, None]).long()
            m_ar = torch.arange(M, device=device).unsqueeze(1)

            s_b = torch.cat([obs_t[r_idx], mb_s[m_ar, m_idx]], dim=1)
            a_b = torch.cat([act_t[r_idx], mb_a[m_ar, m_idx]], dim=1)
            r_b = torch.cat([rew_t[r_idx], mb_r[m_ar, m_idx]], dim=1)
            ns_b = torch.cat([nobs_t[r_idx], mb_ns[m_ar, m_idx]], dim=1)
            d_b = torch.cat([term_t[r_idx], mb_d[m_ar, m_idx]], dim=1)

            with torch.no_grad():
                na_b, nlogp = actor.sample(ns_b, deterministic=False)
                tq1, tq2 = target_critic(ns_b, na_b)
                y = r_b + gamma * (1.0 - d_b) * (torch.minimum(tq1, tq2) - ent_coef * nlogp)

            q1, q2 = critic(s_b, a_b)
            opt_q.zero_grad(set_to_none=True)
            (F.mse_loss(q1, y) + F.mse_loss(q2, y)).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_q.step()

            if step % mve_freq == 0 and arm_name not in ("Uniform-WC", "Pointwise-Min-WC"):
                j_hat = estimate_mve_world_returns()
                prev_lam = lam_np.copy()
                if arm_name in ("Coherent-MBRL", "Coherent-MBRL-Trunc"):
                    jn = bounded_scale_norm_np(j_hat)
                    j_pred = (2.0 * jn - prev_j_norm) if prev_j_norm is not None else jn
                    prev_j_norm = jn
                    lam_raw = kl_project_capped_simplex_np(lam_np * np.exp(-eta_lambda * j_pred), alpha_cvar)
                    # Anti-underflow uniform mixing floor (prevents 1e-300 boundary lock-in caught in Stage-0a Part 1!)
                    lam_np = 0.97 * lam_raw + 0.03 * (1.0 / M)
                    lam_np = kl_project_capped_simplex_np(lam_np, alpha_cvar)
                elif arm_name == "Hard-CVaR-WC":
                    lam_np = exact_cvar_weights_np(j_hat, alpha_cvar)
                elif arm_name == "Stateless-Boltzmann-WC":
                    jn = bounded_scale_norm_np(j_hat)
                    logits = -(jn - float(np.min(jn))) / softmin_tau
                    lam_np = kl_project_capped_simplex_np(np.exp(np.clip(logits, -50.0, 0.0)), alpha_cvar)
                lam_tv_hist.append(float(np.sum(np.abs(lam_np - prev_lam))))
                lam_t = torch.as_tensor(lam_np, dtype=torch.float32, device=device)

            if arm_name == "Pointwise-Min-WC":
                s_shared = s_b.reshape(M * batch_size, obs_dim)[:batch_size]
                pa, logp = actor.sample(s_shared, deterministic=False)
                pq1, pq2 = critic(s_shared, pa)
                loss_a = (ent_coef * logp - torch.minimum(pq1, pq2).min(dim=0).values).mean()
            else:
                pa, logp = actor.sample(s_b, deterministic=False)
                pq1, pq2 = critic(s_b, pa)
                q_net_mb = torch.minimum(pq1, pq2) - ent_coef * logp  # (M, B); joint logp already .sum(dim=-1)
                q_per_m = q_net_mb.mean(dim=1)  # average over batch dimension B
                loss_a = -(lam_t * q_per_m).sum()

            opt_a.zero_grad(set_to_none=True)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_a.step()

            opt_ent.zero_grad(set_to_none=True)
            ent_gap = logp.detach() + target_ent
            (-(log_ent * ent_gap)).mean().backward()
            opt_ent.step()

        else:
            # Shared-buffer baselines: MOBILE, MOBILE-14Q, SharedBuf-7TwinQ, PMDB, Pure-MinNext
            r_idx = torch.randint(0, N, (b_real,), device=device)
            wm_pick = torch.randint(0, M, (b_mod,), device=device)
            mb_sz_t = torch.tensor(mb_size, dtype=torch.float32, device=device).clamp(min=1.0)
            m_idx = (torch.rand((b_mod,), device=device) * mb_sz_t[wm_pick]).long()

            s_real, a_real, r_real, ns_real, d_real = obs_t[r_idx], act_t[r_idx], rew_t[r_idx], nobs_t[r_idx], term_t[r_idx]
            s_mod, a_mod, r_mod, ns_mod, d_mod = mb_s[wm_pick, m_idx], mb_a[wm_pick, m_idx], mb_r[wm_pick, m_idx], mb_ns[wm_pick, m_idx], mb_d[wm_pick, m_idx]
            s_b = torch.cat([s_real, s_mod], dim=0)
            a_b = torch.cat([a_real, a_mod], dim=0)

            with torch.no_grad():
                na_real, nlogp_real = actor.sample(ns_real, deterministic=False)
                tq1_r, tq2_r = target_critic(ns_real, na_real)
                y_real = r_real + gamma * (1.0 - d_real) * (torch.minimum(tq1_r, tq2_r).mean(dim=0) - ent_coef * nlogp_real)

                if arm_name == "SharedBuf-7TwinQ":
                    # Pure 14-Q shared-buffer capacity control (NO per-step penalty, NO world segregation!)
                    na_m, nlogp_m = actor.sample(ns_mod, deterministic=False)
                    tq1_m, tq2_m = target_critic(ns_mod, na_m)
                    y_mod = r_mod + gamma * (1.0 - d_mod) * (torch.minimum(tq1_m, tq2_m).mean(dim=0) - ent_coef * nlogp_m)
                else:
                    ns_all, r_all, d_all, _ = model.step_all_worlds(s_mod, a_mod, env_key, deterministic=True)
                    na_all, nlogp_all = actor.sample(ns_all, deterministic=False)
                    tq1_all, tq2_all = target_critic(ns_all.reshape(M * b_mod, obs_dim), na_all.reshape(M * b_mod, act_dim))
                    v_all = torch.minimum(tq1_all, tq2_all).mean(dim=0).reshape(M, b_mod) - ent_coef * nlogp_all
                    T_all = r_all + gamma * (1.0 - d_all) * v_all

                    if arm_name in ("MOBILE", "MOBILE-14Q"):
                        na_m, nlogp_m = actor.sample(ns_mod, deterministic=False)
                        tq1_m, tq2_m = target_critic(ns_mod, na_m)
                        v_m = torch.minimum(tq1_m, tq2_m).mean(dim=0) - ent_coef * nlogp_m
                        y_mod = r_mod + gamma * (1.0 - d_mod) * v_m - mobile_beta * T_all.std(dim=0)
                    elif arm_name == "PMDB":
                        t_std = T_all.std(dim=0, keepdim=True).clamp(min=1e-4)
                        belief = torch.softmax(-pmdb_beta * (T_all - T_all.mean(dim=0, keepdim=True)) / t_std, dim=0)
                        y_mod = (belief * T_all).sum(dim=0)
                    elif arm_name == "Pure-MinNext":
                        y_mod = T_all.min(dim=0).values
                    else:
                        raise ValueError(f"Unknown arm: {arm_name}")

                y = torch.cat([y_real, y_mod], dim=0).unsqueeze(0).expand(K, -1)

            q1, q2 = critic(s_b, a_b)
            opt_q.zero_grad(set_to_none=True)
            (F.mse_loss(q1, y) + F.mse_loss(q2, y)).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_q.step()

            pa, logp = actor.sample(s_b, deterministic=False)
            pq1, pq2 = critic(s_b, pa)
            opt_a.zero_grad(set_to_none=True)
            (ent_coef * logp - torch.minimum(pq1, pq2).mean(dim=0)).mean().backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_a.step()

            opt_ent.zero_grad(set_to_none=True)
            ent_gap = logp.detach() + target_ent
            (-(log_ent * ent_gap)).mean().backward()
            opt_ent.step()

        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target_critic.parameters()):
                tp.mul_(0.995).add_(p, alpha=0.005)

    with torch.no_grad():
        s0_eval = init_t[: min(256, len(init_t))]
        a0_eval, _ = actor.sample(s0_eval, deterministic=True)
        q01, q02 = critic(s0_eval, a0_eval)
        q0_min = torch.minimum(q01, q02)
        if is_wc:
            q0_pw = q0_min.mean(dim=1).cpu().numpy()
            pred_v0 = float(np.dot(lam_np, q0_pw)) if arm_name != "Pointwise-Min-WC" else float(q0_min.min(dim=0).values.mean().item())
            pred_v0_max, pred_v0_min = float(np.max(q0_pw)), float(np.min(q0_pw))
        else:
            pred_v0 = float(q0_min.mean().item())
            pred_v0_max = pred_v0_min = pred_v0

    meta = {
        "arm": arm_name,
        "critic_K_twin_heads": K,
        "critic_param_count": int(sum(p.numel() for p in critic.parameters())),
        "total_synthetic_transitions": int(total_synth_transitions),
        "train_wall_s": round(time.time() - t0, 2),
        "pred_V_s0": round(pred_v0, 3),
        "pred_V_s0_max_world": round(pred_v0_max, 3),
        "pred_V_s0_min_world": round(pred_v0_min, 3),
        "final_lambda": [round(float(x), 4) for x in lam_np] if is_wc else None,
        "lambda_tv_tail": round(float(np.mean(lam_tv_hist[-50:])), 5) if lam_tv_hist else None,
        "trunc_ood_frac": round(float(np.mean(trunc_frac_hist)), 4) if trunc_frac_hist else 0.0,
    }
    return actor, critic, meta


@torch.no_grad()
def eval_policy_env(
    actor: SquashedGaussianActor, env_id: str, device: torch.device, eval_seeds: list[int],
    gamma: float = 0.99, regime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    actor.eval()
    if regime is None:
        env = gym.make(env_id)
        max_steps = int(env.spec.max_episode_steps or 1000)
    else:
        env = PerturbedMuJoCoEnv(env_id, regime["mass"], regime["friction"], regime["damping"], regime["gain"])
        max_steps = env.max_steps

    rets, disc_rets, lens = [], [], []
    for s in eval_seeds:
        o, _ = env.reset(seed=s)
        ep_r, ep_dr, disc, steps = 0.0, 0.0, 1.0, 0
        for _ in range(max_steps):
            at, _ = actor.sample(torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0), deterministic=True)
            o, r, tm, tr, _ = env.step(at.squeeze(0).cpu().numpy())
            ep_r += float(r)
            ep_dr += disc * float(r)
            disc *= gamma
            steps += 1
            if tm or tr:
                break
        rets.append(ep_r)
        disc_rets.append(ep_dr)
        lens.append(steps)
    env.close()
    return {
        "mean_return": round(float(np.mean(rets)), 3),
        "std_return": round(float(np.std(rets)), 3),
        "mean_disc_return": round(float(np.mean(disc_rets)), 3),
        "mean_len": round(float(np.mean(lens)), 1),
    }


def eval_track2_grid(actor: SquashedGaussianActor, env_id: str, device: torch.device, eval_seeds: list[int]) -> dict[str, Any]:
    per_world, vals = {}, []
    for reg in TRACK2_TEST_REGIMES:
        res = eval_policy_env(actor, env_id, device, eval_seeds, regime=reg)
        per_world[reg["name"]] = res["mean_return"]
        vals.append(res["mean_return"])
    vs = sorted(vals)
    return {
        "cvar20_return": round(float(np.mean(vs[:2])), 3),
        "worst_world_return": round(float(vs[0]), 3),
        "nominal_return": round(float(per_world["te_nominal_ref"]), 3),
        "mean_grid_return": round(float(np.mean(vals)), 3),
        "per_world": per_world,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["track1", "track2", "all"], default="all")
    ap.add_argument("--task", type=str, default="hopper", choices=["hopper", "walker2d", "halfcheetah"])
    ap.add_argument("--data-path", type=str, default="")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    ap.add_argument("--grad-steps", type=int, default=25000)
    ap.add_argument("--ens-epochs", type=int, default=150)
    ap.add_argument("--prior-scale", type=float, default=0.15)
    ap.add_argument("--track1-real-ratio", type=float, default=0.05)
    ap.add_argument("--arms", type=str, nargs="+", default=[
        "MOBILE", "MOBILE-14Q", "SharedBuf-7TwinQ", "PMDB", "Pure-MinNext",
        "Uniform-WC", "Pointwise-Min-WC", "Hard-CVaR-WC", "Stateless-Boltzmann-WC",
        "Coherent-MBRL", "Coherent-MBRL-Trunc",
    ])
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t_start = time.time()
    fp32_info = th.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_id = {"hopper": "Hopper-v4", "walker2d": "Walker2d-v4", "halfcheetah": "HalfCheetah-v4"}[args.task]
    eval_seeds = [50000 + i for i in range(10)]
    eval_seeds_sha = hashlib.sha256(json.dumps(eval_seeds).encode()).hexdigest()[:16]

    env_tmp = gym.make(env_id)
    obs_dim, act_dim = int(env_tmp.observation_space.shape[0]), int(env_tmp.action_space.shape[0])
    max_steps = int(env_tmp.spec.max_episode_steps or 1000)
    act_lim = float(np.max(np.abs(env_tmp.action_space.high)))
    env_tmp.close()

    parity_receipt = th.assert_arm_parity({
        a: {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": max_steps, "action_limit": act_lim, "control_hz": 1.0}
        for a in args.arms
    })

    result: dict[str, Any] = {
        "experiment": f"AR104-04_stage0a_{args.mode}_{args.task}",
        "task": args.task,
        "env_id": env_id,
        "mode": args.mode,
        "seeds": args.seeds,
        "grad_steps": args.grad_steps,
        "global_kappa_prior": args.prior_scale,
        "global_alpha_cvar": 0.25,
        "fp32_hardware": fp32_info,
        "arm_parity": parity_receipt,
        "eval_seeds_sha": eval_seeds_sha,
    }

    if args.mode in ("track1", "all"):
        data_t1 = load_offline_hdf5(Path(args.data_path))
        print(f"[Track1] Loaded {args.data_path}: N={len(data_t1['obs'])} trajs={len(data_t1['init_obs'])}")
        t1_seeds = {}
        for seed in args.seeds:
            th.enforce_strict_fp32(seed=seed, deterministic=True)
            ens, tw_p, ens_diag = train_world_model_ensemble(
                data_t1, M=7, device=device, seed=seed, mode="naive_bootstrap", prior_scale=args.prior_scale, epochs=args.ens_epochs
            )
            print(f"[Track1 s={seed}] Ensemble: {ens_diag}")
            arms_out = {}
            init_t = torch.as_tensor(data_t1["init_obs"], dtype=torch.float32, device=device)
            for arm in args.arms:
                actor, critic, meta = train_mbrl_arm(
                    arm, ens, data_t1, tw_p, args.task, device, seed=seed,
                    grad_steps=args.grad_steps, rollout_horizon=5, real_ratio=args.track1_real_ratio, use_segregated_real_dm=False,
                )
                ev = eval_policy_env(actor, env_id, device, eval_seeds)
                norm_s = round(d4rl_norm_score(args.task, ev["mean_return"]), 2)
                dr = measure_live_delta_rect(actor, critic, ens, init_t, args.task)
                ood_ratio = round(meta["pred_V_s0"] / max(abs(ev["mean_disc_return"]), 1.0), 3)
                arms_out[arm] = {**meta, **ev, "d4rl_norm_score": norm_s, "ood_v_ratio": ood_ratio,
                                 "live_delta_rect": dr, "ensemble_ckpt_sha": ens_diag["ensemble_ckpt_sha"]}
                print(
                    f"  [T1 s={seed} {arm:22s}] raw={ev['mean_return']:7.1f} norm={norm_s:6.1f} "
                    f"Vhat={meta['pred_V_s0']:7.1f} Gtrue={ev['mean_disc_return']:6.1f} (ratio={ood_ratio:5.2f}) "
                    f"DeltaRect={dr['Delta_rect_cvar']:6.1f} ({dr['Delta_rect_rel_pct']:5.1f}%) t={meta['train_wall_s']}s"
                )
            t1_seeds[str(seed)] = {"ensemble_diag": ens_diag, "arms": arms_out}

        t1_agg = {}
        for arm in args.arms:
            vals = [t1_seeds[str(s)]["arms"][arm] for s in args.seeds]
            t1_agg[arm] = {
                "d4rl_norm_mean": round(float(np.mean([v["d4rl_norm_score"] for v in vals])), 2),
                "d4rl_norm_std": round(float(np.std([v["d4rl_norm_score"] for v in vals])), 2),
                "raw_return_mean": round(float(np.mean([v["mean_return"] for v in vals])), 2),
                "pred_V_s0_mean": round(float(np.mean([v["pred_V_s0"] for v in vals])), 2),
                "true_G_s0_mean": round(float(np.mean([v["mean_disc_return"] for v in vals])), 2),
                "ood_v_ratio_mean": round(float(np.mean([v["ood_v_ratio"] for v in vals])), 3),
                "Delta_rect_rel_pct_mean": round(float(np.mean([v["live_delta_rect"]["Delta_rect_rel_pct"] for v in vals])), 2),
                "wall_s_mean": round(float(np.mean([v["train_wall_s"] for v in vals])), 2),
                "total_synth_transitions": vals[0]["total_synthetic_transitions"],
            }
        result["track1_offline"] = {"aggregate": t1_agg, "per_seed": t1_seeds}

    if args.mode in ("track2", "all"):
        cache_p = Path(args.out).parent.parent / "data" / f"track2_{args.task}_coupled.npz"
        data_t2 = build_or_load_track2_dataset(env_id, cache_p, device=device, seed=7)
        obs_by_reg = {}
        for reg in TRACK2_TRAIN_REGIMES + TRACK2_TEST_REGIMES:
            e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
            o0, _ = e.reset(seed=9999)
            obs_by_reg[reg["name"]] = o0
            e.close()
        result["track2_zero_t0_leakage"] = th.assert_zero_t0_leakage(obs_by_reg, atol=1e-6, window_name=f"{env_id}_track2_t0")

        t2_seeds = {}
        for seed in args.seeds:
            th.enforce_strict_fp32(seed=seed, deterministic=True)
            # Pitfall (a): Compare naive_bootstrap vs unsupervised traj_em!
            ens_naive, tw_naive, diag_naive = train_world_model_ensemble(
                data_t2, M=7, device=device, seed=seed, mode="naive_bootstrap", prior_scale=args.prior_scale, epochs=args.ens_epochs
            )
            ens_em, tw_em, diag_em = train_world_model_ensemble(
                data_t2, M=7, device=device, seed=seed, mode="traj_em", prior_scale=args.prior_scale, epochs=args.ens_epochs
            )
            print(f"[Track2 s={seed}] PITFALL(a) naive_bootstrap: {diag_naive}")
            print(f"[Track2 s={seed}] PITFALL(a) unsupervised traj_em: {diag_em}")

            init_t = torch.as_tensor(data_t2["init_obs"], dtype=torch.float32, device=device)

            # Steelman control on naive_bootstrap ensemble
            naive_ctrl = {}
            for arm in ["MOBILE", "Coherent-MBRL"]:
                actor, critic, meta = train_mbrl_arm(
                    arm, ens_naive, data_t2, tw_naive, args.task, device, seed=seed,
                    grad_steps=args.grad_steps, rollout_horizon=10, real_ratio=0.20, use_segregated_real_dm=False,
                )
                grid = eval_track2_grid(actor, env_id, device, eval_seeds[:5])
                dr = measure_live_delta_rect(actor, critic, ens_naive, init_t, args.task)
                naive_ctrl[arm] = {**meta, **grid, "live_delta_rect": dr, "ensemble_ckpt_sha": diag_naive["ensemble_ckpt_sha"]}
                print(
                    f"  [T2-NaiveBoot s={seed} {arm:15s}] CVaR20={grid['cvar20_return']:7.1f} "
                    f"Worst={grid['worst_world_return']:7.1f} Nom={grid['nominal_return']:7.1f} "
                    f"DeltaRect={dr['Delta_rect_cvar']:6.1f} ({dr['Delta_rect_rel_pct']:5.1f}%)"
                )

            # Full 11-arm head-to-head on frozen unsupervised traj_em ensemble with Fix #1 segregated D_m + rho=0.2 + H=10!
            em_arms = {}
            for arm in args.arms:
                actor, critic, meta = train_mbrl_arm(
                    arm, ens_em, data_t2, tw_em, args.task, device, seed=seed,
                    grad_steps=args.grad_steps, rollout_horizon=10, real_ratio=0.20, use_segregated_real_dm=True,
                )
                grid = eval_track2_grid(actor, env_id, device, eval_seeds[:5])
                dr = measure_live_delta_rect(actor, critic, ens_em, init_t, args.task)
                em_arms[arm] = {**meta, **grid, "live_delta_rect": dr, "ensemble_ckpt_sha": diag_em["ensemble_ckpt_sha"]}
                print(
                    f"  [T2-TrajEM    s={seed} {arm:22s}] CVaR20={grid['cvar20_return']:7.1f} "
                    f"Worst={grid['worst_world_return']:7.1f} Nom={grid['nominal_return']:7.1f} "
                    f"Mean={grid['mean_grid_return']:7.1f} DeltaRect={dr['Delta_rect_cvar']:6.1f} ({dr['Delta_rect_rel_pct']:5.1f}%) t={meta['train_wall_s']}s"
                )

            t2_seeds[str(seed)] = {
                "pitfall_a_naive_diag": diag_naive,
                "pitfall_a_traj_em_diag": diag_em,
                "naive_bootstrap_ctrl": naive_ctrl,
                "traj_em_arms": em_arms,
            }

        t2_agg = {}
        for arm in args.arms:
            vals = [t2_seeds[str(s)]["traj_em_arms"][arm] for s in args.seeds]
            t2_agg[arm] = {
                "cvar20_mean": round(float(np.mean([v["cvar20_return"] for v in vals])), 2),
                "cvar20_std": round(float(np.std([v["cvar20_return"] for v in vals])), 2),
                "worst_world_mean": round(float(np.mean([v["worst_world_return"] for v in vals])), 2),
                "nominal_mean": round(float(np.mean([v["nominal_return"] for v in vals])), 2),
                "grid_mean": round(float(np.mean([v["mean_grid_return"] for v in vals])), 2),
                "Delta_rect_rel_pct_mean": round(float(np.mean([v["live_delta_rect"]["Delta_rect_rel_pct"] for v in vals])), 2),
                "wall_s_mean": round(float(np.mean([v["train_wall_s"] for v in vals])), 2),
                "total_synth_transitions": vals[0]["total_synthetic_transitions"],
            }
        t2_naive_agg = {}
        for arm in ["MOBILE", "Coherent-MBRL"]:
            vals = [t2_seeds[str(s)]["naive_bootstrap_ctrl"][arm] for s in args.seeds]
            t2_naive_agg[arm] = {
                "cvar20_mean": round(float(np.mean([v["cvar20_return"] for v in vals])), 2),
                "worst_world_mean": round(float(np.mean([v["worst_world_return"] for v in vals])), 2),
                "nominal_mean": round(float(np.mean([v["nominal_return"] for v in vals])), 2),
                "Delta_rect_rel_pct_mean": round(float(np.mean([v["live_delta_rect"]["Delta_rect_rel_pct"] for v in vals])), 2),
            }
        result["track2_coupled"] = {
            "pitfall_a_summary": {
                "naive_epistemic_share_mean": round(float(np.mean([t2_seeds[str(s)]["pitfall_a_naive_diag"]["epistemic_share"] for s in args.seeds])), 4),
                "traj_em_epistemic_share_mean": round(float(np.mean([t2_seeds[str(s)]["pitfall_a_traj_em_diag"]["epistemic_share"] for s in args.seeds])), 4),
                "traj_em_posthoc_mass_r2_mean": round(float(np.mean([t2_seeds[str(s)]["pitfall_a_traj_em_diag"]["posthoc_hidden_mass_r2"] for s in args.seeds])), 4),
                "naive_ctrl_agg": t2_naive_agg,
            },
            "traj_em_aggregate": t2_agg,
            "per_seed": t2_seeds,
        }

    result["elapsed_s"] = round(time.time() - t_start, 2)
    sha = th.atomic_write_json_no_bom(args.out, result)
    print(f"SAVED {args.out} sha256={sha} elapsed={result['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
