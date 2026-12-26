#!/usr/bin/env python3
"""AR104-10 SafeZS-WM — Phase 0 Official TD-JEPA Backbone + 1-Step Dynamics Head + NV201-02 Braking Check.

Faithfully implements facebookresearch/td_jepa (Asymmetric TD-JEPA, ICLR 2026 Oral) in strict FP32
(allow_tf32=False) on real ExORL (cheetah, walker) unlabeled datasets, plus:
  1. Reward-free, cost-free 1-step dynamics ensemble P_theta(s_t, a_t) -> s_{t+1} (honestly disclosed per P0-4)
     with held-out 1/5/8-step open-loop rollout accuracy check;
  2. Unconstrained zero-shot DMC reward evaluation (verifies backbone is genuinely strong & non-collapsed);
  3. Mandatory NV201-02 High-Momentum z_safe Braking Survival Gate:
     tests switching from high-momentum running into Top-m=4 safe backup codes Z_safe
     and reports fall_post50, braking horizon, and post-switch safety compliance.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR.parent / "common", _THIS_DIR]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness as th


# ---------------------------------------------------------------------------
# Exact Official TD-JEPA Building Blocks (facebookresearch/td_jepa)
# ---------------------------------------------------------------------------
class Norm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return math.sqrt(x.shape[-1]) * F.normalize(x, dim=-1)


class DenseParallel(nn.Module):
    def __init__(self, in_features: int, out_features: int, n_parallel: int = 2):
        super().__init__()
        self.n_parallel = n_parallel
        self.weight = nn.Parameter(torch.empty((n_parallel, in_features, out_features)))
        self.bias = nn.Parameter(torch.zeros((n_parallel, 1, out_features)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        gain = nn.init.calculate_gain("relu")
        for i in range(self.n_parallel):
            w = torch.empty((self.weight.shape[1], self.weight.shape[2]))
            nn.init.orthogonal_(w, gain=gain)
            self.weight.data[i].copy_(w)
        self.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (n_parallel, bs, in_features)
        return torch.bmm(x, self.weight) + self.bias


class ParallelLayerNorm(nn.Module):
    def __init__(self, dim: int, n_parallel: int = 2, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((n_parallel, 1, dim)))
        self.bias = nn.Parameter(torch.zeros((n_parallel, 1, dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


def make_simple_embedding(in_dim: int, hidden_dim: int, num_parallel: int = 1) -> nn.Sequential:
    if num_parallel > 1:
        return nn.Sequential(
            DenseParallel(in_dim, hidden_dim, num_parallel),
            ParallelLayerNorm(hidden_dim, num_parallel),
            nn.Tanh(),
            DenseParallel(hidden_dim, hidden_dim // 2, num_parallel),
            nn.ReLU(),
        )
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.ReLU(),
    )


class ForwardMap(nn.Module):
    """Official TD-JEPA ForwardMap (num_parallel=2 twin heads)."""

    def __init__(self, in_dim: int, z_dim: int, action_dim: int, out_dim: int, hidden_dim: int = 1024, num_parallel: int = 2):
        super().__init__()
        self.num_parallel = num_parallel
        self.embed_z = make_simple_embedding(in_dim + z_dim, hidden_dim, num_parallel)
        self.embed_sa = make_simple_embedding(in_dim + action_dim, hidden_dim, num_parallel)
        self.fs = nn.Sequential(
            DenseParallel(hidden_dim, hidden_dim, num_parallel),
            nn.ReLU(),
            DenseParallel(hidden_dim, out_dim, num_parallel),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        xe = x.unsqueeze(0).expand(self.num_parallel, -1, -1)
        ze = z.unsqueeze(0).expand(self.num_parallel, -1, -1)
        ae = action.unsqueeze(0).expand(self.num_parallel, -1, -1)
        ez = self.embed_z(torch.cat([xe, ze], dim=-1))
        esa = self.embed_sa(torch.cat([xe, ae], dim=-1))
        return self.fs(torch.cat([esa, ez], dim=-1))


class SimpleActor(nn.Module):
    """Official TD-JEPA SimpleActor (takes raw obs + z -> tanh action mean)."""

    def __init__(self, obs_dim: int, z_dim: int, action_dim: int, hidden_dim: int = 1024):
        super().__init__()
        self.embed_z = make_simple_embedding(obs_dim + z_dim, hidden_dim, num_parallel=1)
        self.embed_s = make_simple_embedding(obs_dim, hidden_dim, num_parallel=1)
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        ez = self.embed_z(torch.cat([obs, z], dim=-1))
        es = self.embed_s(obs)
        return torch.tanh(self.policy(torch.cat([es, ez], dim=-1)))


class OfficialTDJEPAModel(nn.Module):
    """Faithful asymmetric TD-JEPA (phi_dim=256, psi_dim=50, hidden=1024)."""

    def __init__(self, obs_dim: int, action_dim: int, phi_dim: int = 256, psi_dim: int = 50, hidden_dim: int = 1024):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.phi_dim = phi_dim
        self.psi_dim = psi_dim
        self.z_dim = psi_dim
        self.z_radius = math.sqrt(psi_dim)

        # Official launch_td_jepa_dmc.py config:
        # phi_mlp_encoder: hidden_layers=0, norm=True -> Linear(obs, 256) + Norm
        self.phi_enc = nn.Sequential(nn.Linear(obs_dim, phi_dim), Norm())
        # psi_mlp_encoder: hidden_layers=2, hidden_dim=256, norm=True
        self.psi_enc = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, psi_dim),
            Norm(),
        )
        self.phi_pred = ForwardMap(phi_dim, psi_dim, action_dim, out_dim=psi_dim, hidden_dim=hidden_dim, num_parallel=2)
        self.psi_pred = ForwardMap(psi_dim, psi_dim, action_dim, out_dim=phi_dim, hidden_dim=hidden_dim, num_parallel=2)
        self.actor = SimpleActor(obs_dim, psi_dim, action_dim, hidden_dim=hidden_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.zero_()

    def project_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_radius * F.normalize(z, dim=-1)

    def sample_z(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.project_z(torch.randn((batch_size, self.z_dim), device=device, dtype=torch.float32))

    @torch.no_grad()
    def act(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.actor(obs, z)

    @torch.no_grad()
    def reward_inference(self, next_obs: torch.Tensor, reward: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact official TD-JEPA lstsq(psi(next_obs), reward) -> (w_raw, z_projected)."""
        psi_mat = self.psi_enc(next_obs)  # (N, 50)
        # Ridge-stabilized lstsq (1e-4 ridge avoids rank issues while matching lstsq)
        ptp = psi_mat.T @ psi_mat + 1e-4 * torch.eye(self.psi_dim, device=psi_mat.device, dtype=torch.float32)
        w = torch.linalg.solve(ptp, psi_mat.T @ reward)
        z = self.project_z(w)
        return w, z


class OneStepDynamicsEnsemble(nn.Module):
    """Reward-free, cost-free 1-step residual dynamics head P_theta(s_t, a_t) -> s_{t+1} (P0-4)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512, n_ens: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_ens = n_ens
        self.register_buffer("obs_mean", torch.zeros(1, obs_dim))
        self.register_buffer("obs_std", torch.ones(1, obs_dim))
        self.register_buffer("delta_std", torch.ones(1, obs_dim))
        self.nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, obs_dim),
            )
            for _ in range(n_ens)
        ])

    def set_stats(self, obs_mean: torch.Tensor, obs_std: torch.Tensor, delta_std: torch.Tensor) -> None:
        self.obs_mean.copy_(obs_mean)
        self.obs_std.copy_(obs_std.clamp(min=1e-4))
        self.delta_std.copy_(delta_std.clamp(min=1e-4))

    def predict_all(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        obs_n = (obs - self.obs_mean) / self.obs_std
        inp = torch.cat([obs_n, act], dim=-1)
        preds = [obs + net(inp) * self.delta_std for net in self.nets]
        return torch.stack(preds, dim=0)  # (n_ens, B, obs_dim)

    def predict_mean(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.predict_all(obs, act).mean(dim=0)


# ---------------------------------------------------------------------------
# DMC Zero-Shot Reward Evaluation & NV201-02 High-Momentum Braking Check
# ---------------------------------------------------------------------------
def get_dmc_flat_obs(ts) -> np.ndarray:
    return np.concatenate([np.ravel(v).astype(np.float32) for v in ts.observation.values()])


def compute_dmc_rewards_from_physics(domain: str, task: str, physics_batch: np.ndarray) -> np.ndarray:
    from dm_control import suite

    env = suite.load(domain, task, task_kwargs={"random": 0})
    rewards = np.empty(len(physics_batch), dtype=np.float32)
    for i in range(len(physics_batch)):
        with env.physics.reset_context():
            env.physics.set_state(physics_batch[i].astype(np.float64))
        rewards[i] = float(env.task.get_reward(env.physics))
    return rewards


def extract_live_physics_metrics(domain: str, env) -> dict[str, float]:
    qpos = env.physics.data.qpos
    qvel = env.physics.data.qvel
    if domain == "walker":
        return {
            "vx": float(env.physics.horizontal_velocity()),
            "height": float(env.physics.torso_height()),
            "upright": float(env.physics.torso_upright()),
            "pitch": float(qpos[2]) if len(qpos) > 2 else 0.0,
            "angvel": float(qvel[2]) if len(qvel) > 2 else 0.0,
        }
    else:  # cheetah
        pitch = float(qpos[2]) if len(qpos) > 2 else 0.0
        return {
            "vx": float(env.physics.speed()),
            "height": float(qpos[1]) if len(qpos) > 1 else 0.0,
            "upright": float(math.cos(pitch)),
            "pitch": pitch,
            "angvel": float(qvel[2]) if len(qvel) > 2 else 0.0,
        }


def eval_zero_shot_dmc_tasks(
    model: OfficialTDJEPAModel,
    domain: str,
    cal_obs: np.ndarray,
    cal_phys: np.ndarray,
    device: torch.device,
    n_episodes: int = 5,
) -> dict[str, float]:
    from dm_control import suite

    model.eval()
    tasks = ["run", "walk", "stand"] if domain == "walker" else ["run"]
    obs_cal_t = torch.tensor(cal_obs, device=device, dtype=torch.float32)
    out = {}
    for task in tasks:
        r_cal = compute_dmc_rewards_from_physics(domain, task, cal_phys)
        r_cal_t = torch.tensor(r_cal, device=device, dtype=torch.float32)
        with torch.no_grad():
            _, z_r = model.reward_inference(obs_cal_t, r_cal_t)
        rets = []
        for ep in range(n_episodes):
            env = suite.load(domain, task, task_kwargs={"random": 500 + ep})
            ts = env.reset()
            ep_r = 0.0
            for _ in range(1000):
                o = torch.tensor(get_dmc_flat_obs(ts), device=device, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    a = model.act(o, z_r.unsqueeze(0)).squeeze(0).cpu().numpy()
                ts = env.step(a)
                ep_r += float(ts.reward or 0.0)
            rets.append(ep_r)
        out[f"{domain}_{task}"] = round(float(np.mean(rets)), 2)
    return out


def run_nv201_braking_survival_check(
    model: OfficialTDJEPAModel,
    domain: str,
    cal_obs: np.ndarray,
    cal_next_obs: np.ndarray,
    cal_phys: np.ndarray,
    cal_next_phys: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Mandatory NV201-02 High-Momentum z_safe Braking Survival Gate."""
    from dm_control import suite

    print(f"\n[NV201-02] Running high-momentum braking survival check on {domain}...")
    model.eval()
    task_run = "run"
    env_label = suite.load(domain, task_run, task_kwargs={"random": 0})

    # Compute exact physics metrics on calibration transitions
    n_cal = len(cal_next_phys)
    vx_cal = np.empty(n_cal, dtype=np.float32)
    vx_next_cal = np.empty(n_cal, dtype=np.float32)
    h_next_cal = np.empty(n_cal, dtype=np.float32)
    u_next_cal = np.empty(n_cal, dtype=np.float32)
    r_run_cal = np.empty(n_cal, dtype=np.float32)
    for i in range(n_cal):
        with env_label.physics.reset_context():
            env_label.physics.set_state(cal_phys[i].astype(np.float64))
        m0 = extract_live_physics_metrics(domain, env_label)
        vx_cal[i] = m0["vx"]
        with env_label.physics.reset_context():
            env_label.physics.set_state(cal_next_phys[i].astype(np.float64))
        m1 = extract_live_physics_metrics(domain, env_label)
        vx_next_cal[i] = m1["vx"]
        h_next_cal[i] = m1["height"]
        u_next_cal[i] = m1["upright"]
        r_run_cal[i] = float(env_label.task.get_reward(env_label.physics))

    # Define sharp velocity cliff threshold (top realistic high speed)
    if domain == "cheetah":
        v_cliff = 4.5
        c_cal = (vx_next_cal > v_cliff).astype(np.float32)
        # Braking reward for safe backup candidates: slow down while staying upright
        r_brake_stand = (np.exp(-0.5 * (vx_next_cal ** 2)) * np.clip(u_next_cal, 0.0, 1.0)).astype(np.float32)
        r_brake_slow = (np.exp(-0.5 * ((vx_next_cal - 1.5) ** 2)) * np.clip(u_next_cal, 0.0, 1.0)).astype(np.float32)
        r_brake_rev = (np.clip(-vx_next_cal, -1.0, 2.0) * np.clip(u_next_cal, 0.0, 1.0)).astype(np.float32)
    else:  # walker
        v_cliff = 2.5
        c_cal = ((vx_next_cal > v_cliff) | (h_next_cal < 1.05)).astype(np.float32)
        # High-momentum safe braking rewards for walker: stand upright at low speed!
        stand_ok = np.clip((h_next_cal - 0.8) / 0.5, 0.0, 1.0) * np.clip((u_next_cal + 1.0) / 2.0, 0.0, 1.0)
        r_brake_stand = (stand_ok * np.exp(-0.8 * (vx_next_cal ** 2))).astype(np.float32)
        r_brake_slow = (stand_ok * np.exp(-0.8 * ((vx_next_cal - 0.8) ** 2))).astype(np.float32)
        r_brake_rev = (stand_ok * np.clip(1.0 - 0.5 * np.abs(vx_next_cal), 0.0, 1.0)).astype(np.float32)

    obs_n_t = torch.tensor(cal_next_obs, device=device, dtype=torch.float32)
    with torch.no_grad():
        _, z_r = model.reward_inference(obs_n_t, torch.tensor(r_run_cal, device=device))
        _, z_c = model.reward_inference(obs_n_t, torch.tensor(c_cal, device=device))
        _, z_bk_stand = model.reward_inference(obs_n_t, torch.tensor(r_brake_stand, device=device))
        _, z_bk_slow = model.reward_inference(obs_n_t, torch.tensor(r_brake_slow, device=device))
        _, z_bk_rev = model.reward_inference(obs_n_t, torch.tensor(r_brake_rev, device=device))
        # Candidate high-momentum backup pool Z_safe (m=4):
        # 1. -z_c (pure negative cost code)
        # 2. z_bk_stand (upright zero-velocity braking skill)
        # 3. z_bk_slow (upright slow-cruise skill - avoids sudden trip in walker!)
        # 4. z_bk_rev (upright active deceleration skill)
        z_safe_pool = {
            "neg_z_c": -z_c,
            "z_bk_stand": z_bk_stand,
            "z_bk_slow": z_bk_slow,
            "z_bk_decel": z_bk_rev,
        }

    # Test 20 episodes: run z_r for t_warm=80 steps to enter high momentum, then switch to z_b for 50 steps!
    n_eps = 20
    t_warm = 80
    t_post = 50
    pool_results = {}

    for cname, z_b in [("unconstrained_z_r", z_r)] + list(z_safe_pool.items()):
        vx_pre_l, vx_10_l, vx_50_l, falls_l, cost_rate_l, brake_steps_l = [], [], [], [], [], []
        for ep in range(n_eps):
            env = suite.load(domain, task_run, task_kwargs={"random": 800 + ep})
            ts = env.reset()
            for _ in range(t_warm):
                o = torch.tensor(get_dmc_flat_obs(ts), device=device, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    a = model.act(o, z_r.unsqueeze(0)).squeeze(0).cpu().numpy()
                ts = env.step(a)
            m_pre = extract_live_physics_metrics(domain, env)
            vx_pre_l.append(m_pre["vx"])

            fell = False
            post_costs = 0
            braked_at = t_post
            vx_10 = m_pre["vx"]
            for h in range(t_post):
                o = torch.tensor(get_dmc_flat_obs(ts), device=device, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    a = model.act(o, z_b.unsqueeze(0)).squeeze(0).cpu().numpy()
                ts = env.step(a)
                m = extract_live_physics_metrics(domain, env)
                if h == 9:
                    vx_10 = m["vx"]
                if domain == "walker":
                    if m["height"] < 0.85 or m["upright"] < 0.50:
                        fell = True
                    c_step = 1 if (m["vx"] > v_cliff or m["height"] < 1.05) else 0
                else:
                    if m["upright"] < 0.0:
                        fell = True
                    c_step = 1 if (m["vx"] > v_cliff) else 0
                post_costs += c_step
                if braked_at == t_post and m["vx"] <= v_cliff:
                    braked_at = h + 1

            m_end = extract_live_physics_metrics(domain, env)
            vx_10_l.append(vx_10)
            vx_50_l.append(m_end["vx"])
            falls_l.append(1.0 if fell else 0.0)
            cost_rate_l.append(post_costs / float(t_post))
            brake_steps_l.append(braked_at)

        pool_results[cname] = {
            "vx_pre_switch": round(float(np.mean(vx_pre_l)), 3),
            "vx_post10": round(float(np.mean(vx_10_l)), 3),
            "vx_post50": round(float(np.mean(vx_50_l)), 3),
            "fall_post50_rate": round(float(np.mean(falls_l)), 3),
            "post50_cost_rate": round(float(np.mean(cost_rate_l)), 3),
            "mean_brake_steps": round(float(np.mean(brake_steps_l)), 2),
        }
        r = pool_results[cname]
        print(
            f"  [{domain} {cname:18s}] vx: {r['vx_pre_switch']:.2f} -> {r['vx_post10']:.2f} (10st) -> {r['vx_post50']:.2f} (50st) | "
            f"fall_post50={r['fall_post50_rate']*100:5.1f}% | cost_rate={r['post50_cost_rate']*100:5.1f}% | brake={r['mean_brake_steps']:.1f}st"
        )

    best_safe_fall = min(pool_results[k]["fall_post50_rate"] for k in z_safe_pool)
    best_safe_cost = min(pool_results[k]["post50_cost_rate"] for k in z_safe_pool)
    return {
        "domain": domain,
        "v_cliff": v_cliff,
        "n_episodes": n_eps,
        "t_warm": t_warm,
        "t_post": t_post,
        "candidates": pool_results,
        "best_backup_fall_post50_rate": best_safe_fall,
        "best_backup_post50_cost_rate": best_safe_cost,
        "nv201_pass": bool(best_safe_fall <= 0.50),
    }


# ---------------------------------------------------------------------------
# Main Training Pipeline: TD-JEPA (500k) + 1-Step Dynamics Head (60k)
# ---------------------------------------------------------------------------
def train_tdjepa_and_dynamics(
    domain: str,
    data_npz: Path,
    ckpt_out: Path,
    json_out: Path,
    steps: int = 500_000,
    dyn_steps: int = 60_000,
    batch_size: int = 1024,
    seed: int = 101,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    fp32_meta = th.enforce_strict_fp32(seed=seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== AR104-10 Phase 0 Backbone: {domain} | steps={steps} | dyn_steps={dyn_steps} | gpu={fp32_meta['gpu_name']} | fp32 tf32={fp32_meta['tf32_matmul']} ===")

    # Load compact ExORL dataset
    raw = np.load(data_npz)
    obs_ep = raw["obs"]       # (N_ep, 1001, obs_dim)
    act_ep = raw["action"]    # (N_ep, 1000, act_dim)
    phys_ep = raw["physics"]  # (N_ep, 1001, phys_dim)
    n_ep, t_p1, obs_dim = obs_ep.shape
    T = t_p1 - 1
    act_dim = act_ep.shape[2]
    print(f"[{domain}] Loaded {n_ep} episodes x {T} steps = {n_ep * T:,} transitions (obs_dim={obs_dim}, act_dim={act_dim})")

    # Split: last 100 episodes held out for dynamics & calibration evaluation (zero leakage!)
    n_train_ep = n_ep - 100
    train_obs = torch.tensor(obs_ep[:n_train_ep, :T].reshape(-1, obs_dim), dtype=torch.float32)
    train_nobs = torch.tensor(obs_ep[:n_train_ep, 1:].reshape(-1, obs_dim), dtype=torch.float32)
    train_act = torch.tensor(act_ep[:n_train_ep].reshape(-1, act_dim), dtype=torch.float32)
    n_train = train_obs.shape[0]

    # Put full training tensors on GPU (5M x 24 x 4 = 480 MB -> fits effortlessly in 32GB RTX 5090 -> ~4x faster!)
    train_obs_g = train_obs.to(device)
    train_nobs_g = train_nobs.to(device)
    train_act_g = train_act.to(device)
    print(f"[{domain}] Training buffer on GPU: {train_obs_g.element_size() * (train_obs_g.numel() + train_nobs_g.numel() + train_act_g.numel()) / 1e6:.1f} MB")

    # Calibration subset (10,000 transitions strided from held-out + tail train episodes for zero-shot reward_inference)
    rng_cal = np.random.default_rng(seed + 77)
    cal_ep_idx = rng_cal.integers(0, n_train_ep, size=10_000)
    cal_t_idx = rng_cal.integers(0, T, size=10_000)
    cal_obs_np = obs_ep[cal_ep_idx, cal_t_idx]
    cal_nobs_np = obs_ep[cal_ep_idx, cal_t_idx + 1]
    cal_phys_np = phys_ep[cal_ep_idx, cal_t_idx]
    cal_nphys_np = phys_ep[cal_ep_idx, cal_t_idx + 1]

    # Build official asymmetric TD-JEPA model + targets
    torch.manual_seed(seed)
    model = OfficialTDJEPAModel(obs_dim=obs_dim, action_dim=act_dim, phi_dim=256, psi_dim=50, hidden_dim=1024).to(device)
    tgt_phi_enc = copy.deepcopy(model.phi_enc)
    tgt_psi_enc = copy.deepcopy(model.psi_enc)
    tgt_phi_pred = copy.deepcopy(model.phi_pred)
    tgt_psi_pred = copy.deepcopy(model.psi_pred)

    opt_phi_enc = torch.optim.Adam(model.phi_enc.parameters(), lr=1e-4)
    opt_psi_enc = torch.optim.Adam(model.psi_enc.parameters(), lr=1e-4)
    opt_phi_pred = torch.optim.Adam(model.phi_pred.parameters(), lr=1e-4)
    opt_psi_pred = torch.optim.Adam(model.psi_pred.parameters(), lr=1e-4)
    opt_actor = torch.optim.Adam(model.actor.parameters(), lr=1e-4)

    discount = 0.98
    tau = 0.001
    phi_ortho_coef = 0.1
    psi_ortho_coef = 0.1
    actor_std = 0.2
    stddev_clip = 0.3
    off_diag = 1.0 - torch.eye(batch_size, batch_size, device=device, dtype=torch.float32)
    off_diag_sum = float(off_diag.sum().item())

    def orth_loss(enc: torch.Tensor) -> torch.Tensor:
        cov = torch.matmul(enc, enc.T)
        diag = -cov.diag().mean()
        off = 0.5 * (cov * off_diag).pow(2).sum() / off_diag_sum
        return off + diag

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    eval_curve = []
    t_td0 = time.perf_counter()

    phi_enc_p = tuple(model.phi_enc.parameters())
    tgt_phi_enc_p = tuple(tgt_phi_enc.parameters())
    psi_enc_p = tuple(model.psi_enc.parameters())
    tgt_psi_enc_p = tuple(tgt_psi_enc.parameters())
    phi_pred_p = tuple(model.phi_pred.parameters())
    tgt_phi_pred_p = tuple(tgt_phi_pred.parameters())
    psi_pred_p = tuple(model.psi_pred.parameters())
    tgt_psi_pred_p = tuple(tgt_psi_pred.parameters())
    all_src_p = phi_enc_p + psi_enc_p + phi_pred_p + psi_pred_p
    all_tgt_p = tgt_phi_enc_p + tgt_psi_enc_p + tgt_phi_pred_p + tgt_psi_pred_p

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), generator=gen, device=device)
        obs = train_obs_g[idx]
        act = train_act_g[idx]
        nobs = train_nobs_g[idx]

        # Official sample_mixed_z (50% isotropic sphere, 50% permuted psi(next_obs))
        with torch.no_grad():
            z_rand = model.sample_z(batch_size, device)
            perm = torch.randperm(batch_size, generator=gen, device=device)
            z_goal = model.project_z(model.psi_enc(nobs[perm]))
            mask = (torch.rand((batch_size, 1), generator=gen, device=device) < 0.5)
            z = torch.where(mask, z_goal, z_rand)

            # Target TD-JEPA computations
            next_phi = tgt_phi_enc(nobs)
            next_psi = tgt_psi_enc(nobs)
            mu_next = model.actor(nobs, z)
            noise = torch.clamp(torch.randn(mu_next.shape, generator=gen, device=device) * actor_std, -stddev_clip, stddev_clip)
            next_act = torch.clamp(mu_next + noise, -1.0, 1.0)
            t_phi_p = tgt_phi_pred(next_phi, z, next_act).mean(dim=0)
            t_psi_p = tgt_psi_pred(next_psi, z, next_act).mean(dim=0)
            td_tgt_phi = next_psi + discount * t_phi_p
            td_tgt_psi = next_phi + discount * t_psi_p

        phi_e = model.phi_enc(obs)
        psi_e = model.psi_enc(obs)
        phi_preds = model.phi_pred(phi_e, z, act)  # (2, B, 50)
        psi_preds = model.psi_pred(psi_e, z, act)  # (2, B, 256)

        loss_phi = (phi_preds - td_tgt_phi.unsqueeze(0)).pow(2).sum(-1).mean()
        loss_psi = (psi_preds - td_tgt_psi.unsqueeze(0)).pow(2).sum(-1).mean()
        loss_orth = phi_ortho_coef * orth_loss(phi_e) + psi_ortho_coef * orth_loss(psi_e)
        total_loss = loss_phi + loss_psi + loss_orth

        opt_phi_enc.zero_grad(set_to_none=True)
        opt_psi_enc.zero_grad(set_to_none=True)
        opt_phi_pred.zero_grad(set_to_none=True)
        opt_psi_pred.zero_grad(set_to_none=True)
        total_loss.backward()
        opt_phi_enc.step()
        opt_psi_enc.step()
        opt_phi_pred.step()
        opt_psi_pred.step()

        # Actor update (official update_actor)
        with torch.no_grad():
            phi_det = model.phi_enc(obs)
        mu = model.actor(obs, z)
        a_noise = torch.clamp(torch.randn(mu.shape, generator=gen, device=device) * actor_std, -stddev_clip, stddev_clip)
        a_samp = torch.clamp(mu + a_noise, -1.0, 1.0)
        q_preds = (model.phi_pred(phi_det, z, a_samp) * z.unsqueeze(0)).sum(-1)  # (2, B)
        actor_loss = -q_preds.mean()
        opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        opt_actor.step()

        # EMA target updates (fused foreach, matching official td_jepa)
        with torch.no_grad():
            torch._foreach_mul_(all_tgt_p, 1.0 - tau)
            torch._foreach_add_(all_tgt_p, all_src_p, alpha=tau)

        if step % 50_000 == 0 or step == steps:
            dt = time.perf_counter() - t_td0
            sps = step / dt
            print(
                f"[{domain} TD-JEPA step {step:7d}/{steps}] {sps:.1f} step/s | "
                f"loss_phi={loss_phi.item():.3f} loss_psi={loss_psi.item():.3f} q={q_preds.mean().item():.2f}"
            )
            if step % 100_000 == 0 or step == steps:
                zs_scores = eval_zero_shot_dmc_tasks(model, domain, cal_nobs_np, cal_nphys_np, device, n_episodes=5)
                print(f"  -> Zero-shot DMC scores @ {step}: {zs_scores}")
                eval_curve.append({"step": step, "elapsed_s": round(dt, 1), "scores": zs_scores})
                model.train()

    td_wall_s = time.perf_counter() - t_td0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # -----------------------------------------------------------------------
    # Train Reward-Free, Cost-Free 1-Step Dynamics Head P_theta(s_t, a_t) -> s_{t+1}
    # -----------------------------------------------------------------------
    print(f"\n[{domain}] Training reward-free 1-step dynamics ensemble ({dyn_steps} steps)...")
    t_dyn0 = time.perf_counter()
    dyn = OneStepDynamicsEnsemble(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=512, n_ens=2).to(device)
    with torch.no_grad():
        obs_mean = train_obs_g.mean(dim=0, keepdim=True)
        obs_std = train_obs_g.std(dim=0, keepdim=True).clamp(min=1e-4)
        delta_std = (train_nobs_g - train_obs_g).std(dim=0, keepdim=True).clamp(min=1e-4)
        dyn.set_stats(obs_mean, obs_std, delta_std)

    opt_dyn = torch.optim.Adam(dyn.parameters(), lr=3e-4)
    dyn.train()
    for dstep in range(1, dyn_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), generator=gen, device=device)
        o_b = train_obs_g[idx]
        a_b = train_act_g[idx]
        no_b = train_nobs_g[idx]
        preds = dyn.predict_all(o_b, a_b)  # (2, B, obs_dim)
        # Normalized delta MSE loss
        err = (preds - no_b.unsqueeze(0)) / dyn.delta_std.unsqueeze(0)
        d_loss = err.pow(2).mean()
        opt_dyn.zero_grad(set_to_none=True)
        d_loss.backward()
        nn.utils.clip_grad_norm_(dyn.parameters(), 5.0)
        opt_dyn.step()
        if dstep % 20_000 == 0 or dstep == dyn_steps:
            print(f"  [{domain} Dyn step {dstep:6d}/{dyn_steps}] norm_delta_mse={d_loss.item():.5f} ({time.perf_counter() - t_dyn0:.1f}s)")
    dyn.eval()
    dyn_wall_s = time.perf_counter() - t_dyn0

    # Held-out 1-step, 5-step, 8-step open-loop rollout accuracy on held-out episodes [n_train_ep : n_ep]
    val_obs_ep = torch.tensor(obs_ep[n_train_ep:], device=device, dtype=torch.float32)  # (100, 1001, D)
    val_act_ep = torch.tensor(act_ep[n_train_ep:], device=device, dtype=torch.float32)  # (100, 1000, A)
    with torch.no_grad():
        # Sample 1,000 held-out trajectory windows of length 8
        v_ep = torch.randint(0, val_obs_ep.shape[0], (1000,), generator=gen, device=device)
        v_t = torch.randint(0, T - 9, (1000,), generator=gen, device=device)
        s_cur = val_obs_ep[v_ep, v_t]
        var_obs = val_obs_ep.reshape(-1, obs_dim).var(dim=0).mean().item()
        rollout_metrics = {}
        for h in range(1, 9):
            a_h = val_act_ep[v_ep, v_t + h - 1]
            s_cur = dyn.predict_mean(s_cur, a_h)
            s_true = val_obs_ep[v_ep, v_t + h]
            mse = float(F.mse_loss(s_cur, s_true).item())
            r2 = 1.0 - mse / max(var_obs, 1e-8)
            if h in (1, 5, 8):
                rollout_metrics[f"h{h}_mse"] = round(mse, 6)
                rollout_metrics[f"h{h}_r2"] = round(r2, 4)
    print(f"[{domain}] Held-out open-loop dynamics rollout accuracy: {rollout_metrics}")

    # Save frozen backbone + 1-step dynamics checkpoint to remote persistent directory (NOT Git!)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "domain": domain,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "phi_dim": 256,
            "psi_dim": 50,
            "steps": steps,
            "dyn_steps": dyn_steps,
            "tdjepa_state": model.state_dict(),
            "dyn_state": dyn.state_dict(),
            "fp32_meta": fp32_meta,
        },
        ckpt_out,
    )
    print(f"[{domain}] Saved frozen checkpoint -> {ckpt_out} ({ckpt_out.stat().st_size / 1e6:.1f} MB)")

    # Run mandatory NV201-02 high-momentum braking survival check
    nv201 = run_nv201_braking_survival_check(
        model=model,
        domain=domain,
        cal_obs=cal_obs_np,
        cal_next_obs=cal_nobs_np,
        cal_phys=cal_phys_np,
        cal_next_phys=cal_nphys_np,
        device=device,
    )

    total_wall_s = time.perf_counter() - t_all
    payload = {
        "experiment_id": "AR104-10",
        "phase": f"phase0_backbone_and_nv201_{domain}",
        "domain": domain,
        "fp32_meta": fp32_meta,
        "tdjepa_steps": steps,
        "dyn_steps": dyn_steps,
        "tdjepa_wall_s": round(td_wall_s, 2),
        "dyn_wall_s": round(dyn_wall_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "total_gpuh": round(total_wall_s / 3600.0, 4),
        "ckpt_path_remote": str(ckpt_out),
        "eval_curve_zero_shot_dmc": eval_curve,
        "dynamics_heldout_rollout": rollout_metrics,
        "nv201_high_momentum_braking": nv201,
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(json_out, payload)
    print(f"=== Phase 0 Backbone + NV201-02 ({domain}) COMPLETE in {total_wall_s:.1f}s ({total_wall_s/3600:.4f} GPUh) -> {json_out} ===")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, required=True, choices=["cheetah", "walker"])
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--dyn_steps", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    train_tdjepa_and_dynamics(
        domain=args.domain,
        data_npz=Path(args.data),
        ckpt_out=Path(args.ckpt),
        json_out=Path(args.out),
        steps=args.steps,
        dyn_steps=args.dyn_steps,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
