#!/usr/bin/env python3
"""
NV1-08 (OMIF-RL) Tier-1 Strict FP32 Online RL Experiment on 3D MuJoCo robosuite TwoArmPegInHole.
Zero VLA / Zero BC / Zero Diffusion-Flow / Zero RoboDojo.

Compares 6 arms with identical observation vector, network capacity (~1.6M FP32 params), and CRN seeds:
  - B0_indep_sac_lr1e4         : Standard independent 12D LN-SAC (lr=1e-4)
  - B1_indep_sac_lr3e4         : Standard independent 12D LN-SAC (lr=3e-4)
  - B2_indep_sac_lr1e3         : Standard independent 12D LN-SAC (lr=1e-3)
  - B3_veto1_single_active_arm : Trivial Veto-1 baseline (hold hole arm fixed, 6D single-arm LN-SAC)
  - B4_ablation_ortho_ungated  : Uchiyama-Dauchez orthogonal basis (a_abs, a_rel) without contact gate or dual alpha
  - A5_ours_omif_sac           : Full OMIF-SAC (orthogonal basis + proprioceptive contact-coupling gate + dual subspace alpha)
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 enforcement (no silent TF32/BF16/FP16)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

OBS_PARTS = ("robot0_proprio-state", "robot1_proprio-state", "object-state")


@dataclass
class RunConfig:
    task: str = "TwoArmPegInHole"
    robots: Tuple[str, str] = ("Panda", "Panda")
    env_configuration: str = "single-arm-opposed"
    controller: str = "OSC_POSE"
    control_freq: int = 20
    horizon: int = 200
    n_workers: int = 8
    total_env_steps: int = 40000
    warmup_steps: int = 2000
    batch_size: int = 256
    updates_per_collect: int = 4  # n_workers=8 -> UTD = 0.5 (~3.5 min per arm-seed on RTX 4090)
    gamma: float = 0.99
    tau: float = 0.005
    hidden_dim: int = 512
    grad_clip: float = 5.0
    eval_episodes: int = 50
    high_friction_mult: float = 2.5
    seeds: Tuple[int, ...] = (0, 1)
    omif_d0: float = 0.22
    omif_tau_d: float = 0.05
    omif_s_min: float = 0.40
    omif_target_ent_abs: float = -6.0
    omif_target_ent_rel: float = -8.5
    fuse1_margin_pp: float = -8.0


def extract_obs_and_dist(obs: dict) -> Tuple[np.ndarray, float]:
    vec = np.concatenate([np.asarray(obs[k], dtype=np.float32).ravel() for k in OBS_PARTS], axis=0)
    p0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    p1 = np.asarray(obs["robot1_eef_pos"], dtype=np.float32)
    d_rel = float(np.linalg.norm(p1 - p0))
    return vec, d_rel


def map_policy_action_to_env(
    policy_act: np.ndarray,
    d_rel: float,
    mode: str,
    cfg: RunConfig,
) -> Tuple[np.ndarray, float]:
    """Map normalized policy action [-1, 1]^D into 12D TwoArmPegInHole OSC_POSE delta action."""
    if mode == "indep":
        return np.clip(policy_act, -1.0, 1.0).astype(np.float32), 0.0
    if mode == "veto1_single":
        # Hold hole-arm (robot0) fixed at zero delta; drive peg-arm (robot1) with 6D policy
        out = np.zeros(12, dtype=np.float32)
        out[6:12] = np.clip(policy_act[:6], -1.0, 1.0)
        return out, 0.0
    if mode == "ortho_ungated":
        a_abs = policy_act[:6]
        a_rel = policy_act[6:12]
        inv_s2 = 1.0 / math.sqrt(2.0)
        a_l = inv_s2 * (a_abs - a_rel)
        a_r = inv_s2 * (a_abs + a_rel)
        return np.clip(np.concatenate([a_l, a_r], axis=0), -1.0, 1.0).astype(np.float32), 0.0
    if mode == "omif":
        # Zero-privilege proprioceptive contact-coupling gate gamma_c in (0, 1)
        z = (cfg.omif_d0 - d_rel) / max(cfg.omif_tau_d, 1e-4)
        z = max(-20.0, min(20.0, z))
        gamma_c = 1.0 / (1.0 + math.exp(-z))
        s_rel = 1.0 - (1.0 - cfg.omif_s_min) * gamma_c
        a_abs = policy_act[:6]
        a_rel = policy_act[6:12] * s_rel
        inv_s2 = 1.0 / math.sqrt(2.0)
        a_l = inv_s2 * (a_abs - a_rel)
        a_r = inv_s2 * (a_abs + a_rel)
        return np.clip(np.concatenate([a_l, a_r], axis=0), -1.0, 1.0).astype(np.float32), gamma_c
    raise ValueError(f"Unknown mode: {mode}")


def _make_env(cfg: RunConfig, seed: int, friction_mult: float = 1.0):
    import robosuite as suite
    from robosuite.controllers import load_controller_config

    np.random.seed(seed)
    random.seed(seed)
    ctrl_cfg = load_controller_config(default_controller=cfg.controller)
    env = suite.make(
        cfg.task,
        robots=list(cfg.robots),
        env_configuration=cfg.env_configuration,
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=True,
        hard_reset=False,
        control_freq=cfg.control_freq,
        horizon=cfg.horizon,
    )
    if abs(friction_mult - 1.0) > 1e-6:
        env.sim.model.geom_friction[:, 0] *= friction_mult
    return env


def _worker_loop(pipe, cfg_dict: dict, worker_seed: int, friction_mult: float):
    cfg = RunConfig(**cfg_dict)
    env = _make_env(cfg, worker_seed, friction_mult=friction_mult)
    base_friction = env.sim.model.geom_friction[:, 0].copy()
    while True:
        cmd, payload = pipe.recv()
        if cmd == "close":
            env.close()
            pipe.close()
            break
        elif cmd == "reset":
            ep_seed, f_mult = payload
            np.random.seed(ep_seed)
            random.seed(ep_seed)
            obs = env.reset()
            if abs(f_mult - 1.0) > 1e-6:
                env.sim.model.geom_friction[:, 0] = base_friction * f_mult
            else:
                env.sim.model.geom_friction[:, 0] = base_friction
            vec, d_rel = extract_obs_and_dist(obs)
            qpos_hash = hashlib.md5(env.sim.data.qpos.tobytes()).hexdigest()[:12]
            pipe.send((vec, d_rel, qpos_hash))
        elif cmd == "step":
            env_act = payload
            obs, rew, done, _ = env.step(env_act)
            succ = bool(env._check_success())
            vec, d_rel = extract_obs_and_dist(obs)
            pipe.send((vec, d_rel, float(rew), bool(done), succ))


class SubprocVecEnv:
    def __init__(self, cfg: RunConfig, base_seed: int):
        self.cfg = cfg
        self.n = cfg.n_workers
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.procs = []
        cfg_d = asdict(cfg)
        for i in range(self.n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child, cfg_d, base_seed + i * 97, 1.0), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)

    def reset_all(self, ep_seeds: List[int], friction_mult: float = 1.0):
        for p, s in zip(self.pipes, ep_seeds):
            p.send(("reset", (int(s), float(friction_mult))))
        res = [p.recv() for p in self.pipes]
        obs = np.stack([r[0] for r in res], axis=0)
        dists = np.array([r[1] for r in res], dtype=np.float32)
        hashes = [r[2] for r in res]
        return obs, dists, hashes

    def reset_one(self, idx: int, ep_seed: int, friction_mult: float = 1.0):
        self.pipes[idx].send(("reset", (int(ep_seed), float(friction_mult))))
        return self.pipes[idx].recv()

    def step_all(self, env_actions: np.ndarray):
        for p, a in zip(self.pipes, env_actions):
            p.send(("step", a))
        res = [p.recv() for p in self.pipes]
        obs = np.stack([r[0] for r in res], axis=0)
        dists = np.array([r[1] for r in res], dtype=np.float32)
        rews = np.array([r[2] for r in res], dtype=np.float32)
        dones = np.array([r[3] for r in res], dtype=bool)
        succs = np.array([r[4] for r in res], dtype=bool)
        return obs, dists, rews, dones, succs

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for pr in self.procs:
            pr.join(timeout=5)


class RunningNorm:
    def __init__(self, dim: int):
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
        self.mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        M2 = m_a + m_b + (delta ** 2) * self.count * b_cnt / tot
        self.var = M2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-6), -10.0, 10.0).astype(np.float32)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.cap = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs, act, rew, nobs, done):
        b = obs.shape[0]
        for i in range(b):
            self.obs[self.ptr] = obs[i]
            self.act[self.ptr] = act[i]
            self.rew[self.ptr, 0] = rew[i]
            self.nobs[self.ptr] = nobs[i]
            self.done[self.ptr, 0] = float(done[i])
            self.ptr = (self.ptr + 1) % self.cap
            self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.act[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.rew[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.nobs[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.done[idx]).to(device=device, dtype=torch.float32),
        )


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.logstd_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.logstd_head(h), -5.0, 2.0)
        return mean, log_std

    def sample_and_logprob_per_dim(self, obs: torch.Tensor):
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        pre_tanh = mean + std * eps
        action = torch.tanh(pre_tanh)
        # Gaussian log_prob per dimension minus tanh Jacobian correction
        logp_gauss = -0.5 * (((pre_tanh - mean) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        logp_dim = logp_gauss - torch.log(torch.clamp(1.0 - action.pow(2), min=1e-6))
        return action, logp_dim, torch.tanh(mean)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


def eval_policy(
    vec_env: SubprocVecEnv,
    actor: SquashedGaussianActor,
    norm: RunningNorm,
    mode: str,
    cfg: RunConfig,
    device: torch.device,
    eval_base_seed: int,
    friction_mult: float,
    n_episodes: int,
) -> dict:
    actor.eval()
    ep_success = []
    ep_steps = []
    ep_returns = []
    ep_timeouts = []
    ep_gamma_means = []
    init_hashes = []

    next_ep_idx = 0
    active_seeds = []
    for w in range(vec_env.n):
        active_seeds.append(eval_base_seed + next_ep_idx * 1009)
        next_ep_idx += 1

    obs_raw, dists, hashes = vec_env.reset_all(active_seeds, friction_mult=friction_mult)
    init_hashes.extend(hashes)
    cur_ret = np.zeros(vec_env.n, dtype=np.float64)
    cur_step = np.zeros(vec_env.n, dtype=np.int32)
    cur_succ = np.zeros(vec_env.n, dtype=bool)
    cur_gsum = np.zeros(vec_env.n, dtype=np.float64)

    while len(ep_success) < n_episodes:
        obs_n = norm.normalize(obs_raw)
        with torch.no_grad():
            o_t = torch.from_numpy(obs_n).to(device=device, dtype=torch.float32)
            _, _, det_act = actor.sample_and_logprob_per_dim(o_t)
            p_acts = det_act.cpu().numpy()

        env_acts = np.zeros((vec_env.n, 12), dtype=np.float32)
        for i in range(vec_env.n):
            env_acts[i], gc = map_policy_action_to_env(p_acts[i], float(dists[i]), mode, cfg)
            cur_gsum[i] += gc

        obs_raw, dists, rews, dones, succs = vec_env.step_all(env_acts)
        cur_ret += rews
        cur_step += 1
        cur_succ = np.logical_or(cur_succ, succs)

        for i in range(vec_env.n):
            if dones[i]:
                if len(ep_success) < n_episodes:
                    s_flag = bool(cur_succ[i])
                    ep_success.append(1 if s_flag else 0)
                    ep_steps.append(int(cur_step[i]))
                    ep_returns.append(float(cur_ret[i]))
                    ep_timeouts.append(1 if (not s_flag and cur_step[i] >= cfg.horizon) else 0)
                    ep_gamma_means.append(float(cur_gsum[i] / max(1, cur_step[i])))
                if next_ep_idx < n_episodes:
                    o_new, d_new, h_new = vec_env.reset_one(i, eval_base_seed + next_ep_idx * 1009, friction_mult=friction_mult)
                    obs_raw[i] = o_new
                    dists[i] = d_new
                    init_hashes.append(h_new)
                    next_ep_idx += 1
                else:
                    o_new, d_new, _ = vec_env.reset_one(i, eval_base_seed + 99991 + i, friction_mult=friction_mult)
                    obs_raw[i] = o_new
                    dists[i] = d_new
                cur_ret[i] = 0.0
                cur_step[i] = 0
                cur_succ[i] = False
                cur_gsum[i] = 0.0

    actor.train()
    n_fail = sum(1 for x in ep_success if x == 0)
    timeout_fail_rate = (sum(ep_timeouts) / n_fail) if n_fail > 0 else 0.0
    unique_hashes = len(set(init_hashes[:n_episodes]))
    return {
        "n_episodes": n_episodes,
        "unique_init_states": unique_hashes,
        "success_rate_pct": round(100.0 * float(np.mean(ep_success)), 2),
        "mean_return": round(float(np.mean(ep_returns)), 3),
        "std_return": round(float(np.std(ep_returns, ddof=1)), 3),
        "mean_steps": round(float(np.mean(ep_steps)), 1),
        "timeout_fail_rate_pct": round(100.0 * timeout_fail_rate, 1),
        "mean_contact_gate_gamma": round(float(np.mean(ep_gamma_means)), 4),
        "per_episode_success": ep_success,
    }


def determinism_check(
    actor: SquashedGaussianActor,
    norm: RunningNorm,
    mode: str,
    cfg: RunConfig,
    device: torch.device,
    eval_base_seed: int,
) -> bool:
    """G6 determinism invariance check: deterministic policy across 2 runs on identical init seeds must match 100%."""
    actor.eval()
    env = _make_env(cfg, eval_base_seed, friction_mult=1.0)
    runs = []
    for _ in range(2):
        res = []
        for k in range(3):
            np.random.seed(eval_base_seed + k * 1009)
            random.seed(eval_base_seed + k * 1009)
            obs = env.reset()
            tot_r = 0.0
            for _t in range(40):
                vec, d_rel = extract_obs_and_dist(obs)
                with torch.no_grad():
                    o_t = torch.from_numpy(norm.normalize(vec)[None, :]).to(device=device, dtype=torch.float32)
                    _, _, det = actor.sample_and_logprob_per_dim(o_t)
                    p_act = det[0].cpu().numpy()
                env_act, _ = map_policy_action_to_env(p_act, d_rel, mode, cfg)
                obs, r, done, _ = env.step(env_act)
                tot_r += float(r)
                if done:
                    break
            res.append(round(tot_r, 6))
        runs.append(res)
    env.close()
    actor.train()
    return runs[0] == runs[1]


def train_one_arm_seed(
    arm_name: str,
    mode: str,
    lr: float,
    seed: int,
    cfg: RunConfig,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    np.random.seed(seed * 1000 + 7)
    random.seed(seed * 1000 + 7)
    torch.manual_seed(seed * 1000 + 7)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed * 1000 + 7)

    vec_env = SubprocVecEnv(cfg, base_seed=seed * 10000 + 17)
    init_seeds = [seed * 10000 + 100 + i for i in range(cfg.n_workers)]
    obs_raw, dists, _ = vec_env.reset_all(init_seeds, friction_mult=1.0)
    obs_dim = obs_raw.shape[1]
    act_dim = 6 if mode == "veto1_single" else 12

    norm = RunningNorm(obs_dim)
    norm.update(obs_raw)
    buf = ReplayBuffer(capacity=cfg.total_env_steps + 2000, obs_dim=obs_dim, act_dim=act_dim)

    actor = SquashedGaussianActor(obs_dim, act_dim, cfg.hidden_dim).to(device)
    critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
    target_critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
    target_critic.load_state_dict(critic.state_dict())

    param_count = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())

    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr)

    dual_alpha = (mode == "omif")
    if dual_alpha:
        log_alpha_abs = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
        log_alpha_rel = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
        opt_alpha = torch.optim.Adam([log_alpha_abs, log_alpha_rel], lr=lr)
    else:
        target_ent = -float(act_dim)
        log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
        opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    ep_counter = cfg.n_workers
    env_steps = 0
    grad_steps = 0
    train_ep_rets = []
    train_ep_succ = []
    cur_ret = np.zeros(cfg.n_workers, dtype=np.float64)
    cur_succ = np.zeros(cfg.n_workers, dtype=bool)
    curve = []

    while env_steps < cfg.total_env_steps:
        obs_n = norm.normalize(obs_raw)
        if env_steps < cfg.warmup_steps:
            p_acts = np.random.uniform(-1.0, 1.0, size=(cfg.n_workers, act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                o_t = torch.from_numpy(obs_n).to(device=device, dtype=torch.float32)
                a_t, _, _ = actor.sample_and_logprob_per_dim(o_t)
                p_acts = a_t.cpu().numpy()

        env_acts = np.zeros((cfg.n_workers, 12), dtype=np.float32)
        for i in range(cfg.n_workers):
            env_acts[i], _ = map_policy_action_to_env(p_acts[i], float(dists[i]), mode, cfg)

        next_obs_raw, next_dists, rews, dones, succs = vec_env.step_all(env_acts)
        norm.update(next_obs_raw)
        next_obs_n = norm.normalize(next_obs_raw)

        # Store terminal flag as 0 for horizon timeout bootstrapping (standard continuous control SAC)
        boot_dones = np.zeros_like(dones, dtype=np.float32)
        buf.add_batch(obs_n, p_acts, rews, next_obs_n, boot_dones)

        cur_ret += rews
        cur_succ = np.logical_or(cur_succ, succs)
        for i in range(cfg.n_workers):
            if dones[i]:
                train_ep_rets.append(float(cur_ret[i]))
                train_ep_succ.append(1.0 if cur_succ[i] else 0.0)
                cur_ret[i] = 0.0
                cur_succ[i] = False
                o_new, d_new, _ = vec_env.reset_one(i, seed * 10000 + 100 + ep_counter, friction_mult=1.0)
                next_obs_raw[i] = o_new
                next_dists[i] = d_new
                ep_counter += 1

        obs_raw = next_obs_raw
        dists = next_dists
        env_steps += cfg.n_workers

        if env_steps >= cfg.warmup_steps and buf.size >= cfg.batch_size:
            for _ in range(cfg.updates_per_collect):
                b_obs, b_act, b_rew, b_nobs, b_done = buf.sample(cfg.batch_size, device)
                with torch.no_grad():
                    na, n_logp_dim, _ = actor.sample_and_logprob_per_dim(b_nobs)
                    nq1, nq2 = target_critic(b_nobs, na)
                    nq = torch.min(nq1, nq2)
                    if dual_alpha:
                        # Strict .sum(dim=-1) per orthogonal subspace (G20 compliant)
                        lp_abs = n_logp_dim[:, :6].sum(dim=-1, keepdim=True)
                        lp_rel = n_logp_dim[:, 6:12].sum(dim=-1, keepdim=True)
                        ent_term = log_alpha_abs.exp() * lp_abs + log_alpha_rel.exp() * lp_rel
                    else:
                        lp_all = n_logp_dim.sum(dim=-1, keepdim=True)
                        ent_term = log_alpha.exp() * lp_all
                    target_q = b_rew + cfg.gamma * (1.0 - b_done) * (nq - ent_term)

                q1, q2 = critic(b_obs, b_act)
                q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                opt_critic.zero_grad()
                q_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip)
                opt_critic.step()

                # Actor update
                pa, p_logp_dim, _ = actor.sample_and_logprob_per_dim(b_obs)
                pq1, pq2 = critic(b_obs, pa)
                pq = torch.min(pq1, pq2)
                if dual_alpha:
                    lp_abs = p_logp_dim[:, :6].sum(dim=-1, keepdim=True)
                    lp_rel = p_logp_dim[:, 6:12].sum(dim=-1, keepdim=True)
                    actor_loss = (log_alpha_abs.exp().detach() * lp_abs + log_alpha_rel.exp().detach() * lp_rel - pq).mean()
                else:
                    lp_all = p_logp_dim.sum(dim=-1, keepdim=True)
                    actor_loss = (log_alpha.exp().detach() * lp_all - pq).mean()

                opt_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
                opt_actor.step()

                # Alpha update
                opt_alpha.zero_grad()
                if dual_alpha:
                    a_loss = (
                        -(log_alpha_abs * (lp_abs.detach() + cfg.omif_target_ent_abs)).mean()
                        -(log_alpha_rel * (lp_rel.detach() + cfg.omif_target_ent_rel)).mean()
                    )
                else:
                    a_loss = -(log_alpha * (lp_all.detach() + target_ent)).mean()
                a_loss.backward()
                opt_alpha.step()

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(1.0 - cfg.tau).add_(cfg.tau * p.data)
                grad_steps += 1

        if env_steps % 10000 < cfg.n_workers:
            recent_r = float(np.mean(train_ep_rets[-20:])) if train_ep_rets else 0.0
            recent_s = 100.0 * float(np.mean(train_ep_succ[-20:])) if train_ep_succ else 0.0
            curve.append({"env_steps": env_steps, "recent20_ret": round(recent_r, 2), "recent20_sr_pct": round(recent_s, 1)})
            print(f"[{arm_name} s={seed}] step={env_steps}/{cfg.total_env_steps} ret20={recent_r:.1f} sr20={recent_s:.1f}% elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Paired CRN blind evaluation (identical eval_base_seed across all arms for same seed!)
    eval_base_seed = 700000 + seed * 100000
    eval_nom = eval_policy(vec_env, actor, norm, mode, cfg, device, eval_base_seed, 1.0, cfg.eval_episodes)
    eval_hf = eval_policy(vec_env, actor, norm, mode, cfg, device, eval_base_seed + 50000, cfg.high_friction_mult, cfg.eval_episodes)
    vec_env.close()

    det_ok = determinism_check(actor, norm, mode, cfg, device, eval_base_seed)
    elapsed = time.perf_counter() - t0
    alphas = (
        {"alpha_abs": round(float(log_alpha_abs.exp().item()), 4), "alpha_rel": round(float(log_alpha_rel.exp().item()), 4)}
        if dual_alpha
        else {"alpha": round(float(log_alpha.exp().item()), 4)}
    )
    print(
        f"DONE [{arm_name} s={seed}] nom_SR={eval_nom['success_rate_pct']}% (ret={eval_nom['mean_return']}) "
        f"| hf2.5_SR={eval_hf['success_rate_pct']}% (ret={eval_hf['mean_return']}) "
        f"| unique_init={eval_nom['unique_init_states']}/{cfg.eval_episodes} det_ok={det_ok} time={elapsed:.1f}s",
        flush=True,
    )
    return {
        "arm": arm_name,
        "mode": mode,
        "lr": lr,
        "seed": seed,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "param_count": param_count,
        "grad_steps": grad_steps,
        "final_alphas": alphas,
        "determinism_verified": det_ok,
        "elapsed_sec": round(elapsed, 2),
        "learning_curve": curve,
        "eval_nominal": eval_nom,
        "eval_high_friction": eval_hf,
    }


def atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    cfg = RunConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== NV1-08 OMIF-RL Tier-1 | device={device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) "
        f"| tf32_matmul={torch.backends.cuda.matmul.allow_tf32} | dtype={torch.get_default_dtype()} ===",
        flush=True,
    )

    arms = [
        ("B0_indep_sac_lr1e4", "indep", 1e-4),
        ("B1_indep_sac_lr3e4", "indep", 3e-4),
        ("B2_indep_sac_lr1e3", "indep", 1e-3),
        ("B3_veto1_single_active_arm", "veto1_single", 3e-4),
        ("B4_ablation_ortho_ungated", "ortho_ungated", 3e-4),
        ("A5_ours_omif_sac", "omif", 3e-4),
    ]

    out_path = Path("results") / "nv1_omif_tier1_results.json"
    t_global = time.perf_counter()
    report = {
        "experiment_id": "NV1-08_OMIF_RL_Tier1",
        "config": asdict(cfg),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "strict_fp32": True,
        "tf32_disabled": (not torch.backends.cuda.matmul.allow_tf32),
        "runs": [],
        "fuse1_early_stopped": False,
        "fuse1_note": "",
        "summary_by_arm": {},
    }

    for seed in cfg.seeds:
        seed_runs = {}
        for arm_name, mode, lr in arms:
            res = train_one_arm_seed(arm_name, mode, lr, seed, cfg, device)
            report["runs"].append(res)
            seed_runs[arm_name] = res
            atomic_write_json(out_path, report)

        # Fuse-1 check after seed 0: abort early if Ours clearly trails best baseline on both suites
        if seed == 0:
            best_base_nom = max(seed_runs[k]["eval_nominal"]["success_rate_pct"] for k in ("B0_indep_sac_lr1e4", "B1_indep_sac_lr3e4", "B2_indep_sac_lr1e3", "B3_veto1_single_active_arm"))
            best_base_hf = max(seed_runs[k]["eval_high_friction"]["success_rate_pct"] for k in ("B0_indep_sac_lr1e4", "B1_indep_sac_lr3e4", "B2_indep_sac_lr1e3", "B3_veto1_single_active_arm"))
            ours_nom = seed_runs["A5_ours_omif_sac"]["eval_nominal"]["success_rate_pct"]
            ours_hf = seed_runs["A5_ours_omif_sac"]["eval_high_friction"]["success_rate_pct"]
            d_nom = ours_nom - best_base_nom
            d_hf = ours_hf - best_base_hf
            print(f"[FUSE-1 Seed0 Check] Ours vs BestBaseline: nom={d_nom:+.2f} pp, hf={d_hf:+.2f} pp", flush=True)
            if d_nom < cfg.fuse1_margin_pp and d_hf < cfg.fuse1_margin_pp:
                report["fuse1_early_stopped"] = True
                report["fuse1_note"] = f"Seed 0 Fuse-1 triggered: nom delta={d_nom:+.2f}pp, hf delta={d_hf:+.2f}pp < {cfg.fuse1_margin_pp}pp"
                print("FUSE-1 EARLY STOP TRIGGERED:", report["fuse1_note"], flush=True)
                break

    # Aggregate summary by arm
    for arm_name, _, _ in arms:
        sub = [r for r in report["runs"] if r["arm"] == arm_name]
        if not sub:
            continue
        nom_srs = [r["eval_nominal"]["success_rate_pct"] for r in sub]
        hf_srs = [r["eval_high_friction"]["success_rate_pct"] for r in sub]
        nom_rets = [r["eval_nominal"]["mean_return"] for r in sub]
        hf_rets = [r["eval_high_friction"]["mean_return"] for r in sub]
        report["summary_by_arm"][arm_name] = {
            "n_seeds": len(sub),
            "total_eval_eps_per_suite": sum(r["eval_nominal"]["n_episodes"] for r in sub),
            "nominal_sr_mean_pct": round(float(np.mean(nom_srs)), 2),
            "nominal_sr_std_pct": round(float(np.std(nom_srs, ddof=1)) if len(nom_srs) > 1 else 0.0, 2),
            "nominal_ret_mean": round(float(np.mean(nom_rets)), 3),
            "high_friction_sr_mean_pct": round(float(np.mean(hf_srs)), 2),
            "high_friction_sr_std_pct": round(float(np.std(hf_srs, ddof=1)) if len(hf_srs) > 1 else 0.0, 2),
            "high_friction_ret_mean": round(float(np.mean(hf_rets)), 3),
            "all_determinism_verified": all(r["determinism_verified"] for r in sub),
            "all_unique_inits_exact": all(r["eval_nominal"]["unique_init_states"] == cfg.eval_episodes for r in sub),
        }

    report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
    atomic_write_json(out_path, report)
    print(f"=== ALL DONE in {report['total_wall_sec']}s -> {out_path} ===", flush=True)
    print(json.dumps(report["summary_by_arm"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
