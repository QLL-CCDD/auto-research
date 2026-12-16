#!/usr/bin/env python3
"""
NV1-01 (CC-Metric-v2) Tier-1 Strict FP32 Online RL Experiment on 3D MuJoCo robosuite Door.
Shrinkage-Regularized Contact-Complementarity Metric Natural Policy Gradient / SAC.
Zero VLA / Zero BC / Zero Diffusion-Flow / Zero RoboDojo.

Compares 6 arms with shared single persistent SubprocVecEnv (zero FD leak) and strict FP32:
  - B0_indep_sac_lr1e4        : Standard LN-SAC (lr=1e-4)
  - B1_indep_sac_lr3e4        : Standard LN-SAC (lr=3e-4)
  - B2_indep_sac_lr1e3        : Standard LN-SAC (lr=1e-3)
  - B3_veto1_framestack4_sac  : Strongest Veto-1 steelman (4-frame stacked obs + diagonal std LN-SAC)
  - B4_ablation_no_shrinkage  : Ablation without Ledoit-Wolf shrinkage gate (cond_thresh=1.0)
  - A5_ours_cc_metric_sac     : Full CC-Metric-v2 SAC (online compliance Gram pullback + shrinkage gate + exact slogdet entropy)
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 enforcement
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

OBS_PARTS = ("robot0_proprio-state", "object-state")


@dataclass
class RunConfig:
    task: str = "Door"
    robot: str = "Panda"
    controller: str = "OSC_POSE"
    control_freq: int = 20
    horizon: int = 200
    n_workers: int = 8
    total_env_steps: int = 60000
    warmup_steps: int = 2000
    batch_size: int = 256
    updates_per_collect: int = 6  # n_workers=8 -> UTD = 0.75
    gamma: float = 0.99
    tau: float = 0.005
    hidden_dim: int = 512
    grad_clip: float = 5.0
    eval_episodes: int = 50
    high_friction_mult: float = 2.5
    hinge_damping_mult: float = 2.5
    seeds: Tuple[int, ...] = (0, 1)
    metric_window: int = 12
    metric_cond_thresh: float = 16.0
    metric_max_scale: float = 3.5
    fuse1_margin_pp: float = -8.0


def extract_obs_and_eef(obs: dict) -> Tuple[np.ndarray, np.ndarray]:
    vec = np.concatenate([np.asarray(obs[k], dtype=np.float32).ravel() for k in OBS_PARTS], axis=0)
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy()
    return vec, eef


class OnlineProprioContactMetric:
    """Zero-privilege sliding-window 3D contact compliance Gram estimator with shrinkage gate."""
    def __init__(self, window: int = 12, cond_thresh: float = 16.0, max_scale: float = 3.5):
        self.window = window
        self.cond_thresh = cond_thresh
        self.max_scale = max_scale
        self.reset()

    def reset(self):
        self.cmds: List[np.ndarray] = []
        self.disps: List[np.ndarray] = []

    def update(self, cmd_pos: np.ndarray, actual_disp: np.ndarray) -> Tuple[np.ndarray, float]:
        self.cmds.append(np.asarray(cmd_pos, dtype=np.float64))
        self.disps.append(np.asarray(actual_disp, dtype=np.float64))
        if len(self.cmds) > self.window:
            self.cmds.pop(0)
            self.disps.pop(0)
        if len(self.cmds) < 6:
            return np.eye(3, dtype=np.float32), 1.0

        C = np.stack(self.cmds, axis=0)
        D = np.stack(self.disps, axis=0)
        valid = np.linalg.norm(C, axis=1) > 1e-3
        if int(valid.sum()) < 4:
            return np.eye(3, dtype=np.float32), 1.0

        Cv = C[valid]
        Dv = D[valid]
        A = np.linalg.solve(Cv.T @ Cv + 1e-4 * np.eye(3), Cv.T @ Dv).T
        S = 0.5 * (A @ A.T + A.T @ A)
        eigvals, eigvecs = np.linalg.eigh(S)
        eigvals = np.maximum(eigvals, 1e-6)
        cond = float(eigvals[-1] / eigvals[0])

        # Ledoit-Wolf shrinkage gate: exact identity in isotropic free space (G27)
        if cond <= self.cond_thresh:
            return np.eye(3, dtype=np.float32), cond

        ratios = np.sqrt(eigvals / eigvals[-1])
        scales = np.clip(ratios, 1.0 / self.max_scale, 1.0)
        if self.cond_thresh > 1.01:
            blend = min(1.0, (math.log(cond) - math.log(self.cond_thresh)) / math.log(4.0))
        else:
            blend = 1.0
        eff = (1.0 - blend) * 1.0 + blend * scales
        M_inv_sqrt = (eigvecs * eff) @ eigvecs.T
        return M_inv_sqrt.astype(np.float32), cond


def _make_env(cfg: RunConfig, seed: int):
    import robosuite as suite
    from robosuite.controllers import load_controller_config

    np.random.seed(seed)
    random.seed(seed)
    ctrl_cfg = load_controller_config(default_controller=cfg.controller)
    env = suite.make(
        cfg.task,
        robots=cfg.robot,
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=True,
        hard_reset=False,
        control_freq=cfg.control_freq,
        horizon=cfg.horizon,
    )
    return env


def _worker_loop(pipe, cfg_dict: dict, worker_seed: int):
    cfg = RunConfig(**cfg_dict)
    env = _make_env(cfg, worker_seed)
    base_friction = env.sim.model.geom_friction[:, 0].copy()
    base_damping = env.sim.model.dof_damping.copy()
    # Identify door hinge/handle DOFs (after 7 arm + 2 gripper = 9 robot DOFs)
    door_dof_slice = slice(9, len(base_damping))
    while True:
        cmd, payload = pipe.recv()
        if cmd == "close":
            env.close()
            pipe.close()
            break
        elif cmd == "reset":
            ep_seed, f_mult, d_mult = payload
            np.random.seed(ep_seed)
            random.seed(ep_seed)
            obs = env.reset()
            env.sim.model.geom_friction[:, 0] = base_friction * f_mult
            env.sim.model.dof_damping[:] = base_damping
            if abs(d_mult - 1.0) > 1e-6 and len(base_damping) > 9:
                env.sim.model.dof_damping[door_dof_slice] = base_damping[door_dof_slice] * d_mult
            vec, eef = extract_obs_and_eef(obs)
            qpos_hash = hashlib.md5(env.sim.data.qpos.tobytes()).hexdigest()[:12]
            pipe.send((vec, eef, qpos_hash))
        elif cmd == "step":
            obs, rew, done, _ = env.step(payload)
            succ = bool(env._check_success())
            vec, eef = extract_obs_and_eef(obs)
            pipe.send((vec, eef, float(rew), bool(done), succ))


class PersistentVecEnv:
    """Single persistent multiprocessing worker pool reused across all arms & seeds (zero FD leak)."""
    def __init__(self, cfg: RunConfig, base_seed: int = 17):
        self.cfg = cfg
        self.n = cfg.n_workers
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.procs = []
        cfg_d = asdict(cfg)
        for i in range(self.n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child, cfg_d, base_seed + i * 97), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)

    def reset_all(self, ep_seeds: List[int], f_mult: float = 1.0, d_mult: float = 1.0):
        for p, s in zip(self.pipes, ep_seeds):
            p.send(("reset", (int(s), float(f_mult), float(d_mult))))
        res = [p.recv() for p in self.pipes]
        obs = np.stack([r[0] for r in res], axis=0)
        eefs = np.stack([r[1] for r in res], axis=0)
        hashes = [r[2] for r in res]
        return obs, eefs, hashes

    def reset_one(self, idx: int, ep_seed: int, f_mult: float = 1.0, d_mult: float = 1.0):
        self.pipes[idx].send(("reset", (int(ep_seed), float(f_mult), float(d_mult))))
        return self.pipes[idx].recv()

    def step_all(self, actions: np.ndarray):
        for p, a in zip(self.pipes, actions):
            p.send(("step", a))
        res = [p.recv() for p in self.pipes]
        obs = np.stack([r[0] for r in res], axis=0)
        eefs = np.stack([r[1] for r in res], axis=0)
        rews = np.array([r[2] for r in res], dtype=np.float32)
        dones = np.array([r[3] for r in res], dtype=bool)
        succs = np.array([r[4] for r in res], dtype=bool)
        return obs, eefs, rews, dones, succs

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
                p.close()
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
        M2 = self.var * self.count + b_var * b_cnt + (delta ** 2) * self.count * b_cnt / tot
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
        self.M = np.zeros((capacity, 3, 3), dtype=np.float32)
        self.nM = np.zeros((capacity, 3, 3), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs, act, rew, nobs, done, M, nM):
        b = obs.shape[0]
        for i in range(b):
            self.obs[self.ptr] = obs[i]
            self.act[self.ptr] = act[i]
            self.rew[self.ptr, 0] = rew[i]
            self.nobs[self.ptr] = nobs[i]
            self.done[self.ptr, 0] = float(done[i])
            self.M[self.ptr] = M[i]
            self.nM[self.ptr] = nM[i]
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
            torch.from_numpy(self.M[idx]).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.nM[idx]).to(device=device, dtype=torch.float32),
        )


class ContactMetricActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 7, hidden_dim: int = 512):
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

    def sample(self, obs: torch.Tensor, M_inv_sqrt: torch.Tensor | None = None):
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.logstd_head(h), -5.0, 2.0)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        noise = std * eps
        if M_inv_sqrt is not None:
            noise_pos = torch.bmm(M_inv_sqrt, noise[:, :3].unsqueeze(-1)).squeeze(-1)
            pre_tanh = mean + torch.cat([noise_pos, noise[:, 3:]], dim=-1)
            _, logabsdet = torch.linalg.slogdet(M_inv_sqrt)
            logp_base = (-0.5 * (eps.pow(2) + math.log(2.0 * math.pi)) - log_std).sum(dim=-1, keepdim=True) - logabsdet.unsqueeze(-1)
        else:
            pre_tanh = mean + noise
            logp_base = (-0.5 * (eps.pow(2) + math.log(2.0 * math.pi)) - log_std).sum(dim=-1, keepdim=True)
        action = torch.tanh(pre_tanh)
        logp_tanh = torch.log(torch.clamp(1.0 - action.pow(2), min=1e-6)).sum(dim=-1, keepdim=True)
        return action, logp_base - logp_tanh, torch.tanh(mean)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 7, hidden_dim: int = 512):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class FrameStackHelper:
    def __init__(self, n_workers: int, stack_k: int):
        self.n = n_workers
        self.k = stack_k
        self.bufs = [deque(maxlen=stack_k) for _ in range(n_workers)]

    def reset_all(self, obs_batch: np.ndarray) -> np.ndarray:
        out = []
        for i in range(self.n):
            self.bufs[i].clear()
            for _ in range(self.k):
                self.bufs[i].append(obs_batch[i])
            out.append(np.concatenate(list(self.bufs[i]), axis=0))
        return np.stack(out, axis=0)

    def reset_one(self, idx: int, obs_single: np.ndarray) -> np.ndarray:
        self.bufs[idx].clear()
        for _ in range(self.k):
            self.bufs[idx].append(obs_single)
        return np.concatenate(list(self.bufs[idx]), axis=0)

    def push_all(self, obs_batch: np.ndarray) -> np.ndarray:
        out = []
        for i in range(self.n):
            self.bufs[i].append(obs_batch[i])
            out.append(np.concatenate(list(self.bufs[i]), axis=0))
        return np.stack(out, axis=0)


def eval_policy(
    vec_env: PersistentVecEnv,
    actor: ContactMetricActor,
    norm: RunningNorm,
    stack_k: int,
    cfg: RunConfig,
    device: torch.device,
    eval_base_seed: int,
    f_mult: float,
    d_mult: float,
    n_episodes: int,
) -> dict:
    actor.eval()
    ep_success, ep_steps, ep_returns, ep_timeouts, init_hashes = [], [], [], [], []
    next_ep_idx = 0
    active_seeds = [eval_base_seed + k * 1009 for k in range(vec_env.n)]
    next_ep_idx = vec_env.n

    obs_raw, _, hashes = vec_env.reset_all(active_seeds, f_mult=f_mult, d_mult=d_mult)
    init_hashes.extend(hashes)
    fs = FrameStackHelper(vec_env.n, stack_k)
    obs_stacked = fs.reset_all(obs_raw) if stack_k > 1 else obs_raw

    cur_ret = np.zeros(vec_env.n, dtype=np.float64)
    cur_step = np.zeros(vec_env.n, dtype=np.int32)
    cur_succ = np.zeros(vec_env.n, dtype=bool)

    while len(ep_success) < n_episodes:
        obs_n = norm.normalize(obs_stacked)
        with torch.no_grad():
            o_t = torch.from_numpy(obs_n).to(device=device, dtype=torch.float32)
            _, _, det_act = actor.sample(o_t, None)
            acts = det_act.cpu().numpy().astype(np.float32)

        obs_raw, _, rews, dones, succs = vec_env.step_all(acts)
        obs_stacked = fs.push_all(obs_raw) if stack_k > 1 else obs_raw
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
                if next_ep_idx < n_episodes:
                    o_new, _, h_new = vec_env.reset_one(i, eval_base_seed + next_ep_idx * 1009, f_mult=f_mult, d_mult=d_mult)
                    init_hashes.append(h_new)
                    next_ep_idx += 1
                else:
                    o_new, _, _ = vec_env.reset_one(i, eval_base_seed + 99991 + i, f_mult=f_mult, d_mult=d_mult)
                obs_raw[i] = o_new
                if stack_k > 1:
                    obs_stacked[i] = fs.reset_one(i, o_new)
                else:
                    obs_stacked[i] = o_new
                cur_ret[i] = 0.0
                cur_step[i] = 0
                cur_succ[i] = False

    actor.train()
    n_fail = sum(1 for x in ep_success if x == 0)
    return {
        "n_episodes": n_episodes,
        "unique_init_states": len(set(init_hashes[:n_episodes])),
        "success_rate_pct": round(100.0 * float(np.mean(ep_success)), 2),
        "mean_return": round(float(np.mean(ep_returns)), 3),
        "std_return": round(float(np.std(ep_returns, ddof=1)), 3),
        "mean_steps": round(float(np.mean(ep_steps)), 1),
        "timeout_fail_rate_pct": round(100.0 * (sum(ep_timeouts) / n_fail if n_fail > 0 else 0.0), 1),
        "per_episode_success": ep_success,
    }


def determinism_check(
    vec_env: PersistentVecEnv,
    actor: ContactMetricActor,
    norm: RunningNorm,
    stack_k: int,
    device: torch.device,
    eval_base_seed: int,
) -> bool:
    actor.eval()
    runs = []
    for _ in range(2):
        seeds = [eval_base_seed + k * 1009 for k in range(vec_env.n)]
        obs_raw, _, _ = vec_env.reset_all(seeds, f_mult=1.0, d_mult=1.0)
        fs = FrameStackHelper(vec_env.n, stack_k)
        obs_s = fs.reset_all(obs_raw) if stack_k > 1 else obs_raw
        tot = np.zeros(vec_env.n, dtype=np.float64)
        for _t in range(25):
            with torch.no_grad():
                o_t = torch.from_numpy(norm.normalize(obs_s)).to(device=device, dtype=torch.float32)
                _, _, det = actor.sample(o_t, None)
                acts = det.cpu().numpy().astype(np.float32)
            obs_raw, _, rews, _, _ = vec_env.step_all(acts)
            obs_s = fs.push_all(obs_raw) if stack_k > 1 else obs_raw
            tot += rews
        runs.append([round(float(x), 5) for x in tot[:3]])
    actor.train()
    return runs[0] == runs[1]


def train_one_arm_seed(
    vec_env: PersistentVecEnv,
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

    stack_k = 4 if mode == "framestack4" else 1
    use_metric = mode in ("cc_metric", "cc_no_shrink")
    cond_thresh = cfg.metric_cond_thresh if mode == "cc_metric" else 1.0

    init_seeds = [seed * 10000 + 100 + i for i in range(cfg.n_workers)]
    obs_raw, eefs, _ = vec_env.reset_all(init_seeds, f_mult=1.0, d_mult=1.0)
    fs = FrameStackHelper(cfg.n_workers, stack_k)
    obs_cur = fs.reset_all(obs_raw) if stack_k > 1 else obs_raw
    obs_dim = obs_cur.shape[1]
    act_dim = 7

    estimators = [OnlineProprioContactMetric(cfg.metric_window, cond_thresh, cfg.metric_max_scale) for _ in range(cfg.n_workers)]
    cur_M = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], cfg.n_workers, axis=0)

    norm = RunningNorm(obs_dim)
    norm.update(obs_cur)
    buf = ReplayBuffer(capacity=cfg.total_env_steps + 2000, obs_dim=obs_dim, act_dim=act_dim)

    actor = ContactMetricActor(obs_dim, act_dim, cfg.hidden_dim).to(device)
    critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
    target_critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
    target_critic.load_state_dict(critic.state_dict())

    param_count = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())
    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr)
    target_ent = -float(act_dim)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    ep_counter = cfg.n_workers
    env_steps = 0
    grad_steps = 0
    train_ep_rets, train_ep_succ, curve = [], [], []
    cur_ret = np.zeros(cfg.n_workers, dtype=np.float64)
    cur_succ = np.zeros(cfg.n_workers, dtype=bool)
    cond_samples = []
    active_metric_frac = 0
    total_metric_calls = 0

    while env_steps < cfg.total_env_steps:
        obs_n = norm.normalize(obs_cur)
        if env_steps < cfg.warmup_steps:
            acts = np.random.uniform(-1.0, 1.0, size=(cfg.n_workers, act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                o_t = torch.from_numpy(obs_n).to(device=device, dtype=torch.float32)
                M_t = torch.from_numpy(cur_M).to(device=device, dtype=torch.float32) if use_metric else None
                a_t, _, _ = actor.sample(o_t, M_t)
                acts = a_t.cpu().numpy().astype(np.float32)

        next_obs_raw, next_eefs, rews, dones, succs = vec_env.step_all(acts)
        next_obs_cur = fs.push_all(next_obs_raw) if stack_k > 1 else next_obs_raw

        next_M = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], cfg.n_workers, axis=0)
        if use_metric:
            for i in range(cfg.n_workers):
                disp = next_eefs[i] - eefs[i]
                Mi, ci = estimators[i].update(acts[i, :3], disp)
                next_M[i] = Mi
                total_metric_calls += 1
                if ci > cond_thresh:
                    active_metric_frac += 1
                if total_metric_calls % 200 == 0:
                    cond_samples.append(ci)

        norm.update(next_obs_cur)
        next_obs_n = norm.normalize(next_obs_cur)
        boot_dones = np.zeros_like(dones, dtype=np.float32)
        buf.add_batch(obs_n, acts, rews, next_obs_n, boot_dones, cur_M, next_M)

        cur_ret += rews
        cur_succ = np.logical_or(cur_succ, succs)
        for i in range(cfg.n_workers):
            if dones[i]:
                train_ep_rets.append(float(cur_ret[i]))
                train_ep_succ.append(1.0 if cur_succ[i] else 0.0)
                cur_ret[i] = 0.0
                cur_succ[i] = False
                o_new, e_new, _ = vec_env.reset_one(i, seed * 10000 + 100 + ep_counter, f_mult=1.0, d_mult=1.0)
                next_obs_raw[i] = o_new
                next_eefs[i] = e_new
                next_obs_cur[i] = fs.reset_one(i, o_new) if stack_k > 1 else o_new
                estimators[i].reset()
                next_M[i] = np.eye(3, dtype=np.float32)
                ep_counter += 1

        obs_cur = next_obs_cur
        eefs = next_eefs
        cur_M = next_M
        env_steps += cfg.n_workers

        if env_steps >= cfg.warmup_steps and buf.size >= cfg.batch_size:
            for _ in range(cfg.updates_per_collect):
                b_obs, b_act, b_rew, b_nobs, b_done, b_M, b_nM = buf.sample(cfg.batch_size, device)
                with torch.no_grad():
                    na, n_lp, _ = actor.sample(b_nobs, b_nM if use_metric else None)
                    nq = torch.min(*target_critic(b_nobs, na))
                    target_q = b_rew + cfg.gamma * (1.0 - b_done) * (nq - log_alpha.exp() * n_lp)

                q1, q2 = critic(b_obs, b_act)
                q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                opt_critic.zero_grad()
                q_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip)
                opt_critic.step()

                pa, p_lp, _ = actor.sample(b_obs, b_M if use_metric else None)
                pq = torch.min(*critic(b_obs, pa))
                actor_loss = (log_alpha.exp().detach() * p_lp - pq).mean()
                opt_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
                opt_actor.step()

                opt_alpha.zero_grad()
                a_loss = -(log_alpha * (p_lp.detach() + target_ent)).mean()
                a_loss.backward()
                opt_alpha.step()

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(1.0 - cfg.tau).add_(cfg.tau * p.data)
                grad_steps += 1

        if env_steps % 15000 < cfg.n_workers:
            r20 = float(np.mean(train_ep_rets[-20:])) if train_ep_rets else 0.0
            s20 = 100.0 * float(np.mean(train_ep_succ[-20:])) if train_ep_succ else 0.0
            curve.append({"env_steps": env_steps, "recent20_ret": round(r20, 2), "recent20_sr_pct": round(s20, 1)})
            print(f"[{arm_name} s={seed}] step={env_steps}/{cfg.total_env_steps} ret20={r20:.1f} sr20={s20:.1f}% elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    eval_base_seed = 800000 + seed * 100000
    eval_nom = eval_policy(vec_env, actor, norm, stack_k, cfg, device, eval_base_seed, 1.0, 1.0, cfg.eval_episodes)
    eval_hf = eval_policy(vec_env, actor, norm, stack_k, cfg, device, eval_base_seed + 50000, cfg.high_friction_mult, cfg.hinge_damping_mult, cfg.eval_episodes)
    det_ok = determinism_check(vec_env, actor, norm, stack_k, device, eval_base_seed)

    elapsed = time.perf_counter() - t0
    act_rate = round(100.0 * active_metric_frac / max(1, total_metric_calls), 2) if use_metric else 0.0
    med_cond = round(float(np.median(cond_samples)), 2) if cond_samples else 1.0
    print(
        f"DONE [{arm_name} s={seed}] nom_SR={eval_nom['success_rate_pct']}% (ret={eval_nom['mean_return']}) "
        f"| stiff_hf_SR={eval_hf['success_rate_pct']}% (ret={eval_hf['mean_return']}) "
        f"| metric_active={act_rate}% med_cond={med_cond} | uniq={eval_nom['unique_init_states']}/{cfg.eval_episodes} det={det_ok} t={elapsed:.1f}s",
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
        "final_alpha": round(float(log_alpha.exp().item()), 4),
        "metric_active_pct": act_rate,
        "median_est_cond": med_cond,
        "determinism_verified": det_ok,
        "elapsed_sec": round(elapsed, 2),
        "learning_curve": curve,
        "eval_nominal": eval_nom,
        "eval_stiff_high_friction": eval_hf,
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
        f"=== NV1-01 CC-Metric-v2 Tier-1 (Door) | device={device} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) "
        f"| tf32_matmul={torch.backends.cuda.matmul.allow_tf32} | dtype={torch.get_default_dtype()} ===",
        flush=True,
    )

    arms = [
        ("B0_indep_sac_lr1e4", "indep", 1e-4),
        ("B1_indep_sac_lr3e4", "indep", 3e-4),
        ("B2_indep_sac_lr1e3", "indep", 1e-3),
        ("B3_veto1_framestack4_sac", "framestack4", 3e-4),
        ("B4_ablation_no_shrinkage", "cc_no_shrink", 3e-4),
        ("A5_ours_cc_metric_sac", "cc_metric", 3e-4),
    ]

    out_path = Path("results") / "nv1_cc_metric_tier1_results.json"
    t_global = time.perf_counter()
    report = {
        "experiment_id": "NV1-01_CC_Metric_v2_Tier1_Door",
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

    vec_env = PersistentVecEnv(cfg, base_seed=31)
    try:
        for seed in cfg.seeds:
            seed_runs = {}
            for arm_name, mode, lr in arms:
                res = train_one_arm_seed(vec_env, arm_name, mode, lr, seed, cfg, device)
                report["runs"].append(res)
                seed_runs[arm_name] = res
                atomic_write_json(out_path, report)

            if seed == 0:
                base_keys = ("B0_indep_sac_lr1e4", "B1_indep_sac_lr3e4", "B2_indep_sac_lr1e3", "B3_veto1_framestack4_sac")
                best_nom = max(seed_runs[k]["eval_nominal"]["success_rate_pct"] for k in base_keys)
                best_hf = max(seed_runs[k]["eval_stiff_high_friction"]["success_rate_pct"] for k in base_keys)
                ours_nom = seed_runs["A5_ours_cc_metric_sac"]["eval_nominal"]["success_rate_pct"]
                ours_hf = seed_runs["A5_ours_cc_metric_sac"]["eval_stiff_high_friction"]["success_rate_pct"]
                d_nom = ours_nom - best_nom
                d_hf = ours_hf - best_hf
                print(f"[FUSE-1 Seed0] Ours vs BestBaseline: nom={d_nom:+.2f}pp, stiff_hf={d_hf:+.2f}pp", flush=True)
                if d_nom < cfg.fuse1_margin_pp and d_hf < cfg.fuse1_margin_pp:
                    report["fuse1_early_stopped"] = True
                    report["fuse1_note"] = f"Seed 0 Fuse-1 triggered: nom={d_nom:+.2f}pp, stiff_hf={d_hf:+.2f}pp < {cfg.fuse1_margin_pp}pp"
                    print("FUSE-1 EARLY STOP:", report["fuse1_note"], flush=True)
                    break
    finally:
        vec_env.close()

    for arm_name, _, _ in arms:
        sub = [r for r in report["runs"] if r["arm"] == arm_name]
        if not sub:
            continue
        nom_srs = [r["eval_nominal"]["success_rate_pct"] for r in sub]
        hf_srs = [r["eval_stiff_high_friction"]["success_rate_pct"] for r in sub]
        nom_rets = [r["eval_nominal"]["mean_return"] for r in sub]
        hf_rets = [r["eval_stiff_high_friction"]["mean_return"] for r in sub]
        report["summary_by_arm"][arm_name] = {
            "n_seeds": len(sub),
            "total_eval_eps_per_suite": sum(r["eval_nominal"]["n_episodes"] for r in sub),
            "nominal_sr_mean_pct": round(float(np.mean(nom_srs)), 2),
            "nominal_sr_std_pct": round(float(np.std(nom_srs, ddof=1)) if len(nom_srs) > 1 else 0.0, 2),
            "nominal_ret_mean": round(float(np.mean(nom_rets)), 3),
            "stiff_hf_sr_mean_pct": round(float(np.mean(hf_srs)), 2),
            "stiff_hf_sr_std_pct": round(float(np.std(hf_srs, ddof=1)) if len(hf_srs) > 1 else 0.0, 2),
            "stiff_hf_ret_mean": round(float(np.mean(hf_rets)), 3),
            "all_determinism_verified": all(r["determinism_verified"] for r in sub),
            "all_unique_inits_exact": all(r["eval_nominal"]["unique_init_states"] == cfg.eval_episodes for r in sub),
        }

    report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
    atomic_write_json(out_path, report)
    print(f"=== ALL DONE in {report['total_wall_sec']}s -> {out_path} ===", flush=True)
    print(json.dumps(report["summary_by_arm"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
