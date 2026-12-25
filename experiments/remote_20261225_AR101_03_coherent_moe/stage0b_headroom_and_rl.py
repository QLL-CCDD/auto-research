#!/usr/bin/env python3
"""
AR101-03 CoherentMoE — Stage-0b:
  Step 0 (--mode headroom): 15-minute headroom pre-check on MetaWorld-MT10 (Task-ID-Blind)
    and DMControl Hard (humanoid-walk) comparing ScaleMoE-K1 vs ScaleMoE-K2 vs ScaleMoE-K8
    vs Dense-FLOP-Matched vs Equal-WallClock Dense (with exact wall-clock s/10k steps).
  Step 1 (--mode full): Full 10-arm (+ Veto1b decomposition & Equal-WallClock Dense)
    head-to-head on probe_seeds=[101, 202] on the same physical GPU.

Strict scientific integrity rules (G1-G43):
- Strict torch.float32 + allow_tf32=False (matmul & cudnn).
- Adam(weight_decay=0.0) across all critics/actors/routers.
- Joint action log_prob uses .sum(dim=-1) strictly (never .mean()).
- Zero navigation / zero toy XML; only public MetaWorld-MT10 & DMControl Hard.
- probe_seeds=[101, 202] strictly disjoint from holdout_seeds=[1001..1005].
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from coherent_moe_core import (
    CriticArmConfig,
    RunningObsNorm,
    UnifiedMoETwinCritic,
    atomic_write_json_no_bom,
    benchmark_critic_wallclock,
    compute_routing_and_boundary_probes,
    count_critic_params_and_flops,
    enforce_strict_fp32,
)


# ---------------------------------------------------------------------------
# 1. Identical Dense SAC+LN Tanh-Gaussian Actor (Shared Across All Arms)
# ---------------------------------------------------------------------------
class TanhGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, s_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(s_norm)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, s_norm: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(s_norm)
        if deterministic:
            a = torch.tanh(mu)
            log_prob = torch.zeros(s_norm.shape[0], dtype=torch.float32, device=s_norm.device)
            return a, log_prob
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        # Strict joint log-prob summed across action dimensions (G20 compliant)
        log_prob = (dist.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1)
        return a, log_prob


# ---------------------------------------------------------------------------
# 2. Fast GPU Replay Buffer (Zero CPU-GPU Transfer Bottleneck)
# ---------------------------------------------------------------------------
class GPUReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = device
        self.s = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.a = torch.zeros((capacity, act_dim), dtype=torch.float32, device=device)
        self.r = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.sp = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.done = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.task_id = torch.zeros(capacity, dtype=torch.long, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, a: np.ndarray, r: float, sp: np.ndarray, done: float, task_id: int = 0) -> None:
        i = self.ptr
        self.s[i] = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        self.a[i] = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.r[i] = float(r)
        self.sp[i] = torch.as_tensor(sp, dtype=torch.float32, device=self.device)
        self.done[i] = float(done)
        self.task_id[i] = int(task_id)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(
        self,
        s: np.ndarray,
        a: np.ndarray,
        r: np.ndarray,
        sp: np.ndarray,
        done: np.ndarray,
        task_id: np.ndarray,
    ) -> None:
        n = int(s.shape[0])
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.capacity
        self.s[idx] = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        self.a[idx] = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.r[idx] = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        self.sp[idx] = torch.as_tensor(sp, dtype=torch.float32, device=self.device)
        self.done[idx] = torch.as_tensor(done, dtype=torch.float32, device=self.device)
        self.task_id[idx] = torch.as_tensor(task_id, dtype=torch.long, device=self.device)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.s[idx], self.a[idx], self.r[idx], self.sp[idx], self.done[idx], self.task_id[idx]


# ---------------------------------------------------------------------------
# 3. Public Benchmark Wrappers: MetaWorld-MT10 & DMControl Hard
# ---------------------------------------------------------------------------
class DMControlWrapper:
    """Wrapper for DMControl Hard tasks (humanoid-walk, dog-trot) with standard action repeat."""

    def __init__(self, domain: str, task: str, seed: int = 101, action_repeat: int = 2):
        os.environ.setdefault("MUJOCO_GL", "disable")
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.action_repeat = int(action_repeat)
        self.env = suite.load(domain_name=domain, task_name=task, task_kwargs={"random": int(seed)})
        self.spec = self.env.action_spec()
        self.act_dim = int(np.prod(self.spec.shape))
        self.act_low = self.spec.minimum.astype(np.float32)
        self.act_high = self.spec.maximum.astype(np.float32)
        obs0 = self._flatten_obs(self.env.reset().observation)
        self.obs_dim = int(obs0.shape[0])
        self.max_steps = 1000 // self.action_repeat
        self.control_hz = float(1.0 / (self.env.control_timestep() * self.action_repeat))
        self.num_tasks = 1
        self.cur_task_id = 0

    @staticmethod
    def _flatten_obs(obs_dict: Dict[str, Any]) -> np.ndarray:
        parts = []
        for k in sorted(obs_dict.keys()):
            v = np.asarray(obs_dict[k], dtype=np.float32).reshape(-1)
            parts.append(v)
        return np.concatenate(parts, axis=0)

    def reset(self, task_id: Optional[int] = None) -> np.ndarray:
        ts = self.env.reset()
        self.cur_task_id = 0
        return self._flatten_obs(ts.observation)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        act_env = self.act_low + 0.5 * (act + 1.0) * (self.act_high - self.act_low)
        total_r = 0.0
        done = False
        for _ in range(self.action_repeat):
            ts = self.env.step(act_env)
            total_r += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        obs = self._flatten_obs(ts.observation)
        # Time-limit truncation in DMC is not a fatal termination for TD bootstrapping
        return obs, total_r, False, done, {"success": 0.0, "task_id": 0}


class MetaWorldMT10Wrapper:
    """
    Wrapper for public MetaWorld-MT10 (10 Sawyer 3D manipulation tasks, zero navigation).
    Supports both Task-ID-Blind (39D raw state) and Labeled (39D + 10D one-hot task ID).
    """

    def __init__(self, seed: int = 101, include_task_id: bool = False):
        os.environ.setdefault("MUJOCO_GL", "disable")
        import metaworld

        self.include_task_id = bool(include_task_id)
        self.rng = np.random.RandomState(int(seed))
        self.mt10 = metaworld.MT10(seed=int(seed))
        self.task_names = sorted(list(self.mt10.train_classes.keys()))
        self.num_tasks = len(self.task_names)
        self.envs = []
        self.tasks_by_name: Dict[str, List[Any]] = {nm: [] for nm in self.task_names}
        for t in self.mt10.train_tasks:
            if t.env_name in self.tasks_by_name:
                self.tasks_by_name[t.env_name].append(t)

        for nm in self.task_names:
            env = self.mt10.train_classes[nm]()
            env.set_task(self.tasks_by_name[nm][0])
            self.envs.append(env)

        self.cur_task_id = 0
        raw_obs = self._reset_raw(0)
        self.raw_obs_dim = int(raw_obs.shape[0])
        self.obs_dim = self.raw_obs_dim + (self.num_tasks if self.include_task_id else 0)
        self.act_dim = int(self.envs[0].action_space.shape[0])
        self.max_steps = int(getattr(self.envs[0], "max_path_length", 500))
        self.control_hz = 20.0
        self.step_count = 0

    def _format_obs(self, raw: np.ndarray, tid: int) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float32).reshape(-1)
        if not self.include_task_id:
            return raw
        oh = np.zeros(self.num_tasks, dtype=np.float32)
        oh[tid] = 1.0
        return np.concatenate([raw, oh], axis=0)

    def _reset_raw(self, tid: int, task_variant_idx: Optional[int] = None) -> np.ndarray:
        nm = self.task_names[tid]
        t_list = self.tasks_by_name[nm]
        if task_variant_idx is None:
            t_choice = t_list[int(self.rng.randint(0, len(t_list)))]
        else:
            t_choice = t_list[int(task_variant_idx) % len(t_list)]
        env = self.envs[tid]
        env.set_task(t_choice)
        out = env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def reset(self, task_id: Optional[int] = None, task_variant_idx: Optional[int] = None) -> np.ndarray:
        if task_id is None:
            self.cur_task_id = int(self.rng.randint(0, self.num_tasks))
        else:
            self.cur_task_id = int(task_id) % self.num_tasks
        self.step_count = 0
        raw = self._reset_raw(self.cur_task_id, task_variant_idx=task_variant_idx)
        return self._format_obs(raw, self.cur_task_id)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        out = self.envs[self.cur_task_id].step(act)
        if len(out) == 5:
            raw_obs, r, terminated, truncated, info = out
        else:
            raw_obs, r, done, info = out
            terminated, truncated = False, bool(done)
        self.step_count += 1
        if self.step_count >= self.max_steps:
            truncated = True
        obs = self._format_obs(raw_obs, self.cur_task_id)
        succ = float(info.get("success", 0.0)) if isinstance(info, dict) else 0.0
        # MetaWorld episodes are fixed-horizon; do not kill bootstrap on horizon truncation
        return obs, float(r), False, bool(truncated), {"success": succ, "task_id": self.cur_task_id}


def _vec_worker(remote: Any, parent_remote: Any, suite_name: str, seed: int, fixed_task_id: Optional[int]) -> None:
    parent_remote.close()
    env = make_env(suite_name, seed=seed)
    obs = env.reset(task_id=fixed_task_id)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                next_obs, r, term, trunc, info = env.step(data)
                done = bool(term or trunc)
                tid = int(info.get("task_id", 0))
                if done:
                    # Preserve true terminal next_obs for replay buffer, then reset
                    reset_obs = env.reset(task_id=fixed_task_id)
                    remote.send((reset_obs, next_obs, float(r), float(term), tid))
                else:
                    remote.send((next_obs, next_obs, float(r), float(term), tid))
            elif cmd == "get_obs":
                remote.send(obs)
            elif cmd == "close":
                remote.close()
                break
    except KeyboardInterrupt:
        remote.close()


class SubprocVecEnv:
    """True multi-process VectorEnv for high-throughput MT10 (10 parallel tasks) & DMC Hard."""

    def __init__(self, suite_name: str, num_envs: int, base_seed: int):
        self.suite_name = suite_name
        self.num_envs = int(num_envs)
        probe = make_env(suite_name, seed=base_seed)
        self.obs_dim = probe.obs_dim
        self.act_dim = probe.act_dim
        self.max_steps = probe.max_steps
        self.control_hz = probe.control_hz
        self.num_tasks = probe.num_tasks
        del probe

        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.procs = []
        for i, (wr, r) in enumerate(zip(self.work_remotes, self.remotes)):
            fixed_tid = (i % self.num_tasks) if self.num_tasks > 1 else None
            p = ctx.Process(target=_vec_worker, args=(wr, r, suite_name, base_seed + i * 31, fixed_tid), daemon=True)
            p.start()
            wr.close()
            self.procs.append(p)

    def initial_obs(self) -> np.ndarray:
        for r in self.remotes:
            r.send(("get_obs", None))
        return np.stack([r.recv() for r in self.remotes], axis=0).astype(np.float32)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        for r, act in zip(self.remotes, actions):
            r.send(("step", act))
        res = [r.recv() for r in self.remotes]
        next_cur_obs = np.stack([x[0] for x in res], axis=0).astype(np.float32)
        true_next_obs = np.stack([x[1] for x in res], axis=0).astype(np.float32)
        rewards = np.array([x[2] for x in res], dtype=np.float32)
        terms = np.array([x[3] for x in res], dtype=np.float32)
        tids = np.array([x[4] for x in res], dtype=np.int64)
        return next_cur_obs, true_next_obs, rewards, terms, tids

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)


def make_env(suite_name: str, seed: int) -> Any:
    if suite_name == "mt10_blind":
        return MetaWorldMT10Wrapper(seed=seed, include_task_id=False)
    if suite_name == "mt10_labeled":
        return MetaWorldMT10Wrapper(seed=seed, include_task_id=True)
    if suite_name == "dmc_humanoid_walk":
        return DMControlWrapper("humanoid", "walk", seed=seed, action_repeat=2)
    if suite_name == "dmc_dog_trot":
        return DMControlWrapper("dog", "trot", seed=seed, action_repeat=2)
    raise ValueError(f"Unknown suite_name: {suite_name}")


# ---------------------------------------------------------------------------
# 4. SAC Training & Paired Deterministic Evaluation Loop
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_sac_agent(
    suite_name: str,
    actor: TanhGaussianActor,
    obs_norm: RunningObsNorm,
    eval_seed_base: int,
    eval_episodes: int,
    device: torch.device,
) -> Dict[str, Any]:
    eval_env = make_env(suite_name, seed=eval_seed_base)
    returns: List[float] = []
    successes: List[float] = []
    per_task_sr: Dict[int, List[float]] = {}

    if eval_env.num_tasks > 1:
        # Paired evaluation across ALL 10 tasks equally
        eps_per_task = max(1, eval_episodes // eval_env.num_tasks)
        schedule = [(tid, k) for tid in range(eval_env.num_tasks) for k in range(eps_per_task)]
    else:
        schedule = [(0, k) for k in range(eval_episodes)]

    for tid, k in schedule:
        if eval_env.num_tasks > 1:
            obs = eval_env.reset(task_id=tid, task_variant_idx=k)
        else:
            obs = eval_env.reset()
        ep_ret = 0.0
        ep_succ = 0.0
        done = False
        while not done:
            s_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            a_t, _ = actor.sample(obs_norm(s_t), deterministic=True)
            obs, r, term, trunc, info = eval_env.step(a_t.squeeze(0).cpu().numpy())
            ep_ret += float(r)
            if float(info.get("success", 0.0)) > 0.5:
                ep_succ = 1.0
            done = bool(term or trunc)
        returns.append(ep_ret)
        successes.append(ep_succ)
        per_task_sr.setdefault(tid, []).append(ep_succ)

    return {
        "n_episodes": len(returns),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "success_rate_pct": float(100.0 * np.mean(successes)),
        "per_task_sr_pct": {str(k): float(100.0 * np.mean(v)) for k, v in per_task_sr.items()},
    }


def train_sac_arm(
    suite_name: str,
    cfg: CriticArmConfig,
    total_steps: int,
    batch_size: int,
    warmup_steps: int,
    eval_every: int,
    eval_episodes: int,
    seed: int,
    gamma: float,
    device: torch.device,
    num_envs: int = 10,
    utd_ratio: float = 0.5,
) -> Dict[str, Any]:
    enforce_strict_fp32(seed=seed, deterministic=True)
    vec_env = SubprocVecEnv(suite_name=suite_name, num_envs=num_envs, base_seed=seed)
    assert vec_env.obs_dim == cfg.obs_dim and vec_env.act_dim == cfg.act_dim

    obs_norm = RunningObsNorm(cfg.obs_dim).to(device)
    critic = UnifiedMoETwinCritic(cfg, obs_norm).to(device)
    actor = TanhGaussianActor(cfg.obs_dim, cfg.act_dim, hidden_dim=256).to(device)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=3e-4, weight_decay=0.0)

    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4, weight_decay=0.0)
    target_entropy = -float(cfg.act_dim)

    buf = GPUReplayBuffer(capacity=min(total_steps + 1000, 1_000_000), obs_dim=cfg.obs_dim, act_dim=cfg.act_dim, device=device)

    obs = vec_env.initial_obs()
    obs_norm.update(torch.as_tensor(obs, dtype=torch.float32, device=device))

    eval_curve: List[Dict[str, Any]] = []
    probe_curve: List[Dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    env_steps = 0
    grad_steps = 0
    next_eval_at = eval_every
    updates_per_vec = max(1, int(round(num_envs * utd_ratio)))

    try:
        while env_steps < total_steps:
            if env_steps < warmup_steps:
                actions = np.random.uniform(-1.0, 1.0, size=(num_envs, cfg.act_dim)).astype(np.float32)
            else:
                with torch.no_grad():
                    s_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    a_t, _ = actor.sample(obs_norm(s_t), deterministic=False)
                    actions = a_t.cpu().numpy()

            next_cur_obs, true_next_obs, rewards, terms, tids = vec_env.step(actions)
            buf.add_batch(obs, actions, rewards, true_next_obs, terms, tids)
            obs_norm.update(torch.as_tensor(true_next_obs, dtype=torch.float32, device=device))
            obs = next_cur_obs
            env_steps += num_envs

            if env_steps >= warmup_steps and buf.size >= batch_size:
                for _ in range(updates_per_vec):
                    s_b, a_b, r_b, sp_b, d_b, _ = buf.sample(batch_size)
                    alpha = log_alpha.exp().detach()

                    with torch.no_grad():
                        sp_norm = obs_norm(sp_b)
                        ap_b, logp_ap = actor.sample(sp_norm, deterministic=False)
                        q1_t, q2_t = critic.predict_q(sp_b, ap_b, use_target=True, for_actor=False)
                        min_qt = torch.minimum(q1_t, q2_t) - alpha * logp_ap
                        y_b = r_b + gamma * (1.0 - d_b) * min_qt

                    critic.update_step(
                        s_b, a_b, y_b,
                        s_next=sp_b, a_next=ap_b, done=d_b,
                        q1_target_next_val=q1_t, q2_target_next_val=q2_t,
                    )

                    for p in critic.parameters():
                        p.requires_grad_(False)
                    s_norm = obs_norm(s_b)
                    a_pi, logp_pi = actor.sample(s_norm, deterministic=False)
                    q1_pi, q2_pi = critic.predict_q(s_b, a_pi, use_target=False, for_actor=True)
                    actor_loss = (alpha * logp_pi - torch.minimum(q1_pi, q2_pi)).mean()
                    opt_actor.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    opt_actor.step()
                    for p in critic.parameters():
                        p.requires_grad_(True)
                    critic._freeze_targets()

                    alpha_loss = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
                    opt_alpha.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    opt_alpha.step()
                    grad_steps += 1

            if env_steps >= next_eval_at or env_steps >= total_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                ev = evaluate_sac_agent(
                    suite_name=suite_name,
                    actor=actor,
                    obs_norm=obs_norm,
                    eval_seed_base=seed * 100 + 7,
                    eval_episodes=eval_episodes,
                    device=device,
                )
                ev["step"] = int(env_steps)
                ev["grad_steps"] = int(grad_steps)
                ev["elapsed_sec"] = float(elapsed)
                eval_curve.append(ev)

                n_pr = min(2048, buf.size)
                s_p, a_p, _, sp_p, _, tid_p = buf.sample(n_pr)
                with torch.no_grad():
                    ap_p, _ = actor.sample(obs_norm(sp_p), deterministic=True)
                pr = compute_routing_and_boundary_probes(
                    critic, s_p, a_p, sp_p, ap_p,
                    latent_labels=tid_p.cpu().numpy() if vec_env.num_tasks > 1 else None,
                )
                pr["step"] = int(env_steps)
                probe_curve.append(pr)

                metric_str = (
                    f"SR={ev['success_rate_pct']:5.1f}% Ret={ev['return_mean']:7.1f}"
                    if vec_env.num_tasks > 1
                    else f"Ret={ev['return_mean']:7.1f}"
                )
                sps_env = env_steps / max(elapsed, 1e-6)
                print(
                    f"  [{suite_name} | {cfg.name:30s} | s={seed} | step={env_steps:7d}] "
                    f"{metric_str} dead={pr['dead_expert_frac']*100:4.1f}% CV={pr['load_cv']:.2f} "
                    f"p_cr={pr['p_cross']:.3f} eps={pr['eps_bdy']:.2f} NMI={pr['regime_nmi']:.3f} "
                    f"Keff={pr['effective_k']:.1f} {sps_env:.0f} env_s/s ({elapsed / (env_steps / 10000.0):.2f}s/10k)"
                )
                next_eval_at += eval_every
    finally:
        vec_env.close()

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    else:
        peak_vram_mib = 0.0
    total_sec = time.perf_counter() - t0
    wc = benchmark_critic_wallclock(critic, batch_size=batch_size, n_warmup=5, n_iters=25, device=device)
    pf = count_critic_params_and_flops(cfg, effective_k=probe_curve[-1]["effective_k"])

    return {
        "suite": suite_name,
        "arm": cfg.name,
        "kind": cfg.kind,
        "seed": int(seed),
        "total_steps": int(env_steps),
        "grad_steps": int(grad_steps),
        "num_envs": int(num_envs),
        "utd_ratio": float(utd_ratio),
        "batch_size": int(batch_size),
        "final_eval": eval_curve[-1],
        "final_probes": probe_curve[-1],
        "eval_curve": eval_curve,
        "probe_curve": probe_curve,
        "compute": {
            **pf,
            **wc,
            "run_peak_vram_mib": float(peak_vram_mib),
            "wall_clock_total_sec": float(total_sec),
            "wall_clock_sec_per_10k_steps": float(total_sec / (env_steps / 10000.0)),
            "env_steps_per_sec": float(env_steps / max(total_sec, 1e-6)),
        },
    }


# ---------------------------------------------------------------------------
# 5. CLI Entry Point (Headroom Pre-Check vs Full Stage-0b)
# ---------------------------------------------------------------------------
def build_arm_configs(
    suite_name: str,
    env: Any,
    mode: str,
    num_experts: int,
    hidden_dim: int,
    eq_wc_hidden: int,
    locked_lambda_stitch: float,
) -> List[CriticArmConfig]:
    base = dict(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        stitch_warmup_steps=15_000,
        stitch_min_cross=4,
        max_steps=env.max_steps,
        action_limit=1.0,
        control_hz=env.control_hz,
    )
    if mode == "headroom":
        # Rewritten 15-min Headroom Pre-Check (closes K=1 renorm algebraic-degeneracy strawman)
        return [
            CriticArmConfig(name="Dense_FLOP_Matched", kind="dense", obs_dim=env.obs_dim, act_dim=env.act_dim, hidden_dim=hidden_dim, num_experts=1, top_k=1, max_steps=env.max_steps, action_limit=1.0, control_hz=env.control_hz),
            CriticArmConfig(name=f"Veto1h_Dense_EqualWC_H{eq_wc_hidden}", kind="dense", obs_dim=env.obs_dim, act_dim=env.act_dim, hidden_dim=eq_wc_hidden, num_experts=1, top_k=1, max_steps=env.max_steps, action_limit=1.0, control_hz=env.control_hz),
            CriticArmConfig(name="ScaleMoE_K1_RawProb", kind="scalemoe", top_k=1, use_switch_unnorm_k1=True, **base),
            CriticArmConfig(name="ScaleMoE_K1_Renorm", kind="scalemoe_k1_renorm", top_k=1, **base),
            CriticArmConfig(name="ScaleMoE_K2", kind="scalemoe", top_k=2, **base),
            CriticArmConfig(name="ScaleMoE_K8", kind="scalemoe", top_k=num_experts // 2, **base),
            CriticArmConfig(name="Veto1g_SphericalKMeans_ALFLB", kind="veto1g_kmeans", top_k=1, **base),
            CriticArmConfig(name="CoherentMoE_K1", kind="coherent", top_k=1, lambda_stitch=locked_lambda_stitch, **base),
        ]
    # Full Stage-0b causal ladder + all Veto-1 killer baselines (1a..1i)
    return [
        CriticArmConfig(name="Dense_FLOP_Matched", kind="dense", obs_dim=env.obs_dim, act_dim=env.act_dim, hidden_dim=hidden_dim, num_experts=1, top_k=1, max_steps=env.max_steps, action_limit=1.0, control_hz=env.control_hz),
        CriticArmConfig(name=f"Veto1h_Dense_EqualWC_H{eq_wc_hidden}", kind="dense", obs_dim=env.obs_dim, act_dim=env.act_dim, hidden_dim=eq_wc_hidden, num_experts=1, top_k=1, max_steps=env.max_steps, action_limit=1.0, control_hz=env.control_hz),
        CriticArmConfig(name="ScaleMoE_K1_RawProb", kind="scalemoe", top_k=1, use_switch_unnorm_k1=True, **base),
        CriticArmConfig(name="ScaleMoE_K1_Renorm", kind="scalemoe_k1_renorm", top_k=1, **base),
        CriticArmConfig(name="ScaleMoE_K2", kind="scalemoe", top_k=2, **base),
        CriticArmConfig(name="ScaleMoE_K8", kind="scalemoe", top_k=num_experts // 2, **base),
        CriticArmConfig(name="Veto1a_StateOnly_Detach", kind="veto1a", top_k=1, **base),
        CriticArmConfig(name="Veto1b_TD_Shared_ALFLB", kind="veto1b_alflb", top_k=1, **base),
        CriticArmConfig(name="Veto1f_FrozenRand_MassNorm_ALFLB", kind="veto1f_frozen_alflb", top_k=1, **base),
        CriticArmConfig(name="Veto1c_HashMoE", kind="veto1c_hash", top_k=1, **base),
        CriticArmConfig(name="Veto1d_SinkhornOnly", kind="veto1d_sinkhorn", top_k=1, **base),
        CriticArmConfig(name="Veto1e_SmoothSMoE", kind="veto1e_smooth", top_k=1, smooth_eps=0.35, **base),
        CriticArmConfig(name="Veto1g_SphericalKMeans_ALFLB", kind="veto1g_kmeans", top_k=1, **base),
        CriticArmConfig(name="Veto1i_TempSmooth_ALFLB", kind="veto1i_tempsmooth", top_k=1, **base),
        CriticArmConfig(name="CoherentMoE_NoStitch_K1", kind="coherent_nostitch", top_k=1, lambda_stitch=0.0, **base),
        CriticArmConfig(name="CoherentMoE_K1", kind="coherent", top_k=1, lambda_stitch=locked_lambda_stitch, **base),
        CriticArmConfig(name="CoherentMoE_K2", kind="coherent", top_k=2, lambda_stitch=locked_lambda_stitch, **base),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="AR101-03 Stage-0b Headroom Pre-Check & Full RL Probe")
    parser.add_argument("--mode", choices=["headroom", "full"], default="headroom")
    parser.add_argument("--suites", type=str, nargs="+", default=["mt10_blind", "dmc_humanoid_walk"])
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--dmc-steps", type=int, default=500_000)
    parser.add_argument("--warmup", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--utd-ratio", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-experts", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--eq-wc-hidden", type=int, default=384)
    parser.add_argument("--lambda-stitch", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--out-dir", type=str, default="out_stage0b")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32_info = enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    print(f"[Stage-0b {args.mode}] Device={device} ({fp32_info['gpu_name']}), suites={args.suites}, steps={args.steps}, seeds={args.seeds}")

    all_runs: List[Dict[str, Any]] = []
    for suite_name in args.suites:
        probe_env = make_env(suite_name, seed=args.seeds[0])
        arm_cfgs = build_arm_configs(
            suite_name=suite_name,
            env=probe_env,
            mode=args.mode,
            num_experts=args.num_experts,
            hidden_dim=args.hidden_dim,
            eq_wc_hidden=args.eq_wc_hidden,
            locked_lambda_stitch=args.lambda_stitch,
        )
        print(f"\n=== Suite: {suite_name} (obs={probe_env.obs_dim}, act={probe_env.act_dim}, max_steps={probe_env.max_steps}) ===")
        suite_steps = args.dmc_steps if suite_name.startswith("dmc_") else args.steps
        suite_envs = 10 if suite_name.startswith("mt10") else min(args.num_envs, 8)
        for cfg in arm_cfgs:
            for seed in args.seeds:
                res = train_sac_arm(
                    suite_name=suite_name,
                    cfg=cfg,
                    total_steps=suite_steps,
                    batch_size=args.batch_size,
                    warmup_steps=args.warmup,
                    eval_every=args.eval_every,
                    eval_episodes=args.eval_episodes,
                    seed=seed,
                    gamma=0.99,
                    device=device,
                    num_envs=suite_envs,
                    utd_ratio=args.utd_ratio,
                )
                all_runs.append(res)
                # Checkpoint save after every run so zero progress is lost
                atomic_write_json_no_bom(
                    out_dir / f"stage0b_{args.mode}_results.json",
                    {
                        "experiment": f"AR101-03_Stage0b_{args.mode}",
                        "fp32_env": fp32_info,
                        "config": vars(args),
                        "runs": all_runs,
                    },
                )

    print(f"[Stage-0b {args.mode}] Completed {len(all_runs)} runs.")


if __name__ == "__main__":
    main()
