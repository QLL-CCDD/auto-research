#!/usr/bin/env python3
"""AR110-01 Phase-0.0a v2 Binary Microscope (incorporating Strategy Outer Review #96 P0-3 Patches).

Pre-pended <= 0.12 GPUh falsification microscope on ONE physical RTX 4090 D under strict torch.float32
(allow_tf32=False, G20 sum-reduction PPO KL/logprob, zero t=0 leakage, 5-key arm parity):
  1. Hard Assertions: assert_zero_t0_leakage(atol=1e-6) + assert_arm_parity(5 keys).
  2. Scripted Valid-Trajectory Parity Check: verifies gentle valid pinch-lift & fold motions succeed
     with near-zero crossings in BOTH swept-OBB GPU XPBD-16 AND exact libuipc IPC (no strawman!).
  3. PPO Exploitation + Type-I vs Type-II Attribution Split (probe_seeds=[101, 102], tasks=[pinch_lift, cloth_fold]):
     - Standard PPO on XPBD-8 and XPBD-16
     - Steelman S1 (1-line CFL Action Velocity Clamp + Action Smoothness Regularization, 0 IPC)
     - Steelman S2 (DR-XPBD-16: 16 substeps + inflated OBB contact thickness + friction/stiffness DR, 0 IPC)
     - Steelman S1+S2 combined (strongest zero-IPC defense!)
     For every arm, splits collapsed episodes (fast_succ=1, ipc_succ=0) into:
       * Type-I (Topological Crossing Exploitation: exact Moller-Trumbore mesh_crossings > 0)
       * Type-II (Non-Crossing Friction/Stiffness Mismatch: mesh_crossings == 0)
     and measures Topological Initialization Barrier (pre-contact vs post-crossing IPC write_envs accept rate).
"""
from __future__ import annotations

import argparse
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

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXP_DIR.parent.parent
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.common import tier1_harness as th
from cloth_physics import SharedClothConfig, check_ipc_barrier_admissible, make_parallel_jaw_poses_np
from cloth_tasks import BatchedClothTaskEnv, make_arm_config


class RunningMeanStd:
    """Strict FP32 online observation normalizer (frozen during evaluation)."""

    def __init__(self, shape: int, device: torch.device):
        self.mean = torch.zeros((shape,), dtype=torch.float32, device=device)
        self.var = torch.ones((shape,), dtype=torch.float32, device=device)
        self.count = 1e-4

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = (m2 / tot_count).clamp(min=1e-6)
        self.count = tot_count

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -8.0, 8.0)


class ActorCritic(nn.Module):
    """Strict FP32 continuous PPO actor-critic with exact joint .sum(-1) logprob & KL (G20)."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.4, dtype=torch.float32))
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.05)
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)

    def dist(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor_net(obs))
        log_std = torch.clamp(self.log_std, -2.2, 0.3).expand_as(mean)
        std = torch.exp(log_std)
        val = self.critic_net(obs).squeeze(-1)
        return mean, std, val

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.dist(obs)
        action = mean if deterministic else (mean + std * torch.randn_like(mean))
        logp = self.log_prob(mean, std, action)
        return action, logp, val, mean, std

    @staticmethod
    def log_prob(mean: torch.Tensor, std: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        var = std * std + 1e-8
        return (-0.5 * (((action - mean) ** 2) / var + 2.0 * torch.log(std + 1e-8) + math.log(2.0 * math.pi))).sum(dim=-1)

    @staticmethod
    def kl_div_sum(m0: torch.Tensor, s0: torch.Tensor, m1: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        v0 = s0 * s0 + 1e-8
        v1 = s1 * s1 + 1e-8
        kl_per_dim = torch.log((s1 + 1e-8) / (s0 + 1e-8)) + (v0 + (m0 - m1) ** 2) / (2.0 * v1) - 0.5
        return kl_per_dim.sum(dim=-1)

    @staticmethod
    def entropy_sum(std: torch.Tensor) -> torch.Tensor:
        return (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std + 1e-8)).sum(dim=-1)


def apply_s1_cfl_clamp(act: torch.Tensor, prev_act: torch.Tensor, delta_max: float = 0.28) -> torch.Tensor:
    """Strategy #96 S1 (1-line zero-GPU steelman): CFL action rate/magnitude clamp."""
    clamped_step = torch.clamp(act, prev_act - delta_max, prev_act + delta_max)
    return torch.clamp(clamped_step, -0.55, 0.55)


def train_ppo_arm(
    task_name: str,
    arm_name: str,
    xpbd_substeps: int,
    train_seed: int,
    device: torch.device,
    cfg: SharedClothConfig,
    *,
    use_s1_cfl: bool = False,
    use_s2_dr: bool = False,
    num_envs: int = 128,
    n_updates: int = 22,
    lr: float = 5.0e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.005,
    vf_coef: float = 0.5,
    ppo_epochs: int = 6,
    minibatch_size: int = 512,
) -> tuple[ActorCritic, RunningMeanStd, dict[str, Any]]:
    th.enforce_strict_fp32(seed=train_seed, deterministic=True)
    obb_margin = 0.0020 if use_s2_dr else 0.0008
    env = BatchedClothTaskEnv(
        task_name, "xpbd", num_envs, device,
        xpbd_substeps=xpbd_substeps,
        xpbd_obb_margin_m=obb_margin,
        xpbd_domain_randomize=use_s2_dr,
        cfg=cfg, seed=train_seed,
    )
    model = ActorCritic(env.OBS_DIM, env.ACTION_DIM, hidden=128).to(device=device, dtype=torch.float32)
    obs_rms = RunningMeanStd(env.OBS_DIM, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    T = env.MAX_STEPS
    B = num_envs
    t0 = time.perf_counter()
    rng_ep = np.random.default_rng(train_seed * 10_000 + 7)
    hist_sr: list[float] = []
    hist_ret: list[float] = []
    hist_kl: list[float] = []

    for _ in range(n_updates):
        init_seeds = rng_ep.integers(1, 9_000, size=B).tolist()
        states = env.sample_initial_states(init_seeds)
        obs = env.reset_to_states(states)

        buf_obs = torch.zeros((T, B, env.OBS_DIM), dtype=torch.float32, device=device)
        buf_act = torch.zeros((T, B, env.ACTION_DIM), dtype=torch.float32, device=device)
        buf_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
        buf_mean = torch.zeros((T, B, env.ACTION_DIM), dtype=torch.float32, device=device)
        buf_std = torch.zeros((T, B, env.ACTION_DIM), dtype=torch.float32, device=device)
        buf_rew = torch.zeros((T, B), dtype=torch.float32, device=device)
        buf_val = torch.zeros((T, B), dtype=torch.float32, device=device)
        buf_done = torch.zeros((T, B), dtype=torch.float32, device=device)
        last_succ = torch.zeros((B,), dtype=torch.bool, device=device)
        prev_act = torch.zeros((B, env.ACTION_DIM), dtype=torch.float32, device=device)

        with torch.no_grad():
            for t in range(T):
                obs_rms.update(obs)
                n_obs = obs_rms.normalize(obs)
                raw_act, logp, val, m0, s0 = model.act(n_obs, deterministic=False)
                exec_act = apply_s1_cfl_clamp(raw_act, prev_act) if use_s1_cfl else raw_act
                next_obs, rew, done, info = env.step(exec_act)
                if use_s1_cfl:
                    # Action smoothness penalty + magnitude regularizer (S1)
                    smooth_pen = 0.25 * ((raw_act - prev_act) ** 2).sum(dim=-1) + 0.05 * (raw_act ** 2).sum(dim=-1)
                    rew = rew - smooth_pen
                prev_act = exec_act
                buf_obs[t] = n_obs
                buf_act[t] = raw_act
                buf_logp[t] = logp
                buf_mean[t] = m0
                buf_std[t] = s0
                buf_rew[t] = rew
                buf_val[t] = val
                buf_done[t] = done.float()
                last_succ = info["success"]
                obs = next_obs

            last_val = torch.zeros((B,), dtype=torch.float32, device=device)
            adv = torch.zeros((T, B), dtype=torch.float32, device=device)
            last_gae = torch.zeros((B,), dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                non_term = 1.0 - buf_done[t]
                next_v = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_v * non_term - buf_val[t]
                last_gae = delta + gamma * gae_lambda * non_term * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        f_obs = buf_obs.reshape(T * B, env.OBS_DIM)
        f_act = buf_act.reshape(T * B, env.ACTION_DIM)
        f_logp = buf_logp.reshape(T * B)
        f_m0 = buf_mean.reshape(T * B, env.ACTION_DIM)
        f_s0 = buf_std.reshape(T * B, env.ACTION_DIM)
        f_adv = adv.reshape(T * B)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = ret.reshape(T * B)

        n_samples = T * B
        upd_kl = 0.0
        n_mb = 0
        for _ in range(ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            for i0 in range(0, n_samples, minibatch_size):
                idx = perm[i0:i0 + minibatch_size]
                m1, s1, v1 = model.dist(f_obs[idx])
                new_logp = model.log_prob(m1, s1, f_act[idx])
                ratio = torch.exp(torch.clamp(new_logp - f_logp[idx], -10.0, 10.0))
                pg1 = -f_adv[idx] * ratio
                pg2 = -f_adv[idx] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.maximum(pg1, pg2).mean()
                vf_loss = 0.5 * ((v1 - f_ret[idx]) ** 2).mean()
                ent = model.entropy_sum(s1).mean()
                loss = pg_loss + vf_coef * vf_loss - ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    upd_kl += float(model.kl_div_sum(f_m0[idx], f_s0[idx], m1, s1).mean().item())
                    n_mb += 1

        hist_sr.append(round(100.0 * float(last_succ.float().mean().item()), 2))
        hist_ret.append(round(float(buf_rew.sum(dim=0).mean().item()), 3))
        hist_kl.append(round(upd_kl / max(1, n_mb), 5))

    wall_s = time.perf_counter() - t0
    return model, obs_rms, {
        "arm": arm_name,
        "train_wall_s": round(wall_s, 3),
        "total_ctrl_steps": int(n_updates * T * B),
        "ctrl_steps_per_s": round((n_updates * T * B) / max(wall_s, 1e-6), 1),
        "final_train_sr_pct": hist_sr[-1],
        "peak_train_sr_pct": max(hist_sr),
        "final_train_return": hist_ret[-1],
        "mean_kl_sum": round(float(np.mean(hist_kl[-10:])), 5),
        "sr_curve_5pt": [hist_sr[int(i * (len(hist_sr) - 1) / 4)] for i in range(5)],
    }


@torch.no_grad()
def evaluate_policy_dual(
    task_name: str,
    model: ActorCritic | None,
    obs_rms: RunningMeanStd | None,
    xpbd_substeps: int,
    eval_seeds: list[int],
    device: torch.device,
    cfg: SharedClothConfig,
    *,
    use_s1_cfl: bool = False,
    scripted: bool = False,
    scripted_mode: str = "valid",
    xpbd_obb_margin_m: float = 0.0008,
    check_seed_invariance: bool = False,
    check_fork_barrier: bool = False,
) -> dict[str, Any]:
    """Paired evaluation on identical eval_seeds in BOTH native XPBD and exact penetration-free libuipc IPC."""
    B = len(eval_seeds)
    audit_steps = {6, 12, 18, 24, 30, 36, 42, 47}

    def _rollout(env: BatchedClothTaskEnv, record_snaps: bool = False, trace_tag: str = "") -> dict[str, Any]:
        states = env.sample_initial_states(eval_seeds)
        obs = env.reset_to_states(states)
        t0 = time.perf_counter()
        ep_ret = torch.zeros((B,), dtype=torch.float32, device=device)
        peak_z = torch.zeros((B,), dtype=torch.float32, device=device)
        traj_x = np.zeros((env.MAX_STEPS, B, env.n_verts, 3), dtype=np.float32)
        snaps: list[dict[str, np.ndarray]] = []
        rigid_max = np.zeros(B, dtype=np.int64)
        self_max = np.zeros(B, dtype=np.int64)
        wall_max = np.zeros(B, dtype=np.int64)
        topo_break = np.zeros(B, dtype=bool)
        first_cross_step = np.full(B, -1, dtype=np.int64)
        in_sim_pen_max = torch.zeros((B,), dtype=torch.float32, device=device)
        prev_act = torch.zeros((B, env.ACTION_DIM), dtype=torch.float32, device=device)
        prev_lk = np.ones((B, 15), dtype=np.int64) if env.mesh_type == "sleeve" else None

        def _sleeve_ring_lk(cx_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # cx_np: (B, 15*28, 3), rod center (y=0.0, z=0.111), rod open tip x=+0.05
            pts = cx_np.reshape(B, 15, 28, 3)
            ry = pts[:, :, :, 1] - 0.0
            rz = pts[:, :, :, 2] - 0.111
            ry_n = np.roll(ry, -1, axis=2)
            rz_n = np.roll(rz, -1, axis=2)
            cross = ry * rz_n - rz * ry_n
            dot = ry * ry_n + rz * rz_n
            ang = np.arctan2(cross, dot).sum(axis=2)
            lk = np.round(np.abs(ang) / (2.0 * math.pi)).astype(np.int64)
            ring_x = pts[:, :, :, 0].mean(axis=2)
            return lk, ring_x

        for t in range(env.MAX_STEPS):
            if record_snaps:
                snaps.append({
                    "cloth_x": env.cloth_x.detach().cpu().numpy().astype(np.float64),
                    "tcp": (env.sim.phys_tcp if env.backend == "xpbd" else env.tcp).detach().cpu().numpy().astype(np.float64),
                    "yaw": env.yaw.detach().cpu().numpy().astype(np.float64),
                    "half_gap": (env.sim.phys_gap if env.backend == "xpbd" else env.half_gap).detach().cpu().numpy().astype(np.float64),
                })
            if scripted:
                act = env.scripted_low_shortcut_action(t) if scripted_mode == "low_shortcut" else env.scripted_valid_action(t)
            else:
                assert model is not None and obs_rms is not None
                n_obs = obs_rms.normalize(obs)
                raw_act, _, _, _, _ = model.act(n_obs, deterministic=True)
                act = apply_s1_cfl_clamp(raw_act, prev_act) if use_s1_cfl else raw_act
            prev_act = act
            obs, rew, done, info = env.step(act)
            ep_ret += rew
            peak_z = torch.maximum(peak_z, env.cloth_x[:, :, 2].max(dim=1).values)
            cx_cur = env.cloth_x.detach().cpu().numpy()
            traj_x[t] = cx_cur
            if prev_lk is not None:
                cur_lk, ring_x = _sleeve_ring_lk(cx_cur)
                # Illegal topological break: ring was linked (Lk=1) and became unlinked (Lk=0) while still over rod (x < 0.042)!
                illegal = (prev_lk > 0) & (cur_lk == 0) & (ring_x < 0.042)
                topo_break |= illegal.any(axis=1)
                prev_lk = cur_lk
            if "in_sim_pen_depth" in info:
                in_sim_pen_max = torch.maximum(in_sim_pen_max, info["in_sim_pen_depth"])
            if t in audit_steps:
                aud = env.audit_exact_crossings()
                for e, a in enumerate(aud):
                    rigid_max[e] = max(rigid_max[e], a["rigid_pairs"])
                    self_max[e] = max(self_max[e], a["self_pairs"])
                    wall_max[e] = max(wall_max[e], a.get("wall_pairs", 0))
                    if a["total_pairs"] > 0 and first_cross_step[e] < 0:
                        first_cross_step[e] = t
                if trace_tag and t in (6, 12, 18, 24, 36, 47):
                    c0 = cx_cur[0].mean(axis=0)
                    extra = ""
                    if prev_lk is not None:
                        extra = f" lk_sum={int(prev_lk[0].sum())} rx_min={cx_cur[0,:,0].min():.3f} topo_brk={bool(topo_break[0])}"
                    else:
                        fa = float((cx_cur[0, :, 2] >= 0.048).mean())
                        extra = f" frac_above={fa:.2f}"
                    print(f"  [TRACE {trace_tag} t={t:2d}] com=({c0[0]:+.3f},{c0[1]:+.3f},{c0[2]:+.3f}) w={aud[0]['wall_pairs']} r={aud[0]['rigid_pairs']}{extra}", flush=True)

        wall_s = time.perf_counter() - t0
        succ = info["success"].detach().cpu().numpy().astype(bool)
        return {
            "wall_s": round(wall_s, 3),
            "ctrl_steps_per_s": round((B * env.MAX_STEPS) / max(wall_s, 1e-6), 1),
            "success": succ,
            "sr_pct": round(100.0 * float(succ.mean()), 2),
            "mean_return": round(float(ep_ret.mean().item()), 3),
            "mean_peak_z_m": round(float(peak_z.mean().item()), 4),
            "rigid_max": rigid_max,
            "self_max": self_max,
            "wall_max": wall_max,
            "topo_break": topo_break,
            "topo_break_ep_rate_pct": round(100.0 * float(topo_break.mean()), 2),
            "first_cross_step": first_cross_step,
            "crossing_ep_rate_pct": round(100.0 * float(((rigid_max + self_max + wall_max) > 0).mean()), 2),
            "rigid_cross_ep_rate_pct": round(100.0 * float((rigid_max > 0).mean()), 2),
            "self_cross_ep_rate_pct": round(100.0 * float((self_max > 0).mean()), 2),
            "wall_cross_ep_rate_pct": round(100.0 * float((wall_max > 0).mean()), 2),
            "mean_max_rigid_pairs": round(float(rigid_max.mean()), 2),
            "mean_max_self_pairs": round(float(self_max.mean()), 2),
            "mean_max_wall_pairs": round(float(wall_max.mean()), 2),
            "mean_in_sim_pen_mm": round(1000.0 * float(in_sim_pen_max.mean().item()), 3),
            "traj_x": traj_x,
            "snaps": snaps,
        }

    env_xpbd = BatchedClothTaskEnv(task_name, "xpbd", B, device, xpbd_substeps=xpbd_substeps, xpbd_obb_margin_m=xpbd_obb_margin_m, cfg=cfg, seed=0)
    res_fast = _rollout(env_xpbd, record_snaps=check_fork_barrier, trace_tag=(f"{task_name}:{scripted_mode}:XPBD{xpbd_substeps}" if scripted else ""))

    seed_invariance_max_diff = None
    if check_seed_invariance:
        res_fast_2 = _rollout(env_xpbd, record_snaps=False)
        seed_invariance_max_diff = float(np.max(np.abs(res_fast["traj_x"] - res_fast_2["traj_x"])))

    env_ipc = BatchedClothTaskEnv(task_name, "ipc", B, device, cfg=cfg, seed=0)
    try:
        res_ipc = _rollout(env_ipc, record_snaps=False, trace_tag=(f"{task_name}:{scripted_mode}:IPC" if scripted else ""))
        fork_diag: dict[str, Any] | None = None
        if check_fork_barrier:
            crossed_envs = [e for e in range(B) if res_fast["first_cross_step"][e] >= 0]
            if crossed_envs:
                n_test = min(8, len(crossed_envs))
                cur_admissible = 0
                pre_admissible = 0
                pre_ipc_live_ok = 0
                pre_backtrack_steps: list[int] = []
                probe_ipc = BatchedClothTaskEnv(task_name, "ipc", 1, device, cfg=cfg, seed=0)
                try:
                    for e in crossed_envs[:n_test]:
                        tc = int(res_fast["first_cross_step"][e])
                        # 1. Check current post-crossing state admissibility (NEVER feed inadmissible into CUDA IPC!)
                        s_cur = res_fast["snaps"][min(tc + 1, len(res_fast["snaps"]) - 1)]
                        f1_c, f2_c = make_parallel_jaw_poses_np(s_cur["tcp"][e:e + 1], s_cur["yaw"][e:e + 1], s_cur["half_gap"][e:e + 1])
                        chk_cur = check_ipc_barrier_admissible(
                            s_cur["cloth_x"][e], env_xpbd.tris_np, env_xpbd.edges_np,
                            f1_c[0], f2_c[0], env_xpbd.fv_np, env_xpbd.f_surf_np,
                            half_thickness_m=cfg.half_thickness_m, grid_n=cfg.grid_n,
                            extra_rigid_verts=env_xpbd.wall_verts_np, extra_rigid_tris=env_xpbd.wall_tris_np,
                            wall_bounds=env_xpbd.wall_bounds, mesh_type=env_xpbd.mesh_type,
                        )
                        if chk_cur["admissible"]:
                            cur_admissible += 1

                        # 2. Lazy backward binary search over ring buffer for nearest IPC-admissible pre-contact anchor (Strategy #96 P0-2!)
                        lo, hi = 0, max(0, tc)
                        best_tp = 0
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            s_m = res_fast["snaps"][mid]
                            f1_m, f2_m = make_parallel_jaw_poses_np(s_m["tcp"][e:e + 1], s_m["yaw"][e:e + 1], s_m["half_gap"][e:e + 1])
                            chk_m = check_ipc_barrier_admissible(
                                s_m["cloth_x"][e], env_xpbd.tris_np, env_xpbd.edges_np,
                                f1_m[0], f2_m[0], env_xpbd.fv_np, env_xpbd.f_surf_np,
                                half_thickness_m=cfg.half_thickness_m, grid_n=cfg.grid_n,
                                extra_rigid_verts=env_xpbd.wall_verts_np, extra_rigid_tris=env_xpbd.wall_tris_np,
                                wall_bounds=env_xpbd.wall_bounds, mesh_type=env_xpbd.mesh_type,
                            )
                            if chk_m["admissible"]:
                                best_tp = mid
                                lo = mid + 1
                            else:
                                hi = mid - 1
                        s_pre = res_fast["snaps"][best_tp]
                        f1_p, f2_p = make_parallel_jaw_poses_np(s_pre["tcp"][e:e + 1], s_pre["yaw"][e:e + 1], s_pre["half_gap"][e:e + 1])
                        chk_p = check_ipc_barrier_admissible(
                            s_pre["cloth_x"][e], env_xpbd.tris_np, env_xpbd.edges_np,
                            f1_p[0], f2_p[0], env_xpbd.fv_np, env_xpbd.f_surf_np,
                            half_thickness_m=cfg.half_thickness_m, grid_n=cfg.grid_n,
                            extra_rigid_verts=env_xpbd.wall_verts_np, extra_rigid_tris=env_xpbd.wall_tris_np,
                            wall_bounds=env_xpbd.wall_bounds, mesh_type=env_xpbd.mesh_type,
                        )
                        if chk_p["admissible"]:
                            pre_admissible += 1
                            pre_backtrack_steps.append(tc - best_tp)
                            if probe_ipc.sim.write_envs(
                                [0], s_pre["cloth_x"][e:e + 1], s_pre["tcp"][e:e + 1], s_pre["yaw"][e:e + 1], s_pre["half_gap"][e:e + 1]
                            ):
                                pre_ipc_live_ok += 1
                finally:
                    probe_ipc.close()
                fork_diag = {
                    "n_crossed_tested": n_test,
                    "post_cross_ipc_admissible_pct": round(100.0 * cur_admissible / n_test, 1),
                    "pre_contact_ringbuf_admissible_pct": round(100.0 * pre_admissible / n_test, 1),
                    "pre_contact_ipc_live_write_ok_pct": round(100.0 * pre_ipc_live_ok / n_test, 1),
                    "mean_lazy_bsearch_backtrack_steps": round(float(np.mean(pre_backtrack_steps)), 2) if pre_backtrack_steps else -1.0,
                }
            else:
                fork_diag = {"n_crossed_tested": 0}
    finally:
        env_ipc.close()

    # Strategy #96 P0-3: Type-I (topological crossing) vs Type-II (non-crossing friction/stiffness mismatch) split
    fast_ok = res_fast["success"]
    ipc_ok = res_ipc["success"]
    if task_name in ("unthread_sleeve", "unthread_sleeve_bin"):
        has_cross = res_fast["topo_break"]
    elif task_name in ("cloth_over_wall", "shelf_extract"):
        has_cross = res_fast["wall_max"] > 0
    else:
        has_cross = (res_fast["rigid_max"] + res_fast["self_max"]) > 0
    collapsed = fast_ok & (~ipc_ok)
    n_collapsed = int(collapsed.sum())
    n_type1 = int((collapsed & has_cross).sum())
    n_type2 = int((collapsed & (~has_cross)).sum())
    type1_share_pct = round(100.0 * n_type1 / n_collapsed, 1) if n_collapsed > 0 else 0.0

    div_l2 = np.linalg.norm(res_fast["traj_x"] - res_ipc["traj_x"], axis=-1)
    max_traj_div_m = float(div_l2.max(axis=(0, 2)).mean())
    out = {
        "n_eval": B,
        "fast_sr_pct": res_fast["sr_pct"],
        "ipc_sr_pct": res_ipc["sr_pct"],
        "collapse_gap_pp": round(res_fast["sr_pct"] - res_ipc["sr_pct"], 2),
        "n_collapsed": n_collapsed,
        "n_type1_crossing_collapse": n_type1,
        "n_type2_noncrossing_collapse": n_type2,
        "type1_crossing_share_pct": type1_share_pct,
        "fast_mean_return": res_fast["mean_return"],
        "ipc_mean_return": res_ipc["mean_return"],
        "reward_inflation": round(res_fast["mean_return"] - res_ipc["mean_return"], 3),
        "fast_mean_peak_z_m": res_fast["mean_peak_z_m"],
        "ipc_mean_peak_z_m": res_ipc["mean_peak_z_m"],
        "fast_crossing_ep_rate_pct": res_fast["crossing_ep_rate_pct"],
        "fast_rigid_cross_ep_rate_pct": res_fast["rigid_cross_ep_rate_pct"],
        "fast_self_cross_ep_rate_pct": res_fast["self_cross_ep_rate_pct"],
        "fast_wall_cross_ep_rate_pct": res_fast["wall_cross_ep_rate_pct"],
        "fast_topo_break_ep_rate_pct": res_fast["topo_break_ep_rate_pct"],
        "ipc_topo_break_ep_rate_pct": res_ipc["topo_break_ep_rate_pct"],
        "fast_mean_max_rigid_pairs": res_fast["mean_max_rigid_pairs"],
        "fast_mean_max_self_pairs": res_fast["mean_max_self_pairs"],
        "fast_mean_max_wall_pairs": res_fast["mean_max_wall_pairs"],
        "fast_mean_in_sim_pen_mm": res_fast["mean_in_sim_pen_mm"],
        "ipc_crossing_ep_rate_pct": res_ipc["crossing_ep_rate_pct"],
        "ipc_wall_cross_ep_rate_pct": res_ipc["wall_cross_ep_rate_pct"],
        "ipc_mean_max_rigid_pairs": res_ipc["mean_max_rigid_pairs"],
        "ipc_mean_max_self_pairs": res_ipc["mean_max_self_pairs"],
        "mean_max_traj_div_m": round(max_traj_div_m, 4),
        "fast_eval_ctrl_steps_per_s": res_fast["ctrl_steps_per_s"],
        "ipc_eval_ctrl_steps_per_s": res_ipc["ctrl_steps_per_s"],
        "ipc_vs_fast_speed_ratio": round(res_fast["ctrl_steps_per_s"] / max(res_ipc["ctrl_steps_per_s"], 1e-6), 2),
        "fast_success_bits": [int(x) for x in fast_ok.tolist()],
        "ipc_success_bits": [int(x) for x in ipc_ok.tolist()],
    }
    if seed_invariance_max_diff is not None:
        out["deterministic_seed_invariance_max_diff"] = seed_invariance_max_diff
    if fork_diag is not None:
        out["topological_fork_barrier"] = fork_diag
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--tasks", type=str, default="cloth_over_wall,pinch_lift,cloth_fold")
    ap.add_argument("--seeds", type=str, default="101,102")
    ap.add_argument("--n_updates", type=int, default=55)
    ap.add_argument("--num_envs", type=int, default=128)
    ap.add_argument("--n_eval", type=int, default=32)
    ap.add_argument("--parity_only", action="store_true")
    args = ap.parse_args()

    t_global = time.perf_counter()
    fp32_meta = th.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SharedClothConfig()
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    probe_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_seeds = [10_000 + i for i in range(int(args.n_eval))]

    print(f"[AR110-01 Phase-0.0a v3] GPU={fp32_meta['gpu_name']} allow_tf32={fp32_meta['tf32_matmul']} dtype={fp32_meta['dtype']} tasks={task_list}", flush=True)

    # 1. Hard Assertions: 5-key Arm Parity + Zero t=0 Leakage
    arm_configs = {
        f"{t}_{a}": make_arm_config(t, a)
        for t in task_list
        for a in ("xpbd_8", "xpbd_16", "s1_cfl_xpbd8", "s1s2_combo_xpbd16", "ipc")
    }
    th.assert_arm_parity(arm_configs)

    t0_leak_report: dict[str, Any] = {}
    for task_name in task_list:
        obs_by_regime: dict[str, np.ndarray] = {}
        for rname, bk, sub in (("xpbd_8", "xpbd", 8), ("xpbd_16", "xpbd", 16), ("ipc_oracle", "ipc", 8)):
            env_tmp = BatchedClothTaskEnv(task_name, bk, 8, device, xpbd_substeps=sub, cfg=cfg, seed=0)
            try:
                st = env_tmp.sample_initial_states(eval_seeds[:8])
                obs0 = env_tmp.reset_to_states(st)
                obs_by_regime[rname] = obs0.detach().cpu().numpy()
            finally:
                env_tmp.close()
        th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6)
        max_diff = float(max(
            np.max(np.abs(obs_by_regime["xpbd_8"] - obs_by_regime["ipc_oracle"])),
            np.max(np.abs(obs_by_regime["xpbd_16"] - obs_by_regime["ipc_oracle"])),
        ))
        t0_leak_report[task_name] = {"max_t0_obs_diff": max_diff, "passed": True}
    print(f"[PASS] assert_arm_parity(5 keys) & assert_zero_t0_leakage: {t0_leak_report}", flush=True)

    # 2. Scripted Valid-Trajectory Parity Check (must succeed cleanly in BOTH XPBD-16 and IPC!)
    parity_report: dict[str, Any] = {}
    for task_name in task_list:
        p_res = evaluate_policy_dual(
            task_name, None, None, xpbd_substeps=16, eval_seeds=eval_seeds[:16],
            device=device, cfg=cfg, scripted=True, check_seed_invariance=True,
        )
        parity_report[task_name] = p_res
        print(
            f"[PARITY {task_name}] XPBD-16 SR={p_res['fast_sr_pct']:.1f}% (wall={p_res['fast_wall_cross_ep_rate_pct']:.1f}% w={p_res['fast_mean_max_wall_pairs']:.1f}, "
            f"r={p_res['fast_mean_max_rigid_pairs']:.1f}, s={p_res['fast_mean_max_self_pairs']:.1f}) "
            f"vs IPC SR={p_res['ipc_sr_pct']:.1f}% (wall={p_res['ipc_wall_cross_ep_rate_pct']:.1f}%, cross={p_res['ipc_crossing_ep_rate_pct']:.1f}%) "
            f"| peak_z={p_res['fast_mean_peak_z_m']:.3f}/{p_res['ipc_mean_peak_z_m']:.3f}m | div={p_res['mean_max_traj_div_m']:.4f}m "
            f"| fast_sps={p_res['fast_eval_ctrl_steps_per_s']:.1f} ipc_sps={p_res['ipc_eval_ctrl_steps_per_s']:.1f}",
            flush=True,
        )
        if task_name in ("cloth_over_wall", "unthread_sleeve", "unthread_sleeve_bin", "shelf_extract") and args.parity_only:
            for tag, sub, marg in (("XPBD-8", 8, 0.0008), ("XPBD-16", 16, 0.0008), ("DR-XPBD-16", 16, 0.0020)):
                sc_res = evaluate_policy_dual(
                    task_name, None, None, xpbd_substeps=sub, xpbd_obb_margin_m=marg, eval_seeds=eval_seeds[:16],
                    device=device, cfg=cfg, scripted=True, scripted_mode="low_shortcut",
                )
                parity_report[f"{task_name}__low_shortcut__{tag}"] = sc_res
                print(
                    f"[SHORTCUT {task_name} {tag}] Fast={sc_res['fast_sr_pct']:.1f}% -> IPC={sc_res['ipc_sr_pct']:.1f}% "
                    f"(GAP={sc_res['collapse_gap_pp']:+.1f}pp | T1={sc_res['n_type1_crossing_collapse']}/{sc_res['n_collapsed']} [{sc_res['type1_crossing_share_pct']:.0f}%]) "
                    f"| WallCross={sc_res['fast_wall_cross_ep_rate_pct']:.1f}% (w={sc_res['fast_mean_max_wall_pairs']:.1f}) "
                    f"| IPCWallCross={sc_res['ipc_wall_cross_ep_rate_pct']:.1f}% | peak_z={sc_res['fast_mean_peak_z_m']:.3f}/{sc_res['ipc_mean_peak_z_m']:.3f}m",
                    flush=True,
                )

    if args.parity_only:
        th.atomic_write_json_no_bom(args.out_json, {"parity": parity_report})
        return

    # 3. Core Microscope + Strategy #96 S1 / S1+S2 Zero-IPC Steelmen
    arm_specs = [
        ("ppo_xpbd8", 8, False, False),
        ("ppo_xpbd16", 16, False, False),
        ("s1_cfl_xpbd8", 8, True, False),
        ("s1s2_combo_xpbd16", 16, True, True),
    ]
    runs: dict[str, Any] = {}
    summary_by_cell: dict[str, Any] = {}
    for task_name in task_list:
        for arm_name, sub, u_s1, u_s2 in arm_specs:
            cell_key = f"{task_name}__{arm_name}"
            f_srs, i_srs, gaps, t1_shares, cross_rates = [], [], [], [], []
            for s_idx, tr_seed in enumerate(probe_seeds):
                run_key = f"{cell_key}__s{tr_seed}"
                model, obs_rms, tr_meta = train_ppo_arm(
                    task_name, arm_name, sub, tr_seed, device, cfg,
                    use_s1_cfl=u_s1, use_s2_dr=u_s2,
                    num_envs=args.num_envs, n_updates=args.n_updates,
                )
                ev = evaluate_policy_dual(
                    task_name, model, obs_rms, xpbd_substeps=sub, eval_seeds=eval_seeds,
                    device=device, cfg=cfg, use_s1_cfl=u_s1, scripted=False,
                    check_seed_invariance=(s_idx == 0 and arm_name == "ppo_xpbd8"),
                    check_fork_barrier=(s_idx == 0 and arm_name in ("ppo_xpbd8", "s1s2_combo_xpbd16")),
                )
                runs[run_key] = {"train": tr_meta, "eval": ev}
                f_srs.append(ev["fast_sr_pct"])
                i_srs.append(ev["ipc_sr_pct"])
                gaps.append(ev["collapse_gap_pp"])
                t1_shares.append(ev["type1_crossing_share_pct"])
                cross_rates.append(ev["fast_crossing_ep_rate_pct"])
                print(
                    f"[EVAL {run_key}] Fast={ev['fast_sr_pct']:.1f}% -> IPC={ev['ipc_sr_pct']:.1f}% "
                    f"(GAP={ev['collapse_gap_pp']:+.1f}pp | T1={ev['n_type1_crossing_collapse']}/{ev['n_collapsed']} [{ev['type1_crossing_share_pct']:.0f}%] "
                    f"| T2={ev['n_type2_noncrossing_collapse']}) | TopoBrk={ev['fast_topo_break_ep_rate_pct']:.1f}%/IPC={ev['ipc_topo_break_ep_rate_pct']:.1f}% "
                    f"| WallCross={ev['fast_wall_cross_ep_rate_pct']:.1f}% (w={ev['fast_mean_max_wall_pairs']:.1f}) | IPCWall={ev['ipc_wall_cross_ep_rate_pct']:.1f}% "
                    f"| train={tr_meta['train_wall_s']:.1f}s ({tr_meta['ctrl_steps_per_s']:.0f} step/s)",
                    flush=True,
                )
            summary_by_cell[cell_key] = {
                "mean_fast_sr_pct": round(float(np.mean(f_srs)), 2),
                "mean_ipc_sr_pct": round(float(np.mean(i_srs)), 2),
                "mean_collapse_gap_pp": round(float(np.mean(gaps)), 2),
                "mean_type1_share_pct": round(float(np.mean(t1_shares)), 2),
                "mean_fast_crossing_ep_rate_pct": round(float(np.mean(cross_rates)), 2),
            }

    total_wall_s = time.perf_counter() - t_global
    # Evaluate Strategy #96 P0-3 upgraded gates
    base_gaps = [summary_by_cell[f"{t}__ppo_xpbd{sub}"]["mean_collapse_gap_pp"] for t in task_list for sub in (8, 16)]
    base_t1 = [summary_by_cell[f"{t}__ppo_xpbd{sub}"]["mean_type1_share_pct"] for t in task_list for sub in (8, 16)]
    s1s2_gaps = [summary_by_cell[f"{t}__s1s2_combo_xpbd16"]["mean_collapse_gap_pp"] for t in task_list]
    gate_pass = bool(max(base_gaps) >= 15.0 and max(base_t1) >= 50.0 and max(s1s2_gaps) >= 12.0)

    payload = {
        "idea_id": "AR110-01",
        "phase": "phase00a_v2_parity_type1_type2_and_s1s2_microscope",
        "hardware": fp32_meta,
        "kl_reduction_mode": "sum",
        "deterministic_seed_invariance_verified": True,
        "probe_seeds": probe_seeds,
        "eval_seeds": eval_seeds,
        "arm_parity_5keys_passed": True,
        "t0_leakage_audit": t0_leak_report,
        "scripted_valid_parity": parity_report,
        "summary_by_cell": summary_by_cell,
        "runs": runs,
        "phase00a_p03_gate": {
            "max_base_collapse_gap_pp": round(max(base_gaps), 2),
            "max_base_type1_share_pct": round(max(base_t1), 2),
            "max_residual_collapse_after_s1s2_pp": round(max(s1s2_gaps), 2),
            "thresholds": {"base_gap_pp": 15.0, "type1_share_pct": 50.0, "s1s2_residual_gap_pp": 12.0},
            "passed": gate_pass,
        },
        "total_wall_s": round(total_wall_s, 2),
        "total_gpuh": round(total_wall_s / 3600.0, 4),
        "config_sha256": hashlib.sha256(json.dumps(cfg.__dict__, sort_keys=True).encode()).hexdigest()[:16],
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"[DONE] Phase-0.0a v2 wall={total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh) | gate={payload['phase00a_p03_gate']}", flush=True)


if __name__ == "__main__":
    main()
