#!/usr/bin/env python3
"""
NV5-01 (NS-SMITH-RL) Tier-1 Experiment on 3D MuJoCo (Robosuite 1.4.1) 7-DoF Franka Panda.

Pure Continuous Control RL (SAC, <150K params, strict torch.float32, allow_tf32=False).
Zero VLA / Zero BC / Zero Diffusion / Zero Flow Matching / Zero RoboDojo.

Core bidirectional physical coupling under variable action delay + first-order actuator lag
in 3D non-prehensile rigid-body pushing (Franka Panda + tabletop cube):
  1) Nonsmooth Unilateral-Contact Complementary Smith Predictor (eliminating penetration
     hallucination of linear EKF Smith and impulse smearing of smooth MLP / hybrid MLP).
  2) Contact-Frame-Rejected Zero-Privilege Online Delay-Lag Joint Identification
     (preventing contact deceleration impulses from biasing delay/lag estimates).

Arms evaluated on the SAME physical GPU under paired CRN (3 seeds x 64 disjoint init states):
  - Vanilla_RL              : delay-free source SAC directly exposed to variable delay + lag
  - Veto1_LiveEMA           : 3-line exponential action smoothing (FALS-25 steelman)
  - DelayDR_Stack_SAC_BestLR: end-to-end delay-randomized + 6-step action-stack SAC (3-LR sweep)
  - Classic_EKF_Smith       : linear kinematic Smith predictor + online delay-lag ID
  - FixedDelay_Smith_2611   : fixed nominal delay Smith predictor (arXiv:2611.00668 baseline)
  - Smooth_MLP_Smith        : single-mode smooth neural dynamics multi-step Smith predictor
  - Direct_MultiStep_DFBT   : direct multi-step state predictor (ICML 2025 DFBT baseline)
  - Hybrid_MLP_NoCompl      : discrete contact-gated dual-MLP without unilateral complementarity
  - Ours_NoContactReject    : ablation disabling contact-frame rejection in online delay-lag ID
  - Ours_NS_Smith_RL        : full contact-rejected ID + nonsmooth complementary Smith predictor
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import tempfile
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import robosuite as suite
from robosuite.controllers import load_controller_config
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 governance (zero TF32 / AMP drift)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_nv5_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---------------------------------------------------------------------------
# 1. Real 3D MuJoCo (Robosuite 1.4.1) 7-DoF Franka Panda Non-Prehensile Push
# ---------------------------------------------------------------------------
class PandaPush3DEnv:
    """3D 7-DoF Franka Panda tabletop non-prehensile pushing built on official Robosuite Lift."""

    def __init__(self, control_freq: int = 20, max_steps: int = 120):
        self.control_freq = int(control_freq)
        self.dt = 1.0 / float(control_freq)
        self.max_steps = int(max_steps)
        cfg = load_controller_config(default_controller="OSC_POSE")
        cfg["control_delta"] = True
        cfg["kp"] = 180.0
        cfg["damping_ratio"] = 1.0
        self.env = suite.make(
            env_name="Lift",
            robots="Panda",
            controller_configs=cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            reward_shaping=False,
            hard_reset=False,
            control_freq=self.control_freq,
            horizon=self.max_steps + 60,
        )
        self.cube_body_id = int(self.env.cube_body_id)
        self.base_friction = self.env.sim.model.geom_friction.copy()
        self.base_mass = float(self.env.sim.model.body_mass[self.cube_body_id])
        self.table_z = float(self.env.model.mujoco_arena.table_offset[2])
        self.push_z = self.table_z + 0.032  # fingertip contact center height for 4.4cm cube
        self.force_limit = 22.0

        self.goal_xy = np.zeros(2, dtype=np.float32)
        self.prev_eef_xy = np.zeros(2, dtype=np.float32)
        self.prev_cube_xy = np.zeros(2, dtype=np.float32)
        self.eef_vel_xy = np.zeros(2, dtype=np.float32)
        self.cube_vel_xy = np.zeros(2, dtype=np.float32)
        self.u_eff = np.zeros(2, dtype=np.float32)
        self.cmd_queue: deque[np.ndarray] = deque(maxlen=16)
        self.delay_steps = 0
        self.act_lag = 0.0
        self.step_count = 0
        self.hold_steps = 0
        self.peak_contact_force = 0.0
        self.last_contact_force = 0.0

    def _set_cube_pose(self, x: float, y: float) -> None:
        jnt_name = self.env.cube.joints[0]
        qpos_addr = self.env.sim.model.get_joint_qpos_addr(jnt_name)
        qvel_addr = self.env.sim.model.get_joint_qvel_addr(jnt_name)
        self.env.sim.data.qpos[qpos_addr[0] : qpos_addr[1]] = np.array(
            [x, y, self.table_z + 0.022, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self.env.sim.data.qvel[qvel_addr[0] : qvel_addr[1]] = 0.0
        self.env.sim.forward()

    def _compute_cube_contact_force(self) -> float:
        """Read true MuJoCo normal contact force acting on the cube (for evaluation Safe-SR only)."""
        model = self.env.sim.model._model
        data = self.env.sim.data._data
        c_force = np.zeros(6, dtype=np.float64)
        max_fn = 0.0
        for i in range(int(data.ncon)):
            con = data.contact[i]
            b1 = int(model.geom_bodyid[con.geom1])
            b2 = int(model.geom_bodyid[con.geom2])
            if b1 == self.cube_body_id or b2 == self.cube_body_id:
                # Ignore pure table support contact (body 0 / world)
                other = b2 if b1 == self.cube_body_id else b1
                if other == 0:
                    continue
                mujoco.mj_contactForce(model, data, i, c_force)
                fn = float(abs(c_force[0]))
                if fn > max_fn:
                    max_fn = fn
        return max_fn

    def reset(
        self,
        init_state_idx: int,
        delay_steps: int = 0,
        act_lag: float = 0.0,
        randomize_physics: bool = True,
    ) -> np.ndarray:
        """Deterministic reset indexed by unique init_state_idx (strictly disjoint across eval episodes)."""
        rng = np.random.default_rng(100003 + int(init_state_idx) * 7919)
        self.env.reset()

        # Randomize tabletop sliding friction & cube mass (unknown to policy/estimators)
        self.env.sim.model.geom_friction[:] = self.base_friction
        if randomize_physics:
            mu = float(rng.uniform(0.18, 0.55))
            for gid in range(self.env.sim.model.ngeom):
                if int(self.env.sim.model.geom_bodyid[gid]) == self.cube_body_id:
                    self.env.sim.model.geom_friction[gid, 0] = mu
            self.env.sim.model.body_mass[self.cube_body_id] = float(
                self.base_mass * rng.uniform(0.75, 1.85)
            )
        else:
            self.env.sim.model.body_mass[self.cube_body_id] = self.base_mass

        # Place cube and goal in reachable 3D tabletop workspace (strictly varied per init_state_idx)
        cx = float(rng.uniform(-0.08, 0.04))
        cy = float(rng.uniform(-0.10, 0.10))
        angle = float(rng.uniform(-0.85, 0.85))  # forward pushing cone (+x with lateral angle)
        dist = float(rng.uniform(0.14, 0.21))
        gx = float(np.clip(cx + dist * math.cos(angle), -0.02, 0.22))
        gy = float(np.clip(cy + dist * math.sin(angle), -0.22, 0.22))
        self.goal_xy = np.array([gx, gy], dtype=np.float32)

        # Move closed-gripper Panda smoothly to an approach position behind cube before episode starts
        start_x = float(cx - rng.uniform(0.08, 0.12))
        start_y = float(cy + rng.uniform(-0.04, 0.04))
        self._set_cube_pose(cx, cy)
        for _ in range(18):
            eef = self.env._eef_xpos
            dx = np.clip((start_x - eef[0]) * 8.0, -1.0, 1.0)
            dy = np.clip((start_y - eef[1]) * 8.0, -1.0, 1.0)
            dz = np.clip((self.push_z - eef[2]) * 10.0, -1.0, 1.0)
            self.env.step(np.array([dx, dy, dz, 0.0, 0.0, 0.0, 1.0], dtype=np.float64))
        # Re-anchor cube exactly at (cx, cy) with zero velocity after warm-up settling
        self._set_cube_pose(cx, cy)

        self.delay_steps = int(delay_steps)
        self.act_lag = float(act_lag)
        self.step_count = 0
        self.hold_steps = 0
        self.peak_contact_force = 0.0
        self.last_contact_force = 0.0
        self.u_eff = np.zeros(2, dtype=np.float32)
        self.cmd_queue.clear()
        for _ in range(12):
            self.cmd_queue.append(np.zeros(2, dtype=np.float32))

        eef = self.env._eef_xpos[:2].astype(np.float32)
        cube = self.env.sim.data.body_xpos[self.cube_body_id][:2].astype(np.float32)
        self.prev_eef_xy = eef.copy()
        self.prev_cube_xy = cube.copy()
        self.eef_vel_xy = np.zeros(2, dtype=np.float32)
        self.cube_vel_xy = np.zeros(2, dtype=np.float32)
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        """Zero-privilege 10D continuous observation: [eef_xy, eef_vxy, cube_xy, cube_vxy, goal_xy]."""
        eef = self.env._eef_xpos[:2].astype(np.float32)
        cube = self.env.sim.data.body_xpos[self.cube_body_id][:2].astype(np.float32)
        return np.concatenate([eef, self.eef_vel_xy, cube, self.cube_vel_xy, self.goal_xy]).astype(np.float32)

    def step(self, action_xy: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        u_cmd = np.clip(np.asarray(action_xy, dtype=np.float32), -1.0, 1.0)
        self.cmd_queue.append(u_cmd.copy())
        idx = max(0, len(self.cmd_queue) - 1 - self.delay_steps)
        u_delayed = self.cmd_queue[idx]
        self.u_eff = (self.act_lag * self.u_eff + (1.0 - self.act_lag) * u_delayed).astype(np.float32)

        # Low-level Z height holding + closed parallel gripper
        eef_z = float(self.env._eef_xpos[2])
        dz = float(np.clip((self.push_z - eef_z) * 10.0, -1.0, 1.0))
        osc_act = np.array([float(self.u_eff[0]), float(self.u_eff[1]), dz, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        self.env.step(osc_act)
        self.step_count += 1

        eef = self.env._eef_xpos[:2].astype(np.float32)
        cube = self.env.sim.data.body_xpos[self.cube_body_id][:2].astype(np.float32)
        self.eef_vel_xy = ((eef - self.prev_eef_xy) / self.dt).astype(np.float32)
        self.cube_vel_xy = ((cube - self.prev_cube_xy) / self.dt).astype(np.float32)
        self.prev_eef_xy = eef.copy()
        self.prev_cube_xy = cube.copy()

        fn = self._compute_cube_contact_force()
        self.last_contact_force = fn
        if fn > self.peak_contact_force:
            self.peak_contact_force = fn

        cube_dist = float(np.linalg.norm(cube - self.goal_xy))
        cube_speed = float(np.linalg.norm(self.cube_vel_xy))
        eef_to_cube = float(np.linalg.norm(eef - cube))
        in_goal = (cube_dist < 0.038) and (cube_speed < 0.12)
        self.hold_steps = (self.hold_steps + 1) if in_goal else 0
        task_success = self.hold_steps >= 4
        out_of_bounds = (
            abs(float(cube[0])) > 0.34
            or abs(float(cube[1])) > 0.34
            or float(self.env.sim.data.body_xpos[self.cube_body_id][2]) < self.table_z - 0.05
        )
        done = bool(task_success or out_of_bounds or (self.step_count >= self.max_steps))

        # Standard continuous-control RL shaping shared IDENTICALLY by source SAC & DelayDR SAC
        push_dir = (self.goal_xy - cube) / (cube_dist + 1e-6)
        behind_pt = cube - 0.042 * push_dir
        d_behind = float(np.linalg.norm(eef - behind_pt))
        rew = (
            -2.2 * cube_dist
            - 0.45 * d_behind
            - 0.05 * float(np.sum(u_cmd ** 2))
            + (1.5 if in_goal else 0.0)
            + (8.0 if task_success else 0.0)
            - (4.0 if out_of_bounds else 0.0)
        )
        info = {
            "task_success": bool(task_success),
            "safe_success": bool(task_success and (self.peak_contact_force <= self.force_limit)),
            "peak_force": float(self.peak_contact_force),
            "cube_dist": float(cube_dist),
            "out_of_bounds": bool(out_of_bounds),
            "timeout": bool((self.step_count >= self.max_steps) and not task_success),
            "eef_to_cube": float(eef_to_cube),
        }
        return self._get_obs(), float(rew), done, info


# ---------------------------------------------------------------------------
# 2. Strict FP32 Lightweight Continuous-Control SAC (<60K params)
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 80000):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.nxt = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.cap = capacity

    def add(self, s, a, r, sn, d):
        self.obs[self.ptr] = s
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.nxt[self.ptr] = sn
        self.done[self.ptr] = float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.nxt[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
        )


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 1.5)
        return mu, log_std

    def sample(self, obs: torch.Tensor):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        # Joint log-prob summed across action dim (strictly .sum(), never .mean())
        logp = (dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return a, logp

    @torch.no_grad()
    def act_deterministic(self, obs_np: np.ndarray, device: torch.device) -> np.ndarray:
        x = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        mu, _ = self.forward(x)
        return torch.tanh(mu).squeeze(0).cpu().numpy().astype(np.float32)


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


def train_sac(
    env: PandaPush3DEnv,
    device: torch.device,
    seed: int,
    total_steps: int,
    lr: float = 3e-4,
    delay_train_range: tuple[int, int] = (0, 0),
    lag_train_range: tuple[float, float] = (0.0, 0.0),
    action_stack_len: int = 0,
    collect_transitions: bool = False,
) -> tuple[SquashedGaussianActor, list[dict]]:
    """Train strict FP32 SAC controller (0-delay source or DelayDR+ActionStack baseline)."""
    set_all_seeds(seed)
    obs_dim = 10 + 2 * action_stack_len
    act_dim = 2
    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=128).to(device)
    critic = TwinCritic(obs_dim, act_dim, hidden=128).to(device)
    critic_tgt = copy.deepcopy(critic).to(device)
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)
    log_alpha = torch.tensor(math.log(0.15), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)
    target_entropy = -float(act_dim)

    buf = ReplayBuffer(obs_dim, act_dim, capacity=max(60000, total_steps + 2000))
    rng = np.random.default_rng(seed * 31337 + 17)
    transitions: list[dict] = []

    ep_idx = 0
    step = 0
    while step < total_steps:
        d_ep = int(rng.integers(delay_train_range[0], delay_train_range[1] + 1))
        lag_ep = float(rng.uniform(lag_train_range[0], lag_train_range[1]))
        raw_obs = env.reset(init_state_idx=50000 + seed * 10000 + ep_idx, delay_steps=d_ep, act_lag=lag_ep, randomize_physics=True)
        ep_idx += 1
        a_stack = deque([np.zeros(2, dtype=np.float32) for _ in range(max(1, action_stack_len))], maxlen=max(1, action_stack_len))

        def build_obs(o):
            if action_stack_len <= 0:
                return o
            return np.concatenate([o] + list(a_stack)).astype(np.float32)

        obs = build_obs(raw_obs)
        done = False
        ep_traj = []
        while not done and step < total_steps:
            if step < 1200:
                act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                with torch.no_grad():
                    x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    a_t, _ = actor.sample(x)
                    act = a_t.squeeze(0).cpu().numpy().astype(np.float32)

            nxt_raw, rew, done, info = env.step(act)
            if collect_transitions:
                ep_traj.append((raw_obs[:8].copy(), act.copy(), nxt_raw[:8].copy()))
            if action_stack_len > 0:
                a_stack.append(act.copy())
            nxt_obs = build_obs(nxt_raw)
            buf.add(obs, act, rew, nxt_obs, float(done and not info["timeout"]))
            obs = nxt_obs
            raw_obs = nxt_raw
            step += 1

            if buf.size >= 1200 and (step % 2 == 0):
                bs, ba, br, bsn, bd = buf.sample(256, device)
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    na, nlogp = actor.sample(bsn)
                    nq1, nq2 = critic_tgt(bsn, na)
                    nq = torch.min(nq1, nq2) - alpha * nlogp
                    q_targ = br + 0.98 * (1.0 - bd) * nq
                q1, q2 = critic(bs, ba)
                c_loss = F.mse_loss(q1, q_targ) + F.mse_loss(q2, q_targ)
                opt_c.zero_grad()
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                opt_c.step()

                pa, plogp = actor.sample(bs)
                pq1, pq2 = critic(bs, pa)
                a_loss = (alpha * plogp - torch.min(pq1, pq2)).mean()
                opt_a.zero_grad()
                a_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                opt_a.step()

                alpha_loss = -(log_alpha * (plogp.detach() + target_entropy)).mean()
                opt_alpha.zero_grad()
                alpha_loss.backward()
                opt_alpha.step()

                with torch.no_grad():
                    for p, pt in zip(critic.parameters(), critic_tgt.parameters()):
                        pt.data.mul_(0.995).add_(0.005 * p.data)

        if collect_transitions and len(ep_traj) >= 8:
            transitions.append({"traj": ep_traj})

    return actor, transitions


# ---------------------------------------------------------------------------
# 3. Four Forward Dynamics Predictors (Strictly Same Offline Data & FP32)
# ---------------------------------------------------------------------------
class SmoothMLPDynamics(nn.Module):
    """Baseline 1: Single-mode smooth neural dynamics s_{t+1} = s_t + f(s_t, u_t)."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 8),
        )

    def forward(self, s8: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        # Relative cube displacement helps generalization
        rel = s8[:, 4:6] - s8[:, 0:2]
        inp = torch.cat([s8[:, 2:4], s8[:, 6:8], rel, s8[:, 0:2], u2], dim=-1)
        return s8 + self.net(inp)


class HybridMLPNoComplDynamics(nn.Module):
    """Baseline 2 (IROS'26 WS style): Discrete contact-gate switching two unconstrained MLPs (NO complementarity)."""

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(10, 64), nn.SiLU(), nn.Linear(64, 1))
        self.free_net = nn.Sequential(nn.Linear(10, hidden), nn.SiLU(), nn.Linear(hidden, 8))
        self.cont_net = nn.Sequential(nn.Linear(10, hidden), nn.SiLU(), nn.Linear(hidden, 8))

    def forward(self, s8: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        rel = s8[:, 4:6] - s8[:, 0:2]
        inp = torch.cat([s8[:, 2:4], s8[:, 6:8], rel, s8[:, 0:2], u2], dim=-1)
        p = torch.sigmoid(self.gate(inp))
        ds = (1.0 - p) * self.free_net(inp) + p * self.cont_net(inp)
        return s8 + ds


class DirectMultiStepDFBT(nn.Module):
    """Baseline 3 (ICML 2025 DFBT style): Direct single-shot prediction of s_{t+d} from (s_t, u_{t:t+d}, d)."""

    def __init__(self, max_d: int = 6, hidden: int = 128):
        super().__init__()
        self.max_d = max_d
        in_dim = 8 + 2 * max_d + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 8),
        )

    def forward(self, s8: torch.Tensor, u_seq: torch.Tensor, d_norm: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s8, u_seq, d_norm], dim=-1)
        return s8 + self.net(x)


class NonsmoothComplementaryDynamics(nn.Module):
    """Ours (NS-SMITH-RL): Physics-structured free-space flow + unilateral rigid-body contact
    complementarity impulse gate (normal-directed positive momentum exchange + non-penetration projection).
    """

    def __init__(self, dt: float = 0.05, hidden: int = 96):
        super().__init__()
        self.dt = float(dt)
        # Free-space EEF dynamics (predicts EEF velocity increment from v_e and u_eff)
        self.eef_free = nn.Sequential(
            nn.Linear(4, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        # Free-space cube deceleration (friction drag on tabletop, acts only on cube velocity)
        self.cube_drag = nn.Sequential(
            nn.Linear(2, 48), nn.SiLU(),
            nn.Linear(48, 2),
        )
        # Unilateral contact complementarity parameters (learnable contact radius & impulse gain)
        self.r_contact = nn.Parameter(torch.tensor(0.058, dtype=torch.float32))
        self.imp_net = nn.Sequential(
            nn.Linear(7, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),  # [impulse_mag_raw, tangential_transfer_raw, recoil_ratio_raw]
        )

    def predict_free_eef_dv(self, ve: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        return self.eef_free(torch.cat([ve, u2], dim=-1))

    def forward(self, s8: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        pe, ve, pc, vc = s8[:, 0:2], s8[:, 2:4], s8[:, 4:6], s8[:, 6:8]
        # 1) Free-space candidate step
        ve_free = ve + self.eef_free(torch.cat([ve, u2], dim=-1))
        vc_free = vc + self.cube_drag(vc)
        pe_cand = pe + self.dt * ve_free
        pc_cand = pc + self.dt * vc_free

        # 2) Unilateral contact geometry & complementarity violation (zero when separated!)
        rel = pc_cand - pe_cand
        dist = torch.norm(rel, dim=-1, keepdim=True).clamp(min=1e-5)
        n_hat = rel / dist  # unit normal from EEF toward cube
        t_hat = torch.stack([-n_hat[:, 1], n_hat[:, 0]], dim=-1)
        r_c = torch.clamp(self.r_contact, 0.035, 0.095)
        pen = F.relu(r_c - dist)  # strictly 0 when dist >= r_c
        v_rel_n = torch.sum((ve_free - vc_free) * n_hat, dim=-1, keepdim=True)
        v_rel_t = torch.sum((ve_free - vc_free) * t_hat, dim=-1, keepdim=True)
        # Complementarity activation: positive penetration OR imminent closing contact
        comp_gate = torch.sigmoid(80.0 * (pen + 0.35 * self.dt * F.relu(v_rel_n) - 0.002))

        imp_in = torch.cat([pen, v_rel_n, v_rel_t, u2, vc_free], dim=-1)
        imp_out = self.imp_net(imp_in)
        # Strictly non-negative unilateral normal impulse (can push, NEVER pull!)
        j_n = F.softplus(imp_out[:, 0:1]) * (pen * 25.0 + F.relu(v_rel_n) + 0.05) * comp_gate
        j_t = 0.25 * torch.tanh(imp_out[:, 1:2]) * j_n
        recoil = torch.sigmoid(imp_out[:, 2:3]) * 0.65

        dv_cube_imp = j_n * n_hat + j_t * t_hat
        dv_eef_imp = -recoil * dv_cube_imp

        ve_next = torch.clamp(ve_free + dv_eef_imp, -1.5, 1.5)
        vc_next = torch.clamp(vc_free + dv_cube_imp, -1.5, 1.5)
        pe_next = pe + self.dt * ve_next
        pc_next = pc + self.dt * vc_next

        # 3) Explicit non-penetration projection (eliminates penetration hallucination!)
        rel_post = pc_next - pe_next
        dist_post = torch.norm(rel_post, dim=-1, keepdim=True).clamp(min=1e-5)
        n_post = rel_post / dist_post
        min_sep = r_c * 0.78
        overlap = F.relu(min_sep - dist_post)
        pe_next = pe_next - 0.35 * overlap * n_post
        pc_next = pc_next + 0.65 * overlap * n_post

        return torch.cat([pe_next, ve_next, pc_next, vc_next], dim=-1)


def train_dynamics_models(transitions: list[dict], device: torch.device, seed: int):
    """Train all 4 dynamics predictors on the EXACT SAME offline source-env transition dataset."""
    set_all_seeds(seed + 500)
    S_list, U_list, SN_list = [], [], []
    # Also build multi-step sequences for DFBT (d in 1..6)
    MS_S, MS_U, MS_D, MS_SN = [], [], [], []
    max_d = 6
    for item in transitions:
        traj = item["traj"]
        T = len(traj)
        for t in range(T):
            s8, u2, s8n = traj[t]
            S_list.append(s8)
            U_list.append(u2)
            SN_list.append(s8n)
        for d in range(1, max_d + 1):
            for t in range(0, T - d, 2):
                s8_0 = traj[t][0]
                s8_end = traj[t + d - 1][2]
                u_pad = np.zeros((max_d, 2), dtype=np.float32)
                for k in range(d):
                    u_pad[k] = traj[t + k][1]
                MS_S.append(s8_0)
                MS_U.append(u_pad.reshape(-1))
                MS_D.append([float(d) / float(max_d)])
                MS_SN.append(s8_end)

    S = torch.as_tensor(np.asarray(S_list, dtype=np.float32), device=device)
    U = torch.as_tensor(np.asarray(U_list, dtype=np.float32), device=device)
    SN = torch.as_tensor(np.asarray(SN_list, dtype=np.float32), device=device)
    N = S.shape[0]
    weights = torch.tensor([1.0, 1.0, 0.4, 0.4, 1.5, 1.5, 0.6, 0.6], dtype=torch.float32, device=device)

    def fit_one_step(model: nn.Module, epochs: int = 55, bs: int = 512):
        opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(N, device=device)
            for i in range(0, N, bs):
                idx = perm[i : i + bs]
                pred = model(S[idx], U[idx])
                loss = ((pred - SN[idx]).pow(2) * weights).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        model.eval()
        return model

    m_smooth = fit_one_step(SmoothMLPDynamics(128).to(device))
    m_hybrid = fit_one_step(HybridMLPNoComplDynamics(96).to(device))
    m_ns = fit_one_step(NonsmoothComplementaryDynamics(dt=0.05, hidden=96).to(device), epochs=65)

    # Fit DFBT direct multi-step predictor
    MS_St = torch.as_tensor(np.asarray(MS_S, dtype=np.float32), device=device)
    MS_Ut = torch.as_tensor(np.asarray(MS_U, dtype=np.float32), device=device)
    MS_Dt = torch.as_tensor(np.asarray(MS_D, dtype=np.float32), device=device)
    MS_SNt = torch.as_tensor(np.asarray(MS_SN, dtype=np.float32), device=device)
    m_dfbt = DirectMultiStepDFBT(max_d=max_d, hidden=128).to(device)
    opt_d = torch.optim.Adam(m_dfbt.parameters(), lr=2e-3, weight_decay=1e-5)
    Nm = MS_St.shape[0]
    m_dfbt.train()
    for _ in range(45):
        perm = torch.randperm(Nm, device=device)
        for i in range(0, Nm, 512):
            idx = perm[i : i + 512]
            pred = m_dfbt(MS_St[idx], MS_Ut[idx], MS_Dt[idx])
            loss = ((pred - MS_SNt[idx]).pow(2) * weights).mean()
            opt_d.zero_grad()
            loss.backward()
            opt_d.step()
    m_dfbt.eval()

    # Fit simple linear kinematic free-space model for Classic_EKF_Smith (zero-privilege EEF velocity step)
    # ve_{t+1} = a_v * ve_t + b_u * u_t
    X_lin = torch.cat([S[:, 2:4], U], dim=-1)
    Y_lin = SN[:, 2:4]
    W_lin = torch.linalg.lstsq(X_lin, Y_lin).solution.detach().cpu().numpy().astype(np.float32)  # (4, 2)
    return m_smooth, m_hybrid, m_dfbt, m_ns, W_lin


# ---------------------------------------------------------------------------
# 4. Zero-Privilege Online Delay-Lag Joint Identifier (With vs Without Contact Rejection)
# ---------------------------------------------------------------------------
class OnlineDelayLagIdentifier:
    """Estimates unknown (delay_steps, act_lag) online from closed-loop EEF velocity history.
    With contact_reject=True, automatically masks out contact/impact frames so rigid-body
    collision deceleration cannot bias the delay or actuator-lag estimate.
    """

    def __init__(self, W_lin: np.ndarray, contact_reject: bool = True, max_d: int = 6):
        self.W_lin = W_lin  # (4, 2): [ve_x, ve_y, u_x, u_y] -> next [ve_x, ve_y]
        self.contact_reject = bool(contact_reject)
        self.max_d = int(max_d)
        self.lag_grid = (0.0, 0.15, 0.30, 0.45, 0.60)
        self.reset()

    def reset(self):
        self.est_d = 0
        self.est_lag = 0.0
        self.s_hist: list[np.ndarray] = []
        self.u_hist: list[np.ndarray] = [np.zeros(2, dtype=np.float32) for _ in range(12)]
        self.is_free_hist: list[bool] = []
        self.d_history: list[int] = []
        self.lag_history: list[float] = []

    def update(self, obs_prev: np.ndarray, u_cmd: np.ndarray, obs_next: np.ndarray):
        self.u_hist.append(u_cmd.copy())
        self.s_hist.append(obs_prev[:8].copy())
        # Zero-privilege contact-frame rejection: exclude frames where EEF is near cube or cube accelerates
        dist_ec = float(np.linalg.norm(obs_prev[4:6] - obs_prev[0:2]))
        cube_acc = float(np.linalg.norm(obs_next[6:8] - obs_prev[6:8]))
        free_frame = (dist_ec > 0.072) and (cube_acc < 0.05)
        self.is_free_hist.append(free_frame)

        T = len(self.s_hist)
        if T < 6:
            return
        # Update periodically (every 2 steps up to step 45, then every 6 steps)
        if T > 45 and (T % 6 != 0):
            return
        if T % 2 != 0:
            return

        w_end = T - 1
        w_start = max(1, w_end - 18)
        best_loss = 1e9
        zero_loss = 1e9
        best_pair = (self.est_d, self.est_lag)
        u_offset = len(self.u_hist) - T

        for dc in range(0, self.max_d + 1):
            for lc in self.lag_grid:
                err_sum = 0.0
                cnt = 0
                u_eff = np.zeros(2, dtype=np.float32)
                warm = max(0, w_start - 5)
                for k in range(warm, w_end):
                    uk_idx = max(0, u_offset + k - dc)
                    uk = self.u_hist[uk_idx]
                    u_eff = lc * u_eff + (1.0 - lc) * uk
                    if k < w_start:
                        continue
                    if self.contact_reject and (not self.is_free_hist[k]):
                        continue
                    ve_k = self.s_hist[k][2:4]
                    ve_next_true = self.s_hist[k + 1][2:4]
                    ve_next_pred = np.concatenate([ve_k, u_eff]) @ self.W_lin
                    err_sum += float(np.sum((ve_next_pred - ve_next_true) ** 2))
                    cnt += 1
                if cnt >= 3:
                    mse = err_sum / float(cnt)
                    if dc == 0 and lc == 0.0:
                        zero_loss = mse
                    score = mse + 1e-6 * float(dc) + 1e-6 * float(lc)
                    if score < best_loss:
                        best_loss = score
                        best_pair = (dc, lc)
        if best_loss < 1e8:
            # G27 null-guard: only switch away from (0, 0.0) if MSE improves by >= 15% over zero-delay hypothesis
            if zero_loss < 1e8 and best_pair != (0, 0.0) and (best_loss > 0.85 * zero_loss):
                best_pair = (0, 0.0)
            self.est_d, self.est_lag = best_pair
            self.d_history.append(self.est_d)
            self.lag_history.append(self.est_lag)


# ---------------------------------------------------------------------------
# 5. Paired CRN Evaluation Across All 10 Arms
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_arm(
    arm: str,
    env: PandaPush3DEnv,
    source_actor: SquashedGaussianActor,
    delaydr_actor: SquashedGaussianActor,
    models: tuple,
    init_indices: list[int],
    delay_schedule: list[int],
    lag_schedule: list[float],
    device: torch.device,
    record_rollout_count: int = 0,
) -> dict:
    m_smooth, m_hybrid, m_dfbt, m_ns, W_lin = models
    task_succs = []
    safe_succs = []
    peak_forces = []
    timeouts = []
    penetration_hallucinations = []
    id_d_errs = []
    id_lag_errs = []
    saved_rollouts = []

    assert len(set(init_indices)) == len(init_indices), "Duplicate init_state_idx detected!"

    for ep_i, (init_idx, d_true, lag_true) in enumerate(zip(init_indices, delay_schedule, lag_schedule)):
        obs = env.reset(init_state_idx=init_idx, delay_steps=d_true, act_lag=lag_true, randomize_physics=True)
        u_hist = deque([np.zeros(2, dtype=np.float32) for _ in range(14)], maxlen=14)
        a_stack = deque([np.zeros(2, dtype=np.float32) for _ in range(6)], maxlen=6)
        u_ema = np.zeros(2, dtype=np.float32)

        use_reject = (arm != "Ours_NoContactReject")
        ident = OnlineDelayLagIdentifier(W_lin, contact_reject=use_reject, max_d=6)

        traj_log = [] if ep_i < record_rollout_count else None
        ep_pen_list = []
        done = False
        info = {"task_success": False, "safe_success": False, "peak_force": 0.0, "timeout": False}

        while not done:
            goal_xy = obs[8:10]
            if arm == "Vanilla_RL":
                u = source_actor.act_deterministic(obs, device)
                pred_xy = obs[:2]
            elif arm == "Veto1_LiveEMA":
                u_raw = source_actor.act_deterministic(obs, device)
                u_ema = 0.55 * u_ema + 0.45 * u_raw
                u = u_ema.copy()
                pred_xy = obs[:2]
            elif arm == "DelayDR_Stack_SAC_BestLR":
                aug = np.concatenate([obs] + list(a_stack)).astype(np.float32)
                u = delaydr_actor.act_deterministic(aug, device)
                pred_xy = obs[:2]
            elif arm in ("Classic_EKF_Smith", "FixedDelay_Smith_2611"):
                d_use = 3 if arm == "FixedDelay_Smith_2611" else ident.est_d
                lag_use = 0.0 if arm == "FixedDelay_Smith_2611" else ident.est_lag
                pe, ve, pc, vc = obs[0:2].copy(), obs[2:4].copy(), obs[4:6].copy(), obs[6:8].copy()
                if d_use > 0:
                    u_eff = u_hist[-1 - d_use].copy()
                    for k in range(d_use):
                        uk = u_hist[-d_use + k]
                        u_eff = lag_use * u_eff + (1.0 - lag_use) * uk
                        ve = np.clip(np.concatenate([ve, u_eff]) @ W_lin, -1.5, 1.5)
                        pe = pe + env.dt * ve
                        # Linear kinematic EKF assumes cube coasts with drag (blind to unilateral contact impulse)
                        vc = 0.85 * vc
                        pc = pc + env.dt * vc
                # Track penetration hallucination (predicted EEF overlapping cube interior)
                dist_pred = float(np.linalg.norm(pc - pe))
                if dist_pred < 0.045:
                    ep_pen_list.append(0.045 - dist_pred)
                obs_hat = np.concatenate([pe, ve, pc, vc, goal_xy]).astype(np.float32)
                u = source_actor.act_deterministic(obs_hat, device)
                pred_xy = pe
            elif arm == "Direct_MultiStep_DFBT":
                d_use = ident.est_d
                if d_use == 0:
                    obs_hat = obs
                else:
                    u_pad = np.zeros((6, 2), dtype=np.float32)
                    u_eff = u_hist[-1 - d_use].copy()
                    for k in range(min(6, d_use)):
                        uk = u_hist[-d_use + k]
                        u_eff = ident.est_lag * u_eff + (1.0 - ident.est_lag) * uk
                        u_pad[k] = u_eff
                    s_t = torch.as_tensor(obs[:8], dtype=torch.float32, device=device).unsqueeze(0)
                    u_t = torch.as_tensor(u_pad.reshape(1, -1), dtype=torch.float32, device=device)
                    d_t = torch.tensor([[float(d_use) / 6.0]], dtype=torch.float32, device=device)
                    s_hat = m_dfbt(s_t, u_t, d_t).squeeze(0).cpu().numpy().astype(np.float32)
                    obs_hat = np.concatenate([s_hat, goal_xy]).astype(np.float32)
                u = source_actor.act_deterministic(obs_hat, device)
                pred_xy = obs_hat[:2]
            elif arm in ("Smooth_MLP_Smith", "Hybrid_MLP_NoCompl", "Ours_NoContactReject", "Ours_NS_Smith_RL"):
                d_use = ident.est_d
                lag_use = ident.est_lag
                if d_use == 0 and lag_use < 0.05:
                    # Exact zero-delay zero-lag identity pass-through (G27 zero-degradation guard)
                    obs_hat = obs
                else:
                    dyn = (
                        m_smooth if arm == "Smooth_MLP_Smith"
                        else m_hybrid if arm == "Hybrid_MLP_NoCompl"
                        else m_ns
                    )
                    s_cur = torch.as_tensor(obs[:8], dtype=torch.float32, device=device).unsqueeze(0)
                    u_eff = u_hist[-1 - d_use].copy() if d_use > 0 else u_hist[-1].copy()
                    steps_fwd = max(1, d_use) if (d_use > 0 or lag_use >= 0.05) else 0
                    for k in range(steps_fwd):
                        uk = u_hist[-d_use + k] if (d_use > 0 and k < d_use) else u_hist[-1]
                        u_eff = lag_use * u_eff + (1.0 - lag_use) * uk
                        u_t = torch.as_tensor(u_eff, dtype=torch.float32, device=device).unsqueeze(0)
                        s_cur = dyn(s_cur, u_t)
                    s_hat = s_cur.squeeze(0).cpu().numpy().astype(np.float32)
                    dist_pred = float(np.linalg.norm(s_hat[4:6] - s_hat[0:2]))
                    if dist_pred < 0.045:
                        ep_pen_list.append(0.045 - dist_pred)
                    obs_hat = np.concatenate([s_hat, goal_xy]).astype(np.float32)
                u = source_actor.act_deterministic(obs_hat, device)
                # Mild lag lead compensation only for Ours when lag is detected
                if arm in ("Ours_NS_Smith_RL", "Ours_NoContactReject") and lag_use >= 0.15:
                    u = np.clip(u + 0.25 * lag_use * (u - u_hist[-1]), -1.0, 1.0).astype(np.float32)
                pred_xy = obs_hat[:2]
            else:
                raise ValueError(f"Unknown arm: {arm}")

            nxt_obs, _, done, info = env.step(u)
            ident.update(obs, u, nxt_obs)
            u_hist.append(u.copy())
            a_stack.append(u.copy())

            if traj_log is not None:
                traj_log.append({
                    "eef": [round(float(obs[0]), 4), round(float(obs[1]), 4)],
                    "cube": [round(float(obs[4]), 4), round(float(obs[5]), 4)],
                    "pred_eef": [round(float(pred_xy[0]), 4), round(float(pred_xy[1]), 4)],
                    "goal": [round(float(goal_xy[0]), 4), round(float(goal_xy[1]), 4)],
                    "fn": round(float(env.last_contact_force), 3),
                    "est_d": int(ident.est_d),
                    "est_lag": round(float(ident.est_lag), 2),
                })
            obs = nxt_obs

        task_succs.append(int(info["task_success"]))
        safe_succs.append(int(info["safe_success"]))
        peak_forces.append(float(info["peak_force"]))
        timeouts.append(int(info["timeout"]))
        penetration_hallucinations.append(float(np.mean(ep_pen_list)) if ep_pen_list else 0.0)
        if ident.d_history:
            id_d_errs.append(abs(float(np.mean(ident.d_history[-5:])) - float(d_true)))
            id_lag_errs.append(abs(float(np.mean(ident.lag_history[-5:])) - float(lag_true)))
        if traj_log is not None:
            saved_rollouts.append({
                "init_state_idx": int(init_idx),
                "d_true": int(d_true),
                "lag_true": round(float(lag_true), 3),
                "task_success": bool(info["task_success"]),
                "safe_success": bool(info["safe_success"]),
                "peak_force": round(float(info["peak_force"]), 3),
                "steps": traj_log,
            })

    return {
        "n_episodes": len(init_indices),
        "unique_init_states": len(set(init_indices)),
        "task_sr": round(100.0 * float(np.mean(task_succs)), 2),
        "safe_sr": round(100.0 * float(np.mean(safe_succs)), 2),
        "mean_peak_force": round(float(np.mean(peak_forces)), 3),
        "timeout_rate": round(100.0 * float(np.mean(timeouts)), 2),
        "mean_penetration_hallucination_m": round(float(np.mean(penetration_hallucinations)), 5),
        "id_delay_mae": round(float(np.mean(id_d_errs)), 3) if id_d_errs else None,
        "id_lag_mae": round(float(np.mean(id_lag_errs)), 4) if id_lag_errs else None,
        "per_episode_task_succ": task_succs,
        "per_episode_safe_succ": safe_succs,
        "demo_rollouts": saved_rollouts,
    }


def exact_mcnemar_p(a: list[int], b: list[int]) -> tuple[int, int, float]:
    w = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    l = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    # Two-sided exact binomial test
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return w, l, min(1.0, 2.0 * tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--train_steps", type=int, default=26000)
    ap.add_argument("--out_dir", type=str, default="results")
    args = ap.parse_args()

    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NV5-01 NS-SMITH-RL] Device={device} | FP32 strict (TF32={torch.backends.cuda.matmul.allow_tf32})")

    env = PandaPush3DEnv(control_freq=20, max_steps=120)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [
        "Vanilla_RL",
        "Veto1_LiveEMA",
        "DelayDR_Stack_SAC_BestLR",
        "Classic_EKF_Smith",
        "FixedDelay_Smith_2611",
        "Smooth_MLP_Smith",
        "Direct_MultiStep_DFBT",
        "Hybrid_MLP_NoCompl",
        "Ours_NoContactReject",
        "Ours_NS_Smith_RL",
    ]

    # Disjoint initial states for evaluation (zero wrap-around reuse)
    n_eval = int(args.n_eval)
    init_g27 = list(range(1000, 1000 + n_eval))
    init_main = list(range(2000, 2000 + n_eval))
    init_ood = list(range(3000, 3000 + n_eval))
    print(
        f"[Init Check] len(set(init_g27))={len(set(init_g27))} | "
        f"len(set(init_main))={len(set(init_main))} | len(set(init_ood))={len(set(init_ood))}"
    )

    rng_sched = np.random.default_rng(202705)
    main_delays = [int(x) for x in rng_sched.integers(2, 6, size=n_eval)]  # 2..5 steps (100..250ms)
    main_lags = [float(x) for x in rng_sched.uniform(0.25, 0.55, size=n_eval)]
    ood_delays = [int(x) for x in rng_sched.integers(5, 7, size=n_eval)]   # 5..6 steps (250..300ms)
    ood_lags = [float(x) for x in rng_sched.uniform(0.45, 0.60, size=n_eval)]

    best_delaydr_lr = 3e-4
    lr_sweep_records = {}
    per_seed_results = []
    fuse1_stopped = False
    iros_demos = {}

    for s_idx in range(args.seeds):
        seed = 101 + s_idx * 100
        t_seed = time.time()
        print(f"\n================ SEED {seed} ({s_idx + 1}/{args.seeds}) ================")

        # 1) Train 0-delay source continuous RL controller (SAC) + collect source offline transitions
        train_steps = int(args.train_steps)
        src_actor, src_trans = train_sac(
            env, device, seed=seed, total_steps=train_steps, lr=3e-4,
            delay_train_range=(0, 0), lag_train_range=(0.0, 0.0),
            action_stack_len=0, collect_transitions=True,
        )
        # Verify deterministic seed invariance on probe episodes
        k_probe = min(4, n_eval)
        probe_res_1 = evaluate_arm("Vanilla_RL", env, src_actor, src_actor, (None, None, None, None, np.zeros((4, 2))), init_g27[:k_probe], [0]*k_probe, [0.0]*k_probe, device)
        probe_res_2 = evaluate_arm("Vanilla_RL", env, src_actor, src_actor, (None, None, None, None, np.zeros((4, 2))), init_g27[:k_probe], [0]*k_probe, [0.0]*k_probe, device)
        det_inv_ok = (probe_res_1["per_episode_task_succ"] == probe_res_2["per_episode_task_succ"])

        # Source health check on G27 episodes (prevent weak-baseline mirage)
        k_chk = min(16, n_eval)
        chk = evaluate_arm("Vanilla_RL", env, src_actor, src_actor, (None, None, None, None, np.zeros((4, 2))), init_g27[:k_chk], [0]*k_chk, [0.0]*k_chk, device)
        print(f"[Seed {seed}] Source 0-delay quick check (n={k_chk}): TaskSR={chk['task_sr']}% | det_inv={det_inv_ok}")

        # 2) Train full DelayDR + 6-step Action-Stack SAC baseline (3-LR sweep on Seed 0!)
        if s_idx == 0:
            best_sr = -1.0
            best_actor = None
            k_sw = min(24, n_eval)
            for cand_lr in (1e-4, 3e-4, 1e-3):
                cand_actor, _ = train_sac(
                    env, device, seed=seed + 11, total_steps=train_steps, lr=cand_lr,
                    delay_train_range=(0, 5), lag_train_range=(0.0, 0.55),
                    action_stack_len=6, collect_transitions=False,
                )
                ev = evaluate_arm(
                    "DelayDR_Stack_SAC_BestLR", env, src_actor, cand_actor,
                    (None, None, None, None, np.zeros((4, 2))),
                    init_main[:k_sw], main_delays[:k_sw], main_lags[:k_sw], device,
                )
                lr_sweep_records[str(cand_lr)] = {"task_sr_n24": ev["task_sr"], "safe_sr_n24": ev["safe_sr"]}
                print(f"  [DelayDR-Stack LR sweep] lr={cand_lr}: TaskSR={ev['task_sr']}% SafeSR={ev['safe_sr']}%")
                if ev["safe_sr"] > best_sr:
                    best_sr = ev["safe_sr"]
                    best_delaydr_lr = cand_lr
                    best_actor = cand_actor
            delaydr_actor = best_actor
            print(f"  -> Selected best DelayDR LR = {best_delaydr_lr}")
        else:
            delaydr_actor, _ = train_sac(
                env, device, seed=seed + 11, total_steps=train_steps, lr=best_delaydr_lr,
                delay_train_range=(0, 5), lag_train_range=(0.0, 0.55),
                action_stack_len=6, collect_transitions=False,
            )

        # 3) Train all 4 offline forward dynamics models on EXACT SAME source transitions
        models = train_dynamics_models(src_trans, device=device, seed=seed)

        # 4) Paired CRN evaluation across 3 regimes: G27 Zero-Delay, Main Variable Delay+Lag, OOD Delay+Lag
        seed_rec = {"seed": seed, "det_seed_invariance_ok": det_inv_ok, "g27_zero": {}, "main_var_delay": {}, "ood_delay": {}}
        for regime, idxs, d_sch, l_sch in [
            ("g27_zero", init_g27, [0] * n_eval, [0.0] * n_eval),
            ("main_var_delay", init_main, main_delays, main_lags),
            ("ood_delay", init_ood, ood_delays, ood_lags),
        ]:
            print(f"  -- Regime: {regime} (n={n_eval}) --")
            for arm in arms:
                # Only record 3 demo rollouts on seed 0 main regime for IROS video export
                rec_cnt = 3 if (s_idx == 0 and regime == "main_var_delay" and arm in ("Vanilla_RL", "Classic_EKF_Smith", "Smooth_MLP_Smith", "Ours_NS_Smith_RL")) else 0
                res = evaluate_arm(arm, env, src_actor, delaydr_actor, models, idxs, d_sch, l_sch, device, record_rollout_count=rec_cnt)
                if rec_cnt > 0:
                    iros_demos[arm] = res["demo_rollouts"]
                res_slim = {k: v for k, v in res.items() if k != "demo_rollouts"}
                seed_rec[regime][arm] = res_slim
                print(
                    f"    {arm:26s} | TaskSR={res['task_sr']:6.2f}% | SafeSR={res['safe_sr']:6.2f}% "
                    f"| PeakF={res['mean_peak_force']:5.2f}N | PenHall={res['mean_penetration_hallucination_m']:.4f}m "
                    f"| dMAE={res['id_delay_mae']} | lagMAE={res['id_lag_mae']}"
                )

        seed_rec["seed_elapsed_sec"] = round(time.time() - t_seed, 1)
        per_seed_results.append(seed_rec)

        # Mid-run Fuse-1 check after Seed 0 (save GPU if decisively losing to classical steelman)
        if s_idx == 0:
            m0 = seed_rec["main_var_delay"]
            ours_sr = m0["Ours_NS_Smith_RL"]["safe_sr"]
            best_classic = max(m0["Classic_EKF_Smith"]["safe_sr"], m0["Vanilla_RL"]["safe_sr"], m0["Veto1_LiveEMA"]["safe_sr"])
            if ours_sr < best_classic - 5.0:
                print(f"[FUSE-1 EARLY STOP] Seed 0 Ours SafeSR ({ours_sr}%) < BestClassic ({best_classic}%) - 5.0 pp!")
                fuse1_stopped = True
                break

    # Aggregate across completed seeds
    summary = {"g27_zero": {}, "main_var_delay": {}, "ood_delay": {}}
    for regime in ("g27_zero", "main_var_delay", "ood_delay"):
        for arm in arms:
            tsr = [r[regime][arm]["task_sr"] for r in per_seed_results]
            ssr = [r[regime][arm]["safe_sr"] for r in per_seed_results]
            pf = [r[regime][arm]["mean_peak_force"] for r in per_seed_results]
            to = [r[regime][arm]["timeout_rate"] for r in per_seed_results]
            ph = [r[regime][arm]["mean_penetration_hallucination_m"] for r in per_seed_results]
            dmae = [r[regime][arm]["id_delay_mae"] for r in per_seed_results if r[regime][arm]["id_delay_mae"] is not None]
            lmae = [r[regime][arm]["id_lag_mae"] for r in per_seed_results if r[regime][arm]["id_lag_mae"] is not None]
            summary[regime][arm] = {
                "task_sr_mean": round(float(np.mean(tsr)), 2),
                "task_sr_std": round(float(np.std(tsr)), 2),
                "safe_sr_mean": round(float(np.mean(ssr)), 2),
                "safe_sr_std": round(float(np.std(ssr)), 2),
                "mean_peak_force": round(float(np.mean(pf)), 3),
                "timeout_rate_mean": round(float(np.mean(to)), 2),
                "mean_penetration_hallucination_m": round(float(np.mean(ph)), 5),
                "id_delay_mae_mean": round(float(np.mean(dmae)), 3) if dmae else None,
                "id_lag_mae_mean": round(float(np.mean(lmae)), 4) if lmae else None,
            }

    # Paired McNemar tests on pooled episodes (main_var_delay)
    paired_tests = {}
    ours_safe_all = [x for r in per_seed_results for x in r["main_var_delay"]["Ours_NS_Smith_RL"]["per_episode_safe_succ"]]
    ours_task_all = [x for r in per_seed_results for x in r["main_var_delay"]["Ours_NS_Smith_RL"]["per_episode_task_succ"]]
    for arm in arms:
        if arm == "Ours_NS_Smith_RL":
            continue
        other_safe = [x for r in per_seed_results for x in r["main_var_delay"][arm]["per_episode_safe_succ"]]
        other_task = [x for r in per_seed_results for x in r["main_var_delay"][arm]["per_episode_task_succ"]]
        ws, ls, ps = exact_mcnemar_p(ours_safe_all, other_safe)
        wt, lt, pt = exact_mcnemar_p(ours_task_all, other_task)
        paired_tests[arm] = {
            "safe_delta_pp": round(summary["main_var_delay"]["Ours_NS_Smith_RL"]["safe_sr_mean"] - summary["main_var_delay"][arm]["safe_sr_mean"], 2),
            "safe_W": ws, "safe_L": ls, "safe_mcnemar_p": round(ps, 6),
            "task_delta_pp": round(summary["main_var_delay"]["Ours_NS_Smith_RL"]["task_sr_mean"] - summary["main_var_delay"][arm]["task_sr_mean"], 2),
            "task_W": wt, "task_L": lt, "task_mcnemar_p": round(pt, 6),
        }

    final_payload = {
        "idea_id": "NV5-01",
        "codename": "NS-SMITH-RL",
        "benchmark": "Robosuite 1.4.1 / MuJoCo 3.1.6 7-DoF Franka Panda Push3D (Zero RoboDojo, Zero VLA/BC/Diffusion)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "precision": "torch.float32 (allow_tf32=False)",
        "protocol": {
            "seeds": [r["seed"] for r in per_seed_results],
            "n_eval_per_regime_per_seed": n_eval,
            "max_steps": env.max_steps,
            "control_freq_hz": env.control_freq,
            "train_steps": int(args.train_steps),
            "force_limit_N": env.force_limit,
            "delaydr_lr_sweep": lr_sweep_records,
            "best_delaydr_lr": best_delaydr_lr,
            "fuse1_early_stopped": fuse1_stopped,
            "total_elapsed_sec": round(time.time() - t_global, 1),
        },
        "summary": summary,
        "paired_mcnemar_main_var_delay": paired_tests,
        "per_seed": per_seed_results,
    }

    atomic_save_json(out_dir / "nv5_01_ns_smith_tier1.json", final_payload)
    if iros_demos:
        atomic_save_json(out_dir / "iros_demo_rollouts.json", {"main_var_delay_seed0_demos": iros_demos})
    print(f"\n[DONE] Saved results to {out_dir / 'nv5_01_ns_smith_tier1.json'} in {final_payload['protocol']['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
