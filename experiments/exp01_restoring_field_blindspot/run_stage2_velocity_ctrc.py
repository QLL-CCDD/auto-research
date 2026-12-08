#!/usr/bin/env python3
"""
VAL-01 Stage 2 Experiment: Velocity-Field CTRC, Horizon-Aware TRS, Exact RACE, & 6-DoF Peg-in-Hole
==================================================================================================
攻关 1 (Flow Matching 速度场级 v-CTRC 与 x_t 泄露消融):
  在 OT Conditional Flow Matching 中，v_j* - v_i* = (a_j* - z) - (a_i* - z) = a_j* - a_i* = Δa*。
  对比四种 Flow 训练方案：
    (a) flow_standard: 标准 OT Flow Matching
    (b) flow_ode_ctrc: Stage 1 的 4-step ODE 终态差分损失 (慢且梯度稀释)
    (c) flow_vctrc_sep: 在各自插值点 x_t^i, x_t^j 上算速度场差分 (消融：暴露 x_t 信息泄露捷径!)
    (d) flow_vctrc_mid (Ours, 5行): 在共享中点插值 x̄_t = (1-t)z + t(a_i*+a_j*)/2 上算
        || (v_θ(x̄_t, t, s_j) - v_θ(x̄_t, t, s_i)) - Δa* ||^2，零 ODE 展开、零泄露，直接监督 ∂v_θ/∂s！
  同时给 Action-Chunking 加入 chunk_ctrc_ours，验证 MLP / Chunk / Flow 三大架构全覆盖救活！

攻关 2 (Exact RACE + OMN + Horizon-Aware TRS + RACE+H-TRS 互补融合):
  100% 忠实复现 RACE (Kim et al., arXiv:2611.05838, Algorithm 1 & 2) 与
  Off-Manifold Norm (OMN, Pan et al., ICLR 2026, Eq. 5)，按 RACE 论文标准指标汇报：
  Spearman ρ ↑, Hit@1 ↑, Hit@3 ↑, MMRV ↓, nRegret ↓, Top-3 Mean SR ↑。
  提出 Horizon-Aware TRS (H-TRS)：从物理闭环执行步长 k 第一性原理出发，在统一窗口 W=4 上
  对比策略实际执行轨迹与跨轨迹汇聚未来专家差分，精准消除单步 TRS 对开环 Chunk 策略的高估。

攻关 3 (高维 6-DoF 窄孔装配基准扩展):
  新增 6-DoF 末端位姿+姿态漏斗插孔环境 (18D 物理状态 + 可选 24D 捷径 = 42D 观测, 6D 动作)，
  验证 v-CTRC 与 H-TRS 在高维多轴位姿+旋转耦合接触操作中的普适有效性。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, kendalltau


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. 环境 A (2D ContactSlot) & 环境 B (6-DoF Peg-in-Hole with SO(3) Funneling)
# ---------------------------------------------------------------------------
class ContactSlot2DEnv:
    name = "slot_2d"
    phys_dim = 6
    act_dim = 2
    action_groups = [(0, 2)]  # 单平移加速度组

    def __init__(self, dt: float = 0.05, max_steps: int = 90, device: str = "cuda"):
        self.dt = dt
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.slot_x_start = 0.12
        self.slot_x_end = 0.85
        self.slot_half_w = 0.068
        self.goal_x = 0.80

    @staticmethod
    def slot_center_y(x: torch.Tensor) -> torch.Tensor:
        return 0.08 * torch.sin(3.2 * (x - 0.12))

    def expert_action(self, state: torch.Tensor) -> torch.Tensor:
        x, y, vx, vy = state[..., 0], state[..., 1], state[..., 2], state[..., 3]
        cy = self.slot_center_y(torch.clamp(x + 0.06, self.slot_x_start, self.slot_x_end))
        in_funnel = torch.sigmoid((x + 0.25) * 6.0)
        y_ref = in_funnel * cy + (1.0 - in_funnel) * (0.15 * y)
        near_slot = torch.sigmoid((x + 0.10) * 10.0)
        ky = 5.5 + 14.0 * near_slot
        dy_damp = 2.6 + 2.4 * near_slot
        y_err = y - y_ref
        align_gate = torch.exp(-((y_err / 0.12) ** 2))
        vx_target = 0.36 + 0.24 * align_gate * (1.0 - 0.35 * near_slot)
        entry_zone = ((x > -0.05) & (x < 0.20)).float()
        vx_target = vx_target * (1.0 - 0.55 * entry_zone * (1.0 - align_gate))
        ax = 5.5 * (vx_target - vx)
        ay = -ky * y_err - dy_damp * vy
        return torch.clamp(torch.stack([ax, ay], dim=-1), -2.5, 2.5)

    def make_obs(self, pos: torch.Tensor, vel: torch.Tensor, step_idx: torch.Tensor,
                 shortcut_dim: int = 0, init_pos: torch.Tensor | None = None) -> torch.Tensor:
        goal_y = self.slot_center_y(torch.full_like(pos[..., 0], self.goal_x))
        base = torch.stack([
            pos[..., 0], pos[..., 1], vel[..., 0], vel[..., 1],
            self.goal_x - pos[..., 0], goal_y - pos[..., 1]
        ], dim=-1)
        if shortcut_dim <= 0:
            return base
        t_norm = (step_idx.float() / float(self.max_steps)).unsqueeze(-1)
        if init_pos is None:
            init_pos = torch.zeros_like(pos)
        raw = torch.cat([t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm), init_pos], dim=-1)
        reps = (shortcut_dim + raw.shape[-1] - 1) // raw.shape[-1]
        return torch.cat([base, raw.repeat(1, reps)[..., :shortcut_dim]], dim=-1)

    def step_physics(self, pos: torch.Tensor, vel: torch.Tensor, action: torch.Tensor,
                     act_noise_std: float = 0.0, lateral_gust: float = 0.0):
        act = torch.clamp(action, -2.5, 2.5)
        if act_noise_std > 0.0:
            act = act + torch.randn_like(act) * act_noise_std
        if lateral_gust != 0.0:
            act = act.clone()
            act[..., 1] = act[..., 1] + lateral_gust
        cy = self.slot_center_y(torch.clamp(pos[..., 0], self.slot_x_start, self.slot_x_end))
        entry_unstable = torch.exp(-(((pos[..., 0] - 0.08) / 0.18) ** 2))
        drift_y = 1.6 * entry_unstable * torch.tanh(3.0 * (pos[..., 1] - cy))
        acc = torch.stack([act[..., 0] - 0.45 * vel[..., 0], act[..., 1] - 0.45 * vel[..., 1] + drift_y], dim=-1)
        next_vel = torch.clamp(vel + self.dt * acc, -1.6, 1.6)
        next_pos = pos + self.dt * next_vel

        in_slot_x = (next_pos[..., 0] >= self.slot_x_start) & (next_pos[..., 0] <= self.slot_x_end)
        cy_next = self.slot_center_y(torch.clamp(next_pos[..., 0], self.slot_x_start, self.slot_x_end))
        wall_pen = torch.abs(next_pos[..., 1] - cy_next) - self.slot_half_w
        hit_wall = in_slot_x & (wall_pen > 0.0)
        hard_crash = in_slot_x & (wall_pen > 0.014)
        soft_rub = hit_wall & (~hard_crash)
        if soft_rub.any():
            sign_y = torch.sign(next_pos[..., 1] - cy_next)
            next_pos = torch.where(
                soft_rub.unsqueeze(-1),
                torch.stack([next_pos[..., 0] - 0.012, cy_next + sign_y * self.slot_half_w], dim=-1),
                next_pos,
            )
            next_vel = torch.where(
                soft_rub.unsqueeze(-1),
                torch.stack([0.25 * next_vel[..., 0], -0.45 * next_vel[..., 1]], dim=-1),
                next_vel,
            )
        out_bounds = (next_pos[..., 0] < -1.1) | (next_pos[..., 0] > 1.05) | (torch.abs(next_pos[..., 1]) > 0.75)
        crashed = hard_crash | out_bounds
        reached = (next_pos[..., 0] >= self.goal_x) & (torch.abs(next_pos[..., 1] - cy_next) <= 0.055) & (~crashed)
        return next_pos, next_vel, crashed, reached

    @torch.no_grad()
    def collect_expert_demos(self, n_traj: int, seed: int = 0, shortcut_dim: int = 0, demo_act_noise: float = 0.05):
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        trajs_s, trajs_obs, trajs_a = [], [], []
        collected, attempts = 0, 0
        while collected < n_traj and attempts < n_traj * 4:
            attempts += 1
            pos = torch.cat([
                -0.78 + 0.16 * torch.rand(1, device=self.device, generator=g),
                -0.38 + 0.76 * torch.rand(1, device=self.device, generator=g),
            ], dim=-1).unsqueeze(0)
            vel = torch.zeros_like(pos)
            init_pos = pos.clone()
            ep_s, ep_obs, ep_a = [], [], []
            ok = False
            for t in range(self.max_steps):
                st = torch.tensor([t], device=self.device)
                base_s = self.make_obs(pos, vel, st, shortcut_dim=0)
                obs = self.make_obs(pos, vel, st, shortcut_dim=shortcut_dim, init_pos=init_pos)
                act = self.expert_action(base_s)
                act_exec = torch.clamp(act + torch.randn(act.shape, device=self.device, generator=g) * demo_act_noise, -2.5, 2.5)
                ep_s.append(base_s.squeeze(0))
                ep_obs.append(obs.squeeze(0))
                ep_a.append(act.squeeze(0))
                pos, vel, crashed, reached = self.step_physics(pos, vel, act_exec)
                if crashed.item():
                    break
                if reached.item():
                    ok = True
                    break
            if ok and len(ep_s) >= 20:
                trajs_s.append(torch.stack(ep_s))
                trajs_obs.append(torch.stack(ep_obs))
                trajs_a.append(torch.stack(ep_a))
                collected += 1
        return {
            "states": torch.cat(trajs_s, dim=0),
            "obs": torch.cat(trajs_obs, dim=0),
            "actions": torch.cat(trajs_a, dim=0),
            "trajs_s": trajs_s,
            "trajs_obs": trajs_obs,
            "trajs_a": trajs_a,
            "n_traj": collected,
            "pos_slice": slice(0, 2),
            "state_slice": slice(0, 4),
        }

    @torch.no_grad()
    def evaluate(self, policy: nn.Module, n_episodes: int = 128, seed: int = 999,
                 shortcut_dim: int = 0, perturbed: bool = False,
                 is_chunk: bool = False, exec_k: int = 4, is_flow: bool = False) -> float:
        policy.eval()
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        act_noise_std = 0.14 if perturbed else 0.06
        lateral_gust = 0.22 if perturbed else 0.0
        init_shift_y = 0.05 if perturbed else 0.0

        x0 = -0.78 + 0.16 * torch.rand(n_episodes, device=self.device, generator=g)
        y0 = -0.38 + 0.76 * torch.rand(n_episodes, device=self.device, generator=g) + init_shift_y
        pos = torch.stack([x0, y0], dim=-1)
        vel = torch.zeros_like(pos)
        init_pos = pos.clone()

        active = torch.ones(n_episodes, dtype=torch.bool, device=self.device)
        success = torch.zeros(n_episodes, dtype=torch.bool, device=self.device)
        chunk_buf = None
        for t in range(self.max_steps):
            if not active.any():
                break
            st = torch.full((n_episodes,), t, device=self.device)
            obs = self.make_obs(pos, vel, st, shortcut_dim=shortcut_dim, init_pos=init_pos)
            if is_chunk:
                if t % exec_k == 0 or chunk_buf is None:
                    chunk_buf = policy(obs)
                act = chunk_buf[:, t % exec_k, :]
            elif is_flow:
                z = torch.randn(n_episodes, self.act_dim, device=self.device, generator=g) * 0.5
                act = policy.sample(obs, z=z)
            else:
                act = policy(obs)
            next_pos, next_vel, crashed, reached = self.step_physics(
                pos, vel, act, act_noise_std=act_noise_std, lateral_gust=lateral_gust
            )
            pos = torch.where(active.unsqueeze(-1), next_pos, pos)
            vel = torch.where(active.unsqueeze(-1), next_vel, vel)
            success = success | (active & reached)
            active = active & (~(crashed | reached))
        return float(success.float().mean().item())


class SixDofPegInsertEnv:
    """
    高维 6-DoF 接触装配「圆孔插销 (Peg-in-Hole)」环境：
      - 末端位姿 pose = [x, y, z, rx, ry, rz] ∈ R^6 (位置 + 姿态轴角偏差)
      - 末端速度 twist = [vx, vy, vz, wx, wy, wz] ∈ R^6
      - 目标相对位姿 rel = goal_pose - pose ∈ R^6
      -> 核心物理状态 s ∈ R^{18}，外加可选 24-dim 本体/时间相位捷径 -> 总观测 42-dim!
      - 动作 a ∈ R^6 = [ax, ay, az, alpha_x, alpha_y, alpha_z] (3D平移组 + 3D旋转组, 完美匹配 RACE 分组!)
      - 物理瓶颈：插孔位于 x ∈ [0.15, 0.80]，中心曲线 (y_c(x), z_c(x)) 与期望插孔姿态 (rx_c, ry_c, rz_c)。
        径向位置容差 r_tol = 0.085，姿态范数容差 ang_tol = 0.22 rad；入口处存在非稳定横向/倾覆扰动。
    """
    name = "peg_6dof"
    phys_dim = 18
    act_dim = 6
    action_groups = [(0, 3), (3, 6)]  # Translation group + Rotation group (exact RACE grouping!)

    def __init__(self, dt: float = 0.05, max_steps: int = 85, device: str = "cuda"):
        self.dt = dt
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.hole_x_start = 0.14
        self.hole_x_end = 0.80
        self.pos_tol = 0.082
        self.rot_tol = 0.22
        self.goal_x = 0.74

    @staticmethod
    def hole_center_yz(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cy = 0.06 * torch.sin(2.8 * (x - 0.14))
        cz = 0.05 * torch.cos(2.4 * (x - 0.14)) - 0.05
        return cy, cz

    def expert_action(self, state: torch.Tensor) -> torch.Tensor:
        pose = state[..., :6]
        twist = state[..., 6:12]
        x = pose[..., 0]
        cy, cz = self.hole_center_yz(torch.clamp(x + 0.05, self.hole_x_start, self.hole_x_end))
        in_funnel = torch.sigmoid((x + 0.22) * 6.5)
        y_ref = in_funnel * cy + (1.0 - in_funnel) * (0.20 * pose[..., 1])
        z_ref = in_funnel * cz + (1.0 - in_funnel) * (0.20 * pose[..., 2])
        # 期望旋转角平滑收敛到 0 (与孔轴对齐)
        rot_ref = (1.0 - in_funnel).unsqueeze(-1) * (0.25 * pose[..., 3:6])

        near_hole = torch.sigmoid((x + 0.08) * 10.0)
        k_pos = 5.2 + 12.0 * near_hole
        d_pos = 2.5 + 2.2 * near_hole
        k_rot = 5.0 + 10.5 * near_hole
        d_rot = 2.4 + 2.0 * near_hole

        ey = pose[..., 1] - y_ref
        ez = pose[..., 2] - z_ref
        erot = pose[..., 3:6] - rot_ref

        radial_sq = ey ** 2 + ez ** 2
        rot_sq = (erot ** 2).sum(dim=-1)
        align_gate = torch.exp(-(radial_sq / (0.14 ** 2) + rot_sq / (0.35 ** 2)))

        vx_target = 0.36 + 0.24 * align_gate * (1.0 - 0.30 * near_hole)
        entry_zone = ((x > -0.05) & (x < 0.22)).float()
        vx_target = vx_target * (1.0 - 0.50 * entry_zone * (1.0 - align_gate))

        ax = 5.5 * (vx_target - twist[..., 0])
        ay = -k_pos * ey - d_pos * twist[..., 1]
        az = -k_pos * ez - d_pos * twist[..., 2]
        arot = -k_rot.unsqueeze(-1) * erot - d_rot.unsqueeze(-1) * twist[..., 3:6]

        act = torch.cat([torch.stack([ax, ay, az], dim=-1), arot], dim=-1)
        return torch.clamp(act, -2.5, 2.5)

    def make_obs(self, pose: torch.Tensor, twist: torch.Tensor, step_idx: torch.Tensor,
                 shortcut_dim: int = 0, init_pose: torch.Tensor | None = None) -> torch.Tensor:
        gx = torch.full_like(pose[..., 0], self.goal_x)
        gy, gz = self.hole_center_yz(gx)
        goal_pose = torch.stack([gx, gy, gz, torch.zeros_like(gx), torch.zeros_like(gx), torch.zeros_like(gx)], dim=-1)
        base = torch.cat([pose, twist, goal_pose - pose], dim=-1)  # (..., 18)
        if shortcut_dim <= 0:
            return base
        t_norm = (step_idx.float() / float(self.max_steps)).unsqueeze(-1)
        if init_pose is None:
            init_pose = torch.zeros_like(pose)
        raw = torch.cat([t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm), init_pose], dim=-1)
        reps = (shortcut_dim + raw.shape[-1] - 1) // raw.shape[-1]
        return torch.cat([base, raw.repeat(1, reps)[..., :shortcut_dim]], dim=-1)

    def step_physics(self, pose: torch.Tensor, twist: torch.Tensor, action: torch.Tensor,
                     act_noise_std: float = 0.0, gust_vec: torch.Tensor | None = None):
        act = torch.clamp(action, -2.5, 2.5)
        if act_noise_std > 0.0:
            act = act + torch.randn_like(act) * act_noise_std
        if gust_vec is not None:
            act = act + gust_vec

        x = pose[..., 0]
        cy, cz = self.hole_center_yz(torch.clamp(x, self.hole_x_start, self.hole_x_end))
        entry_unstable = torch.exp(-(((x - 0.10) / 0.18) ** 2))
        drift_y = 1.45 * entry_unstable * torch.tanh(3.0 * (pose[..., 1] - cy))
        drift_z = 1.45 * entry_unstable * torch.tanh(3.0 * (pose[..., 2] - cz))
        drift_rot = 1.10 * entry_unstable.unsqueeze(-1) * torch.tanh(2.5 * pose[..., 3:6])

        drift = torch.cat([
            torch.zeros_like(x).unsqueeze(-1),
            drift_y.unsqueeze(-1),
            drift_z.unsqueeze(-1),
            drift_rot,
        ], dim=-1)

        acc = act - 0.45 * twist + drift
        next_twist = torch.clamp(twist + self.dt * acc, -1.6, 1.6)
        next_pose = pose + self.dt * next_twist

        in_hole = (next_pose[..., 0] >= self.hole_x_start) & (next_pose[..., 0] <= self.hole_x_end)
        cy_n, cz_n = self.hole_center_yz(torch.clamp(next_pose[..., 0], self.hole_x_start, self.hole_x_end))
        r_err = torch.sqrt((next_pose[..., 1] - cy_n) ** 2 + (next_pose[..., 2] - cz_n) ** 2 + 1e-10)
        rot_err = torch.norm(next_pose[..., 3:6], dim=-1)

        hard_pos = in_hole & (r_err > self.pos_tol + 0.015)
        hard_rot = in_hole & (rot_err > self.rot_tol + 0.05)
        soft_rub = in_hole & ((r_err > self.pos_tol) | (rot_err > self.rot_tol)) & (~(hard_pos | hard_rot))
        if soft_rub.any():
            # 轻擦孔壁：减速反弹
            next_twist = torch.where(soft_rub.unsqueeze(-1), 0.35 * next_twist, next_twist)

        out_b = (
            (next_pose[..., 0] < -1.1) | (next_pose[..., 0] > 1.0)
            | (torch.abs(next_pose[..., 1]) > 0.75) | (torch.abs(next_pose[..., 2]) > 0.75)
            | (rot_err > 1.4)
        )
        crashed = hard_pos | hard_rot | out_b
        reached = (
            (next_pose[..., 0] >= self.goal_x)
            & (r_err <= self.pos_tol * 0.88)
            & (rot_err <= self.rot_tol * 0.90)
            & (~crashed)
        )
        return next_pose, next_twist, crashed, reached

    @torch.no_grad()
    def collect_expert_demos(self, n_traj: int, seed: int = 0, shortcut_dim: int = 0, demo_act_noise: float = 0.05):
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        trajs_s, trajs_obs, trajs_a = [], [], []
        collected, attempts = 0, 0
        while collected < n_traj and attempts < n_traj * 4:
            attempts += 1
            pose = torch.cat([
                -0.74 + 0.14 * torch.rand(1, device=self.device, generator=g),
                -0.30 + 0.60 * torch.rand(2, device=self.device, generator=g),
                -0.42 + 0.84 * torch.rand(3, device=self.device, generator=g),
            ], dim=-1).unsqueeze(0)
            twist = torch.zeros_like(pose)
            init_pose = pose.clone()
            ep_s, ep_obs, ep_a = [], [], []
            ok = False
            for t in range(self.max_steps):
                st = torch.tensor([t], device=self.device)
                base_s = self.make_obs(pose, twist, st, shortcut_dim=0)
                obs = self.make_obs(pose, twist, st, shortcut_dim=shortcut_dim, init_pose=init_pose)
                act = self.expert_action(base_s)
                act_exec = torch.clamp(act + torch.randn(act.shape, device=self.device, generator=g) * demo_act_noise, -2.5, 2.5)
                ep_s.append(base_s.squeeze(0))
                ep_obs.append(obs.squeeze(0))
                ep_a.append(act.squeeze(0))
                pose, twist, crashed, reached = self.step_physics(pose, twist, act_exec)
                if crashed.item():
                    break
                if reached.item():
                    ok = True
                    break
            if ok and len(ep_s) >= 20:
                trajs_s.append(torch.stack(ep_s))
                trajs_obs.append(torch.stack(ep_obs))
                trajs_a.append(torch.stack(ep_a))
                collected += 1
        return {
            "states": torch.cat(trajs_s, dim=0),
            "obs": torch.cat(trajs_obs, dim=0),
            "actions": torch.cat(trajs_a, dim=0),
            "trajs_s": trajs_s,
            "trajs_obs": trajs_obs,
            "trajs_a": trajs_a,
            "n_traj": collected,
            "pos_slice": slice(0, 6),
            "state_slice": slice(0, 12),
        }

    @torch.no_grad()
    def evaluate(self, policy: nn.Module, n_episodes: int = 128, seed: int = 999,
                 shortcut_dim: int = 0, perturbed: bool = False,
                 is_chunk: bool = False, exec_k: int = 4, is_flow: bool = False) -> float:
        policy.eval()
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        act_noise_std = 0.14 if perturbed else 0.05
        gust_vec = (
            torch.tensor([[0.0, 0.20, -0.18, 0.18, -0.16, 0.15]], device=self.device)
            if perturbed else None
        )
        shift = (
            torch.tensor([[0.0, 0.045, -0.04, 0.06, -0.05, 0.05]], device=self.device)
            if perturbed else torch.zeros(1, 6, device=self.device)
        )

        pose = torch.cat([
            (-0.74 + 0.14 * torch.rand(n_episodes, 1, device=self.device, generator=g)),
            (-0.30 + 0.60 * torch.rand(n_episodes, 2, device=self.device, generator=g)),
            (-0.42 + 0.84 * torch.rand(n_episodes, 3, device=self.device, generator=g)),
        ], dim=-1) + shift
        twist = torch.zeros_like(pose)
        init_pose = pose.clone()

        active = torch.ones(n_episodes, dtype=torch.bool, device=self.device)
        success = torch.zeros(n_episodes, dtype=torch.bool, device=self.device)
        chunk_buf = None
        for t in range(self.max_steps):
            if not active.any():
                break
            st = torch.full((n_episodes,), t, device=self.device)
            obs = self.make_obs(pose, twist, st, shortcut_dim=shortcut_dim, init_pose=init_pose)
            if is_chunk:
                if t % exec_k == 0 or chunk_buf is None:
                    chunk_buf = policy(obs)
                act = chunk_buf[:, t % exec_k, :]
            elif is_flow:
                z = torch.randn(n_episodes, self.act_dim, device=self.device, generator=g) * 0.5
                act = policy.sample(obs, z=z)
            else:
                act = policy(obs)
            next_pose, next_twist, crashed, reached = self.step_physics(
                pose, twist, act, act_noise_std=act_noise_std, gust_vec=gust_vec
            )
            pose = torch.where(active.unsqueeze(-1), next_pose, pose)
            twist = torch.where(active.unsqueeze(-1), next_twist, twist)
            success = success | (active & reached)
            active = active & (~(crashed | reached))
        return float(success.float().mean().item())


# ---------------------------------------------------------------------------
# 2. 纯离线「多步跨轨迹汇聚状态对」提取器 (支持 Horizon-Aware TRS 与 Chunk/v-CTRC)
# ---------------------------------------------------------------------------
@torch.no_grad()
def mine_horizon_convergent_pairs(
    dataset: Dict,
    lookahead_k: int = 5,
    horizon_w: int = 4,
    r_min: float = 0.015,
    r_max: float = 0.24,
    shrink_gamma: float = 0.93,
    max_pairs: int = 6000,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    同时提取每个汇聚状态对 (i, j) 未来 horizon_w 步的真实观测序列与动作序列：
      obs_i_seq, obs_j_seq: (P, W, obs_dim)
      a_i_seq, a_j_seq:     (P, W, act_dim)
      da_star_seq:          (P, W, act_dim) = a_j_seq - a_i_seq
    零仿真器、零 reward，纯从离线专家轨自身挖掘！
    """
    trajs_s = dataset["trajs_s"]
    trajs_obs = dataset["trajs_obs"]
    trajs_a = dataset["trajs_a"]
    pos_sl = dataset["pos_slice"]
    st_sl = dataset["state_slice"]
    margin = max(lookahead_k, horizon_w)

    # 按物理维数自适应近邻半径
    d_phys = trajs_s[0][:, st_sl].shape[-1]
    scale_r = math.sqrt(d_phys / 4.0)
    eff_r_min = r_min * scale_r
    eff_r_max = r_max * scale_r

    cur_s, fut_pos, cur_tid = [], [], []
    seq_obs, seq_a = [], []
    for tid, (s, o, a) in enumerate(zip(trajs_s, trajs_obs, trajs_a)):
        L = s.shape[0]
        if L <= margin:
            continue
        M = L - margin
        cur_s.append(s[:M])
        fut_pos.append(s[lookahead_k : lookahead_k + M, pos_sl])
        cur_tid.append(torch.full((M,), tid, dtype=torch.long, device=s.device))
        # 构建滑动窗口 (M, W, D)
        obs_w = torch.stack([o[h : h + M] for h in range(horizon_w)], dim=1)
        act_w = torch.stack([a[h : h + M] for h in range(horizon_w)], dim=1)
        seq_obs.append(obs_w)
        seq_a.append(act_w)

    S = torch.cat(cur_s, dim=0)
    Fpos = torch.cat(fut_pos, dim=0)
    T = torch.cat(cur_tid, dim=0)
    O_seq = torch.cat(seq_obs, dim=0)
    A_seq = torch.cat(seq_a, dim=0)

    pos_dist = torch.cdist(S[:, pos_sl], S[:, pos_sl])
    state_dist = torch.cdist(S[:, st_sl], S[:, st_sl])
    fut_dist = torch.cdist(Fpos, Fpos)
    act_diff_norm = torch.cdist(A_seq[:, 0, :], A_seq[:, 0, :])
    diff_traj = T.unsqueeze(1) != T.unsqueeze(0)

    mask = (
        diff_traj
        & (state_dist >= eff_r_min)
        & (state_dist <= eff_r_max)
        & (pos_dist >= 0.008 * scale_r)
        & (fut_dist < shrink_gamma * pos_dist)
        & (act_diff_norm > 0.08 * scale_r)
    )
    idx_i, idx_j = torch.where(torch.triu(mask, diagonal=1))
    # 若 6-DoF 较稀疏导致对数不足，放宽近邻阈值保证稳定采样
    if idx_i.numel() < 400:
        mask = (
            diff_traj
            & (state_dist >= eff_r_min)
            & (state_dist <= eff_r_max * 1.8)
            & (fut_dist < 0.97 * pos_dist)
            & (act_diff_norm > 0.08)
        )
        idx_i, idx_j = torch.where(torch.triu(mask, diagonal=1))

    if idx_i.numel() > max_pairs:
        g = torch.Generator(device=S.device)
        g.manual_seed(seed)
        perm = torch.randperm(idx_i.numel(), device=S.device, generator=g)[:max_pairs]
        idx_i, idx_j = idx_i[perm], idx_j[perm]

    return {
        "obs_i": O_seq[idx_i, 0, :],
        "obs_j": O_seq[idx_j, 0, :],
        "a_i": A_seq[idx_i, 0, :],
        "a_j": A_seq[idx_j, 0, :],
        "da_star": A_seq[idx_j, 0, :] - A_seq[idx_i, 0, :],
        "obs_i_seq": O_seq[idx_i],                # (P, W, obs_dim)
        "obs_j_seq": O_seq[idx_j],                # (P, W, obs_dim)
        "da_star_seq": A_seq[idx_j] - A_seq[idx_i],  # (P, W, act_dim)
        "n_pairs": int(idx_i.numel()),
    }


# ---------------------------------------------------------------------------
# 3. 策略架构家族 (MLP / Action-Chunk / OT Flow Matching)
# ---------------------------------------------------------------------------
class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 160, depth: int = 3):
        super().__init__()
        layers: List[nn.Module] = []
        d = obs_dim
        for _ in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.SiLU())
            d = hidden
        layers.append(nn.Linear(d, act_dim))
        self.net = nn.Sequential(*layers)
        self.act_dim = act_dim

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs)


class ChunkMLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, chunk_h: int = 6, hidden: int = 192):
        super().__init__()
        self.act_dim = act_dim
        self.chunk_h = chunk_h
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim * chunk_h),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).view(*obs.shape[:-1], self.chunk_h, self.act_dim)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs)[..., 0, :]


class FlowMatchingPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 192, n_steps: int = 8):
        super().__init__()
        self.act_dim = act_dim
        self.n_steps = n_steps
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, x_t, t], dim=-1))

    def fm_loss(self, obs: torch.Tensor, a_target: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        t = torch.rand(B, 1, device=obs.device)
        z = torch.randn_like(a_target)
        x_t = (1.0 - t) * z + t * a_target
        v_pred = self.velocity(x_t, t, obs)
        return F.mse_loss(v_pred, a_target - z)

    def v_ctrc_loss_midpoint(self, obs_i: torch.Tensor, obs_j: torch.Tensor,
                             a_i: torch.Tensor, a_j: torch.Tensor) -> torch.Tensor:
        """
        【5行核心方法：Velocity-Field CTRC (Coupled Midpoint Interpolant)】
        在耦合中点插值 x̄_t = (1-t)z + t*(a_i+a_j)/2 与共享 (t, z) 下计算速度场差分：
          v_θ(x̄_t, t, obs_j) - v_θ(x̄_t, t, obs_i)  vs  (a_j - a_i)
        1. 零 ODE 展开，与标准 Flow Matching 同复杂度；
        2. 彻底封死通过 x_t^j - x_t^i 泄露目标 Δa* 的捷径，逼迫网络学习真实横向偏导 ∂v_θ/∂s！
        """
        t = torch.rand(obs_i.shape[0], 1, device=obs_i.device)
        z = torch.randn_like(a_i)
        x_mid = (1.0 - t) * z + t * (0.5 * (a_i + a_j))
        dv_hat = self.velocity(x_mid, t, obs_j) - self.velocity(x_mid, t, obs_i)
        return F.mse_loss(dv_hat, a_j - a_i)

    def v_ctrc_loss_separate(self, obs_i: torch.Tensor, obs_j: torch.Tensor,
                             a_i: torch.Tensor, a_j: torch.Tensor) -> torch.Tensor:
        """消融对照：各自插值点 x_t^i, x_t^j (含 x_t 信息泄露捷径!)"""
        t = torch.rand(obs_i.shape[0], 1, device=obs_i.device)
        z = torch.randn_like(a_i)
        x_i = (1.0 - t) * z + t * a_i
        x_j = (1.0 - t) * z + t * a_j
        dv_hat = self.velocity(x_j, t, obs_j) - self.velocity(x_i, t, obs_i)
        return F.mse_loss(dv_hat, a_j - a_i)

    def sample(self, obs: torch.Tensor, z: torch.Tensor | None = None, n_steps: int | None = None) -> torch.Tensor:
        steps = n_steps or self.n_steps
        x = torch.zeros(obs.shape[0], self.act_dim, device=obs.device) if z is None else z.clone()
        dt = 1.0 / steps
        for s in range(steps):
            t = torch.full((obs.shape[0], 1), s * dt, device=obs.device)
            x = x + dt * self.velocity(x, t, obs)
        return x

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.sample(obs, z=torch.zeros(obs.shape[0], self.act_dim, device=obs.device))


# ---------------------------------------------------------------------------
# 4. 严格复现 RACE (arXiv:2611.05838 Alg 1&2) + OMN (ICLR 2026) + H-TRS (Ours)
# ---------------------------------------------------------------------------
@torch.no_grad()
def precompute_race_and_omn_reference(
    val_data: Dict,
    action_groups: List[Tuple[int, int]],
    k_neighbors: int = 12,
    quantile_q: float = 0.75,
) -> Dict:
    """
    严格按 RACE (arXiv:2611.05838) Algorithm 2 预计算共享状态条件参考阈值 η_g(o_t)
    以及 Off-Manifold Norm (Pan et al., ICLR 2026, Eq. 5) 的局部近邻基矩阵。
    仅使用验证集物理状态特征进行近邻检索，所有 candidate checkpoints 共享完全一致的阈值。
    """
    S_val = val_data["states"]  # (N_val, phys_dim)
    A_val = val_data["actions"]  # (N_val, act_dim)
    N = S_val.shape[0]
    k = min(k_neighbors, N - 1)

    # 标准化物理状态做 k-NN 检索
    s_std = S_val.std(dim=0, keepdim=True).clamp(min=1e-4)
    S_norm = (S_val - S_val.mean(dim=0, keepdim=True)) / s_std
    dist = torch.cdist(S_norm, S_norm)
    dist.fill_diagonal_(1e9)
    nn_idx = torch.topk(dist, k=k, largest=False, dim=-1).indices  # (N, k)

    # 计算 RACE Algorithm 2 成对近邻动作距离分位数 η_g(o_t)
    # 同时计算 OMN 投影正交基 P_A
    eta_by_group = []
    for g_lo, g_hi in action_groups:
        A_g = A_val[:, g_lo:g_hi]  # (N, d_g)
        neigh_A = A_g[nn_idx]      # (N, k, d_g)
        # 成对距离 (N, k, k)
        pair_d = torch.cdist(neigh_A, neigh_A)  # (N, k, k)
        triu_mask = torch.triu(torch.ones(k, k, dtype=torch.bool, device=S_val.device), diagonal=1)
        pair_flat = pair_d[:, triu_mask]  # (N, k*(k-1)/2)
        eta_g = torch.quantile(pair_flat, quantile_q, dim=-1).clamp(min=0.05)  # (N,)
        eta_by_group.append(eta_g)

    # 按轨迹切分 η_g 和近邻动作集合
    traj_lens = [t.shape[0] for t in val_data["trajs_s"]]
    eta_per_traj = []
    omn_basis_per_traj = []
    offset = 0
    for L in traj_lens:
        eta_ep = [eg[offset : offset + L] for eg in eta_by_group]
        eta_per_traj.append(eta_ep)
        # OMN: 每个时间步的 k 近邻专家动作矩阵 A ∈ R^{act_dim x k}
        omn_basis_per_traj.append(A_val[nn_idx[offset : offset + L]])  # (L, k, act_dim)
        offset += L

    return {
        "eta_per_traj": eta_per_traj,
        "omn_basis_per_traj": omn_basis_per_traj,
        "action_groups": action_groups,
    }


def compute_all_offline_metrics(
    policy: nn.Module,
    val_data: Dict,
    val_pairs: Dict[str, torch.Tensor],
    race_ref: Dict,
    kind: str,
    exec_k: int = 4,
) -> Dict[str, float]:
    """
    计算 6 类纯离线指标：
      1. neg_val_mse
      2. neg_omn (Off-Manifold Norm, Pan et al. ICLR 2026 Eq. 5)
      3. race_exact (RACE, Kim et al. arXiv:2611.05838 Alg 1&2)
      4. neg_jac_norm (-||∂π/∂s||_F)
      5. trs_step1 (Stage 1 单步跨轨迹恢复得分)
      6. h_trs (Horizon-Aware TRS, Ours: 按真实执行步长 k 对齐未来 W=4 步汇聚恢复)
    """
    policy.eval()
    act_dim = policy.act_dim
    is_flow = kind == "flow"
    is_chunk = kind == "chunk"
    groups = race_ref["action_groups"]
    G = len(groups)

    def predict_step(obs: torch.Tensor) -> torch.Tensor:
        if is_flow:
            return policy.sample(obs, z=torch.zeros(obs.shape[0], act_dim, device=obs.device))
        return policy.act_deterministic(obs)

    with torch.no_grad():
        # (1) Val MSE
        pred_val = predict_step(val_data["obs"])
        val_mse = F.mse_loss(pred_val, val_data["actions"]).item()

        # (2) Exact RACE (Algorithm 1) & (3) Exact OMN (Eq. 5)
        race_traj_scores = []
        omn_residuals = []
        g_flow = torch.Generator(device=val_data["obs"].device)
        g_flow.manual_seed(777)

        for ep_idx, (obs_ep, a_ep) in enumerate(zip(val_data["trajs_obs"], val_data["trajs_a"])):
            L = obs_ep.shape[0]
            eta_ep = race_ref["eta_per_traj"][ep_idx]  # list of G tensors (L,)
            neigh_A_ep = race_ref["omn_basis_per_traj"][ep_idx]  # (L, k, act_dim)

            # 对 Flow Matching 按 Algorithm 1 采 M=8 样本分别算 p_t^{(m)} 再平均
            M_samples = 8 if is_flow else 1
            p_t_accum = torch.zeros(L, device=obs_ep.device)

            for m in range(M_samples):
                if is_flow:
                    z_m = torch.randn(L, act_dim, device=obs_ep.device, generator=g_flow) * 0.5
                    a_hat = policy.sample(obs_ep, z=z_m)
                else:
                    a_hat = predict_step(obs_ep)

                if m == 0:
                    # OMN: 投影到 k 近邻专家动作列空间 (用 SVD / pinv)
                    # neigh_A_ep: (L, k, D) -> transpose (L, D, k)
                    B_mat = neigh_A_ep.transpose(1, 2)  # (L, D, k)
                    # 正交投影 P_A(a) = B (B^T B + eps I)^{-1} B^T a
                    BtB = torch.bmm(B_mat.transpose(1, 2), B_mat) + 1e-4 * torch.eye(
                        B_mat.shape[-1], device=obs_ep.device
                    ).unsqueeze(0)
                    Bta = torch.bmm(B_mat.transpose(1, 2), a_hat.unsqueeze(-1))
                    coef = torch.linalg.solve(BtB, Bta)
                    proj = torch.bmm(B_mat, coef).squeeze(-1)
                    omn_residuals.append(torch.norm(a_hat - proj, dim=-1).mean().item())

                # RACE 分组距离 & soft-min
                exp_neg_w = torch.zeros(L, device=obs_ep.device)
                for g_i, (g_lo, g_hi) in enumerate(groups):
                    delta_g = torch.norm(a_hat[:, g_lo:g_hi] - a_ep[:, g_lo:g_hi], dim=-1)
                    excess = torch.clamp(delta_g / eta_ep[g_i] - 1.0, min=0.0)
                    w_g = torch.exp(-excess)
                    exp_neg_w = exp_neg_w + torch.exp(-w_g)
                p_m = -torch.log((exp_neg_w / float(G)).clamp(min=1e-7))
                p_t_accum = p_t_accum + p_m

            p_t = (p_t_accum / float(M_samples)).clamp(min=1e-6, max=1.0)
            C_t = torch.cumprod(p_t, dim=0)
            race_traj_scores.append(C_t.mean().item())

        race_exact = float(np.mean(race_traj_scores))
        omn_val = float(np.mean(omn_residuals))

        # (4) Step-1 TRS (Stage 1 基线)
        da_star_0 = val_pairs["da_star"]
        da_hat_0 = predict_step(val_pairs["obs_j"]) - predict_step(val_pairs["obs_i"])
        cos_0 = F.cosine_similarity(da_hat_0, da_star_0, dim=-1, eps=1e-6)
        nerr_0 = torch.sum((da_hat_0 - da_star_0) ** 2, dim=-1) / (torch.sum(da_star_0 ** 2, dim=-1) + 1e-4)
        trs_step1 = float((cos_0 - 0.5 * torch.clamp(nerr_0, max=5.0)).mean().item())

        # (5) Horizon-Aware TRS (Ours):
        # 在统一评估窗口 W=4 上，按策略真实的闭环/开环执行方式预测未来 W 步动作差分，
        # 对齐跨轨迹汇聚状态对的真实未来 W 步专家动作差分！
        obs_i_seq = val_pairs["obs_i_seq"]  # (P, W, obs_dim)
        obs_j_seq = val_pairs["obs_j_seq"]  # (P, W, obs_dim)
        da_star_seq = val_pairs["da_star_seq"]  # (P, W, act_dim)
        P, W, _ = obs_i_seq.shape

        if is_chunk:
            # Chunk 策略在 t=0 观测后开环执行前 min(exec_k, W) 步！
            # 直接暴露其开环无新状态反馈时的横向恢复滞后/漂移！
            pred_i_seq = policy(obs_i_seq[:, 0, :])[:, :W, :]  # (P, W, act_dim)
            pred_j_seq = policy(obs_j_seq[:, 0, :])[:, :W, :]  # (P, W, act_dim)
        else:
            # 单步闭环策略每步接收最新状态 o_{i+h}, o_{j+h}
            pred_i_seq = predict_step(obs_i_seq.reshape(P * W, -1)).view(P, W, act_dim)
            pred_j_seq = predict_step(obs_j_seq.reshape(P * W, -1)).view(P, W, act_dim)

        da_hat_seq = pred_j_seq - pred_i_seq  # (P, W, act_dim)
        # 逐 horizon 步计算方向对齐与归一化恢复误差，并按开环复合权重汇总
        cos_seq = F.cosine_similarity(da_hat_seq, da_star_seq, dim=-1, eps=1e-6)  # (P, W)
        nerr_seq = torch.sum((da_hat_seq - da_star_seq) ** 2, dim=-1) / (
            torch.sum(da_star_seq ** 2, dim=-1) + 1e-4
        )  # (P, W)
        # 同时检测每步法向恢复投影比（小于 0.1 视为失灵/反向）
        proj_seq = torch.sum(da_hat_seq * da_star_seq, dim=-1) / (
            torch.sum(da_star_seq ** 2, dim=-1) + 1e-4
        )
        antag_rate = ((proj_seq <= 0.10) | (cos_seq <= 0.0)).float().mean().item()
        h_trs_cos = cos_seq.mean().item()
        h_trs_nerr = torch.clamp(nerr_seq, max=5.0).mean().item()
        h_trs = float(h_trs_cos - 0.5 * h_trs_nerr)

    # (6) 无符号 Jacobian Frobenius Norm
    obs_sub = val_data["obs"][:200].detach().clone().requires_grad_(True)
    a_sub = predict_step(obs_sub)
    jac_sq = 0.0
    for d in range(act_dim):
        grad = torch.autograd.grad(a_sub[:, d].sum(), obs_sub, retain_graph=(d < act_dim - 1))[0]
        jac_sq += (grad ** 2).sum(dim=-1).mean().item()
    jac_norm = float(math.sqrt(max(jac_sq, 1e-12)))

    return {
        "val_mse": float(val_mse),
        "neg_val_mse": float(-val_mse),
        "neg_omn": float(-omn_val),
        "race_exact": float(race_exact),
        "neg_jac_norm": float(-jac_norm),
        "jac_norm": float(jac_norm),
        "trs_step1": float(trs_step1),
        "h_trs": float(h_trs),
        "h_trs_cos": float(h_trs_cos),
        "antagonistic_rate": float(antag_rate),
    }


# ---------------------------------------------------------------------------
# 5. 训练池：覆盖 MLP / Chunk / Flow + 全套 CTRC / v-CTRC 消融
# ---------------------------------------------------------------------------
def build_chunk_dataset(dataset: Dict, chunk_h: int = 6) -> Tuple[torch.Tensor, torch.Tensor]:
    obs_list, act_list = [], []
    for o, a in zip(dataset["trajs_obs"], dataset["trajs_a"]):
        L = o.shape[0]
        for t in range(L):
            idxs = [min(t + h, L - 1) for h in range(chunk_h)]
            obs_list.append(o[t])
            act_list.append(a[idxs])
    return torch.stack(obs_list), torch.stack(act_list)


def train_and_evaluate_pool(
    env,
    train_data: Dict,
    val_data: Dict,
    train_pairs: Dict[str, torch.Tensor],
    val_pairs: Dict[str, torch.Tensor],
    race_ref: Dict,
    seed: int,
    shortcut_dim: int,
) -> List[Dict]:
    obs_dim = train_data["obs"].shape[-1]
    act_dim = env.act_dim
    X, Y = train_data["obs"], train_data["actions"]
    N = X.shape[0]
    X_ch, Y_ch = build_chunk_dataset(train_data, chunk_h=6)

    # 覆盖全部主流架构与消融（重点检验 Flow v-CTRC 与 Chunk CTRC 能否全面拉升！）
    configs = [
        # (name, kind, mode, epochs, snaps, lr, wd, reg_lam, hidden)
        ("mlp_standard",     "mlp",   "std",       320, [30, 120, 320], 2e-3, 1e-4, 0.0,  160),
        ("mlp_overfit_wide", "mlp",   "std",       500, [60, 220, 500], 3e-3, 0.0,  0.0,  384),
        ("mlp_iso_jac",      "mlp",   "iso_jac",   260, [80, 260],      2e-3, 1e-4, 0.25, 160),
        ("mlp_ctrc_ours",    "mlp",   "ctrc",      320, [60, 180, 320], 2e-3, 1e-4, 1.5,  160),
        ("chunk_standard",   "chunk", "std",       300, [50, 160, 300], 2e-3, 1e-4, 0.0,  192),
        ("chunk_ctrc_ours",  "chunk", "ctrc",      300, [80, 180, 300], 2e-3, 1e-4, 1.5,  192),
        ("flow_standard",    "flow",  "std",       380, [60, 200, 380], 2e-3, 1e-4, 0.0,  192),
        ("flow_ode_ctrc",    "flow",  "ode_ctrc",  380, [160, 380],     2e-3, 1e-4, 1.2,  192),
        ("flow_vctrc_sep",   "flow",  "vctrc_sep", 380, [160, 380],     2e-3, 1e-4, 1.5,  192),
        ("flow_vctrc_mid",   "flow",  "vctrc_mid", 380, [80, 200, 380], 2e-3, 1e-4, 1.5,  192),
    ]

    records: List[Dict] = []
    bs = 256
    n_pairs = train_pairs["n_pairs"]

    for cfg_name, kind, mode, epochs, snaps, lr, wd, reg_lam, hid in configs:
        t_cfg = time.time()
        set_seed(seed * 100 + abs(hash(cfg_name)) % 97)
        if kind == "mlp":
            model = MLPPolicy(obs_dim, act_dim, hidden=hid).to(env.device)
        elif kind == "chunk":
            model = ChunkMLPPolicy(obs_dim, act_dim, chunk_h=6, hidden=hid).to(env.device)
        else:
            model = FlowMatchingPolicy(obs_dim, act_dim, hidden=hid, n_steps=8).to(env.device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        for ep in range(1, epochs + 1):
            model.train()
            if kind == "chunk":
                perm = torch.randperm(X_ch.shape[0], device=env.device)
                for st in range(0, X_ch.shape[0], bs):
                    idx = perm[st : st + bs]
                    loss = F.mse_loss(model(X_ch[idx]), Y_ch[idx])
                    if mode == "ctrc" and n_pairs > 0:
                        pidx = torch.randint(0, n_pairs, (min(bs, n_pairs),), device=env.device)
                        # 多步块差分恢复一致性：让 chunk 的前 W=4 步全部匹配跨轨迹汇聚专家未来差分！
                        W = train_pairs["da_star_seq"].shape[1]
                        da_hat_w = model(train_pairs["obs_j"][pidx])[:, :W, :] - model(train_pairs["obs_i"][pidx])[:, :W, :]
                        loss = loss + reg_lam * F.mse_loss(da_hat_w, train_pairs["da_star_seq"][pidx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            else:
                perm = torch.randperm(N, device=env.device)
                for st in range(0, N, bs):
                    idx = perm[st : st + bs]
                    bx, by = X[idx], Y[idx]
                    if kind == "mlp":
                        if mode == "iso_jac":
                            bx_req = bx.detach().clone().requires_grad_(True)
                            pred = model(bx_req)
                            loss = F.mse_loss(pred, by)
                            jac_pen = 0.0
                            for d in range(act_dim):
                                g_in = torch.autograd.grad(pred[:, d].sum(), bx_req, create_graph=True)[0]
                                jac_pen = jac_pen + (g_in ** 2).sum(dim=-1).mean()
                            loss = loss + reg_lam * jac_pen
                        else:
                            loss = F.mse_loss(model(bx), by)
                            if mode == "ctrc" and n_pairs > 0:
                                pidx = torch.randint(0, n_pairs, (min(bs, n_pairs),), device=env.device)
                                da_hat = model(train_pairs["obs_j"][pidx]) - model(train_pairs["obs_i"][pidx])
                                loss = loss + reg_lam * F.mse_loss(da_hat, train_pairs["da_star"][pidx])
                    else:
                        # Flow Matching 及其 3 种 CTRC 变体
                        loss = model.fm_loss(bx, by)
                        if reg_lam > 0.0 and n_pairs > 0:
                            pidx = torch.randint(0, n_pairs, (min(bs, n_pairs),), device=env.device)
                            oi, oj = train_pairs["obs_i"][pidx], train_pairs["obs_j"][pidx]
                            ai, aj = train_pairs["a_i"][pidx], train_pairs["a_j"][pidx]
                            if mode == "vctrc_mid":
                                loss = loss + reg_lam * model.v_ctrc_loss_midpoint(oi, oj, ai, aj)
                            elif mode == "vctrc_sep":
                                loss = loss + reg_lam * model.v_ctrc_loss_separate(oi, oj, ai, aj)
                            elif mode == "ode_ctrc":
                                pidx_s = pidx[: min(bs // 2, pidx.shape[0])]
                                z_sh = torch.randn(pidx_s.shape[0], act_dim, device=env.device) * 0.5
                                da_hat = (
                                    model.sample(train_pairs["obs_j"][pidx_s], z=z_sh, n_steps=4)
                                    - model.sample(train_pairs["obs_i"][pidx_s], z=z_sh, n_steps=4)
                                )
                                loss = loss + reg_lam * F.mse_loss(da_hat, train_pairs["da_star"][pidx_s])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            if ep in snaps:
                off = compute_all_offline_metrics(model, val_data, val_pairs, race_ref, kind=kind, exec_k=4)
                sr_nom = env.evaluate(
                    model, n_episodes=128, seed=1000 + seed, shortcut_dim=shortcut_dim,
                    perturbed=False, is_chunk=(kind == "chunk"), exec_k=4, is_flow=(kind == "flow"),
                )
                sr_pert = env.evaluate(
                    model, n_episodes=128, seed=2000 + seed, shortcut_dim=shortcut_dim,
                    perturbed=True, is_chunk=(kind == "chunk"), exec_k=4, is_flow=(kind == "flow"),
                )
                records.append({
                    "env": env.name,
                    "seed": seed,
                    "shortcut_dim": shortcut_dim,
                    "config": cfg_name,
                    "kind": kind,
                    "mode": mode,
                    "epoch": ep,
                    "train_sec_so_far": round(time.time() - t_cfg, 2),
                    "sr_nominal": sr_nom,
                    "sr_perturbed": sr_pert,
                    **off,
                })
    return records


# ---------------------------------------------------------------------------
# 6. RACE 论文标准选模指标计算 (Spearman ρ, Hit@1, Hit@3, MMRV, nRegret, Top-3 SR)
# ---------------------------------------------------------------------------
def compute_ranking_suite(records: List[Dict], target_key: str = "sr_perturbed") -> Dict[str, Dict[str, float]]:
    """
    先为每条记录生成互补融合分数 `race_plus_htrs`（按 seed 内 rank-normalized 零超参融合），
    再按每个 seed 独立计算 RACE 论文全部官方指标 (Spearman ρ, Hit@1, Hit@3, MMRV, nRegret) 取跨 seed 均值！
    """
    seeds = sorted(set(r["seed"] for r in records))
    # 注入 rank-normalized RACE + H-TRS 互补指标
    for s in seeds:
        sub = [r for r in records if r["seed"] == s]
        race_arr = np.array([r["race_exact"] for r in sub])
        htrs_arr = np.array([r["h_trs"] for r in sub])
        r_rank = np.argsort(np.argsort(race_arr)) / max(len(sub) - 1, 1)
        h_rank = np.argsort(np.argsort(htrs_arr)) / max(len(sub) - 1, 1)
        for r, rr, hr in zip(sub, r_rank, h_rank):
            r["race_plus_htrs"] = float(0.5 * rr + 0.5 * hr)

    metrics = [
        "neg_val_mse",
        "neg_omn",
        "race_exact",
        "neg_jac_norm",
        "trs_step1",
        "h_trs",
        "race_plus_htrs",
    ]
    out: Dict[str, Dict[str, float]] = {}

    for m in metrics:
        rhos, taus, hit1s, hit3s, mmrvs, nregrets, top1_srs, top3_srs = [], [], [], [], [], [], [], []
        for s in seeds:
            sub = [r for r in records if r["seed"] == s]
            y = np.array([r[target_key] for r in sub])
            x = np.array([r[m] for r in sub])
            rho, _ = spearmanr(x, y)
            tau, _ = kendalltau(x, y)
            rhos.append(0.0 if math.isnan(rho) else float(rho))
            taus.append(0.0 if math.isnan(tau) else float(tau))

            best_y = float(np.max(y))
            worst_y = float(np.min(y))
            y_range = max(best_y - worst_y, 1e-8)
            # 按指标降序排列
            order = np.argsort(-x, kind="stable")
            best_pred_idx = int(order[0])
            top3_idx = order[:3]
            # 允许接近最优 (差距 <= 1e-4) 都算命中，避免多模型并列 100% 时人为偏差
            best_set = set(np.where(y >= best_y - 1e-4)[0].tolist())
            hit1s.append(1.0 if best_pred_idx in best_set else 0.0)
            hit3s.append(1.0 if any(int(i) in best_set for i in top3_idx) else 0.0)
            nregrets.append(float((best_y - y[best_pred_idx]) / y_range))
            top1_srs.append(float(y[best_pred_idx]))
            top3_srs.append(float(np.mean(y[top3_idx])))

            # Exact MMRV (RACE Appendix Eq. 3)
            N_c = len(y)
            viol = []
            for i in range(N_c):
                disagree = (x[i] < x) != (y[i] < y)
                gaps = np.abs(y[i] - y) * disagree
                viol.append(float(np.max(gaps)))
            mmrvs.append(float(np.mean(viol)))

        out[m] = {
            "spearman_rho": float(np.mean(rhos)),
            "spearman_std": float(np.std(rhos)),
            "kendall_tau": float(np.mean(taus)),
            "hit_at_1": float(np.mean(hit1s)),
            "hit_at_3": float(np.mean(hit3s)),
            "mmrv": float(np.mean(mmrvs)),
            "nregret": float(np.mean(nregrets)),
            "top1_sr": float(np.mean(top1_srs)),
            "top3_mean_sr": float(np.mean(top3_srs)),
        }
    return out


def summarize_final_configs(records: List[Dict]) -> Dict[str, Dict[str, float]]:
    by_cfg: Dict[str, List[Dict]] = {}
    for r in records:
        by_cfg.setdefault(r["config"], []).append(r)
    res = {}
    for cfg, lst in by_cfg.items():
        max_ep = max(x["epoch"] for x in lst)
        finals = [x for x in lst if x["epoch"] == max_ep]
        res[cfg] = {
            "epoch": max_ep,
            "train_sec_mean": float(np.mean([x["train_sec_so_far"] for x in finals])),
            "val_mse_mean": float(np.mean([x["val_mse"] for x in finals])),
            "race_exact_mean": float(np.mean([x["race_exact"] for x in finals])),
            "h_trs_mean": float(np.mean([x["h_trs"] for x in finals])),
            "trs_step1_mean": float(np.mean([x["trs_step1"] for x in finals])),
            "antag_rate_mean": float(np.mean([x["antagonistic_rate"] for x in finals])),
            "sr_nominal_mean": float(np.mean([x["sr_nominal"] for x in finals])),
            "sr_nominal_std": float(np.std([x["sr_nominal"] for x in finals])),
            "sr_perturbed_mean": float(np.mean([x["sr_perturbed"] for x in finals])),
            "sr_perturbed_std": float(np.std([x["sr_perturbed"] for x in finals])),
        }
    return res


def run_benchmark(env, shortcut_dim: int, seeds: List[int], n_train: int = 50, n_val: int = 25) -> Dict:
    all_recs: List[Dict] = []
    for s in seeds:
        tr = env.collect_expert_demos(n_traj=n_train, seed=100 + s, shortcut_dim=shortcut_dim)
        va = env.collect_expert_demos(n_traj=n_val, seed=200 + s, shortcut_dim=shortcut_dim)
        tr_pairs = mine_horizon_convergent_pairs(tr, seed=300 + s)
        va_pairs = mine_horizon_convergent_pairs(va, seed=400 + s)
        race_ref = precompute_race_and_omn_reference(va, env.action_groups, k_neighbors=12, quantile_q=0.75)
        print(
            f"  [{env.name} sc={shortcut_dim} seed={s}] train_traj={tr['n_traj']}, "
            f"tr_pairs={tr_pairs['n_pairs']}, va_pairs={va_pairs['n_pairs']}",
            flush=True,
        )
        recs = train_and_evaluate_pool(env, tr, va, tr_pairs, va_pairs, race_ref, seed=s, shortcut_dim=shortcut_dim)
        all_recs.extend(recs)

    return {
        "n_checkpoints": len(all_recs),
        "ranking_nominal": compute_ranking_suite(all_recs, "sr_nominal"),
        "ranking_perturbed": compute_ranking_suite(all_recs, "sr_perturbed"),
        "final_by_config": summarize_final_configs(all_recs),
        "records": all_recs,
    }


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(__file__).resolve().parent / "results_stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [0, 1, 2]

    print(f"[VAL-01 Stage 2] Running on {device} across {len(seeds)} seeds...", flush=True)
    env_2d = ContactSlot2DEnv(device=device)
    env_6d = SixDofPegInsertEnv(device=device)

    suites = {
        "slot_2d_clean": run_benchmark(env_2d, shortcut_dim=0, seeds=seeds, n_train=45, n_val=25),
        "slot_2d_shortcut16": run_benchmark(env_2d, shortcut_dim=16, seeds=seeds, n_train=45, n_val=25),
        "peg_6dof_clean": run_benchmark(env_6d, shortcut_dim=0, seeds=seeds, n_train=55, n_val=25),
        "peg_6dof_shortcut24": run_benchmark(env_6d, shortcut_dim=24, seeds=seeds, n_train=55, n_val=25),
    }

    output = {
        "elapsed_sec": round(time.time() - t0, 2),
        "device": device,
        "suites": {
            k: {sk: sv for sk, sv in v.items() if sk != "records"}
            for k, v in suites.items()
        },
        "raw_records": {k: v["records"] for k, v in suites.items()},
    }
    (out_dir / "metrics_stage2.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n================ VAL-01 STAGE 2 SUMMARY ================")
    for name, data in suites.items():
        print(f"\n>>> [{name}] Final Policy Perturbed Closed-Loop SR (3 seeds):")
        print(f"  {'Config':18s} | {'Time(s)':>7s} | {'ValMSE':>8s} | {'RACE':>6s} | {'H-TRS':>6s} | {'NomSR':>11s} | {'PertSR':>11s}")
        for cfg, v in data["final_by_config"].items():
            print(
                f"  {cfg:18s} | {v['train_sec_mean']:7.2f} | {v['val_mse_mean']:8.5f} | "
                f"{v['race_exact_mean']:6.3f} | {v['h_trs_mean']:6.3f} | "
                f"{100*v['sr_nominal_mean']:5.1f}±{100*v['sr_nominal_std']:4.1f}% | "
                f"{100*v['sr_perturbed_mean']:5.1f}±{100*v['sr_perturbed_std']:4.1f}%"
            )
        print(f"\n  [{name}] Offline Checkpoint Ranking on Perturbed SR (RACE Official Metrics):")
        print(f"  {'Criterion':16s} | {'ρ ↑':>7s} | {'Hit@1 ↑':>7s} | {'Hit@3 ↑':>7s} | {'MMRV ↓':>7s} | {'nRegret ↓':>9s} | {'Top3 SR ↑':>9s}")
        for m, v in data["ranking_perturbed"].items():
            print(
                f"  {m:16s} | {v['spearman_rho']:+7.3f} | {v['hit_at_1']:7.2f} | {v['hit_at_3']:7.2f} | "
                f"{v['mmrv']:7.3f} | {v['nregret']:9.3f} | {100*v['top3_mean_sr']:8.1f}%"
            )

    print(f"\n[VAL-01 Stage 2] Finished in {output['elapsed_sec']}s -> {out_dir / 'metrics_stage2.json'}")


if __name__ == "__main__":
    main()
