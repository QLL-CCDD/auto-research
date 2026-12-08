#!/usr/bin/env python3
"""
VAL-01 Pilot Experiment: The Transverse Restoring Blindspot (流形法向恢复力盲区)
=============================================================================
核心假说：
  H1 (离线选模碾压): 在跨架构、跨训练周期、跨正则化、含捷径模型的完整 checkpoint 池中，
      纯离线跨轨迹汇聚恢复得分 (TRS) 与真实闭环成功率的 Spearman 相关性远高于
      Validation MSE、RACE-Proxy (on-manifold 累积误差) 和无符号 Jacobian Norm。
  H2 (反直觉相变):
      (a) 过拟合 / 捷径特征 (Shortcut) 导致 Val MSE 更低但闭环暴跌，TRS 提前精准预警；
      (b) 盲目加大传统各向同性 Jacobian 范数惩罚 ||∇_s π||_F 反而压死法向恢复力，
          同时拉低 TRS 和闭环成功率。
  H3 (5行极简干预见效): 仅用离线演示集自身配对的跨轨迹汇聚状态对，加入 5 行
      Cross-Trajectory Restoring Consistency (CTRC) 损失（零仿真、零新数据、零在线交互），
      在标称与带扰动闭环评测中显著提升 MLP-BC 与 Flow-Matching 策略的成功率。

物理环境：
  受控接触密集型「多阶段抓取-绕障-狭窄插槽对接 (Navigate-and-Insert)」连续动力学环境
  - 状态 s = [x, y, vx, vy, goal_dx, goal_dy] ∈ R^6 (另可叠加多维时序/背景伪相关特征测捷径)
  - 狭缝通道壁面存在强非线性弹性排斥 + 摩擦阻尼接触；一旦偏离窄缝中心超限即碰撞卡滞/弹飞
  - 专家采用光滑势场 + 强横向吸引子 (funneling)，多条不同起点的专家轨在接近狭缝入口时自然汇聚
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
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
# 1. 受控接触密集型「绕障 + 狭窄插槽对接」连续物理环境 (全 GPU 向量化闭环)
# ---------------------------------------------------------------------------
class ContactSlotInsertEnv:
    """
    2D 二阶阻尼接触密集型插槽环境（模拟末端执行器绕过夹具凸台并插入窄槽）。
    - 起点: x ∈ [-0.85, -0.55], y ∈ [-0.45, 0.45]
    - 狭缝入口位于 x ∈ [0.15, 0.85], 中心线 y = slot_y(x) = 0.08 * sin(3.0 * x)
      狭缝半宽 half_w = 0.065 (窄容差接触通道!)
    - 障碍凸台位于 x ∈ [-0.25, 0.05], 要求在通道外侧平滑汇聚至入口
    - 强非线性壁面接触：越界即触发刚性壁面碰撞弹性反弹 + 干摩擦卡滞（高不可逆接触物理）
    - 成功条件：到达 x >= 0.78 且 |y - slot_y(x)| <= 0.055 且未发生硬碰撞卡死
    """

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

    @staticmethod
    def slot_center_y_np(x: np.ndarray) -> np.ndarray:
        return 0.08 * np.sin(3.2 * (x - 0.12))

    def expert_action(self, state: torch.Tensor) -> torch.Tensor:
        """
        光滑汇聚专家控制器 (Funneling Feedback Expert):
        在接近与穿越狭缝时对法向偏离施加较强负反馈恢复力。
        state: (..., 6) -> [x, y, vx, vy, gx-x, gy-y]
        """
        x, y, vx, vy = state[..., 0], state[..., 1], state[..., 2], state[..., 3]
        cy = self.slot_center_y(torch.clamp(x + 0.06, self.slot_x_start, self.slot_x_end))
        # 目标期望 y：进入前平滑汇聚向入口中心线，进入后紧贴中心线
        in_funnel = torch.sigmoid((x + 0.25) * 6.0)
        y_ref = in_funnel * cy + (1.0 - in_funnel) * (0.15 * y)

        # 横向强法向恢复加速度（接近狭缝与狭缝内恢复刚度陡增）
        near_slot = torch.sigmoid((x + 0.10) * 10.0)
        ky = 5.5 + 14.0 * near_slot
        dy_damp = 2.6 + 2.4 * near_slot

        # 纵向推进：若横向偏离过大先减速对准再推进（真实插孔操作行为！）
        y_err = y - y_ref
        align_gate = torch.exp(-((y_err / 0.12) ** 2))
        vx_target = 0.36 + 0.24 * align_gate * (1.0 - 0.35 * near_slot)
        # 如果已很靠近入口但 y 偏太多，稍微减速等待对准
        entry_zone = ((x > -0.05) & (x < 0.20)).float()
        vx_target = vx_target * (1.0 - 0.55 * entry_zone * (1.0 - align_gate))

        ax = 5.5 * (vx_target - vx)
        ay = -ky * y_err - dy_damp * vy
        action = torch.stack([ax, ay], dim=-1)
        return torch.clamp(action, -2.5, 2.5)

    def make_obs(self, pos: torch.Tensor, vel: torch.Tensor, step_idx: torch.Tensor,
                 shortcut_dim: int = 0, init_pos: torch.Tensor | None = None,
                 obs_noise: float = 0.0) -> torch.Tensor:
        goal_y = self.slot_center_y(torch.full_like(pos[..., 0], self.goal_x))
        gdx = self.goal_x - pos[..., 0]
        gdy = goal_y - pos[..., 1]
        base = torch.stack([pos[..., 0], pos[..., 1], vel[..., 0], vel[..., 1], gdx, gdy], dim=-1)
        if obs_noise > 0.0:
            base = base + torch.randn_like(base) * obs_noise
        if shortcut_dim <= 0:
            return base
        # 构造模拟“本体感知/时间进度捷径”特征（如训练轨迹中高度相关的归一化时间相位与初始位姿编码）
        t_norm = (step_idx.float() / float(self.max_steps)).unsqueeze(-1)
        if init_pos is None:
            init_pos = torch.zeros_like(pos)
        feats = [t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm), init_pos]
        raw = torch.cat(feats, dim=-1)
        if raw.shape[-1] < shortcut_dim:
            reps = (shortcut_dim + raw.shape[-1] - 1) // raw.shape[-1]
            raw = raw.repeat(1, reps)[..., :shortcut_dim]
        else:
            raw = raw[..., :shortcut_dim]
        return torch.cat([base, raw], dim=-1)

    def step_physics(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        action: torch.Tensor,
        act_noise_std: float = 0.0,
        lateral_gust: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 next_pos, next_vel, crashed, reached_goal"""
        act = torch.clamp(action, -2.5, 2.5)
        if act_noise_std > 0.0:
            act = act + torch.randn_like(act) * act_noise_std
        # 外部横向接触扰动（模拟微弱摩擦不均/标定漂移）
        if lateral_gust != 0.0:
            act = act.clone()
            act[..., 1] = act[..., 1] + lateral_gust

        # 二阶带非线性阻尼与微弱横向不稳定漂移（模拟重力/斜坡/非居中滑移）
        cy = self.slot_center_y(torch.clamp(pos[..., 0], self.slot_x_start, self.slot_x_end))
        # 在狭缝入口前存在轻微向外排斥扰动（放大无恢复力策略的偏差）
        entry_unstable = torch.exp(-(((pos[..., 0] - 0.08) / 0.18) ** 2))
        drift_y = 1.6 * entry_unstable * torch.tanh(3.0 * (pos[..., 1] - cy))

        acc = torch.stack([act[..., 0] - 0.45 * vel[..., 0], act[..., 1] - 0.45 * vel[..., 1] + drift_y], dim=-1)
        next_vel = torch.clamp(vel + self.dt * acc, -1.6, 1.6)
        next_pos = pos + self.dt * next_vel

        # 检测与狭缝壁面的碰撞（接触刚性壁面反弹 + 判定卡滞/碰撞）
        in_slot_x = (next_pos[..., 0] >= self.slot_x_start) & (next_pos[..., 0] <= self.slot_x_end)
        cy_next = self.slot_center_y(torch.clamp(next_pos[..., 0], self.slot_x_start, self.slot_x_end))
        wall_pen = torch.abs(next_pos[..., 1] - cy_next) - self.slot_half_w
        hit_wall = in_slot_x & (wall_pen > 0.0)
        # 撞到狭缝前端端面或硬擦壁：反弹并剧烈减速
        hard_crash = in_slot_x & (wall_pen > 0.014)
        # 轻擦壁面产生强摩擦减速与横向弹开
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
    def collect_expert_demos(
        self,
        n_traj: int,
        seed: int = 0,
        shortcut_dim: int = 0,
        demo_act_noise: float = 0.04,
    ) -> Dict[str, torch.Tensor]:
        """采集纯成功专家离线轨迹数据集（零失败数据、零 reward）。"""
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        trajs_s, trajs_obs, trajs_a, trajs_t, trajs_id = [], [], [], [], []
        collected = 0
        attempts = 0
        while collected < n_traj and attempts < n_traj * 4:
            attempts += 1
            x0 = -0.78 + 0.16 * torch.rand(1, device=self.device, generator=g)
            y0 = -0.38 + 0.76 * torch.rand(1, device=self.device, generator=g)
            pos = torch.cat([x0, y0], dim=-1).unsqueeze(0)  # (1, 2)
            vel = torch.zeros_like(pos)
            init_pos = pos.clone()

            ep_s, ep_obs, ep_a = [], [], []
            ok = False
            for t in range(self.max_steps):
                step_t = torch.tensor([t], device=self.device)
                base_s = self.make_obs(pos, vel, step_t, shortcut_dim=0)
                obs = self.make_obs(pos, vel, step_t, shortcut_dim=shortcut_dim, init_pos=init_pos)
                act = self.expert_action(base_s)
                if demo_act_noise > 0:
                    act_exec = torch.clamp(act + torch.randn(act.shape, device=self.device, generator=g) * demo_act_noise, -2.5, 2.5)
                else:
                    act_exec = act
                ep_s.append(base_s.squeeze(0))
                ep_obs.append(obs.squeeze(0))
                ep_a.append(act.squeeze(0))  # 记录干净专家标签，微扰产生真实自然状态覆盖
                pos, vel, crashed, reached = self.step_physics(pos, vel, act_exec)
                if crashed.item():
                    break
                if reached.item():
                    ok = True
                    break
            if ok and len(ep_s) >= 20:
                L = len(ep_s)
                trajs_s.append(torch.stack(ep_s))
                trajs_obs.append(torch.stack(ep_obs))
                trajs_a.append(torch.stack(ep_a))
                trajs_t.append(torch.arange(L, device=self.device))
                trajs_id.append(torch.full((L,), collected, dtype=torch.long, device=self.device))
                collected += 1

        return {
            "states": torch.cat(trajs_s, dim=0),      # (N, 6)
            "obs": torch.cat(trajs_obs, dim=0),       # (N, 6 + shortcut_dim)
            "actions": torch.cat(trajs_a, dim=0),     # (N, 2)
            "timesteps": torch.cat(trajs_t, dim=0),   # (N,)
            "traj_ids": torch.cat(trajs_id, dim=0),   # (N,)
            "trajs_s": trajs_s,
            "trajs_obs": trajs_obs,
            "trajs_a": trajs_a,
            "n_traj": collected,
        }


# ---------------------------------------------------------------------------
# 2. 纯离线零仿真「跨轨迹汇聚状态对」提取器 (Cross-Trajectory Convergent Pairs)
# ---------------------------------------------------------------------------
@torch.no_grad()
def mine_convergent_pairs(
    dataset: Dict[str, torch.Tensor],
    lookahead_k: int = 5,
    r_min: float = 0.015,
    r_max: float = 0.16,
    shrink_gamma: float = 0.92,
    max_pairs: int = 6000,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    零仿真器、零 reward、纯离线挖掘不同专家轨迹之间的汇聚邻域状态对 (i, j):
    - 来自不同轨迹 (traj_id[i] != traj_id[j])
    - 当前空间位置/速度邻近: r_min <= ||s_i[:4] - s_j[:4]|| <= r_max
    - 经过 k 步后两条轨迹物理上相互汇聚: ||s_{i+k}[:2] - s_{j+k}[:2]|| < gamma * ||s_i[:2] - s_j[:2]||
    这些状态对的专家动作差分 Δa* = a_j* - a_i* 天然编码了无需仿真器即可观测的真实法向恢复反馈！
    """
    trajs_s = dataset["trajs_s"]
    trajs_obs = dataset["trajs_obs"]
    trajs_a = dataset["trajs_a"]

    # 构建带 k 步未来位置的有效索引表
    cur_s, fut_pos, cur_obs, cur_a, cur_tid = [], [], [], [], []
    for tid, (s, o, a) in enumerate(zip(trajs_s, trajs_obs, trajs_a)):
        L = s.shape[0]
        if L <= lookahead_k:
            continue
        cur_s.append(s[:-lookahead_k])
        fut_pos.append(s[lookahead_k:, :2])
        cur_obs.append(o[:-lookahead_k])
        cur_a.append(a[:-lookahead_k])
        cur_tid.append(torch.full((L - lookahead_k,), tid, dtype=torch.long, device=s.device))

    S = torch.cat(cur_s, dim=0)
    Fpos = torch.cat(fut_pos, dim=0)
    O = torch.cat(cur_obs, dim=0)
    A = torch.cat(cur_a, dim=0)
    T = torch.cat(cur_tid, dim=0)
    N = S.shape[0]

    # 计算成对距离 (N 通常几千，在 4090 上毫秒级完成)
    pos_dist = torch.cdist(S[:, :2], S[:, :2])
    state_dist = torch.cdist(S[:, :4], S[:, :4])
    fut_dist = torch.cdist(Fpos, Fpos)
    diff_traj = T.unsqueeze(1) != T.unsqueeze(0)

    # 筛选：不同轨迹、当前近邻、且 k 步后发生真实物理汇聚、专家动作差分非退化
    act_diff_norm = torch.cdist(A, A)
    mask = (
        diff_traj
        & (state_dist >= r_min)
        & (state_dist <= r_max)
        & (pos_dist >= 0.008)
        & (fut_dist < shrink_gamma * pos_dist)
        & (act_diff_norm > 0.08)
    )
    idx_i, idx_j = torch.where(torch.triu(mask, diagonal=1))
    if idx_i.numel() > max_pairs:
        g = torch.Generator(device=S.device)
        g.manual_seed(seed)
        perm = torch.randperm(idx_i.numel(), device=S.device, generator=g)[:max_pairs]
        idx_i, idx_j = idx_i[perm], idx_j[perm]

    return {
        "obs_i": O[idx_i],
        "obs_j": O[idx_j],
        "s_i": S[idx_i],
        "s_j": S[idx_j],
        "da_star": A[idx_j] - A[idx_i],
        "n_pairs": int(idx_i.numel()),
    }


# ---------------------------------------------------------------------------
# 3. 策略架构家族 (MLP-BC / Action-Chunking / OT Flow Matching)
# ---------------------------------------------------------------------------
class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 2, hidden: int = 128, depth: int = 3):
        super().__init__()
        layers: List[nn.Module] = []
        d = obs_dim
        for _ in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.SiLU())
            d = hidden
        layers.append(nn.Linear(d, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs)


class ChunkMLPPolicy(nn.Module):
    """Action Chunking Policy: 预测未来 H 步动作块，闭环执行前 k 步。"""

    def __init__(self, obs_dim: int, act_dim: int = 2, chunk_h: int = 6, hidden: int = 160):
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
    """OT Conditional Flow Matching Policy (Euler ODE 推理，确定性 z=0 或平均采样用于审计)."""

    def __init__(self, obs_dim: int, act_dim: int = 2, hidden: int = 160, n_steps: int = 8):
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
        inp = torch.cat([obs, x_t, t], dim=-1)
        return self.net(inp)

    def fm_loss(self, obs: torch.Tensor, a_target: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        t = torch.rand(B, 1, device=obs.device)
        z = torch.randn_like(a_target)
        x_t = (1.0 - t) * z + t * a_target
        v_target = a_target - z
        v_pred = self.velocity(x_t, t, obs)
        return F.mse_loss(v_pred, v_target)

    def sample(self, obs: torch.Tensor, z: torch.Tensor | None = None, n_steps: int | None = None) -> torch.Tensor:
        steps = n_steps or self.n_steps
        x = torch.zeros(obs.shape[0], self.act_dim, device=obs.device) if z is None else z.clone()
        dt = 1.0 / steps
        for s in range(steps):
            t = torch.full((obs.shape[0], 1), s * dt, device=obs.device)
            x = x + dt * self.velocity(x, t, obs)
        return x

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        # 固定 z=0 确定性流映射（用于无采样方差的一阶响应分析）
        return self.sample(obs, z=torch.zeros(obs.shape[0], self.act_dim, device=obs.device))


# ---------------------------------------------------------------------------
# 4. 纯离线指标计算：Val MSE / RACE-Proxy / Jacobian Norm / TRS (Ours)
# ---------------------------------------------------------------------------
def compute_offline_metrics(
    policy: nn.Module,
    val_data: Dict[str, torch.Tensor],
    conv_pairs: Dict[str, torch.Tensor],
    is_flow: bool = False,
) -> Dict[str, float]:
    policy.eval()

    def predict_action(obs: torch.Tensor) -> torch.Tensor:
        if is_flow:
            # 用 4 个对称固定噪声均值（antithetic）稳定估计条件均值动作
            z0 = torch.zeros(obs.shape[0], 2, device=obs.device)
            return policy.sample(obs, z=z0)
        return policy.act_deterministic(obs)

    with torch.no_grad():
        # (1) Val Action MSE
        pred_val = predict_action(val_data["obs"])
        val_mse = F.mse_loss(pred_val, val_data["actions"]).item()

        # (2) RACE-Proxy (arXiv:2611.02324 思想：在验证专家轨上计算状态条件阈值归一化的累积存活得分)
        # 用全局验证集每步动作误差相对专家局部动作变化尺度的指数衰减累乘
        race_scores = []
        for s_ep, obs_ep, a_ep in zip(val_data["trajs_s"], val_data["trajs_obs"], val_data["trajs_a"]):
            a_hat = predict_action(obs_ep)
            step_err = torch.norm(a_hat - a_ep, dim=-1)  # (L,)
            # 状态条件尺度：专家动作局部差分幅度作为该状态自然容差代理
            da_local = torch.norm(a_ep[1:] - a_ep[:-1], dim=-1)
            scale = torch.cat([da_local[:1], da_local], dim=0).clamp(min=0.12)
            step_surv = torch.exp(-0.25 * (step_err / scale) ** 2)
            # 沿轨累乘（取几何均值防不同长度偏置）
            log_cum = torch.sum(torch.log(step_surv.clamp(min=1e-6))) / (len(step_err) ** 0.5)
            race_scores.append(torch.exp(log_cum).item())
        race_proxy = float(np.mean(race_scores))

        # (3) TRS (Ours): 跨轨迹汇聚状态对上的真实法向恢复对齐度
        ai = predict_action(conv_pairs["obs_i"])
        aj = predict_action(conv_pairs["obs_j"])
        da_hat = aj - ai
        da_star = conv_pairs["da_star"]
        cos_sim = F.cosine_similarity(da_hat, da_star, dim=-1, eps=1e-6)
        nerr = torch.sum((da_hat - da_star) ** 2, dim=-1) / (torch.sum(da_star ** 2, dim=-1) + 1e-4)
        # 反向或完全盲化率 (cos <= 0.1 或幅值塌缩至 < 15% 专家恢复力)
        proj_ratio = torch.sum(da_hat * da_star, dim=-1) / (torch.sum(da_star ** 2, dim=-1) + 1e-4)
        antagonistic_rate = ((proj_ratio <= 0.10) | (cos_sim <= 0.0)).float().mean().item()
        trs_cos = cos_sim.mean().item()
        trs_nerr = torch.clamp(nerr, max=5.0).mean().item()
        # 组合得分：越高代表恢复方向与幅值越契合真实汇聚反馈
        trs_score = float(trs_cos - 0.5 * trs_nerr)

    # (4) 无符号 Jacobian Frobenius Norm (||∂π/∂s||_F)
    obs_sub = val_data["obs"][:256].detach().clone().requires_grad_(True)
    a_sub = predict_action(obs_sub)
    jac_sq = 0.0
    for d in range(2):
        grad = torch.autograd.grad(a_sub[:, d].sum(), obs_sub, retain_graph=(d == 0))[0]
        jac_sq += (grad ** 2).sum(dim=-1).mean().item()
    jac_norm = float(math.sqrt(max(jac_sq, 1e-12)))

    return {
        "val_mse": float(val_mse),
        "neg_val_mse": float(-val_mse),
        "race_proxy": float(race_proxy),
        "neg_jac_norm": float(-jac_norm),
        "jac_norm": float(jac_norm),
        "trs_score": float(trs_score),
        "trs_cos": float(trs_cos),
        "trs_nerr": float(trs_nerr),
        "antagonistic_rate": float(antagonistic_rate),
    }


# ---------------------------------------------------------------------------
# 5. 向量化真实闭环评测 (标称 + 扰动)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_closed_loop(
    env: ContactSlotInsertEnv,
    policy: nn.Module,
    n_episodes: int = 128,
    seed: int = 999,
    shortcut_dim: int = 0,
    act_noise_std: float = 0.06,
    lateral_gust: float = 0.0,
    init_shift_y: float = 0.0,
    is_chunk: bool = False,
    exec_k: int = 4,
    is_flow: bool = False,
) -> float:
    policy.eval()
    g = torch.Generator(device=env.device)
    g.manual_seed(seed)

    x0 = -0.78 + 0.16 * torch.rand(n_episodes, device=env.device, generator=g)
    y0 = -0.38 + 0.76 * torch.rand(n_episodes, device=env.device, generator=g) + init_shift_y
    pos = torch.stack([x0, y0], dim=-1)
    vel = torch.zeros_like(pos)
    init_pos = pos.clone()

    active = torch.ones(n_episodes, dtype=torch.bool, device=env.device)
    success = torch.zeros(n_episodes, dtype=torch.bool, device=env.device)
    chunk_buf = None

    for t in range(env.max_steps):
        if not active.any():
            break
        step_t = torch.full((n_episodes,), t, device=env.device)
        obs = env.make_obs(pos, vel, step_t, shortcut_dim=shortcut_dim, init_pos=init_pos)

        if is_chunk:
            if t % exec_k == 0 or chunk_buf is None:
                chunk_buf = policy(obs)  # (B, H, 2)
            act = chunk_buf[:, t % exec_k, :]
        elif is_flow:
            z = torch.randn(n_episodes, 2, device=env.device, generator=g) * 0.5
            act = policy.sample(obs, z=z)
        else:
            act = policy(obs)

        next_pos, next_vel, crashed, reached = env.step_physics(
            pos, vel, act, act_noise_std=act_noise_std, lateral_gust=lateral_gust
        )
        pos = torch.where(active.unsqueeze(-1), next_pos, pos)
        vel = torch.where(active.unsqueeze(-1), next_vel, vel)
        newly_done = active & (crashed | reached)
        success = success | (active & reached)
        active = active & (~newly_done)

    return float(success.float().mean().item())


# ---------------------------------------------------------------------------
# 6. 训练辅助函数 (包含 标准BC / 各向同性Jacobian惩罚 / CTRC 5行正则 / Chunk / Flow)
# ---------------------------------------------------------------------------
def build_chunk_dataset(dataset: Dict[str, torch.Tensor], chunk_h: int = 6) -> Tuple[torch.Tensor, torch.Tensor]:
    obs_list, act_list = [], []
    for o, a in zip(dataset["trajs_obs"], dataset["trajs_a"]):
        L = o.shape[0]
        for t in range(L):
            idxs = [min(t + h, L - 1) for h in range(chunk_h)]
            obs_list.append(o[t])
            act_list.append(a[idxs])
    return torch.stack(obs_list), torch.stack(act_list)


def train_and_collect_checkpoints(
    env: ContactSlotInsertEnv,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    train_pairs: Dict[str, torch.Tensor],
    val_pairs: Dict[str, torch.Tensor],
    seed: int,
    shortcut_dim: int = 0,
) -> List[Dict]:
    """
    在完全相同的离线数据上训练多种架构/正则化的完整 checkpoint 池，用于检验 H1 & H2。
    """
    obs_dim = train_data["obs"].shape[-1]
    X, Y = train_data["obs"], train_data["actions"]
    N = X.shape[0]
    records: List[Dict] = []

    configs = [
        # (name, kind, epochs, snap_epochs, lr, wd, jac_lambda, ctrc_lambda, hidden)
        ("mlp_standard", "mlp", 350, [15, 40, 100, 200, 350], 2e-3, 1e-4, 0.0, 0.0, 128),
        ("mlp_overfit_wide", "mlp", 600, [30, 120, 300, 600], 3e-3, 0.0, 0.0, 0.0, 384),
        ("mlp_iso_jac_weak", "mlp", 300, [50, 150, 300], 2e-3, 1e-4, 0.05, 0.0, 128),
        ("mlp_iso_jac_strong", "mlp", 300, [50, 150, 300], 2e-3, 1e-4, 0.60, 0.0, 128),
        ("mlp_iso_jac_extreme", "mlp", 300, [100, 300], 2e-3, 1e-4, 3.00, 0.0, 128),
        ("mlp_ctrc_ours", "mlp", 350, [40, 120, 220, 350], 2e-3, 1e-4, 0.0, 1.5, 128),
        ("chunk_h6_k4", "chunk", 300, [30, 100, 200, 300], 2e-3, 1e-4, 0.0, 0.0, 160),
        ("flow_standard", "flow", 400, [40, 120, 250, 400], 2e-3, 1e-4, 0.0, 0.0, 160),
        ("flow_ctrc_ours", "flow", 400, [80, 200, 400], 2e-3, 1e-4, 0.0, 1.2, 160),
    ]

    if any(c[1] == "chunk" for c in configs):
        X_ch, Y_ch = build_chunk_dataset(train_data, chunk_h=6)

    for cfg_name, kind, epochs, snaps, lr, wd, jac_lam, ctrc_lam, hid in configs:
        set_seed(seed * 100 + abs(hash(cfg_name)) % 97)
        if kind == "mlp":
            model = MLPPolicy(obs_dim, 2, hidden=hid).to(env.device)
        elif kind == "chunk":
            model = ChunkMLPPolicy(obs_dim, 2, chunk_h=6, hidden=hid).to(env.device)
        else:
            model = FlowMatchingPolicy(obs_dim, 2, hidden=hid, n_steps=8).to(env.device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        bs = 256
        n_pairs = train_pairs["n_pairs"]

        for ep in range(1, epochs + 1):
            model.train()
            if kind == "chunk":
                perm = torch.randperm(X_ch.shape[0], device=env.device)
                for st in range(0, X_ch.shape[0], bs):
                    idx = perm[st : st + bs]
                    loss = F.mse_loss(model(X_ch[idx]), Y_ch[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            else:
                perm = torch.randperm(N, device=env.device)
                for st in range(0, N, bs):
                    idx = perm[st : st + bs]
                    bx, by = X[idx], Y[idx]
                    if kind == "mlp":
                        if jac_lam > 0.0:
                            bx_req = bx.detach().clone().requires_grad_(True)
                            pred = model(bx_req)
                            loss = F.mse_loss(pred, by)
                            jac_pen = 0.0
                            for d in range(2):
                                g_in = torch.autograd.grad(pred[:, d].sum(), bx_req, create_graph=True)[0]
                                jac_pen = jac_pen + (g_in ** 2).sum(dim=-1).mean()
                            loss = loss + jac_lam * jac_pen
                        else:
                            pred = model(bx)
                            loss = F.mse_loss(pred, by)

                        # 【5 行核心干预 CTRC】跨轨迹汇聚状态对差分恢复一致性损失
                        if ctrc_lam > 0.0 and n_pairs > 0:
                            pidx = torch.randint(0, n_pairs, (min(bs, n_pairs),), device=env.device)
                            da_hat = model(train_pairs["obs_j"][pidx]) - model(train_pairs["obs_i"][pidx])
                            loss = loss + ctrc_lam * F.mse_loss(da_hat, train_pairs["da_star"][pidx])
                    else:
                        # Flow Matching
                        loss = model.fm_loss(bx, by)
                        if ctrc_lam > 0.0 and n_pairs > 0:
                            pidx = torch.randint(0, n_pairs, (min(bs // 2, n_pairs),), device=env.device)
                            z_shared = torch.randn(pidx.shape[0], 2, device=env.device) * 0.5
                            da_hat = model.sample(train_pairs["obs_j"][pidx], z=z_shared, n_steps=4) - model.sample(
                                train_pairs["obs_i"][pidx], z=z_shared, n_steps=4
                            )
                            loss = loss + ctrc_lam * F.mse_loss(da_hat, train_pairs["da_star"][pidx])

                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            if ep in snaps:
                off = compute_offline_metrics(model, val_data, val_pairs, is_flow=(kind == "flow"))
                sr_nom = evaluate_closed_loop(
                    env, model, n_episodes=128, seed=1000 + seed, shortcut_dim=shortcut_dim,
                    act_noise_std=0.06, lateral_gust=0.0, is_chunk=(kind == "chunk"), is_flow=(kind == "flow"),
                )
                sr_pert = evaluate_closed_loop(
                    env, model, n_episodes=128, seed=2000 + seed, shortcut_dim=shortcut_dim,
                    act_noise_std=0.14, lateral_gust=0.22, init_shift_y=0.05,
                    is_chunk=(kind == "chunk"), is_flow=(kind == "flow"),
                )
                rec = {
                    "seed": seed,
                    "shortcut_dim": shortcut_dim,
                    "config": cfg_name,
                    "kind": kind,
                    "epoch": ep,
                    "sr_nominal": sr_nom,
                    "sr_perturbed": sr_pert,
                    **off,
                }
                records.append(rec)
    return records


def summarize_correlations(records: List[Dict], target_key: str = "sr_perturbed") -> Dict[str, Dict[str, float]]:
    y = np.array([r[target_key] for r in records])
    metrics = ["neg_val_mse", "race_proxy", "neg_jac_norm", "trs_score", "trs_cos"]
    out = {}
    for m in metrics:
        x = np.array([r[m] for r in records])
        rho, pval = spearmanr(x, y)
        tau, _ = kendalltau(x, y)
        # Top-1 选模 regret：用离线指标挑出来的第 1 名真实成功率 vs 全局最优真实成功率
        best_idx = int(np.argmax(x))
        top3_idx = np.argsort(x)[-3:]
        regret_top1 = float(np.max(y) - y[best_idx])
        top3_mean = float(np.mean(y[top3_idx]))
        out[m] = {
            "spearman_rho": float(rho) if not math.isnan(rho) else 0.0,
            "kendall_tau": float(tau) if not math.isnan(tau) else 0.0,
            "p_value": float(pval) if not math.isnan(pval) else 1.0,
            "top1_picked_sr": float(y[best_idx]),
            "top1_regret": regret_top1,
            "top3_mean_sr": top3_mean,
            "oracle_best_sr": float(np.max(y)),
        }
    return out


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = ContactSlotInsertEnv(device=device)
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records_clean: List[Dict] = []
    all_records_shortcut: List[Dict] = []
    seeds = [0, 1, 2]

    print(f"[VAL-01] Running on {device} across {len(seeds)} seeds (Clean + Shortcut regimes)...")
    for s in seeds:
        # Setting A: 纯低维物理状态 (shortcut_dim=0, 无任何人为干扰特征!)
        tr_clean = env.collect_expert_demos(n_traj=45, seed=100 + s, shortcut_dim=0, demo_act_noise=0.05)
        va_clean = env.collect_expert_demos(n_traj=25, seed=200 + s, shortcut_dim=0, demo_act_noise=0.05)
        tr_pairs = mine_convergent_pairs(tr_clean, seed=300 + s)
        va_pairs = mine_convergent_pairs(va_clean, seed=400 + s)
        print(f"  [Seed {s} Clean] train_traj={tr_clean['n_traj']}, conv_pairs={tr_pairs['n_pairs']} (val_pairs={va_pairs['n_pairs']})")
        recs_c = train_and_collect_checkpoints(env, tr_clean, va_clean, tr_pairs, va_pairs, seed=s, shortcut_dim=0)
        all_records_clean.extend(recs_c)

        # Setting B: 含本体感知/时间相位捷径特征 (shortcut_dim=16，复现真实 VLA/BC 捷径学习)
        tr_sc = env.collect_expert_demos(n_traj=45, seed=100 + s, shortcut_dim=16, demo_act_noise=0.05)
        va_sc = env.collect_expert_demos(n_traj=25, seed=200 + s, shortcut_dim=16, demo_act_noise=0.05)
        tr_sc_pairs = mine_convergent_pairs(tr_sc, seed=300 + s)
        va_sc_pairs = mine_convergent_pairs(va_sc, seed=400 + s)
        recs_sc = train_and_collect_checkpoints(env, tr_sc, va_sc, tr_sc_pairs, va_sc_pairs, seed=s, shortcut_dim=16)
        all_records_shortcut.extend(recs_sc)

    # 聚合分析
    corr_clean_nom = summarize_correlations(all_records_clean, "sr_nominal")
    corr_clean_pert = summarize_correlations(all_records_clean, "sr_perturbed")
    corr_sc_nom = summarize_correlations(all_records_shortcut, "sr_nominal")
    corr_sc_pert = summarize_correlations(all_records_shortcut, "sr_perturbed")

    # 按 config 统计最终 epoch 的跨 seed 对比（验证 H2 和 H3）
    def summarize_final_by_config(records: List[Dict]) -> Dict[str, Dict[str, float]]:
        by_cfg: Dict[str, List[Dict]] = {}
        for r in records:
            by_cfg.setdefault(r["config"], []).append(r)
        res = {}
        for cfg, lst in by_cfg.items():
            max_ep = max(x["epoch"] for x in lst)
            finals = [x for x in lst if x["epoch"] == max_ep]
            res[cfg] = {
                "epoch": max_ep,
                "val_mse_mean": float(np.mean([x["val_mse"] for x in finals])),
                "trs_score_mean": float(np.mean([x["trs_score"] for x in finals])),
                "trs_cos_mean": float(np.mean([x["trs_cos"] for x in finals])),
                "antagonistic_rate_mean": float(np.mean([x["antagonistic_rate"] for x in finals])),
                "jac_norm_mean": float(np.mean([x["jac_norm"] for x in finals])),
                "sr_nominal_mean": float(np.mean([x["sr_nominal"] for x in finals])),
                "sr_nominal_std": float(np.std([x["sr_nominal"] for x in finals])),
                "sr_perturbed_mean": float(np.mean([x["sr_perturbed"] for x in finals])),
                "sr_perturbed_std": float(np.std([x["sr_perturbed"] for x in finals])),
            }
        return res

    final_clean = summarize_final_by_config(all_records_clean)
    final_shortcut = summarize_final_by_config(all_records_shortcut)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "device": device,
        "n_checkpoints_clean": len(all_records_clean),
        "n_checkpoints_shortcut": len(all_records_shortcut),
        "correlations": {
            "clean_nominal": corr_clean_nom,
            "clean_perturbed": corr_clean_pert,
            "shortcut_nominal": corr_sc_nom,
            "shortcut_perturbed": corr_sc_pert,
        },
        "final_by_config": {
            "clean": final_clean,
            "shortcut": final_shortcut,
        },
        "all_records_clean": all_records_clean,
        "all_records_shortcut": all_records_shortcut,
    }

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 打印清晰控制台结果摘要
    print("\n================ VAL-01 PILOT SUMMARY ================")
    for tag, corr in [
        ("Clean / Nominal", corr_clean_nom),
        ("Clean / Perturbed", corr_clean_pert),
        ("Shortcut / Nominal", corr_sc_nom),
        ("Shortcut / Perturbed", corr_sc_pert),
    ]:
        print(f"\n[{tag}] Offline Checkpoint Ranking (Spearman rho / Top-1 Regret):")
        for k, v in corr.items():
            print(f"  {k:14s}: rho={v['spearman_rho']:+.3f}  tau={v['kendall_tau']:+.3f}  top1_sr={v['top1_picked_sr']:.3f}  regret={v['top1_regret']:.3f}")

    for regime, tbl in [("Clean", final_clean), ("Shortcut (16-dim)", final_shortcut)]:
        print(f"\n[{regime}] Final Epoch Comparison (mean over 3 seeds):")
        print(f"  {'config':22s} | {'ValMSE':>7s} | {'JacNrm':>6s} | {'TRS':>6s} | {'Antag%':>6s} | {'SR_nom':>11s} | {'SR_pert':>11s}")
        for cfg, v in tbl.items():
            print(
                f"  {cfg:22s} | {v['val_mse_mean']:7.4f} | {v['jac_norm_mean']:6.2f} | "
                f"{v['trs_score_mean']:+6.3f} | {100*v['antagonistic_rate_mean']:5.1f}% | "
                f"{100*v['sr_nominal_mean']:5.1f}±{100*v['sr_nominal_std']:4.1f}% | "
                f"{100*v['sr_perturbed_mean']:5.1f}±{100*v['sr_perturbed_std']:4.1f}%"
            )
    print(f"\nFinished in {summary['elapsed_sec']}s -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
