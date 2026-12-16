#!/usr/bin/env python3
"""
NV8-01 Stage-0b Single-Seed Duel on Public 3D RoboMimic (Square-PH & Can-PH)
=============================================================================
基于 Stage-0a 实测暴露的『1-Step 丝滑多模态三难困境』开展最公平单核心机制对决：
  - 严格修复 DSAL (2612.14443) 的 3 项实现公平性（Delta_T=H*dt 归一化、夹爪初始态 -1.0 对齐、
    异步延迟 t-d 观测-动作对齐），绝不拿有缺陷复现当稻草人（G20）；
  - 同时纳入最强多步钢人 flow16_async_hermite、经典 Veto-1 钢人 veto1_hermite_1step、
    核心单峰消融 ablation_ps2_unimodal (M=1, 对标 ProDMP/二阶单峰 DSAL)，以及完整 ours_ml_ps2；
  - 所有模型同硬件 (RTX 5090)、严格 FP32 (allow_tf32=False)、同等参数量 (<2.2M)、同 CRN 50 局。
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th

LOW_DIM_KEYS_HDF5 = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
LOW_DIM_KEYS_ENV = ("object-state", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def extract_env_obs(obs_dict: dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in LOW_DIM_KEYS_ENV], axis=0)


def load_robomimic_demos(hdf5_path: str) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    demos: list[dict[str, np.ndarray]] = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        demo_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))
        for dk in demo_keys:
            g = f["data"][dk]
            obs = np.concatenate([np.asarray(g["obs"][k][:], dtype=np.float32) for k in LOW_DIM_KEYS_HDF5], axis=-1)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            demos.append({"obs": obs, "actions": acts, "demo_key": dk})
    return demos, env_args


class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Normalizer":
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def build_training_windows(
    demos: list[dict[str, np.ndarray]],
    obs_horizon: int = 2,
    pred_horizon: int = 16,
    dt0: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Normalizer]:
    """返回 (obs_cond, prev_action, prev_vel, action_chunk, valid_mask, obs_norm)。"""
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))

    obs_cond_list, prev_act_list, prev_vel_list, chunk_list, mask_list = [], [], [], [], []
    for d in demos:
        obs = obs_norm.encode(d["obs"])
        acts = d["actions"]
        T, act_dim = acts.shape
        for t in range(T):
            o_hist = [obs[max(0, t - obs_horizon + 1 + i)] for i in range(obs_horizon)]
            obs_cond_list.append(np.concatenate(o_hist, axis=0))
            a_m1 = acts[max(0, t - 1)]
            a_m2 = acts[max(0, t - 2)]
            v_m1 = (a_m1 - a_m2) / dt0 if t >= 2 else np.zeros(act_dim, dtype=np.float32)
            prev_act_list.append(a_m1.copy())
            prev_vel_list.append(v_m1.copy())
            chunk = np.zeros((pred_horizon, act_dim), dtype=np.float32)
            mask = np.zeros((pred_horizon,), dtype=np.float32)
            for h in range(pred_horizon):
                idx = t + h
                if idx < T:
                    chunk[h] = acts[idx]
                    mask[h] = 1.0
                else:
                    chunk[h] = acts[T - 1]
                    mask[h] = 0.0
            chunk_list.append(chunk)
            mask_list.append(mask)

    return (
        np.stack(obs_cond_list, axis=0),
        np.stack(prev_act_list, axis=0),
        np.stack(prev_vel_list, axis=0),
        np.stack(chunk_list, axis=0),
        np.stack(mask_list, axis=0),
        obs_norm,
    )


# ---------------------------------------------------------------------------
# 网络基元（全臂同宽同深，参数量均 <2.2M）
# ---------------------------------------------------------------------------
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.reshape(-1, 1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.ln1(x)))
        h = self.fc2(self.ln2(h))
        return x + h


class FlowMatchingChunkHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.time_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + horizon * act_dim + 64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t_flow: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        inp = torch.cat([obs_cond, x_t.reshape(B, -1), self.time_emb(t_flow)], dim=-1)
        h = F.silu(self.in_proj(inp))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, n_steps: int = 16, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        x = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / float(n_steps)
        for i in range(n_steps):
            t_val = torch.full((B,), float(i) * dt, device=obs_cond.device, dtype=torch.float32)
            x = x + dt * self.forward(obs_cond, x, t_val)
        return torch.clamp(x, -1.0, 1.0)


class DSALFixedHead(nn.Module):
    """
    满配公平修复版 DSAL (arXiv:2612.14443):
      - 使用整块时长 delta_T = horizon * dt0 归一化残差系数 (tau / delta_T in [0, 1])，消除 16x 梯度条件数畸变；
      - 6-DoF 连续运动维度严格采用 DSAL 一阶解析闭式解 S(c, a_s, tau) = a_s + (tau / delta_T) * R(c, a_s, tau)；
      - 夹爪通道 (dim 6) 独立由同网络输出平滑 logits 避免零初值分布外夹爪锁死。
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        horizon: int = 16,
        hidden: int = 512,
        depth: int = 3,
        dt0: float = 0.05,
        decay_k: float = 6.0,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.horizon = horizon
        self.dt0 = float(dt0)
        self.delta_T = float(horizon * dt0)
        self.decay_k = float(decay_k)
        self.tau_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Linear(obs_dim + act_dim, hidden)
        self.tau_proj = nn.Linear(64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, act_dim)

    def forward_queries(self, obs_cond: torch.Tensor, a_s: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        B, Q = tau.shape
        c_h = F.silu(self.cond_proj(torch.cat([obs_cond, a_s], dim=-1)))
        t_h = F.silu(self.tau_proj(self.tau_emb(tau.reshape(-1) / self.delta_T).reshape(B, Q, -1)))
        h = c_h.unsqueeze(1) + t_h
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(self.out_norm(h))  # (B, Q, 7)
        scale = (tau / self.delta_T).unsqueeze(-1)
        pos6 = a_s[:, :6].unsqueeze(1) + scale * raw[:, :, :6]
        grip = torch.tanh(raw[:, :, 6:7])
        return torch.cat([pos6, grip], dim=-1)

    @torch.no_grad()
    def predict_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = torch.arange(1, self.horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0
        taus = taus.unsqueeze(0).expand(B, -1)
        return torch.clamp(self.forward_queries(obs_cond, a_s, taus), -1.0, 1.0)


class OneStepChunkHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.in_proj = nn.Linear(obs_dim + act_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, a_s: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        h = F.silu(self.in_proj(torch.cat([obs_cond, a_s], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def predict_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.forward(obs_cond, a_s), -1.0, 1.0)


class PhaseSpaceModeLockedSemigroupHead(nn.Module):
    """
    Ours (ML-PS2) 及核心单峰消融 (num_modes=1, PS2-Unimodal):
      二阶临界阻尼相空间解析闭式半群 + 多模态 Winner-Takes-All 连续动力学监督 + O(1) 相空间模态锁定:
        S_theta^(m)(c, a_s, v_s, tau) = a_s + tau * v_s * exp(-omega * tau) + (tau / delta_T)^2 * R_theta^(m)(c, a_s, v_s, tau)
      性质:
        1) tau=0 处严格满足 S(0)=a_s 且 dS/dtau(0)=v_s（解析恒保 C1 位置+速度连续，零冲激加速度）；
        2) 单次并行前向即可输出全部 M 条候选连续轨迹及先验模态分布 pi_theta(m|c)，O(1) 任意时刻查询；
        3) 异步重规划时，通过闭式相空间前缀续接能量直接锁定最一致合法模态，彻底避免均值坍缩与跨模态硬插值。
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_modes: int = 8,
        horizon: int = 16,
        hidden: int = 512,
        depth: int = 3,
        dt0: float = 0.05,
        omega: float = 10.0,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.num_modes = int(num_modes)
        self.horizon = horizon
        self.dt0 = float(dt0)
        self.delta_T = float(horizon * dt0)
        self.omega = float(omega)
        self.tau_emb = SinusoidalTimeEmb(64)
        # 输入条件: obs_cond + a_s(7) + scaled v_s(6)
        self.cond_proj = nn.Linear(obs_dim + act_dim + 6, hidden)
        self.tau_proj = nn.Linear(64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        # 一次性并行输出全部 M 个模态分支的残差 + 夹爪值
        self.out_proj = nn.Linear(hidden, self.num_modes * act_dim)
        # 模态先验分布头 pi_theta(m | obs_cond)
        self.prior_head = nn.Sequential(
            nn.Linear(obs_dim, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, self.num_modes),
        )

    def forward_all_modes(
        self,
        obs_cond: torch.Tensor,
        a_s: torch.Tensor,
        v_s: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        obs_cond: (B, obs_dim), a_s: (B, 7), v_s: (B, 7), tau: (B, Q) seconds.
        Returns:
          pred_modes: (B, M, Q, 7)
          prior_logits: (B, M)
        """
        B, Q = tau.shape
        v_scaled = torch.clamp(v_s[:, :6] * self.dt0, -2.0, 2.0)  # 无量纲化一步速度
        c_h = F.silu(self.cond_proj(torch.cat([obs_cond, a_s, v_scaled], dim=-1)))  # (B, H)
        t_h = F.silu(self.tau_proj(self.tau_emb(tau.reshape(-1) / self.delta_T).reshape(B, Q, -1)))
        h = c_h.unsqueeze(1) + t_h
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(self.out_norm(h)).reshape(B, Q, self.num_modes, self.act_dim).permute(0, 2, 1, 3)  # (B, M, Q, 7)

        # C1 二阶临界阻尼解析边界基: a_s + tau * v_s * exp(-omega * tau) + (tau / delta_T)^2 * R
        tau_u = tau.unsqueeze(1).unsqueeze(-1)  # (B, 1, Q, 1)
        vel_term = tau_u * torch.exp(-self.omega * tau_u) * v_s[:, :6].unsqueeze(1).unsqueeze(2)
        quad_scale = (tau_u / self.delta_T) ** 2
        # 注：为了保证小 tau 也有足够可控表达，用 1 - (1 + omega*tau)*exp(-omega*tau) 作为平滑 C1 增益（O(tau^2) 当 tau->0，大 tau 趋近 1！）
        c1_gain = 1.0 - (1.0 + self.omega * tau_u) * torch.exp(-self.omega * tau_u)
        pos6 = a_s[:, :6].unsqueeze(1).unsqueeze(2) + vel_term + c1_gain * raw[:, :, :, :6]
        grip = torch.tanh(raw[:, :, :, 6:7])
        pred_modes = torch.cat([pos6, grip], dim=-1)
        prior_logits = self.prior_head(obs_cond)
        return pred_modes, prior_logits

    @torch.no_grad()
    def predict_all_chunks(
        self, obs_cond: torch.Tensor, a_s: torch.Tensor, v_s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs_cond.shape[0]
        taus = torch.arange(1, self.horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0
        taus = taus.unsqueeze(0).expand(B, -1)
        modes, logits = self.forward_all_modes(obs_cond, a_s, v_s, taus)
        return torch.clamp(modes, -1.0, 1.0), logits


# ---------------------------------------------------------------------------
# 解析曲线与 Veto-1 三次 Hermite 样条
# ---------------------------------------------------------------------------
def eval_piecewise_linear_gamma_and_vel(
    chunk_with_a0: torch.Tensor, tau: torch.Tensor, dt0: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """给定 [gamma(s), ..., gamma(s+H*dt0)]，返回任意 tau 处的 gamma(s+tau) 与 gamma_dot(s)。"""
    B, Hp1, D = chunk_with_a0.shape
    H = Hp1 - 1
    u = torch.clamp(tau / dt0, 0.0, float(H) - 1e-6)
    idx0 = torch.floor(u).long()
    idx1 = torch.clamp(idx0 + 1, max=H)
    frac = (u - idx0.float()).unsqueeze(-1)
    g0 = torch.gather(chunk_with_a0, 1, idx0.unsqueeze(-1).expand(B, tau.shape[1], D))
    g1 = torch.gather(chunk_with_a0, 1, idx1.unsqueeze(-1).expand(B, tau.shape[1], D))
    gamma_tau = (1.0 - frac) * g0 + frac * g1
    gamma_dot_0 = (chunk_with_a0[:, 1, :] - chunk_with_a0[:, 0, :]) / dt0
    return gamma_tau, gamma_dot_0


def apply_cubic_hermite_bridge(
    new_chunk: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, dt: float = 0.05, bridge_steps: int = 4
) -> np.ndarray:
    out = new_chunk.copy()
    B = min(int(bridge_steps), len(out) - 2)
    if B < 2:
        return out
    T_span = float(B) * dt
    p0 = a_s.astype(np.float64)
    m0 = v_s.astype(np.float64) * T_span
    p1 = out[B - 1].astype(np.float64)
    v1 = (out[B] - out[B - 1]).astype(np.float64) / dt
    m1 = v1 * T_span
    for k in range(1, B):
        u = float(k) / float(B)
        u2 = u * u
        u3 = u2 * u
        val = (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1
        out[k - 1, :6] = np.clip(val[:6], -1.0, 1.0).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 严格 FP32 同卡训练
# ---------------------------------------------------------------------------
def train_models_for_task(
    task_name: str,
    hdf5_path: str,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    horizon: int = 16,
    obs_horizon: int = 2,
    dt0: float = 0.05,
    dsal_k: float = 6.0,
    omega_ps2: float = 10.0,
    num_modes: int = 8,
) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    demos, env_args = load_robomimic_demos(hdf5_path)
    obs_cond, prev_act, prev_vel, chunks, masks, obs_norm = build_training_windows(
        demos, obs_horizon=obs_horizon, pred_horizon=horizon, dt0=dt0
    )
    N, obs_dim = obs_cond.shape
    act_dim = chunks.shape[-1]

    obs_t = torch.from_numpy(obs_cond).to(device=device, dtype=torch.float32)
    prev_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)
    pvel_t = torch.from_numpy(prev_vel).to(device=device, dtype=torch.float32)
    chunk_t = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(masks).to(device=device, dtype=torch.float32)
    gamma_nodes_t = torch.cat([prev_t.unsqueeze(1), chunk_t], dim=1)  # (N, H+1, 7)

    # 离散网格查询时间（用于 ML-PS2 整块模式对齐，辅以连续随机时间）
    grid_taus = (torch.arange(1, horizon + 1, device=device, dtype=torch.float32) * dt0).unsqueeze(0)

    def _train_one(model: nn.Module, kind: str) -> tuple[nn.Module, dict[str, Any]]:
        t0 = time.time()
        model = model.to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 5_000_000, f"{kind} exceeds 5M param cap: {n_params}"
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        g = torch.Generator(device=device)
        seed_off = {"flow16": 11, "dsal_fixed": 22, "onestep": 33, "ps2_uni": 44, "ml_ps2": 55}[kind]
        g.manual_seed(seed + seed_off)
        last_loss = 0.0

        for ep in range(epochs):
            perm = torch.randperm(N, generator=g, device=device)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                ob, pa, pv, ch, mk = obs_t[idx], prev_t[idx], pvel_t[idx], chunk_t[idx], mask_t[idx]
                gn = gamma_nodes_t[idx]
                B = ob.shape[0]
                opt.zero_grad(set_to_none=True)

                if kind == "flow16":
                    x0 = torch.randn(ch.shape, device=device, dtype=torch.float32, generator=g)
                    tf = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    xt = (1.0 - tf.view(B, 1, 1)) * x0 + tf.view(B, 1, 1) * ch
                    pred_v = model(ob, xt, tf)
                    loss = (((pred_v - (ch - x0)) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)

                elif kind == "dsal_fixed":
                    pert_mask = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pert_mask
                    delta[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    eff_delta = a_s_in - pa
                    Q = 16
                    valid_len = mk.sum(dim=1, keepdim=True).clamp_min(1.0)
                    # 混合 50% 离散网格点 + 50% 任意连续时间点，保证任意时间查询与离散部署双优
                    taus_rand = (0.2 + (valid_len - 0.2) * torch.rand((B, Q), device=device, generator=g)) * dt0
                    use_grid = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    taus = use_grid * grid_taus.expand(B, -1) + (1.0 - use_grid) * taus_rand
                    gamma_tau, _ = eval_piecewise_linear_gamma_and_vel(gn, taus, dt0)
                    decay = torch.exp(-dsal_k * taus).unsqueeze(-1)
                    a_star = gamma_tau.clone()
                    a_star[:, :, :6] = gamma_tau[:, :, :6] + decay * eff_delta[:, :6].unsqueeze(1)
                    pred_a = model.forward_queries(ob, a_s_in, taus)
                    w_q = (taus <= valid_len * dt0 + 1e-5).float()
                    loss = (((pred_a - a_star) ** 2).mean(dim=-1) * w_q).sum() / w_q.sum().clamp_min(1.0)

                elif kind == "onestep":
                    pred_ch = model(ob, pa)
                    loss = (((pred_ch - ch) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)

                elif kind in ("ps2_uni", "ml_ps2"):
                    # 二阶临界阻尼相空间解析目标 a*_PS2(tau) = gamma(s+tau) + exp(-w*tau)*[(1+w*tau)*e0 + tau*edot0]
                    pert_mask = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta_p = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pert_mask
                    delta_p[:, 6] = 0.0
                    delta_v = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 1.5 * pert_mask
                    delta_v[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta_p, -1.0, 1.0)
                    v_s_in = pv + delta_v
                    e0 = a_s_in - pa

                    Q = 16
                    valid_len = mk.sum(dim=1, keepdim=True).clamp_min(1.0)
                    taus_rand = (0.2 + (valid_len - 0.2) * torch.rand((B, Q), device=device, generator=g)) * dt0
                    use_grid = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    taus = use_grid * grid_taus.expand(B, -1) + (1.0 - use_grid) * taus_rand
                    gamma_tau, gamma_dot_0 = eval_piecewise_linear_gamma_and_vel(gn, taus, dt0)
                    edot0 = v_s_in - gamma_dot_0
                    # 二阶临界阻尼精确解析解（严格 C1: a*(0)=a_s, a*'(0)=v_s）
                    wt = omega_ps2 * taus
                    exp_wt = torch.exp(-wt).unsqueeze(-1)
                    a_star = gamma_tau.clone()
                    a_star[:, :, :6] = (
                        gamma_tau[:, :, :6]
                        + exp_wt * ((1.0 + wt).unsqueeze(-1) * e0[:, :6].unsqueeze(1) + taus.unsqueeze(-1) * edot0[:, :6].unsqueeze(1))
                    )
                    w_q = (taus <= valid_len * dt0 + 1e-5).float()  # (B, Q)

                    pred_modes, prior_logits = model.forward_all_modes(ob, a_s_in, v_s_in, taus)  # (B, M, Q, 7)
                    # 每个模态分支的掩码 MSE (B, M)
                    sq_err = ((pred_modes - a_star.unsqueeze(1)) ** 2).mean(dim=-1)  # (B, M, Q)
                    mode_loss = (sq_err * w_q.unsqueeze(1)).sum(dim=-1) / w_q.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, M)

                    if kind == "ps2_uni":
                        loss = mode_loss[:, 0].mean()
                    else:
                        # Relaxed Winner-Takes-All (Best-of-M) 消除多模态欧氏均值坍缩，0.03 弱吸引防死分支
                        best_idx = torch.argmin(mode_loss.detach(), dim=1)  # (B,)
                        best_loss = mode_loss.gather(1, best_idx.unsqueeze(1)).squeeze(1).mean()
                        soft_w = 0.03 if ep < epochs // 2 else 0.005
                        wta_loss = (1.0 - soft_w) * best_loss + soft_w * mode_loss.mean()
                        prior_ce = F.cross_entropy(prior_logits, best_idx)
                        loss = wta_loss + 0.05 * prior_ce
                else:
                    raise ValueError(kind)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            last_loss = ep_loss / max(1, n_b)
        return model.eval(), {"params": int(n_params), "train_sec": round(time.time() - t0, 2), "final_loss": round(last_loss, 6)}

    flow_m, flow_info = _train_one(FlowMatchingChunkHead(obs_dim, act_dim, horizon=horizon), "flow16")
    dsal_m, dsal_info = _train_one(DSALFixedHead(obs_dim, act_dim, horizon=horizon, dt0=dt0, decay_k=dsal_k), "dsal_fixed")
    one_m, one_info = _train_one(OneStepChunkHead(obs_dim, act_dim, horizon=horizon), "onestep")
    ps2_m, ps2_info = _train_one(
        PhaseSpaceModeLockedSemigroupHead(obs_dim, act_dim, num_modes=1, horizon=horizon, dt0=dt0, omega=omega_ps2),
        "ps2_uni",
    )
    ml_m, ml_info = _train_one(
        PhaseSpaceModeLockedSemigroupHead(obs_dim, act_dim, num_modes=num_modes, horizon=horizon, dt0=dt0, omega=omega_ps2),
        "ml_ps2",
    )

    def _bench_lat_ms(fn, n_warm: int = 30, n_runs: int = 200) -> float:
        for _ in range(n_warm):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return round(1000.0 * (time.perf_counter() - t0) / n_runs, 4)

    ob1, pa1, pv1 = obs_t[:1], prev_t[:1], pvel_t[:1]
    lats = {
        "flow16": _bench_lat_ms(lambda: flow_m.sample(ob1, n_steps=16)),
        "dsal_fixed": _bench_lat_ms(lambda: dsal_m.predict_chunk(ob1, pa1)),
        "onestep": _bench_lat_ms(lambda: one_m.predict_chunk(ob1, pa1)),
        "ps2_uni": _bench_lat_ms(lambda: ps2_m.predict_all_chunks(ob1, pa1, pv1)),
        "ml_ps2": _bench_lat_ms(lambda: ml_m.predict_all_chunks(ob1, pa1, pv1)),
    }
    infos = {
        "flow16": {**flow_info, "latency_ms_gpu": lats["flow16"]},
        "dsal_fixed": {**dsal_info, "latency_ms_gpu": lats["dsal_fixed"]},
        "onestep": {**one_info, "latency_ms_gpu": lats["onestep"]},
        "ps2_uni": {**ps2_info, "latency_ms_gpu": lats["ps2_uni"]},
        "ml_ps2": {**ml_info, "latency_ms_gpu": lats["ml_ps2"]},
    }
    print(f"[TRAIN {task_name}] " + " | ".join(f"{k}:{v['final_loss']:.4f}({v['latency_ms_gpu']:.2f}ms)" for k, v in infos.items()), flush=True)

    return {
        "task": task_name,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "obs_dim": int(obs_dim),
        "act_dim": int(act_dim),
        "horizon": int(horizon),
        "obs_horizon": int(obs_horizon),
        "dt0": float(dt0),
        "dsal_k": float(dsal_k),
        "omega_ps2": float(omega_ps2),
        "num_modes": int(num_modes),
        "models_cpu": {
            "flow16": {k: v.detach().cpu() for k, v in flow_m.state_dict().items()},
            "dsal_fixed": {k: v.detach().cpu() for k, v in dsal_m.state_dict().items()},
            "onestep": {k: v.detach().cpu() for k, v in one_m.state_dict().items()},
            "ps2_uni": {k: v.detach().cpu() for k, v in ps2_m.state_dict().items()},
            "ml_ps2": {k: v.detach().cpu() for k, v in ml_m.state_dict().items()},
        },
        "train_info": infos,
    }


# ---------------------------------------------------------------------------
# 多进程 CPU 3D MuJoCo 闭环评测（spawn 隔离 CUDA）
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_eval_worker(bundle: dict[str, Any]) -> None:
    import robosuite

    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    env_args = bundle["env_args"]
    ek = dict(env_args["env_kwargs"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = robosuite.make(env_args["env_name"], **ek)

    obs_dim, act_dim, horizon = bundle["obs_dim"], bundle["act_dim"], bundle["horizon"]
    flow_m = FlowMatchingChunkHead(obs_dim, act_dim, horizon=horizon)
    flow_m.load_state_dict(bundle["models_cpu"]["flow16"])
    flow_m.eval()

    dsal_m = DSALFixedHead(obs_dim, act_dim, horizon=horizon, dt0=bundle["dt0"], decay_k=bundle["dsal_k"])
    dsal_m.load_state_dict(bundle["models_cpu"]["dsal_fixed"])
    dsal_m.eval()

    one_m = OneStepChunkHead(obs_dim, act_dim, horizon=horizon)
    one_m.load_state_dict(bundle["models_cpu"]["onestep"])
    one_m.eval()

    ps2_m = PhaseSpaceModeLockedSemigroupHead(
        obs_dim, act_dim, num_modes=1, horizon=horizon, dt0=bundle["dt0"], omega=bundle["omega_ps2"]
    )
    ps2_m.load_state_dict(bundle["models_cpu"]["ps2_uni"])
    ps2_m.eval()

    ml_m = PhaseSpaceModeLockedSemigroupHead(
        obs_dim, act_dim, num_modes=bundle["num_modes"], horizon=horizon, dt0=bundle["dt0"], omega=bundle["omega_ps2"]
    )
    ml_m.load_state_dict(bundle["models_cpu"]["ml_ps2"])
    ml_m.eval()

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "env": env,
            "obs_norm": Normalizer.from_dict(bundle["obs_norm"]),
            "models": {"flow16": flow_m, "dsal_fixed": dsal_m, "onestep": one_m, "ps2_uni": ps2_m, "ml_ps2": ml_m},
            "horizon": horizon,
            "obs_horizon": bundle["obs_horizon"],
            "dt0": bundle["dt0"],
            "omega_ps2": bundle["omega_ps2"],
        }
    )


def _eval_one_episode(job: dict[str, Any]) -> dict[str, Any]:
    env = _WORKER_STATE["env"]
    obs_norm: Normalizer = _WORKER_STATE["obs_norm"]
    models = _WORKER_STATE["models"]
    obs_horizon: int = _WORKER_STATE["obs_horizon"]
    dt: float = _WORKER_STATE["dt0"]

    arm = job["arm"]
    delay_steps = int(job["delay_steps"])
    replan_stride = int(job["replan_stride"])
    max_steps = int(job["max_steps"])
    ep_seed = int(job["ep_seed"])

    np.random.seed(ep_seed)
    env.reset()
    obs_raw = extract_env_obs(env._get_observations(force_update=True))
    t0_obs_check = obs_raw.copy() if job.get("return_t0_obs", False) else None

    obs_hist = [obs_norm.encode(obs_raw) for _ in range(obs_horizon)]
    obs_cond_ring: list[np.ndarray] = [np.concatenate(obs_hist, axis=0)]
    # 公平初态：夹爪默认张开 -1.0（与 RoboMimic 官方演示 t=0 一致，消除零夹爪分布外偏差）
    a_init = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    act_ring: list[np.ndarray] = [a_init.copy()]
    vel_ring: list[np.ndarray] = [np.zeros(7, dtype=np.float32)]

    gen = torch.Generator()
    gen.manual_seed(ep_seed + 999)
    rng_np = np.random.default_rng(ep_seed + 777)

    cur_chunk: np.ndarray | None = None
    chunk_ptr = 0

    def _query_chunk(
        obs_delayed: np.ndarray,
        a_at_obs: np.ndarray,
        v_at_obs: np.ndarray,
        a_now: np.ndarray,
        v_now: np.ndarray,
        old_rem: np.ndarray | None,
        is_switch: bool,
    ) -> np.ndarray:
        ob_t = torch.from_numpy(obs_delayed).unsqueeze(0)
        as_obs_t = torch.from_numpy(a_at_obs).unsqueeze(0)
        vs_obs_t = torch.from_numpy(v_at_obs).unsqueeze(0)
        as_now_t = torch.from_numpy(a_now).unsqueeze(0)
        vs_now_t = torch.from_numpy(v_now).unsqueeze(0)

        if arm in ("oracle_flow16_0lat", "flow16_async", "flow16_async_hermite"):
            ch = models["flow16"].sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            if arm == "flow16_async_hermite" and is_switch:
                ch = apply_cubic_hermite_bridge(ch, a_s=a_now, v_s=v_now, dt=dt, bridge_steps=4)
            return ch

        elif arm == "dsal_fixed":
            # 公平对齐：输入与 obs_delayed 同步的 a_at_obs，然后跳过已流逝的 delay_steps 步
            ch = models["dsal_fixed"].predict_chunk(ob_t, as_obs_t)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            return ch

        elif arm == "veto1_hermite_1step":
            ch = models["onestep"].predict_chunk(ob_t, as_obs_t)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            if is_switch:
                ch = apply_cubic_hermite_bridge(ch, a_s=a_now, v_s=v_now, dt=dt, bridge_steps=4)
            return ch

        elif arm == "ablation_ps2_unimodal":
            modes, _ = models["ps2_uni"].predict_all_chunks(ob_t, as_obs_t, vs_obs_t)
            ch = modes[0, 0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            return ch

        elif arm == "ours_ml_ps2":
            # 1) 单次 O(1) 并行前向产出全部 M 条连续相空间动力学分支与先验分布
            # 注意：训练时 obs 与 (a_at_obs, v_at_obs) 同步；推理在 delay_steps 切换时
            # 直接在候选分支中用 O(1) 相空间前缀续接能量锁定模态，并从当前 (a_now, v_now) 施加精确 C1 二阶临界阻尼解析修正！
            modes_t, logits_t = models["ml_ps2"].predict_all_chunks(ob_t, as_obs_t, vs_obs_t)
            modes = modes_t[0].numpy()  # (M, H, 7)
            logits = logits_t[0].numpy()  # (M,)
            log_probs = logits - np.log(np.sum(np.exp(logits - np.max(logits)))) - np.max(logits)
            probs = np.exp(log_probs)

            if delay_steps > 0 and is_switch:
                cand = modes[:, delay_steps:, :]  # (M, H-d, 7)
            else:
                cand = modes

            if not is_switch:
                # 初始步：选最大概率合法模态（确定性评估保 G6 种子一致，同时零均值坍缩）
                m_star = int(np.argmax(probs))
            else:
                # O(1) 相空间前缀能量模态锁定：
                # 综合先验负对数似然 + 与在途状态 (a_now, v_now) 及旧块重叠未来段的相空间距离
                e_pos = np.sum((cand[:, 0, :6] - a_now[:6]) ** 2, axis=-1)
                cand_v0 = (cand[:, 1, :6] - cand[:, 0, :6]) / dt if cand.shape[1] >= 2 else np.zeros((cand.shape[0], 6))
                e_vel = np.sum(((cand_v0 - v_now[:6]) * dt) ** 2, axis=-1)
                e_ov = np.zeros(cand.shape[0], dtype=np.float64)
                if old_rem is not None and len(old_rem) > 0:
                    L = min(4, len(old_rem), cand.shape[1])
                    e_ov = np.mean(np.sum((cand[:, :L, :6] - old_rem[None, :L, :6]) ** 2, axis=-1), axis=-1)
                # 只在合法先验模态内（或在总能量权衡下）锁定，防止选到死分支
                energy = -log_probs + 6.0 * (e_pos + 0.5 * e_vel + 1.5 * e_ov)
                m_star = int(np.argmin(energy))

            ch = cand[m_star].copy()
            # 精确闭式二阶临界阻尼相空间解析 C1 续接（严格满足 a(0)=a_now, a'(0)=v_now，零额外前向！）
            if is_switch and len(ch) >= 2:
                w = float(_WORKER_STATE["omega_ps2"])
                # 将新锁定分支视作目标曲线 gamma(tau)，从实际在途 (a_now, v_now) 施加解析二阶临界阻尼收敛
                e0 = (a_now[:6] - ch[0, :6]).astype(np.float64)
                g_dot0 = ((ch[1, :6] - ch[0, :6]) / dt).astype(np.float64)
                edot0 = (v_now[:6].astype(np.float64) - g_dot0)
                k_arr = np.arange(1, len(ch) + 1, dtype=np.float64) * dt  # (L,)
                wt = w * k_arr
                decay = np.exp(-wt)[:, None]
                corr = decay * ((1.0 + wt)[:, None] * e0[None, :] + k_arr[:, None] * edot0[None, :])
                ch[:, :6] = np.clip(ch[:, :6].astype(np.float64) + corr, -1.0, 1.0).astype(np.float32)
            return ch

        else:
            raise ValueError(f"Unknown arm: {arm}")

    cur_chunk = _query_chunk(obs_cond_ring[-1], act_ring[-1], vel_ring[-1], act_ring[-1], vel_ring[-1], None, is_switch=False)
    chunk_ptr = 0
    steps_since_replan = 0

    executed_actions: list[np.ndarray] = []
    boundary_flags: list[bool] = []
    torque_rates: list[float] = []
    prev_tau: np.ndarray | None = None
    success = False
    TAU_RATE_LIMIT = 350.0
    n_tau_viol = 0

    for step in range(max_steps):
        switched = False
        if step > 0 and (steps_since_replan >= replan_stride or chunk_ptr >= len(cur_chunk)):
            obs_idx = max(0, len(obs_cond_ring) - 1 - delay_steps)
            act_idx = max(0, len(act_ring) - 1 - delay_steps)
            old_rem = cur_chunk[chunk_ptr:] if chunk_ptr < len(cur_chunk) else None
            cur_chunk = _query_chunk(
                obs_delayed=obs_cond_ring[obs_idx],
                a_at_obs=act_ring[act_idx],
                v_at_obs=vel_ring[act_idx],
                a_now=act_ring[-1],
                v_now=vel_ring[-1],
                old_rem=old_rem,
                is_switch=True,
            )
            chunk_ptr = 0
            steps_since_replan = 0
            switched = True

        exec_a = np.clip(cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].astype(np.float32), -1.0, 1.0)
        chunk_ptr += 1
        steps_since_replan += 1

        obs_dict, reward, done, info = env.step(exec_a)
        tau = np.asarray(env.sim.data.qfrc_actuator[:7], dtype=np.float64).copy()
        if prev_tau is not None:
            tr = float(np.linalg.norm((tau - prev_tau) / dt))
            torque_rates.append(tr)
            if tr > TAU_RATE_LIMIT:
                n_tau_viol += 1
        prev_tau = tau

        v_now = (exec_a - act_ring[-1]) / dt if step > 0 else np.zeros(7, dtype=np.float32)
        executed_actions.append(exec_a.copy())
        boundary_flags.append(switched)
        act_ring.append(exec_a.copy())
        vel_ring.append(v_now.copy())

        obs_next = extract_env_obs(obs_dict)
        obs_hist = obs_hist[1:] + [obs_norm.encode(obs_next)]
        obs_cond_ring.append(np.concatenate(obs_hist, axis=0))

        if env._check_success():
            success = True
            break

    acts_arr = np.stack(executed_actions, axis=0) if executed_actions else np.zeros((1, 7), dtype=np.float32)
    if len(acts_arr) >= 4:
        acc = np.diff(acts_arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        mean_jerk = float(np.mean(jerk))
        b_idx = [i - 2 for i, fl in enumerate(boundary_flags) if fl and 2 <= i < len(acts_arr) - 1]
        b_jerks = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        boundary_jerk_p95 = float(np.percentile(b_jerks, 95)) if b_jerks else mean_jerk
        dv_b = [
            float(np.linalg.norm((acts_arr[i, :6] - 2.0 * acts_arr[i - 1, :6] + acts_arr[i - 2, :6]) / dt))
            for i, fl in enumerate(boundary_flags)
            if fl and i >= 2
        ]
        boundary_dv_p95 = float(np.percentile(dv_b, 95)) if dv_b else 0.0
    else:
        mean_jerk = boundary_jerk_p95 = boundary_dv_p95 = 0.0

    tau_p99 = float(np.percentile(torque_rates, 99)) if torque_rates else 0.0
    tau_viol_rate = float(n_tau_viol / max(1, len(torque_rates)))

    res = {
        "ep_key": job["ep_key"],
        "task": job["task"],
        "train_seed": job["train_seed"],
        "init_state_idx": job["init_state_idx"],
        "arm": arm,
        "delay_steps": delay_steps,
        "success": bool(success),
        "steps": int(len(executed_actions)),
        "mean_jerk": round(mean_jerk, 2),
        "boundary_jerk_p95": round(boundary_jerk_p95, 2),
        "boundary_dv_p95": round(boundary_dv_p95, 4),
        "tau_rate_p99": round(tau_p99, 2),
        "tau_viol_rate": round(tau_viol_rate, 5),
    }
    if t0_obs_check is not None:
        res["t0_obs"] = t0_obs_check.tolist()
    return res


def run_duel(args: argparse.Namespace) -> int:
    t_start = time.time()
    fp_info = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_files = {
        "square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"),
        "can_ph": str(Path(args.data_dir) / "can_ph_low_dim_v141.hdf5"),
    }
    selected_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    probe_seeds = [int(args.probe_seed)]
    delays = [int(x) for x in args.delays.split(",") if x.strip()]

    all_arms = [
        "oracle_flow16_0lat",
        "flow16_async",
        "flow16_async_hermite",
        "dsal_fixed",
        "veto1_hermite_1step",
        "ablation_ps2_unimodal",
        "ours_ml_ps2",
    ]
    arm_configs = {
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in all_arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)
    print("ARM_PARITY_OK:", parity_receipt["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(selected_tasks, probe_seeds, episodes_per_task_seed=int(args.n_eval))
    results_by_delay: dict[str, dict[str, list[dict[str, Any]]]] = {}
    train_meta: dict[str, Any] = {}
    t0_obs_by_regime: dict[str, np.ndarray] = {}

    for task in selected_tasks:
        bundle = train_models_for_task(
            task_name=task,
            hdf5_path=task_files[task],
            device=device,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            seed=int(args.probe_seed),
            horizon=16,
            obs_horizon=2,
            dt0=0.05,
            dsal_k=6.0,
            omega_ps2=10.0,
            num_modes=8,
        )
        train_meta[task] = bundle["train_info"]
        task_specs = [sp for sp in specs if sp["task"] == task]

        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_eval_worker,
            initargs=(bundle,),
        ) as ex:
            for d in delays:
                d_key = f"d{d}_{d*50}ms"
                results_by_delay.setdefault(d_key, {a: [] for a in all_arms})
                for arm in all_arms:
                    eff_d = 0 if arm == "oracle_flow16_0lat" else d
                    jobs = [
                        {
                            **sp,
                            "arm": arm,
                            "delay_steps": eff_d,
                            "replan_stride": int(args.replan_stride),
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (sp["trial_idx"] == 0 and task == selected_tasks[0]),
                        }
                        for sp in task_specs
                    ]
                    eps = list(ex.map(_eval_one_episode, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs_by_regime[f"{d_key}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    results_by_delay[d_key][arm].extend(eps)

        print(f"[DUEL EVAL DONE {task}] elapsed={time.time()-t_start:.1f}s", flush=True)

    t0_receipt = th.assert_zero_t0_leakage(t0_obs_by_regime, atol=1e-6, window_name="t=0_robomimic_duel")
    print("ZERO_T0_LEAKAGE_OK:", t0_receipt["max_abs_diff"], flush=True)

    summary_by_delay: dict[str, Any] = {}
    cold_water_by_delay: dict[str, Any] = {}
    for d_key, arm_map in results_by_delay.items():
        arm_stats: dict[str, Any] = {}
        for arm, eps in arm_map.items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            per_task = {}
            for t in selected_tasks:
                te = [e for e in eps if e["task"] == t]
                per_task[t] = round(100.0 * sum(1 for e in te if e["success"]) / max(1, len(te)), 2)
            arm_stats[arm] = {
                "n": n,
                "sr": round(sr, 4),
                "sr_pct": round(100.0 * sr, 2),
                "per_task_sr_pct": per_task,
                "mean_jerk": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "boundary_dv_p95": round(float(np.mean([e["boundary_dv_p95"] for e in eps])), 4),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
                "tau_viol_rate": round(float(np.mean([e["tau_viol_rate"] for e in eps])), 5),
                "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
            }
        # 严格冷水评估：对比全部 1-step 钢人基线 + 消融
        cw_1step = th.evaluate_arms_and_cold_water(
            arm_episodes={k: arm_map[k] for k in ("dsal_fixed", "veto1_hermite_1step", "ablation_ps2_unimodal", "ours_ml_ps2")},
            ours_key="ours_ml_ps2",
            init_or_vanilla_keys=["dsal_fixed"],
            tuned_baseline_keys=["ablation_ps2_unimodal"],
            veto1_keys=["veto1_hermite_1step"],
            cluster_key="task",
        )
        # 全量对比（含多步 Flow16 钢人）
        cw_all = th.evaluate_arms_and_cold_water(
            arm_episodes=arm_map,
            ours_key="ours_ml_ps2",
            init_or_vanilla_keys=["dsal_fixed"],
            tuned_baseline_keys=["flow16_async", "flow16_async_hermite", "ablation_ps2_unimodal"],
            veto1_keys=["veto1_hermite_1step"],
            cluster_key="task",
        )
        summary_by_delay[d_key] = {"arms": arm_stats}
        cold_water_by_delay[d_key] = {"vs_1step_steelmen": cw_1step, "vs_all_arms": cw_all}

        print(f"\n=== STAGE-0B DUEL {d_key} (vs 1-step delta={cw_1step['delta_net_pp']:+.2f}pp) ===", flush=True)
        for a, st in arm_stats.items():
            print(
                f"  {a:22s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | "
                f"bJerk95={st['boundary_jerk_p95']:8.1f} | b_dv95={st['boundary_dv_p95']:6.3f} | "
                f"tauP99={st['tau_rate_p99']:7.1f} | tauV={st['tau_viol_rate']*100:5.2f}%",
                flush=True,
            )

    payload = {
        "schema_version": "4.2",
        "experiment": "nv8_01_stage0b_mlps2_duel",
        "fp32_info": fp_info,
        "parity_receipt": parity_receipt,
        "t0_leakage_receipt": t0_receipt,
        "tasks": selected_tasks,
        "delays_steps": delays,
        "replan_stride": int(args.replan_stride),
        "n_eval_per_task": int(args.n_eval),
        "epochs": int(args.epochs),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "train_meta": train_meta,
        "summary_by_delay": summary_by_delay,
        "cold_water_by_delay": cold_water_by_delay,
        "episodes_by_delay": results_by_delay,
    }
    out_json = out_dir / "stage0b_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nSTAGE0B_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-01 Stage-0b ML-PS2 vs Steelmen Duel")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--delays", default="0,1,2")
    ap.add_argument("--replan-stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_duel(args)


if __name__ == "__main__":
    sys.exit(main())
