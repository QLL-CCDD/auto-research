#!/usr/bin/env python3
"""
NV8-04 Stage-0a+0b Fast Public 3D Duel: ES-DSAL (Bootstrap-Free Sobolev Energy-Score DSAL)
===========================================================================================
核心科学假设（基于 NV8-01 & NV8-02 在公开 3D RoboMimic Square-PH + Can-PH 上的 100% 同卡实测缺口）：
  - 16-step Flow + Hermite = 80.0% (Sq 64% / Can 96%, bJerk95=782, 5.8ms)
  - 最强满配 1-step JVP 钢人 (MeanFlow+a_s / ICLR'26 Oral MVP+DM1+a_s) = 68-70% (Sq 46-52%, bJerk95=1697-2500, 0.45ms)
  - 满配 DSAL (2612.14443) = 58.0% (Sq 36% / Can 80%, bJerk95=4959, 0.47ms)

单核心数学机制（Zero-JVP, Zero-Bootstrapping, Zero-Teacher, Zero-GAN, O(1) 任意物理时刻查询）：
  - 用严格恰当的轨迹能量评分规则（Strictly Proper Sobolev Energy Score, p=1）替代 DSAL 的确定性 MSE：
      L_ES = (1/K) * sum_i ||Y_i - a*||_H - (beta / (2*K*(K-1))) * sum_{i!=j} ||Y_i - Y_j||_H
    其中 Y_i = S_theta(c, a_s, tau; xi_i) 由单个低维共享潜码 xi_i ~ N(0, I_32) 一步并行生成整条连续物理轨迹，
    a*(tau) = gamma(tau) + exp(-k*tau)*(a_s - gamma(0)) 为 DSAL 闭式解析收缩目标，
    ||u||_H = sqrt(||u||_2^2 + lambda_vel * ||du/dtau||_2^2 + eps) 为一阶 Sobolev 动力学范数（天然压制高频抖动）。
  - 严格同卡 (RTX 5090 FP32 allow_tf32=False)、同 <2M 参数、同 CRN 50 局/任务，正面硬刚：
    1. dsal_fixed              : DSAL (2612.14443) 确定性 MSE 满配
    2. steelman_as_meanflow    : MeanFlow + a_s + Hermite (NV8-02 最强 1-step 钢人)
    3. ablation_es_l2_only     : 纯净消融（ES-DSAL 仅位置 L2 能量评分，去掉 Sobolev 导数项 lambda_vel=0）
    4. ours_es_dsal_raw        : 完整 ES-DSAL（Sobolev 能量评分，无任何事后 Hermite 后处理！）
    5. ours_es_dsal_hermite    : 完整 ES-DSAL + 10行 Hermite（与钢人严格同条件齐平对比！）
    6. oracle_flow16_hermite   : 16-step Flow + 10行 Hermite 天花板参考
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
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
    demos = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        for dk in sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1])):
            g = f["data"][dk]
            obs = np.concatenate([np.asarray(g["obs"][k][:], dtype=np.float32) for k in LOW_DIM_KEYS_HDF5], axis=-1)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            demos.append({"obs": obs, "actions": acts})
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


def build_training_windows(demos: list[dict[str, np.ndarray]], obs_horizon: int = 2, pred_horizon: int = 16):
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))
    obs_c, prev_a, ch_l, mk_l = [], [], [], []
    for d in demos:
        obs = obs_norm.encode(d["obs"])
        acts = d["actions"]
        T, ad = acts.shape
        for t in range(T):
            obs_c.append(np.concatenate([obs[max(0, t - obs_horizon + 1 + i)] for i in range(obs_horizon)], axis=0))
            prev_a.append(acts[max(0, t - 1)].copy())
            ch = np.zeros((pred_horizon, ad), dtype=np.float32)
            mk = np.zeros((pred_horizon,), dtype=np.float32)
            for h in range(pred_horizon):
                idx = t + h
                if idx < T:
                    ch[h], mk[h] = acts[idx], 1.0
                else:
                    ch[h], mk[h] = acts[T - 1], 0.0
            ch_l.append(ch)
            mk_l.append(mk)
    return np.stack(obs_c), np.stack(prev_a), np.stack(ch_l), np.stack(mk_l), obs_norm


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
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
        return x + self.fc2(self.ln2(F.silu(self.fc1(self.ln1(x)))))


class FlowMatchingChunkHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon, self.act_dim = horizon, act_dim
        self.time_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + horizon * act_dim + 64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t_flow: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        h = F.silu(self.in_proj(torch.cat([obs_cond, x_t.reshape(B, -1), self.time_emb(t_flow)], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, n_steps: int = 16, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        x = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / float(n_steps)
        for i in range(n_steps):
            x = x + dt * self.forward(obs_cond, x, torch.full((B,), float(i) * dt, device=obs_cond.device, dtype=torch.float32))
        return torch.clamp(x, -1.0, 1.0)


class MeanFlowAsCondHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon, self.act_dim = horizon, act_dim
        self.t_emb = SinusoidalTimeEmb(64)
        self.dt_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + act_dim + horizon * act_dim + 128, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, a_s: torch.Tensor, z_t: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        h = F.silu(self.in_proj(torch.cat([obs_cond, a_s, z_t.reshape(B, -1), self.t_emb(t), self.dt_emb(t - r)], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample_1step(self, obs_cond: torch.Tensor, a_s: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        eps = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        u = self.forward(obs_cond, a_s, eps, torch.zeros((B,), device=obs_cond.device), torch.ones((B,), device=obs_cond.device))
        return torch.clamp(eps - u, -1.0, 1.0)


class DSALFixedHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3, dt0: float = 0.05, decay_k: float = 6.0):
        super().__init__()
        self.act_dim, self.horizon, self.dt0, self.delta_T, self.decay_k = act_dim, horizon, float(dt0), float(horizon * dt0), float(decay_k)
        self.tau_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Linear(obs_dim + act_dim, hidden)
        self.tau_proj = nn.Linear(64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, act_dim)

    def forward_queries(self, obs_cond: torch.Tensor, a_s: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        B, Q = tau.shape
        h = F.silu(self.cond_proj(torch.cat([obs_cond, a_s], dim=-1))).unsqueeze(1) + F.silu(
            self.tau_proj(self.tau_emb(tau.reshape(-1) / self.delta_T).reshape(B, Q, -1))
        )
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(self.out_norm(h))
        pos6 = a_s[:, :6].unsqueeze(1) + (tau / self.delta_T).unsqueeze(-1) * raw[:, :, :6]
        return torch.cat([pos6, torch.tanh(raw[:, :, 6:7])], dim=-1)

    @torch.no_grad()
    def predict_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor) -> torch.Tensor:
        taus = (torch.arange(1, self.horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0).unsqueeze(0).expand(obs_cond.shape[0], -1)
        return torch.clamp(self.forward_queries(obs_cond, a_s, taus), -1.0, 1.0)


class EnergyScoreDSALHead(nn.Module):
    """
    ES-DSAL (Bootstrap-Free Sobolev Energy-Score Continuous Dynamical Action Head, ~1.7M params):
      - 单个低维共享潜码 xi ~ N(0, I_zdim) 锁定整条连续物理时间轨线身份，彻底杜绝 112 维时间白噪声泄漏；
      - 保留 DSAL 解析边界形式 S_theta(c, a_s, tau; xi) = a_s + (tau / delta_T) * R_theta(c, a_s, tau, xi)，
        天然满足 S(0) = a_s 并支持任意物理时刻 tau 的 O(1) 并行批查询；
      - 用严格恰当的轨迹 Sobolev 能量评分（Strictly Proper Energy Score）训练：0 JVP、0 自举、0 教师、0 GAN！
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        horizon: int = 16,
        z_dim: int = 32,
        hidden: int = 512,
        depth: int = 3,
        dt0: float = 0.05,
        decay_k: float = 6.0,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.horizon = horizon
        self.z_dim = int(z_dim)
        self.dt0 = float(dt0)
        self.delta_T = float(horizon * dt0)
        self.decay_k = float(decay_k)
        self.tau_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Linear(obs_dim + act_dim + z_dim, hidden)
        self.tau_proj = nn.Linear(64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, act_dim)

    def forward_queries(self, obs_cond: torch.Tensor, a_s: torch.Tensor, z: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """
        obs_cond: (N, obs_dim), a_s: (N, 7), z: (N, z_dim), tau: (N, Q).
        Returns: (N, Q, 7).
        """
        N, Q = tau.shape
        c_h = F.silu(self.cond_proj(torch.cat([obs_cond, a_s, z], dim=-1)))
        t_h = F.silu(self.tau_proj(self.tau_emb(tau.reshape(-1) / self.delta_T).reshape(N, Q, -1)))
        h = c_h.unsqueeze(1) + t_h
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(self.out_norm(h))
        scale = (tau / self.delta_T).unsqueeze(-1)
        pos6 = a_s[:, :6].unsqueeze(1) + scale * raw[:, :, :6]
        grip = torch.tanh(raw[:, :, 6:7])
        return torch.cat([pos6, grip], dim=-1)

    @torch.no_grad()
    def sample_1step(self, obs_cond: torch.Tensor, a_s: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        z = torch.randn((B, self.z_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        taus = (torch.arange(1, self.horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0).unsqueeze(0).expand(B, -1)
        return torch.clamp(self.forward_queries(obs_cond, a_s, z, taus), -1.0, 1.0)


def sobolev_energy_score_loss(
    y_samples: torch.Tensor,
    y_target: torch.Tensor,
    mask: torch.Tensor,
    lambda_vel: float = 0.25,
    beta: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    严格恰当的轨迹 Sobolev 能量评分（Strictly Proper Energy Score, Gneiting & Raftery 2007）：
      y_samples: (B, K, Q, D), y_target: (B, Q, D), mask: (B, Q).
      Sobolev 轨迹距离 ||u - v||_H = sqrt( sum_q m_q ||u_q - v_q||^2 + lambda_vel * sum_q m'_q ||du_q - dv_q||^2 + eps )
      L_ES = (1/K) sum_i ||Y_i - Y*||_H - (beta / (2*K*(K-1))) sum_{i!=j} ||Y_i - Y_j||_H
    当 beta=1 时，唯一全局极小解满足生成分布 P(Y|c,a_s) == 真实多模态分布 P(Y*|c,a_s)，零均值坍缩！
    """
    B, K, Q, D = y_samples.shape
    w = mask.unsqueeze(1).unsqueeze(-1)  # (B, 1, Q, 1)
    # 1) 贴合项: ||Y_i - Y*||_H
    diff_tgt = (y_samples - y_target.unsqueeze(1)) * w  # (B, K, Q, D)
    l2_tgt = (diff_tgt ** 2).sum(dim=(-2, -1))  # (B, K)
    if lambda_vel > 0.0 and Q >= 2:
        w_v = (mask[:, 1:] * mask[:, :-1]).unsqueeze(1).unsqueeze(-1)  # (B, 1, Q-1, 1)
        d_samp = (y_samples[:, :, 1:, :6] - y_samples[:, :, :-1, :6]) * w_v
        d_tgt = (y_target[:, 1:, :6] - y_target[:, :-1, :6]).unsqueeze(1) * w_v
        vel_tgt = ((d_samp - d_tgt) ** 2).sum(dim=(-2, -1))
        dist_tgt = torch.sqrt(l2_tgt + lambda_vel * vel_tgt + eps)
    else:
        dist_tgt = torch.sqrt(l2_tgt + eps)
    term_fit = dist_tgt.mean(dim=1)  # (B,)

    # 2) 解析排斥项: ||Y_i - Y_j||_H (i != j)
    # 展开成 (B, K, K, Q, D)
    diff_pair = (y_samples.unsqueeze(2) - y_samples.unsqueeze(1)) * w.unsqueeze(2)
    l2_pair = (diff_pair ** 2).sum(dim=(-2, -1))  # (B, K, K)
    if lambda_vel > 0.0 and Q >= 2:
        w_v = (mask[:, 1:] * mask[:, :-1]).unsqueeze(1).unsqueeze(2).unsqueeze(-1)
        d_s = y_samples[:, :, 1:, :6] - y_samples[:, :, :-1, :6]
        vel_pair = (((d_s.unsqueeze(2) - d_s.unsqueeze(1)) * w_v) ** 2).sum(dim=(-2, -1))
        dist_pair = torch.sqrt(l2_pair + lambda_vel * vel_pair + eps)
    else:
        dist_pair = torch.sqrt(l2_pair + eps)

    # 屏蔽对角线 i == j
    eye = torch.eye(K, device=y_samples.device, dtype=torch.bool).unsqueeze(0)
    dist_pair = dist_pair.masked_fill(eye, 0.0)
    term_div = dist_pair.sum(dim=(1, 2)) / float(K * (K - 1))  # (B,)

    return (term_fit - 0.5 * beta * term_div).mean()


def eval_piecewise_linear_gamma(chunk_with_a0: torch.Tensor, tau: torch.Tensor, dt0: float) -> torch.Tensor:
    B, Hp1, D = chunk_with_a0.shape
    H = Hp1 - 1
    u = torch.clamp(tau / dt0, 0.0, float(H) - 1e-6)
    i0 = torch.floor(u).long()
    i1 = torch.clamp(i0 + 1, max=H)
    fr = (u - i0.float()).unsqueeze(-1)
    g0 = torch.gather(chunk_with_a0, 1, i0.unsqueeze(-1).expand(B, tau.shape[1], D))
    g1 = torch.gather(chunk_with_a0, 1, i1.unsqueeze(-1).expand(B, tau.shape[1], D))
    return (1.0 - fr) * g0 + fr * g1


def apply_cubic_hermite_bridge(new_chunk: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, dt: float = 0.05, bridge_steps: int = 4) -> np.ndarray:
    out = new_chunk.copy()
    B = min(int(bridge_steps), len(out) - 2)
    if B < 2:
        return out
    T_span = float(B) * dt
    p0, m0 = a_s.astype(np.float64), v_s.astype(np.float64) * T_span
    p1, m1 = out[B - 1].astype(np.float64), ((out[B] - out[B - 1]).astype(np.float64) / dt) * T_span
    for k in range(1, B):
        u = float(k) / float(B)
        u2, u3 = u * u, u * u * u
        val = (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1
        out[k - 1, :6] = np.clip(val[:6], -1.0, 1.0).astype(np.float32)
    return out


def train_models_for_task(task_name: str, hdf5_path: str, device: torch.device, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    demos, env_args = load_robomimic_demos(hdf5_path)
    obs_cond, prev_act, chunks, masks, obs_norm = build_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = obs_cond.shape
    act_dim = chunks.shape[-1]
    horizon = 16
    dt0 = 0.05

    obs_t = torch.from_numpy(obs_cond).to(device=device, dtype=torch.float32)
    prev_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)
    chunk_t = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(masks).to(device=device, dtype=torch.float32)
    gamma_nodes_t = torch.cat([prev_t.unsqueeze(1), chunk_t], dim=1)
    grid_taus = (torch.arange(1, horizon + 1, device=device, dtype=torch.float32) * dt0).unsqueeze(0)

    def _fit(model: nn.Module, kind: str) -> tuple[nn.Module, dict[str, Any]]:
        t0 = time.time()
        model = model.to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 5_000_000
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        g = torch.Generator(device=device)
        seed_map = {"flow16": 11, "dsal_fixed": 22, "mf_as": 33, "es_l2": 44, "es_sob": 55}
        g.manual_seed(seed + seed_map[kind])
        last = 0.0

        for _ in range(epochs):
            perm = torch.randperm(N, generator=g, device=device)
            s_loss, nb = 0.0, 0
            for st in range(0, N, batch_size):
                idx = perm[st : st + batch_size]
                ob, pa, ch, mk = obs_t[idx], prev_t[idx], chunk_t[idx], mask_t[idx]
                B = ob.shape[0]
                opt.zero_grad(set_to_none=True)

                if kind == "flow16":
                    x0 = torch.randn(ch.shape, device=device, dtype=torch.float32, generator=g)
                    tf = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    xt = (1.0 - tf.view(B, 1, 1)) * x0 + tf.view(B, 1, 1) * ch
                    loss = (((model(ob, xt, tf) - (ch - x0)) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)

                elif kind == "dsal_fixed":
                    gn = gamma_nodes_t[idx]
                    pm = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pm
                    delta[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    vl = mk.sum(dim=1, keepdim=True).clamp_min(1.0)
                    t_r = (0.2 + (vl - 0.2) * torch.rand((B, 16), device=device, generator=g)) * dt0
                    ug = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    taus = ug * grid_taus.expand(B, -1) + (1.0 - ug) * t_r
                    gt = eval_piecewise_linear_gamma(gn, taus, dt0)
                    a_star = gt.clone()
                    a_star[:, :, :6] = gt[:, :, :6] + torch.exp(-6.0 * taus).unsqueeze(-1) * (a_s_in - pa)[:, :6].unsqueeze(1)
                    wq = (taus <= vl * dt0 + 1e-5).float()
                    loss = (((model.forward_queries(ob, a_s_in, taus) - a_star) ** 2).mean(dim=-1) * wq).sum() / wq.sum().clamp_min(1.0)

                elif kind == "mf_as":
                    eps = torch.randn(ch.shape, device=device, dtype=torch.float32, generator=g)
                    t1 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    t2 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    t_hi, r_lo = torch.maximum(t1, t2), torch.minimum(t1, t2)
                    r_in = torch.where(torch.rand((B,), device=device, generator=g) < 0.5, t_hi, r_lo)
                    t_in = t_hi
                    z_t = (1.0 - t_in.view(B, 1, 1)) * ch + t_in.view(B, 1, 1) * eps
                    v_t = eps - ch
                    u_pred = model(ob, pa, z_t, r_in, t_in)
                    with torch.no_grad():
                        _, dudt = torch.func.jvp(
                            lambda za, ra, ta: model(ob, pa, za, ra, ta),
                            (z_t.detach(), r_in.detach(), t_in.detach()),
                            (v_t.detach(), torch.zeros_like(r_in), torch.ones_like(t_in)),
                        )
                    u_tgt = (v_t - (t_in - r_in).view(B, 1, 1) * dudt).detach()
                    sample_err = (((u_pred - u_tgt) ** 2).mean(dim=-1) * mk).sum(dim=-1) / mk.sum(dim=-1).clamp_min(1.0)
                    loss = ((1.0 / (sample_err.detach() + 1e-2).pow(0.5)) * sample_err).mean()

                elif kind in ("es_l2", "es_sob"):
                    # ES-DSAL: 无 JVP 无自举！单次并行生成 K=4 条连续动力学轨迹，计算严格恰当 Sobolev 能量评分
                    K = 4
                    gn = gamma_nodes_t[idx]
                    pm = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pm
                    delta[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    eff_delta = a_s_in - pa
                    vl = mk.sum(dim=1, keepdim=True).clamp_min(1.0)
                    # 50% 有序随机连续时间网格 (确保 Sobolev 导数有序可微!) + 50% 标准物理网格
                    u_sorted, _ = torch.sort(torch.rand((B, 16), device=device, generator=g), dim=1)
                    t_r = (0.2 + (vl - 0.2) * u_sorted) * dt0
                    ug = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    taus = ug * grid_taus.expand(B, -1) + (1.0 - ug) * t_r
                    gt = eval_piecewise_linear_gamma(gn, taus, dt0)
                    a_star = gt.clone()
                    a_star[:, :, :6] = gt[:, :, :6] + torch.exp(-6.0 * taus).unsqueeze(-1) * eff_delta[:, :6].unsqueeze(1)
                    wq = (taus <= vl * dt0 + 1e-5).float()

                    # 并行展开 K 个独立潜码样本 (B*K, ...)
                    ob_k = ob.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    as_k = a_s_in.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    tau_k = taus.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, model.z_dim), device=device, dtype=torch.float32, generator=g)
                    y_k = model.forward_queries(ob_k, as_k, z_k, tau_k).reshape(B, K, 16, act_dim)

                    l_vel = 0.25 if kind == "es_sob" else 0.0
                    loss = sobolev_energy_score_loss(y_k, a_star, wq, lambda_vel=l_vel, beta=1.0)
                else:
                    raise ValueError(kind)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                s_loss += float(loss.item())
                nb += 1
            sched.step()
            last = s_loss / max(1, nb)
        return model.eval(), {"params": int(n_params), "train_sec": round(time.time() - t0, 2), "final_loss": round(last, 6)}

    m_fl, i_fl = _fit(FlowMatchingChunkHead(obs_dim, act_dim, 16), "flow16")
    m_ds, i_ds = _fit(DSALFixedHead(obs_dim, act_dim, 16), "dsal_fixed")
    m_mf, i_mf = _fit(MeanFlowAsCondHead(obs_dim, act_dim, 16), "mf_as")
    m_l2, i_l2 = _fit(EnergyScoreDSALHead(obs_dim, act_dim, 16, z_dim=32), "es_l2")
    m_sb, i_sb = _fit(EnergyScoreDSALHead(obs_dim, act_dim, 16, z_dim=32), "es_sob")

    def _bench(fn) -> float:
        for _ in range(30):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return round(1000.0 * (time.perf_counter() - t0) / 200, 4)

    ob1, pa1 = obs_t[:1], prev_t[:1]
    infos = {
        "flow16": {**i_fl, "latency_ms_gpu": _bench(lambda: m_fl.sample(ob1, 16))},
        "dsal_fixed": {**i_ds, "latency_ms_gpu": _bench(lambda: m_ds.predict_chunk(ob1, pa1))},
        "mf_as": {**i_mf, "latency_ms_gpu": _bench(lambda: m_mf.sample_1step(ob1, pa1))},
        "es_l2": {**i_l2, "latency_ms_gpu": _bench(lambda: m_l2.sample_1step(ob1, pa1))},
        "es_sob": {**i_sb, "latency_ms_gpu": _bench(lambda: m_sb.sample_1step(ob1, pa1))},
    }
    print(f"[TRAIN {task_name}] " + " | ".join(f"{k}:{v['final_loss']:.4f}({v['train_sec']:.0f}s,{v['latency_ms_gpu']:.2f}ms)" for k, v in infos.items()), flush=True)
    return {
        "task": task_name, "env_args": env_args, "obs_norm": obs_norm.to_dict(), "obs_dim": int(obs_dim), "act_dim": int(act_dim),
        "models_cpu": {
            "flow16": {k: v.detach().cpu() for k, v in m_fl.state_dict().items()},
            "dsal_fixed": {k: v.detach().cpu() for k, v in m_ds.state_dict().items()},
            "mf_as": {k: v.detach().cpu() for k, v in m_mf.state_dict().items()},
            "es_l2": {k: v.detach().cpu() for k, v in m_l2.state_dict().items()},
            "es_sob": {k: v.detach().cpu() for k, v in m_sb.state_dict().items()},
        },
        "train_info": infos,
    }


_W: dict[str, Any] = {}


def _init_w(bundle: dict[str, Any]) -> None:
    import robosuite

    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    ea = bundle["env_args"]
    env = robosuite.make(ea["env_name"], **dict(ea["env_kwargs"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False))
    od, ad = bundle["obs_dim"], bundle["act_dim"]
    models = {
        "flow16": FlowMatchingChunkHead(od, ad, 16),
        "dsal_fixed": DSALFixedHead(od, ad, 16),
        "mf_as": MeanFlowAsCondHead(od, ad, 16),
        "es_l2": EnergyScoreDSALHead(od, ad, 16, z_dim=32),
        "es_sob": EnergyScoreDSALHead(od, ad, 16, z_dim=32),
    }
    for k, m in models.items():
        m.load_state_dict(bundle["models_cpu"][k])
        m.eval()
    _W.clear()
    _W.update({"env": env, "obs_norm": Normalizer.from_dict(bundle["obs_norm"]), "models": models})


def _eval_ep(job: dict[str, Any]) -> dict[str, Any]:
    env, obs_norm, models = _W["env"], _W["obs_norm"], _W["models"]
    arm = job["arm"]
    delay_steps = int(job["delay_steps"])
    ep_seed = int(job["ep_seed"])
    max_steps = int(job["max_steps"])
    dt = 0.05

    np.random.seed(ep_seed)
    env.reset()
    obs_raw = extract_env_obs(env._get_observations(force_update=True))
    t0_obs = obs_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode(obs_raw), obs_norm.encode(obs_raw)]
    obs_ring = [np.concatenate(obs_hist, axis=0)]
    act_ring = [np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)]
    vel_ring = [np.zeros(7, dtype=np.float32)]
    gen = torch.Generator()
    gen.manual_seed(ep_seed + 999)

    def _query(obs_d: np.ndarray, a_obs: np.ndarray, a_now: np.ndarray, v_now: np.ndarray, is_sw: bool) -> np.ndarray:
        ob_t = torch.from_numpy(obs_d).unsqueeze(0)
        as_t = torch.from_numpy(a_obs).unsqueeze(0)
        if arm == "oracle_flow16_hermite":
            ch = models["flow16"].sample(ob_t, 16, generator=gen)[0].numpy()
            use_h = True
        elif arm == "dsal_fixed":
            ch = models["dsal_fixed"].predict_chunk(ob_t, as_t)[0].numpy()
            use_h = False
        elif arm == "steelman_as_meanflow":
            ch = models["mf_as"].sample_1step(ob_t, as_t, generator=gen)[0].numpy()
            use_h = True
        elif arm == "ablation_es_l2_only":
            ch = models["es_l2"].sample_1step(ob_t, as_t, generator=gen)[0].numpy()
            use_h = True
        elif arm == "ours_es_dsal_raw":
            ch = models["es_sob"].sample_1step(ob_t, as_t, generator=gen)[0].numpy()
            use_h = False
        elif arm == "ours_es_dsal_hermite":
            ch = models["es_sob"].sample_1step(ob_t, as_t, generator=gen)[0].numpy()
            use_h = True
        else:
            raise ValueError(arm)

        if delay_steps > 0 and is_sw:
            ch = ch[delay_steps:]
        if use_h and is_sw:
            ch = apply_cubic_hermite_bridge(ch, a_now, v_now, dt=dt, bridge_steps=4)
        return ch

    cur = _query(obs_ring[-1], act_ring[-1], act_ring[-1], vel_ring[-1], False)
    ptr, since = 0, 0
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    for step in range(max_steps):
        sw = False
        if step > 0 and (since >= 8 or ptr >= len(cur)):
            oi = max(0, len(obs_ring) - 1 - delay_steps)
            ai = max(0, len(act_ring) - 1 - delay_steps)
            cur = _query(obs_ring[oi], act_ring[ai], act_ring[-1], vel_ring[-1], True)
            ptr, since, sw = 0, 0, True
        a = np.clip(cur[min(ptr, len(cur) - 1)].astype(np.float32), -1.0, 1.0)
        ptr += 1
        since += 1
        obs_dict, _, _, _ = env.step(a)
        tau = np.asarray(env.sim.data.qfrc_actuator[:7], dtype=np.float64).copy()
        if prev_tau is not None:
            tau_rates.append(float(np.linalg.norm((tau - prev_tau) / dt)))
        prev_tau = tau
        v_now = (a - act_ring[-1]) / dt if step > 0 else np.zeros(7, dtype=np.float32)
        exec_acts.append(a.copy())
        b_flags.append(sw)
        act_ring.append(a.copy())
        vel_ring.append(v_now.copy())
        obs_hist = obs_hist[1:] + [obs_norm.encode(extract_env_obs(obs_dict))]
        obs_ring.append(np.concatenate(obs_hist, axis=0))
        if env._check_success():
            success = True
            break

    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        mean_j = float(np.mean(jerk))
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else mean_j
    else:
        mean_j = b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0

    res = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"], "init_state_idx": job["init_state_idx"],
        "arm": arm, "delay_steps": delay_steps, "success": bool(success), "steps": int(len(exec_acts)),
        "mean_jerk": round(mean_j, 2), "boundary_jerk_p95": round(b_j95, 2), "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def run_duel(args: argparse.Namespace) -> int:
    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    delays = [int(x) for x in args.delays.split(",") if x.strip()]
    task_files = {"square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"), "can_ph": str(Path(args.data_dir) / "can_ph_low_dim_v141.hdf5")}
    arms = ["oracle_flow16_hermite", "dsal_fixed", "steelman_as_meanflow", "ablation_es_l2_only", "ours_es_dsal_raw", "ours_es_dsal_hermite"]

    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("ARM_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_d = {f"d{d}_{d*50}ms": {a: [] for a in arms} for d in delays}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        bundle = train_models_for_task(task, task_files[task], device, int(args.epochs), int(args.batch_size), int(args.probe_seed))
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_w, initargs=(bundle,)) as ex:
            for d in delays:
                dk = f"d{d}_{d*50}ms"
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "delay_steps": d, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_ep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{dk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_d[dk][arm].extend(eps)
        print(f"[ES-DSAL EVAL DONE {task}] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_04")
    print("ZERO_T0_LEAKAGE_OK:", t0_rec["max_abs_diff"], flush=True)

    summary, cold_water = {}, {}
    for dk, amap in res_by_d.items():
        stats = {}
        for arm, eps in amap.items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {
                "n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "per_task_sr_pct": pt,
                "mean_jerk": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        cw_h = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_fixed", "steelman_as_meanflow", "ablation_es_l2_only", "ours_es_dsal_hermite")},
            ours_key="ours_es_dsal_hermite",
            init_or_vanilla_keys=["dsal_fixed"],
            tuned_baseline_keys=["ablation_es_l2_only"],
            veto1_keys=["steelman_as_meanflow"],
            cluster_key="task",
        )
        cw_r = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_fixed", "steelman_as_meanflow", "ours_es_dsal_raw")},
            ours_key="ours_es_dsal_raw",
            init_or_vanilla_keys=["dsal_fixed"],
            tuned_baseline_keys=[],
            veto1_keys=["steelman_as_meanflow"],
            cluster_key="task",
        )
        summary[dk] = {"arms": stats}
        cold_water[dk] = {"es_hermite_vs_1step": cw_h, "es_raw_vs_1step": cw_r}
        print(f"\n=== NV8-04 ES-DSAL {dk} | es_hermite_delta={cw_h['delta_net_pp']:+.2f}pp (best={cw_h['strongest_reference_key']}) | es_raw_delta={cw_r['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:23s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | meanJ={st['mean_jerk']:7.1f} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:7.1f}", flush=True)
        print(cw_h["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_04_es_dsal_stage0_duel",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "delays_steps": delays, "n_eval_per_task": int(args.n_eval),
        "total_elapsed_sec": round(time.time() - t0, 2), "train_meta": train_meta,
        "summary_by_delay": summary, "cold_water_by_delay": cold_water, "episodes_by_delay": res_by_d,
    }
    out_json = out_dir / "stage0_nv8_04_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_04_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-04 ES-DSAL Bootstrap-Free Sobolev Energy-Score Duel")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_04")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--delays", default="1,2")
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
