#!/usr/bin/env python3
"""
NV8-02 Stage-0a Public 3D Benchmark Fast Probe (RoboMimic Square-PH & Can-PH)
=============================================================================
核心科学验证（先验真缺口，绝不造稻草人）：
  基于 NV8-01 实测发现：在公开 3D RoboMimic (Square-PH + Can-PH) 上，
  16-step Flow + 10行 Hermite 达 77-80% SR + bJerk95=780 (延迟 5.80ms)，
  而满配 DSAL (2612.14443) 停留在 55-58% SR (延迟 0.47ms，存在 -22pp 缺口)。
  本 Stage-0a 探针直接检验『现有 1-NFE 生成派钢人 + 10行 Hermite (Veto-1)』能否补平这一缺口：
    1. oracle_flow16_hermite  : 16-step Flow Matching + 10行 Hermite (5.80ms Oracle 标杆)
    2. dsal_fixed             : DSAL (2612.14443) 满配复现 (物理时间连续监督派)
    3. veto1_meanflow1_hermite: MeanFlow (2505.13447) 精确 JVP 1-NFE 生成 + 10行 Hermite
    4. veto1_shortcut1_hermite: Shortcut Models (2410.12557) 精确步长自一致 1-NFE 生成 + 10行 Hermite
  同时在两个官方标准数据体制下评估（全量 200 demos 与 低数据 50 demos，均 50 互斥初始态，d=1 50ms 异步延迟，
  严格 torch.float32 allow_tf32=False，同 RTX 5090 实测 SR / bJerk95 / tauP99 / GPU 延迟 ms）。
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


def load_robomimic_demos(hdf5_path: str, max_demos: int = 200) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    demos: list[dict[str, np.ndarray]] = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        demo_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))[:max_demos]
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
    demos: list[dict[str, np.ndarray]], obs_horizon: int = 2, pred_horizon: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Normalizer]:
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))
    obs_cond_list, prev_act_list, chunk_list, mask_list = [], [], [], []
    for d in demos:
        obs = obs_norm.encode(d["obs"])
        acts = d["actions"]
        T, act_dim = acts.shape
        for t in range(T):
            o_hist = [obs[max(0, t - obs_horizon + 1 + i)] for i in range(obs_horizon)]
            obs_cond_list.append(np.concatenate(o_hist, axis=0))
            prev_act_list.append(acts[max(0, t - 1)].copy())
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
        np.stack(chunk_list, axis=0),
        np.stack(mask_list, axis=0),
        obs_norm,
    )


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


class MeanFlowChunkHead(nn.Module):
    """
    MeanFlow (arXiv:2505.13447) 精确 1-NFE 平均速度场 u_theta(z_t, r, t | c):
      u_tgt = v_t - (t - r) * (v_t * du/dz + du/dt)  (精确 torch.func.jvp 实现，无有限差分近似!)
      1-step 生成: x_1 = z_0 + u_theta(z_0, r=0, t=1 | c) （注：流方向 z_0=noise -> z_1=data 或反向对称等价，
      本实现严格遵循 z_t = (1-t)*x_data + t*eps，t=1 为噪声、t=0 为数据，1-step: x_0 = eps - u_theta(eps, r=0, t=1 | c)）。
    """

    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.t_emb = SinusoidalTimeEmb(64)
        self.dt_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + horizon * act_dim + 128, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, z_t: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        te = self.t_emb(t)
        dte = self.dt_emb(t - r)
        inp = torch.cat([obs_cond, z_t.reshape(B, -1), te, dte], dim=-1)
        h = F.silu(self.in_proj(inp))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample_1step(self, obs_cond: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        eps = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        r = torch.zeros((B,), device=obs_cond.device, dtype=torch.float32)
        t = torch.ones((B,), device=obs_cond.device, dtype=torch.float32)
        u = self.forward(obs_cond, eps, r, t)
        return torch.clamp(eps - u, -1.0, 1.0)


class ShortcutChunkHead(nn.Module):
    """
    Shortcut Models (arXiv:2410.12557) 精确步长条件自一致 1-NFE 流头 s_theta(x_t, t, d | c):
      - d=0: 标准 Flow Matching 速度监督 v = x_1 - x_0
      - d>0: 自一致二步合成目标 s_tgt(x_t, t, 2d) = 0.5 * (s(x_t, t, d) + s(x_t + d*s(x_t, t, d), t+d, d))
      - 1-step 生成: x_1 = x_0 + s_theta(x_0, t=0, d=1 | c)
    """

    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.t_emb = SinusoidalTimeEmb(64)
        self.d_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + horizon * act_dim + 128, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        inp = torch.cat([obs_cond, x_t.reshape(B, -1), self.t_emb(t), self.d_emb(d)], dim=-1)
        h = F.silu(self.in_proj(inp))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample_1step(self, obs_cond: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        x0 = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        t = torch.zeros((B,), device=obs_cond.device, dtype=torch.float32)
        d = torch.ones((B,), device=obs_cond.device, dtype=torch.float32)
        return torch.clamp(x0 + self.forward(obs_cond, x0, t, d), -1.0, 1.0)


class DSALFixedHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3, dt0: float = 0.05, decay_k: float = 6.0):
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
        raw = self.out_proj(self.out_norm(h))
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


def eval_piecewise_linear_gamma(chunk_with_a0: torch.Tensor, tau: torch.Tensor, dt0: float) -> torch.Tensor:
    B, Hp1, D = chunk_with_a0.shape
    H = Hp1 - 1
    u = torch.clamp(tau / dt0, 0.0, float(H) - 1e-6)
    idx0 = torch.floor(u).long()
    idx1 = torch.clamp(idx0 + 1, max=H)
    frac = (u - idx0.float()).unsqueeze(-1)
    g0 = torch.gather(chunk_with_a0, 1, idx0.unsqueeze(-1).expand(B, tau.shape[1], D))
    g1 = torch.gather(chunk_with_a0, 1, idx1.unsqueeze(-1).expand(B, tau.shape[1], D))
    return (1.0 - frac) * g0 + frac * g1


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


def train_models_for_regime(
    task_name: str,
    hdf5_path: str,
    max_demos: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    horizon: int = 16,
    obs_horizon: int = 2,
    dt0: float = 0.05,
) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    demos, env_args = load_robomimic_demos(hdf5_path, max_demos=max_demos)
    obs_cond, prev_act, chunks, masks, obs_norm = build_training_windows(demos, obs_horizon=obs_horizon, pred_horizon=horizon)
    N, obs_dim = obs_cond.shape
    act_dim = chunks.shape[-1]

    obs_t = torch.from_numpy(obs_cond).to(device=device, dtype=torch.float32)
    prev_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)
    chunk_t = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(masks).to(device=device, dtype=torch.float32)
    gamma_nodes_t = torch.cat([prev_t.unsqueeze(1), chunk_t], dim=1)
    grid_taus = (torch.arange(1, horizon + 1, device=device, dtype=torch.float32) * dt0).unsqueeze(0)

    def _train_one(model: nn.Module, kind: str) -> tuple[nn.Module, dict[str, Any]]:
        t0 = time.time()
        model = model.to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 5_000_000, f"{kind} exceeds 5M cap: {n_params}"
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        g = torch.Generator(device=device)
        g.manual_seed(seed + {"flow16": 11, "dsal_fixed": 22, "meanflow1": 33, "shortcut1": 44}[kind])
        last_loss = 0.0
        # 低数据体制自动补足迭代步数保持相同梯度预算，防少样本欠拟合（G20 公平对标！）
        eff_epochs = epochs if max_demos >= 150 else int(epochs * 2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_epochs, eta_min=1e-5)

        for ep in range(eff_epochs):
            perm = torch.randperm(N, generator=g, device=device)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                ob, pa, ch, mk = obs_t[idx], prev_t[idx], chunk_t[idx], mask_t[idx]
                B = ob.shape[0]
                opt.zero_grad(set_to_none=True)

                if kind == "flow16":
                    x0 = torch.randn(ch.shape, device=device, dtype=torch.float32, generator=g)
                    tf = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    xt = (1.0 - tf.view(B, 1, 1)) * x0 + tf.view(B, 1, 1) * ch
                    pred_v = model(ob, xt, tf)
                    loss = (((pred_v - (ch - x0)) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)

                elif kind == "dsal_fixed":
                    gn = gamma_nodes_t[idx]
                    pert_mask = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pert_mask
                    delta[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    eff_delta = a_s_in - pa
                    Q = 16
                    valid_len = mk.sum(dim=1, keepdim=True).clamp_min(1.0)
                    taus_rand = (0.2 + (valid_len - 0.2) * torch.rand((B, Q), device=device, generator=g)) * dt0
                    use_grid = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    taus = use_grid * grid_taus.expand(B, -1) + (1.0 - use_grid) * taus_rand
                    gamma_tau = eval_piecewise_linear_gamma(gn, taus, dt0)
                    a_star = gamma_tau.clone()
                    a_star[:, :, :6] = gamma_tau[:, :, :6] + torch.exp(-6.0 * taus).unsqueeze(-1) * eff_delta[:, :6].unsqueeze(1)
                    pred_a = model.forward_queries(ob, a_s_in, taus)
                    w_q = (taus <= valid_len * dt0 + 1e-5).float()
                    loss = (((pred_a - a_star) ** 2).mean(dim=-1) * w_q).sum() / w_q.sum().clamp_min(1.0)

                elif kind == "meanflow1":
                    # 严格复现 MeanFlow (2505.13447): 50% r=t (瞬时 FM), 50% r < t (精确 JVP 平均速度恒等式)
                    eps = torch.randn(ch.shape, device=device, dtype=torch.float32, generator=g)
                    t1 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    t2 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    t_hi = torch.maximum(t1, t2)
                    r_lo = torch.minimum(t1, t2)
                    # 50% 概率 r = t（纯 FM 锚点，按原论文 flow_ratio=0.5 稳定 JVP）
                    eq_mask = (torch.rand((B,), device=device, generator=g) < 0.5)
                    r_in = torch.where(eq_mask, t_hi, r_lo)
                    t_in = t_hi

                    t3 = t_in.view(B, 1, 1)
                    z_t = (1.0 - t3) * ch + t3 * eps
                    v_t = eps - ch  # dz_t / dt

                    # 正常前向保留完整参数梯度；精确 JVP 仅用于计算 stop-grad 目标中的 du/dt_total
                    u_pred = model(ob, z_t, r_in, t_in)

                    def _u_fn(z_arg: torch.Tensor, r_arg: torch.Tensor, t_arg: torch.Tensor) -> torch.Tensor:
                        return model(ob, z_arg, r_arg, t_arg)

                    with torch.no_grad():
                        _, dudt = torch.func.jvp(
                            _u_fn,
                            (z_t.detach(), r_in.detach(), t_in.detach()),
                            (v_t.detach(), torch.zeros_like(r_in), torch.ones_like(t_in)),
                        )
                    # MeanFlow 恒等式目标（stop-gradient on u_tgt）
                    u_tgt = (v_t - (t_in - r_in).view(B, 1, 1) * dudt).detach()
                    # 原论文自适应鲁棒权重 1 / (||err||^2 + c)^p (p=0.5) 抑 JVP 离群方差
                    diff_sq = ((u_pred - u_tgt) ** 2).mean(dim=-1)  # (B, H)
                    sample_err = (diff_sq * mk).sum(dim=-1) / mk.sum(dim=-1).clamp_min(1.0)
                    w_adp = 1.0 / (sample_err.detach() + 1e-2).pow(0.5)
                    loss = (w_adp * sample_err).mean()

                elif kind == "shortcut1":
                    # 严格复现 Shortcut Models (2410.12557):
                    # 75% 批量走 d=0 标准 FM 锚定，25% 批量走 d in {1/16, 1/8, 1/4, 1/2} 二步自一致自举
                    n_sc = max(1, B // 4)
                    n_fm = B - n_sc
                    # (a) FM 分支 (d=0)
                    ob_fm, ch_fm, mk_fm = ob[:n_fm], ch[:n_fm], mk[:n_fm]
                    x0_fm = torch.randn(ch_fm.shape, device=device, dtype=torch.float32, generator=g)
                    t_fm = torch.rand((n_fm,), device=device, dtype=torch.float32, generator=g)
                    xt_fm = (1.0 - t_fm.view(n_fm, 1, 1)) * x0_fm + t_fm.view(n_fm, 1, 1) * ch_fm
                    d_zero = torch.zeros((n_fm,), device=device, dtype=torch.float32)
                    pred_fm = model(ob_fm, xt_fm, t_fm, d_zero)
                    loss_fm = (((pred_fm - (ch_fm - x0_fm)) ** 2).mean(dim=-1) * mk_fm).sum() / mk_fm.sum().clamp_min(1.0)

                    # (b) Self-consistency 分支 (2d = 1/8, 1/4, 1/2, 1)
                    ob_sc, ch_sc, mk_sc = ob[n_fm:], ch[n_fm:], mk[n_fm:]
                    x0_sc = torch.randn(ch_sc.shape, device=device, dtype=torch.float32, generator=g)
                    # 选步长 d in {1/16, 1/8, 1/4, 1/2}，对应 2d in {1/8, 1/4, 1/2, 1}
                    d_choices = torch.tensor([1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0], device=device, dtype=torch.float32)
                    d_idx = torch.randint(0, len(d_choices), (n_sc,), device=device, generator=g)
                    d_half = d_choices[d_idx]
                    # 合法网格起点 t_sc in {0, 2d, 4d, ..., 1 - 2d}
                    n_slots = torch.clamp((1.0 / (2.0 * d_half)).long(), min=1)
                    slot = (torch.rand((n_sc,), device=device, generator=g) * n_slots.float()).floor()
                    t_sc = slot * (2.0 * d_half)
                    xt_sc = (1.0 - t_sc.view(n_sc, 1, 1)) * x0_sc + t_sc.view(n_sc, 1, 1) * ch_sc
                    with torch.no_grad():
                        s1 = model(ob_sc, xt_sc, t_sc, d_half)
                        xt_mid = xt_sc + d_half.view(n_sc, 1, 1) * s1
                        s2 = model(ob_sc, xt_mid, t_sc + d_half, d_half)
                        s_tgt = 0.5 * (s1 + s2)
                    pred_sc = model(ob_sc, xt_sc, t_sc, 2.0 * d_half)
                    loss_sc = (((pred_sc - s_tgt) ** 2).mean(dim=-1) * mk_sc).sum() / mk_sc.sum().clamp_min(1.0)
                    loss = 0.75 * loss_fm + 0.25 * loss_sc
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

    flow_m, flow_i = _train_one(FlowMatchingChunkHead(obs_dim, act_dim, horizon=horizon), "flow16")
    dsal_m, dsal_i = _train_one(DSALFixedHead(obs_dim, act_dim, horizon=horizon, dt0=dt0), "dsal_fixed")
    mf_m, mf_i = _train_one(MeanFlowChunkHead(obs_dim, act_dim, horizon=horizon), "meanflow1")
    sc_m, sc_i = _train_one(ShortcutChunkHead(obs_dim, act_dim, horizon=horizon), "shortcut1")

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

    ob1, pa1 = obs_t[:1], prev_t[:1]
    infos = {
        "flow16": {**flow_i, "latency_ms_gpu": _bench_lat_ms(lambda: flow_m.sample(ob1, n_steps=16))},
        "dsal_fixed": {**dsal_i, "latency_ms_gpu": _bench_lat_ms(lambda: dsal_m.predict_chunk(ob1, pa1))},
        "meanflow1": {**mf_i, "latency_ms_gpu": _bench_lat_ms(lambda: mf_m.sample_1step(ob1))},
        "shortcut1": {**sc_i, "latency_ms_gpu": _bench_lat_ms(lambda: sc_m.sample_1step(ob1))},
    }
    print(f"[TRAIN {task_name} demos={max_demos}] " + " | ".join(f"{k}:{v['final_loss']:.4f}({v['latency_ms_gpu']:.2f}ms)" for k, v in infos.items()), flush=True)

    return {
        "task": task_name,
        "max_demos": max_demos,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "obs_dim": int(obs_dim),
        "act_dim": int(act_dim),
        "horizon": int(horizon),
        "obs_horizon": int(obs_horizon),
        "dt0": float(dt0),
        "models_cpu": {
            "flow16": {k: v.detach().cpu() for k, v in flow_m.state_dict().items()},
            "dsal_fixed": {k: v.detach().cpu() for k, v in dsal_m.state_dict().items()},
            "meanflow1": {k: v.detach().cpu() for k, v in mf_m.state_dict().items()},
            "shortcut1": {k: v.detach().cpu() for k, v in sc_m.state_dict().items()},
        },
        "train_info": infos,
    }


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

    dsal_m = DSALFixedHead(obs_dim, act_dim, horizon=horizon, dt0=bundle["dt0"])
    dsal_m.load_state_dict(bundle["models_cpu"]["dsal_fixed"])
    dsal_m.eval()

    mf_m = MeanFlowChunkHead(obs_dim, act_dim, horizon=horizon)
    mf_m.load_state_dict(bundle["models_cpu"]["meanflow1"])
    mf_m.eval()

    sc_m = ShortcutChunkHead(obs_dim, act_dim, horizon=horizon)
    sc_m.load_state_dict(bundle["models_cpu"]["shortcut1"])
    sc_m.eval()

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "env": env,
            "obs_norm": Normalizer.from_dict(bundle["obs_norm"]),
            "models": {"flow16": flow_m, "dsal_fixed": dsal_m, "meanflow1": mf_m, "shortcut1": sc_m},
            "obs_horizon": bundle["obs_horizon"],
            "dt0": bundle["dt0"],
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
    a_init = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    act_ring: list[np.ndarray] = [a_init.copy()]
    vel_ring: list[np.ndarray] = [np.zeros(7, dtype=np.float32)]

    gen = torch.Generator()
    gen.manual_seed(ep_seed + 999)

    def _query(obs_delayed: np.ndarray, a_at_obs: np.ndarray, a_now: np.ndarray, v_now: np.ndarray, is_switch: bool) -> np.ndarray:
        ob_t = torch.from_numpy(obs_delayed).unsqueeze(0)
        as_t = torch.from_numpy(a_at_obs).unsqueeze(0)
        if arm == "oracle_flow16_hermite":
            ch = models["flow16"].sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            if is_switch:
                ch = apply_cubic_hermite_bridge(ch, a_now, v_now, dt=dt, bridge_steps=4)
            return ch
        elif arm == "dsal_fixed":
            ch = models["dsal_fixed"].predict_chunk(ob_t, as_t)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            return ch
        elif arm == "veto1_meanflow1_hermite":
            ch = models["meanflow1"].sample_1step(ob_t, generator=gen)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            if is_switch:
                ch = apply_cubic_hermite_bridge(ch, a_now, v_now, dt=dt, bridge_steps=4)
            return ch
        elif arm == "veto1_shortcut1_hermite":
            ch = models["shortcut1"].sample_1step(ob_t, generator=gen)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            if is_switch:
                ch = apply_cubic_hermite_bridge(ch, a_now, v_now, dt=dt, bridge_steps=4)
            return ch
        raise ValueError(arm)

    cur_chunk = _query(obs_cond_ring[-1], act_ring[-1], act_ring[-1], vel_ring[-1], is_switch=False)
    chunk_ptr = 0
    steps_since_replan = 0
    executed_actions: list[np.ndarray] = []
    boundary_flags: list[bool] = []
    torque_rates: list[float] = []
    prev_tau: np.ndarray | None = None
    success = False

    for step in range(max_steps):
        switched = False
        if step > 0 and (steps_since_replan >= replan_stride or chunk_ptr >= len(cur_chunk)):
            o_idx = max(0, len(obs_cond_ring) - 1 - delay_steps)
            a_idx = max(0, len(act_ring) - 1 - delay_steps)
            cur_chunk = _query(obs_cond_ring[o_idx], act_ring[a_idx], act_ring[-1], vel_ring[-1], is_switch=True)
            chunk_ptr = 0
            steps_since_replan = 0
            switched = True

        exec_a = np.clip(cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].astype(np.float32), -1.0, 1.0)
        chunk_ptr += 1
        steps_since_replan += 1

        obs_dict, _, _, _ = env.step(exec_a)
        tau = np.asarray(env.sim.data.qfrc_actuator[:7], dtype=np.float64).copy()
        if prev_tau is not None:
            torque_rates.append(float(np.linalg.norm((tau - prev_tau) / dt)))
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
        b_idx = [i - 2 for i, fl in enumerate(boundary_flags) if fl and 2 <= i < len(acts_arr) - 1]
        b_jerks = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        boundary_jerk_p95 = float(np.percentile(b_jerks, 95)) if b_jerks else float(np.mean(jerk))
    else:
        boundary_jerk_p95 = 0.0
    tau_p99 = float(np.percentile(torque_rates, 99)) if torque_rates else 0.0

    res = {
        "ep_key": job["ep_key"],
        "task": job["task"],
        "regime": job["regime"],
        "train_seed": job["train_seed"],
        "init_state_idx": job["init_state_idx"],
        "arm": arm,
        "success": bool(success),
        "steps": int(len(executed_actions)),
        "boundary_jerk_p95": round(boundary_jerk_p95, 2),
        "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs_check is not None:
        res["t0_obs"] = t0_obs_check.tolist()
    return res


def run_probe(args: argparse.Namespace) -> int:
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
    demo_counts = [int(x) for x in args.demo_counts.split(",") if x.strip()]
    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]

    all_arms = ["oracle_flow16_hermite", "dsal_fixed", "veto1_meanflow1_hermite", "veto1_shortcut1_hermite"]
    parity_receipt = th.assert_arm_parity(
        {a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in all_arms}
    )
    print("ARM_PARITY_OK:", parity_receipt["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(selected_tasks, probe_seeds, episodes_per_task_seed=int(args.n_eval))
    results_by_regime: dict[str, dict[str, list[dict[str, Any]]]] = {}
    train_meta: dict[str, Any] = {}
    t0_obs_by_regime: dict[str, np.ndarray] = {}

    for n_demos in demo_counts:
        r_key = f"demos{n_demos}_d{args.delay_steps}"
        results_by_regime[r_key] = {a: [] for a in all_arms}
        train_meta[r_key] = {}
        for task in selected_tasks:
            bundle = train_models_for_regime(
                task_name=task,
                hdf5_path=task_files[task],
                max_demos=n_demos,
                device=device,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                seed=int(args.probe_seed),
            )
            train_meta[r_key][task] = bundle["train_info"]
            task_specs = [sp for sp in specs if sp["task"] == task]
            with ProcessPoolExecutor(
                max_workers=int(args.workers),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_eval_worker,
                initargs=(bundle,),
            ) as ex:
                for arm in all_arms:
                    jobs = [
                        {
                            **sp,
                            "arm": arm,
                            "regime": r_key,
                            "delay_steps": int(args.delay_steps),
                            "replan_stride": int(args.replan_stride),
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (sp["trial_idx"] == 0 and task == selected_tasks[0]),
                        }
                        for sp in task_specs
                    ]
                    eps = list(ex.map(_eval_one_episode, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs_by_regime[f"{r_key}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    results_by_regime[r_key][arm].extend(eps)
            print(f"[EVAL DONE {r_key} {task}] elapsed={time.time()-t_start:.1f}s", flush=True)

    t0_receipt = th.assert_zero_t0_leakage(t0_obs_by_regime, atol=1e-6, window_name="t=0_nv8_02")
    print("ZERO_T0_LEAKAGE_OK:", t0_receipt["max_abs_diff"], flush=True)

    summary_by_regime: dict[str, Any] = {}
    for r_key, arm_map in results_by_regime.items():
        arm_stats: dict[str, Any] = {}
        for arm, eps in arm_map.items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            per_task = {
                t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2)
                for t in selected_tasks
            }
            arm_stats[arm] = {
                "n": n,
                "sr": round(sr, 4),
                "sr_pct": round(100.0 * sr, 2),
                "per_task_sr_pct": per_task,
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=arm_stats["oracle_flow16_hermite"]["sr"],
            baseline_srs={k: arm_stats[k]["sr"] for k in ("dsal_fixed", "veto1_meanflow1_hermite", "veto1_shortcut1_hermite")},
            probe_seeds=probe_seeds,
            tier1_holdout_seeds=holdout_seeds,
            min_solvable_sr=0.60,
            min_headroom_sr=0.15,
        )
        summary_by_regime[r_key] = {"arms": arm_stats, "gate0_receipt": g0}
        print(f"\n=== NV8-02 {r_key} | verdict={g0['verdict']} | oracle={g0['oracle_or_nominal_sr']*100:.1f}% vs best1step={g0['best_baseline_name']}({g0['best_baseline_sr']*100:.1f}%) | gap={g0['headroom_sr']*100:+.1f}pp ===", flush=True)
        for a, st in arm_stats.items():
            print(f"  {a:24s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:7.1f}", flush=True)

    payload = {
        "schema_version": "4.2",
        "experiment": "nv8_02_stage0a_1step_steelmen_probe",
        "fp32_info": fp_info,
        "parity_receipt": parity_receipt,
        "t0_leakage_receipt": t0_receipt,
        "tasks": selected_tasks,
        "demo_counts": demo_counts,
        "delay_steps": int(args.delay_steps),
        "n_eval_per_task": int(args.n_eval),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "train_meta": train_meta,
        "summary_by_regime": summary_by_regime,
        "episodes_by_regime": results_by_regime,
    }
    out_json = out_dir / "stage0a_nv8_02_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_02_STAGE0A_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-02 Stage-0a 1-Step Generative vs DSAL Steelmen Probe")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_02")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--demo-counts", default="200,50", help="全量200与低数据50示教双体制")
    ap.add_argument("--delay-steps", type=int, default=1, help="20Hz 下 d=1 即真实 50ms 异步延迟")
    ap.add_argument("--replan-stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
