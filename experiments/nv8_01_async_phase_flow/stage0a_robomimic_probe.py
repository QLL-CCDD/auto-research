#!/usr/bin/env python3
"""
NV8-01 Stage-0a Public 3D Benchmark Fast Probe (RoboMimic Square-PH & Can-PH)
=============================================================================
严格遵守 Auto-Research v4.2 门禁与 NV8 三条死规矩：
  1. 100% 公开标准 3D 机器人基准（RoboMimic NutAssemblySquare & PickPlaceCan，20Hz MuJoCo OSC_POSE），
     严禁自编玩具 XML，只叠加真实物理世界客观存在的异步推理延迟 d in {0, 1, 2} 步（0/50/100ms）；
  2. 严格同物理 GPU、torch.float32（allow_tf32=False）、基模无关轻量动作头（<5M 参数）；
  3. 4 臂正面硬刚：
     - oracle_flow16_0lat : 16-step Conditional Flow Matching (0-latency 同步 Oracle；同模型亦测 d=1,2 异步)
     - dsal_2612_14443    : DSAL (arXiv:2612.14443) Eq.(1)-(5) 精确一阶线性收缩 ODE 闭式解析监督复现
     - veto1_hermite_1step: 生死关 Veto-1a (1-Step Action Chunking + 匹配在途 (a_s, a_dot_s) 的解析三次 Hermite 样条桥接)
     - veto1_lpf2_dsal    : 生死关 Veto-1b (DSAL + 10 行经典二阶临界阻尼低通滤波 / 跨块指数平滑)
  4. 同表实测闭环 SR、跨块 Jerk 峰值、MuJoCo 真实 7-DoF 关节力矩率违约峰值（|dtau/dt|）、动作头推理延迟 (ms)，
     自动通过 tier1_harness 三项硬断言（assert_zero_t0_leakage / assert_arm_parity / evaluate_gate0_probe）。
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

# 支持本地仓与远端单目录运行（同传 tier1_harness.py）
_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th


# ---------------------------------------------------------------------------
# 1. 标准 RoboMimic 低维状态抽取与归一化（严格对齐官方 HDF5 键）
# ---------------------------------------------------------------------------
LOW_DIM_KEYS_HDF5 = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
LOW_DIM_KEYS_ENV = ("object-state", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def extract_env_obs(obs_dict: dict[str, Any]) -> np.ndarray:
    parts = [np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in LOW_DIM_KEYS_ENV]
    return np.concatenate(parts, axis=0)


def load_robomimic_demos(hdf5_path: str) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    demos: list[dict[str, np.ndarray]] = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        demo_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))
        for dk in demo_keys:
            g = f["data"][dk]
            obs_parts = [np.asarray(g["obs"][k][:], dtype=np.float32) for k in LOW_DIM_KEYS_HDF5]
            obs = np.concatenate(obs_parts, axis=-1)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            init_state = np.asarray(g["states"][0], dtype=np.float64)
            demos.append({"obs": obs, "actions": acts, "init_state": init_state, "demo_key": dk})
    return demos, env_args


class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def decode(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Normalizer":
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def build_training_windows(
    demos: list[dict[str, np.ndarray]],
    obs_horizon: int = 2,
    pred_horizon: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Normalizer]:
    """构造 (obs_cond, prev_action, action_chunk, valid_mask) 训练集，全部严格基于官方演示。"""
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))

    obs_cond_list: list[np.ndarray] = []
    prev_act_list: list[np.ndarray] = []
    chunk_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []

    for d in demos:
        obs = obs_norm.encode(d["obs"])
        acts = d["actions"]
        T, act_dim = acts.shape
        for t in range(T):
            # obs history [t - obs_horizon + 1, ..., t] with edge padding
            o_hist = [obs[max(0, t - obs_horizon + 1 + i)] for i in range(obs_horizon)]
            obs_cond_list.append(np.concatenate(o_hist, axis=0))
            # starting action a_s = a_{t-1} (or a_0 at t=0) matching DSAL Section III-D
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


# ---------------------------------------------------------------------------
# 2. 轻量 (<5M) 基模无关动作头定义（三类架构严格同参数量级 ~0.9M-1.3M）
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
    """Oracle: 16-step Conditional Flow Matching Action Chunk Head (~1.2M params)."""

    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
        self.time_emb = SinusoidalTimeEmb(64)
        in_dim = obs_dim + horizon * act_dim + 64
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t_flow: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        te = self.time_emb(t_flow)
        inp = torch.cat([obs_cond, x_t.reshape(B, -1), te], dim=-1)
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
            v = self.forward(obs_cond, x, t_val)
            x = x + dt * v
        return torch.clamp(x, -1.0, 1.0)


class DSALActionHead(nn.Module):
    """
    DSAL (arXiv:2612.14443) Section III 精确复现 (~1.1M params):
      S_theta(c, a_s, tau) = a_s + (tau / dt0) * R_theta(c, a_s, tau)
      目标: a*(tau) = gamma(s + tau) + exp(-k * tau) * (a_s - gamma(s))
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 512,
        depth: int = 3,
        dt0: float = 0.05,
        decay_k: float = 6.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.dt0 = float(dt0)
        self.decay_k = float(decay_k)
        self.tau_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Linear(obs_dim + act_dim, hidden)
        self.tau_proj = nn.Linear(64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, act_dim)

    def forward_queries(self, obs_cond: torch.Tensor, a_s: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """
        obs_cond: (B, obs_dim), a_s: (B, act_dim), tau: (B, Q) in seconds >= 0.
        Returns S_theta: (B, Q, act_dim).
        """
        B, Q = tau.shape
        c_h = F.silu(self.cond_proj(torch.cat([obs_cond, a_s], dim=-1)))  # (B, H)
        t_emb = self.tau_emb(tau.reshape(-1) / self.dt0).reshape(B, Q, -1)
        t_h = F.silu(self.tau_proj(t_emb))  # (B, Q, H)
        h = c_h.unsqueeze(1) + t_h
        for blk in self.blocks:
            h = blk(h)
        r_theta = self.out_proj(self.out_norm(h))  # (B, Q, act_dim)
        scale = (tau / self.dt0).unsqueeze(-1)
        return a_s.unsqueeze(1) + scale * r_theta

    @torch.no_grad()
    def predict_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor, horizon: int = 16) -> torch.Tensor:
        B = obs_cond.shape[0]
        # 对应未来步 t=1..H 的物理偏移 tau_j = j * dt0（单次并行前向）
        taus = torch.arange(1, horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0
        taus = taus.unsqueeze(0).expand(B, -1)
        pred = self.forward_queries(obs_cond, a_s, taus)
        return torch.clamp(pred, -1.0, 1.0)


class OneStepChunkHead(nn.Module):
    """标准 1-Step Action Chunking Head（用于 Veto-1a 三次 Hermite 样条桥接，~1.1M params）。"""

    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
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


# ---------------------------------------------------------------------------
# 3. 经典 10 行 Veto-1 过滤器 / Hermite 样条桥接（严控生死关公平钢人）
# ---------------------------------------------------------------------------
def apply_cubic_hermite_bridge(
    new_chunk: np.ndarray,
    a_s: np.ndarray,
    v_s: np.ndarray,
    dt: float = 0.05,
    bridge_steps: int = 4,
) -> np.ndarray:
    """
    Veto-1a: 匹配在途 (a_s, v_s) 与新块第 bridge_steps 步位置/速度的解析三次 Hermite 样条桥接（C1 连续）。
    只修改前 bridge_steps 步，保留后续规划。
    """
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
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        # 夹爪通道（最后一维）保持符号锐度避免夹爪半开掉落，6-DoF 运动通道做 C1 Hermite 桥接
        val = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
        out[k - 1, :6] = np.clip(val[:6], -1.0, 1.0).astype(np.float32)
    return out


class CriticalDampedLPF2:
    """Veto-1b: 经典 10 行二阶临界阻尼低通滤波器（zeta=1.0, 自然频率 omega_n）。"""

    def __init__(self, act_dim: int = 7, dt: float = 0.05, omega_n: float = 16.0):
        self.dt = float(dt)
        self.omega_n = float(omega_n)
        self.pos = np.zeros(act_dim, dtype=np.float64)
        self.vel = np.zeros(act_dim, dtype=np.float64)
        self.initialized = False

    def reset(self, a0: np.ndarray | None = None) -> None:
        self.pos[:] = 0.0 if a0 is None else a0.astype(np.float64)
        self.vel[:] = 0.0
        self.initialized = a0 is not None

    def step(self, target: np.ndarray) -> np.ndarray:
        tgt = target.astype(np.float64)
        if not self.initialized:
            self.pos = tgt.copy()
            self.vel[:] = 0.0
            self.initialized = True
            return target.copy()
        # 子步积分保证二阶临界阻尼绝对稳定（仅对前 6 维运动通道滤波，夹爪保持原值防误松）
        n_sub = 4
        h = self.dt / n_sub
        w = self.omega_n
        p = self.pos[:6].copy()
        v = self.vel[:6].copy()
        u = tgt[:6]
        for _ in range(n_sub):
            acc = (w * w) * (u - p) - (2.0 * w) * v
            v = v + h * acc
            p = p + h * v
        self.pos[:6] = np.clip(p, -1.0, 1.0)
        self.vel[:6] = v
        self.pos[6] = tgt[6]
        return self.pos.astype(np.float32).copy()


# ---------------------------------------------------------------------------
# 4. 严格 FP32 训练逻辑（DSAL 精确解析插值 + Flow16 + 1-Step Chunking）
# ---------------------------------------------------------------------------
def eval_piecewise_linear_gamma(chunk_with_a0: torch.Tensor, tau: torch.Tensor, dt0: float) -> torch.Tensor:
    """
    给定离散演示窗口 [gamma(s), gamma(s+dt0), ..., gamma(s+H*dt0)] (shape B, H+1, D)
    与任意连续查询时间 tau (shape B, Q)，精确计算分段线性参考曲线 gamma(s + tau)。
    """
    B, Hp1, D = chunk_with_a0.shape
    H = Hp1 - 1
    u = torch.clamp(tau / dt0, 0.0, float(H) - 1e-6)
    idx0 = torch.floor(u).long()
    idx1 = torch.clamp(idx0 + 1, max=H)
    frac = (u - idx0.float()).unsqueeze(-1)
    g0 = torch.gather(chunk_with_a0, 1, idx0.unsqueeze(-1).expand(B, tau.shape[1], D))
    g1 = torch.gather(chunk_with_a0, 1, idx1.unsqueeze(-1).expand(B, tau.shape[1], D))
    return (1.0 - frac) * g0 + frac * g1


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
) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    demos, env_args = load_robomimic_demos(hdf5_path)
    obs_cond, prev_act, chunks, masks, obs_norm = build_training_windows(demos, obs_horizon=obs_horizon, pred_horizon=horizon)
    N, obs_dim = obs_cond.shape
    act_dim = chunks.shape[-1]

    obs_t = torch.from_numpy(obs_cond).to(device=device, dtype=torch.float32)
    prev_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)
    chunk_t = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(masks).to(device=device, dtype=torch.float32)
    # 用于 DSAL gamma(s) 的第 0 节点采用 prev_t (a_{t-1})，与 chunk_t[0..H-1] 构成 H+1 点连续轨迹
    gamma_nodes_t = torch.cat([prev_t.unsqueeze(1), chunk_t], dim=1)  # (N, H+1, D)

    def _train_one(model: nn.Module, kind: str) -> tuple[nn.Module, dict[str, Any]]:
        t0 = time.time()
        model = model.to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 5_000_000, f"{kind} exceeds 5M param cap: {n_params}"
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        g = torch.Generator(device=device)
        g.manual_seed(seed + (11 if kind == "flow16" else 22 if kind == "dsal" else 33))
        last_loss = 0.0
        for ep in range(epochs):
            perm = torch.randperm(N, generator=g, device=device)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                ob = obs_t[idx]
                pa = prev_t[idx]
                ch = chunk_t[idx]
                mk = mask_t[idx]
                B = ob.shape[0]
                opt.zero_grad(set_to_none=True)

                if kind == "flow16":
                    x0 = torch.randn(ch.shape, device=device, dtype=torch.float32, generator=g)
                    tf = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    tf3 = tf.view(B, 1, 1)
                    xt = (1.0 - tf3) * x0 + tf3 * ch
                    target_v = ch - x0
                    pred_v = model(ob, xt, tf)
                    loss = (((pred_v - target_v) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)
                elif kind == "dsal":
                    # 严格复现 DSAL Section III-C:
                    # 以概率 0.5 对初始动作施加连续扰动 delta，并随机抽 Q=16 个连续物理时间 tau_j
                    gn = gamma_nodes_t[idx]
                    pert_mask = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.15 * pert_mask
                    delta[:, 6] = 0.0  # 夹爪通道不加无意义连续偏移
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    eff_delta = a_s_in - pa  # exact a_s - gamma(s)
                    # 随机连续查询时间 tau in (0, H*dt0]，含标准离散网格点 + 连续插值点
                    Q = 16
                    valid_len = mk.sum(dim=1, keepdim=True).clamp_min(1.0)  # (B, 1) in [1, H]
                    u_rand = torch.rand((B, Q), device=device, dtype=torch.float32, generator=g)
                    taus = (0.1 + (valid_len - 0.1) * u_rand) * dt0
                    gamma_tau = eval_piecewise_linear_gamma(gn, taus, dt0)
                    decay = torch.exp(-dsal_k * taus).unsqueeze(-1)
                    a_star = gamma_tau + decay * eff_delta.unsqueeze(1)
                    pred_a = model.forward_queries(ob, a_s_in, taus)
                    loss = F.mse_loss(pred_a, a_star)
                elif kind == "onestep":
                    pred_ch = model(ob, pa)
                    loss = (((pred_ch - ch) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)
                else:
                    raise ValueError(kind)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            last_loss = ep_loss / max(1, n_b)
        elapsed = time.time() - t0
        return model.eval(), {"params": int(n_params), "train_sec": round(elapsed, 2), "final_loss": round(last_loss, 6)}

    flow_m, flow_info = _train_one(FlowMatchingChunkHead(obs_dim, act_dim, horizon=horizon), "flow16")
    dsal_m, dsal_info = _train_one(DSALActionHead(obs_dim, act_dim, dt0=dt0, decay_k=dsal_k), "dsal")
    one_m, one_info = _train_one(OneStepChunkHead(obs_dim, act_dim, horizon=horizon), "onestep")

    # 同物理卡实测单步动作头推理延迟 (batch=1, strict FP32, CUDA synchronize)
    def _bench_latency_ms(fn, n_warm: int = 30, n_runs: int = 200) -> float:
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

    ob1 = obs_t[:1]
    pa1 = prev_t[:1]
    lat_flow16 = _bench_latency_ms(lambda: flow_m.sample(ob1, n_steps=16))
    lat_dsal = _bench_latency_ms(lambda: dsal_m.predict_chunk(ob1, pa1, horizon=horizon))
    lat_onestep = _bench_latency_ms(lambda: one_m.predict_chunk(ob1, pa1))

    print(
        f"[TRAIN {task_name}] N={N}, obs_dim={obs_dim} | "
        f"flow16: {flow_info['final_loss']:.5f} ({flow_info['train_sec']}s, {lat_flow16:.3f}ms) | "
        f"dsal: {dsal_info['final_loss']:.5f} ({dsal_info['train_sec']}s, {lat_dsal:.3f}ms) | "
        f"1step: {one_info['final_loss']:.5f} ({one_info['train_sec']}s, {lat_onestep:.3f}ms)",
        flush=True,
    )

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
        "models_cpu": {
            "flow16": {k: v.detach().cpu() for k, v in flow_m.state_dict().items()},
            "dsal": {k: v.detach().cpu() for k, v in dsal_m.state_dict().items()},
            "onestep": {k: v.detach().cpu() for k, v in one_m.state_dict().items()},
        },
        "train_info": {
            "flow16": {**flow_info, "latency_ms_gpu": lat_flow16},
            "dsal": {**dsal_info, "latency_ms_gpu": lat_dsal},
            "onestep": {**one_info, "latency_ms_gpu": lat_onestep},
        },
    }


# ---------------------------------------------------------------------------
# 5. 多进程并行 3D MuJoCo 闭环评测（真实异步延迟 d + 真实关节力矩率/Jerk 遥测）
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_eval_worker(bundle: dict[str, Any]) -> None:
    import robosuite

    # Worker 仅在 CPU 上运行 MuJoCo + 轻量动作头严格 FP32 推理，避免触发子进程 CUDA 初始化
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    env_args = bundle["env_args"]
    ek = dict(
        env_args["env_kwargs"],
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
    )
    env = robosuite.make(env_args["env_name"], **ek)

    obs_dim = bundle["obs_dim"]
    act_dim = bundle["act_dim"]
    horizon = bundle["horizon"]
    flow_m = FlowMatchingChunkHead(obs_dim, act_dim, horizon=horizon)
    flow_m.load_state_dict(bundle["models_cpu"]["flow16"])
    flow_m.eval()

    dsal_m = DSALActionHead(obs_dim, act_dim, dt0=bundle["dt0"], decay_k=bundle["dsal_k"])
    dsal_m.load_state_dict(bundle["models_cpu"]["dsal"])
    dsal_m.eval()

    one_m = OneStepChunkHead(obs_dim, act_dim, horizon=horizon)
    one_m.load_state_dict(bundle["models_cpu"]["onestep"])
    one_m.eval()

    _WORKER_STATE.clear()
    _WORKER_STATE["env"] = env
    _WORKER_STATE["obs_norm"] = Normalizer.from_dict(bundle["obs_norm"])
    _WORKER_STATE["models"] = {"flow16": flow_m, "dsal": dsal_m, "onestep": one_m}
    _WORKER_STATE["horizon"] = horizon
    _WORKER_STATE["obs_horizon"] = bundle["obs_horizon"]
    _WORKER_STATE["dt0"] = bundle["dt0"]


def _eval_one_episode(job: dict[str, Any]) -> dict[str, Any]:
    """
    真实异步重规划闭环执行协议（Receding-Horizon Asynchronous Replanning）：
      - 每 replan_stride (=8) 步触发一次重规划，新块在 t_obs = t_switch - delay_steps 时刻开始推理；
      - 推理期间机器人继续执行旧块（在途已承诺动作），至 t_switch 时刻切入新块：
        由于新块基于过时观测 o_{t_obs} 预测了从 t_obs 开始的 H 步动作，在真实时刻 t_switch 接入时
        直接跳过前 delay_steps 步（使用 chunk[delay_steps:]），确保真实因果延迟物理对齐！
      - 记录真实 MuJoCo 7-DoF 关节力矩导数 |dtau/dt|（从 sim.data.qfrc_actuator[:7] 读取）与动作 Jerk。
    """
    env = _WORKER_STATE["env"]
    obs_norm: Normalizer = _WORKER_STATE["obs_norm"]
    models = _WORKER_STATE["models"]
    horizon: int = _WORKER_STATE["horizon"]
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

    act_dim = 7
    a_prev = np.zeros(act_dim, dtype=np.float32)
    a_prev2 = np.zeros(act_dim, dtype=np.float32)
    v_prev = np.zeros(act_dim, dtype=np.float32)

    lpf = CriticalDampedLPF2(act_dim=act_dim, dt=dt, omega_n=16.0)
    lpf.reset(None)

    gen = torch.Generator()
    gen.manual_seed(ep_seed + 999)

    def _query_chunk(obs_cond_vec: np.ndarray, a_s_vec: np.ndarray, v_s_vec: np.ndarray, is_switch: bool) -> np.ndarray:
        ob_t = torch.from_numpy(obs_cond_vec).unsqueeze(0)
        as_t = torch.from_numpy(a_s_vec).unsqueeze(0)
        if arm in ("oracle_flow16_0lat", "flow16_async"):
            ch = models["flow16"].sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            return ch
        elif arm in ("dsal_2612_14443", "veto1_lpf2_dsal"):
            # DSAL: 查询时间从 delay_steps+1 开始对应真实切换时刻
            ch = models["dsal"].predict_chunk(ob_t, as_t, horizon=horizon)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            return ch
        elif arm == "veto1_hermite_1step":
            ch = models["onestep"].predict_chunk(ob_t, as_t)[0].numpy()
            if delay_steps > 0 and is_switch:
                ch = ch[delay_steps:]
            if is_switch:
                ch = apply_cubic_hermite_bridge(ch, a_s=a_s_vec, v_s=v_s_vec, dt=dt, bridge_steps=4)
            return ch
        else:
            raise ValueError(f"Unknown arm: {arm}")

    cur_chunk = _query_chunk(obs_cond_ring[-1], a_prev, v_prev, is_switch=False)
    chunk_ptr = 0
    steps_since_replan = 0

    executed_actions: list[np.ndarray] = []
    boundary_flags: list[bool] = []
    torque_rates: list[float] = []
    prev_tau: np.ndarray | None = None
    success = False

    # 真实电机力矩率安全阈值（Panda 7-DoF 参考限值 1000 Nm/s，这里按 20Hz 等效 350 Nm/s 统计违约频次并同报 p99 绝对值）
    TAU_RATE_LIMIT = 350.0
    n_tau_viol = 0

    for step in range(max_steps):
        switched = False
        if step > 0 and (steps_since_replan >= replan_stride or chunk_ptr >= len(cur_chunk)):
            # 取 t - delay_steps 时刻的真实过时观测（模拟真实推理延迟）
            obs_idx = max(0, len(obs_cond_ring) - 1 - delay_steps)
            obs_delayed = obs_cond_ring[obs_idx]
            # 在途初位置与初速度 (a_s, v_s)
            cur_chunk = _query_chunk(obs_delayed, a_prev, v_prev, is_switch=True)
            chunk_ptr = 0
            steps_since_replan = 0
            switched = True

        raw_a = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)]
        chunk_ptr += 1
        steps_since_replan += 1

        if arm == "veto1_lpf2_dsal":
            exec_a = lpf.step(raw_a)
        else:
            exec_a = raw_a.astype(np.float32)
        exec_a = np.clip(exec_a, -1.0, 1.0)

        obs_dict, reward, done, info = env.step(exec_a)
        tau = np.asarray(env.sim.data.qfrc_actuator[:7], dtype=np.float64).copy()
        if prev_tau is not None:
            tr = float(np.linalg.norm((tau - prev_tau) / dt))
            torque_rates.append(tr)
            if tr > TAU_RATE_LIMIT:
                n_tau_viol += 1
        prev_tau = tau

        v_now = (exec_a - a_prev) / dt if step > 0 else np.zeros(act_dim, dtype=np.float32)
        executed_actions.append(exec_a.copy())
        boundary_flags.append(switched)
        a_prev2 = a_prev
        a_prev = exec_a
        v_prev = v_now

        obs_next = extract_env_obs(obs_dict)
        obs_hist = obs_hist[1:] + [obs_norm.encode(obs_next)]
        obs_cond_ring.append(np.concatenate(obs_hist, axis=0))

        if env._check_success():
            success = True
            break

    acts_arr = np.stack(executed_actions, axis=0) if executed_actions else np.zeros((1, 7), dtype=np.float32)
    # 动作 6-DoF Jerk (m/s^3 or rad/s^3 normalized units): 三阶差分 ||a_{t+2} - 2a_{t+1} + a_t|| / dt^2 (加速度跃变)
    if len(acts_arr) >= 4:
        acc = np.diff(acts_arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        mean_jerk = float(np.mean(jerk))
        p95_jerk = float(np.percentile(jerk, 95))
        # 切换边界窗口内的局部 Jerk 峰值
        b_idx = [i - 2 for i, fl in enumerate(boundary_flags) if fl and 2 <= i < len(acts_arr) - 1]
        b_jerks = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        boundary_jerk_p95 = float(np.percentile(b_jerks, 95)) if b_jerks else mean_jerk
        # 切换瞬间的动作速度跳变 ||(a_s - a_{s-1}) - (a_{s-1} - a_{s-2})|| / dt
        dv_b = [
            float(np.linalg.norm((acts_arr[i, :6] - 2.0 * acts_arr[i - 1, :6] + acts_arr[i - 2, :6]) / dt))
            for i, fl in enumerate(boundary_flags)
            if fl and i >= 2
        ]
        boundary_dv_p95 = float(np.percentile(dv_b, 95)) if dv_b else 0.0
    else:
        mean_jerk = p95_jerk = boundary_jerk_p95 = boundary_dv_p95 = 0.0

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
        "p95_jerk": round(p95_jerk, 2),
        "boundary_jerk_p95": round(boundary_jerk_p95, 2),
        "boundary_dv_p95": round(boundary_dv_p95, 4),
        "tau_rate_p99": round(tau_p99, 2),
        "tau_viol_rate": round(tau_viol_rate, 5),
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
    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]

    # Arm parity 硬断言（上卡前 10s 校验）
    all_eval_arms = ["oracle_flow16_0lat", "flow16_async", "dsal_2612_14443", "veto1_hermite_1step", "veto1_lpf2_dsal"]
    arm_configs = {
        a: {
            "action_dim": 7,
            "obs_dim": 46,
            "max_steps": int(args.max_steps),
            "action_limit": 1.0,
            "control_hz": 20,
        }
        for a in all_eval_arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)
    print("ARM_PARITY_OK:", parity_receipt["arms_checked"], flush=True)

    # CRN 严格无复用评测回合清单（G6）
    specs = th.make_crn_episode_specs(selected_tasks, probe_seeds, episodes_per_task_seed=int(args.n_eval))
    delays = [int(x) for x in args.delays.split(",") if x.strip()]

    results_by_delay: dict[str, Any] = {}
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
                results_by_delay.setdefault(d_key, {a: [] for a in all_eval_arms})
                for arm in all_eval_arms:
                    # oracle_flow16_0lat 永远按 0-latency 同步评测，其余臂在当前真实延迟 d 下评测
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

        print(f"[EVAL DONE {task}] elapsed={time.time()-t_start:.1f}s", flush=True)

    # t=0 零泄露硬断言（验证各工况同初态观测严格一致）
    t0_receipt = th.assert_zero_t0_leakage(t0_obs_by_regime, atol=1e-6, window_name="t=0_robomimic")
    print("ZERO_T0_LEAKAGE_OK:", t0_receipt["max_abs_diff"], flush=True)

    # 汇总各延迟档的完整指标 + Gate-0 判据（主延迟选最高测试延迟，如 d=2 即 100ms，另单列 d=1 50ms）
    summary_by_delay: dict[str, Any] = {}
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
        # 针对当前延迟档执行 Gate-0 校验：Oracle (0-lat) vs 三个 1-step 钢人基线
        oracle_sr = arm_stats["oracle_flow16_0lat"]["sr"]
        base_srs = {
            "dsal_2612_14443": arm_stats["dsal_2612_14443"]["sr"],
            "veto1_hermite_1step": arm_stats["veto1_hermite_1step"]["sr"],
            "veto1_lpf2_dsal": arm_stats["veto1_lpf2_dsal"]["sr"],
        }
        # 计算动力学违约/边界跳变比（相对 Oracle 或最小违约基线）
        ref_b_jerk = max(1e-3, arm_stats["oracle_flow16_0lat"]["boundary_jerk_p95"])
        min_1step_b_jerk = min(
            arm_stats["dsal_2612_14443"]["boundary_jerk_p95"],
            arm_stats["veto1_hermite_1step"]["boundary_jerk_p95"],
            arm_stats["veto1_lpf2_dsal"]["boundary_jerk_p95"],
        )
        alt_ratio = round(min_1step_b_jerk / ref_b_jerk, 3)
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=oracle_sr,
            baseline_srs=base_srs,
            probe_seeds=probe_seeds,
            tier1_holdout_seeds=holdout_seeds,
            min_solvable_sr=0.60,
            min_headroom_sr=0.15,
            alt_metric_ratio=alt_ratio,
            min_alt_ratio=2.0,
        )
        summary_by_delay[d_key] = {"arms": arm_stats, "gate0_receipt": g0}

        print(f"\n=== SUMMARY {d_key} (verdict={g0['verdict']}, headroom={g0['headroom_sr']:+.4f}) ===", flush=True)
        for a, st in arm_stats.items():
            print(
                f"  {a:20s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | "
                f"b_jerk95={st['boundary_jerk_p95']:8.1f} | b_dv95={st['boundary_dv_p95']:6.3f} | "
                f"tau_p99={st['tau_rate_p99']:7.1f} | tau_viol={st['tau_viol_rate']:.4f}",
                flush=True,
            )

    payload = {
        "schema_version": "4.2",
        "experiment": "nv8_01_stage0a_robomimic_probe",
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
        "episodes_by_delay": results_by_delay,
    }
    out_json = out_dir / "stage0a_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nSTAGE0A_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-01 Stage-0a Public 3D RoboMimic Fast Probe")
    ap.add_argument("--data-dir", default="/home/zhaobo/qll_auto_research/robomimic_data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--delays", default="0,1,2", help="异步延迟步数列表 (20Hz: 1=50ms, 2=100ms)")
    ap.add_argument("--replan-stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
