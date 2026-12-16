#!/usr/bin/env python3
"""
NV9-01 (Moreau-DSAL) Stage-0a Public 3D Rigid-Contact Probe (ManiSkill3 PegInsertionSide-v1)
==========================================================================================
严格遵守 Auto-Research v4.2 门禁：
  1. 100% 公开标准 3D 刚性接触基准（ManiSkill3 PegInsertionSide-v1, PhysX 3mm 间隙刚性插孔,
     pd_ee_delta_pose 7-DoF），严禁手搓玩具 XML，禁用 RoboDojo；
  2. 严格同物理 GPU、torch.float32（allow_tf32=False）、基模无关轻量动作头（<5M 参数）；
  3. 正面硬刚 5 臂（仅训练 3 个同量级检查点 ~1.1M params，零额外算力损耗）：
     - oracle_flow16      : 16-step Conditional Flow Matching 高带宽参考上界（核验 oracle_sr >= 0.60）
     - dsal_2612_14443    : DSAL (arXiv:2612.14443) 精确闭式一阶各向同性收缩 ODE (k=6.0)
     - veto1_hermite_1step: 生死关 Veto-1a (1-Step Action Chunking + C1 三次 Hermite 样条桥接 2608.01265)
     - veto1_lpf2_dsal    : 生死关 Veto-1b (DSAL + 10 行二阶临界阻尼低通滤波 zeta=1.0, omega_n=14.0)
     - veto1_scurve_1step : 生死关 Veto-1c (1-Step + Ruckig 式三阶加加速度/加速度硬限幅运动学 S-Curve)
  4. 四维防 Slowness Hack 真实物理遥测（闭环 SR x Episode Duration x 无量纲平滑度 LDLJ/自由空间 Jerk
     x PhysX 真实刚体接触冲击力 F_impact / F_peak / 过载违约率），并强制通过 tier1_harness 三项硬断言：
     assert_zero_t0_leakage / assert_arm_parity / evaluate_gate0_probe。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import h5py
import mani_skill.envs  # noqa: F401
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


# ---------------------------------------------------------------------------
# 1. ManiSkill3 官方重放演示加载与归一化
# ---------------------------------------------------------------------------
class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def load_maniskill_state_demos(h5_path: str, max_demos: int = 250) -> list[dict[str, np.ndarray]]:
    """读取 ManiSkill3 replay_trajectory 生成的 state + pd_ee_delta_pose 官方演示。"""
    demos: list[dict[str, np.ndarray]] = []
    with h5py.File(h5_path, "r") as f:
        traj_keys = sorted(
            [k for k in f.keys() if k.startswith("traj_")],
            key=lambda s: int(s.split("_")[1]),
        )
        for tk in traj_keys[:max_demos]:
            g = f[tk]
            obs = np.asarray(g["obs"][:], dtype=np.float32)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            # replay_trajectory 的 obs 长度通常为 T+1，actions 长度为 T
            T = min(len(acts), len(obs) - 1 if len(obs) > len(acts) else len(obs))
            if T < 8:
                continue
            demos.append(
                {
                    "traj_key": tk,
                    "obs": obs[:T],
                    "actions": np.clip(acts[:T], -1.0, 1.0),
                }
            )
    if not demos:
        raise RuntimeError(f"未从 {h5_path} 加载到有效演示轨迹")
    return demos


def build_training_windows(
    demos: list[dict[str, np.ndarray]],
    obs_horizon: int = 2,
    pred_horizon: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Normalizer]:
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


# ---------------------------------------------------------------------------
# 2. 同量级 (<5M) 基模无关动作头（严格 FP32）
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
    """Oracle: 16-step Conditional Flow Matching Action Head (~1.2M params)."""

    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
        self.time_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + horizon * act_dim + 64, hidden)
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
    DSAL (arXiv:2612.14443) 精确闭式一阶各向同性收缩 ODE 复现 (~1.1M params):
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
        B, Q = tau.shape
        c_h = F.silu(self.cond_proj(torch.cat([obs_cond, a_s], dim=-1)))
        t_emb = self.tau_emb(tau.reshape(-1) / self.dt0).reshape(B, Q, -1)
        t_h = F.silu(self.tau_proj(t_emb))
        h = c_h.unsqueeze(1) + t_h
        for blk in self.blocks:
            h = blk(h)
        r_theta = self.out_proj(self.out_norm(h))
        scale = (tau / self.dt0).unsqueeze(-1)
        return a_s.unsqueeze(1) + scale * r_theta

    @torch.no_grad()
    def predict_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor, horizon: int = 16) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = torch.arange(1, horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0
        taus = taus.unsqueeze(0).expand(B, -1)
        return torch.clamp(self.forward_queries(obs_cond, a_s, taus), -1.0, 1.0)


class OneStepChunkHead(nn.Module):
    """标准 1-Step Action Chunking Head（用于 Veto-1 Hermite 与 S-Curve 钢人基线，~1.1M params）。"""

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
# 3. 经典 10 行 Veto-1 过滤器：Cubic Hermite / LPF2 / Ruckig 式三阶 S-Curve
# ---------------------------------------------------------------------------
def apply_cubic_hermite_bridge(
    new_chunk: np.ndarray,
    a_s: np.ndarray,
    v_s: np.ndarray,
    dt: float = 0.05,
    bridge_steps: int = 4,
) -> np.ndarray:
    """Veto-1a: 匹配在途 (a_s, v_s) 与新块第 bridge_steps 步位置/速度的解析三次 Hermite C1 样条桥接。"""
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


class CriticalDampedLPF2:
    """Veto-1b: 经典二阶临界阻尼低通滤波器（zeta=1.0，自然频率 omega_n）。"""

    def __init__(self, act_dim: int = 7, dt: float = 0.05, omega_n: float = 14.0):
        self.dt = float(dt)
        self.omega_n = float(omega_n)
        self.pos = np.zeros(act_dim, dtype=np.float64)
        self.vel = np.zeros(act_dim, dtype=np.float64)
        self.initialized = False

    def reset(self) -> None:
        self.pos[:] = 0.0
        self.vel[:] = 0.0
        self.initialized = False

    def step(self, target: np.ndarray) -> np.ndarray:
        tgt = target.astype(np.float64)
        if not self.initialized:
            self.pos = tgt.copy()
            self.vel[:] = 0.0
            self.initialized = True
            return target.copy()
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


class JerkLimitedSCurveFilter:
    """Veto-1c: Ruckig 式三阶加加速度/加速度硬限幅在线运动学平滑器（测试接触穿透过冲）。"""

    def __init__(self, act_dim: int = 7, dt: float = 0.05, v_max: float = 8.0, a_max: float = 60.0, j_max: float = 400.0):
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.j_max = float(j_max)
        self.p = np.zeros(act_dim, dtype=np.float64)
        self.v = np.zeros(act_dim, dtype=np.float64)
        self.a = np.zeros(act_dim, dtype=np.float64)
        self.initialized = False

    def reset(self) -> None:
        self.p[:] = 0.0
        self.v[:] = 0.0
        self.a[:] = 0.0
        self.initialized = False

    def step(self, target: np.ndarray) -> np.ndarray:
        tgt = target.astype(np.float64)
        if not self.initialized:
            self.p = tgt.copy()
            self.v[:] = 0.0
            self.a[:] = 0.0
            self.initialized = True
            return target.copy()
        n_sub = 4
        h = self.dt / n_sub
        kp, kd, ka = 180.0, 26.0, 4.0
        p = self.p[:6].copy()
        v = self.v[:6].copy()
        a = self.a[:6].copy()
        u = tgt[:6]
        for _ in range(n_sub):
            a_des = np.clip(kp * (u - p) - kd * v, -self.a_max, self.a_max)
            j = np.clip(ka * (a_des - a) / max(h, 1e-4), -self.j_max, self.j_max)
            a = np.clip(a + h * j, -self.a_max, self.a_max)
            v = np.clip(v + h * a, -self.v_max, self.v_max)
            p = np.clip(p + h * v, -1.0, 1.0)
        self.p[:6], self.v[:6], self.a[:6] = p, v, a
        self.p[6] = tgt[6]
        return self.p.astype(np.float32).copy()


# ---------------------------------------------------------------------------
# 4. 严格 FP32 训练逻辑
# ---------------------------------------------------------------------------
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


def train_models(
    demos: list[dict[str, np.ndarray]],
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
    obs_cond, prev_act, chunks, masks, obs_norm = build_training_windows(
        demos, obs_horizon=obs_horizon, pred_horizon=horizon
    )
    N, obs_dim = obs_cond.shape
    act_dim = chunks.shape[-1]

    obs_t = torch.from_numpy(obs_cond).to(device=device, dtype=torch.float32)
    prev_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)
    chunk_t = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(masks).to(device=device, dtype=torch.float32)
    gamma_nodes_t = torch.cat([prev_t.unsqueeze(1), chunk_t], dim=1)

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
        for _ in range(epochs):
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
                elif kind == "dsal":
                    gn = gamma_nodes_t[idx]
                    pert_mask = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.15 * pert_mask
                    delta[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    eff_delta = a_s_in - pa
                    Q = 16
                    valid_len = mk.sum(dim=1, keepdim=True).clamp_min(1.0)
                    u_rand = torch.rand((B, Q), device=device, dtype=torch.float32, generator=g)
                    taus = (0.1 + (valid_len - 0.1) * u_rand) * dt0
                    gamma_tau = eval_piecewise_linear_gamma(gn, taus, dt0)
                    a_star = gamma_tau + torch.exp(-dsal_k * taus).unsqueeze(-1) * eff_delta.unsqueeze(1)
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
        return model.eval(), {"params": int(n_params), "train_sec": round(time.time() - t0, 2), "final_loss": round(last_loss, 6)}

    flow_m, flow_info = _train_one(FlowMatchingChunkHead(obs_dim, act_dim, horizon=horizon), "flow16")
    dsal_m, dsal_info = _train_one(DSALActionHead(obs_dim, act_dim, dt0=dt0, decay_k=dsal_k), "dsal")
    one_m, one_info = _train_one(OneStepChunkHead(obs_dim, act_dim, horizon=horizon), "onestep")

    def _bench_ms(fn, n_warm: int = 30, n_runs: int = 200) -> float:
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
    lat_flow16 = _bench_ms(lambda: flow_m.sample(ob1, n_steps=16))
    lat_dsal = _bench_ms(lambda: dsal_m.predict_chunk(ob1, pa1, horizon=horizon))
    lat_onestep = _bench_ms(lambda: one_m.predict_chunk(ob1, pa1))

    print(
        f"[TRAIN PegInsertionSide-v1] N={N}, obs_dim={obs_dim} | "
        f"flow16: {flow_info['final_loss']:.5f} ({flow_info['train_sec']}s, {lat_flow16:.3f}ms) | "
        f"dsal: {dsal_info['final_loss']:.5f} ({dsal_info['train_sec']}s, {lat_dsal:.3f}ms) | "
        f"1step: {one_info['final_loss']:.5f} ({one_info['train_sec']}s, {lat_onestep:.3f}ms)",
        flush=True,
    )
    return {
        "obs_norm": obs_norm,
        "obs_dim": int(obs_dim),
        "act_dim": int(act_dim),
        "models": {"flow16": flow_m, "dsal": dsal_m, "onestep": one_m},
        "train_info": {
            "flow16": {**flow_info, "latency_ms_gpu": lat_flow16},
            "dsal": {**dsal_info, "latency_ms_gpu": lat_dsal},
            "onestep": {**one_info, "latency_ms_gpu": lat_onestep},
        },
    }


# ---------------------------------------------------------------------------
# 5. 物理接触遥测评测（PhysX 真实刚体接触力 + 自由空间/接触相分解 + LDLJ）
# ---------------------------------------------------------------------------
def compute_ldlj(tcp_positions: np.ndarray, dt: float) -> float:
    """时间归一化 Log Dimensionless Jerk (防 Slowness Hack 标准生物力学平滑度，越接近 0 越平滑)。"""
    if len(tcp_positions) < 5:
        return 0.0
    vel = np.diff(tcp_positions, axis=0) / dt
    v_peak = float(np.max(np.linalg.norm(vel, axis=-1)))
    if v_peak < 1e-4:
        return 0.0
    jerk = np.diff(tcp_positions, n=3, axis=0) / (dt ** 3)
    T = float(len(tcp_positions) - 1) * dt
    integral_j2 = float(np.sum(np.sum(jerk ** 2, axis=-1)) * dt)
    dlj = (T ** 3 / (v_peak ** 2)) * integral_j2
    return float(-math.log(max(dlj, 1e-9)))


def eval_arm_on_specs(
    env: gym.Env,
    arm: str,
    specs: list[dict[str, Any]],
    models: dict[str, nn.Module],
    obs_norm: Normalizer,
    device: torch.device,
    horizon: int,
    obs_horizon: int,
    replan_stride: int,
    delay_steps: int,
    max_steps: int,
    dt: float,
    lpf_omega: float,
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    u = env.unwrapped
    FORCE_VIOL_N = 30.0
    CONTACT_THRESH_N = 1.0

    for sp in specs:
        ep_seed = int(sp["ep_seed"])
        obs_raw_t, _ = env.reset(seed=ep_seed)
        obs_raw = obs_raw_t[0].detach().cpu().numpy().astype(np.float32) if torch.is_tensor(obs_raw_t) else np.asarray(obs_raw_t, dtype=np.float32).reshape(-1)

        obs_hist = [obs_norm.encode(obs_raw) for _ in range(obs_horizon)]
        obs_ring = [np.concatenate(obs_hist, axis=0)]

        act_dim = 7
        a_prev = np.zeros(act_dim, dtype=np.float32)
        v_prev = np.zeros(act_dim, dtype=np.float32)
        lpf = CriticalDampedLPF2(act_dim=act_dim, dt=dt, omega_n=lpf_omega)
        scurve = JerkLimitedSCurveFilter(act_dim=act_dim, dt=dt)
        lpf.reset()
        scurve.reset()

        gen = torch.Generator(device=device)
        gen.manual_seed(ep_seed + 777)

        def _query(obs_c: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, is_switch: bool) -> np.ndarray:
            ob_t = torch.from_numpy(obs_c).unsqueeze(0).to(device=device, dtype=torch.float32)
            as_t = torch.from_numpy(a_s).unsqueeze(0).to(device=device, dtype=torch.float32)
            if arm == "oracle_flow16":
                ch = models["flow16"].sample(ob_t, n_steps=16, generator=gen)[0].detach().cpu().numpy()
                return ch[delay_steps:] if (delay_steps > 0 and is_switch) else ch
            if arm in ("dsal_2612_14443", "veto1_lpf2_dsal", "veto1_dsal_velcap"):
                ch = models["dsal"].predict_chunk(ob_t, as_t, horizon=horizon)[0].detach().cpu().numpy()
                return ch[delay_steps:] if (delay_steps > 0 and is_switch) else ch
            if arm == "veto1_hermite_1step":
                ch = models["onestep"].predict_chunk(ob_t, as_t)[0].detach().cpu().numpy()
                if delay_steps > 0 and is_switch:
                    ch = ch[delay_steps:]
                if is_switch:
                    ch = apply_cubic_hermite_bridge(ch, a_s=a_s, v_s=v_s, dt=dt, bridge_steps=4)
                return ch
            if arm == "veto1_scurve_1step":
                ch = models["onestep"].predict_chunk(ob_t, as_t)[0].detach().cpu().numpy()
                return ch[delay_steps:] if (delay_steps > 0 and is_switch) else ch
            raise ValueError(f"Unknown arm: {arm}")

        cur_chunk = _query(obs_ring[-1], a_prev, v_prev, is_switch=False)
        ptr = 0
        since_replan = 0

        exec_acts: list[np.ndarray] = []
        tcp_pts: list[np.ndarray] = []
        forces: list[float] = []
        in_contacts: list[bool] = []
        impact_forces: list[float] = []
        onset_countdown = 0
        prev_in_contact = False
        success = False

        for step in range(max_steps):
            if step > 0 and (since_replan >= replan_stride or ptr >= len(cur_chunk)):
                obs_idx = max(0, len(obs_ring) - 1 - delay_steps)
                cur_chunk = _query(obs_ring[obs_idx], a_prev, v_prev, is_switch=True)
                ptr = 0
                since_replan = 0

            raw_a = cur_chunk[min(ptr, len(cur_chunk) - 1)]
            ptr += 1
            since_replan += 1

            if arm == "veto1_lpf2_dsal":
                exec_a = lpf.step(raw_a)
            elif arm == "veto1_scurve_1step":
                exec_a = scurve.step(raw_a)
            elif arm == "veto1_dsal_velcap":
                # NV4-12 墓碑强制 Veto-1: 1 行恒定速度幅值上限（防止靠隐性限速骗低冲击力）
                exec_a = raw_a.astype(np.float32).copy()
                exec_a[:3] = np.clip(exec_a[:3], -0.45, 0.45)
            else:
                exec_a = raw_a.astype(np.float32)
            exec_a = np.clip(exec_a, -1.0, 1.0)

            obs_next_t, _, terminated, truncated, info = env.step(exec_a)
            f_pb = u.scene.get_pairwise_contact_forces(u.peg, u.box)
            f_mag = float(torch.linalg.norm(f_pb).item())
            c_now = f_mag > CONTACT_THRESH_N
            if c_now and not prev_in_contact:
                onset_countdown = 5
            if onset_countdown > 0:
                impact_forces.append(f_mag)
                onset_countdown -= 1
            prev_in_contact = c_now

            forces.append(f_mag)
            in_contacts.append(c_now)
            tcp_p = u.agent.tcp.pose.p[0].detach().cpu().numpy().astype(np.float64)
            tcp_pts.append(tcp_p)

            v_now = (exec_a - a_prev) / dt if step > 0 else np.zeros(act_dim, dtype=np.float32)
            exec_acts.append(exec_a.copy())
            a_prev = exec_a
            v_prev = v_now

            obs_next = obs_next_t[0].detach().cpu().numpy().astype(np.float32) if torch.is_tensor(obs_next_t) else np.asarray(obs_next_t, dtype=np.float32).reshape(-1)
            obs_hist = obs_hist[1:] + [obs_norm.encode(obs_next)]
            obs_ring.append(np.concatenate(obs_hist, axis=0))

            succ_flag = bool(info["success"].item() if torch.is_tensor(info.get("success")) else info.get("success", False))
            if succ_flag:
                success = True
                break
            term_flag = bool(terminated.item() if torch.is_tensor(terminated) else terminated)
            trunc_flag = bool(truncated.item() if torch.is_tensor(truncated) else truncated)
            if term_flag or trunc_flag:
                break

        acts_arr = np.stack(exec_acts, axis=0) if exec_acts else np.zeros((1, 7), dtype=np.float32)
        tcp_arr = np.stack(tcp_pts, axis=0) if tcp_pts else np.zeros((1, 3), dtype=np.float64)
        ldlj = compute_ldlj(tcp_arr, dt)
        if len(acts_arr) >= 4:
            jerk_seq = np.linalg.norm(np.diff(acts_arr[:, :6], n=3, axis=0) / (dt ** 3), axis=-1)
            c_mask = np.asarray(in_contacts[3:], dtype=bool)
            fs_jerks = jerk_seq[~c_mask] if np.any(~c_mask) else jerk_seq
            ct_jerks = jerk_seq[c_mask] if np.any(c_mask) else np.array([0.0])
            free_jerk_p95 = float(np.percentile(fs_jerks, 95))
            contact_jerk_p95 = float(np.percentile(ct_jerks, 95))
            all_jerk_p95 = float(np.percentile(jerk_seq, 95))
        else:
            free_jerk_p95 = contact_jerk_p95 = all_jerk_p95 = 0.0

        f_arr = np.asarray(forces, dtype=np.float64)
        c_forces = f_arr[np.asarray(in_contacts, dtype=bool)]
        f_peak = float(np.max(f_arr)) if len(f_arr) else 0.0
        f_impact_peak = float(np.max(impact_forces)) if impact_forces else 0.0
        f_p95 = float(np.percentile(c_forces, 95)) if len(c_forces) else 0.0
        f_viol_rate = float(np.mean(c_forces > FORCE_VIOL_N)) if len(c_forces) else 0.0

        episodes.append(
            {
                **sp,
                "arm": arm,
                "delay_steps": int(delay_steps),
                "success": bool(success),
                "steps": len(exec_acts),
                "f_peak_n": round(f_peak, 3),
                "f_impact_peak_n": round(f_impact_peak, 3),
                "f_contact_p95_n": round(f_p95, 3),
                "f_viol_rate_30n": round(f_viol_rate, 5),
                "free_space_jerk_p95": round(free_jerk_p95, 2),
                "contact_jerk_p95": round(contact_jerk_p95, 2),
                "all_jerk_p95": round(all_jerk_p95, 2),
                "ldlj": round(ldlj, 3),
                "contact_steps": int(sum(in_contacts)),
            }
        )
    return episodes


def run_probe(args: argparse.Namespace) -> int:
    t_start = time.time()
    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]
    fp_info = th.enforce_strict_fp32(seed=int(args.probe_seed), deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    demos = load_maniskill_state_demos(args.demo_h5, max_demos=int(args.max_demos))
    obs_dim_single = int(demos[0]["obs"].shape[-1])
    act_dim = int(demos[0]["actions"].shape[-1])
    obs_dim_cond = obs_dim_single * int(args.obs_horizon)
    dt0 = 0.05

    arms = [
        "oracle_flow16",
        "dsal_2612_14443",
        "veto1_hermite_1step",
        "veto1_lpf2_dsal",
        "veto1_scurve_1step",
        "veto1_dsal_velcap",
    ]
    arm_configs = {
        a: {
            "action_dim": act_dim,
            "obs_dim": obs_dim_cond,
            "max_steps": int(args.max_steps),
            "action_limit": [-1.0, 1.0],
            "control_hz": 20,
        }
        for a in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)

    # 断言 1: t=0 零隐物理侧信道泄露校验（两个独立 env 实例在同初态种子下 t=0 观测严格一致）
    env_a = gym.make(
        "PegInsertionSide-v1",
        obs_mode="state",
        control_mode="pd_ee_delta_pose",
        max_episode_steps=int(args.max_steps),
        sim_backend="physx_cpu",
    )
    env_b = gym.make(
        "PegInsertionSide-v1",
        obs_mode="state",
        control_mode="pd_ee_delta_pose",
        max_episode_steps=int(args.max_steps),
        sim_backend="physx_cpu",
    )
    o_a, _ = env_a.reset(seed=900001)
    o_b, _ = env_b.reset(seed=900001)
    arr_a = o_a[0].detach().cpu().numpy() if torch.is_tensor(o_a) else np.asarray(o_a)
    arr_b = o_b[0].detach().cpu().numpy() if torch.is_tensor(o_b) else np.asarray(o_b)
    t0_receipt = th.assert_zero_t0_leakage({"regime_nominal": arr_a, "regime_replica": arr_b}, atol=1e-6)
    env_b.close()
    print(f"[PREFLIGHT OK] parity={parity_receipt['arm_parity_verified']} | t0_leakage_diff={t0_receipt['max_abs_diff']:.2e}", flush=True)

    trained = train_models(
        demos=demos,
        device=device,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        seed=int(args.probe_seed),
        horizon=int(args.horizon),
        obs_horizon=int(args.obs_horizon),
        dt0=dt0,
        dsal_k=float(args.dsal_k),
    )

    specs = th.make_crn_episode_specs(
        tasks=["PegInsertionSide-v1"],
        seeds=probe_seeds,
        episodes_per_task_seed=int(args.n_eval),
        base_offset=200_000,
    )

    delays = [int(x.strip()) for x in args.delays.split(",") if x.strip()]
    summary_by_delay: dict[str, Any] = {}
    episodes_by_delay: dict[str, Any] = {}

    for d_step in delays:
        d_key = f"delay_{d_step}step_{d_step * 50}ms"
        episodes_by_delay[d_key] = {}
        arm_stats: dict[str, Any] = {}
        for arm in arms:
            eps = eval_arm_on_specs(
                env=env_a,
                arm=arm,
                specs=specs,
                models=trained["models"],
                obs_norm=trained["obs_norm"],
                device=device,
                horizon=int(args.horizon),
                obs_horizon=int(args.obs_horizon),
                replan_stride=int(args.replan_stride),
                delay_steps=d_step,
                max_steps=int(args.max_steps),
                dt=dt0,
                lpf_omega=float(args.lpf_omega),
            )
            episodes_by_delay[d_key][arm] = eps
            sr = float(np.mean([e["success"] for e in eps]))
            arm_stats[arm] = {
                "n": len(eps),
                "unique_init_states": len({e["init_state_idx"] for e in eps}),
                "sr": round(sr, 4),
                "sr_pct": round(100.0 * sr, 2),
                "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
                "f_peak_median_n": round(float(np.median([e["f_peak_n"] for e in eps])), 2),
                "f_peak_p90_n": round(float(np.percentile([e["f_peak_n"] for e in eps], 90)), 2),
                "f_impact_median_n": round(float(np.median([e["f_impact_peak_n"] for e in eps])), 2),
                "f_impact_p90_n": round(float(np.percentile([e["f_impact_peak_n"] for e in eps], 90)), 2),
                "f_viol_rate_30n": round(float(np.mean([e["f_viol_rate_30n"] for e in eps])), 4),
                "free_space_jerk_p95": round(float(np.mean([e["free_space_jerk_p95"] for e in eps])), 1),
                "contact_jerk_p95": round(float(np.mean([e["contact_jerk_p95"] for e in eps])), 1),
                "ldlj_mean": round(float(np.mean([e["ldlj"] for e in eps])), 3),
            }

        oracle_sr = arm_stats["oracle_flow16"]["sr"]
        base_srs = {a: arm_stats[a]["sr"] for a in arms if a != "oracle_flow16"}
        ref_f = max(1e-3, arm_stats["oracle_flow16"]["f_impact_p90_n"])
        worst_1step_f = max(arm_stats[a]["f_impact_p90_n"] for a in base_srs)
        alt_ratio = round(worst_1step_f / ref_f, 3)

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
        print(f"\n=== NV9-01 STAGE-0A SUMMARY {d_key} (verdict={g0['verdict']}, headroom={g0['headroom_sr']:+.4f}, f_ratio={alt_ratio:.2f}x) ===", flush=True)
        for a, st in arm_stats.items():
            print(
                f"  {a:20s} | SR={st['sr_pct']:5.1f}% | steps={st['mean_steps']:5.1f} | "
                f"F_imp_p90={st['f_impact_p90_n']:6.1f}N | F_pk_p90={st['f_peak_p90_n']:6.1f}N | "
                f"viol30={st['f_viol_rate_30n']:.3f} | FS_jerk95={st['free_space_jerk_p95']:8.1f} | LDLJ={st['ldlj_mean']:6.2f}",
                flush=True,
            )

    env_a.close()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "4.2",
        "experiment": "nv9_01_moreau_dsal_stage0a_maniskill",
        "benchmark": "ManiSkill3 PegInsertionSide-v1 (pd_ee_delta_pose, PhysX CPU)",
        "fp32_info": fp_info,
        "parity_receipt": parity_receipt,
        "t0_leakage_receipt": t0_receipt,
        "config": vars(args),
        "train_info": trained["train_info"],
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "summary_by_delay": summary_by_delay,
        "episodes_by_delay": episodes_by_delay,
    }
    out_json = out_dir / "stage0a_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV9_01_STAGE0A_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV9-01 Moreau-DSAL Stage-0a ManiSkill3 PegInsertionSide Contact Probe")
    ap.add_argument("--demo-h5", required=True, help="Path to ManiSkill3 state+pd_ee_delta_pose replay HDF5")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--max-demos", type=int, default=250)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--obs-horizon", type=int, default=2)
    ap.add_argument("--replan-stride", type=int, default=8)
    ap.add_argument("--delays", default="0,1", help="异步延迟步数 (20Hz: 0=0ms, 1=50ms)")
    ap.add_argument("--epochs", type=int, default=220)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--dsal-k", type=float, default=6.0)
    ap.add_argument("--lpf-omega", type=float, default=14.0)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
