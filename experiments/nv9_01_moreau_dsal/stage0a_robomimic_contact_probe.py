#!/usr/bin/env python3
"""
NV9-01 (Moreau-DSAL) Stage-0a Public 3D Rigid-Contact Probe (RoboMimic NutAssemblySquare & ToolHang)
====================================================================================================
严格遵守 Auto-Research v4.2 门禁与 NV6-01 / NV4-12 / NV4-11 墓碑排雷要求：
  1. 100% 公开标准 3D 刚性接触插入基准（RoboMimic NutAssemblySquare + ToolHang，20Hz MuJoCo OSC_POSE），
     严禁手搓玩具 XML，禁用 RoboDojo；
  2. 严格同物理 GPU、torch.float32（allow_tf32=False）、基模无关轻量动作头（~1.1M 参数）；
  3. 6 臂正面硬刚（仅训练 3 个同量级检查点）：
     - oracle_flow16      : 16-step Conditional Flow Matching 参考上界（核验 oracle_sr >= 0.60）
     - dsal_2612_14443    : DSAL (arXiv:2612.14443) 精确闭式一阶各向同性收缩 ODE (k=6.0)
     - veto1_hermite_1step: 生死关 Veto-1a (1-Step + C1 三次 Hermite 样条桥接 2608.01265)
     - veto1_lpf2_dsal    : 生死关 Veto-1b (DSAL + 10 行二阶临界阻尼低通滤波 zeta=1.0, omega_n=14.0)
     - veto1_scurve_1step : 生死关 Veto-1c (1-Step + Ruckig 式三阶加加速度硬限幅运动学 S-Curve)
     - veto1_dsal_velcap  : NV4-12 墓碑强制 Veto-1d (DSAL + 1 行恒定速度幅值上限 0.45)
  4. 显式分离“首次撞击峰（NV6-01 核验）”、“持续楔入/卡死接触力”、“自由空间 Jerk”、“时间归一化 LDLJ”
     与“任务耗时（防 Slowness Hack）”，强制通过 tier1_harness 三项硬断言。
"""
from __future__ import annotations

import argparse
import json
import math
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


def _ensure_robosuite_mujoco_compat() -> None:
    """兼容 MuJoCo 4.x 与 robosuite 1.4.x 的枚举与 mj_fullM(m, d, dst) 签名差异（零修改物理语义）。"""
    import mujoco
    import robosuite.utils.binding_utils as bu

    if getattr(bu, "_nv9_mj4_patched", False):
        return
    if not hasattr(mujoco.MjData, "qM"):
        def _qpos_addr(self, name: str):
            jid = self.joint_name2id(name)
            jt = int(self.jnt_type[jid])
            ja = self.jnt_qposadr[jid]
            ndim = 7 if jt == int(mujoco.mjtJoint.mjJNT_FREE) else (4 if jt == int(mujoco.mjtJoint.mjJNT_BALL) else 1)
            return ja if ndim == 1 else (ja, ja + ndim)

        def _qvel_addr(self, name: str):
            jid = self.joint_name2id(name)
            jt = int(self.jnt_type[jid])
            ja = self.jnt_dofadr[jid]
            ndim = 6 if jt == int(mujoco.mjtJoint.mjJNT_FREE) else (3 if jt == int(mujoco.mjtJoint.mjJNT_BALL) else 1)
            return ja if ndim == 1 else (ja, ja + ndim)

        bu.MjModel.get_joint_qpos_addr = _qpos_addr
        bu.MjModel.get_joint_qvel_addr = _qvel_addr
        bu.MjData.qM = property(lambda self: self._data)
        _orig_fullM = mujoco.mj_fullM
        mujoco.mj_fullM = lambda m, a, b: _orig_fullM(m, b, a) if isinstance(b, mujoco.MjData) else _orig_fullM(m, a, b)
    bu._nv9_mj4_patched = True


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
            acts = np.clip(np.asarray(g["actions"][:], dtype=np.float32), -1.0, 1.0)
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
            x = x + dt * self.forward(obs_cond, x, t_val)
        return torch.clamp(x, -1.0, 1.0)


class DSALActionHead(nn.Module):
    """DSAL (arXiv:2612.14443) 精确闭式一阶各向同性收缩 ODE 复现。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512, depth: int = 3, dt0: float = 0.05, decay_k: float = 6.0):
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
        return a_s.unsqueeze(1) + (tau / self.dt0).unsqueeze(-1) * r_theta

    @torch.no_grad()
    def predict_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor, horizon: int = 16) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = (torch.arange(1, horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0).unsqueeze(0).expand(B, -1)
        return torch.clamp(self.forward_queries(obs_cond, a_s, taus), -1.0, 1.0)


class OneStepChunkHead(nn.Module):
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
# 3. 经典 Veto-1 过滤器：Cubic Hermite / LPF2 / S-Curve / 1-line VelCap (NV4-12)
# ---------------------------------------------------------------------------
def apply_cubic_hermite_bridge(new_chunk: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, dt: float = 0.05, bridge_steps: int = 4) -> np.ndarray:
    out = new_chunk.copy()
    B = min(int(bridge_steps), len(out) - 2)
    if B < 2:
        return out
    T_span = float(B) * dt
    p0, m0 = a_s.astype(np.float64), v_s.astype(np.float64) * T_span
    p1 = out[B - 1].astype(np.float64)
    m1 = ((out[B] - out[B - 1]).astype(np.float64) / dt) * T_span
    for k in range(1, B):
        u = float(k) / float(B)
        u2, u3 = u * u, u * u * u
        val = (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1
        out[k - 1, :6] = np.clip(val[:6], -1.0, 1.0).astype(np.float32)
    return out


class CriticalDampedLPF2:
    def __init__(self, act_dim: int = 7, dt: float = 0.05, omega_n: float = 14.0):
        self.dt, self.omega_n = float(dt), float(omega_n)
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
            self.pos, self.vel[:], self.initialized = tgt.copy(), 0.0, True
            return target.copy()
        n_sub = 4
        h = self.dt / n_sub
        w = self.omega_n
        p, v, u = self.pos[:6].copy(), self.vel[:6].copy(), tgt[:6]
        for _ in range(n_sub):
            v = v + h * ((w * w) * (u - p) - (2.0 * w) * v)
            p = p + h * v
        self.pos[:6], self.vel[:6], self.pos[6] = np.clip(p, -1.0, 1.0), v, tgt[6]
        return self.pos.astype(np.float32).copy()


class JerkLimitedSCurveFilter:
    def __init__(self, act_dim: int = 7, dt: float = 0.05, v_max: float = 8.0, a_max: float = 60.0, j_max: float = 400.0):
        self.dt, self.v_max, self.a_max, self.j_max = float(dt), float(v_max), float(a_max), float(j_max)
        self.p = np.zeros(act_dim, dtype=np.float64)
        self.v = np.zeros(act_dim, dtype=np.float64)
        self.a = np.zeros(act_dim, dtype=np.float64)
        self.initialized = False

    def reset(self) -> None:
        self.p[:] = self.v[:] = self.a[:] = 0.0
        self.initialized = False

    def step(self, target: np.ndarray) -> np.ndarray:
        tgt = target.astype(np.float64)
        if not self.initialized:
            self.p, self.v[:], self.a[:], self.initialized = tgt.copy(), 0.0, 0.0, True
            return target.copy()
        n_sub = 4
        h = self.dt / n_sub
        p, v, a, u = self.p[:6].copy(), self.v[:6].copy(), self.a[:6].copy(), tgt[:6]
        for _ in range(n_sub):
            a_des = np.clip(180.0 * (u - p) - 26.0 * v, -self.a_max, self.a_max)
            j = np.clip(4.0 * (a_des - a) / max(h, 1e-4), -self.j_max, self.j_max)
            a = np.clip(a + h * j, -self.a_max, self.a_max)
            v = np.clip(v + h * a, -self.v_max, self.v_max)
            p = np.clip(p + h * v, -1.0, 1.0)
        self.p[:6], self.v[:6], self.a[:6], self.p[6] = p, v, a, tgt[6]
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

    def _bench_ms(fn, n_warm: int = 20, n_runs: int = 120) -> float:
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
# 5. MuJoCo 刚性接触力精确抽取 + 自由空间/撞击/楔入分相遥测
# ---------------------------------------------------------------------------
def extract_rigid_insertion_contact_forces(env: Any) -> tuple[float, float, float]:
    """
    通过 mujoco.mj_contactForce 提取真实的刚体插入接触力（排除静态桌面支撑），
    返回 (total_contact_force_N, max_normal_force_N, max_tangent_force_N)。
    重点追踪 nut/peg/frame/stand/tool 之间的刚体交互接触。
    """
    import mujoco

    model = env.sim.model._model
    data = env.sim.data._data
    f6 = np.zeros(6, dtype=np.float64)
    total_f = 0.0
    max_fn = 0.0
    max_ft = 0.0
    for i in range(int(data.ncon)):
        con = data.contact[i]
        g1 = env.sim.model.geom_id2name(int(con.geom1)) or ""
        g2 = env.sim.model.geom_id2name(int(con.geom2)) or ""
        pair = f"{g1}|{g2}".lower()
        # 排除物体静置桌面、底座固定与夹爪内部静态接触，专注目标插入/刚性碰撞接触
        if "table" in pair or "floor" in pair:
            continue
        is_insertion_pair = (
            ("peg" in pair and ("nut" in pair or "gripper" in pair))
            or ("stand" in pair and ("frame" in pair or "tool" in pair))
            or ("frame" in pair and "tool" in pair)
            or ("nut" in pair and "peg" in pair)
        )
        if not is_insertion_pair:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        fn = abs(float(f6[0]))
        ft = math.hypot(float(f6[1]), float(f6[2]))
        fmag = math.hypot(fn, ft)
        total_f += fmag
        if fn > max_fn:
            max_fn = fn
        if ft > max_ft:
            max_ft = ft
    return total_f, max_fn, max_ft


def compute_ldlj(eef_positions: np.ndarray, dt: float) -> float:
    if len(eef_positions) < 5:
        return 0.0
    vel = np.diff(eef_positions, axis=0) / dt
    v_peak = float(np.max(np.linalg.norm(vel, axis=-1)))
    if v_peak < 1e-4:
        return 0.0
    jerk = np.diff(eef_positions, n=3, axis=0) / (dt ** 3)
    T = float(len(eef_positions) - 1) * dt
    dlj = (T ** 3 / (v_peak ** 2)) * float(np.sum(np.sum(jerk ** 2, axis=-1)) * dt)
    return float(-math.log(max(dlj, 1e-9)))


def eval_task_arms(
    bundle: dict[str, Any],
    arms: list[str],
    specs: list[dict[str, Any]],
    replan_stride: int,
    delay_steps: int,
    max_steps: int,
    lpf_omega: float,
    velcap: float,
) -> dict[str, list[dict[str, Any]]]:
    import robosuite

    _ensure_robosuite_mujoco_compat()
    env_args = bundle["env_args"]
    ek = dict(
        env_args["env_kwargs"],
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
    )
    env = robosuite.make(env_args["env_name"], **ek)
    obs_norm = Normalizer.from_dict(bundle["obs_norm"])
    obs_dim, act_dim, horizon = bundle["obs_dim"], bundle["act_dim"], bundle["horizon"]
    obs_horizon, dt = bundle["obs_horizon"], bundle["dt0"]

    flow_m = FlowMatchingChunkHead(obs_dim, act_dim, horizon=horizon)
    flow_m.load_state_dict(bundle["models_cpu"]["flow16"])
    flow_m.eval()

    dsal_m = DSALActionHead(obs_dim, act_dim, dt0=dt, decay_k=bundle["dsal_k"])
    dsal_m.load_state_dict(bundle["models_cpu"]["dsal"])
    dsal_m.eval()

    one_m = OneStepChunkHead(obs_dim, act_dim, horizon=horizon)
    one_m.load_state_dict(bundle["models_cpu"]["onestep"])
    one_m.eval()

    out_by_arm: dict[str, list[dict[str, Any]]] = {}
    FORCE_VIOL_N = 30.0
    CONTACT_THRESH_N = 0.5

    for arm in arms:
        eps: list[dict[str, Any]] = []
        for sp in specs:
            ep_seed = int(sp["ep_seed"])
            np.random.seed(ep_seed)
            env.reset()
            obs_dict = env._get_observations(force_update=True)
            obs_raw = extract_env_obs(obs_dict)
            obs_hist = [obs_norm.encode(obs_raw) for _ in range(obs_horizon)]
            obs_ring = [np.concatenate(obs_hist, axis=0)]

            a_prev = np.zeros(act_dim, dtype=np.float32)
            v_prev = np.zeros(act_dim, dtype=np.float32)
            lpf = CriticalDampedLPF2(act_dim=act_dim, dt=dt, omega_n=lpf_omega)
            scurve = JerkLimitedSCurveFilter(act_dim=act_dim, dt=dt)
            lpf.reset()
            scurve.reset()

            gen = torch.Generator()
            gen.manual_seed(ep_seed + 777)

            def _query(obs_c: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, is_switch: bool) -> np.ndarray:
                ob_t = torch.from_numpy(obs_c).unsqueeze(0)
                as_t = torch.from_numpy(a_s).unsqueeze(0)
                if arm == "oracle_flow16":
                    ch = flow_m.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
                    return ch[delay_steps:] if (delay_steps > 0 and is_switch) else ch
                if arm in ("dsal_2612_14443", "veto1_lpf2_dsal", "veto1_dsal_velcap"):
                    ch = dsal_m.predict_chunk(ob_t, as_t, horizon=horizon)[0].numpy()
                    return ch[delay_steps:] if (delay_steps > 0 and is_switch) else ch
                if arm == "veto1_hermite_1step":
                    ch = one_m.predict_chunk(ob_t, as_t)[0].numpy()
                    if delay_steps > 0 and is_switch:
                        ch = ch[delay_steps:]
                    if is_switch:
                        ch = apply_cubic_hermite_bridge(ch, a_s=a_s, v_s=v_s, dt=dt, bridge_steps=4)
                    return ch
                if arm == "veto1_scurve_1step":
                    ch = one_m.predict_chunk(ob_t, as_t)[0].numpy()
                    return ch[delay_steps:] if (delay_steps > 0 and is_switch) else ch
                raise ValueError(arm)

            cur_chunk = _query(obs_ring[-1], a_prev, v_prev, is_switch=False)
            ptr = 0
            since_replan = 0

            exec_acts: list[np.ndarray] = []
            eef_pts: list[np.ndarray] = []
            total_fs: list[float] = []
            impact_fs: list[float] = []
            wedge_fs: list[float] = []
            in_contacts: list[bool] = []
            torque_rates: list[float] = []
            prev_tau: np.ndarray | None = None
            prev_c = False
            onset_cd = 0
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
                    exec_a = raw_a.astype(np.float32).copy()
                    exec_a[:3] = np.clip(exec_a[:3], -velcap, velcap)
                else:
                    exec_a = raw_a.astype(np.float32)
                exec_a = np.clip(exec_a, -1.0, 1.0)

                obs_dict, _, _, _ = env.step(exec_a)
                f_tot, f_n, f_t = extract_rigid_insertion_contact_forces(env)
                c_now = f_tot > CONTACT_THRESH_N
                if c_now and not prev_c:
                    onset_cd = 5
                if onset_cd > 0:
                    impact_fs.append(f_tot)
                    onset_cd -= 1
                elif c_now:
                    wedge_fs.append(f_tot)
                prev_c = c_now

                total_fs.append(f_tot)
                in_contacts.append(c_now)
                eef_pts.append(np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float64).copy())

                tau = np.asarray(env.sim.data.qfrc_actuator[:7], dtype=np.float64).copy()
                if prev_tau is not None:
                    torque_rates.append(float(np.linalg.norm((tau - prev_tau) / dt)))
                prev_tau = tau

                v_now = (exec_a - a_prev) / dt if step > 0 else np.zeros(act_dim, dtype=np.float32)
                exec_acts.append(exec_a.copy())
                a_prev = exec_a
                v_prev = v_now

                obs_next = extract_env_obs(obs_dict)
                obs_hist = obs_hist[1:] + [obs_norm.encode(obs_next)]
                obs_ring.append(np.concatenate(obs_hist, axis=0))

                if env._check_success():
                    success = True
                    break

            acts_arr = np.stack(exec_acts, axis=0) if exec_acts else np.zeros((1, 7), dtype=np.float32)
            eef_arr = np.stack(eef_pts, axis=0) if eef_pts else np.zeros((1, 3), dtype=np.float64)
            ldlj = compute_ldlj(eef_arr, dt)
            if len(acts_arr) >= 4:
                j_seq = np.linalg.norm(np.diff(acts_arr[:, :6], n=3, axis=0) / (dt ** 3), axis=-1)
                c_mask = np.asarray(in_contacts[3:], dtype=bool)
                fs_j = j_seq[~c_mask] if np.any(~c_mask) else j_seq
                free_jerk_p95 = float(np.percentile(fs_j, 95))
            else:
                free_jerk_p95 = 0.0

            f_arr = np.asarray(total_fs, dtype=np.float64)
            c_fs = f_arr[np.asarray(in_contacts, dtype=bool)]
            eps.append(
                {
                    **sp,
                    "arm": arm,
                    "delay_steps": int(delay_steps),
                    "success": bool(success),
                    "steps": len(exec_acts),
                    "contact_steps": int(sum(in_contacts)),
                    "f_peak_n": round(float(np.max(f_arr)) if len(f_arr) else 0.0, 3),
                    "f_impact_peak_n": round(float(np.max(impact_fs)) if impact_fs else 0.0, 3),
                    "f_wedge_p95_n": round(float(np.percentile(wedge_fs, 95)) if wedge_fs else 0.0, 3),
                    "f_viol_rate_30n": round(float(np.mean(c_fs > FORCE_VIOL_N)) if len(c_fs) else 0.0, 5),
                    "tau_rate_p99": round(float(np.percentile(torque_rates, 99)) if torque_rates else 0.0, 2),
                    "free_space_jerk_p95": round(free_jerk_p95, 1),
                    "ldlj": round(ldlj, 3),
                }
            )
        out_by_arm[arm] = eps
    env.close()
    return out_by_arm


def run_probe(args: argparse.Namespace) -> int:
    t_start = time.time()
    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]
    fp_info = th.enforce_strict_fp32(seed=int(args.probe_seed), deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_files = {
        "square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"),
        "tool_hang_ph": str(Path(args.data_dir) / "tool_hang_ph_low_dim_v141.hdf5"),
    }
    selected_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    arms = [
        "oracle_flow16",
        "dsal_2612_14443",
        "veto1_hermite_1step",
        "veto1_lpf2_dsal",
        "veto1_scurve_1step",
        "veto1_dsal_velcap",
    ]

    # 断言 1 & 2: 先验环境可用性 + t=0 零侧信道泄露（2秒极速拦截，绝不等训练完才发现环境报错）
    import robosuite

    _ensure_robosuite_mujoco_compat()
    with h5py.File(task_files[selected_tasks[0]], "r") as f0:
        ea0 = json.loads(f0["data"].attrs["env_args"])
    ek0 = dict(ea0["env_kwargs"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    e1 = robosuite.make(ea0["env_name"], **ek0)
    np.random.seed(900001)
    e1.reset()
    o1 = extract_env_obs(e1._get_observations(force_update=True))
    np.random.seed(900001)
    e1.reset()
    o2 = extract_env_obs(e1._get_observations(force_update=True))
    e1.close()
    t0_receipt = th.assert_zero_t0_leakage({"regime_nominal": o1, "regime_replica": o2}, atol=1e-6)

    arm_configs = {
        a: {
            "action_dim": 7,
            "obs_dim": int(o1.shape[0]) * int(args.obs_horizon),
            "max_steps": int(args.max_steps),
            "action_limit": [-1.0, 1.0],
            "control_hz": 20,
        }
        for a in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)
    print(f"[PREFLIGHT OK] parity={parity_receipt['arm_parity_verified']} | t0_diff={t0_receipt['max_abs_diff']:.2e}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles: dict[str, dict[str, Any]] = {}
    for tname in selected_tasks:
        bundles[tname] = train_models_for_task(
            task_name=tname,
            hdf5_path=task_files[tname],
            device=device,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            seed=int(args.probe_seed),
            horizon=int(args.horizon),
            obs_horizon=int(args.obs_horizon),
            dt0=0.05,
            dsal_k=float(args.dsal_k),
        )
        torch.save(
            {k: v for k, v in bundles[tname].items() if k != "env_args"} | {"env_args": bundles[tname]["env_args"]},
            out_dir / f"{tname}_stage0a_ckpts.pt",
        )

    delays = [int(x.strip()) for x in args.delays.split(",") if x.strip()]
    summary_by_task_delay: dict[str, Any] = {}
    episodes_all: dict[str, Any] = {}

    for tname in selected_tasks:
        specs = th.make_crn_episode_specs(
            tasks=[tname],
            seeds=probe_seeds,
            episodes_per_task_seed=int(args.n_eval),
            base_offset=300_000,
        )
        t_max_steps = int(args.max_steps) if tname == "square_ph" else max(int(args.max_steps), 600)
        for d_step in delays:
            key = f"{tname}|delay_{d_step}step_{d_step * 50}ms"
            res_arm = eval_task_arms(
                bundle=bundles[tname],
                arms=arms,
                specs=specs,
                replan_stride=int(args.replan_stride),
                delay_steps=d_step,
                max_steps=t_max_steps,
                lpf_omega=float(args.lpf_omega),
                velcap=float(args.velcap),
            )
            episodes_all[key] = res_arm
            arm_stats: dict[str, Any] = {}
            for a in arms:
                eps = res_arm[a]
                sr = float(np.mean([e["success"] for e in eps]))
                arm_stats[a] = {
                    "n": len(eps),
                    "unique_init_states": len({e["init_state_idx"] for e in eps}),
                    "sr": round(sr, 4),
                    "sr_pct": round(100.0 * sr, 2),
                    "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
                    "contact_steps_mean": round(float(np.mean([e["contact_steps"] for e in eps])), 1),
                    "f_impact_p90_n": round(float(np.percentile([e["f_impact_peak_n"] for e in eps], 90)), 2),
                    "f_wedge_p95_n": round(float(np.mean([e["f_wedge_p95_n"] for e in eps])), 2),
                    "f_peak_p90_n": round(float(np.percentile([e["f_peak_n"] for e in eps], 90)), 2),
                    "f_viol_rate_30n": round(float(np.mean([e["f_viol_rate_30n"] for e in eps])), 4),
                    "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 1),
                    "free_space_jerk_p95": round(float(np.mean([e["free_space_jerk_p95"] for e in eps])), 1),
                    "ldlj_mean": round(float(np.mean([e["ldlj"] for e in eps])), 3),
                }

            oracle_sr = arm_stats["oracle_flow16"]["sr"]
            base_srs = {a: arm_stats[a]["sr"] for a in arms if a != "oracle_flow16"}
            ref_wedge = max(1e-3, arm_stats["oracle_flow16"]["f_wedge_p95_n"])
            max_base_wedge = max(arm_stats[a]["f_wedge_p95_n"] for a in base_srs)
            alt_ratio = round(max_base_wedge / ref_wedge, 3)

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
            summary_by_task_delay[key] = {"arms": arm_stats, "gate0_receipt": g0}
            print(f"\n=== NV9-01 STAGE-0A {key} (verdict={g0['verdict']}, headroom={g0['headroom_sr']:+.4f}, wedge_ratio={alt_ratio:.2f}x) ===", flush=True)
            for a, st in arm_stats.items():
                print(
                    f"  {a:20s} | SR={st['sr_pct']:5.1f}% | steps={st['mean_steps']:5.1f} | c_steps={st['contact_steps_mean']:4.1f} | "
                    f"F_imp90={st['f_impact_p90_n']:5.1f}N | F_wdg95={st['f_wedge_p95_n']:5.1f}N | "
                    f"tau99={st['tau_rate_p99']:6.1f} | FS_j95={st['free_space_jerk_p95']:8.1f} | LDLJ={st['ldlj_mean']:6.2f}",
                    flush=True,
                )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "4.2",
        "experiment": "nv9_01_moreau_dsal_stage0a_robomimic_contact",
        "fp32_info": fp_info,
        "parity_receipt": parity_receipt,
        "t0_leakage_receipt": t0_receipt,
        "config": vars(args),
        "train_info": {t: bundles[t]["train_info"] for t in selected_tasks},
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "summary_by_task_delay": summary_by_task_delay,
        "episodes_all": episodes_all,
    }
    out_json = out_dir / "stage0a_robomimic_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV9_01_STAGE0A_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV9-01 Moreau-DSAL Stage-0a RoboMimic Rigid-Contact Probe")
    ap.add_argument("--data-dir", default="/content/nv9_01_moreau_dsal/data")
    ap.add_argument("--out-dir", default="/content/nv9_01_moreau_dsal/results")
    ap.add_argument("--tasks", default="square_ph")
    ap.add_argument("--delays", default="0,1")
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--obs-horizon", type=int, default=2)
    ap.add_argument("--replan-stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=220)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--dsal-k", type=float, default=6.0)
    ap.add_argument("--lpf-omega", type=float, default=14.0)
    ap.add_argument("--velcap", type=float, default=0.45)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
