#!/usr/bin/env python3
"""
NV8-02 Stage-0b Single-Seed Duel: DS-FlowMap (Physical-Contraction OU-Prior MeanFlow)
======================================================================================
基于 NV8-02 Stage-0a 实测铁证（PASS_GATE0_GO_SINGLE_SEED_DUEL）：
  - demos=200 (50ms): Oracle Flow16+Hermite = 80.0% (bJerk95=782, 5.77ms)
    vs MeanFlow-1NFE+Hermite = 65.0% (-15.0pp, bJerk95=3216, 0.47ms)
    vs DSAL-fixed = 58.0% (-22.0pp, bJerk95=4959, 0.48ms)
    vs Shortcut-1NFE+Hermite = 38.0% (-42.0pp)
  - demos=50 Can-PH: Oracle = 84.0% vs MeanFlow = 60.0% (-24.0pp) vs DSAL = 46.0% (-38.0pp)

本 Stage-0b 单核心机制对决严格验证『物理时间收缩 OU 过程源分布 × 1-NFE MeanFlow (DS-FlowMap)』：
  - 核心公式：源轨线 x_src(tau) = a_s + eta_OU(tau)，其中 eta_OU(tau) 为严格满足物理收缩 ODE
    d(eta) = -k*eta*dtau + sigma*sqrt(2k)*dW, eta(0)=0 的闭式高斯过程，解析协方差核
    Cov(eta(tau_i), eta(tau_j)) = sigma^2 * (exp(-k|tau_i - tau_j|) - exp(-k(tau_i + tau_j)))；
    目标轨线为 DSAL 物理收缩解析解 a*(tau) = gamma(tau) + exp(-k*tau)*(a_s - gamma(0))；
    两端严格锚定于同一物理边界 a(0)=a_s 且消除高频物理时间白噪声，大幅压缩 1-NFE 传输曲率与 JVP 方差。
  - 6 臂严格公平同卡对照（全部 <1.9M 参数，RTX 5090 FP32 allow_tf32=False，同 CRN 50 局）：
    1. oracle_flow16_hermite   : 16-step Flow + 10行 Hermite (5.8ms 天花板)
    2. dsal_fixed              : DSAL (2612.14443) 满配
    3. veto1_meanflow1_hermite : 标准 iid MeanFlow (2505.13447) + Hermite
    4. steelman_mvp_ivc_hermite: ICLR 2026 Oral MVP (2602.13810) 瞬时速度边界约束 IVC + DM1 分散正则 + Hermite
    5. ablation_as_cond_iid    : 纯净因果消融（同样喂 a_s 条件 + DSAL 目标，但保持 iid 白噪声、不用物理 OU 源核）
    6. ours_ds_flowmap_raw     : 完整 DS-FlowMap（无任何事后 Hermite 后处理，纯 1-NFE 直出！）
    7. ours_ds_flowmap_hermite : 完整 DS-FlowMap + 10行 Hermite（同 Veto-1 条件严格齐平对比！）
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


def build_ou_contraction_cholesky(
    horizon: int = 16, dt0: float = 0.05, decay_k: float = 4.0, sigma: float = 0.55
) -> torch.Tensor:
    """
    构造物理收缩 Ornstein-Uhlenbeck (OU) 过程在查询时刻 tau_i = i*dt0 (i=1..H) 处的精确解析 Cholesky 因子 L (H, H):
      Cov(eta(tau_i), eta(tau_j)) = sigma^2 * (exp(-k |tau_i - tau_j|) - exp(-k (tau_i + tau_j)))
    性质：eta(0) == 0（零边界方差），相邻物理时刻严格连续相关，彻底消除高频白噪声泄漏。
    """
    taus = np.arange(1, horizon + 1, dtype=np.float64) * float(dt0)
    diff = np.abs(taus[:, None] - taus[None, :])
    summ = taus[:, None] + taus[None, :]
    K = (sigma ** 2) * (np.exp(-decay_k * diff) - np.exp(-decay_k * summ))
    K = K + 1e-6 * np.eye(horizon, dtype=np.float64)
    L = np.linalg.cholesky(K)
    return torch.from_numpy(L.astype(np.float32))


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


class MeanFlowUnifiedHead(nn.Module):
    """
    统一架构（严格同宽同深同参数量 ~1.8M）承载全部 1-NFE 流变体：
      - cond_as=False : 标准 MeanFlow (2505.13447) 与 MVP-IVC+DM1 (2602.13810 / 2510.07865)
      - cond_as=True  : ablation_as_cond_iid（iid 白噪声）与 ours_ds_flowmap（物理收缩 OU 动力学源核）
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        horizon: int = 16,
        hidden: int = 512,
        depth: int = 3,
        cond_as: bool = False,
        ou_cholesky: torch.Tensor | None = None,
    ):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.cond_as = bool(cond_as)
        self.t_emb = SinusoidalTimeEmb(64)
        self.dt_emb = SinusoidalTimeEmb(64)
        extra = act_dim if self.cond_as else 0
        self.in_proj = nn.Linear(obs_dim + extra + horizon * act_dim + 128, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)
        if ou_cholesky is not None:
            self.register_buffer("ou_L", ou_cholesky.clone())
        else:
            self.ou_L = None

    def forward_with_feat(
        self,
        obs_cond: torch.Tensor,
        z_t: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        a_s: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs_cond.shape[0]
        parts = [obs_cond]
        if self.cond_as:
            assert a_s is not None
            parts.append(a_s)
        parts.extend([z_t.reshape(B, -1), self.t_emb(t), self.dt_emb(t - r)])
        h = F.silu(self.in_proj(torch.cat(parts, dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        feat = self.out_norm(h)
        out = self.out_proj(feat).reshape(B, self.horizon, self.act_dim)
        return out, feat

    def forward(
        self,
        obs_cond: torch.Tensor,
        z_t: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        a_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, _ = self.forward_with_feat(obs_cond, z_t, r, t, a_s=a_s)
        return out

    def sample_source(self, B: int, device: torch.device, a_s: torch.Tensor | None, generator: torch.Generator | None) -> torch.Tensor:
        xi = torch.randn((B, self.horizon, self.act_dim), device=device, dtype=torch.float32, generator=generator)
        if self.ou_L is None:
            return xi
        assert a_s is not None
        # 6-DoF 运动通道走物理收缩 OU 高斯过程（锚定 a_s，零边界方差，时间连续平滑）
        eta6 = torch.einsum("ij,bjd->bid", self.ou_L, xi[:, :, :6])
        x_src6 = a_s[:, :6].unsqueeze(1) + eta6
        # 夹爪通道（离散开关）保持低幅零中心高斯先验，防止被初值夹爪锁死
        x_src_g = 0.5 * xi[:, :, 6:7]
        return torch.cat([x_src6, x_src_g], dim=-1)

    @torch.no_grad()
    def sample_1step(
        self, obs_cond: torch.Tensor, a_s: torch.Tensor | None = None, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        B = obs_cond.shape[0]
        x_src = self.sample_source(B, obs_cond.device, a_s=a_s, generator=generator)
        r = torch.zeros((B,), device=obs_cond.device, dtype=torch.float32)
        t = torch.ones((B,), device=obs_cond.device, dtype=torch.float32)
        u = self.forward(obs_cond, x_src, r, t, a_s=a_s)
        return torch.clamp(x_src - u, -1.0, 1.0)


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


def dispersive_reg_loss(feat: torch.Tensor, temp: float = 0.5) -> torch.Tensor:
    """DM1 (2510.07865) 隐层特征分散正则，防止 1-NFE 表征坍缩。"""
    f_norm = F.normalize(feat, dim=-1)
    dist_sq = torch.cdist(f_norm, f_norm, p=2).pow(2)
    # 屏蔽对角线自距离
    B = feat.shape[0]
    eye = torch.eye(B, device=feat.device, dtype=torch.bool)
    sim = torch.exp(-dist_sq / temp).masked_fill(eye, 0.0)
    return torch.log(sim.sum() / max(1, B * (B - 1)) + 1e-6)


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
    ou_k: float = 4.0,
    ou_sigma: float = 0.55,
    dsal_k: float = 6.0,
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
    grid_taus = (torch.arange(1, horizon + 1, device=device, dtype=torch.float32) * dt0).unsqueeze(0)  # (1, H)
    decay_grid = torch.exp(-dsal_k * grid_taus).unsqueeze(-1)  # (1, H, 1)
    ou_L = build_ou_contraction_cholesky(horizon=horizon, dt0=dt0, decay_k=ou_k, sigma=ou_sigma)

    def _train_one(model: nn.Module, kind: str) -> tuple[nn.Module, dict[str, Any]]:
        t0 = time.time()
        model = model.to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 5_000_000, f"{kind} exceeds 5M cap: {n_params}"
        eff_epochs = epochs if max_demos >= 150 else int(epochs * 2)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_epochs, eta_min=1e-5)
        g = torch.Generator(device=device)
        seed_map = {"flow16": 11, "dsal_fixed": 22, "meanflow1": 33, "mvp_ivc": 44, "abl_as_iid": 55, "ds_flowmap": 66}
        g.manual_seed(seed + seed_map[kind])
        last_loss = 0.0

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
                    a_star[:, :, :6] = gamma_tau[:, :, :6] + torch.exp(-dsal_k * taus).unsqueeze(-1) * eff_delta[:, :6].unsqueeze(1)
                    pred_a = model.forward_queries(ob, a_s_in, taus)
                    w_q = (taus <= valid_len * dt0 + 1e-5).float()
                    loss = (((pred_a - a_star) ** 2).mean(dim=-1) * w_q).sum() / w_q.sum().clamp_min(1.0)

                elif kind in ("meanflow1", "mvp_ivc", "abl_as_iid", "ds_flowmap"):
                    # 统一 MeanFlow JVP 训练逻辑，仅改变各自声明的单一机制变量
                    if kind in ("abl_as_iid", "ds_flowmap"):
                        # DSAL 物理收缩闭式目标轨迹: a*(tau) = gamma(tau) + exp(-k*tau)*(a_s - gamma(0))
                        pert_mask = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                        delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pert_mask
                        delta[:, 6] = 0.0
                        a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                        eff_delta = a_s_in - pa
                        x_data = ch.clone()
                        x_data[:, :, :6] = ch[:, :, :6] + decay_grid * eff_delta[:, :6].unsqueeze(1)
                    else:
                        a_s_in = None
                        x_data = ch

                    x_src = model.sample_source(B, device, a_s=a_s_in, generator=g)
                    t1 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    t2 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    t_hi = torch.maximum(t1, t2)
                    r_lo = torch.minimum(t1, t2)
                    eq_mask = (torch.rand((B,), device=device, generator=g) < 0.5)
                    r_in = torch.where(eq_mask, t_hi, r_lo)
                    t_in = t_hi

                    t3 = t_in.view(B, 1, 1)
                    z_t = (1.0 - t3) * x_data + t3 * x_src
                    v_t = x_src - x_data

                    u_pred, feat = model.forward_with_feat(ob, z_t, r_in, t_in, a_s=a_s_in)

                    def _u_fn(z_arg: torch.Tensor, r_arg: torch.Tensor, t_arg: torch.Tensor) -> torch.Tensor:
                        return model(ob, z_arg, r_arg, t_arg, a_s=a_s_in)

                    with torch.no_grad():
                        _, dudt = torch.func.jvp(
                            _u_fn,
                            (z_t.detach(), r_in.detach(), t_in.detach()),
                            (v_t.detach(), torch.zeros_like(r_in), torch.ones_like(t_in)),
                        )
                    u_tgt = (v_t - (t_in - r_in).view(B, 1, 1) * dudt).detach()
                    diff_sq = ((u_pred - u_tgt) ** 2).mean(dim=-1)
                    sample_err = (diff_sq * mk).sum(dim=-1) / mk.sum(dim=-1).clamp_min(1.0)
                    w_adp = 1.0 / (sample_err.detach() + 1e-2).pow(0.5)
                    loss = (w_adp * sample_err).mean()

                    if kind == "mvp_ivc":
                        # ICLR 2026 Oral MVP 瞬时速度边界约束 (r=t 额外显式锚定) + DM1 分散正则
                        u_inst = model(ob, z_t, t_in, t_in, a_s=None)
                        ivc_err = (((u_inst - v_t) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)
                        loss = loss + 0.5 * ivc_err + 0.05 * dispersive_reg_loss(feat)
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
    dsal_m, dsal_i = _train_one(DSALFixedHead(obs_dim, act_dim, horizon=horizon, dt0=dt0, decay_k=dsal_k), "dsal_fixed")
    mf_m, mf_i = _train_one(MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=False, ou_cholesky=None), "meanflow1")
    mvp_m, mvp_i = _train_one(MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=False, ou_cholesky=None), "mvp_ivc")
    abl_m, abl_i = _train_one(MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=None), "abl_as_iid")
    ours_m, ours_i = _train_one(MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=ou_L), "ds_flowmap")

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
        "mvp_ivc": {**mvp_i, "latency_ms_gpu": _bench_lat_ms(lambda: mvp_m.sample_1step(ob1))},
        "abl_as_iid": {**abl_i, "latency_ms_gpu": _bench_lat_ms(lambda: abl_m.sample_1step(ob1, a_s=pa1))},
        "ds_flowmap": {**ours_i, "latency_ms_gpu": _bench_lat_ms(lambda: ours_m.sample_1step(ob1, a_s=pa1))},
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
        "ou_L_cpu": ou_L.cpu(),
        "models_cpu": {
            "flow16": {k: v.detach().cpu() for k, v in flow_m.state_dict().items()},
            "dsal_fixed": {k: v.detach().cpu() for k, v in dsal_m.state_dict().items()},
            "meanflow1": {k: v.detach().cpu() for k, v in mf_m.state_dict().items()},
            "mvp_ivc": {k: v.detach().cpu() for k, v in mvp_m.state_dict().items()},
            "abl_as_iid": {k: v.detach().cpu() for k, v in abl_m.state_dict().items()},
            "ds_flowmap": {k: v.detach().cpu() for k, v in ours_m.state_dict().items()},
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

    mf_m = MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=False, ou_cholesky=None)
    mf_m.load_state_dict(bundle["models_cpu"]["meanflow1"])
    mf_m.eval()

    mvp_m = MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=False, ou_cholesky=None)
    mvp_m.load_state_dict(bundle["models_cpu"]["mvp_ivc"])
    mvp_m.eval()

    abl_m = MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=None)
    abl_m.load_state_dict(bundle["models_cpu"]["abl_as_iid"])
    abl_m.eval()

    ours_m = MeanFlowUnifiedHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=bundle["ou_L_cpu"])
    ours_m.load_state_dict(bundle["models_cpu"]["ds_flowmap"])
    ours_m.eval()

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "env": env,
            "obs_norm": Normalizer.from_dict(bundle["obs_norm"]),
            "models": {
                "flow16": flow_m,
                "dsal_fixed": dsal_m,
                "meanflow1": mf_m,
                "mvp_ivc": mvp_m,
                "abl_as_iid": abl_m,
                "ds_flowmap": ours_m,
            },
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
            use_h = True
        elif arm == "dsal_fixed":
            ch = models["dsal_fixed"].predict_chunk(ob_t, as_t)[0].numpy()
            use_h = False
        elif arm == "veto1_meanflow1_hermite":
            ch = models["meanflow1"].sample_1step(ob_t, generator=gen)[0].numpy()
            use_h = True
        elif arm == "steelman_mvp_ivc_hermite":
            ch = models["mvp_ivc"].sample_1step(ob_t, generator=gen)[0].numpy()
            use_h = True
        elif arm == "ablation_as_cond_iid":
            ch = models["abl_as_iid"].sample_1step(ob_t, a_s=as_t, generator=gen)[0].numpy()
            use_h = True
        elif arm == "ours_ds_flowmap_raw":
            ch = models["ds_flowmap"].sample_1step(ob_t, a_s=as_t, generator=gen)[0].numpy()
            use_h = False
        elif arm == "ours_ds_flowmap_hermite":
            ch = models["ds_flowmap"].sample_1step(ob_t, a_s=as_t, generator=gen)[0].numpy()
            use_h = True
        else:
            raise ValueError(arm)

        if delay_steps > 0 and is_switch:
            ch = ch[delay_steps:]
        if use_h and is_switch:
            ch = apply_cubic_hermite_bridge(ch, a_now, v_now, dt=dt, bridge_steps=4)
        return ch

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
        mean_jerk = float(np.mean(jerk))
        b_idx = [i - 2 for i, fl in enumerate(boundary_flags) if fl and 2 <= i < len(acts_arr) - 1]
        b_jerks = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        boundary_jerk_p95 = float(np.percentile(b_jerks, 95)) if b_jerks else mean_jerk
    else:
        mean_jerk = boundary_jerk_p95 = 0.0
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
        "mean_jerk": round(mean_jerk, 2),
        "boundary_jerk_p95": round(boundary_jerk_p95, 2),
        "tau_rate_p99": round(tau_p99, 2),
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
    demo_counts = [int(x) for x in args.demo_counts.split(",") if x.strip()]
    probe_seeds = [int(args.probe_seed)]

    all_arms = [
        "oracle_flow16_hermite",
        "dsal_fixed",
        "veto1_meanflow1_hermite",
        "steelman_mvp_ivc_hermite",
        "ablation_as_cond_iid",
        "ours_ds_flowmap_raw",
        "ours_ds_flowmap_hermite",
    ]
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
            print(f"[DUEL EVAL DONE {r_key} {task}] elapsed={time.time()-t_start:.1f}s", flush=True)

    t0_receipt = th.assert_zero_t0_leakage(t0_obs_by_regime, atol=1e-6, window_name="t=0_nv8_02_duel")
    print("ZERO_T0_LEAKAGE_OK:", t0_receipt["max_abs_diff"], flush=True)

    summary_by_regime: dict[str, Any] = {}
    cold_water_by_regime: dict[str, Any] = {}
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
                "mean_jerk": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        # 严格冷水四问：ours_ds_flowmap_hermite 对全部 1-step 钢人与消融
        cw_1step = th.evaluate_arms_and_cold_water(
            arm_episodes={
                k: arm_map[k]
                for k in ("dsal_fixed", "veto1_meanflow1_hermite", "steelman_mvp_ivc_hermite", "ablation_as_cond_iid", "ours_ds_flowmap_hermite")
            },
            ours_key="ours_ds_flowmap_hermite",
            init_or_vanilla_keys=["dsal_fixed"],
            tuned_baseline_keys=["steelman_mvp_ivc_hermite", "ablation_as_cond_iid"],
            veto1_keys=["veto1_meanflow1_hermite"],
            cluster_key="task",
        )
        summary_by_regime[r_key] = {"arms": arm_stats}
        cold_water_by_regime[r_key] = cw_1step
        print(f"\n=== NV8-02 STAGE-0B {r_key} (vs 1-step steelmen delta={cw_1step['delta_net_pp']:+.2f}pp) ===", flush=True)
        for a, st in arm_stats.items():
            print(f"  {a:25s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | meanJ={st['mean_jerk']:7.1f} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:7.1f}", flush=True)
        print(cw_1step["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2",
        "experiment": "nv8_02_stage0b_dsflowmap_duel",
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
        "cold_water_by_regime": cold_water_by_regime,
        "episodes_by_regime": results_by_regime,
    }
    out_json = out_dir / "stage0b_nv8_02_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_02_STAGE0B_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-02 Stage-0b DS-FlowMap vs 1-Step Steelmen Duel")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_02")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--demo-counts", default="200,50")
    ap.add_argument("--delay-steps", type=int, default=1)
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
