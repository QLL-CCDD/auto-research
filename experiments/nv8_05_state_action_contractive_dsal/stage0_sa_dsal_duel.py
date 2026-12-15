#!/usr/bin/env python3
"""
NV8-05 Stage-0a+0b Public 3D Duel: SA-DSAL
===========================================
SE(3) Second-Order Critically-Damped State-Action Contractive Tube Supervision
for 1-Step Continuous Dynamical Action Generation (Public 3D RoboMimic).

Core Hypothesis (Upgrading DSAL arXiv:2612.14443):
  - DSAL only perturbs the initial action command a_s while keeping the physical
    robot state on the expert manifold, leaving physical state covariate shift,
    external impulse disturbances, and dynamics/stiffness shifts uncorrected.
  - SA-DSAL calibrates local SE(3) physical action-displacement gains (g_p, g_R)
    via 1-line OLS purely offline from demonstrations (zero simulator), applies
    geometrically consistent rigid-body SE(3) state+velocity perturbations
    (dp, dtheta, da_s) to proprioception & relative object pose, and supervises
    the exact closed-form 2nd-order critically-damped C1 recovery velocity:
      a_p*(tau) = a_demo(tau) + exp(-w*tau) * [-(w^2*tau*dt/g_p)*dp + (1-w*tau)*da_s]
      a_R*(tau) = a_demo(tau) + exp(-w*tau) * [-(w^2*tau*dt/g_R)*dtheta + (1-w*tau)*da_s]

7-Arm Single-GPU Strict FP32 Parity Duel (all <1.9M params, same demos=50, same CRN):
  1. oracle_flow16_hermite       : 16-NFE Flow Matching + 10-line Hermite bridge
  2. dsal_orig                   : Faithful DSAL (2612.14443) w/ 50% action perturbation
  3. veto1a_dsal_state_noise     : DSAL + 3-line consistent rigid-body state noise (no target shift)
  4. veto1b_pars                 : PARS (2609.33049) rigid-body state noise + masked prefix + Hermite
  5. veto1c_static_linear_hermite: Rigid-body state noise + uniform linear relabeling + Hermite
  6. ablation_sa_dsal_1st        : 1st-order SE(3) state-action exponential contraction (no C1 vel)
  7. ours_sa_dsal_2nd            : Full SA-DSAL 2nd-order critically-damped SE(3) tube (native 1-step)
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
from scipy.spatial.transform import Rotation as SciRot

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


def load_robomimic_demos(hdf5_path: str, max_demos: int = 50) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    demos = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))[:max_demos]
        for dk in keys:
            g = f["data"][dk]
            obs = np.concatenate([np.asarray(g["obs"][k][:], dtype=np.float32) for k in LOW_DIM_KEYS_HDF5], axis=-1)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            demos.append({"obs": obs, "actions": acts})
    return demos, env_args


def calibrate_offline_se3_gains(demos: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Purely offline 1-line OLS calibration of physical step displacement per unit action."""
    dps, a_ps, drots, a_rs = [], [], [], []
    for d in demos:
        ep = d["obs"][:, 14:17]
        eq = d["obs"][:, 17:21]  # xyzw
        act = d["actions"]
        dps.append(ep[1:] - ep[:-1])
        a_ps.append(act[:-1, :3])
        r0 = SciRot.from_quat(eq[:-1])
        r1 = SciRot.from_quat(eq[1:])
        drots.append((r1 * r0.inv()).as_rotvec().astype(np.float32))
        a_rs.append(act[:-1, 3:6])
    dp_all = np.concatenate(dps, axis=0)
    ap_all = np.concatenate(a_ps, axis=0)
    dr_all = np.concatenate(drots, axis=0)
    ar_all = np.concatenate(a_rs, axis=0)

    g_p = np.sum(dp_all * ap_all, axis=0) / (np.sum(ap_all * ap_all, axis=0) + 1e-12)
    g_r = np.sum(dr_all * ar_all, axis=0) / (np.sum(ar_all * ar_all, axis=0) + 1e-12)
    r2_p = float(1.0 - np.sum((dp_all - ap_all * g_p) ** 2) / (np.sum((dp_all - dp_all.mean(0)) ** 2) + 1e-12))
    r2_r = float(1.0 - np.sum((dr_all - ar_all * g_r) ** 2) / (np.sum((dr_all - dr_all.mean(0)) ** 2) + 1e-12))

    g_p = np.clip(g_p.astype(np.float32), 0.005, 0.05)
    g_r = np.clip(g_r.astype(np.float32), 0.02, 0.30)
    meta = {"g_p": [round(float(x), 5) for x in g_p], "g_r": [round(float(x), 5) for x in g_r], "r2_p": round(r2_p, 4), "r2_r": round(r2_r, 4)}
    return g_p, g_r, meta


# =====================================================================
# Torch Differentiable / Vectorized SE(3) Quaternion Rigid Kinematics
# All quaternions use robosuite convention: (x, y, z, w)
# =====================================================================
def quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dim=-1)


def quat_conj_xyzw(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def rotvec_to_quat_xyzw(rv: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(rv, dim=-1, keepdim=True)
    half = 0.5 * angle
    # safe sinc(half) = sin(half)/angle
    small = angle < 1e-6
    scale = torch.where(small, 0.5 - (angle * angle) / 48.0, torch.sin(half) / torch.clamp(angle, min=1e-6))
    return torch.cat([rv * scale, torch.cos(half)], dim=-1)


def quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


def perturb_single_frame_obs_se3(raw_frame: torch.Tensor, dp: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
    """
    Geometrically exact SE(3) rigid-body perturbation of robosuite 23D observation:
      [0:3]   obj_pos (world)
      [3:7]   obj_quat (world, xyzw)
      [7:10]  obj_in_eef_pos = R(q_e)^T (p_o - p_e)
      [10:14] obj_in_eef_quat = q_e^{-1} * q_o
      [14:17] eef_pos (world)
      [17:21] eef_quat (world, xyzw)
      [21:23] gripper_qpos
    """
    obj_p = raw_frame[:, 0:3]
    obj_q = raw_frame[:, 3:7]
    old_rel_q = raw_frame[:, 10:14]
    eef_p = raw_frame[:, 14:17]
    eef_q = raw_frame[:, 17:21]
    grip = raw_frame[:, 21:23]

    new_eef_p = eef_p + dp
    dq = rotvec_to_quat_xyzw(dtheta)
    new_eef_q = quat_mul_xyzw(dq, eef_q)
    new_eef_q = new_eef_q / torch.clamp(torch.linalg.norm(new_eef_q, dim=-1, keepdim=True), min=1e-8)
    # Keep quaternion sign hemisphere consistent with original eef_q
    sign_e = torch.where(torch.sum(new_eef_q * eef_q, dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    new_eef_q = new_eef_q * sign_e

    new_eef_q_inv = quat_conj_xyzw(new_eef_q)
    new_rel_p = quat_rotate_xyzw(new_eef_q_inv, obj_p - new_eef_p)
    new_rel_q = quat_mul_xyzw(new_eef_q_inv, obj_q)
    new_rel_q = new_rel_q / torch.clamp(torch.linalg.norm(new_rel_q, dim=-1, keepdim=True), min=1e-8)
    sign_r = torch.where(torch.sum(new_rel_q * old_rel_q, dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    new_rel_q = new_rel_q * sign_r

    return torch.cat([obj_p, obj_q, new_rel_p, new_rel_q, new_eef_p, new_eef_q, grip], dim=-1)


def perturb_obs_window_se3(
    raw_obs2: torch.Tensor,
    dp: torch.Tensor,
    dtheta: torch.Tensor,
    da_s: torch.Tensor | None,
    g_p: torch.Tensor,
    g_r: torch.Tensor,
) -> torch.Tensor:
    """Perturb 2-frame raw obs (46D) consistently with pose error (dp, dtheta) and optional velocity error da_s."""
    f0 = raw_obs2[:, :23]
    f1 = raw_obs2[:, 23:46]
    if da_s is not None:
        dp0 = dp - da_s[:, :3] * g_p.unsqueeze(0)
        dth0 = dtheta - da_s[:, 3:6] * g_r.unsqueeze(0)
    else:
        dp0, dth0 = dp, dtheta
    p0 = perturb_single_frame_obs_se3(f0, dp0, dth0)
    p1 = perturb_single_frame_obs_se3(f1, dp, dtheta)
    return torch.cat([p0, p1], dim=-1)


class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    def encode_np(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Normalizer":
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def build_raw_training_windows(demos: list[dict[str, np.ndarray]], obs_horizon: int = 2, pred_horizon: int = 16):
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))
    raw_obs_l, prev_a_l, ch_l, mk_l = [], [], [], []
    for d in demos:
        obs = d["obs"]
        acts = d["actions"]
        T, ad = acts.shape
        for t in range(T):
            raw_obs_l.append(np.concatenate([obs[max(0, t - obs_horizon + 1 + i)] for i in range(obs_horizon)], axis=0))
            prev_a_l.append(acts[max(0, t - 1)].copy())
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
    return np.stack(raw_obs_l), np.stack(prev_a_l), np.stack(ch_l), np.stack(mk_l), obs_norm


# =====================================================================
# Lightweight <1.9M Action Head Architectures (Exact Parameter Parity)
# =====================================================================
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


class ContinuousDSALHead(nn.Module):
    """
    Shared <1.9M 1-Step Batched Continuous-Time Solution-Map Action Head S_theta(c, a_s, tau).
    Identical architecture for DSAL, Veto-1a, PARS, StaticLinear, Ablation-1st, and SA-DSAL-2nd!
    """
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3, use_as_anchor: bool = True):
        super().__init__()
        self.horizon, self.act_dim = horizon, act_dim
        self.use_as_anchor = use_as_anchor
        self.tau_emb = SinusoidalTimeEmb(64)
        self.ctx_in = nn.Linear(obs_dim + act_dim, hidden)
        self.ctx_blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.ctx_norm = nn.LayerNorm(hidden)
        self.query_mlp = nn.Sequential(
            nn.Linear(hidden + 64, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, act_dim),
        )

    def forward_taus(self, obs_cond: torch.Tensor, a_s: torch.Tensor, taus: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        # taus: (B, H) in physical seconds
        B, H = taus.shape
        h = F.silu(self.ctx_in(torch.cat([obs_cond, a_s], dim=-1)))
        for blk in self.ctx_blocks:
            h = blk(h)
        h = self.ctx_norm(h)
        h_exp = h.unsqueeze(1).expand(B, H, -1)
        t_emb = self.tau_emb(taus.reshape(B * H) / (float(self.horizon) * dt)).reshape(B, H, -1)
        r = self.query_mlp(torch.cat([h_exp, t_emb], dim=-1))
        if self.use_as_anchor:
            scale = (taus / (float(self.horizon) * dt)).unsqueeze(-1)
            pred = a_s.unsqueeze(1) + scale * r
            # Keep gripper channel unanchored to avoid stalling gripper transitions
            pred = torch.cat([pred[..., :6], r[..., 6:7]], dim=-1)
            return pred
        return r

    @torch.no_grad()
    def sample_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = (torch.arange(self.horizon, device=obs_cond.device, dtype=torch.float32) + 0.5) * dt
        taus = taus.unsqueeze(0).expand(B, -1)
        return torch.clamp(self.forward_taus(obs_cond, a_s, taus, dt=dt), -1.0, 1.0)


# =====================================================================
# 10-line Classic Cubic Hermite Bridge (Veto-1 Post-Processing)
# =====================================================================
def hermite_bridge_chunk(chunk: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, blend_steps: int = 4, dt: float = 0.05) -> np.ndarray:
    out = chunk.copy()
    k = min(blend_steps, len(out) - 1)
    if k <= 1:
        return out
    T = float(k) * dt
    p0 = a_s[:6]
    m0 = v_s[:6] * T
    p1 = out[k, :6]
    m1 = ((out[min(k + 1, len(out) - 1), :6] - out[k - 1, :6]) / (2.0 * dt)) * T
    for i in range(k):
        u = float(i + 1) / float(k)
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        out[i, :6] = np.clip(h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1, -1.0, 1.0)
    return out


# =====================================================================
# Training All 7 Arms on Single Physical GPU (Strict FP32)
# =====================================================================
def train_all_arms(
    task: str,
    hdf5_path: str,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
    omega: float = 6.0,
    pos_sigma: float = 0.025,
    rot_sigma: float = 0.12,
    act_sigma: float = 0.25,
    p_perturb: float = 0.60,
) -> dict[str, Any]:
    demos, env_args = load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt = 0.05

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p = torch.from_numpy(g_p_np).to(device)
    g_r = torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt  # (H,)

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    def _fit_flow() -> tuple[dict[str, torch.Tensor], float, int]:
        torch.manual_seed(seed + 101)
        model = FlowMatchingChunkHead(obs_dim, act_dim, H, 512, 3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_obs_n = norm_obs(t_raw)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob, y, mk = t_obs_n[idx], t_ch[idx], t_mk[idx]
                B = ob.shape[0]
                z0 = torch.randn_like(y)
                tf = torch.rand((B,), device=device, dtype=torch.float32)
                xt = (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y
                pred = model(ob, xt, tf)
                loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        # Latency micro-benchmark
        model.eval()
        ob1 = t_obs_n[:1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_l = time.time()
        for _ in range(30):
            _ = model.sample(ob1, n_steps=16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - t_l) / 30.0
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  [{task}] flow16 done in {time.time()-t_st:.1f}s | params={n_params/1e6:.2f}M | infer={ms:.2f}ms", flush=True)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}, ms, n_params

    def _fit_dsal_variant(mode: str, seed_offset: int) -> tuple[dict[str, torch.Tensor], float, int]:
        torch.manual_seed(seed + seed_offset)
        # All 1-step continuous heads use identical architecture; PARS predicts unanchored chunk to keep early prefix free
        use_anchor = mode not in ("veto1b_pars",)
        model = ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=use_anchor).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        # Precompute time-kernel weights along horizon H
        exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)  # e^{-w*tau}
        w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
        one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
        k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
        # Static uniform recovery over first 8 steps (exact total integral = -dp)
        lin_mask = torch.zeros((1, H, 1), device=device, dtype=torch.float32)
        lin_mask[:, :8, :] = 1.0 / 8.0

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw = t_raw[idx]
                a_s = t_prev[idx].clone()
                y = t_ch[idx].clone()
                mk = t_mk[idx].clone()
                B = ob_raw.shape[0]

                # Sample perturbation gate
                gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
                da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate

                if mode == "dsal_orig":
                    # Faithful DSAL (2612.14443): perturb ONLY initial action a_s (on-manifold state)
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    # Analytic 1st-order pullback target
                    delta_a = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * delta_a.unsqueeze(1), -1.0, 1.0)

                elif mode == "veto1a_dsal_state_noise":
                    # DSAL + consistent rigid-body state noise (no state-recovery target shift)
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    delta_a = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * delta_a.unsqueeze(1), -1.0, 1.0)

                elif mode == "veto1b_pars":
                    # PARS (2609.33049): rigid-body state perturbation, mask first 4 steps (free prefix), anchor suffix
                    a_in = a_s
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    y_tgt = y
                    # Mask out first 4 steps ONLY on perturbed samples
                    prefix_keep = 1.0 - gate  # (B, 1): 0 when perturbed, 1 when unperturbed
                    mk[:, :4] = mk[:, :4] * prefix_keep

                elif mode == "veto1c_static_linear_hermite":
                    # Rigid-body state perturbation + uniform static linear relabeling over 8 steps
                    a_in = a_s
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    y_tgt = y.clone()
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * lin_mask
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * lin_mask
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)

                elif mode == "ablation_sa_dsal_1st":
                    # 1st-order SE(3) state-action exponential contraction (no 2nd-order velocity matching)
                    a_in = a_s
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    y_tgt = y.clone()
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)

                elif mode == "ours_sa_dsal_2nd":
                    # Full SA-DSAL: 2nd-order critically-damped SE(3) state+velocity contractive recovery tube
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    # Velocity mismatch relative to demonstration start action
                    da_err = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)
                else:
                    raise ValueError(f"Unknown mode {mode}")

                taus_b = taus_grid.unsqueeze(0).expand(B, -1)
                pred = model.forward_taus(ob_in, a_in, taus_b, dt=dt)
                loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        ob1 = norm_obs(t_raw[:1])
        a1 = t_prev[:1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_l = time.time()
        for _ in range(50):
            _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - t_l) / 50.0
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  [{task}] {mode:28s} done in {time.time()-t_st:.1f}s | params={n_params/1e6:.2f}M | infer={ms:.2f}ms", flush=True)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}, ms, n_params

    print(f"[TRAIN {task}] demos={len(demos)}, N={N}, gains={gain_meta}", flush=True)
    weights, infer_ms, param_counts = {}, {}, {}

    w_f, ms_f, np_f = _fit_flow()
    weights["oracle_flow16_hermite"] = w_f
    infer_ms["oracle_flow16_hermite"] = round(ms_f, 3)
    param_counts["oracle_flow16_hermite"] = int(np_f)

    dsal_modes = [
        ("dsal_orig", 201),
        ("veto1a_dsal_state_noise", 301),
        ("veto1b_pars", 401),
        ("veto1c_static_linear_hermite", 501),
        ("ablation_sa_dsal_1st", 601),
        ("ours_sa_dsal_2nd", 701),
    ]
    for mode, off in dsal_modes:
        w, ms, np_c = _fit_dsal_variant(mode, off)
        weights[mode] = w
        infer_ms[mode] = round(ms, 3)
        param_counts[mode] = int(np_c)

    return {
        "task": task,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "weights": weights,
        "train_info": {"demos": len(demos), "windows": N, "gain_meta": gain_meta, "infer_ms": infer_ms, "params": param_counts},
    }


# =====================================================================
# Multiprocess CPU Robosuite Evaluator (spawn, strict FP32)
# =====================================================================
_W: dict[str, Any] = {}


def _init_w(bundle: dict[str, Any]) -> None:
    global _W
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)

    import robosuite as suite
    from copy import deepcopy

    obs_norm = Normalizer.from_dict(bundle["obs_norm"])
    env_args = bundle["env_args"]
    env_name = env_args["env_name"]
    base_kw = deepcopy(env_args["env_kwargs"])
    base_kw["has_renderer"] = False
    base_kw["has_offscreen_renderer"] = False
    base_kw["use_camera_obs"] = False
    base_kw["hard_reset"] = False

    # Nominal env (kp=150)
    env_nom = suite.make(env_name, **deepcopy(base_kw))

    # Compliant/soft-impedance env (kp=80, real cobot safety-mode dynamics shift)
    soft_kw = deepcopy(base_kw)
    if "controller_configs" in soft_kw and isinstance(soft_kw["controller_configs"], dict):
        soft_kw["controller_configs"]["kp"] = 80
    env_soft = suite.make(env_name, **soft_kw)

    models = {}
    m_flow = FlowMatchingChunkHead(46, 7, 16, 512, 3)
    m_flow.load_state_dict(bundle["weights"]["oracle_flow16_hermite"])
    m_flow.eval()
    models["oracle_flow16_hermite"] = m_flow

    for mode in ("dsal_orig", "veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite", "ablation_sa_dsal_1st", "ours_sa_dsal_2nd"):
        m = ContinuousDSALHead(46, 7, 16, 512, 3, use_as_anchor=(mode != "veto1b_pars"))
        m.load_state_dict(bundle["weights"][mode])
        m.eval()
        models[mode] = m

    _W = {"env_nom": env_nom, "env_soft": env_soft, "obs_norm": obs_norm, "models": models}


def _eval_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    regime = job["regime"]
    delay_steps = int(job["delay_steps"])
    max_steps = int(job["max_steps"])
    init_idx = int(job["init_state_idx"])
    dt = 0.05
    action_stride = 4  # Async receding-horizon replan every 4 steps (200ms)

    env = _W["env_soft"] if regime == "R2_softkp_d1" else _W["env_nom"]
    obs_norm: Normalizer = _W["obs_norm"]
    model = _W["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    obs0_raw = extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None

    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    a_prev2 = a_prev.copy()

    # Deterministic CRN physical impulse disturbances for R1_disturb_d2
    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    disturb_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_disturb_d2":
        for t_imp in (20, 55, 90):
            # Random 3D translational + rotational physical push over 2 consecutive steps
            vec = disturb_rng.randn(6).astype(np.float32)
            vec[:3] = vec[:3] / (np.linalg.norm(vec[:3]) + 1e-8) * 0.70
            vec[3:6] = vec[3:6] / (np.linalg.norm(vec[3:6]) + 1e-8) * 0.45
            disturb_schedule[t_imp] = vec
            disturb_schedule[t_imp + 1] = vec

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)
    pending_obs = None
    pending_as = None
    pending_vs = None
    pending_ready_t = -1
    cur_chunk = None
    chunk_ptr = 0

    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm == "oracle_flow16_hermite":
                ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
                ch = hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
            else:
                ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
                if arm in ("veto1b_pars", "veto1c_static_linear_hermite"):
                    ch = hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    # Initial synchronous plan at t=0
    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0

    for t in range(max_steps):
        # Launch async replan at stride boundaries
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending_obs = np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0)
            pending_as = a_prev.copy()
            pending_vs = (a_prev - a_prev2) / dt
            pending_ready_t = t + delay_steps

        switched = False
        if pending_ready_t == t and pending_obs is not None:
            new_chunk = _plan(pending_obs, pending_as, pending_vs)
            # Async commit: drop first delay_steps of new_chunk (real-time latency alignment)
            start_ptr = min(delay_steps, len(new_chunk) - 1)
            cur_chunk = new_chunk[start_ptr:]
            chunk_ptr = 0
            pending_obs = None
            pending_ready_t = -1
            switched = True

        idx = min(chunk_ptr, len(cur_chunk) - 1)
        act = cur_chunk[idx].copy()
        chunk_ptr += 1

        # Apply external physical impulse push in R1 (identical CRN push across all 7 arms)
        if t in disturb_schedule:
            act[:6] = np.clip(act[:6] + disturb_schedule[t], -1.0, 1.0)

        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy())
        b_flags.append(switched)

        # Read real physical joint torque rate from MuJoCo
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        a_prev2 = a_prev
        a_prev = act.copy()
        obs_hist.append(obs_norm.encode_np(extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)

        if env._check_success():
            success = True
            break
        if done:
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
        "ep_key": job["ep_key"],
        "task": job["task"],
        "train_seed": job["train_seed"],
        "init_state_idx": init_idx,
        "arm": arm,
        "regime": regime,
        "delay_steps": delay_steps,
        "success": bool(success),
        "steps": int(len(exec_acts)),
        "mean_jerk": round(mean_j, 2),
        "boundary_jerk_p95": round(b_j95, 2),
        "tau_rate_p99": round(tau_p99, 2),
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
    task_files = {
        "square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"),
        "can_ph": str(Path(args.data_dir) / "can_ph_low_dim_v141.hdf5"),
    }
    arms = [
        "oracle_flow16_hermite",
        "dsal_orig",
        "veto1a_dsal_state_noise",
        "veto1b_pars",
        "veto1c_static_linear_hermite",
        "ablation_sa_dsal_1st",
        "ours_sa_dsal_2nd",
    ]
    regimes = [
        ("R0_nom_d1", 1),
        ("R1_disturb_d2", 2),
        ("R2_softkp_d1", 1),
    ]

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in arms
    })
    print("ARM_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        ckpt_path = out_dir / f"ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{int(args.probe_seed)}.pt"
        if ckpt_path.exists():
            print(f"[CACHE HIT {task}] loading {ckpt_path}", flush=True)
            bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        else:
            bundle = train_all_arms(
                task,
                task_files[task],
                device,
                max_demos=int(args.max_demos),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                seed=int(args.probe_seed),
            )
            torch.save(bundle, ckpt_path)
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_w,
            initargs=(bundle,),
        ) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [
                        {
                            **sp,
                            "arm": arm,
                            "regime": rk,
                            "delay_steps": d_steps,
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0]),
                        }
                        for sp in tspecs
                    ]
                    eps = list(ex.map(_eval_ep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                    print(f"  [EVAL {task} {rk:13s}] {arm:29s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)
        print(f"[SA-DSAL EVAL DONE {task}] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05")
    print("ZERO_T0_LEAKAGE_OK:", t0_rec["max_abs_diff"], flush=True)

    summary, cold_water, gate0_receipts = {}, {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm, eps in amap.items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {
                t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2)
                for t in tasks
            }
            stats[arm] = {
                "n": n,
                "sr": round(sr, 4),
                "sr_pct": round(100.0 * sr, 2),
                "per_task_sr_pct": pt,
                "mean_jerk": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }

        cw_2nd = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_orig", "veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite", "ablation_sa_dsal_1st", "ours_sa_dsal_2nd")},
            ours_key="ours_sa_dsal_2nd",
            init_or_vanilla_keys=["dsal_orig"],
            tuned_baseline_keys=["ablation_sa_dsal_1st"],
            veto1_keys=["veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite"],
            cluster_key="task",
        )
        cw_1st = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_orig", "veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite", "ablation_sa_dsal_1st")},
            ours_key="ablation_sa_dsal_1st",
            init_or_vanilla_keys=["dsal_orig"],
            tuned_baseline_keys=[],
            veto1_keys=["veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite"],
            cluster_key="task",
        )
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=stats["oracle_flow16_hermite"]["sr"],
            baseline_srs={
                "dsal_orig": stats["dsal_orig"]["sr"],
                "veto1a_dsal_state_noise": stats["veto1a_dsal_state_noise"]["sr"],
                "veto1b_pars": stats["veto1b_pars"]["sr"],
                "veto1c_static_linear_hermite": stats["veto1c_static_linear_hermite"]["sr"],
            },
            probe_seeds=[int(args.probe_seed)],
            tier1_holdout_seeds=[1, 2, 3, 4],
        )
        summary[rk] = {"arms": stats}
        cold_water[rk] = {"ours_2nd_vs_all_1step": cw_2nd, "ablation_1st_vs_veto1": cw_1st}
        gate0_receipts[rk] = g0

        print(f"\n=== NV8-05 SA-DSAL {rk} | 2nd_delta={cw_2nd['delta_net_pp']:+.2f}pp (best_ref={cw_2nd['strongest_reference_key']}) | 1st_delta={cw_1st['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:29s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | meanJ={st['mean_jerk']:7.1f} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:7.1f}", flush=True)
        print(cw_2nd["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2",
        "experiment": "nv8_05_sa_dsal_stage0_duel",
        "fp32_info": fp,
        "parity_receipt": parity,
        "t0_leakage_receipt": t0_rec,
        "tasks": tasks,
        "max_demos": int(args.max_demos),
        "regimes": [rk for rk, _ in regimes],
        "n_eval_per_task": int(args.n_eval),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "train_meta": train_meta,
        "gate0_receipts": gate0_receipts,
        "summary_by_regime": summary,
        "cold_water_by_regime": cold_water,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "stage0_nv8_05_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-05 SA-DSAL 7-Arm Public 3D Stage-0 Duel")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--max-demos", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_duel(args)


if __name__ == "__main__":
    sys.exit(main())
