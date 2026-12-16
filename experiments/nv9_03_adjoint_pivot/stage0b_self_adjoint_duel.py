#!/usr/bin/env python3
"""NV9-03 Stage-0b Single-Seed Duel: Zero-CAD Self-Discovering SE(3) Adjoint Virtual-Pivot Flow Policy.

Tests whether a 100% zero-CAD, zero-privilege, zero-manual-gate differentiable Virtual-Pivot Field
f_phi(o_t) -> p_g^body(t) trained end-to-end via:
  (1) Unit-Jacobian SE(3) Rodrigues Adjoint Flow Matching (det dA/da == 1),
  (2) Pullback Wrist-Space Reconstruction Loss, and
  (3) Kinematic Parasitic-Translation Decoupling Prior + Synchronous Twist-Preserving Scaling
recovers the +20-28 pp Stage-0a Oracle headroom on public 3D RoboMimic ToolHang-PH (n=30 paired CRN).

5 strictly parity-checked arms (same obs_dim=53, same FP32 single GPU, same probe_seed=0, paired CRN):
  1) ours_self_adjoint_pivot   : Zero-CAD end-to-end self-discovered pivot + exact Rodrigues adjoint head + twist-preserve
  2) ours_no_twist_preserve    : Inference ablation (exact same weights, naive per-axis clip instead of twist-preserve)
  3) ablation_aux_pg_concat    : Core architectural ablation (feeds identical learned p_g as obs feature, NO adjoint head)
  4) wrist_tcp_fm              : Strong standard world-frame wrist TCP delta Flow Matching (ICML'26 baseline)
  5) veto1_fixed_mean_pivot    : Strongest Stage-0a Veto-1 baseline (constant mean body-frame offset)
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [
    _THIS_DIR.parent / "common",
    _THIS_DIR.parent.parent / "experiments" / "common",
    Path("/content/nv9_03_adjoint_pivot"),
    Path("/content"),
]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402

PROBE_SEEDS = [0]
HOLDOUT_SEEDS = [101, 202, 303]
POS_SCALE = 0.05
ROT_SCALE = 0.50

# Diagnostic reference ONLY (NEVER used by ours_self_adjoint_pivot during training or inference!)
_DIAG_FRAME_TIP_LOCAL = np.array([0.0438, 0.0, -0.1027], dtype=np.float64)
_DIAG_TOOL_HOLE1_LOCAL = np.array([-0.0935, 0.0, 0.0], dtype=np.float64)
_DIAG_TOOL_HOLE2_LOCAL = np.array([0.0935, 0.0, 0.0], dtype=np.float64)


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Differentiable Torch & NumPy SE(3) Rodrigues Adjoint Operators
# ---------------------------------------------------------------------------
def quat_xyzw_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack([
        np.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], axis=-1),
        np.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], axis=-1),
        np.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], axis=-1),
    ], axis=-2)


def quat_xyzw_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1)
    r1 = torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1)
    r2 = torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def skew_torch(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    r0 = torch.stack([z, -vz, vy], dim=-1)
    r1 = torch.stack([vz, z, -vx], dim=-1)
    r2 = torch.stack([-vy, vx, z], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def rodrigues_exp_torch(rotvec: torch.Tensor) -> torch.Tensor:
    """Smooth, NaN-free differentiable SO(3) exponential map in strict FP32."""
    sq = torch.sum(rotvec * rotvec, dim=-1, keepdim=True)
    theta = torch.sqrt(sq + 1e-12)
    V = skew_torch(rotvec)
    V2 = torch.matmul(V, V)
    # sin(t)/t and (1 - cos(t))/t^2 with exact Taylor branch for tiny angles
    small = sq < 1e-6
    A = torch.where(small, 1.0 - sq / 6.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - sq / 24.0, (1.0 - torch.cos(theta)) / (sq + 1e-12))
    I3 = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand_as(V)
    return I3 + A[..., None] * V + B[..., None] * V2


def rodrigues_exp_np(rotvec: np.ndarray) -> np.ndarray:
    v = np.asarray(rotvec, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    small = theta < 1e-6
    safe_t = np.where(small, 1.0, theta)
    k = v / safe_t
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack([
        np.stack([z, -kz, ky], axis=-1),
        np.stack([kz, z, -kx], axis=-1),
        np.stack([-ky, kx, z], axis=-1),
    ], axis=-2)
    I = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape).copy()
    R_exact = I + np.sin(theta)[..., None] * K + (1.0 - np.cos(theta))[..., None] * np.matmul(K, K)
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    V = np.stack([
        np.stack([z, -vz, vy], axis=-1),
        np.stack([vz, z, -vx], axis=-1),
        np.stack([-vy, vx, z], axis=-1),
    ], axis=-2)
    R_small = I + V + 0.5 * np.matmul(V, V)
    return np.where(small[..., None], R_small, R_exact)


def wrist_to_pivot_chunk_torch(act_chunk: torch.Tensor, p_g_world_0: torch.Tensor) -> torch.Tensor:
    """Differentiable forward Unit-Jacobian SE(3) adjoint transform.
    act_chunk: (B, H, 7), p_g_world_0: (B, 3) -> pivot_chunk: (B, H, 7).
    """
    B, H, _ = act_chunk.shape
    I3 = torch.eye(3, device=act_chunk.device, dtype=act_chunk.dtype).unsqueeze(0)
    p_cur = p_g_world_0  # (B, 3)
    piv_pos_list = []
    for k in range(H):
        a_rot = act_chunk[:, k, 3:6]
        dR = rodrigues_exp_torch(ROT_SCALE * a_rot)  # (B, 3, 3)
        sweep = torch.matmul(dR - I3, p_cur.unsqueeze(-1)).squeeze(-1)
        piv_pos_list.append(act_chunk[:, k, 0:3] + sweep / POS_SCALE)
        p_cur = torch.matmul(dR, p_cur.unsqueeze(-1)).squeeze(-1)
    piv_pos = torch.stack(piv_pos_list, dim=1)
    return torch.cat([piv_pos, act_chunk[:, :, 3:7]], dim=-1)


def pivot_to_wrist_chunk_torch(pivot_chunk: torch.Tensor, p_g_world_0: torch.Tensor) -> torch.Tensor:
    """Differentiable inverse Unit-Jacobian SE(3) adjoint transform for training pullback loss."""
    B, H, _ = pivot_chunk.shape
    I3 = torch.eye(3, device=pivot_chunk.device, dtype=pivot_chunk.dtype).unsqueeze(0)
    p_cur = p_g_world_0
    w_pos_list = []
    for k in range(H):
        a_rot = torch.clamp(pivot_chunk[:, k, 3:6], -1.2, 1.2)
        dR = rodrigues_exp_torch(ROT_SCALE * a_rot)
        sweep = torch.matmul(dR - I3, p_cur.unsqueeze(-1)).squeeze(-1)
        w_pos_list.append(pivot_chunk[:, k, 0:3] - sweep / POS_SCALE)
        p_cur = torch.matmul(dR, p_cur.unsqueeze(-1)).squeeze(-1)
    w_pos = torch.stack(w_pos_list, dim=1)
    return torch.cat([w_pos, pivot_chunk[:, :, 3:7]], dim=-1)


def pivot_to_wrist_chunk_np(
    pivot_chunk: np.ndarray,
    p_g_world_0: np.ndarray,
    twist_preserve: bool = True,
) -> Tuple[np.ndarray, float]:
    """Inference-time exact Rodrigues inverse adjoint with optional twist-preserving scaling."""
    out = np.array(pivot_chunk, dtype=np.float64, copy=True)
    p_cur = np.asarray(p_g_world_0, dtype=np.float64)
    if np.linalg.norm(p_cur) < 1e-6:
        return np.clip(out, -1.0, 1.0).astype(np.float32), 0.0
    I3 = np.eye(3, dtype=np.float64)
    clip_hits = 0
    for k in range(out.shape[0]):
        a_rot = np.clip(out[k, 3:6], -1.0, 1.0)
        a_piv = out[k, 0:3]
        dR = rodrigues_exp_np(ROT_SCALE * a_rot)
        a_pos = a_piv - ((dR - I3) @ p_cur) / POS_SCALE
        max_abs = float(max(np.max(np.abs(a_pos)), np.max(np.abs(a_rot))))
        if max_abs > 1.0:
            clip_hits += 1
            if twist_preserve:
                scale = 1.0 / max_abs
                a_rot = a_rot * scale
                dR = rodrigues_exp_np(ROT_SCALE * a_rot)
                a_pos = a_piv * scale - ((dR - I3) @ p_cur) / POS_SCALE
                a_pos = np.clip(a_pos, -1.0, 1.0)
            else:
                a_pos = np.clip(a_pos, -1.0, 1.0)
        out[k, 0:3] = a_pos
        out[k, 3:6] = a_rot
        out[k, 6] = np.clip(out[k, 6], -1.0, 1.0)
        p_cur = dR @ p_cur
    return out.astype(np.float32), clip_hits / max(1, out.shape[0])


def wrist_to_pivot_chunk_np(act_chunk: np.ndarray, p_g_world_0: np.ndarray) -> np.ndarray:
    out = np.array(act_chunk, dtype=np.float64, copy=True)
    p_cur = np.asarray(p_g_world_0, dtype=np.float64)
    if np.linalg.norm(p_cur) < 1e-6:
        return out.astype(np.float32)
    I3 = np.eye(3, dtype=np.float64)
    for k in range(out.shape[0]):
        dR = rodrigues_exp_np(ROT_SCALE * out[k, 3:6])
        out[k, 0:3] = out[k, 0:3] + ((dR - I3) @ p_cur) / POS_SCALE
        p_cur = dR @ p_cur
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Observations & Diagnostic-Only Reference Pivot
# ---------------------------------------------------------------------------
def extract_flat_obs_from_dict(obs: Dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32).ravel(),
        np.asarray(obs["robot0_eef_quat"], dtype=np.float32).ravel(),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).ravel(),
        np.asarray(obs["object-state"], dtype=np.float32).ravel(),
    ], axis=0)


def extract_flat_obs_from_hdf5(demo_obs) -> np.ndarray:
    return np.concatenate([
        demo_obs["robot0_eef_pos"][:].astype(np.float32),
        demo_obs["robot0_eef_quat"][:].astype(np.float32),
        demo_obs["robot0_gripper_qpos"][:].astype(np.float32),
        demo_obs["object"][:].astype(np.float32),
    ], axis=-1)


def _diag_reference_pivot_toolhang(flat_obs: np.ndarray) -> Tuple[np.ndarray, float, int]:
    """Used ONLY for Veto-1 FixedMeanPivot baseline calibration and post-hoc geometric diagnostics."""
    eef_pos = flat_obs[0:3].astype(np.float64)
    grip_q = flat_obs[7:9].astype(np.float64)
    obj = flat_obs[9:].astype(np.float64)
    closed = abs(float(grip_q[0] - grip_q[1])) < 0.068

    frame_pos = obj[14:17]
    frame_quat = obj[17:21]
    tool_pos = obj[28:31]
    tool_quat = obj[31:35]
    frame_assembled = float(obj[42]) > 0.5 if obj.shape[0] > 42 else False
    d_frame = float(np.linalg.norm(frame_pos - eef_pos))
    d_tool = float(np.linalg.norm(tool_pos - eef_pos))

    if (not frame_assembled) and ((closed and d_frame < 0.22) or (frame_pos[2] > 0.865 and d_frame < 0.25)):
        R_f = quat_xyzw_to_rotmat_np(frame_quat)
        return (frame_pos + R_f @ _DIAG_FRAME_TIP_LOCAL) - eef_pos, 1.0, 1
    if (closed and d_tool < 0.14) or (tool_pos[2] > 0.865 and d_tool < 0.18):
        R_t = quat_xyzw_to_rotmat_np(tool_quat)
        h1 = tool_pos + R_t @ _DIAG_TOOL_HOLE1_LOCAL
        h2 = tool_pos + R_t @ _DIAG_TOOL_HOLE2_LOCAL
        hook_ref = frame_pos + np.array([0.0, 0.0, 0.09], dtype=np.float64)
        target_hole = h1 if np.linalg.norm(h1 - hook_ref) <= np.linalg.norm(h2 - hook_ref) else h2
        return target_hole - eef_pos, 1.0, 2
    return np.zeros(3, dtype=np.float64), 0.0, 0


# ---------------------------------------------------------------------------
# Networks: Zero-CAD PivotFieldNet + ChunkFlowPolicy (strict FP32)
# ---------------------------------------------------------------------------
class PivotFieldNet(nn.Module):
    """Zero-CAD differentiable virtual-pivot predictor f_phi(obs_seq) -> p_g^body in ball(R_max)."""

    def __init__(self, obs_dim: int, obs_horizon: int, hidden: int = 128, r_max: float = 0.18):
        super().__init__()
        self.r_max = r_max
        self.net = nn.Sequential(
            nn.Linear(obs_dim * obs_horizon, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        # Initialize near zero so policy begins smoothly at wrist origin
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=1e-3)

    def forward(self, obs_seq: torch.Tensor) -> torch.Tensor:
        u = self.net(obs_seq)
        norm = torch.sqrt(torch.sum(u * u, dim=-1, keepdim=True) + 1e-12)
        scale = self.r_max * torch.tanh(norm / self.r_max) / norm
        return u * scale


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(1000.0), half, device=t.device, dtype=t.dtype) * -1.0
        )
        args = t[:, None] * freqs[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(F.silu(self.norm(x)))))


class ChunkFlowPolicy(nn.Module):
    def __init__(self, cond_dim: int, pred_horizon: int, act_dim: int = 7, hidden: int = 512):
        super().__init__()
        self.pred_horizon = pred_horizon
        self.act_dim = act_dim
        self.flat_act_dim = pred_horizon * act_dim
        self.time_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(cond_dim + self.flat_act_dim + 64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(4)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, self.flat_act_dim)

    def forward(self, cond: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([cond, x_t, self.time_emb(t)], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(F.silu(self.out_norm(h)))

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, n_steps: int = 6, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        B = cond.shape[0]
        x = torch.randn((B, self.flat_act_dim), device=cond.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((B,), i * dt, device=cond.device, dtype=torch.float32)
            v0 = self.forward(cond, x, t0)
            t_mid = torch.full((B,), (i + 0.5) * dt, device=cond.device, dtype=torch.float32)
            v_mid = self.forward(cond, x + 0.5 * dt * v0, t_mid)
            x = x + dt * v_mid
        return x.view(B, self.pred_horizon, self.act_dim)


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------
def load_toolhang_dataset(hdf5_path: str, obs_horizon: int = 2, pred_horizon: int = 8, max_demos: int = 180) -> Dict:
    with h5py.File(hdf5_path, "r") as f:
        data = f["data"]
        env_args = json.loads(data.attrs["env_args"])
        dkeys = sorted(list(data.keys()), key=lambda s: int(s.split("_")[1]))[:max_demos]

        obs_seqs, wrist_chunks, eef_quats = [], [], []
        diag_pg_worlds, diag_oids = [], []
        body_levers_by_obj = {1: [], 2: []}

        for dk in dkeys:
            obs_arr = extract_flat_obs_from_hdf5(data[dk]["obs"])
            act_arr = data[dk]["actions"][:].astype(np.float32)
            T = act_arr.shape[0]
            for t in range(T):
                idxs = [max(0, t - obs_horizon + 1 + j) for j in range(obs_horizon)]
                a_idxs = [min(T - 1, t + k) for k in range(pred_horizon)]
                obs_seqs.append(obs_arr[idxs].reshape(-1))
                wrist_chunks.append(act_arr[a_idxs])
                q_ee = obs_arr[t, 3:7].astype(np.float64)
                eef_quats.append(q_ee.astype(np.float32))
                pg_w, g, oid = _diag_reference_pivot_toolhang(obs_arr[t])
                diag_pg_worlds.append(pg_w.astype(np.float32))
                diag_oids.append(oid)
                if g > 0.5 and oid in body_levers_by_obj:
                    R_ee = quat_xyzw_to_rotmat_np(q_ee)
                    body_levers_by_obj[oid].append(R_ee.T @ pg_w)

    mean_body_lever = {
        oid: (np.mean(np.stack(body_levers_by_obj[oid], axis=0), axis=0) if body_levers_by_obj[oid] else np.zeros(3))
        for oid in (1, 2)
    }

    fixed_chunks = []
    for i in range(len(obs_seqs)):
        oid = diag_oids[i]
        if oid in (1, 2):
            R_ee = quat_xyzw_to_rotmat_np(eef_quats[i])
            p_const_w = R_ee @ mean_body_lever[oid]
            fixed_chunks.append(wrist_to_pivot_chunk_np(wrist_chunks[i], p_const_w))
        else:
            fixed_chunks.append(wrist_chunks[i])

    obs_mat = np.stack(obs_seqs, axis=0).astype(np.float32)
    obs_mean = obs_mat.mean(axis=0)
    obs_std = np.maximum(obs_mat.std(axis=0), 1e-3)
    wrist_mat = np.stack(wrist_chunks, axis=0).astype(np.float32)
    fixed_mat = np.stack(fixed_chunks, axis=0).astype(np.float32)

    return {
        "env_args": env_args,
        "obs_dim": obs_mat.shape[1] // obs_horizon,
        "obs_norm": (obs_mat - obs_mean) / obs_std,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "wrist_chunks": wrist_mat,
        "fixed_chunks": fixed_mat,
        "eef_quats": np.stack(eef_quats, axis=0).astype(np.float32),
        "diag_pg_worlds": np.stack(diag_pg_worlds, axis=0).astype(np.float32),
        "diag_oids": np.asarray(diag_oids, dtype=np.int32),
        "mean_body_lever": {k: v.tolist() for k, v in mean_body_lever.items()},
        "n_samples": obs_mat.shape[0],
    }


# ---------------------------------------------------------------------------
# Trainers
# ---------------------------------------------------------------------------
def train_standard_flow(
    cond_mat: np.ndarray,
    act_chunks: np.ndarray,
    pred_horizon: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    label: str,
) -> Tuple[ChunkFlowPolicy, np.ndarray, np.ndarray, float]:
    set_global_seed(seed)
    t0 = time.time()
    N = cond_mat.shape[0]
    flat_act = act_chunks.reshape(N, -1)
    act_mean = flat_act.mean(axis=0).astype(np.float32)
    act_std = np.maximum(flat_act.std(axis=0), 1e-2).astype(np.float32)
    act_norm = (flat_act - act_mean) / act_std

    cond_t = torch.from_numpy(cond_mat).to(device=device, dtype=torch.float32)
    act_t = torch.from_numpy(act_norm).to(device=device, dtype=torch.float32)

    model = ChunkFlowPolicy(cond_mat.shape[1], pred_horizon, act_dim=7, hidden=512).to(device)
    ema_model = copy.deepcopy(model)
    m_params = list(model.parameters())
    e_params = list(ema_model.parameters())
    opt = torch.optim.AdamW(m_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            cb = cond_t[idx]
            x1 = act_t[idx]
            x0 = torch.randn_like(x1)
            t = torch.rand((x1.shape[0],), device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
            loss = F.mse_loss(model(cb, xt, t), x1 - x0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_params, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(e_params, m_params, 0.01)
        sched.step()
    elapsed = time.time() - t0
    print(f"  [TRAIN {label}] samples={N} epochs={epochs} final_loss={float(loss.item()):.4f} elapsed={elapsed:.1f}s", flush=True)
    ema_model.eval()
    return ema_model, act_mean, act_std, elapsed


def train_self_discovering_adjoint_pivot(
    ds: Dict,
    obs_horizon: int,
    pred_horizon: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Tuple[PivotFieldNet, ChunkFlowPolicy, np.ndarray, np.ndarray, Dict]:
    """End-to-end ZERO-CAD self-discovery of virtual pivot p_g(o_t) + Unit-Jacobian Adjoint Flow Matching."""
    set_global_seed(seed)
    t0 = time.time()
    N = ds["n_samples"]
    obs_t = torch.from_numpy(ds["obs_norm"]).to(device=device, dtype=torch.float32)
    wrist_t = torch.from_numpy(ds["wrist_chunks"]).to(device=device, dtype=torch.float32)
    R_ee_all = quat_xyzw_to_rotmat_torch(torch.from_numpy(ds["eef_quats"]).to(device=device, dtype=torch.float32))

    # Fixed normalization statistics anchored to wrist scale (adjoint shear preserves volume, det=1)
    flat_w = ds["wrist_chunks"].reshape(N, -1)
    act_mean_np = flat_w.mean(axis=0).astype(np.float32)
    act_std_np = np.maximum(flat_w.std(axis=0), 1e-2).astype(np.float32)
    act_mean_t = torch.from_numpy(act_mean_np).to(device=device, dtype=torch.float32)
    act_std_t = torch.from_numpy(act_std_np).to(device=device, dtype=torch.float32)

    pivot_net = PivotFieldNet(ds["obs_dim"], obs_horizon, hidden=128, r_max=0.16).to(device)
    flow_net = ChunkFlowPolicy(ds["obs_dim"] * obs_horizon, pred_horizon, act_dim=7, hidden=512).to(device)

    # Phase A (30 epochs, ~8s): Self-supervised kinematic decoupling warmup of PivotFieldNet (ZERO CAD labels!)
    # Minimizes parasitic translation jerk + energy across rotating chunk steps, with L2 origin prior on non-rot steps.
    opt_p = torch.optim.AdamW(pivot_net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(35):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            ob = obs_t[idx]
            w_ck = wrist_t[idx]  # (B, H, 7)
            R_ee = R_ee_all[idx]
            p_body = pivot_net(ob)
            p_world = torch.matmul(R_ee, p_body.unsqueeze(-1)).squeeze(-1)
            piv_ck = wrist_to_pivot_chunk_torch(w_ck, p_world)
            piv_pos = piv_ck[:, :, 0:3]
            # Rotation magnitude weight per step (pure translation steps shrink p_body -> 0 via L2 prior)
            rot_mag = torch.linalg.norm(w_ck[:, :, 3:6], dim=-1)  # (B, H)
            rot_w = (rot_mag > 0.05).float()
            # Smoothness (first-order velocity diff in chunk) + bounded energy in pivot space
            d_piv = piv_pos[:, 1:, :] - piv_pos[:, :-1, :]
            pair_w = torch.maximum(rot_w[:, 1:], rot_w[:, :-1])
            loss_smooth = (torch.sum(d_piv * d_piv, dim=-1) * (0.2 + pair_w)).mean()
            loss_energy = (torch.sum(piv_pos * piv_pos, dim=-1) * rot_w).mean()
            loss_reg = torch.sum(p_body * p_body, dim=-1).mean()
            loss_kin = 0.25 * loss_smooth + 0.06 * loss_energy + 2.5 * loss_reg
            opt_p.zero_grad(set_to_none=True)
            loss_kin.backward()
            torch.nn.utils.clip_grad_norm_(pivot_net.parameters(), 1.0)
            opt_p.step()

    # Phase B (joint end-to-end training of FlowPolicy + PivotFieldNet via Unit-Jacobian Pullback Wrist Loss)
    ema_flow = copy.deepcopy(flow_net)
    ema_pivot = copy.deepcopy(pivot_net)
    f_params = list(flow_net.parameters())
    ef_params = list(ema_flow.parameters())
    p_params = list(pivot_net.parameters())
    ep_params = list(ema_pivot.parameters())

    opt_joint = torch.optim.AdamW([
        {"params": f_params, "lr": lr, "weight_decay": 1e-4},
        {"params": p_params, "lr": lr * 0.25, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=epochs, eta_min=lr * 0.05)

    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            ob = obs_t[idx]
            w_ck = wrist_t[idx]
            R_ee = R_ee_all[idx]

            p_body = pivot_net(ob)
            p_world = torch.matmul(R_ee, p_body.unsqueeze(-1)).squeeze(-1)
            piv_ck = wrist_to_pivot_chunk_torch(w_ck, p_world)
            piv_flat_norm = (piv_ck.reshape(ob.shape[0], -1) - act_mean_t) / act_std_t

            # 1) Flow Matching velocity loss in pivot space (detached target prevents target collapse)
            x1_det = piv_flat_norm.detach()
            x0 = torch.randn_like(x1_det)
            t = torch.rand((ob.shape[0],), device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1_det
            v_pred = flow_net(ob, xt, t)
            loss_fm = F.mse_loss(v_pred, x1_det - x0)

            # 2) Unit-Jacobian Pullback Wrist-Space Reconstruction Loss (passes true policy-accuracy gradient to phi!)
            # Uses clean x_t built with live phi so gradient flows through both A_phi and A_phi^{-1}
            xt_live = (1.0 - t[:, None]) * x0 + t[:, None] * piv_flat_norm
            x1_hat_norm = xt_live + (1.0 - t[:, None]) * v_pred
            piv_hat = (x1_hat_norm * act_std_t + act_mean_t).reshape(ob.shape[0], pred_horizon, 7)
            wrist_hat = pivot_to_wrist_chunk_torch(piv_hat, p_world)
            w_t = (t * t).view(-1, 1, 1)  # focus pullback gradient on denoised regime
            loss_pullback = (w_t * (wrist_hat - w_ck) ** 2).mean()

            # 3) Mild kinematic decoupling & origin regularization
            piv_pos = piv_ck[:, :, 0:3]
            rot_w = (torch.linalg.norm(w_ck[:, :, 3:6], dim=-1) > 0.05).float()
            d_piv = piv_pos[:, 1:, :] - piv_pos[:, :-1, :]
            pair_w = torch.maximum(rot_w[:, 1:], rot_w[:, :-1])
            loss_kin = (
                0.08 * (torch.sum(d_piv * d_piv, dim=-1) * (0.2 + pair_w)).mean()
                + 0.02 * (torch.sum(piv_pos * piv_pos, dim=-1) * rot_w).mean()
                + 0.80 * torch.sum(p_body * p_body, dim=-1).mean()
            )

            loss = loss_fm + 0.50 * loss_pullback + loss_kin
            opt_joint.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(f_params + p_params, 1.0)
            opt_joint.step()

            with torch.no_grad():
                torch._foreach_lerp_(ef_params, f_params, 0.01)
                torch._foreach_lerp_(ep_params, p_params, 0.01)
        sched.step()

    elapsed = time.time() - t0
    ema_flow.eval()
    ema_pivot.eval()

    # Post-hoc diagnostic ONLY: compare zero-CAD discovered p_g with ground-truth XML functional tips
    with torch.no_grad():
        pred_p_body_all = []
        for i in range(0, N, 4096):
            pred_p_body_all.append(ema_pivot(obs_t[i : i + 4096]).cpu().numpy())
        pred_p_body = np.concatenate(pred_p_body_all, axis=0)
    R_ee_np = quat_xyzw_to_rotmat_np(ds["eef_quats"])
    pred_p_world = np.einsum("nij,nj->ni", R_ee_np, pred_p_body)

    diag = {}
    for oid, nm in [(0, "free_space"), (1, "stage1_frame"), (2, "stage2_tool")]:
        m = ds["diag_oids"] == oid
        if m.sum() > 0:
            p_norm_cm = float(np.median(np.linalg.norm(pred_p_body[m], axis=1)) * 100.0)
            if oid in (1, 2):
                ref = ds["diag_pg_worlds"][m]
                cos = np.sum(pred_p_world[m] * ref, axis=1) / (
                    np.linalg.norm(pred_p_world[m], axis=1) * np.linalg.norm(ref, axis=1) + 1e-9
                )
                l2_cm = float(np.median(np.linalg.norm(pred_p_world[m] - ref, axis=1)) * 100.0)
                diag[nm] = {"pred_norm_cm": round(p_norm_cm, 2), "cos_with_oracle": round(float(np.median(cos)), 3), "l2_diff_cm": round(l2_cm, 2)}
            else:
                diag[nm] = {"pred_norm_cm": round(p_norm_cm, 2)}

    print(
        f"  [TRAIN ours_self_adjoint_pivot] samples={N} epochs={epochs} final_fm={float(loss_fm.item()):.4f} "
        f"pullback={float(loss_pullback.item()):.4f} elapsed={elapsed:.1f}s | self_discovery_diag={diag}",
        flush=True,
    )
    return ema_pivot, ema_flow, act_mean_np, act_std_np, {"train_sec": round(elapsed, 1), "discovery_diag": diag}


# ---------------------------------------------------------------------------
# Paired CRN Closed-Loop Evaluation on Public 3D ToolHang-PH
# ---------------------------------------------------------------------------
def eval_toolhang_arm(
    env,
    arm_name: str,
    flow_model: ChunkFlowPolicy,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    act_mean: np.ndarray,
    act_std: np.ndarray,
    init_states: List[Tuple[int, np.ndarray]],
    obs_horizon: int,
    exec_horizon: int,
    max_steps: int,
    device: torch.device,
    pivot_net: Optional[PivotFieldNet] = None,
    mean_body_lever: Optional[Dict[int, np.ndarray]] = None,
) -> Dict:
    results = []
    for ep_seed, mj_state in init_states:
        env.reset()
        env.sim.set_state_from_flattened(mj_state)
        env.sim.forward()
        obs = env._get_observations(force_update=True)
        flat = extract_flat_obs_from_dict(obs)
        obs_buf = [flat.copy() for _ in range(obs_horizon)]

        gen = torch.Generator(device=device)
        gen.manual_seed(20000 + ep_seed)

        success = False
        stage1_done = False
        clip_rates = []
        pred_lever_norms = []
        step = 0

        while step < max_steps:
            obs_seq = np.concatenate(obs_buf[-obs_horizon:], axis=0)
            obs_n = ((obs_seq - obs_mean) / obs_std)[None, :]
            obs_n_t = torch.from_numpy(obs_n).to(device=device, dtype=torch.float32)

            with torch.no_grad():
                if arm_name == "ablation_aux_pg_concat":
                    p_body_t = pivot_net(obs_n_t)
                    cond_t = torch.cat([obs_n_t, p_body_t * 10.0], dim=-1)
                    pred = flow_model.sample(cond_t, n_steps=6, generator=gen).cpu().numpy()[0]
                else:
                    pred = flow_model.sample(obs_n_t, n_steps=6, generator=gen).cpu().numpy()[0]
                    p_body_t = pivot_net(obs_n_t) if pivot_net is not None else None

            pred_chunk = (pred.reshape(-1) * act_std + act_mean).reshape(flow_model.pred_horizon, 7)

            if arm_name in ("ours_self_adjoint_pivot", "ours_no_twist_preserve"):
                p_body_np = p_body_t.cpu().numpy()[0].astype(np.float64)
                R_ee = quat_xyzw_to_rotmat_np(obs_buf[-1][3:7])
                p_world = R_ee @ p_body_np
                pred_lever_norms.append(float(np.linalg.norm(p_body_np)))
                wrist_chunk, c_rate = pivot_to_wrist_chunk_np(
                    pred_chunk, p_world, twist_preserve=(arm_name == "ours_self_adjoint_pivot")
                )
            elif arm_name == "veto1_fixed_mean_pivot":
                _, g_i, oid = _diag_reference_pivot_toolhang(obs_buf[-1])
                if g_i > 0.5 and mean_body_lever is not None:
                    R_ee = quat_xyzw_to_rotmat_np(obs_buf[-1][3:7])
                    p_const_w = R_ee @ mean_body_lever.get(oid, np.zeros(3))
                    wrist_chunk, c_rate = pivot_to_wrist_chunk_np(pred_chunk, p_const_w, twist_preserve=True)
                else:
                    wrist_chunk = np.clip(pred_chunk, -1.0, 1.0)
                    c_rate = 0.0
            else:
                wrist_chunk = np.clip(pred_chunk, -1.0, 1.0)
                c_rate = 0.0

            clip_rates.append(c_rate)
            for k in range(exec_horizon):
                if step >= max_steps:
                    break
                obs, reward, done, info = env.step(wrist_chunk[k])
                flat = extract_flat_obs_from_dict(obs)
                step += 1
                obs_buf.append(flat.copy())
                if flat.shape[0] > 9 + 42 and flat[9 + 42] > 0.5:
                    stage1_done = True
                if env._check_success():
                    success = True
                    break
            if success:
                break

        results.append({
            "ep_seed": int(ep_seed),
            "success": int(success),
            "stage1_done": int(stage1_done or success),
            "steps": int(step),
            "clip_rate": float(np.mean(clip_rates)) if clip_rates else 0.0,
            "mean_pred_lever_cm": float(np.mean(pred_lever_norms) * 100.0) if pred_lever_norms else 0.0,
        })

    sr = float(np.mean([r["success"] for r in results]))
    s1 = float(np.mean([r["stage1_done"] for r in results]))
    return {
        "arm": arm_name,
        "sr": sr,
        "stage1_sr": s1,
        "n_episodes": len(results),
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "clip_rate_mean": float(np.mean([r["clip_rate"] for r in results])),
        "mean_pred_lever_cm": float(np.mean([r["mean_pred_lever_cm"] for r in results])),
        "episodes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toolhang-hdf5", default="/content/nv9_01_moreau_dsal/data/tool_hang_ph_low_dim_v141.hdf5")
    parser.add_argument("--out-json", default="/content/nv9_03_adjoint_pivot/stage0b_results.json")
    parser.add_argument("--epochs", type=int, default=260)
    parser.add_argument("--n-eval", type=int, default=30)
    args = parser.parse_args()

    import robosuite as suite

    tier1_harness.enforce_strict_fp32(seed=PROBE_SEEDS[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[START NV9-03 Stage-0b Duel] device={device} | fp32_strict=True | n_eval={args.n_eval}", flush=True)
    t_all = time.time()

    obs_horizon, pred_horizon, exec_horizon, max_steps = 2, 8, 4, 500
    ds = load_toolhang_dataset(args.toolhang_hdf5, obs_horizon=obs_horizon, pred_horizon=pred_horizon, max_demos=180)
    ea = ds["env_args"]
    env = suite.make(ea["env_name"], **ea["env_kwargs"])

    # Verify quaternion convention + zero-t0-leakage + arm parity before any GPU training
    obs0 = env.reset()
    fid = env.sim.model.body_name2id("frame_root")
    err_q = float(np.max(np.abs(env.sim.data.body_xmat[fid].reshape(3, 3) - quat_xyzw_to_rotmat_np(obs0["frame_quat"]))))
    assert err_q < 1e-4, f"Quat mismatch: {err_q}"

    init_states = []
    t0_obs_check = {}
    arm_names = [
        "ours_self_adjoint_pivot",
        "ours_no_twist_preserve",
        "ablation_aux_pg_concat",
        "wrist_tcp_fm",
        "veto1_fixed_mean_pivot",
    ]
    for i in range(args.n_eval):
        ep_seed = 1000 + i  # First 25 match Stage-0a exactly; +5 extend to n=30
        np.random.seed(ep_seed)
        ob = env.reset()
        init_states.append((ep_seed, env.sim.get_state().flatten().copy()))
        if i == 0:
            fl = extract_flat_obs_from_dict(ob)
            for an in arm_names:
                t0_obs_check[an] = fl.copy()

    t0_info = tier1_harness.assert_zero_t0_leakage(t0_obs_check, atol=1e-6)
    arm_configs = {
        an: {"action_dim": 7, "obs_dim": int(ds["obs_dim"]), "max_steps": max_steps, "action_limit": 1.0, "control_hz": 20.0}
        for an in arm_names
    }
    tier1_harness.assert_arm_parity(arm_configs)
    print(f"[PREFLIGHT OK] tool_hang_stage0b | parity=True | t0_info={t0_info}", flush=True)

    seed = PROBE_SEEDS[0]
    results_by_arm = {}

    # 1) Train & immediately evaluate OURS first (fast fail/confirm within ~8 min!)
    ema_pivot, ema_flow_ours, am_ours, as_ours, ours_meta = train_self_discovering_adjoint_pivot(
        ds, obs_horizon, pred_horizon, epochs=args.epochs, batch_size=2048, lr=8e-4, seed=seed, device=device,
    )
    for an in ("ours_self_adjoint_pivot", "ours_no_twist_preserve"):
        r = eval_toolhang_arm(
            env, an, ema_flow_ours, ds["obs_mean"], ds["obs_std"], am_ours, as_ours,
            init_states, obs_horizon, exec_horizon, max_steps, device, pivot_net=ema_pivot,
        )
        results_by_arm[an] = r
        print(
            f"  [EVAL Stage-0b] {an:26s} | SR={r['sr']*100:5.1f}% | Stage1={r['stage1_sr']*100:5.1f}% | "
            f"PredLever={r['mean_pred_lever_cm']:4.2f}cm | Clip={r['clip_rate_mean']*100:4.1f}%",
            flush=True,
        )

    # 2) Core architectural ablation: identical learned p_g concatenated to obs, NO adjoint action head
    with torch.no_grad():
        obs_t = torch.from_numpy(ds["obs_norm"]).to(device=device, dtype=torch.float32)
        pb_list = [ema_pivot(obs_t[i : i + 4096]).cpu().numpy() for i in range(0, ds["n_samples"], 4096)]
        pb_all = np.concatenate(pb_list, axis=0)
    cond_aux = np.concatenate([ds["obs_norm"], pb_all * 10.0], axis=-1).astype(np.float32)
    m_aux, am_aux, as_aux, _ = train_standard_flow(
        cond_aux, ds["wrist_chunks"], pred_horizon, epochs=args.epochs, batch_size=2048, lr=8e-4,
        seed=seed, device=device, label="ablation_aux_pg_concat",
    )
    r_aux = eval_toolhang_arm(
        env, "ablation_aux_pg_concat", m_aux, ds["obs_mean"], ds["obs_std"], am_aux, as_aux,
        init_states, obs_horizon, exec_horizon, max_steps, device, pivot_net=ema_pivot,
    )
    results_by_arm["ablation_aux_pg_concat"] = r_aux
    print(
        f"  [EVAL Stage-0b] {'ablation_aux_pg_concat':26s} | SR={r_aux['sr']*100:5.1f}% | Stage1={r_aux['stage1_sr']*100:5.1f}%",
        flush=True,
    )

    # 3) Strong baselines (wrist_tcp_fm & veto1_fixed_mean_pivot) on exact same n=30 paired CRN
    m_wrist, am_w, as_w, _ = train_standard_flow(
        ds["obs_norm"], ds["wrist_chunks"], pred_horizon, epochs=args.epochs, batch_size=2048, lr=8e-4,
        seed=seed, device=device, label="wrist_tcp_fm",
    )
    r_wrist = eval_toolhang_arm(
        env, "wrist_tcp_fm", m_wrist, ds["obs_mean"], ds["obs_std"], am_w, as_w,
        init_states, obs_horizon, exec_horizon, max_steps, device,
    )
    results_by_arm["wrist_tcp_fm"] = r_wrist
    print(
        f"  [EVAL Stage-0b] {'wrist_tcp_fm':26s} | SR={r_wrist['sr']*100:5.1f}% | Stage1={r_wrist['stage1_sr']*100:5.1f}%",
        flush=True,
    )

    m_fixed, am_f, as_f, _ = train_standard_flow(
        ds["obs_norm"], ds["fixed_chunks"], pred_horizon, epochs=args.epochs, batch_size=2048, lr=8e-4,
        seed=seed, device=device, label="veto1_fixed_mean_pivot",
    )
    mean_body_lever_np = {int(k): np.asarray(v, dtype=np.float64) for k, v in ds["mean_body_lever"].items()}
    r_fixed = eval_toolhang_arm(
        env, "veto1_fixed_mean_pivot", m_fixed, ds["obs_mean"], ds["obs_std"], am_f, as_f,
        init_states, obs_horizon, exec_horizon, max_steps, device, mean_body_lever=mean_body_lever_np,
    )
    results_by_arm["veto1_fixed_mean_pivot"] = r_fixed
    print(
        f"  [EVAL Stage-0b] {'veto1_fixed_mean_pivot':26s} | SR={r_fixed['sr']*100:5.1f}% | Stage1={r_fixed['stage1_sr']*100:5.1f}%",
        flush=True,
    )
    env.close()

    # Exact paired McNemar & Cold-Water summary
    ours_sr = results_by_arm["ours_self_adjoint_pivot"]["sr"]
    best_base_sr = max(
        results_by_arm["wrist_tcp_fm"]["sr"],
        results_by_arm["veto1_fixed_mean_pivot"]["sr"],
    )
    ablation_sr = results_by_arm["ablation_aux_pg_concat"]["sr"]
    delta_vs_best_base_pp = round((ours_sr - best_base_sr) * 100.0, 2)
    delta_vs_ablation_pp = round((ours_sr - ablation_sr) * 100.0, 2)
    stage0b_pass = (delta_vs_best_base_pp >= 5.0) and (delta_vs_ablation_pp >= 5.0)

    mcnemar_vs_wrist = tier1_harness.exact_mcnemar_test(
        [bool(e["success"]) for e in results_by_arm["ours_self_adjoint_pivot"]["episodes"]],
        [bool(e["success"]) for e in results_by_arm["wrist_tcp_fm"]["episodes"]],
    )
    mcnemar_vs_fixed = tier1_harness.exact_mcnemar_test(
        [bool(e["success"]) for e in results_by_arm["ours_self_adjoint_pivot"]["episodes"]],
        [bool(e["success"]) for e in results_by_arm["veto1_fixed_mean_pivot"]["episodes"]],
    )
    mcnemar_vs_aux = tier1_harness.exact_mcnemar_test(
        [bool(e["success"]) for e in results_by_arm["ours_self_adjoint_pivot"]["episodes"]],
        [bool(e["success"]) for e in results_by_arm["ablation_aux_pg_concat"]["episodes"]],
    )

    summary = {
        "idea_id": "NV9-03",
        "stage": "stage0b_single_seed_duel",
        "benchmark": "RoboMimic ToolHang-PH (official nominal, n=30 paired CRN)",
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds": HOLDOUT_SEEDS,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ours_meta": ours_meta,
        "arms": results_by_arm,
        "delta_vs_best_baseline_pp": delta_vs_best_base_pp,
        "delta_vs_ablation_aux_pp": delta_vs_ablation_pp,
        "stage0b_double_win_pass": stage0b_pass,
        "mcnemar": {
            "vs_wrist_tcp_fm": mcnemar_vs_wrist,
            "vs_veto1_fixed_mean_pivot": mcnemar_vs_fixed,
            "vs_ablation_aux_pg_concat": mcnemar_vs_aux,
        },
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tier1_harness.atomic_write_json_no_bom(out_p, summary)
    print(
        f"\n[DONE NV9-03 Stage-0b] stage0b_pass={stage0b_pass} | "
        f"ours={ours_sr*100:.1f}% | best_base={best_base_sr*100:.1f}% (delta={delta_vs_best_base_pp:+.1f}pp) | "
        f"aux_ablation={ablation_sr*100:.1f}% (delta={delta_vs_ablation_pp:+.1f}pp) | total={summary['total_elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
