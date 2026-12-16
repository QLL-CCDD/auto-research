#!/usr/bin/env python3
"""NV9-03 Stage-0a Public 3D Probe: Exact SE(3) Adjoint Virtual-Pivot Action Factorization.

Public 3D benchmarks (MuJoCo 3.3.2 + robosuite 1.4.1 + official RoboMimic v1.4.1 HDF5):
  1) NutAssemblySquare-MH (300 multi-human demos, cross-operator handle lever 3.4-6.8 cm):
     Evaluated on both (a) official nominal resets and (b) paired in-hand grasp-slip OOD (+/-2 cm along handle).
  2) ToolHang-PH (200 proficient-human demos, frame tip lever ~15.5 cm vs 3.2 mm pin, tool hole lever ~9.35 cm):
     Evaluated on official nominal resets (reporting both Stage-1 Frame Assembly SR and Full ToolHang SR).

4 strictly parity-checked arms (same obs_dim, same network capacity, same Flow Matching backbone, same FP32 GPU):
  1) wrist_tcp_fm           : Standard world-frame wrist TCP delta chunk Flow Matching (ICML'26 Demystifying baseline)
  2) veto1_wrist_hermite    : Veto-1 classic 10-line C1 cubic Hermite boundary stitching + critically damped filter
  3) veto1_fixed_mean_pivot : Veto-1 static constant mean body-frame TCP offset (tests whether fixed offset suffices)
  4) oracle_adjoint_pivot   : Exact finite-rotation SE(3) Rodrigues adjoint virtual-pivot action head +
                              twist-preserving scaling (zero extra privileged info on low-dim state benchmark)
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

# Ensure tier1_harness is importable both locally (repo) and on Colab (/content)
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

# ---------------------------------------------------------------------------
# Strict reproducibility & FP32 configuration
# ---------------------------------------------------------------------------
PROBE_SEEDS = [0]
HOLDOUT_SEEDS = [101, 202, 303]
POS_SCALE = 0.05  # robosuite OSC_POSE output_max[:3]
ROT_SCALE = 0.50  # robosuite OSC_POSE output_max[3:6]

# Exact local functional tip offsets verified directly from MuJoCo ToolHang XML geoms/bodies
FRAME_TIP_LOCAL = np.array([0.0438, 0.0, -0.1027], dtype=np.float64)
TOOL_HOLE1_LOCAL = np.array([-0.0935, 0.0, 0.0], dtype=np.float64)
TOOL_HOLE2_LOCAL = np.array([0.0935, 0.0, 0.0], dtype=np.float64)


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Exact SE(3) Rodrigues rotation & Adjoint Virtual-Pivot transforms
# ---------------------------------------------------------------------------
def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert robosuite [x, y, z, w] quaternion(s) to 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.stack([
        np.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], axis=-1),
        np.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], axis=-1),
        np.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], axis=-1),
    ], axis=-2)
    return R


def rodrigues_exp_np(rotvec: np.ndarray) -> np.ndarray:
    """Exact SO(3) exponential map exp([rotvec]_x) for (..., 3) vectors."""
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
    sin_t = np.sin(theta)[..., None]
    one_m_cos = (1.0 - np.cos(theta))[..., None]
    # Second-order Taylor fallback for tiny angles
    K2 = np.matmul(K, K)
    R_exact = I + sin_t * K + one_m_cos * K2
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    V = np.stack([
        np.stack([z, -vz, vy], axis=-1),
        np.stack([vz, z, -vx], axis=-1),
        np.stack([-vy, vx, z], axis=-1),
    ], axis=-2)
    R_small = I + V + 0.5 * np.matmul(V, V)
    return np.where(small[..., None], R_small, R_exact)


def wrist_to_pivot_action_chunk(
    act_chunk: np.ndarray,
    p_g_world_0: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Exact forward SE(3) adjoint transform of a wrist action chunk (H, 7) to pivot action chunk.

    Propagates lever arm p_{g,k} = R_k p_{g,0} rigidly across chunk steps k=0..H-1.
    """
    out = np.array(act_chunk, dtype=np.float64, copy=True)
    if gamma <= 1e-6:
        return out.astype(np.float32)
    p_cur = gamma * np.asarray(p_g_world_0, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for k in range(out.shape[0]):
        dtheta = ROT_SCALE * out[k, 3:6]
        dR = rodrigues_exp_np(dtheta)
        sweep_world = (dR - I3) @ p_cur
        out[k, 0:3] = out[k, 0:3] + sweep_world / POS_SCALE
        p_cur = dR @ p_cur
    return out.astype(np.float32)


def pivot_to_wrist_action_chunk(
    pivot_chunk: np.ndarray,
    p_g_world_0: np.ndarray,
    gamma: float,
    twist_preserve: bool = True,
) -> Tuple[np.ndarray, float]:
    """Exact inverse SE(3) adjoint transform (H, 7) with twist-preserving scaling."""
    out = np.array(pivot_chunk, dtype=np.float64, copy=True)
    clip_hits = 0
    if gamma <= 1e-6:
        out[:, :6] = np.clip(out[:, :6], -1.0, 1.0)
        out[:, 6] = np.clip(out[:, 6], -1.0, 1.0)
        return out.astype(np.float32), 0.0
    p_cur = gamma * np.asarray(p_g_world_0, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for k in range(out.shape[0]):
        a_rot = np.clip(out[k, 3:6], -1.0, 1.0)
        a_piv = out[k, 0:3]
        dR = rodrigues_exp_np(ROT_SCALE * a_rot)
        a_pos = a_piv - ((dR - I3) @ p_cur) / POS_SCALE
        max_abs = float(max(np.max(np.abs(a_pos)), np.max(np.abs(a_rot))))
        if max_abs > 1.0:
            clip_hits += 1
            if twist_preserve:
                # Synchronous twist-preserving scaling keeps instantaneous RCM pivot intact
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


# ---------------------------------------------------------------------------
# Task-specific observation & virtual-pivot extraction (zero extra privilege!)
# ---------------------------------------------------------------------------
def extract_flat_obs_from_dict(obs: Dict[str, np.ndarray], task: str) -> np.ndarray:
    """Construct identical flat low-dim state vector from live robosuite obs dict."""
    parts = [
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32).ravel(),
        np.asarray(obs["robot0_eef_quat"], dtype=np.float32).ravel(),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).ravel(),
        np.asarray(obs["object-state"], dtype=np.float32).ravel(),
    ]
    return np.concatenate(parts, axis=0)


def extract_flat_obs_from_hdf5(demo_obs) -> np.ndarray:
    """Construct identical flat low-dim state sequence (T, D) from RoboMimic HDF5."""
    return np.concatenate([
        demo_obs["robot0_eef_pos"][:].astype(np.float32),
        demo_obs["robot0_eef_quat"][:].astype(np.float32),
        demo_obs["robot0_gripper_qpos"][:].astype(np.float32),
        demo_obs["object"][:].astype(np.float32),
    ], axis=-1)


def compute_pivot_lever_from_flat_obs(
    flat_obs: np.ndarray,
    task: str,
) -> Tuple[np.ndarray, float, int]:
    """Compute world-frame virtual pivot lever p_g = x_pivot - x_eef and grasp gate gamma in [0, 1].

    Uses ONLY fields already present in flat_obs (zero privileged state).
    Returns: (p_g_world (3,), gamma (float), active_obj_id (0=none, 1=primary, 2=secondary))
    """
    eef_pos = flat_obs[0:3].astype(np.float64)
    grip_q = flat_obs[7:9].astype(np.float64)
    obj = flat_obs[9:].astype(np.float64)
    grip_width = abs(float(grip_q[0] - grip_q[1]))
    closed = grip_width < 0.068

    if task == "square":
        nut_pos = obj[0:3]
        rel = nut_pos - eef_pos
        dist = float(np.linalg.norm(rel))
        lifted = nut_pos[2] > 0.845
        if (closed and dist < 0.14) or (lifted and dist < 0.16):
            return rel, 1.0, 1
        return np.zeros(3, dtype=np.float64), 0.0, 0

    elif task == "tool_hang":
        # obj layout in robosuite ToolHang (44 dims):
        # 0:3 base_pos, 3:7 base_quat, 7:14 base_to_eef,
        # 14:17 frame_pos, 17:21 frame_quat, 21:28 frame_to_eef,
        # 28:31 tool_pos, 31:35 tool_quat, 35:42 tool_to_eef,
        # 42 frame_is_assembled, 43 tool_on_frame
        base_pos = obj[0:3]
        frame_pos = obj[14:17]
        frame_quat = obj[17:21]
        tool_pos = obj[28:31]
        tool_quat = obj[31:35]
        frame_assembled = float(obj[42]) > 0.5 if obj.shape[0] > 42 else False

        d_frame = float(np.linalg.norm(frame_pos - eef_pos))
        d_tool = float(np.linalg.norm(tool_pos - eef_pos))

        # Stage 1: grasping the L-shaped frame -> virtual pivot is frame_tip_cylinder
        if (not frame_assembled) and ((closed and d_frame < 0.22) or (frame_pos[2] > 0.865 and d_frame < 0.25)):
            R_f = quat_xyzw_to_rotmat(frame_quat)
            tip_pos = frame_pos + R_f @ FRAME_TIP_LOCAL
            return tip_pos - eef_pos, 1.0, 1

        # Stage 2: grasping the dual-hole wrench tool -> virtual pivot is the hanging hole closer to the hook
        if (closed and d_tool < 0.14) or (tool_pos[2] > 0.865 and d_tool < 0.18):
            R_t = quat_xyzw_to_rotmat(tool_quat)
            h1 = tool_pos + R_t @ TOOL_HOLE1_LOCAL
            h2 = tool_pos + R_t @ TOOL_HOLE2_LOCAL
            # Hook sits near frame top; pick the hole closer to the assembled frame/base top
            hook_ref = frame_pos + np.array([0.0, 0.0, 0.09], dtype=np.float64)
            target_hole = h1 if np.linalg.norm(h1 - hook_ref) <= np.linalg.norm(h2 - hook_ref) else h2
            return target_hole - eef_pos, 1.0, 2

        return np.zeros(3, dtype=np.float64), 0.0, 0

    raise ValueError(f"Unknown task: {task}")


# ---------------------------------------------------------------------------
# Conditional Flow Matching Action-Chunking Policy (strict FP32)
# ---------------------------------------------------------------------------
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
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.silu(self.norm(x)))
        h = self.drop(F.silu(h))
        return x + self.fc2(h)


class ChunkFlowPolicy(nn.Module):
    """Lightweight high-capacity Residual MLP Conditional Flow Matching policy (~1.2M params, FP32)."""

    def __init__(self, obs_dim: int, obs_horizon: int, pred_horizon: int, act_dim: int = 7, hidden: int = 512):
        super().__init__()
        self.obs_dim = obs_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.act_dim = act_dim
        self.flat_act_dim = pred_horizon * act_dim
        self.time_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim * obs_horizon + self.flat_act_dim + 64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(4)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, self.flat_act_dim)

    def forward(self, obs_seq: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        h = torch.cat([obs_seq, x_t, te], dim=-1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(F.silu(self.out_norm(h)))

    @torch.no_grad()
    def sample(self, obs_seq: torch.Tensor, n_steps: int = 6, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        B = obs_seq.shape[0]
        x = torch.randn((B, self.flat_act_dim), device=obs_seq.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((B,), i * dt, device=obs_seq.device, dtype=torch.float32)
            v0 = self.forward(obs_seq, x, t0)
            # Midpoint (RK2) ODE integration for crisp flow trajectories
            t_mid = torch.full((B,), (i + 0.5) * dt, device=obs_seq.device, dtype=torch.float32)
            v_mid = self.forward(obs_seq, x + 0.5 * dt * v0, t_mid)
            x = x + dt * v_mid
        return x.view(B, self.pred_horizon, self.act_dim)


# ---------------------------------------------------------------------------
# Dataset builder & mean fixed-pivot calibration
# ---------------------------------------------------------------------------
def load_demos_and_build_dataset(
    hdf5_path: str,
    task: str,
    obs_horizon: int = 2,
    pred_horizon: int = 8,
    max_train_demos: int = 200,
) -> Dict:
    with h5py.File(hdf5_path, "r") as f:
        data = f["data"]
        env_args = json.loads(data.attrs["env_args"])
        demo_keys = sorted(list(data.keys()), key=lambda s: int(s.split("_")[1]))
        train_keys = demo_keys[:max_train_demos]

        obs_seqs = []
        wrist_chunks = []
        pivot_chunks = []
        p_g_worlds = []
        gammas = []
        eef_quats = []
        body_levers_by_obj = {1: [], 2: []}

        for dk in train_keys:
            obs_arr = extract_flat_obs_from_hdf5(data[dk]["obs"])
            act_arr = data[dk]["actions"][:].astype(np.float32)
            T = act_arr.shape[0]
            for t in range(T):
                # Build obs history [t - obs_horizon + 1 .. t] with edge padding
                idxs = [max(0, t - obs_horizon + 1 + j) for j in range(obs_horizon)]
                obs_seq = obs_arr[idxs].reshape(-1)
                # Build action chunk [t .. t + pred_horizon - 1] with last-step padding
                a_idxs = [min(T - 1, t + k) for k in range(pred_horizon)]
                a_chunk = act_arr[a_idxs]

                p_g_w, gamma, obj_id = compute_pivot_lever_from_flat_obs(obs_arr[t], task)
                p_chunk = wrist_to_pivot_action_chunk(a_chunk, p_g_w, gamma)

                obs_seqs.append(obs_seq)
                wrist_chunks.append(a_chunk)
                pivot_chunks.append(p_chunk)
                p_g_worlds.append(p_g_w.astype(np.float32))
                gammas.append(np.float32(gamma))
                q_ee = obs_arr[t, 3:7].astype(np.float64)
                eef_quats.append(q_ee.astype(np.float32))
                if gamma > 0.5 and obj_id in body_levers_by_obj:
                    R_ee = quat_xyzw_to_rotmat(q_ee)
                    body_levers_by_obj[obj_id].append(R_ee.T @ p_g_w)

    # Compute constant mean body-frame lever arm for Veto-1 FixedMeanPivot baseline
    mean_body_lever = {}
    for oid in (1, 2):
        if body_levers_by_obj[oid]:
            mean_body_lever[oid] = np.mean(np.stack(body_levers_by_obj[oid], axis=0), axis=0)
        else:
            mean_body_lever[oid] = np.zeros(3, dtype=np.float64)

    # Build fixed-mean-pivot training targets
    fixed_chunks = []
    for i in range(len(obs_seqs)):
        gamma = float(gammas[i])
        if gamma > 0.5:
            # Determine active object ID identically from last obs frame
            last_obs = obs_seqs[i].reshape(obs_horizon, -1)[-1]
            _, g_i, oid = compute_pivot_lever_from_flat_obs(last_obs, task)
            R_ee = quat_xyzw_to_rotmat(eef_quats[i])
            p_const_w = R_ee @ mean_body_lever.get(oid, np.zeros(3))
            fixed_chunks.append(wrist_to_pivot_action_chunk(wrist_chunks[i], p_const_w, g_i))
        else:
            fixed_chunks.append(wrist_chunks[i])

    obs_mat = np.stack(obs_seqs, axis=0).astype(np.float32)
    obs_mean = obs_mat.mean(axis=0)
    obs_std = np.maximum(obs_mat.std(axis=0), 1e-3)

    wrist_mat = np.stack(wrist_chunks, axis=0).astype(np.float32)
    fixed_mat = np.stack(fixed_chunks, axis=0).astype(np.float32)
    pivot_mat = np.stack(pivot_chunks, axis=0).astype(np.float32)

    return {
        "env_args": env_args,
        "obs_dim": obs_mat.shape[1] // obs_horizon,
        "obs_norm": (obs_mat - obs_mean) / obs_std,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "wrist_chunks": wrist_mat,
        "fixed_chunks": fixed_mat,
        "pivot_chunks": pivot_mat,
        "mean_body_lever": {k: v.tolist() for k, v in mean_body_lever.items()},
        "n_samples": obs_mat.shape[0],
        "n_train_demos": len(train_keys),
    }


def train_flow_arm(
    obs_norm: np.ndarray,
    act_chunks: np.ndarray,
    obs_dim: int,
    obs_horizon: int,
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
    N = obs_norm.shape[0]
    flat_act = act_chunks.reshape(N, -1)
    act_mean = flat_act.mean(axis=0).astype(np.float32)
    act_std = np.maximum(flat_act.std(axis=0), 1e-2).astype(np.float32)
    act_norm = (flat_act - act_mean) / act_std

    obs_t = torch.from_numpy(obs_norm).to(device=device, dtype=torch.float32)
    act_t = torch.from_numpy(act_norm).to(device=device, dtype=torch.float32)

    model = ChunkFlowPolicy(obs_dim, obs_horizon, pred_horizon, act_dim=7, hidden=512).to(device)
    ema_model = copy.deepcopy(model)
    model_params = list(model.parameters())
    ema_params = list(ema_model.parameters())
    opt = torch.optim.AdamW(model_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            ob = obs_t[idx]
            x1 = act_t[idx]
            x0 = torch.randn_like(x1)
            t = torch.rand((x1.shape[0],), device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
            v_target = x1 - x0
            v_pred = model(ob, xt, t)
            loss = F.mse_loss(v_pred, v_target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_params, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 0.01)
        sched.step()
    elapsed = time.time() - t0
    print(f"  [TRAIN {label}] samples={N} epochs={epochs} final_loss={float(loss.item()):.4f} elapsed={elapsed:.1f}s", flush=True)
    ema_model.eval()
    return ema_model, act_mean, act_std, elapsed


# ---------------------------------------------------------------------------
# Veto-1 Classic 10-line C1 Cubic Hermite + Critically Damped Filter
# ---------------------------------------------------------------------------
def apply_veto1_hermite_filter(
    chunk: np.ndarray,
    prev_act: Optional[np.ndarray],
    prev_vel: Optional[np.ndarray],
    alpha: float = 0.65,
) -> np.ndarray:
    """Classic 10-line C1 cubic Hermite boundary blend + 2nd-order critically damped smoothing."""
    out = np.array(chunk, dtype=np.float32, copy=True)
    if prev_act is None:
        return np.clip(out, -1.0, 1.0)
    # C1 cubic Hermite blend on the first 3 steps of the new chunk (pose dims 0:6)
    p0 = prev_act[:6]
    m0 = np.zeros(6, dtype=np.float32) if prev_vel is None else prev_vel[:6]
    p1 = out[min(2, out.shape[0] - 1), :6]
    m1 = out[min(3, out.shape[0] - 1), :6] - out[min(2, out.shape[0] - 1), :6]
    for k, s in enumerate([0.33, 0.67]):
        if k < out.shape[0]:
            h00 = 2 * s**3 - 3 * s**2 + 1
            h10 = s**3 - 2 * s**2 + s
            h01 = -2 * s**3 + 3 * s**2
            h11 = s**3 - s**2
            out[k, :6] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    # Critically damped exponential filter on pose channels
    y = prev_act[:6].copy()
    for k in range(out.shape[0]):
        y = alpha * out[k, :6] + (1.0 - alpha) * y
        out[k, :6] = y
    return np.clip(out, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Paired CRN Closed-Loop Evaluation on Public 3D robosuite
# ---------------------------------------------------------------------------
def verify_toolhang_quaternion_convention(env) -> None:
    """Runtime guard ensuring quat_xyzw_to_rotmat matches MuJoCo body_xmat exactly."""
    obs = env.reset()
    fid = env.sim.model.body_name2id("frame_root")
    R_sim = env.sim.data.body_xmat[fid].reshape(3, 3)
    R_obs = quat_xyzw_to_rotmat(obs["frame_quat"])
    err = float(np.max(np.abs(R_sim - R_obs)))
    assert err < 1e-4, f"Quaternion convention mismatch! max_err={err}"


def eval_arm_on_env(
    env,
    task: str,
    arm_name: str,
    model: ChunkFlowPolicy,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    act_mean: np.ndarray,
    act_std: np.ndarray,
    mean_body_lever: Dict[int, np.ndarray],
    init_states: List[Tuple[int, np.ndarray]],
    obs_horizon: int,
    exec_horizon: int,
    max_steps: int,
    device: torch.device,
    slip_ood: bool = False,
) -> Dict:
    results = []
    for ep_idx, (ep_seed, mj_state) in enumerate(init_states):
        env.reset()
        env.sim.set_state_from_flattened(mj_state)
        env.sim.forward()
        obs = env._get_observations(force_update=True)
        flat = extract_flat_obs_from_dict(obs, task)
        obs_buf = [flat.copy() for _ in range(obs_horizon)]

        gen = torch.Generator(device=device)
        gen.manual_seed(10000 + ep_seed)

        success = False
        stage1_done = False
        slip_applied = False
        prev_act = None
        prev_vel = None
        tip_positions = []
        clip_rates = []
        step = 0

        while step < max_steps:
            obs_seq = np.concatenate(obs_buf[-obs_horizon:], axis=0)
            obs_n = ((obs_seq - obs_mean) / obs_std)[None, :]
            with torch.no_grad():
                pred = model.sample(
                    torch.from_numpy(obs_n).to(device=device, dtype=torch.float32),
                    n_steps=6,
                    generator=gen,
                ).cpu().numpy()[0]
            pred_chunk = (pred.reshape(-1) * act_std + act_mean).reshape(model.pred_horizon, 7)

            # Map predicted action chunk to physical wrist command according to arm protocol
            p_g_w, gamma, oid = compute_pivot_lever_from_flat_obs(obs_buf[-1], task)
            if arm_name == "wrist_tcp_fm":
                wrist_chunk = np.clip(pred_chunk, -1.0, 1.0)
                c_rate = 0.0
            elif arm_name == "veto1_wrist_hermite":
                wrist_chunk = apply_veto1_hermite_filter(pred_chunk, prev_act, prev_vel)
                c_rate = 0.0
            elif arm_name == "veto1_fixed_mean_pivot":
                if gamma > 0.5:
                    R_ee = quat_xyzw_to_rotmat(obs_buf[-1][3:7])
                    p_const_w = R_ee @ mean_body_lever.get(oid, np.zeros(3))
                    wrist_chunk, c_rate = pivot_to_wrist_action_chunk(pred_chunk, p_const_w, gamma, twist_preserve=True)
                else:
                    wrist_chunk = np.clip(pred_chunk, -1.0, 1.0)
                    c_rate = 0.0
            elif arm_name == "oracle_adjoint_pivot":
                wrist_chunk, c_rate = pivot_to_wrist_action_chunk(pred_chunk, p_g_w, gamma, twist_preserve=True)
            else:
                raise ValueError(f"Unknown arm: {arm_name}")
            clip_rates.append(c_rate)

            for k in range(exec_horizon):
                if step >= max_steps:
                    break
                a = wrist_chunk[k]
                if prev_act is not None:
                    prev_vel = a - prev_act
                prev_act = a.copy()

                obs, reward, done, info = env.step(a)
                flat = extract_flat_obs_from_dict(obs, task)
                step += 1

                # Controlled paired in-hand slip OOD perturbation (applied once on first lift)
                if slip_ood and task == "square" and (not slip_applied):
                    nut_z = float(flat[9 + 2])
                    eef_p = flat[0:3]
                    dist = float(np.linalg.norm(flat[9:12] - eef_p))
                    if nut_z > 0.865 and dist < 0.13:
                        rng_slip = np.random.RandomState(50000 + ep_seed)
                        # Shift nut by +/-2.0 cm along its handle axis in MuJoCo qpos (paired across arms)
                        qpos = env.sim.data.qpos.copy()
                        jid = env.sim.model.joint_name2id("SquareNut_joint0")
                        adr = env.sim.model.jnt_qposadr[jid]
                        R_nut = quat_xyzw_to_rotmat(flat[9 + 3 : 9 + 7])
                        shift_mag = rng_slip.choice([-0.022, 0.022])
                        shift_w = R_nut @ np.array([shift_mag, rng_slip.uniform(-0.008, 0.008), 0.0])
                        qpos[adr : adr + 3] += shift_w
                        env.sim.data.qpos[:] = qpos
                        env.sim.forward()
                        obs = env._get_observations(force_update=True)
                        flat = extract_flat_obs_from_dict(obs, task)
                        slip_applied = True

                obs_buf.append(flat.copy())

                # Track functional tip trajectory for parasitic jerk metric
                pg_now, g_now, _ = compute_pivot_lever_from_flat_obs(flat, task)
                if g_now > 0.5:
                    tip_positions.append((flat[0:3] + pg_now).copy())

                if task == "tool_hang" and flat.shape[0] > 9 + 42 and flat[9 + 42] > 0.5:
                    stage1_done = True
                if env._check_success():
                    success = True
                    break
            if success:
                break

        # Compute tip jerk (3rd finite difference norm) during grasped contact phase
        if len(tip_positions) >= 5:
            tp = np.stack(tip_positions, axis=0)
            jerk = np.linalg.norm(np.diff(tp, n=3, axis=0), axis=1)
            tip_jerk_p95 = float(np.percentile(jerk, 95))
        else:
            tip_jerk_p95 = float("nan")

        results.append({
            "ep_seed": int(ep_seed),
            "success": int(success),
            "stage1_done": int(stage1_done or success),
            "steps": int(step),
            "tip_jerk_p95": tip_jerk_p95,
            "clip_rate": float(np.mean(clip_rates)) if clip_rates else 0.0,
        })

    sr = float(np.mean([r["success"] for r in results]))
    s1 = float(np.mean([r["stage1_done"] for r in results]))
    jerks = [r["tip_jerk_p95"] for r in results if not math.isnan(r["tip_jerk_p95"])]
    return {
        "arm": arm_name,
        "sr": sr,
        "stage1_sr": s1,
        "n_episodes": len(results),
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "tip_jerk_p95_med": float(np.median(jerks)) if jerks else float("nan"),
        "clip_rate_mean": float(np.mean([r["clip_rate"] for r in results])),
        "episodes": results,
    }


def run_benchmark_probe(
    task: str,
    hdf5_path: str,
    epochs: int,
    n_eval: int,
    max_steps: int,
    device: torch.device,
    run_slip_ood: bool = False,
) -> Dict:
    import robosuite as suite

    print(f"\n================ NV9-03 Stage-0a: {task} ================", flush=True)
    obs_horizon = 2
    pred_horizon = 8
    exec_horizon = 4
    ds = load_demos_and_build_dataset(
        hdf5_path=hdf5_path,
        task=task,
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        max_train_demos=270 if task == "square" else 180,
    )
    print(
        f"Loaded {task}: demos={ds['n_train_demos']}, samples={ds['n_samples']}, "
        f"obs_dim={ds['obs_dim']}, mean_body_lever={ds['mean_body_lever']}",
        flush=True,
    )

    # Create official robosuite environment & collect paired CRN initial states
    ea = ds["env_args"]
    env = suite.make(ea["env_name"], **ea["env_kwargs"])
    if task == "tool_hang":
        verify_toolhang_quaternion_convention(env)
        print("[GUARD OK] ToolHang quaternion xyzw convention verified against MuJoCo body_xmat.", flush=True)

    # Paired CRN initial states (independent from training demos)
    init_states = []
    t0_obs_check = {}
    for i in range(n_eval):
        ep_seed = 1000 + i
        np.random.seed(ep_seed)
        obs0 = env.reset()
        st = env.sim.get_state().flatten().copy()
        init_states.append((ep_seed, st))
        if i == 0:
            flat0 = extract_flat_obs_from_dict(obs0, task)
            for arm_k in ["wrist_tcp_fm", "veto1_wrist_hermite", "veto1_fixed_mean_pivot", "oracle_adjoint_pivot"]:
                t0_obs_check[arm_k] = flat0.copy()

    # Mandatory pre-GPU G8 & zero-t0-leakage assertions
    t0_info = tier1_harness.assert_zero_t0_leakage(t0_obs_check, atol=1e-6)
    arm_configs = {
        arm_k: {
            "action_dim": 7,
            "obs_dim": int(ds["obs_dim"]),
            "max_steps": int(max_steps),
            "action_limit": 1.0,
            "control_hz": 20.0,
        }
        for arm_k in ["wrist_tcp_fm", "veto1_wrist_hermite", "veto1_fixed_mean_pivot", "oracle_adjoint_pivot"]
    }
    tier1_harness.assert_arm_parity(arm_configs)
    print(f"[PREFLIGHT OK] {task} | parity=True | t0_info={t0_info}", flush=True)

    # Train 3 distinct policies (veto1_wrist_hermite evaluates the exact wrist_tcp_fm weights with Hermite filter)
    seed = PROBE_SEEDS[0]
    m_wrist, am_w, as_w, tw = train_flow_arm(
        ds["obs_norm"], ds["wrist_chunks"], ds["obs_dim"], obs_horizon, pred_horizon,
        epochs=epochs, batch_size=2048, lr=8e-4, seed=seed, device=device, label=f"{task}/wrist_tcp_fm",
    )
    m_fixed, am_f, as_f, tf = train_flow_arm(
        ds["obs_norm"], ds["fixed_chunks"], ds["obs_dim"], obs_horizon, pred_horizon,
        epochs=epochs, batch_size=2048, lr=8e-4, seed=seed, device=device, label=f"{task}/veto1_fixed_mean_pivot",
    )
    m_oracle, am_o, as_o, to = train_flow_arm(
        ds["obs_norm"], ds["pivot_chunks"], ds["obs_dim"], obs_horizon, pred_horizon,
        epochs=epochs, batch_size=2048, lr=8e-4, seed=seed, device=device, label=f"{task}/oracle_adjoint_pivot",
    )

    mean_body_lever_np = {int(k): np.asarray(v, dtype=np.float64) for k, v in ds["mean_body_lever"].items()}
    arm_models = [
        ("wrist_tcp_fm", m_wrist, am_w, as_w),
        ("veto1_wrist_hermite", m_wrist, am_w, as_w),
        ("veto1_fixed_mean_pivot", m_fixed, am_f, as_f),
        ("oracle_adjoint_pivot", m_oracle, am_o, as_o),
    ]

    nominal_res = {}
    for arm_name, mdl, am, astd in arm_models:
        r = eval_arm_on_env(
            env, task, arm_name, mdl, ds["obs_mean"], ds["obs_std"], am, astd,
            mean_body_lever_np, init_states, obs_horizon, exec_horizon, max_steps, device, slip_ood=False,
        )
        nominal_res[arm_name] = r
        print(
            f"  [EVAL {task}/nominal] {arm_name:24s} | SR={r['sr']*100:5.1f}% | "
            f"Stage1={r['stage1_sr']*100:5.1f}% | TipJerk95={r['tip_jerk_p95_med']:.5f} | Clip={r['clip_rate_mean']*100:4.1f}%",
            flush=True,
        )

    slip_res = {}
    if run_slip_ood and task == "square":
        for arm_name, mdl, am, astd in arm_models:
            r = eval_arm_on_env(
                env, task, arm_name, mdl, ds["obs_mean"], ds["obs_std"], am, astd,
                mean_body_lever_np, init_states, obs_horizon, exec_horizon, max_steps, device, slip_ood=True,
            )
            slip_res[arm_name] = r
            print(
                f"  [EVAL {task}/slip_ood] {arm_name:24s} | SR={r['sr']*100:5.1f}% | "
                f"TipJerk95={r['tip_jerk_p95_med']:.5f} | Clip={r['clip_rate_mean']*100:4.1f}%",
                flush=True,
            )

    env.close()

    # Gate-0 quantitative verdict on nominal (and slip_ood if enabled)
    gate0_nominal = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=nominal_res["oracle_adjoint_pivot"]["sr"],
        baseline_srs={
            "wrist_tcp_fm": nominal_res["wrist_tcp_fm"]["sr"],
            "veto1_wrist_hermite": nominal_res["veto1_wrist_hermite"]["sr"],
            "veto1_fixed_mean_pivot": nominal_res["veto1_fixed_mean_pivot"]["sr"],
        },
        probe_seeds=PROBE_SEEDS,
        tier1_holdout_seeds=HOLDOUT_SEEDS,
    )
    print(f"  [GATE-0 {task}/nominal] {gate0_nominal}", flush=True)

    gate0_slip = None
    if slip_res:
        gate0_slip = tier1_harness.evaluate_gate0_probe(
            oracle_or_nominal_sr=slip_res["oracle_adjoint_pivot"]["sr"],
            baseline_srs={
                "wrist_tcp_fm": slip_res["wrist_tcp_fm"]["sr"],
                "veto1_wrist_hermite": slip_res["veto1_wrist_hermite"]["sr"],
                "veto1_fixed_mean_pivot": slip_res["veto1_fixed_mean_pivot"]["sr"],
            },
            probe_seeds=PROBE_SEEDS,
            tier1_holdout_seeds=HOLDOUT_SEEDS,
        )
        print(f"  [GATE-0 {task}/slip_ood] {gate0_slip}", flush=True)

    return {
        "task": task,
        "n_train_demos": ds["n_train_demos"],
        "n_samples": ds["n_samples"],
        "mean_body_lever": ds["mean_body_lever"],
        "nominal": nominal_res,
        "slip_ood": slip_res,
        "gate0_nominal": gate0_nominal,
        "gate0_slip": gate0_slip,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--square-hdf5", default="/content/nv9_03_causal_semigroup/data/square_mh_low_dim_v141.hdf5")
    parser.add_argument("--toolhang-hdf5", default="/content/nv9_01_moreau_dsal/data/tool_hang_ph_low_dim_v141.hdf5")
    parser.add_argument("--out-json", default="/content/nv9_03_adjoint_pivot/stage0a_results.json")
    parser.add_argument("--square-epochs", type=int, default=240)
    parser.add_argument("--toolhang-epochs", type=int, default=260)
    parser.add_argument("--n-eval-square", type=int, default=30)
    parser.add_argument("--n-eval-toolhang", type=int, default=25)
    args = parser.parse_args()

    tier1_harness.enforce_strict_fp32(seed=PROBE_SEEDS[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[START NV9-03 Stage-0a] device={device} | fp32_strict=True | "
        f"tf32={torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False}",
        flush=True,
    )
    t_all = time.time()

    summary = {
        "idea_id": "NV9-03",
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds": HOLDOUT_SEEDS,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tasks": {},
    }

    if os.path.exists(args.square_hdf5):
        summary["tasks"]["square_mh"] = run_benchmark_probe(
            task="square",
            hdf5_path=args.square_hdf5,
            epochs=args.square_epochs,
            n_eval=args.n_eval_square,
            max_steps=260,
            device=device,
            run_slip_ood=True,
        )

    if os.path.exists(args.toolhang_hdf5):
        summary["tasks"]["tool_hang_ph"] = run_benchmark_probe(
            task="tool_hang",
            hdf5_path=args.toolhang_hdf5,
            epochs=args.toolhang_epochs,
            n_eval=args.n_eval_toolhang,
            max_steps=500,
            device=device,
            run_slip_ood=False,
        )

    summary["total_elapsed_sec"] = round(time.time() - t_all, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tier1_harness.atomic_write_json_no_bom(out_p, summary)
    print(f"\n[DONE NV9-03 Stage-0a] total={summary['total_elapsed_sec']}s | saved={out_p}", flush=True)


if __name__ == "__main__":
    main()
