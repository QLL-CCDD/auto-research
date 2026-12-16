#!/usr/bin/env python3
"""
NV8-06 Stage-0a/0b Steelman Duel: PI-DSAL (Plant-Invariant 1-Step Continuous Dynamical Action Head)
====================================================================================================
Pure-offline nominal-demo training (<2.2M 1-step continuous-time action head, zero online RL,
zero force/telemetry sensors, zero target-domain rollouts) for zero-shot persistent plant shifts:
  - R0_nom    : Nominal 500Hz robosuite OSC_POSE (non-degradation guard)
  - R1_load35 : Persistent -35N downward wrench on robot0_link7 (unknown heavy payload droop)
  - R2_kp035  : 0.35x OSC_POSE impedance stiffness (compliant safety mode / actuator lag)
  - R3_act045 : 0.45x actuator gain scaling (degraded/weak actuators + severe [-1,1] saturation)
  - R4_act180 : 1.80x actuator gain scaling (cross-embodiment over-gain / positive-feedback hazard)

Strict Arm Parity (G8) & Zero-Leakage (t=0 max_diff=0.0):
  All 6 arms share identical obs_dim, hist_dim (L=6), action_dim=7, max_steps=400, control_hz=20,
  action_limit=1.0, and symmetric use_hermite=False. Strict torch.float32 (allow_tf32=False).

6 Arms (incl. 2026-09~2026-12 steelmen & causal ablations):
  1. dsal_nom             : Exact DSAL (arXiv:2612.14443) 1-step continuous head with same hist input
  2. veto1_aw_dob         : Anti-Windup Contact-Gated DOB Veto-1 wrapper on dsal_nom
  3. steelman_roboada_idm : RoboAda-style (arXiv:2611.30209) online IDM affine hypothesis weighting on dsal_nom
  4. ablation_tear_clip   : TeAR-style (arXiv:2609.36182 Eq.6) counterfactual hard-clip scaling/bias (no lag, no retiming)
  5. ablation_no_cres     : PI-DSAL ablation dropping demonstration contact residuals in history (tests Contact Windup)
  6. ours_pi_dsal         : Locked primary method (counterfactual affine+lag inverse plant preserving contact residuals
                            + saturation-preserving continuous-time retiming with synchronized gripper timing + Plant-ID aux)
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
from copy import deepcopy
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


def _quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for robosuite xyzw quaternions."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], axis=-1)


def _quat_inv_np(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] = -out[..., :3]
    return out


def _quat_to_axisangle_np(q: np.ndarray) -> np.ndarray:
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
    # Canonical hemisphere w >= 0
    sign = np.where(q[..., 3:4] < 0.0, -1.0, 1.0)
    q = q * sign
    v = q[..., :3]
    w = np.clip(q[..., 3], -1.0, 1.0)
    vn = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(vn, w[..., None])
    axis = v / np.where(vn > 1e-8, vn, 1.0)
    return np.where(vn > 1e-8, axis * ang, 2.0 * v)


def _delta_pose_6d(p0: np.ndarray, q0: np.ndarray, p1: np.ndarray, q1: np.ndarray) -> np.ndarray:
    dp = p1 - p0
    dq = _quat_mul_np(q1, _quat_inv_np(q0))
    dr = _quat_to_axisangle_np(dq)
    return np.concatenate([dp, dr], axis=-1).astype(np.float32)


def extract_env_obs(obs_dict: dict[str, Any]) -> np.ndarray:
    parts = [
        np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32).reshape(-1),
        np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32).reshape(-1),
        np.asarray(obs_dict["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
        np.asarray(obs_dict["object-state"] if "object-state" in obs_dict else obs_dict["object"], dtype=np.float32).reshape(-1),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32)


class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    def encode_np(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> "Normalizer":
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def load_demos_with_dx(hdf5_path: str, max_demos: int = 200) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    demos: list[dict[str, np.ndarray]] = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        keys = sorted(list(f["data"].keys()), key=lambda s: int(s.split("_")[1]))[:max_demos]
        for k in keys:
            g = f[f"data/{k}"]
            pos = np.asarray(g["obs/robot0_eef_pos"][:], dtype=np.float32)
            quat = np.asarray(g["obs/robot0_eef_quat"][:], dtype=np.float32)
            gq = np.asarray(g["obs/robot0_gripper_qpos"][:], dtype=np.float32)
            obj = np.asarray(g["obs/object"][:], dtype=np.float32)
            obs = np.concatenate([pos, quat, gq, obj], axis=-1).astype(np.float32)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            T_len = len(acts)
            # Compute per-step real 6D EEF displacement dx[t] = pose[t+1] (-) pose[t]
            dx = np.zeros((T_len, 6), dtype=np.float32)
            if T_len >= 2:
                dx[:-1] = _delta_pose_6d(pos[:-1], quat[:-1], pos[1:], quat[1:])
                dx[-1] = dx[-2]
            demos.append({"obs": obs, "actions": acts, "dx": dx})
    return demos, env_args


def calibrate_per_axis_gains(demos: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, dict[str, Any]]:
    A = np.concatenate([d["actions"][:-1, :6] for d in demos], axis=0).astype(np.float64)
    DX = np.concatenate([d["dx"][:-1, :6] for d in demos], axis=0).astype(np.float64)
    g = np.zeros(6, dtype=np.float64)
    r2 = np.zeros(6, dtype=np.float64)
    for i in range(6):
        denom = float(np.sum(A[:, i] ** 2)) + 1e-12
        g[i] = float(np.sum(A[:, i] * DX[:, i]) / denom)
        pred = g[i] * A[:, i]
        ss_res = float(np.sum((DX[:, i] - pred) ** 2))
        ss_tot = float(np.sum((DX[:, i] - np.mean(DX[:, i])) ** 2)) + 1e-12
        r2[i] = 1.0 - ss_res / ss_tot
    meta = {"g_6d": [round(float(x), 6) for x in g], "r2_6d": [round(float(x), 4) for x in r2]}
    return g.astype(np.float32), meta


def build_offline_windows(
    demos: list[dict[str, np.ndarray]],
    hist_len: int = 6,
    pred_horizon: int = 16,
    ext_horizon: int = 20,
) -> tuple[dict[str, np.ndarray], Normalizer]:
    """Build synchronized (obs_2frame, hist_dx, hist_act, hist_dx_prev, fut_act, fut_dx_prev, fut_mask)."""
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))

    obs_2f_list, hist_dx_list, hist_ac_prev_list, hist_act_list, hist_valid_list = [], [], [], [], []
    fut_act_list, fut_ac_prev_list, fut_mask_list = [], [], []

    for d in demos:
        ob = d["obs"]
        ac = d["actions"]
        dx = d["dx"]
        T_len = len(ac)
        for t in range(T_len):
            o0 = ob[max(0, t - 1)]
            o1 = ob[t]
            obs_2f_list.append(np.concatenate([obs_norm.encode_np(o0), obs_norm.encode_np(o1)], axis=0))

            h_dx = np.zeros((hist_len, 6), dtype=np.float32)
            h_acp = np.zeros((hist_len, 6), dtype=np.float32)
            h_ac = np.zeros((hist_len, 6), dtype=np.float32)
            h_val = np.zeros((hist_len,), dtype=np.float32)
            for j in range(hist_len):
                # j = hist_len - 1 is most recent step (t - 1)
                idx = t - (hist_len - j)
                if idx >= 0:
                    h_dx[j] = dx[idx]
                    h_ac[j] = ac[idx, :6]
                    h_acp[j] = ac[idx - 1, :6] if idx - 1 >= 0 else ac[idx, :6]
                    h_val[j] = 1.0
            hist_dx_list.append(h_dx)
            hist_ac_prev_list.append(h_acp)
            hist_act_list.append(h_ac)
            hist_valid_list.append(h_val)

            f_ac = np.zeros((ext_horizon, 7), dtype=np.float32)
            f_acp = np.zeros((ext_horizon, 6), dtype=np.float32)
            f_mk = np.zeros((pred_horizon,), dtype=np.float32)
            for m in range(ext_horizon):
                idx = min(t + m, T_len - 1)
                f_ac[m] = ac[idx]
                f_acp[m] = ac[idx - 1, :6] if idx - 1 >= 0 else ac[idx, :6]
            for m in range(pred_horizon):
                f_mk[m] = 1.0 if (t + m) < T_len else 0.0
            fut_act_list.append(f_ac)
            fut_ac_prev_list.append(f_acp)
            fut_mask_list.append(f_mk)

    data = {
        "obs_2f": np.stack(obs_2f_list, axis=0),
        "hist_dx": np.stack(hist_dx_list, axis=0),
        "hist_ac_prev": np.stack(hist_ac_prev_list, axis=0),
        "hist_act": np.stack(hist_act_list, axis=0),
        "hist_valid": np.stack(hist_valid_list, axis=0),
        "fut_act": np.stack(fut_act_list, axis=0),
        "fut_ac_prev": np.stack(fut_ac_prev_list, axis=0),
        "fut_mask": np.stack(fut_mask_list, axis=0),
    }
    return data, obs_norm


class PlantInvariantDSALHead(nn.Module):
    """
    Lightweight (<2.2M) 1-Step Continuous-Time Dynamical Action Head with
    End-to-End 64-D In-Context Plant Encoder + lightweight 13-D physical regularization.
    Shared identically across ALL trained arms for 100% G8 architectural parity.
    """

    def __init__(
        self,
        obs_dim: int,
        hist_len: int = 6,
        act_dim: int = 7,
        horizon: int = 16,
        hidden: int = 512,
        plant_dim: int = 64,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hist_len = hist_len
        self.act_dim = act_dim
        self.horizon = horizon
        # History features per step: [dx/g (6), a_sent (6), res=dx/g-a_sent (6), valid (1)] = 19
        self.hist_feat_dim = 19
        self.plant_enc = nn.Sequential(
            nn.Linear(hist_len * self.hist_feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, plant_dim),
        )
        self.aux_plant_head = nn.Linear(plant_dim, 13)

        # Sinusoidal continuous query-time embedding (arbitrary tau in [0, H*dt])
        self.t_freqs = nn.Parameter(torch.linspace(1.0, 16.0, 16) * math.pi, requires_grad=False)
        t_dim = 32
        in_dim = obs_dim + act_dim + plant_dim
        self.ctx_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(t_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * 2),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.out_head = nn.Linear(hidden, act_dim)

    def encode_plant(self, hist_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = hist_feat.reshape(hist_feat.shape[0], -1)
        z_p = self.plant_enc(flat)
        phi_hat = self.aux_plant_head(z_p)
        return z_p, phi_hat

    def forward_taus(
        self,
        obs: torch.Tensor,
        a_s: torch.Tensor,
        hist_feat: torch.Tensor,
        taus: torch.Tensor,
        dt: float = 0.05,
        zero_plant: bool = False,
        phi_noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K = taus.shape
        z_p, phi_hat = self.encode_plant(hist_feat)
        if zero_plant:
            z_p = torch.zeros_like(z_p)
        elif self.training and phi_noise_std > 0.0:
            z_p = z_p + torch.randn_like(z_p) * phi_noise_std
        ctx = self.ctx_proj(torch.cat([obs, a_s, z_p], dim=-1))  # (B, hidden)
        tau_norm = (taus / (self.horizon * dt)).unsqueeze(-1)  # (B, K, 1)
        angles = tau_norm * self.t_freqs.view(1, 1, -1)
        t_emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, K, 32)
        scale_shift = self.time_mlp(t_emb)  # (B, K, 2*hidden)
        gamma_t, beta_t = scale_shift.chunk(2, dim=-1)
        h = ctx.unsqueeze(1) * (1.0 + 0.25 * gamma_t) + beta_t
        h = h + self.res_block(h)
        out = self.out_head(h)
        return out, phi_hat

    @torch.no_grad()
    def sample_chunk(
        self,
        obs: torch.Tensor,
        a_s: torch.Tensor,
        hist_feat: torch.Tensor,
        dt: float = 0.05,
        zero_plant: bool = False,
    ) -> torch.Tensor:
        B = obs.shape[0]
        taus = ((torch.arange(self.horizon, device=obs.device, dtype=torch.float32) + 0.5) * dt).unsqueeze(0).expand(B, -1)
        out, _ = self.forward_taus(obs, a_s, hist_feat, taus, dt=dt, zero_plant=zero_plant)
        return out


def make_hist_features(dx: torch.Tensor, act: torch.Tensor, valid: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Build normalized proprioceptive-action residual history tensor (B, L, 19)."""
    dx_n = torch.clamp(dx / g.view(1, 1, 6), -3.0, 3.0) * valid.unsqueeze(-1)
    ac_n = torch.clamp(act, -1.0, 1.0) * valid.unsqueeze(-1)
    res_n = torch.clamp(dx_n - ac_n, -3.0, 3.0) * valid.unsqueeze(-1)
    return torch.cat([dx_n, ac_n, res_n, valid.unsqueeze(-1)], dim=-1)


def synthesize_counterfactual_batch(
    arm: str,
    h_dx: torch.Tensor,
    h_acp: torch.Tensor,
    h_ac: torch.Tensor,
    h_val: torch.Tensor,
    f_ac: torch.Tensor,
    f_acp: torch.Tensor,
    g: torch.Tensor,
    taus_grid: torch.Tensor,
    dt: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Construct counterfactual inverse-plant history features (B, L, 19),
    in-flight boundary action a_s (B, 7), continuous-time target chunk y_tgt (B, H, 7),
    and normalized plant parameter target phi_tgt (B, 13).
    """
    B, L, _ = h_dx.shape
    H = taus_grid.shape[0]
    H_ext = f_ac.shape[1]
    device = h_dx.device
    g_116 = g.view(1, 1, 6)

    if arm == "dsal_nom":
        # Full-strength nominal DSAL (arXiv:2612.14443) without copy-action history shortcut
        gate = (torch.rand((B, 1), device=device) < 0.60).float()
        a_s = torch.zeros((B, 7), device=device, dtype=torch.float32)
        a_s[:, :6] = h_ac[:, -1, :]
        a_s[:, 6] = f_ac[:, 0, 6]
        da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
        a_in = a_s.clone()
        a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
        da_err = (a_in[:, :6] - f_ac[:, 0, :6]) * gate
        exp_k = torch.exp(-6.0 * taus_grid).view(1, H, 1)
        y_tgt = f_ac[:, :H, :].clone()
        y_tgt[:, :, :6] = torch.clamp(y_tgt[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
        hist_feat = torch.zeros((B, L, 19), device=device, dtype=torch.float32)
        phi_tgt = torch.zeros((B, 13), device=device, dtype=torch.float32)
        phi_tgt[:, 12] = 1.0
        return hist_feat, a_in, y_tgt, phi_tgt

    # Sample broad continuous plant distribution (30% clean nominal to protect nominal precision)
    is_shift = (torch.rand((B, 1), device=device) < 0.70).float()

    # 1. Multiplicative gain alpha in [0.32, 2.15] (isotropic base + mild per-axis jitter)
    log_a0 = torch.empty((B, 1), device=device).uniform_(math.log(0.32), math.log(2.15))
    log_aj = torch.empty((B, 6), device=device).uniform_(-0.08, 0.08)
    alpha = torch.exp((log_a0 + log_aj) * is_shift)  # (B, 6)

    # 2. Persistent additive disturbance bias b in normalized action units (covers gravity droop & lateral drag)
    has_bias = (torch.rand((B, 1), device=device) < 0.55).float() * is_shift
    b_pos = torch.empty((B, 3), device=device).uniform_(-0.28, 0.28)
    b_z = torch.empty((B, 1), device=device).uniform_(-0.68, 0.30)
    b_pos = torch.cat([b_pos[:, :2], b_z], dim=-1)
    b_rot = torch.empty((B, 3), device=device).uniform_(-0.20, 0.20)
    bias = torch.cat([b_pos, b_rot], dim=-1) * has_bias  # (B, 6)

    # 3. First-order actuator/stiffness lag gamma in [0.40, 1.0]
    if arm == "ablation_tear_clip":
        gamma = torch.ones((B, 1), device=device)
    else:
        has_lag = (torch.rand((B, 1), device=device) < 0.45).float() * is_shift
        g_raw = torch.empty((B, 1), device=device).uniform_(0.40, 0.85)
        gamma = 1.0 - has_lag * (1.0 - g_raw)  # (B, 1)

    alpha_1 = alpha.unsqueeze(1)  # (B, 1, 6)
    bias_1 = bias.unsqueeze(1)    # (B, 1, 6)
    gamma_1 = gamma.unsqueeze(1)  # (B, 1, 1)
    # Pure command-acceleration lead gain (bounded <= 1.2; zero during static contact a_t == a_{t-1}!)
    lead_gain = torch.clamp((1.0 - gamma_1) / gamma_1, max=1.2)

    # --- A) Counterfactual History Construction ---
    # Strictly contact-windup-free command acceleration lead: a_t - a_{t-1} == 0 under rigid contact stall!
    lead_h = h_ac + lead_gain * torch.clamp(h_ac - h_acp, -0.8, 0.8)
    a_h_raw = (lead_h - bias_1) / alpha_1
    a_h_exec = torch.clamp(a_h_raw, -1.0, 1.0)
    clip_loss = a_h_raw - a_h_exec  # non-zero only when history action hit [-1, 1] saturation

    if arm == "ablation_no_cres":
        # Ablation: DROP demonstration contact residuals -> idealized free-space plant!
        dx_h_cf = torch.zeros_like(h_dx)
        prev_v = g.unsqueeze(0) * h_acp[:, 0, :]
        for j in range(L):
            cur_v = (1.0 - gamma) * prev_v + gamma * (g.unsqueeze(0) * (alpha * a_h_exec[:, j, :] + bias))
            dx_h_cf[:, j, :] = cur_v
            prev_v = cur_v
    else:
        # Preserve original demonstration contact residuals e_nom; adjust only for saturation shortfall
        dx_h_cf = h_dx - gamma_1 * alpha_1 * g_116 * clip_loss

    # Randomly mask prefix steps to mimic early episode steps t < L (zero leakage at t=0!)
    h_val_cf = h_val.clone()
    drop_mask = torch.rand((B,), device=device) < 0.25
    if drop_mask.any():
        k_drop = torch.randint(1, L + 1, (B,), device=device)
        ar = torch.arange(L, device=device).unsqueeze(0)  # (1, L)
        zero_prefix = (ar < k_drop.unsqueeze(1)) & drop_mask.unsqueeze(1)
        h_val_cf = torch.where(zero_prefix, torch.zeros_like(h_val_cf), h_val_cf)

    hist_feat = make_hist_features(dx_h_cf, a_h_exec, h_val_cf, g)

    # --- B) Counterfactual Future Continuous-Time Target Construction ---
    lead_f = f_ac[:, :, :6] + lead_gain * torch.clamp(f_ac[:, :, :6] - f_acp, -0.8, 0.8)

    if arm == "ablation_tear_clip":
        # TeAR-style (2609.36182 Eq. 6): direct inverse scaling/bias + hard clip [-1, 1], NO lag, NO retiming!
        y_tgt = f_ac[:, :H, :].clone()
        y_tgt[:, :, :6] = torch.clamp((f_ac[:, :H, :6] - bias_1) / alpha_1, -1.0, 1.0)
    else:
        # Saturation-Preserving Continuous-Time Retiming (preserves 3D direction & synchronizes gripper!)
        # For each axis i, find max scale rho_m in [0.20, 1.0] s.t. (rho_m * u_m - b) / alpha in [-1, 1]
        pos_margin = torch.clamp(alpha_1 + bias_1, min=0.08)  # (B, 1, 6)
        neg_margin = torch.clamp(alpha_1 - bias_1, min=0.08)  # (B, 1, 6)
        req_pos = torch.where(lead_f > 1e-5, pos_margin / torch.clamp(lead_f, min=1e-5), torch.ones_like(lead_f))
        req_neg = torch.where(lead_f < -1e-5, neg_margin / torch.clamp(-lead_f, min=1e-5), torch.ones_like(lead_f))
        rho_axis = torch.minimum(torch.ones_like(lead_f), torch.minimum(req_pos, req_neg))  # (B, H_ext, 6)
        rho = torch.clamp(rho_axis.min(dim=-1).values, min=0.22, max=1.0)  # (B, H_ext)
        # Only dilate time when shift is active; nominal samples remain 100% exact rho=1.0
        rho = torch.where(is_shift > 0.5, rho, torch.ones_like(rho))
        s_dil = 1.0 / rho  # (B, H_ext)
        t_end = torch.cumsum(s_dil * dt, dim=-1)  # (B, H_ext)
        cmp = t_end.unsqueeze(1) >= taus_grid.view(1, H, 1)  # (B, H, H_ext)
        has_hit = cmp.any(dim=-1)
        idx_m = torch.where(has_hit, cmp.float().argmax(dim=-1), torch.full((B, H), H_ext - 1, device=device, dtype=torch.long))

        gather_6 = idx_m.unsqueeze(-1).expand(B, H, 6)
        u_sel = torch.gather(lead_f, 1, gather_6)
        rho_sel = torch.gather(rho, 1, idx_m).unsqueeze(-1)  # (B, H, 1)
        grip_sel = torch.gather(f_ac[:, :, 6], 1, idx_m)     # (B, H)

        a_arm_ret = torch.clamp((rho_sel * u_sel - bias_1) / alpha_1, -1.0, 1.0)
        y_tgt = torch.cat([a_arm_ret, grip_sel.unsqueeze(-1)], dim=-1)

    # Boundary action a_s (most recent executed counterfactual action) + DSAL continuous boundary smoothing
    a_s = torch.zeros((B, 7), device=device, dtype=torch.float32)
    a_s[:, :6] = a_h_exec[:, -1, :] * h_val_cf[:, -1:]
    a_s[:, 6] = f_ac[:, 0, 6]
    gate = (torch.rand((B, 1), device=device) < 0.50).float() * h_val_cf[:, -1:]
    da_err = (a_s[:, :6] - y_tgt[:, 0, :6]) * gate
    exp_k = torch.exp(-6.0 * taus_grid).view(1, H, 1)
    y_tgt[:, :, :6] = torch.clamp(y_tgt[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)

    phi_tgt = torch.cat([torch.log(alpha), bias, gamma], dim=-1)  # (B, 13)
    return hist_feat, a_s, y_tgt, phi_tgt


def train_seed_task(
    task: str,
    hdf5_path: str,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
    hist_len: int = 6,
) -> dict[str, Any]:
    demos, env_args = load_demos_with_dx(hdf5_path, max_demos=max_demos)
    g_np, gain_meta = calibrate_per_axis_gains(demos)
    win, obs_norm = build_offline_windows(demos, hist_len=hist_len, pred_horizon=16, ext_horizon=20)
    N, obs_dim = win["obs_2f"].shape
    H, act_dim, dt = 16, 7, 0.05

    t_obs = torch.from_numpy(win["obs_2f"]).to(device)
    t_hdx = torch.from_numpy(win["hist_dx"]).to(device)
    t_hacp = torch.from_numpy(win["hist_ac_prev"]).to(device)
    t_hac = torch.from_numpy(win["hist_act"]).to(device)
    t_hval = torch.from_numpy(win["hist_valid"]).to(device)
    t_fac = torch.from_numpy(win["fut_act"]).to(device)
    t_facp = torch.from_numpy(win["fut_ac_prev"]).to(device)
    t_fmk = torch.from_numpy(win["fut_mask"]).to(device)
    g_t = torch.from_numpy(g_np).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    # 4 trained models (veto1_aw_dob & steelman_roboada_idm wrap full-strength dsal_nom at eval time)
    train_arms = [
        ("dsal_nom", 101),
        ("ablation_tear_clip", 201),
        ("ablation_no_cres", 301),
        ("ours_pi_dsal", 401),
    ]
    weights, infer_ms, n_params = {}, {}, {}

    for arm, off in train_arms:
        torch.manual_seed(seed * 10000 + off)
        model = PlantInvariantDSALHead(obs_dim=obs_dim, hist_len=hist_len, act_dim=act_dim, horizon=H, hidden=512, plant_dim=64).to(device)
        n_params[arm] = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob = t_obs[idx]
                mk = t_fmk[idx]
                hist_feat, a_in, y_tgt, phi_tgt = synthesize_counterfactual_batch(
                    arm, t_hdx[idx], t_hacp[idx], t_hac[idx], t_hval[idx],
                    t_fac[idx], t_facp[idx], g_t, taus_grid, dt=dt,
                )
                taus_b = taus_grid.unsqueeze(0).expand(ob.shape[0], -1)
                zero_p = (arm == "dsal_nom")
                # End-to-end 64D plant encoder + lightweight 0.05 physical ID regularizer
                if zero_p:
                    pred, phi_hat = model.forward_taus(ob, a_in, hist_feat, taus_b, dt=dt, zero_plant=True)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    pred, phi_hat = model.forward_taus(ob, a_in, hist_feat, taus_b, dt=dt, zero_plant=False, phi_noise_std=0.02)
                    loss_act = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                    loss_id = F.mse_loss(phi_hat, phi_tgt)
                    loss = loss_act + 0.05 * loss_id
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        ob1 = t_obs[:1]
        a1 = torch.zeros((1, act_dim), device=device, dtype=torch.float32)
        h1 = torch.zeros((1, hist_len, 19), device=device, dtype=torch.float32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                _ = model.sample_chunk(ob1, a1, h1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        infer_ms[arm] = round(ms, 3)
        weights[arm] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"  [NV8-06 s={seed} {task}] {arm:22s} params={n_params[arm]/1e6:.2f}M done in {time.time()-t_st:.1f}s | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "obs_norm": obs_norm.to_dict(),
        "g_6d": g_np.tolist(), "gain_meta": gain_meta, "hist_len": hist_len,
        "weights": weights, "infer_ms": infer_ms, "n_params": n_params,
    }


_W: dict[str, Any] = {}


def _init_worker(bundle: dict[str, Any]) -> None:
    global _W
    os.environ.pop("PYOPENGL_PLATFORM", None)
    os.environ["MUJOCO_GL"] = "osmesa"
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    import robosuite as suite

    obs_norm = Normalizer.from_dict(bundle["obs_norm"])
    g_6d = np.asarray(bundle["g_6d"], dtype=np.float64)
    hist_len = int(bundle["hist_len"])
    ea = bundle["env_args"]

    # Build two env instances: nominal kp=1.0 and compliant kp=0.35 (both hard_reset=False)
    envs = {}
    bids = {}
    for kp_tag, kp_sc in [("kp100", 1.0), ("kp035", 0.35)]:
        kw = deepcopy(ea["env_kwargs"])
        kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
        if kp_sc != 1.0:
            cc = kw["controller_configs"]
            cc["kp"] = cc["kp"] * kp_sc if isinstance(cc.get("kp"), (int, float)) else [v * kp_sc for v in cc["kp"]]
        env = suite.make(ea["env_name"], **kw)
        envs[kp_tag] = env
        bids[kp_tag] = env.sim.model.body_name2id("robot0_link7")

    models = {}
    obs_dim = len(obs_norm.mean) * 2
    for arm, sd in bundle["weights"].items():
        m = PlantInvariantDSALHead(obs_dim=obs_dim, hist_len=hist_len, act_dim=7, horizon=16, hidden=512, plant_dim=64)
        m.load_state_dict(sd)
        m.eval()
        models[arm] = m

    _W = {"envs": envs, "bids": bids, "obs_norm": obs_norm, "g_6d": g_6d, "hist_len": hist_len, "models": models}


def _eval_one_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    regime = job["regime"]
    init_idx = int(job["init_state_idx"])
    max_steps = int(job["max_steps"])
    dt, action_stride, delay_steps = 0.05, 4, 1

    kp_tag = "kp035" if regime == "R2_kp035" else "kp100"
    env = _W["envs"][kp_tag]
    bid = _W["bids"][kp_tag]
    obs_norm = _W["obs_norm"]
    g_6d = _W["g_6d"]
    L = _W["hist_len"]

    base_arm = "dsal_nom" if arm in ("veto1_aw_dob", "steelman_roboada_idm") else arm
    model = _W["models"][base_arm]

    fz_bias = -35.0 if regime == "R1_load35" else 0.0
    act_sc = 0.45 if regime == "R3_act045" else (1.80 if regime == "R4_act180" else 1.0)

    np.random.seed(init_idx)
    obs_dict = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    obs0_raw = extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    # Zero-initialized proprioceptive-action history (strictly zero at t=0!)
    h_dx = np.zeros((L, 6), dtype=np.float32)
    h_ac = np.zeros((L, 6), dtype=np.float32)
    h_val = np.zeros((L,), dtype=np.float32)

    # State for Anti-Windup Contact-Gated DOB Veto-1
    d_hat = np.zeros(6, dtype=np.float64)

    # State for RoboAda-style (2611.30209) online IDM affine hypothesis weighting (numerically bounded ridge window!):
    # H0: nominal (alpha=1, b=0) | H1: sliding-window ridge affine (a_idm = alpha_i * a_sent + b_i)
    ra_buf_a: list[np.ndarray] = []
    ra_buf_y: list[np.ndarray] = []
    ra_theta = np.zeros((6, 2), dtype=np.float64)
    ra_theta[:, 0] = 1.0  # prior alpha=1, b=0
    ra_err0 = 0.0
    ra_err1 = 0.0

    def _build_hfeat() -> torch.Tensor:
        dx_t = torch.from_numpy(h_dx[None])
        ac_t = torch.from_numpy(h_ac[None])
        vl_t = torch.from_numpy(h_val[None])
        gt = torch.from_numpy(g_6d.astype(np.float32))
        return make_hist_features(dx_t, ac_t, vl_t, gt)

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray, hf_t: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            ch = model.sample_chunk(
                torch.from_numpy(ob_cat.astype(np.float32))[None],
                torch.from_numpy(a_s_np.astype(np.float32))[None],
                hf_t,
                dt=dt,
                zero_plant=(base_arm == "dsal_nom"),
            )[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev, _build_hfeat())
    chunk_ptr = 0
    pending = None
    pending_ready_t = -1

    prev_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float64).copy()
    prev_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float64).copy()
    prev_a_cmd = np.zeros(6, dtype=np.float64)

    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev.copy(), _build_hfeat())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0
            pending = None
            pending_ready_t = -1
            switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1

        # Apply wrapper baselines ONLY to wrapper arms (dsal_nom, ours_pi_dsal, ablations run raw!)
        if t > 0 and arm == "veto1_aw_dob":
            # Tuned Anti-Windup Contact-Gated DOB: gentle beta=0.15 + free-space velocity gate + deadzone
            dx_last = h_dx[-1].astype(np.float64)
            is_moving = (np.linalg.norm(dx_last[:3]) > 0.003) or (np.linalg.norm(dx_last[3:6]) > 0.03)
            if is_moving:
                res_n = np.clip(dx_last / g_6d - prev_a_cmd, -1.2, 1.2)
                d_hat = 0.85 * d_hat + 0.15 * res_n
                d_hat = np.clip(d_hat, -0.70, 0.70)
            # Small deadzone avoids destabilizing nominal tracking
            comp = np.where(np.abs(d_hat) > 0.08, d_hat, 0.0)
            act[:6] = np.clip(act[:6] - comp, -1.0, 1.0)
        elif t > 0 and arm == "steelman_roboada_idm":
            # Numerically stable RoboAda-style online IDM hypothesis weighting (H0 nominal vs H1 ridge affine)
            if len(ra_buf_a) >= 4:
                w_diff = float(np.clip(-3.0 * (ra_err1 - ra_err0), -10.0, 10.0))
                w1 = 1.0 / (1.0 + math.exp(-w_diff))
                w0 = 1.0 - w1
                al = np.clip(ra_theta[:, 0], 0.35, 2.20)
                bi = np.clip(ra_theta[:, 1], -0.70, 0.70)
                a_h1 = (act[:6] - bi) / al
                act[:6] = np.clip(w0 * act[:6] + w1 * a_h1, -1.0, 1.0)

        a_send = act.copy()
        a_phys = a_send.copy()
        a_phys[:6] = np.clip(a_phys[:6] * act_sc, -1.0, 1.0)

        if fz_bias != 0.0:
            env.sim.data.xfrc_applied[bid, 2] = fz_bias
        else:
            env.sim.data.xfrc_applied[bid, :] = 0.0

        obs_dict, _, done, _ = env.step(a_phys)
        exec_acts.append(a_send.copy())
        b_flags.append(switched)

        # Compute real observed 6D EEF displacement after step
        cur_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float64)
        cur_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float64)
        dx_real = _delta_pose_6d(prev_pos, prev_quat, cur_pos, cur_quat)

        # Update rolling L-step history (observable by all arms!)
        h_dx[:-1] = h_dx[1:]
        h_ac[:-1] = h_ac[1:]
        h_val[:-1] = h_val[1:]
        h_dx[-1] = dx_real
        h_ac[-1] = a_send[:6]
        h_val[-1] = 1.0

        # Update RoboAda online IDM hypothesis tracker (bounded 16-step ridge regression, 0 NaN!)
        if arm == "steelman_roboada_idm":
            a_idm = np.clip(dx_real.astype(np.float64) / g_6d, -2.5, 2.5)
            pred0 = a_send[:6].astype(np.float64)
            pred1 = ra_theta[:, 0] * a_send[:6] + ra_theta[:, 1]
            ra_err0 = 0.88 * ra_err0 + 0.12 * float(np.mean((a_idm - pred0) ** 2))
            ra_err1 = 0.88 * ra_err1 + 0.12 * float(np.mean((a_idm - pred1) ** 2))
            ra_buf_a.append(a_send[:6].astype(np.float64).copy())
            ra_buf_y.append(a_idm.copy())
            if len(ra_buf_a) > 16:
                ra_buf_a.pop(0)
                ra_buf_y.pop(0)
            if len(ra_buf_a) >= 4:
                A_win = np.stack(ra_buf_a, axis=0)  # (W, 6)
                Y_win = np.stack(ra_buf_y, axis=0)  # (W, 6)
                # Prior towards nominal (alpha=1.0, b=0.0) with ridge reg lam_r=0.5
                lam_r = 0.5
                prior = np.array([1.0, 0.0], dtype=np.float64)
                for i in range(6):
                    X = np.stack([A_win[:, i], np.ones(len(ra_buf_a))], axis=1)  # (W, 2)
                    H_mat = X.T @ X + lam_r * np.eye(2)
                    rhs = X.T @ Y_win[:, i] + lam_r * prior
                    th_i = np.linalg.solve(H_mat, rhs)
                    ra_theta[i, 0] = float(np.clip(th_i[0], 0.35, 2.20))
                    ra_theta[i, 1] = float(np.clip(th_i[1], -0.70, 0.70))

        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        prev_pos = cur_pos.copy()
        prev_quat = cur_quat.copy()
        prev_a_cmd = a_send[:6].astype(np.float64).copy()
        a_prev = a_send.copy()
        obs_hist.append(obs_norm.encode_np(extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)

        if env._check_success():
            success = True
            break
        if done:
            break

    env.sim.data.xfrc_applied[bid, :] = 0.0
    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else float(np.mean(jerk))
    else:
        b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0

    out = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"],
        "init_state_idx": init_idx, "arm": arm, "regime": regime,
        "success": bool(success), "steps": int(len(exec_acts)),
        "boundary_jerk_p95": round(b_j95, 2), "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        out["t0_obs"] = t0_obs.tolist()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--probe-seeds", default="101")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    probe_seeds = [int(s) for s in args.probe_seeds.split(",") if s.strip()]
    holdout_seeds = [1, 2, 3]
    arms = [
        "dsal_nom",
        "veto1_aw_dob",
        "steelman_roboada_idm",
        "ablation_tear_clip",
        "ablation_no_cres",
        "ours_pi_dsal",
    ]
    regimes = ["R0_nom", "R1_load35", "R2_kp035", "R3_act045", "R4_act180"]

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in arms
    })
    print("NV8_06_ARM_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, probe_seeds, episodes_per_task_seed=int(args.n_eval))
    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = {rk: {a: [] for a in arms} for rk in regimes}
    infer_meta, gain_metas, t0_obs = {}, {}, {}

    for seed in probe_seeds:
        for task in tasks:
            ckpt = out_dir / f"nv8_06_v3_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_seed_task(
                    task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"),
                    device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed,
                )
                torch.save(bundle, ckpt)
            infer_meta[task] = bundle["infer_ms"]
            gain_metas[task] = bundle["gain_meta"]

            jobs = []
            task_specs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            for sp in task_specs:
                for rk in regimes:
                    for arm in arms:
                        jobs.append({
                            "ep_key": sp["ep_key"], "task": task, "train_seed": seed,
                            "init_state_idx": sp["init_state_idx"], "arm": arm, "regime": rk,
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (arm == "ours_pi_dsal" and sp["init_state_idx"] == task_specs[0]["init_state_idx"]),
                        })

            ctx = multiprocessing.get_context("spawn")
            te = time.time()
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx, initializer=_init_worker, initargs=(bundle,)) as ex:
                for r in ex.map(_eval_one_ep, jobs, chunksize=4):
                    if "t0_obs" in r:
                        t0_obs[f"{task}_{r['regime']}"] = np.asarray(r.pop("t0_obs"), dtype=np.float64)
                    res_by_reg[r["regime"]][r["arm"]].append(r)
            print(f"  [EVAL s={seed} {task}] {len(jobs)} eps in {time.time()-te:.1f}s", flush=True)

    # Zero t=0 leakage assertion across all 5 physical regimes!
    t0_checks = {}
    for task in tasks:
        t0_checks[task] = th.assert_zero_t0_leakage({rk: t0_obs[f"{task}_{rk}"] for rk in regimes}, atol=1e-6)
    print("NV8_06_ZERO_T0_LEAKAGE_OK:", {k: v["max_abs_diff"] for k, v in t0_checks.items()}, flush=True)

    # Aggregate metrics per regime & pooled across the 4 shift regimes (R1..R4)
    summary: dict[str, Any] = {}
    print("\n" + "=" * 100)
    print(f"NV8-06 STAGE-0a/0b SUMMARY (tasks={tasks}, n={len(tasks)*int(args.n_eval)}/regime, strict FP32)")
    print("=" * 100)
    for rk in regimes:
        summary[rk] = {}
        print(f"\n[{rk}]")
        for arm in arms:
            eps = res_by_reg[rk][arm]
            sr = float(np.mean([e["success"] for e in eps]))
            bj = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
            tp = float(np.mean([e["tau_rate_p99"] for e in eps]))
            per_task = {t: round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t])), 2) for t in tasks}
            summary[rk][arm] = {
                "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "n": len(eps),
                "per_task_sr_pct": per_task, "b_jerk_p95": round(bj, 1), "tau_rate_p99": round(tp, 1),
            }
            print(f"  {arm:22s} | SR={100*sr:5.1f}% {per_task} | bJerk95={bj:7.1f} | tauP99={tp:6.1f}", flush=True)

    # Pooled shift regimes (R1..R4)
    shift_regs = ["R1_load35", "R2_kp035", "R3_act045", "R4_act180"]
    pooled_shift: dict[str, Any] = {}
    print("\n[POOLED_SHIFT R1..R4]")
    for arm in arms:
        eps = [e for rk in shift_regs for e in res_by_reg[rk][arm]]
        sr = float(np.mean([e["success"] for e in eps]))
        bj = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
        per_task = {t: round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t])), 2) for t in tasks}
        pooled_shift[arm] = {"sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "n": len(eps), "per_task_sr_pct": per_task, "b_jerk_p95": round(bj, 1)}
        print(f"  {arm:22s} | ShiftSR={100*sr:5.1f}% {per_task} | bJerk95={bj:7.1f}", flush=True)

    # Paired bootstrap & Holm-Bonferroni on pooled shifts (Ours vs all 5 rivals)
    ours_shift_eps = [e for rk in shift_regs for e in res_by_reg[rk]["ours_pi_dsal"]]
    ours_by_key = {(e["regime"], e["ep_key"]): int(e["success"]) for e in ours_shift_eps}
    paired_stats = {}
    raw_p = {}
    for rival in [a for a in arms if a != "ours_pi_dsal"]:
        riv_eps = [e for rk in shift_regs for e in res_by_reg[rk][rival]]
        riv_by_key = {(e["regime"], e["ep_key"]): int(e["success"]) for e in riv_eps}
        keys = sorted(ours_by_key.keys())
        o_arr = np.array([ours_by_key[k] for k in keys], dtype=np.float64)
        r_arr = np.array([riv_by_key[k] for k in keys], dtype=np.float64)
        w = int(np.sum((o_arr == 1) & (r_arr == 0)))
        l = int(np.sum((o_arr == 0) & (r_arr == 1)))
        diff = float(np.mean(o_arr - r_arr))
        # Paired bootstrap 95% CI
        rng = np.random.RandomState(42)
        boots = [float(np.mean((o_arr - r_arr)[rng.randint(0, len(keys), len(keys))])) for _ in range(2000)]
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        # Exact two-sided McNemar binomial p-value
        n_disc = w + l
        if n_disc == 0:
            pval = 1.0
        else:
            k_min = min(w, l)
            pval = min(1.0, 2.0 * sum(math.comb(n_disc, j) for j in range(k_min + 1)) * (0.5 ** n_disc))
        raw_p[rival] = pval
        paired_stats[rival] = {
            "delta_pp": round(100.0 * diff, 2), "ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
            "wins": w, "losses": l, "p_mcnemar": pval,
        }
    # Holm-Bonferroni correction
    m_tests = len(raw_p)
    for rank, (riv, pv) in enumerate(sorted(raw_p.items(), key=lambda x: x[1])):
        paired_stats[riv]["holm_p"] = min(1.0, pv * (m_tests - rank))

    # Gate-0 evaluation via tier1_harness (0.0~1.0 decimal SR, positional args!)
    nom_sr = summary["R0_nom"]["dsal_nom"]["sr"]
    gate0 = th.evaluate_gate0_probe(
        max(nom_sr, pooled_shift["ours_pi_dsal"]["sr"]),
        {
            "dsal_nom_shift": pooled_shift["dsal_nom"]["sr"],
            "veto1_aw_dob_shift": pooled_shift["veto1_aw_dob"]["sr"],
            "steelman_roboada_idm_shift": pooled_shift["steelman_roboada_idm"]["sr"],
        },
        probe_seeds,
        holdout_seeds,
    )
    print("\nGATE0_PROBE_VERDICT:", json.dumps(gate0, ensure_ascii=False), flush=True)
    print("PAIRED_SHIFT_STATS:", json.dumps(paired_stats, ensure_ascii=False), flush=True)

    payload = {
        "meta": {
            "idea_id": "NV8-06", "method": "PI-DSAL", "version": "v3_e2e_64d_clean_steelmen",
            "tasks": tasks,
            "probe_seeds": probe_seeds, "holdout_seeds_reserved": holdout_seeds,
            "max_demos": int(args.max_demos), "epochs": int(args.epochs),
            "n_eval_per_task_regime": int(args.n_eval), "elapsed_sec": round(time.time() - t0, 1),
            "fp32": fp, "parity": parity, "t0_checks": t0_checks,
            "infer_ms": infer_meta, "gain_meta": gain_metas,
        },
        "summary_by_regime": summary,
        "pooled_shift": pooled_shift,
        "paired_shift_vs_ours": paired_stats,
        "gate0": gate0,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "stage0_pi_dsal_v3_results.json"
    th.atomic_write_json_no_bom(out_json, payload)
    print(f"SAVED: {out_json} (elapsed={time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
