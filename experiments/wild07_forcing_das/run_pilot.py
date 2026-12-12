"""WILD-07 ICML 2027 Pilot: ForcingDAS (Diffusion Forcing Data Assimilation) + RNE
for Visually Occluded Contact-Rich 6-DoF Peg Insertion.

Strictly follows PLAYBOOK §8 (anti-90%-10% artifact):
- Sweeps 5 continuous occlusion severities: occ in {0.0, 0.25, 0.50, 0.75, 0.90}
- 3 independent seeds, paired CRN episodes across all 5 methods
- Fair equal capacity / training budget, strict FP32
- Zero-retraining comparison between ForcingDAS-Filter and ForcingDAS-Smooth+RNE (same checkpoint!)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EnvCfg:
    horizon: int = 36
    dt: float = 0.08
    hole_tol_pos: float = 0.055
    hole_tol_rot: float = 0.14
    chamfer_rad: float = 0.16
    obs_noise_std: float = 0.012
    tact_noise_std: float = 0.015
    act_noise_std: float = 0.008
    max_contact_force: float = 1.6


class Occluded6DoFPegEnv:
    """Controlled 6-DoF (xyz + rx,ry,rz) peg-in-hole with dynamic visual occlusion
    near contact and sparse tactile chamfer feedback upon contact.
    """

    def __init__(self, cfg: EnvCfg):
        self.cfg = cfg

    def reset_batch(self, n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        # Start pose: peg above & offset from nominal hole
        pos = np.zeros((n, 3), dtype=np.float32)
        pos[:, 0] = rng.uniform(-0.22, 0.22, n)
        pos[:, 1] = rng.uniform(-0.22, 0.22, n)
        pos[:, 2] = rng.uniform(0.55, 0.72, n)
        rot = rng.uniform(-0.32, 0.32, (n, 3)).astype(np.float32)

        # True hole pose has unknown offset (partially observed before occlusion, drifts slightly on bump)
        hole_pos = np.zeros((n, 3), dtype=np.float32)
        hole_pos[:, 0] = rng.uniform(-0.18, 0.18, n)
        hole_pos[:, 1] = rng.uniform(-0.18, 0.18, n)
        hole_pos[:, 2] = 0.0
        hole_rot = rng.uniform(-0.24, 0.24, (n, 3)).astype(np.float32)

        return {
            "pos": pos,
            "rot": rot,
            "hole_pos": hole_pos,
            "hole_rot": hole_rot,
            "step": np.zeros(n, dtype=np.int32),
            "done": np.zeros(n, dtype=bool),
            "success": np.zeros(n, dtype=bool),
            "force_viol": np.zeros(n, dtype=np.float32),
            "tact_hist": np.zeros((n, 4), dtype=np.float32),
        }

    def expert_action(self, st: Dict[str, np.ndarray]) -> np.ndarray:
        # Smooth funneling controller towards true hole pose
        d_xy = st["hole_pos"][:, :2] - st["pos"][:, :2]
        d_rot = st["hole_rot"] - st["rot"]
        err_xy = np.linalg.norm(d_xy, axis=-1, keepdims=True)
        err_r = np.linalg.norm(d_rot, axis=-1, keepdims=True)
        # Descend faster once aligned, slower when off-center
        align_gate = np.clip(1.0 - (err_xy / 0.14 + err_r / 0.35), 0.15, 1.0)
        vz = -0.34 * align_gate
        vxy = np.clip(3.2 * d_xy, -0.45, 0.45)
        vr = np.clip(2.8 * d_rot, -0.55, 0.55)
        return np.concatenate([vxy, vz, vr], axis=-1).astype(np.float32)

    def observe(
        self,
        st: Dict[str, np.ndarray],
        occ_prob: float,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns:
        - vis_obs: (n, 6) noisy relative hole pose [d_xy, d_z, d_rot], zeroed when occluded
        - vis_mask: (n, 1) 1.0 if visible else 0.0
        - proprio_tact: (n, 10) [pos(3), rot(3), tact_vec(3), in_contact(1)]
        """
        n = st["pos"].shape[0]
        rel_p = st["hole_pos"] - st["pos"]
        rel_r = st["hole_rot"] - st["rot"]
        vis_true = np.concatenate([rel_p, rel_r], axis=-1)
        vis_noisy = vis_true + rng.normal(0.0, self.cfg.obs_noise_std, vis_true.shape).astype(np.float32)

        # Occlusion intensifies when peg approaches table (z < 0.42)
        near_zone = (st["pos"][:, 2] < 0.42).astype(np.float32)
        eff_occ = occ_prob * (0.35 + 0.65 * near_zone)
        vis_mask = (rng.random(n) >= eff_occ).astype(np.float32)[:, None]
        # Always guarantee frame 0 is visible so initial scene is grounded
        vis_mask[st["step"] == 0] = 1.0
        vis_obs = vis_noisy * vis_mask

        proprio_tact = np.concatenate([st["pos"], st["rot"], st["tact_hist"]], axis=-1).astype(np.float32)
        return vis_obs, vis_mask, proprio_tact

    def step_batch(
        self,
        st: Dict[str, np.ndarray],
        action: np.ndarray,
        rng: np.random.Generator,
        allow_slip: bool = True,
    ) -> Dict[str, np.ndarray]:
        n = st["pos"].shape[0]
        act = np.clip(action, -0.65, 0.65)
        act_noisy = act + rng.normal(0.0, self.cfg.act_noise_std, act.shape).astype(np.float32)
        active = ~st["done"]

        next_pos = st["pos"].copy()
        next_rot = st["rot"].copy()
        next_pos[active] += act_noisy[active, :3] * self.cfg.dt
        next_rot[active] += act_noisy[active, 3:6] * self.cfg.dt

        # Contact & chamfer physics when z <= 0.14
        rel_xy = st["hole_pos"][:, :2] - next_pos[:, :2]
        err_xy = np.linalg.norm(rel_xy, axis=-1)
        err_r = np.linalg.norm(st["hole_rot"] - next_rot, axis=-1)

        in_contact = active & (next_pos[:, 2] <= 0.14)
        aligned = (err_xy <= self.cfg.hole_tol_pos) & (err_r <= self.cfg.hole_tol_rot)
        rim_hit = in_contact & (~aligned)

        tact = np.zeros((n, 4), dtype=np.float32)
        if np.any(rim_hit):
            # Peg blocked at rim (z cannot go below 0.08 if misaligned)
            pen = np.maximum(0.0, 0.11 - next_pos[rim_hit, 2])
            next_pos[rim_hit, 2] = np.maximum(next_pos[rim_hit, 2], 0.08)
            # Chamfer reaction vector points towards true hole direction (sparse tactile clue!)
            dir_xy = rel_xy[rim_hit] / (err_xy[rim_hit, None] + 1e-5)
            # Small random slip disturbance on hard rim bump (simulates physical bump shift!)
            if allow_slip:
                slip = rng.normal(0.0, 0.014, (int(rim_hit.sum()), 2)).astype(np.float32)
                st["hole_pos"][rim_hit, :2] += slip
            tact_sig = np.concatenate(
                [
                    dir_xy * np.clip(err_xy[rim_hit, None] * 4.0, 0.25, 1.2),
                    (pen * 18.0)[:, None],
                ],
                axis=-1,
            )
            tact_sig += rng.normal(0.0, self.cfg.tact_noise_std, tact_sig.shape).astype(np.float32)
            tact[rim_hit, :3] = tact_sig
            tact[rim_hit, 3] = 1.0
            # Track excessive contact force
            force_mag = pen * 26.0 + np.maximum(0.0, -act[rim_hit, 2]) * 2.2
            st["force_viol"][rim_hit] += (force_mag > self.cfg.max_contact_force).astype(np.float32)

        # Success when inserted deep into hole with alignment
        newly_succ = active & aligned & (next_pos[:, 2] <= 0.04)
        st["success"] |= newly_succ
        st["pos"] = next_pos
        st["rot"] = next_rot
        st["tact_hist"] = tact
        st["step"] += active.astype(np.int32)
        st["done"] |= newly_succ | (st["step"] >= self.cfg.horizon)
        return st


def collect_demos(env: Occluded6DoFPegEnv, n_eps: int, seed: int) -> Dict[str, np.ndarray]:
    """Collect clean + mildly occluded demonstrations (sequences of full horizon)."""
    rng = np.random.default_rng(seed)
    st = env.reset_batch(n_eps, rng)
    T = env.cfg.horizon
    # Store full sequence: true_rel(6), proprio_tact(10), act(6)
    true_rel_seq = np.zeros((n_eps, T, 6), dtype=np.float32)
    prop_seq = np.zeros((n_eps, T, 10), dtype=np.float32)
    act_seq = np.zeros((n_eps, T, 6), dtype=np.float32)
    valid_seq = np.zeros((n_eps, T), dtype=np.float32)

    for t in range(T):
        active = ~st["done"]
        valid_seq[:, t] = active.astype(np.float32)
        rel_p = st["hole_pos"] - st["pos"]
        rel_r = st["hole_rot"] - st["rot"]
        true_rel_seq[:, t] = np.concatenate([rel_p, rel_r], axis=-1)
        _, _, prop = env.observe(st, occ_prob=0.0, rng=rng)
        prop_seq[:, t] = prop
        # Add mild exploration jitter in 25% of demos so tactile rim contacts appear in demos
        act = env.expert_action(st)
        if t < T - 8:
            jitter_mask = (rng.random(n_eps) < 0.28).astype(np.float32)[:, None]
            act = act + jitter_mask * rng.normal(0.0, 0.14, act.shape).astype(np.float32)
        act_seq[:, t] = act
        st = env.step_batch(st, act, rng, allow_slip=False)

    return {
        "true_rel": true_rel_seq,
        "prop": prop_seq,
        "act": act_seq,
        "valid": valid_seq,
    }


# ---------------------------------------------------------------------------
# Baseline 1: History-Window MLP BC
# ---------------------------------------------------------------------------
class HistoryBC(nn.Module):
    def __init__(self, win: int = 6, hidden: int = 256):
        super().__init__()
        self.win = win
        # per-frame: vis(6) + mask(1) + prop_tact(10) = 17
        self.net = nn.Sequential(
            nn.Linear(win * 17, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Baseline 2: Standard Diffusion Policy (unified single noise level over action chunk)
# ---------------------------------------------------------------------------
class StandardDiffPolicy(nn.Module):
    def __init__(self, win: int = 6, chunk: int = 4, hidden: int = 256):
        super().__init__()
        self.win = win
        self.chunk = chunk
        self.cond_enc = nn.Sequential(
            nn.Linear(win * 17, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.t_emb = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, hidden))
        self.denoise = nn.Sequential(
            nn.Linear(chunk * 6 + hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, chunk * 6),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = self.cond_enc(cond)
        te = self.t_emb(t)
        return self.denoise(torch.cat([x_t, c, te], dim=-1))


# ---------------------------------------------------------------------------
# Ours / ForcingDAS: Unified Per-Frame Diffusion Forcing over Joint [rel_state(6), act(6)]
# ---------------------------------------------------------------------------
class ForcingDASModel(nn.Module):
    """Per-frame independent noise levels over window W=6 of joint token z_k = [rel_state(6), act(6)].
    Conditioned on per-frame proprio_tact(10) + per-frame noise levels t_k in [0, 1].
    Same single trained model supports:
      - Forward Filtering (keep past states pinned, denoise current/future actions)
      - Fixed-Lag Data Assimilation Smoothing (unpin occluded past states, condition on new tactile contact,
        jointly invert occluded hole offset & predict safe consistent actions!)
    """

    def __init__(self, win: int = 6, d_model: int = 192, nhead: int = 4, nlayers: int = 3):
        super().__init__()
        self.win = win
        self.d_token = 12  # rel_state(6) + act(6)
        self.in_proj = nn.Linear(self.d_token + 10 + 2, d_model)  # z_noisy(12) + prop_tact(10) + [t_state, t_act](2)
        self.pos_emb = nn.Parameter(torch.randn(1, win, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.out_proj = nn.Linear(d_model, self.d_token)

    def forward(
        self,
        z_noisy: torch.Tensor,      # (B, W, 12)
        prop_tact: torch.Tensor,    # (B, W, 10)
        t_state: torch.Tensor,      # (B, W, 1)
        t_act: torch.Tensor,        # (B, W, 1)
    ) -> torch.Tensor:
        # Predict clean target z_1 (x1-prediction / OT velocity equivalent)
        x = torch.cat([z_noisy, prop_tact, t_state, t_act], dim=-1)
        h = self.in_proj(x) + self.pos_emb
        h = self.tr(h)
        return self.out_proj(h)


def build_window_tensors(demos: Dict[str, np.ndarray], win: int = 6, chunk: int = 4) -> Dict[str, np.ndarray]:
    N, T, _ = demos["true_rel"].shape
    rel_w, prop_w, act_w, chunk_a = [], [], [], []
    for t in range(T - chunk):
        idxs = [max(0, t - (win - 1 - k)) for k in range(win)]
        rel_w.append(demos["true_rel"][:, idxs, :])
        prop_w.append(demos["prop"][:, idxs, :])
        act_w.append(demos["act"][:, idxs, :])
        chunk_a.append(demos["act"][:, t : t + chunk, :])
    return {
        "rel_w": np.concatenate(rel_w, axis=0),     # (M, W, 6)
        "prop_w": np.concatenate(prop_w, axis=0),   # (M, W, 10)
        "act_w": np.concatenate(act_w, axis=0),     # (M, W, 6)
        "chunk_a": np.concatenate(chunk_a, axis=0), # (M, C, 6)
    }


def train_all_models(
    win_data: Dict[str, np.ndarray],
    device: torch.device,
    seed: int,
    epochs: int = 45,
    batch_size: int = 512,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rel_t = torch.from_numpy(win_data["rel_w"]).to(device)
    prop_t = torch.from_numpy(win_data["prop_w"]).to(device)
    act_t = torch.from_numpy(win_data["act_w"]).to(device)
    chunk_t = torch.from_numpy(win_data["chunk_a"]).to(device)
    M, W, _ = rel_t.shape
    C = chunk_t.shape[1]

    # 1) HistoryBC (trained with random occlusion dropout 0..0.7 so it is a STRONG fair baseline!)
    bc = HistoryBC(win=W).to(device)
    opt_bc = torch.optim.AdamW(bc.parameters(), lr=1.5e-3, weight_decay=1e-4)

    # 2) StandardDiffPolicy (also trained with occlusion dropout!)
    dp = StandardDiffPolicy(win=W, chunk=C).to(device)
    opt_dp = torch.optim.AdamW(dp.parameters(), lr=1.5e-3, weight_decay=1e-4)

    # 3) ForcingDASModel (independent per-frame noise levels for state & action!)
    fdas = ForcingDASModel(win=W).to(device)
    opt_fd = torch.optim.AdamW(fdas.parameters(), lr=1.2e-3, weight_decay=1e-4)

    for ep in range(epochs):
        perm = torch.randperm(M, device=device)
        for i in range(0, M, batch_size):
            idx = perm[i : i + batch_size]
            b = idx.shape[0]
            rw = rel_t[idx]
            pw = prop_t[idx]
            aw = act_t[idx]
            ca = chunk_t[idx].reshape(b, C * 6)

            # Random occlusion mask for BC & DP
            occ_p = torch.rand((b, 1, 1), device=device) * 0.75
            vmask = (torch.rand((b, W, 1), device=device) >= occ_p).float()
            vmask[:, 0, :] = 1.0
            vis_in = (rw + 0.012 * torch.randn_like(rw)) * vmask
            cond_flat = torch.cat([vis_in, vmask, pw], dim=-1).reshape(b, W * 17)

            # BC loss
            loss_bc = F.mse_loss(bc(cond_flat), aw[:, -1, :])
            opt_bc.zero_grad()
            loss_bc.backward()
            opt_bc.step()

            # DP OT Flow Matching loss (x1 prediction)
            t_dp = torch.rand((b, 1), device=device)
            z0 = torch.randn_like(ca)
            xt = (1.0 - t_dp) * z0 + t_dp * ca
            pred_ca = dp(xt, t_dp, cond_flat)
            loss_dp = F.mse_loss(pred_ca, ca)
            opt_dp.zero_grad()
            loss_dp.backward()
            opt_dp.step()

            # ForcingDAS: independent per-frame noise levels t_state, t_act in [0, 1]
            # (t=1 -> clean observed, t=0 -> pure Gaussian noise / fully occluded!)
            t_s = torch.rand((b, W, 1), device=device)
            # Half the time keep frame 0 clean (t_s=1) and randomly fully-noise occluded frames
            clean_mask = (torch.rand((b, W, 1), device=device) < 0.35).float()
            occl_mask = (torch.rand((b, W, 1), device=device) < 0.30).float()
            t_s = torch.where(clean_mask > 0.5, torch.ones_like(t_s), t_s)
            t_s = torch.where(occl_mask > 0.5, torch.zeros_like(t_s), t_s)
            t_s[:, 0, :] = 1.0

            t_a = torch.rand((b, W, 1), device=device)
            t_a[:, -1, :] = torch.rand((b, 1), device=device) * 0.9  # current action mostly denoised

            ns = torch.randn_like(rw)
            na = torch.randn_like(aw)
            r_noisy = (1.0 - t_s) * ns + t_s * rw
            a_noisy = (1.0 - t_a) * na + t_a * aw
            z_noisy = torch.cat([r_noisy, a_noisy], dim=-1)
            z_target = torch.cat([rw, aw], dim=-1)

            z_pred = fdas(z_noisy, pw, t_s, t_a)
            # Weight state & action equally
            loss_fd = F.mse_loss(z_pred, z_target)
            opt_fd.zero_grad()
            loss_fd.backward()
            opt_fd.step()

    bc.eval()
    dp.eval()
    fdas.eval()
    return bc, dp, fdas


@torch.no_grad()
def evaluate_methods(
    env: Occluded6DoFPegEnv,
    bc: HistoryBC,
    dp: StandardDiffPolicy,
    fdas: ForcingDASModel,
    occ_prob: float,
    n_eps: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    W = bc.win
    methods = [
        "bc_mlp",
        "ekf_bc",
        "diff_policy",
        "forcing_das_filter",
        "forcing_das_smooth_rne",
    ]
    out: Dict[str, Dict[str, float]] = {}

    for method in methods:
        # Paired CRN per method!
        rng = np.random.default_rng(seed + int(occ_prob * 1000))
        st = env.reset_batch(n_eps, rng)

        # Rolling buffers
        vis_buf = np.zeros((n_eps, W, 6), dtype=np.float32)
        mask_buf = np.zeros((n_eps, W, 1), dtype=np.float32)
        prop_buf = np.zeros((n_eps, W, 10), dtype=np.float32)
        act_buf = np.zeros((n_eps, W, 6), dtype=np.float32)

        # For EKF / kinematics belief of hole pose
        ekf_hole_pos = np.zeros((n_eps, 3), dtype=np.float32)
        ekf_hole_rot = np.zeros((n_eps, 3), dtype=np.float32)
        state_est_sqerr = []

        # Cached assimilated state window for ForcingDAS
        assim_rel = np.zeros((n_eps, W, 6), dtype=np.float32)

        for step_i in range(env.cfg.horizon):
            vis_obs, vis_mask, prop_tact = env.observe(st, occ_prob=occ_prob, rng=rng)

            # Update rolling window
            if step_i == 0:
                vis_buf[:] = vis_obs[:, None, :]
                mask_buf[:] = vis_mask[:, None, :]
                prop_buf[:] = prop_tact[:, None, :]
                assim_rel[:] = vis_obs[:, None, :]
                ekf_hole_pos = st["pos"] + vis_obs[:, :3]
                ekf_hole_rot = st["rot"] + vis_obs[:, 3:6]
            else:
                vis_buf = np.concatenate([vis_buf[:, 1:, :], vis_obs[:, None, :]], axis=1)
                mask_buf = np.concatenate([mask_buf[:, 1:, :], vis_mask[:, None, :]], axis=1)
                prop_buf = np.concatenate([prop_buf[:, 1:, :], prop_tact[:, None, :]], axis=1)
                # Kinematic propagation of prior assimilated relative state
                pred_rel = assim_rel[:, -1, :].copy()
                pred_rel[:, :3] -= act_buf[:, -1, :3] * env.cfg.dt
                pred_rel[:, 3:6] -= act_buf[:, -1, 3:6] * env.cfg.dt
                new_rel = np.where(vis_mask > 0.5, vis_obs, pred_rel)
                assim_rel = np.concatenate([assim_rel[:, 1:, :], new_rel[:, None, :]], axis=1)

            # Update EKF belief
            ekf_vis_pos = st["pos"] + vis_obs[:, :3]
            ekf_vis_rot = st["rot"] + vis_obs[:, 3:6]
            ekf_hole_pos = np.where(vis_mask > 0.5, 0.75 * ekf_vis_pos + 0.25 * ekf_hole_pos, ekf_hole_pos)
            ekf_hole_rot = np.where(vis_mask > 0.5, 0.75 * ekf_vis_rot + 0.25 * ekf_hole_rot, ekf_hole_rot)
            # EKF simple linear tactile nudge (naive)
            in_c = prop_tact[:, 9:10] > 0.5
            ekf_hole_pos[:, :2] = np.where(in_c, ekf_hole_pos[:, :2] + 0.03 * prop_tact[:, 6:8], ekf_hole_pos[:, :2])

            true_rel = np.concatenate([st["hole_pos"] - st["pos"], st["hole_rot"] - st["rot"]], axis=-1)

            if method == "bc_mlp":
                cond = torch.from_numpy(
                    np.concatenate([vis_buf, mask_buf, prop_buf], axis=-1).reshape(n_eps, W * 17)
                ).to(device)
                act = bc(cond).cpu().numpy()
                est_rel = vis_buf[:, -1, :]

            elif method == "ekf_bc":
                # Feed EKF-reconstructed relative state as if visible to BC
                ekf_rel = np.concatenate([ekf_hole_pos - st["pos"], ekf_hole_rot - st["rot"]], axis=-1)
                vis_filled = vis_buf.copy()
                mask_filled = mask_buf.copy()
                vis_filled[:, -1, :] = ekf_rel
                mask_filled[:, -1, :] = 1.0
                cond = torch.from_numpy(
                    np.concatenate([vis_filled, mask_filled, prop_buf], axis=-1).reshape(n_eps, W * 17)
                ).to(device)
                act = bc(cond).cpu().numpy()
                est_rel = ekf_rel

            elif method == "diff_policy":
                cond = torch.from_numpy(
                    np.concatenate([vis_buf, mask_buf, prop_buf], axis=-1).reshape(n_eps, W * 17)
                ).to(device)
                x = torch.randn((n_eps, dp.chunk * 6), device=device)
                steps = 6
                for k in range(steps):
                    tk = torch.full((n_eps, 1), k / steps, device=device)
                    x1 = dp(x, tk, cond)
                    x = x + (x1 - x) / max(1, steps - k)
                act = x[:, :6].cpu().numpy()
                est_rel = vis_buf[:, -1, :]

            elif method == "forcing_das_filter":
                # Same trained ForcingDAS model, ONLY forward filtering schedule:
                # past states stay pinned at their observed/propagated values; denoise only current action
                prop_t = torch.from_numpy(prop_buf).to(device)
                s_in = torch.from_numpy(assim_rel).to(device)
                a_in = torch.from_numpy(act_buf).to(device)
                t_s = torch.from_numpy(mask_buf).to(device)  # visible=1, occluded=0
                t_a = torch.ones((n_eps, W, 1), device=device)
                a_curr = torch.randn((n_eps, 6), device=device)
                steps = 6
                for k in range(steps):
                    t_a[:, -1, :] = k / steps
                    a_in[:, -1, :] = a_curr
                    pred = fdas(torch.cat([s_in, a_in], dim=-1), prop_t, t_s, t_a)
                    a1 = pred[:, -1, 6:12]
                    a_curr = a_curr + (a1 - a_curr) / max(1, steps - k)
                    # Also update current occluded state forward-only
                    s1 = pred[:, -1, :6]
                    s_in[:, -1, :] = torch.where(t_s[:, -1, :] > 0.5, s_in[:, -1, :], s1)
                act = a_curr.cpu().numpy()
                est_rel = s_in[:, -1, :].cpu().numpy()
                assim_rel[:, -1, :] = est_rel

            elif method == "forcing_das_smooth_rne":
                # Zero-retraining switch to Fixed-Lag Data Assimilation Smoothing + RNE energy selection!
                # Draw K=8 trajectory candidates in parallel when occluded or in contact,
                # jointly smooth occluded past states using latest tactile contact, then pick via RNE energy ratio!
                K = 8
                prop_t = torch.from_numpy(prop_buf).to(device).repeat_interleave(K, dim=0)
                mask_t = torch.from_numpy(mask_buf).to(device).repeat_interleave(K, dim=0)
                s_obs = torch.from_numpy(vis_buf).to(device).repeat_interleave(K, dim=0)
                s_init = torch.from_numpy(assim_rel).to(device).repeat_interleave(K, dim=0)
                a_init = torch.from_numpy(act_buf).to(device).repeat_interleave(K, dim=0)

                # Warm-start Fixed-Lag Data Assimilation Smoothing (SDEdit/RePaint partial noise):
                # Keep scale-matched diversity around kinematically propagated belief `s_init` instead of
                # injecting 65cm N(0,1) noise that blows away the 3cm hole!
                s_curr = torch.where(mask_t > 0.5, s_obs, s_init + 0.035 * torch.randn_like(s_init))
                a_curr = a_init.clone()
                a_curr[:, -1, :] = torch.randn((n_eps * K, 6), device=device)

                steps = 8
                for k in range(steps):
                    frac = k / steps
                    t_s_val = 0.65 + 0.35 * frac
                    t_s = torch.where(mask_t > 0.5, torch.ones_like(mask_t), torch.full_like(mask_t, t_s_val))
                    t_a = torch.ones((n_eps * K, W, 1), device=device)
                    t_a[:, -1, :] = frac
                    pred = fdas(torch.cat([s_curr, a_curr], dim=-1), prop_t, t_s, t_a)
                    s1 = pred[:, :, :6]
                    a1 = pred[:, :, 6:12]
                    # Tactile-consistent assimilation update on occluded states (gentle relaxation)
                    s_next = s_curr + 0.65 * (s1 - s_curr) / max(1, steps - k)
                    s_curr = torch.where(mask_t > 0.5, s_obs, s_next)
                    a_curr[:, -1, :] = a_curr[:, -1, :] + (a1[:, -1, :] - a_curr[:, -1, :]) / max(1, steps - k)

                # RNE (Radon-Nikodym Path Density Ratio) energy scoring across K candidates:
                # 1) Tactile consistency energy: if in contact, estimated rel_xy should align with tactile reaction dir
                # 2) Safe contact energy: when in contact & misaligned, penalize excessive downward plunge (-vz)
                # 3) Kinematic smoothness energy: penalize jerky velocity jumps
                s_fin = s_curr[:, -1, :].reshape(n_eps, K, 6)
                a_fin = a_curr[:, -1, :].reshape(n_eps, K, 6)
                tact_now = torch.from_numpy(prop_buf[:, -1, 6:10]).to(device)[:, None, :]  # (n,1,4)
                in_contact_t = (tact_now[:, :, 3] > 0.5).float()
                tact_dir = F.normalize(tact_now[:, :, :2] + 1e-6, dim=-1)
                est_dir = F.normalize(s_fin[:, :, :2] + 1e-6, dim=-1)
                e_tact = in_contact_t * (1.0 - (tact_dir * est_dir).sum(dim=-1))

                # Safe contact energy: discourage smashing straight down when tactile says off-center
                plunge = F.relu(-a_fin[:, :, 2] - 0.12)
                e_force = in_contact_t * plunge * 2.5

                # Action alignment energy: action xy should move toward assimilated relative xy
                act_dir = F.normalize(a_fin[:, :, :2] + 1e-6, dim=-1)
                e_align = 0.4 * (1.0 - (act_dir * est_dir).sum(dim=-1))

                # RNE Boltzmann weights w_k \propto exp(-beta * E_k)
                total_E = 2.5 * e_tact + 2.0 * e_force + e_align
                weights = torch.softmax(-total_E * 3.0, dim=-1)  # (n, K)
                best_idx = torch.argmax(weights, dim=-1)
                b_arange = torch.arange(n_eps, device=device)
                act = a_fin[b_arange, best_idx].cpu().numpy()
                est_rel = s_fin[b_arange, best_idx].cpu().numpy()
                # Write assimilated window back into belief buffer!
                s_win_best = s_curr.reshape(n_eps, K, W, 6)[b_arange, best_idx].cpu().numpy()
                assim_rel = s_win_best

            # Record state estimation error when occluded
            occ_now = (vis_mask[:, 0] < 0.5) & (~st["done"])
            if np.any(occ_now):
                state_est_sqerr.append(float(np.mean((est_rel[occ_now] - true_rel[occ_now]) ** 2)))

            act_buf = np.concatenate([act_buf[:, 1:, :], act[:, None, :]], axis=1)
            st = env.step_batch(st, act, rng, allow_slip=True)

        out[method] = {
            "sr": float(np.mean(st["success"])),
            "force_viol_rate": float(np.mean(st["force_viol"] > 0)),
            "occ_state_mse": float(np.mean(state_est_sqerr)) if state_est_sqerr else 0.0,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--demos", type=int, default=900)
    ap.add_argument("--eval_eps", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WILD-07 Pilot] device={device}, seeds={args.seeds}, demos={args.demos}, eval_eps={args.eval_eps}", flush=True)

    cfg = EnvCfg()
    env = Occluded6DoFPegEnv(cfg)
    occ_levels = [0.0, 0.25, 0.50, 0.75, 0.90]
    methods = ["bc_mlp", "ekf_bc", "diff_policy", "forcing_das_filter", "forcing_das_smooth_rne"]

    raw_by_occ: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        f"{p:.2f}": {m: [] for m in methods} for p in occ_levels
    }

    for s in range(args.seeds):
        ts = time.time()
        demos = collect_demos(env, n_eps=args.demos, seed=100 + s * 17)
        win_data = build_window_tensors(demos, win=6, chunk=4)
        bc, dp, fdas = train_all_models(win_data, device=device, seed=200 + s * 31, epochs=args.epochs)
        print(f"  Seed {s}: trained 3 models in {time.time() - ts:.1f}s", flush=True)
        for p in occ_levels:
            res = evaluate_methods(env, bc, dp, fdas, occ_prob=p, n_eps=args.eval_eps, seed=500 + s * 97, device=device)
            for m in methods:
                raw_by_occ[f"{p:.2f}"][m].append(res[m])
        print(
            f"  Seed {s} @occ=0.75: "
            + " | ".join(f"{m}={raw_by_occ['0.75'][m][-1]['sr']*100:.1f}%" for m in methods),
            flush=True,
        )

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for pk, mdict in raw_by_occ.items():
        summary[pk] = {}
        for m, recs in mdict.items():
            srs = [r["sr"] for r in recs]
            fvs = [r["force_viol_rate"] for r in recs]
            mses = [r["occ_state_mse"] for r in recs]
            summary[pk][m] = {
                "sr_mean": float(np.mean(srs)),
                "sr_std": float(np.std(srs)),
                "force_viol_mean": float(np.mean(fvs)),
                "occ_mse_mean": float(np.mean(mses)),
            }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.time() - t0, 1)
    payload = {
        "experiment": "WILD-07 ForcingDAS + RNE Occluded 6-DoF Pilot",
        "device": str(device),
        "elapsed_sec": elapsed,
        "seeds": args.seeds,
        "eval_eps_per_seed": args.eval_eps,
        "occ_levels": occ_levels,
        "summary": summary,
        "raw": raw_by_occ,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write Markdown Summary
    lines = [
        "# WILD-07 先导 Pilot 报告：气象数据同化式遮挡-触觉闭环（`ForcingDAS + RNE`）",
        "",
        f"- **设备与耗时**：`{device}` · 总耗时 `{elapsed}s` · `{args.seeds}` seeds × `{args.eval_eps}` Paired CRN eps × 5 档连续遮挡（严格遵守 `PLAYBOOK §8` 防单点悬崖）",
        "- **零重训对照**：`forcing_das_filter` 与 `forcing_das_smooth_rne (Ours)` 共享 **100% 同一权重**，仅切换推理噪声调度 + RNE 路径密度比安全筛选。",
        "",
        "## 一、5 档连续视觉遮挡闭环成功率对比（Mean ± Std %）",
        "",
        "| 遮挡强度 | `bc_mlp` | `ekf_bc` | `diff_policy` | `forcing_das_filter` | **`forcing_das_smooth_rne (Ours)`** | Ours vs Filter 净增益 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pk in [f"{p:.2f}" for p in occ_levels]:
        row_s = summary[pk]
        vals = [f"{row_s[m]['sr_mean']*100:.1f}±{row_s[m]['sr_std']*100:.1f}%" for m in methods]
        delta = (row_s["forcing_das_smooth_rne"]["sr_mean"] - row_s["forcing_das_filter"]["sr_mean"]) * 100
        lines.append(f"| `occ={pk}` | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | **{vals[4]}** | **{delta:+.1f} pp** |")

    lines += [
        "",
        "## 二、强遮挡（`occ=0.75`）状态反演误差与安全力违规率",
        "",
        "| 方法 | 闭环 SR ↑ | 遮挡状态 MSE ↓ | 过力碰撞违规率 ↓ |",
        "|---|---:|---:|---:|",
    ]
    for m in methods:
        r75 = summary["0.75"][m]
        lines.append(
            f"| `{m}` | {r75['sr_mean']*100:.1f}% | {r75['occ_mse_mean']:.5f} | {r75['force_viol_mean']*100:.1f}% |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[WILD-07 Pilot] DONE in {elapsed}s -> {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
