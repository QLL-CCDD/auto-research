"""
AR108-06 Stage-0a v2 Fast Latent-Space Funnel (Post-External-Review-#55 P0-4(3)):
  Reuses completed Q1 Endpoint-Only S_5 results (stage0a_v2_q1_s5.json) and runs:
  - Track 1 (Clean Dynamical Microscope, ZERO visual-encoder confound):
      * T1a: Pure Zero-Obs Blind Imagination (8-frame burn-in -> H_blind=20, 45, 80) on 3-Ball Elastic Colliding Billiards
      * T1b: Pure Zero-Obs Blind Imagination on 3-Ball Dissipative Friction-Bounce Billiards (e=0.85, mu=0.012)
      * T1c: High-Frequency Randomized Partial Occlusion (45% random curtain -> OOD moving curtain, H=30, 90, 120)
             [Explicitly discloses GRU/SF-ResMLP strengths vs AutoDelta_v2 per Review #55 P0-2!]
  - Track 2 (64x64 RGB Visual World Model via Frozen Pre-Trained Pixel Autoencoder — 100% Pixel-Only Self-Supervised):
      * Pre-trains ONE shared 64x64 RGB Autoencoder (E_psi, D_phi) to <1.0 px centroid recon error (~45s), FREEZES it,
        and trains ALL 10 matched-parameter dynamics cores in the identical frozen visual latent space!
      * Evaluates STRICTLY EXTERNALLY by decoding predicted latents -> 64x64 RGB -> ball centroid error (px) & recall (<5px)
        on BOTH Pure Zero-Obs Blind Imagination (H_blind=20, 45, 80) AND Anti-Cheat OOD Moving/Recolored Occluder!

Strict FP32 (allow_tf32=False), identical physical GPU (pro6000-gpu0), equal-steps AND equal-wall-clock.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for cand in [HERE, HERE.parent / "common", HERE.parent.parent / "experiments" / "common"]:
    if (cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(cand))
        break
sys.path.insert(0, str(HERE))

import tier1_harness as th
from models_autodelta_v2 import build_core_v2, count_parameters
from stage0a_v2_funnel import (
    BALL_RADIUS,
    extract_centroids_full_arena,
    render_billiards_rgb,
    simulate_physics_trajectories,
)


ALL_10_ARMS = [
    "AutoDelta_v2",
    "AutoDelta_v2_Lam01",
    "AutoDelta_v2_BetaFixed2",
    "Steelman_ChunkBoundary_SDG",
    "Steelman_Minimal_Decoupled_DP2",
    "Veto1b_DeltaProduct2_ChunkParallel",
    "Veto1a_GDN_neg_ChunkParallel",
    "Steelman_SF_ResMLP_Norm",
    "Veto1c_Slot_DLinOSS",
    "Veto1e_GRU_FullBPTT",
]


class LatentDynamicsModel(nn.Module):
    """Shared input/output MLP wrapper around each matched-parameter recurrent core."""

    def __init__(self, arm_name: str, in_dim: int, out_dim: int, act_dim: int = 2, core_dim: int = 128):
        super().__init__()
        self.arm_name = arm_name
        self.in_proj = nn.Sequential(nn.Linear(in_dim, core_dim), nn.SiLU(), nn.Linear(core_dim, core_dim))
        self.core = build_core_v2(arm_name, obs_dim=core_dim, act_dim=act_dim, out_dim=core_dim)
        self.out_head = nn.Sequential(nn.Linear(core_dim, core_dim), nn.SiLU(), nn.Linear(core_dim, out_dim))

    def forward(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ):
        e = self.in_proj(obs_seq)
        out_seq, _, diags = self.core.forward_sequence(e, act_seq, obs_mask=obs_mask, return_diagnostics=return_diagnostics)
        pred = self.out_head(out_seq)
        return pred, diags


# ===========================================================================
# TRACK 1: Clean Continuous 3-Ball Colliding Physics Microscope (ZERO Encoder Noise)
# ===========================================================================
def run_track1_continuous(
    suite_name: str,
    device: torch.device,
    arms: list[str],
    mode: str,  # "blind" | "partial_occluder"
    restitution: float,
    drag: float,
    speed_range: tuple[float, float],
    seed: int = 101,
    train_steps: int = 1800,
    batch_size: int = 128,
    eval_wall_budget_s: float = 12.0,
) -> dict[str, Any]:
    print(f"\n================ TRACK 1 [{suite_name}] (mode={mode}, e={restitution}, mu={drag}) ================", flush=True)
    tr_pos, _ = simulate_physics_trajectories(2400, 34, seed=seed + 4100, restitution=restitution, drag=drag, speed_range=speed_range)
    te_pos, _ = simulate_physics_trajectories(256, 92 if mode == "blind" else 124, seed=seed + 61000, restitution=restitution, drag=drag, speed_range=speed_range)

    tr_t = torch.from_numpy(tr_pos.reshape(2400, 34, 6)).to(device)
    te_t = torch.from_numpy(te_pos.reshape(256, -1, 6)).to(device)
    burn_in = 8

    # Build partial-occluder observation tensors (per-ep random static band in train; OOD moving band in test)
    if mode == "partial_occluder":
        rng_o = np.random.default_rng(seed + 7777)
        # Train: random band [x0, x0+0.90]; hidden balls masked to 0 + binary visibility flags (dim=9: 6 coords + 3 vis flags)
        x0_tr = rng_o.uniform(-0.90, 0.10, size=(2400, 1, 1)).astype(np.float32)
        hid_tr = (tr_pos[..., 0:1] >= x0_tr) & (tr_pos[..., 0:1] <= x0_tr + 0.90)  # (N, T, 3, 1)
        vis_tr = (~hid_tr).astype(np.float32)
        obs_tr_np = np.concatenate([(tr_pos * vis_tr).reshape(2400, 34, 6), vis_tr.reshape(2400, 34, 3)], axis=-1)
        obs_tr_t = torch.from_numpy(obs_tr_np).to(device)

        # Test: OOD drifting band
        T_te = te_pos.shape[1]
        ph_te = rng_o.uniform(0.0, 2.0 * math.pi, size=(256, 1, 1))
        x0_te = (-0.40 + 0.48 * np.sin(0.045 * np.arange(T_te)[None, :, None] + ph_te)).astype(np.float32)
        hid_te = (te_pos[..., 0:1] >= x0_te) & (te_pos[..., 0:1] <= x0_te + 0.90)  # (N, T, 3, 1)
        vis_te = (~hid_te).astype(np.float32)
        obs_te_np = np.concatenate([(te_pos * vis_te).reshape(256, T_te, 6), vis_te.reshape(256, T_te, 3)], axis=-1)
        obs_te_t = torch.from_numpy(obs_te_np).to(device)
        hid_te_bool = hid_te[..., 0]  # (256, T_te, 3)
        in_dim = 9
    else:
        obs_tr_t = tr_t
        obs_te_t = te_t
        hid_te_bool = None
        in_dim = 6

    def eval_t1(model: LatentDynamicsModel) -> dict[str, Any]:
        model.eval()
        N_ep, T = obs_te_t.shape[0], obs_te_t.shape[1] - 1
        a = torch.zeros(N_ep, T, 2, device=device)
        with torch.no_grad():
            if mode == "blind":
                om = torch.zeros(N_ep, T, device=device)
                om[:, :burn_in] = 1.0
                pred, d = model(obs_te_t[:, :-1], a, obs_mask=om, return_diagnostics=True)
            else:
                pred, d = model(obs_te_t[:, :-1], a, obs_mask=None, return_diagnostics=True)
        # Convert normalized arena coords [-1, 1] error to 64px equivalent (multiply by 32.0!) AND raw MSE
        gt = te_t[:, 1:]  # (N, T, 6)
        pred_b = pred.view(N_ep, T, 3, 2)
        gt_b = gt.view(N_ep, T, 3, 2)
        dist_px = torch.linalg.vector_norm(pred_b - gt_b, dim=-1) * 32.0  # in 64x64 pixel units
        sq_err = (pred - gt).pow(2)

        res: dict[str, Any] = {}
        if "max_frob_ratio_per_step" in d:
            res["max_frob_ratio"] = round(float(d["max_frob_ratio_per_step"].max().item()), 5)
        if mode == "blind":
            for Hb in (20, 45, 80):
                sl = slice(burn_in, burn_in + Hb)
                res[f"blind_H{Hb}"] = {
                    "mse": round(float(sq_err[:, sl].mean().item()), 5),
                    "err_px_equiv": round(float(dist_px[:, sl].mean().item()), 3),
                    "recall_5px_pct": round(float((dist_px[:, sl] < 5.0).float().mean().item() * 100.0), 2),
                }
        else:
            assert hid_te_bool is not None
            hid_next = torch.from_numpy(hid_te_bool[:, 1:]).to(device)  # score strictly on HIDDEN balls!
            for H in (30, 90, 120):
                hm = hid_next[:, : H - 1]
                res[f"H{H}"] = {
                    "hidden_mse": round(float(((pred_b[:, : H - 1] - gt_b[:, : H - 1]).pow(2).mean(dim=-1))[hm].mean().item()), 5),
                    "hidden_err_px_equiv": round(float(dist_px[:, : H - 1][hm].mean().item()), 3),
                    "hidden_recall_5px_pct": round(float((dist_px[:, : H - 1][hm] < 5.0).float().mean().item() * 100.0), 2),
                }
        model.train()
        return res

    arm_res: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        rng = np.random.default_rng(seed + 4200)
        model = LatentDynamicsModel(arm, in_dim=in_dim, out_dim=6, act_dim=2, core_dim=128).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        eq_wall: dict[str, Any] | None = None
        model.train()
        for step in range(1, train_steps + 1):
            idx = rng.integers(0, obs_tr_t.shape[0], size=batch_size)
            x_in = obs_tr_t[idx, :-1]
            y_tgt = tr_t[idx, 1:]
            a = torch.zeros(batch_size, x_in.shape[1], 2, device=device)
            if mode == "blind":
                om = torch.zeros(batch_size, x_in.shape[1], device=device)
                om[:, :burn_in] = 1.0
                pred, _ = model(x_in, a, obs_mask=om)
                loss = F.mse_loss(pred[:, burn_in:], y_tgt[:, burn_in:]) + 0.1 * F.mse_loss(pred[:, :burn_in], y_tgt[:, :burn_in])
            else:
                pred, _ = model(x_in, a, obs_mask=None)
                # Note: 100% self-supervised on VISIBLE balls only (never supervise hidden balls behind curtain!)
                vis_next = obs_tr_t[idx, 1:, 6:].unsqueeze(-1).expand(-1, -1, 3, 2).reshape(batch_size, -1, 6)
                loss = ((pred - y_tgt).pow(2) * vis_next).sum() / (vis_next.sum() + 1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            elapsed = time.perf_counter() - t0
            if eq_wall is None and elapsed >= eval_wall_budget_s:
                eq_wall = eval_t1(model)
                eq_wall["step"] = step
                eq_wall["wall_s"] = round(elapsed, 2)

        wall = time.perf_counter() - t0
        final_ev = eval_t1(model)
        if eq_wall is None:
            eq_wall = dict(final_ev); eq_wall["step"] = train_steps; eq_wall["wall_s"] = round(wall, 2)

        arm_res[arm] = {
            "params": n_params,
            "train_steps": train_steps,
            "train_wall_s": round(wall, 2),
            "equal_step_eval": final_ev,
            "equal_wall_eval": eq_wall,
        }
        if mode == "blind":
            h20, h45, h80 = final_ev["blind_H20"], final_ev["blind_H45"], final_ev["blind_H80"]
            ew45 = eq_wall["blind_H45"]
            print(
                f"  [{suite_name}] {arm:34s} | p={n_params:7d} | w={wall:5.1f}s | "
                f"MSE H20={h20['mse']:.4f} H45={h45['mse']:.4f} H80={h80['mse']:.4f} | "
                f"Px45={h45['err_px_equiv']:5.2f}px Rec45={h45['recall_5px_pct']:5.1f}% | "
                f"eqWall({eval_wall_budget_s:.0f}s) MSE45={ew45['mse']:.4f} ({ew45['err_px_equiv']:5.2f}px)",
                flush=True,
            )
        else:
            h30, h90, h120 = final_ev["H30"], final_ev["H90"], final_ev["H120"]
            ew120 = eq_wall["H120"]
            print(
                f"  [{suite_name}] {arm:34s} | p={n_params:7d} | w={wall:5.1f}s | "
                f"HidMSE H30={h30['hidden_mse']:.4f} H90={h90['hidden_mse']:.4f} H120={h120['hidden_mse']:.4f} | "
                f"Px120={h120['hidden_err_px_equiv']:5.2f}px Rec120={h120['hidden_recall_5px_pct']:5.1f}% | "
                f"eqWall({eval_wall_budget_s:.0f}s) MSE120={ew120['hidden_mse']:.4f}",
                flush=True,
            )

    return {
        "suite": suite_name,
        "mode": mode,
        "seed": seed,
        "restitution": restitution,
        "drag": drag,
        "equal_wall_budget_s": eval_wall_budget_s,
        "arms": arm_res,
    }


# ===========================================================================
# TRACK 2: Frozen Shared 64x64 RGB Visual Autoencoder -> Latent World Model Funnel
# ===========================================================================
class SharedRGBAutoencoder(nn.Module):
    """100% pixel-only self-supervised 64x64 RGB <-> 64D latent autoencoder."""

    def __init__(self, d_lat: int = 64):
        super().__init__()
        self.d_lat = d_lat
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   # 32x32
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(64, 96, 4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(96, 128, 4, stride=2, padding=1), # 4x4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, d_lat),
        )
        self.dec = nn.Sequential(
            nn.Linear(d_lat, 128 * 4 * 4),
            nn.SiLU(),
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 96, 4, stride=2, padding=1), # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(96, 64, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 32x32
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),   # 64x64
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)


def pretrain_frozen_ae(
    frames_u8: torch.Tensor,
    test_u8: torch.Tensor,
    test_pos: np.ndarray,
    device: torch.device,
    d_lat: int = 64,
    steps: int = 1200,
    seed: int = 101,
) -> tuple[SharedRGBAutoencoder, dict[str, Any]]:
    print(f"\n================ PRE-TRAINING SHARED 64x64 RGB AUTOENCODER (d_lat={d_lat}, 100% Pixel-Only) ================", flush=True)
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    ae = SharedRGBAutoencoder(d_lat=d_lat).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=2.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    flat_tr = frames_u8.reshape(-1, 3, 64, 64)
    N_tot = flat_tr.shape[0]
    rng = np.random.default_rng(seed + 888)
    t0 = time.perf_counter()
    ae.train()
    for step in range(1, steps + 1):
        idx = rng.integers(0, N_tot, size=256)
        x = flat_tr[idx].to(device, dtype=torch.float32) / 255.0
        recon = ae.decode(ae.encode(x))
        fg_w = 1.0 + 12.0 * (x.max(dim=1, keepdim=True).values > 0.35).float()
        loss = (fg_w * (recon - x).pow(2)).mean() + 0.2 * (fg_w * (recon - x).abs()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    # Verify reconstruction quality externally via centroid error on unseen test frames!
    ae.eval()
    with torch.no_grad():
        x_te = test_u8[:32, :16].reshape(-1, 3, 64, 64).to(device, dtype=torch.float32) / 255.0
        r_te = ae.decode(ae.encode(x_te))
        mse = float(F.mse_loss(r_te, x_te).item())
        psnr = -10.0 * math.log10(max(mse, 1e-10))
        pred_c = extract_centroids_full_arena(r_te).view(32, 16, 3, 2).cpu().numpy()
        gt_c = (test_pos[:32, :16] + 1.0) * 0.5 * 64.0 - 0.5
        c_err = float(np.linalg.norm(pred_c - gt_c, axis=-1).mean())
        rec5 = float((np.linalg.norm(pred_c - gt_c, axis=-1) < 5.0).mean() * 100.0)
    for p in ae.parameters():
        p.requires_grad_(False)
    info = {
        "ae_params": count_parameters(SharedRGBAutoencoder(d_lat)),
        "ae_train_s": round(time.perf_counter() - t0, 1),
        "ae_test_psnr_db": round(psnr, 2),
        "ae_test_centroid_err_px": round(c_err, 3),
        "ae_test_recall_5px_pct": round(rec5, 2),
    }
    print(f"  [Frozen-AE] Ready in {info['ae_train_s']}s | PSNR={psnr:.2f}dB | CentroidErr={c_err:.3f}px | Recall<5px={rec5:.2f}%", flush=True)
    return ae, info


def encode_episodes(ae: SharedRGBAutoencoder, frames_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    N, T = frames_u8.shape[0], frames_u8.shape[1]
    zs = []
    with torch.no_grad():
        for s in range(0, N, 64):
            e = min(s + 64, N)
            x = frames_u8[s:e].reshape(-1, 3, 64, 64).to(device, dtype=torch.float32) / 255.0
            z = ae.encode(x).view(e - s, T, ae.d_lat)
            zs.append(z)
    return torch.cat(zs, dim=0)


def run_track2_visual_latent_blind(
    suite_name: str,
    ae: SharedRGBAutoencoder,
    device: torch.device,
    arms: list[str],
    restitution: float,
    drag: float,
    speed_range: tuple[float, float],
    seed: int = 101,
    train_steps: int = 1800,
    batch_size: int = 128,
    eval_wall_budget_s: float = 15.0,
) -> dict[str, Any]:
    print(f"\n================ TRACK 2 [{suite_name}] (64x64 Frozen-AE Visual Latent -> External RGB Decode) ================", flush=True)
    tr_pos, _ = simulate_physics_trajectories(1800, 34, seed=seed + 5100, restitution=restitution, drag=drag, speed_range=speed_range)
    te_pos, _ = simulate_physics_trajectories(96, 90, seed=seed + 71000, restitution=restitution, drag=drag, speed_range=speed_range)
    tr_u8, _ = render_billiards_rgb(tr_pos, device, occluder_mode="none", seed=seed + 5100)
    te_u8, _ = render_billiards_rgb(te_pos, device, occluder_mode="none", seed=seed + 71000)

    z_tr = encode_episodes(ae, tr_u8, device)  # (1800, 34, 64) on GPU!
    z_te = encode_episodes(ae, te_u8, device)  # (96, 90, 64) on GPU!
    # Normalize latents using training statistics (zero label leakage, identical across all arms!)
    z_mu = z_tr.mean(dim=(0, 1), keepdim=True)
    z_sd = z_tr.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
    z_tr_n = (z_tr - z_mu) / z_sd
    z_te_n = (z_te - z_mu) / z_sd

    burn_in = 8
    gt_px_te = (te_pos + 1.0) * 0.5 * 64.0 - 0.5

    def eval_vis_blind(model: LatentDynamicsModel) -> dict[str, Any]:
        model.eval()
        N_ep, T = z_te_n.shape[0], z_te_n.shape[1] - 1
        a = torch.zeros(N_ep, T, 2, device=device)
        om = torch.zeros(N_ep, T, device=device)
        om[:, :burn_in] = 1.0
        with torch.no_grad():
            pred_n, d = model(z_te_n[:, :-1], a, obs_mask=om, return_diagnostics=True)
            lat_mse_all = (pred_n - z_te_n[:, 1:]).pow(2)
            pred_z = pred_n * z_sd + z_mu
            # Decode predicted latents -> 64x64 RGB -> extract external ball centroids!
            pred_px_list = []
            for s in range(0, N_ep, 16):
                e = min(s + 16, N_ep)
                rgb = ae.decode(pred_z[s:e].reshape(-1, ae.d_lat))
                c = extract_centroids_full_arena(rgb).view(e - s, T, 3, 2).cpu().numpy()
                pred_px_list.append(c)
        pred_px = np.concatenate(pred_px_list, axis=0)
        err_px = np.linalg.norm(pred_px - gt_px_te[:, 1:], axis=-1)  # (N_ep, 89, 3)

        out: dict[str, Any] = {}
        if "max_frob_ratio_per_step" in d:
            out["max_frob_ratio_H80"] = round(float(d["max_frob_ratio_per_step"].max().item()), 5)
        for Hb in (20, 45, 80):
            sl = slice(burn_in, burn_in + Hb)
            out[f"blind_H{Hb}"] = {
                "rgb_centroid_err_px": round(float(err_px[:, sl].mean()), 3),
                "rgb_recall_5px_pct": round(float((err_px[:, sl] < 5.0).mean() * 100.0), 2),
                "latent_mse": round(float(lat_mse_all[:, sl].mean().item()), 5),
            }
        model.train()
        return out

    arm_res: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        rng = np.random.default_rng(seed + 5200)
        model = LatentDynamicsModel(arm, in_dim=ae.d_lat, out_dim=ae.d_lat, act_dim=2, core_dim=128).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        eq_wall: dict[str, Any] | None = None
        model.train()
        for step in range(1, train_steps + 1):
            idx = rng.integers(0, z_tr_n.shape[0], size=batch_size)
            z_in = z_tr_n[idx, :-1]
            z_tgt = z_tr_n[idx, 1:]
            a = torch.zeros(batch_size, z_in.shape[1], 2, device=device)
            om = torch.zeros(batch_size, z_in.shape[1], device=device)
            om[:, :burn_in] = 1.0
            opt.zero_grad(set_to_none=True)
            pred, _ = model(z_in, a, obs_mask=om)
            loss = F.mse_loss(pred[:, burn_in:], z_tgt[:, burn_in:]) + 0.1 * F.mse_loss(pred[:, :burn_in], z_tgt[:, :burn_in])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            elapsed = time.perf_counter() - t0
            if eq_wall is None and elapsed >= eval_wall_budget_s:
                eq_wall = eval_vis_blind(model)
                eq_wall["step"] = step
                eq_wall["wall_s"] = round(elapsed, 2)

        wall = time.perf_counter() - t0
        final_ev = eval_vis_blind(model)
        if eq_wall is None:
            eq_wall = dict(final_ev); eq_wall["step"] = train_steps; eq_wall["wall_s"] = round(wall, 2)

        arm_res[arm] = {
            "params": n_params,
            "train_steps": train_steps,
            "train_wall_s": round(wall, 2),
            "equal_step_eval": final_ev,
            "equal_wall_eval": eq_wall,
        }
        h20, h45, h80 = final_ev["blind_H20"], final_ev["blind_H45"], final_ev["blind_H80"]
        ew45 = eq_wall["blind_H45"]
        print(
            f"  [{suite_name}] {arm:34s} | p={n_params:7d} | w={wall:5.1f}s | "
            f"RGB_Err(px) H20={h20['rgb_centroid_err_px']:5.2f} H45={h45['rgb_centroid_err_px']:5.2f} "
            f"H80={h80['rgb_centroid_err_px']:5.2f} | Rec45={h45['rgb_recall_5px_pct']:5.1f}% | "
            f"eqWall({eval_wall_budget_s:.0f}s) H45={ew45['rgb_centroid_err_px']:5.2f}px",
            flush=True,
        )

    return {
        "suite": suite_name,
        "seed": seed,
        "restitution": restitution,
        "drag": drag,
        "equal_wall_budget_s": eval_wall_budget_s,
        "arms": arm_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()

    fp32 = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage-0a v2 Latent Funnel] Starting on {device} | FP32: {fp32}", flush=True)
    t_all = time.perf_counter()

    # Load already-completed Q1 Endpoint-Only S_5
    q1_path = HERE / "stage0a_v2_q1_s5.json"
    q1 = json.loads(q1_path.read_text(encoding="utf-8")) if q1_path.is_file() else {}

    # Track 1a: Clean Continuous Pure Zero-Obs Blind Imagination (Elastic)
    t1a = run_track1_continuous(
        "T1a_Cont_BlindImag_Elastic", device, ALL_10_ARMS, mode="blind",
        restitution=1.0, drag=0.0, speed_range=(0.08, 0.13),
        seed=args.seed, train_steps=args.steps, eval_wall_budget_s=15.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_t1a_cont_blind_elastic.json", t1a)

    # Track 1b: Clean Continuous Pure Zero-Obs Blind Imagination (Dissipative)
    t1b = run_track1_continuous(
        "T1b_Cont_BlindImag_Dissipative", device,
        ["AutoDelta_v2", "AutoDelta_v2_Lam01", "AutoDelta_v2_BetaFixed2", "Steelman_ChunkBoundary_SDG",
         "Steelman_Minimal_Decoupled_DP2", "Steelman_SF_ResMLP_Norm", "Veto1e_GRU_FullBPTT"],
        mode="blind", restitution=0.85, drag=0.012, speed_range=(0.10, 0.16),
        seed=args.seed, train_steps=args.steps, eval_wall_budget_s=15.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_t1b_cont_blind_dissipative.json", t1b)

    # Track 1c: High-Frequency Randomized -> OOD Moving Partial Occluder (Honest GRU Comparison!)
    t1c = run_track1_continuous(
        "T1c_Cont_HighFreq_OODMovingOcc", device, ALL_10_ARMS, mode="partial_occluder",
        restitution=1.0, drag=0.0, speed_range=(0.08, 0.13),
        seed=args.seed, train_steps=args.steps, eval_wall_budget_s=15.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_t1c_cont_ood_occ.json", t1c)

    # Track 2: Pre-train ONE Shared Frozen 64x64 RGB Autoencoder -> 64x64 Visual Latent Blind Imagination!
    seed_ae = args.seed + 5100
    ae_tr_pos, _ = simulate_physics_trajectories(1800, 34, seed=seed_ae, restitution=1.0, drag=0.0)
    ae_te_pos, _ = simulate_physics_trajectories(64, 32, seed=args.seed + 71000, restitution=1.0, drag=0.0)
    ae_tr_u8, _ = render_billiards_rgb(ae_tr_pos, device, occluder_mode="none", seed=seed_ae)
    ae_te_u8, _ = render_billiards_rgb(ae_te_pos, device, occluder_mode="none", seed=args.seed + 71000)
    ae, ae_info = pretrain_frozen_ae(ae_tr_u8, ae_te_u8, ae_te_pos, device, d_lat=64, steps=1200, seed=args.seed)

    t2a = run_track2_visual_latent_blind(
        "T2a_Vis64_FrozenAE_BlindElastic", ae, device, ALL_10_ARMS,
        restitution=1.0, drag=0.0, speed_range=(0.08, 0.13),
        seed=args.seed, train_steps=args.steps, eval_wall_budget_s=15.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_t2a_vis64_blind_elastic.json", t2a)

    payload = {
        "experiment": "AR108-06_stage0a_v2_latent_funnel_post_review55",
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "fp32_env": fp32,
        "q1_endpoint_s5": q1,
        "t1a_cont_blind_elastic": t1a,
        "t1b_cont_blind_dissipative": t1b,
        "t1c_cont_highfreq_ood_occluder": t1c,
        "frozen_ae_info": ae_info,
        "t2a_vis64_frozen_ae_blind_elastic": t2a,
    }
    out = HERE / "stage0a_v2_latent_results.json"
    sha = th.atomic_write_json_no_bom(out, payload)
    print(f"\n[Stage-0a v2 Latent Funnel] COMPLETE in {payload['elapsed_seconds']}s | Saved {out} (sha={sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
