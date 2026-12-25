"""
AR108-06 Stage-0a v2 Funnel (Post-External-Review-#55 Surgical Patch):
  Q1 (Endpoint-Only S_5 Shell Game)           : Non-commutative group tracking (N_train in [3..8] -> N_test=8,16,30,50; endpoint supervision ONLY!)
  Q2 (Long-Horizon Pure Zero-Obs Blind Imag)  : 64x64 RGB 3-Ball Colliding Billiards (Elastic & Dissipative), 8-frame burn-in -> 20/45/80 frames 100% blind!
  Q3 (Anti-Coord-Cheating Random/OOD Occluder): Per-episode randomized 45% curtain in train -> UNSEEN recolored + drifting occluder in test (H=30,90,120)!

Includes ALL External Review #55 lethal steelmen & ablations:
  - AutoDelta_v2 (Ours: P0-1 lossless Pi_{B_R} + lam_grad=0.0, P0-2 decoupled T_act x zero-init T_fb, P0-3 parallel WY, P0-4 head split)
  - AutoDelta_v2_Lam01 (lam_grad=0.1 damped feedback gradient ablation)
  - AutoDelta_v2_BetaFixed2 (pure reflection beta=2 vs free beta ablation)
  - Steelman_ChunkBoundary_SDG (C=4 chunk-boundary state feedback, ICLR'27 SDG)
  - Steelman_Minimal_Decoupled_DP2 (2-line decoupled open-loop DP2, NO state feedback)
  - Veto1b_DeltaProduct2_ChunkParallel (TRUE chunk-parallel WY open-loop DeltaProduct-2)
  - Steelman_SF_ResMLP_Norm (1-line residual state-feedback MLP + exact same Pi_{B_R})
  - Veto1c_Slot_DLinOSS (damped complex-diagonal multi-slot SSM + cross-slot attn + gate)
  - Veto1e_GRU_FullBPTT & Veto1f_ConvGRU_FullBPTT (equal-params AND equal-wall-clock!)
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
from models_autodelta_v2 import VisualWorldModelV2, build_core_v2, count_parameters

S5_SWAPS: list[tuple[int, int] | None] = [
    None,
    (0, 1), (0, 2), (0, 3), (0, 4),
    (1, 2), (1, 3), (1, 4),
    (2, 3), (2, 4),
    (3, 4),
]
S5_ACT_DIM = len(S5_SWAPS)

BALL_RADIUS = 0.14
BALL_COLORS = np.array(
    [
        [1.0, 0.12, 0.12],
        [0.12, 1.0, 0.12],
        [0.18, 0.42, 1.0],
    ],
    dtype=np.float32,
)


# ===========================================================================
# QUADRANT 1: Endpoint-Only S_5 Shell Game (No Peeking Under Cups!)
# ===========================================================================
def generate_s5_endpoint_batch(
    batch_size: int,
    horizon: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = horizon + 1
    obs = np.full((batch_size, T, 25), -0.5, dtype=np.float32)
    acts = np.zeros((batch_size, T, S5_ACT_DIM), dtype=np.float32)
    final_targets = np.zeros((batch_size, 5), dtype=np.int64)

    for b in range(batch_size):
        perm = rng.permutation(5)
        init_oh = np.zeros((5, 5), dtype=np.float32)
        for slot in range(5):
            init_oh[slot, perm[slot]] = 1.0
        obs[b, 0] = init_oh.reshape(-1)
        acts[b, 0, 0] = 1.0
        cur = perm.copy()
        for t in range(1, T):
            a_idx = int(rng.integers(1, S5_ACT_DIM))
            i, j = S5_SWAPS[a_idx]  # type: ignore[misc]
            cur[i], cur[j] = cur[j], cur[i]
            acts[b, t, a_idx] = 1.0
        final_targets[b] = cur

    return (
        torch.from_numpy(obs).to(device),
        torch.from_numpy(acts).to(device),
        torch.from_numpy(final_targets).to(device),
    )


class S5ModelV2(nn.Module):
    def __init__(self, arm_name: str, obs_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.obs_embed = nn.Sequential(nn.Linear(25, obs_dim), nn.SiLU(), nn.Linear(obs_dim, obs_dim))
        self.core = build_core_v2(arm_name, obs_dim=obs_dim, act_dim=S5_ACT_DIM, out_dim=out_dim)
        self.head = nn.Linear(out_dim, 25)

    def forward(self, obs_raw: torch.Tensor, acts: torch.Tensor, return_diagnostics: bool = False):
        e = self.obs_embed(obs_raw)
        out_seq, _, diags = self.core.forward_sequence(e, acts, obs_mask=None, return_diagnostics=return_diagnostics)
        logits = self.head(out_seq[:, -1]).view(obs_raw.shape[0], 5, 5)
        return logits, diags


def run_q1_s5_endpoint(
    device: torch.device,
    seed: int = 101,
    train_steps: int = 1500,
    batch_size: int = 256,
    eval_wall_budget_s: float = 12.0,
) -> dict[str, Any]:
    print("\n================ Q1: ENDPOINT-ONLY S_5 SHELL GAME (N in [3..8] -> 8, 16, 30, 50) ================", flush=True)
    arms = [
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
    parity = th.assert_arm_parity({
        a: {"action_dim": S5_ACT_DIM, "obs_dim": 25, "max_steps": 50, "action_limit": 1.0, "control_hz": 1.0}
        for a in arms
    })

    test_rng = np.random.default_rng(seed + 91000)
    test_sets = {N: generate_s5_endpoint_batch(256, N, test_rng, device) for N in (8, 16, 30, 50)}

    def eval_s5(model: S5ModelV2) -> dict[str, Any]:
        model.eval()
        res: dict[str, Any] = {}
        with torch.no_grad():
            for N, (obs, acts, gold) in test_sets.items():
                logits, diags = model(obs, acts, return_diagnostics=(N == 50))
                preds = logits.argmax(dim=-1)
                res[f"N{N}_exact_pct"] = round(float((preds == gold).all(dim=-1).float().mean().item() * 100.0), 2)
                res[f"N{N}_slot_pct"] = round(float((preds == gold).float().mean().item() * 100.0), 2)
                if N == 50 and "max_frob_ratio_per_step" in diags:
                    res["N50_max_frob_ratio"] = round(float(diags["max_frob_ratio_per_step"].max().item()), 6)
        model.train()
        return res

    arm_res: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        tr_rng = np.random.default_rng(seed + 1100)
        model = S5ModelV2(arm).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        eq_wall_snap: dict[str, Any] | None = None
        model.train()
        for step in range(1, train_steps + 1):
            # Sample random horizon N in [3, 8], supervise ONLY final endpoint t=N!
            N_cur = int(tr_rng.integers(3, 9))
            obs, acts, gold = generate_s5_endpoint_batch(batch_size, N_cur, tr_rng, device)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(obs, acts)
            loss = F.cross_entropy(logits.reshape(-1, 5), gold.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            elapsed = time.perf_counter() - t0
            if eq_wall_snap is None and elapsed >= eval_wall_budget_s:
                eq_wall_snap = eval_s5(model)
                eq_wall_snap["step"] = step
                eq_wall_snap["wall_s"] = round(elapsed, 2)

        wall = time.perf_counter() - t0
        final_ev = eval_s5(model)
        if eq_wall_snap is None:
            eq_wall_snap = dict(final_ev)
            eq_wall_snap["step"] = train_steps
            eq_wall_snap["wall_s"] = round(wall, 2)

        arm_res[arm] = {
            "params": n_params,
            "train_steps": train_steps,
            "train_wall_s": round(wall, 2),
            "equal_step_eval": final_ev,
            "equal_wall_eval": eq_wall_snap,
        }
        print(
            f"  [Q1-S5] {arm:36s} | p={n_params:7d} | w={wall:5.1f}s | "
            f"N8={final_ev['N8_exact_pct']:6.2f}% N16={final_ev['N16_exact_pct']:6.2f}% "
            f"N30={final_ev['N30_exact_pct']:6.2f}% N50={final_ev['N50_exact_pct']:6.2f}% | "
            f"eqWall({eval_wall_budget_s:.0f}s) N30={eq_wall_snap['N30_exact_pct']:6.2f}%",
            flush=True,
        )

    return {
        "suite": "Q1_EndpointOnly_S5",
        "seed": seed,
        "equal_wall_budget_s": eval_wall_budget_s,
        "arm_parity": parity,
        "arms": arm_res,
    }


# ===========================================================================
# SHARED 64x64 3-BALL COLLIDING BILLIARDS SIMULATOR + ANTI-CHEAT OCCLUDERS
# ===========================================================================
def simulate_physics_trajectories(
    n_episodes: int,
    horizon: int,
    seed: int,
    restitution: float = 1.0,
    drag: float = 0.0,
    speed_range: tuple[float, float] = (0.08, 0.13),
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_balls = 3
    r = BALL_RADIUS
    lim = 1.0 - r
    pos = np.zeros((n_episodes, n_balls, 2), dtype=np.float32)
    vel = np.zeros((n_episodes, n_balls, 2), dtype=np.float32)

    for ep in range(n_episodes):
        pts = []
        for b in range(n_balls):
            for _ in range(200):
                p = rng.uniform(-lim + 0.02, lim - 0.02, size=2).astype(np.float32)
                if all(np.linalg.norm(p - q) > 2.25 * r for q in pts):
                    pts.append(p)
                    break
            else:
                pts.append(np.array([-0.5 + 0.45 * b, -0.3 + 0.3 * b], dtype=np.float32))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            spd = float(rng.uniform(speed_range[0], speed_range[1]))
            vel[ep, b] = [spd * math.cos(ang), spd * math.sin(ang)]
        pos[ep] = np.stack(pts, axis=0)

    pos_hist = np.zeros((n_episodes, horizon, n_balls, 2), dtype=np.float32)
    vel_hist = np.zeros((n_episodes, horizon, n_balls, 2), dtype=np.float32)
    n_sub = 4
    dt = 1.0 / n_sub
    for t in range(horizon):
        pos_hist[:, t] = pos
        vel_hist[:, t] = vel
        for _ in range(n_sub):
            pos = pos + vel * dt
            hit_lo = pos < -lim
            pos = np.where(hit_lo, -2.0 * lim - pos, pos)
            vel = np.where(hit_lo, -restitution * vel, vel)
            hit_hi = pos > lim
            pos = np.where(hit_hi, 2.0 * lim - pos, pos)
            vel = np.where(hit_hi, -restitution * vel, vel)
            for i in range(n_balls):
                for j in range(i + 1, n_balls):
                    diff = pos[:, i] - pos[:, j]
                    dist2 = (diff * diff).sum(axis=-1)
                    coll = dist2 < (2.0 * r) ** 2
                    if np.any(coll):
                        dist = np.sqrt(np.maximum(dist2[coll], 1e-8))[:, None]
                        nrm = diff[coll] / dist
                        rel_v = vel[coll, i] - vel[coll, j]
                        vn = (rel_v * nrm).sum(axis=-1, keepdims=True)
                        imp = np.where(vn < 0.0, -0.5 * (1.0 + restitution) * vn * nrm, 0.0)
                        vel[coll, i] += imp
                        vel[coll, j] -= imp
                        overlap = (2.0 * r - dist) * 0.501
                        pos[coll, i] += overlap * nrm
                        pos[coll, j] -= overlap * nrm
        if drag > 0.0:
            vel = vel * (1.0 - drag)
    return pos_hist, vel_hist


def render_billiards_rgb(
    pos_hist: np.ndarray,
    device: torch.device,
    occluder_mode: str = "none",  # "none" | "random_static" | "ood_moving_recolored"
    seed: int = 101,
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Renders 64x64 RGB frames (uint8 on CPU) + boolean occluded mask (N, T, 3).
    occluder_mode:
      - "none": clean un-occluded frames (for Q2 Pure Zero-Observation Blind Imagination!)
      - "random_static": per-episode random 45% opaque vertical band (x0 in [-0.90, 0.10], width 0.90), gray
      - "ood_moving_recolored": UNSEEN warm amber color + horizontal drifting band at test time!
    """
    N_ep, T, _, _ = pos_hist.shape
    H, W = 64, 64
    ys = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device)
    xs = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid_x = xx.view(1, 1, 1, H, W)
    grid_y = yy.view(1, 1, 1, H, W)
    colors = torch.from_numpy(BALL_COLORS).to(device).view(1, 1, 3, 3, 1, 1)
    r = BALL_RADIUS

    rng = np.random.default_rng(seed + 4444)
    # Curtain bounds per (ep, t): x_lo, x_hi in [-1, 1]
    band_w = 0.90  # 45% of [-1, 1]
    x_lo_arr = np.full((N_ep, T), 10.0, dtype=np.float32)
    x_hi_arr = np.full((N_ep, T), 10.0, dtype=np.float32)
    if occluder_mode == "random_static":
        x0 = rng.uniform(-0.90, 0.10, size=(N_ep, 1)).astype(np.float32)
        x_lo_arr[:] = x0
        x_hi_arr[:] = x0 + band_w
        occ_rgb = torch.tensor([0.34, 0.34, 0.38], device=device).view(1, 1, 3, 1, 1)
    elif occluder_mode == "ood_moving_recolored":
        phase = rng.uniform(0.0, 2.0 * math.pi, size=(N_ep, 1))
        t_idx = np.arange(T)[None, :]
        # Smoothly drifting band in [-0.90, 0.10] with UNSEEN amber color!
        x0 = -0.40 + 0.48 * np.sin(0.045 * t_idx + phase)
        x_lo_arr[:] = x0.astype(np.float32)
        x_hi_arr[:] = (x0 + band_w).astype(np.float32)
        occ_rgb = torch.tensor([0.62, 0.40, 0.18], device=device).view(1, 1, 3, 1, 1)
    else:
        occ_rgb = None

    # Ground-truth hidden flag per ball (EVALUATION ONLY)
    bx = pos_hist[..., 0]  # (N_ep, T, 3)
    gt_hidden = (bx >= x_lo_arr[:, :, None] - 0.03) & (bx <= x_hi_arr[:, :, None] + 0.03)

    frames_u8 = torch.empty((N_ep, T, 3, H, W), dtype=torch.uint8)
    chunk = 64
    with torch.no_grad():
        for s in range(0, N_ep, chunk):
            e = min(s + chunk, N_ep)
            p_c = torch.from_numpy(pos_hist[s:e]).to(device)
            dx = grid_x - p_c[..., 0].unsqueeze(-1).unsqueeze(-1)
            dy = grid_y - p_c[..., 1].unsqueeze(-1).unsqueeze(-1)
            mask = torch.sigmoid((r * r - (dx * dx + dy * dy)) * 180.0).unsqueeze(3)
            img = (mask * colors).sum(dim=2).clamp(0.0, 1.0)
            img = torch.maximum(img, torch.tensor([0.05, 0.05, 0.07], device=device).view(1, 1, 3, 1, 1))
            if occ_rgb is not None:
                xl = torch.from_numpy(x_lo_arr[s:e]).to(device).view(e - s, T, 1, 1, 1)
                xh = torch.from_numpy(x_hi_arr[s:e]).to(device).view(e - s, T, 1, 1, 1)
                occ_mask = (xx.view(1, 1, 1, H, W) >= xl) & (xx.view(1, 1, 1, H, W) <= xh)
                img = torch.where(occ_mask, occ_rgb.expand_as(img), img)
            frames_u8[s:e] = (img * 255.0).round().to(torch.uint8).cpu()

    return frames_u8, gt_hidden


def extract_centroids_full_arena(pred_rgb: torch.Tensor) -> torch.Tensor:
    """Strictly external visual centroid extractor on full 64x64 RGB image -> (N, 3, 2) in px [0..63]."""
    N, _, H, W = pred_rgb.shape
    device = pred_rgb.device
    r_c, g_c, b_c = pred_rgb[:, 0], pred_rgb[:, 1], pred_rgb[:, 2]
    dom = torch.stack([
        (r_c - torch.maximum(g_c, b_c)).clamp(min=0.0),
        (g_c - torch.maximum(r_c, b_c)).clamp(min=0.0),
        (b_c - torch.maximum(r_c, g_c)).clamp(min=0.0),
    ], dim=1)  # (N, 3, 64, 64)
    w = dom ** 3
    w_sum = w.flatten(2).sum(dim=-1) + 1e-8
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    cx = (w * xs).sum(dim=(-2, -1)) / w_sum
    cy = (w * ys).sum(dim=(-2, -1)) / w_sum
    return torch.stack([cx, cy], dim=-1)


# ===========================================================================
# QUADRANT 2: Long-Horizon Pure Zero-Observation Blind Imagination (H_blind=20,45,80)
# ===========================================================================
def run_q2_blind_imagination(
    suite_name: str,
    device: torch.device,
    arms: list[str],
    restitution: float,
    drag: float,
    speed_range: tuple[float, float],
    seed: int = 101,
    train_steps: int = 600,
    batch_size: int = 64,
    eval_wall_budget_s: float = 25.0,
) -> dict[str, Any]:
    print(f"\n================ {suite_name} (8-frame burn-in -> 20/45/80 PURE ZERO-OBS BLIND IMAGINATION) ================", flush=True)
    tr_pos, _ = simulate_physics_trajectories(1200, 32, seed=seed + 2100, restitution=restitution, drag=drag, speed_range=speed_range)
    te_pos, _ = simulate_physics_trajectories(96, 90, seed=seed + 51000, restitution=restitution, drag=drag, speed_range=speed_range)
    tr_u8, _ = render_billiards_rgb(tr_pos, device, occluder_mode="none", seed=seed + 2100)
    te_u8, _ = render_billiards_rgb(te_pos, device, occluder_mode="none", seed=seed + 51000)

    # Zero t=0 leakage check (identical t=0 frame across elastic vs dissipative regimes!)
    alt_pos, _ = simulate_physics_trajectories(4, 2, seed=seed + 2100, restitution=0.75, drag=0.04, speed_range=speed_range)
    alt_u8, _ = render_billiards_rgb(alt_pos, device, occluder_mode="none", seed=seed + 2100)
    t0_chk = th.assert_zero_t0_leakage(
        {"regime_a": tr_u8[:4, 0].numpy().astype(np.float32) / 255.0, "regime_b": alt_u8[:4, 0].numpy().astype(np.float32) / 255.0},
        atol=1e-6, window_name=f"t=0_{suite_name}",
    )
    parity = th.assert_arm_parity({
        a: {"action_dim": 2, "obs_dim": 64 * 64 * 3, "max_steps": 88, "action_limit": 1.0, "control_hz": 20.0}
        for a in arms
    })

    burn_in = 8
    gt_px_te = (te_pos + 1.0) * 0.5 * 64.0 - 0.5  # (96, 90, 3, 2)

    def eval_blind(model: VisualWorldModelV2) -> dict[str, Any]:
        model.eval()
        N_ep, T = te_u8.shape[0], te_u8.shape[1] - 1  # 89 steps predicting frames 1..89
        preds_all = []
        frob_max = 0.0
        with torch.no_grad():
            for s in range(0, N_ep, 32):
                e = min(s + 32, N_ep)
                x = te_u8[s:e, :-1].to(device, dtype=torch.float32) / 255.0
                a = torch.zeros(e - s, T, 2, device=device, dtype=torch.float32)
                om = torch.zeros(e - s, T, device=device, dtype=torch.float32)
                om[:, :burn_in] = 1.0  # 100% ZERO observations for t >= 8!
                p, _, d = model(x, a, obs_mask=om, return_diagnostics=True)
                preds_all.append(p.cpu())
                if "max_frob_ratio_per_step" in d:
                    frob_max = max(frob_max, float(d["max_frob_ratio_per_step"].max().item()))
        pred = torch.cat(preds_all, dim=0)  # (N_ep, 89, 3, 64, 64), predicts gt frames 1..89
        gt_px_next = gt_px_te[:, 1:]

        pred_px_list = []
        with torch.no_grad():
            for s in range(0, N_ep, 16):
                e = min(s + 16, N_ep)
                c = extract_centroids_full_arena(pred[s:e].reshape(-1, 3, 64, 64).to(device))
                pred_px_list.append(c.view(e - s, T, 3, 2).cpu().numpy())
        pred_px = np.concatenate(pred_px_list, axis=0)
        err_px = np.linalg.norm(pred_px - gt_px_next, axis=-1)  # (N_ep, 89, 3)

        out: dict[str, Any] = {"max_frob_ratio_H80": round(frob_max, 5)}
        for H_b in (20, 45, 80):
            # Score window: blind steps burn_in .. burn_in + H_b
            sl = slice(burn_in, burn_in + H_b)
            # Also report endpoint window (last 5 frames of blind rollout)
            sl_end = slice(burn_in + H_b - 5, burn_in + H_b)
            out[f"blind_H{H_b}"] = {
                "mean_centroid_err_px": round(float(err_px[:, sl].mean()), 3),
                "end_centroid_err_px": round(float(err_px[:, sl_end].mean()), 3),
                "recall_5px_pct": round(float((err_px[:, sl] < 5.0).mean() * 100.0), 2),
                "end_recall_5px_pct": round(float((err_px[:, sl_end] < 5.0).mean() * 100.0), 2),
            }
        model.train()
        return out

    arm_res: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        rng = np.random.default_rng(seed + 3100)
        model = VisualWorldModelV2(arm, act_dim=2, obs_dim=128, out_dim=256).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        eq_wall_snap: dict[str, Any] | None = None
        model.train()
        last_loss = 0.0
        for step in range(1, train_steps + 1):
            idx = rng.integers(0, tr_u8.shape[0], size=batch_size)
            x = tr_u8[idx].to(device, dtype=torch.float32) / 255.0  # (B, 32, 3, 64, 64)
            a = torch.zeros(batch_size, 31, 2, device=device, dtype=torch.float32)
            om = torch.zeros(batch_size, 31, device=device, dtype=torch.float32)
            om[:, :burn_in] = 1.0  # Burn-in 8 frames -> 23 blind frames (100% pixel-only supervision!)

            opt.zero_grad(set_to_none=True)
            pred, _, _ = model(x[:, :-1], a, obs_mask=om, return_diagnostics=False)
            tgt = x[:, 1:]
            fg_w = 1.0 + 8.0 * (tgt.max(dim=2, keepdim=True).values > 0.35).float()
            loss = (fg_w * (pred - tgt).pow(2)).mean() + 0.25 * (fg_w * (pred - tgt).abs()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.item())

            elapsed = time.perf_counter() - t0
            if eq_wall_snap is None and elapsed >= eval_wall_budget_s:
                eq_wall_snap = eval_blind(model)
                eq_wall_snap["step"] = step
                eq_wall_snap["wall_s"] = round(elapsed, 2)

        wall = time.perf_counter() - t0
        final_ev = eval_blind(model)
        final_ev["train_loss"] = round(last_loss, 5)
        if eq_wall_snap is None:
            eq_wall_snap = dict(final_ev)
            eq_wall_snap["step"] = train_steps
            eq_wall_snap["wall_s"] = round(wall, 2)

        arm_res[arm] = {
            "params": n_params,
            "train_steps": train_steps,
            "train_wall_s": round(wall, 2),
            "equal_step_eval": final_ev,
            "equal_wall_eval": eq_wall_snap,
        }
        h20, h45, h80 = final_ev["blind_H20"], final_ev["blind_H45"], final_ev["blind_H80"]
        ew45 = eq_wall_snap["blind_H45"]
        print(
            f"  [{suite_name}] {arm:34s} | p={n_params/1e6:.2f}M | w={wall:5.1f}s | "
            f"Err(px) H20={h20['mean_centroid_err_px']:5.2f} H45={h45['mean_centroid_err_px']:5.2f} "
            f"H80={h80['mean_centroid_err_px']:5.2f} | Rec45={h45['recall_5px_pct']:5.1f}% | "
            f"eqWall({eval_wall_budget_s:.0f}s) H45={ew45['mean_centroid_err_px']:5.2f}px | Frob={final_ev['max_frob_ratio_H80']:.3f}",
            flush=True,
        )

    return {
        "suite": suite_name,
        "seed": seed,
        "restitution": restitution,
        "drag": drag,
        "burn_in": burn_in,
        "equal_wall_budget_s": eval_wall_budget_s,
        "t0_leakage": t0_chk,
        "arm_parity": parity,
        "arms": arm_res,
    }


# ===========================================================================
# QUADRANT 3: Anti-Coord-Cheating Random Curtain -> OOD Moving/Recolored Curtain
# ===========================================================================
def run_q3_ood_moving_occluder(
    device: torch.device,
    arms: list[str],
    seed: int = 101,
    train_steps: int = 600,
    batch_size: int = 64,
    eval_wall_budget_s: float = 25.0,
) -> dict[str, Any]:
    print("\n================ Q3: ANTI-CHEAT RANDOM CURTAIN -> OOD MOVING & RECOLORED OCCLUDER (H=30->90,120) ================", flush=True)
    tr_pos, _ = simulate_physics_trajectories(1200, 32, seed=seed + 2300, restitution=1.0, drag=0.0)
    te_pos, _ = simulate_physics_trajectories(96, 122, seed=seed + 53000, restitution=1.0, drag=0.0)
    tr_u8, _ = render_billiards_rgb(tr_pos, device, occluder_mode="random_static", seed=seed + 2300)
    te_u8, te_hid = render_billiards_rgb(te_pos, device, occluder_mode="ood_moving_recolored", seed=seed + 53000)

    gt_px_te = (te_pos + 1.0) * 0.5 * 64.0 - 0.5
    N_ep, T_tot = te_u8.shape[0], te_u8.shape[1]
    reem_mask = np.zeros((N_ep, T_tot, 3), dtype=bool)
    for ep in range(N_ep):
        for b in range(3):
            hid_run = 0
            for t in range(T_tot):
                if te_hid[ep, t, b]:
                    hid_run += 1
                else:
                    if hid_run >= 4:
                        for dt_re in range(3):
                            if t + dt_re < T_tot and (not te_hid[ep, t + dt_re, b]):
                                reem_mask[ep, t + dt_re, b] = True
                    hid_run = 0

    def eval_occ(model: VisualWorldModelV2) -> dict[str, Any]:
        model.eval()
        T = T_tot - 1
        preds_all = []
        frob_max = 0.0
        with torch.no_grad():
            for s in range(0, N_ep, 32):
                e = min(s + 32, N_ep)
                x = te_u8[s:e, :-1].to(device, dtype=torch.float32) / 255.0
                a = torch.zeros(e - s, T, 2, device=device, dtype=torch.float32)
                p, _, d = model(x, a, obs_mask=None, return_diagnostics=True)
                preds_all.append(p.cpu())
                if "max_frob_ratio_per_step" in d:
                    frob_max = max(frob_max, float(d["max_frob_ratio_per_step"].max().item()))
        pred = torch.cat(preds_all, dim=0)
        gt_px_next = gt_px_te[:, 1:]
        reem_next = reem_mask[:, 1:]

        pred_px_list = []
        with torch.no_grad():
            for s in range(0, N_ep, 16):
                e = min(s + 16, N_ep)
                c = extract_centroids_full_arena(pred[s:e].reshape(-1, 3, 64, 64).to(device))
                pred_px_list.append(c.view(e - s, T, 3, 2).cpu().numpy())
        pred_px = np.concatenate(pred_px_list, axis=0)
        err = np.linalg.norm(pred_px - gt_px_next, axis=-1)

        out: dict[str, Any] = {"max_frob_ratio_H120": round(frob_max, 5)}
        for H in (30, 90, 120):
            rm = reem_next[:, : H - 1]
            out[f"H{H}"] = {
                "reemerge_centroid_err_px": round(float(err[:, : H - 1][rm].mean()), 3) if rm.sum() > 0 else float("nan"),
                "reemerge_recall_5px_pct": round(float((err[:, : H - 1][rm] < 5.0).mean() * 100.0), 2) if rm.sum() > 0 else float("nan"),
                "reemerge_events": int(rm.sum()),
            }
        model.train()
        return out

    arm_res: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        rng = np.random.default_rng(seed + 3300)
        model = VisualWorldModelV2(arm, act_dim=2, obs_dim=128, out_dim=256).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        eq_wall_snap: dict[str, Any] | None = None
        model.train()
        for step in range(1, train_steps + 1):
            idx = rng.integers(0, tr_u8.shape[0], size=batch_size)
            x = tr_u8[idx].to(device, dtype=torch.float32) / 255.0
            a = torch.zeros(batch_size, 31, 2, device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred, _, _ = model(x[:, :-1], a, obs_mask=None, return_diagnostics=False)
            tgt = x[:, 1:]
            # Foreground ball-color dominance weight (pixel-only, ignores gray/amber curtain!)
            dom_max = torch.maximum(
                (tgt[:, :, 0] - torch.maximum(tgt[:, :, 1], tgt[:, :, 2])).clamp(min=0.0),
                torch.maximum(
                    (tgt[:, :, 1] - torch.maximum(tgt[:, :, 0], tgt[:, :, 2])).clamp(min=0.0),
                    (tgt[:, :, 2] - torch.maximum(tgt[:, :, 0], tgt[:, :, 1])).clamp(min=0.0),
                ),
            ).unsqueeze(2)
            fg_w = 1.0 + 10.0 * (dom_max > 0.25).float()
            loss = (fg_w * (pred - tgt).pow(2)).mean() + 0.2 * (fg_w * (pred - tgt).abs()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            elapsed = time.perf_counter() - t0
            if eq_wall_snap is None and elapsed >= eval_wall_budget_s:
                eq_wall_snap = eval_occ(model)
                eq_wall_snap["step"] = step
                eq_wall_snap["wall_s"] = round(elapsed, 2)

        wall = time.perf_counter() - t0
        final_ev = eval_occ(model)
        if eq_wall_snap is None:
            eq_wall_snap = dict(final_ev)
            eq_wall_snap["step"] = train_steps
            eq_wall_snap["wall_s"] = round(wall, 2)

        arm_res[arm] = {
            "params": n_params,
            "train_steps": train_steps,
            "train_wall_s": round(wall, 2),
            "equal_step_eval": final_ev,
            "equal_wall_eval": eq_wall_snap,
        }
        h30, h90, h120 = final_ev["H30"], final_ev["H90"], final_ev["H120"]
        ew120 = eq_wall_snap["H120"]
        print(
            f"  [Q3-OOD-Occ] {arm:34s} | p={n_params/1e6:.2f}M | w={wall:5.1f}s | "
            f"ReErr(px) H30={h30['reemerge_centroid_err_px']:5.2f} H90={h90['reemerge_centroid_err_px']:5.2f} "
            f"H120={h120['reemerge_centroid_err_px']:5.2f} | Rec120={h120['reemerge_recall_5px_pct']:5.1f}% | "
            f"eqWall({eval_wall_budget_s:.0f}s) H120={ew120['reemerge_centroid_err_px']:5.2f}px",
            flush=True,
        )

    return {
        "suite": "Q3_AntiCheat_Random_to_OODMovingRecolored_Occluder",
        "seed": seed,
        "equal_wall_budget_s": eval_wall_budget_s,
        "arms": arm_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--s5_steps", type=int, default=1500)
    parser.add_argument("--billiards_steps", type=int, default=600)
    args = parser.parse_args()

    fp32 = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage-0a v2 Funnel] Starting on {device} | FP32: {fp32}", flush=True)
    t_all = time.perf_counter()

    # Q1: Endpoint-Only S_5 Shell Game
    q1 = run_q1_s5_endpoint(device, seed=args.seed, train_steps=args.s5_steps, batch_size=256, eval_wall_budget_s=12.0)
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_q1_s5.json", q1)

    vis_arms = [
        "AutoDelta_v2",
        "AutoDelta_v2_Lam01",
        "AutoDelta_v2_BetaFixed2",
        "Steelman_ChunkBoundary_SDG",
        "Steelman_Minimal_Decoupled_DP2",
        "Veto1b_DeltaProduct2_ChunkParallel",
        "Steelman_SF_ResMLP_Norm",
        "Veto1c_Slot_DLinOSS",
        "Veto1e_GRU_FullBPTT",
        "Veto1f_ConvGRU_FullBPTT",
    ]

    # Q2a: Pure Zero-Observation Blind Imagination — Elastic 3-Ball Billiards
    q2_el = run_q2_blind_imagination(
        "Q2a_BlindImag_Elastic", device, arms=vis_arms, restitution=1.0, drag=0.0,
        speed_range=(0.08, 0.13), seed=args.seed, train_steps=args.billiards_steps, eval_wall_budget_s=25.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_q2a_blind_elastic.json", q2_el)

    # Q2b: Pure Zero-Observation Blind Imagination — Dissipative Friction 3-Ball Billiards
    q2_diss = run_q2_blind_imagination(
        "Q2b_BlindImag_Dissipative", device,
        arms=["AutoDelta_v2", "AutoDelta_v2_BetaFixed2", "Steelman_ChunkBoundary_SDG", "Steelman_Minimal_Decoupled_DP2", "Steelman_SF_ResMLP_Norm", "Veto1e_GRU_FullBPTT", "Veto1f_ConvGRU_FullBPTT"],
        restitution=0.85, drag=0.012, speed_range=(0.10, 0.16),
        seed=args.seed, train_steps=args.billiards_steps, eval_wall_budget_s=25.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_q2b_blind_dissipative.json", q2_diss)

    # Q3: Anti-Coord-Cheating Random Curtain -> OOD Moving/Recolored Occluder
    q3 = run_q3_ood_moving_occluder(
        device, arms=vis_arms, seed=args.seed, train_steps=args.billiards_steps, eval_wall_budget_s=25.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_v2_q3_ood_occluder.json", q3)

    payload = {
        "experiment": "AR108-06_stage0a_v2_funnel_post_review55",
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "fp32_env": fp32,
        "q1_endpoint_s5": q1,
        "q2a_blind_imag_elastic": q2_el,
        "q2b_blind_imag_dissipative": q2_diss,
        "q3_ood_moving_recolored_occluder": q3,
    }
    out = HERE / "stage0a_v2_results.json"
    sha = th.atomic_write_json_no_bom(out, payload)
    print(f"\n[Stage-0a v2 Funnel] COMPLETE in {payload['elapsed_seconds']}s | Saved {out} (sha={sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
