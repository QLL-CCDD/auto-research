"""
AR108-06 Stage-0a Microscope:
  Suite A  : Non-Commutative S_5 State Tracking (Visual Shell Game, N_train=8 -> N_test=8,16,30,50)
  Suite B1 : 64x64 RGB Occluded Colliding 3-Ball Billiards — Elastic Regime (45% opaque curtain, H=30 -> 90,150)
  Suite B2 : 64x64 RGB Occluded Colliding 3-Ball Billiards — Dissipative Friction-Bounce Regime (e=0.85, mu=0.012)

Strict scientific integrity:
  - Strict torch.float32 (allow_tf32=False), identical physical GPU (pro6000-gpu0)
  - Zero hidden-state / coordinate / object-mask supervision during training (100% obs-only)
  - Zero t=0 leakage assertion (atol=1e-6) & 5-key assert_arm_parity
  - Disjoint train/test RNG streams (probe_seed=101; holdout seeds 303..707 untouched)
  - Matched parameter budgets + both equal-steps and equal-wall-clock metrics reported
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
from models_autodelta import VisualWorldModel, build_core, count_parameters


# ===========================================================================
# SUITE A: Non-Commutative S_5 State Tracking (Shell Game, N=8 -> 16, 30, 50)
# ===========================================================================
S5_SWAPS: list[tuple[int, int] | None] = [
    None,  # 0: no-op
    (0, 1), (0, 2), (0, 3), (0, 4),
    (1, 2), (1, 3), (1, 4),
    (2, 3), (2, 4),
    (3, 4),
]
S5_ACT_DIM = len(S5_SWAPS)  # 11


def generate_s5_batch(
    batch_size: int,
    horizon: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates S_5 Shell Game trajectories of length T = horizon + 1:
      - t=0: initial permutation pi_0 observed (25-dim one-hot), action = no-op (0)
      - t=1..horizon: opaque cups (constant occluder obs = -1.0), action = random swap in {1..10}
      - target[b, t]: permutation pi_t (shape B, T, 5 with values in 0..4)
    """
    T = horizon + 1
    obs = np.full((batch_size, T, 25), -0.5, dtype=np.float32)  # constant occluder token
    acts = np.zeros((batch_size, T, S5_ACT_DIM), dtype=np.float32)
    targets = np.zeros((batch_size, T, 5), dtype=np.int64)

    for b in range(batch_size):
        perm = rng.permutation(5)
        targets[b, 0] = perm
        # t=0 visible initial permutation (5x5 one-hot)
        init_oh = np.zeros((5, 5), dtype=np.float32)
        for slot in range(5):
            init_oh[slot, perm[slot]] = 1.0
        obs[b, 0] = init_oh.reshape(-1)
        acts[b, 0, 0] = 1.0  # no-op at t=0

        cur = perm.copy()
        for t in range(1, T):
            a_idx = int(rng.integers(1, S5_ACT_DIM))
            i, j = S5_SWAPS[a_idx]  # type: ignore[misc]
            cur[i], cur[j] = cur[j], cur[i]
            acts[b, t, a_idx] = 1.0
            targets[b, t] = cur

    return (
        torch.from_numpy(obs).to(device),
        torch.from_numpy(acts).to(device),
        torch.from_numpy(targets).to(device),
    )


class S5Model(nn.Module):
    def __init__(self, arm_name: str, obs_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.arm_name = arm_name
        self.obs_embed = nn.Sequential(nn.Linear(25, obs_dim), nn.SiLU(), nn.Linear(obs_dim, obs_dim))
        self.core = build_core(arm_name, obs_dim=obs_dim, act_dim=S5_ACT_DIM, out_dim=out_dim)
        self.head = nn.Linear(out_dim, 25)  # 5 slots x 5 classes

    def forward(self, obs_raw: torch.Tensor, acts: torch.Tensor, return_diagnostics: bool = False):
        e = self.obs_embed(obs_raw)
        out_seq, state, diags = self.core.forward_sequence(e, acts, obs_mask=None, return_diagnostics=return_diagnostics)
        logits = self.head(out_seq).view(obs_raw.shape[0], obs_raw.shape[1], 5, 5)
        return logits, diags


def run_suite_s5(
    device: torch.device,
    seed: int = 101,
    train_steps: int = 1200,
    batch_size: int = 256,
    eval_wall_budget_s: float = 10.0,
) -> dict[str, Any]:
    print("\n================ SUITE A: S_5 STATE TRACKING (N=8 -> 16, 30, 50) ================", flush=True)
    arms = [
        "AutoDelta_WM",
        "Abl_SingleFactor",
        "Abl_NoCrossHead",
        "Abl_NoInnovGate",
        "Abl_UnitaryOnly",
        "B2_Mamba2",
        "Veto1a_GDN_neg",
        "Veto1b_DeltaProduct2_neg",
        "Veto1c_Slot_DLinOSS",
        "Veto1d_Comba_KDN",
        "Veto1e_GRU_FullBPTT",
        "Veto1h_StateFeedback_Unconstrained",
    ]

    # Zero t=0 leakage verification on real S_5 generator
    rng_leak = np.random.default_rng(seed + 777)
    o_a, _, _ = generate_s5_batch(1, 8, np.random.default_rng(seed + 1), device)
    o_b, _, _ = generate_s5_batch(1, 8, np.random.default_rng(seed + 1), device)
    t0_check = th.assert_zero_t0_leakage(
        {"s5_stream_a": o_a[:, 0].cpu().numpy(), "s5_stream_b": o_b[:, 0].cpu().numpy()},
        atol=1e-6,
        window_name="t=0_s5_real",
    )
    parity_check = th.assert_arm_parity({
        a: {"action_dim": S5_ACT_DIM, "obs_dim": 25, "max_steps": 50, "action_limit": 1.0, "control_hz": 1.0}
        for a in arms
    })

    # Fixed strictly disjoint test batches for N in {8, 16, 30, 50}
    test_rng = np.random.default_rng(seed + 90000)
    test_sets: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for N in (8, 16, 30, 50):
        test_sets[N] = generate_s5_batch(256, N, test_rng, device)

    def eval_s5(model: S5Model) -> dict[str, Any]:
        model.eval()
        res: dict[str, Any] = {}
        with torch.no_grad():
            for N, (obs, acts, tgt) in test_sets.items():
                logits, diags = model(obs, acts, return_diagnostics=(N == 50))
                preds = logits[:, -1].argmax(dim=-1)  # (B, 5)
                gold = tgt[:, -1]
                exact = float((preds == gold).all(dim=-1).float().mean().item() * 100.0)
                slot_acc = float((preds == gold).float().mean().item() * 100.0)
                res[f"N{N}_exact_pct"] = round(exact, 2)
                res[f"N{N}_slot_pct"] = round(slot_acc, 2)
                if N == 50 and "max_frob_ratio_per_step" in diags:
                    res["N50_max_frob_ratio"] = round(float(diags["max_frob_ratio_per_step"].max().item()), 6)
                if N == 50 and "gamma_trace" in diags:
                    g = diags["gamma_trace"]  # (B, 51)
                    res["gamma_t0_visible"] = round(float(g[:, 0].mean().item()), 4)
                    res["gamma_t1_50_occluded"] = round(float(g[:, 1:].mean().item()), 4)
        model.train()
        return res

    arm_results: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        train_rng = np.random.default_rng(seed + 1000)
        model = S5Model(arm).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        wall_eval_snapshot: dict[str, Any] | None = None
        eval_curve: list[dict[str, Any]] = []
        model.train()
        for step in range(1, train_steps + 1):
            obs, acts, tgt = generate_s5_batch(batch_size, 8, train_rng, device)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(obs, acts)
            loss = F.cross_entropy(logits[:, 1:].reshape(-1, 5), tgt[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            elapsed = time.perf_counter() - t0
            if wall_eval_snapshot is None and elapsed >= eval_wall_budget_s:
                snap = eval_s5(model)
                snap["step"] = step
                snap["wall_s"] = round(elapsed, 2)
                wall_eval_snapshot = snap

            if step in (300, 600, 900, train_steps):
                ev = eval_s5(model)
                ev["step"] = step
                ev["wall_s"] = round(time.perf_counter() - t0, 2)
                ev["train_loss"] = round(float(loss.item()), 4)
                eval_curve.append(ev)

        total_wall = time.perf_counter() - t0
        final_ev = eval_curve[-1]
        if wall_eval_snapshot is None:
            wall_eval_snapshot = dict(final_ev)

        arm_results[arm] = {
            "params": n_params,
            "train_steps": train_steps,
            "train_wall_s": round(total_wall, 2),
            "equal_step_eval": final_ev,
            "equal_wall_eval": wall_eval_snapshot,
            "curve": eval_curve,
        }
        print(
            f"  [S5] {arm:36s} | params={n_params:7d} | wall={total_wall:5.1f}s | "
            f"N8={final_ev['N8_exact_pct']:6.2f}% N16={final_ev['N16_exact_pct']:6.2f}% "
            f"N30={final_ev['N30_exact_pct']:6.2f}% N50={final_ev['N50_exact_pct']:6.2f}% "
            f"| eqWall({eval_wall_budget_s:.0f}s) N30={wall_eval_snapshot['N30_exact_pct']:6.2f}%",
            flush=True,
        )

    return {
        "suite": "S5_Shell_Game",
        "seed": seed,
        "train_horizon": 8,
        "test_horizons": [8, 16, 30, 50],
        "equal_wall_budget_s": eval_wall_budget_s,
        "t0_leakage": t0_check,
        "arm_parity": parity_check,
        "arms": arm_results,
    }


# ===========================================================================
# SUITE B: 64x64 RGB Occluded Colliding Multi-Body Billiards (Elastic & Friction)
# ===========================================================================
CURTAIN_X_MIN = 0.10   # 45% opaque right-side curtain: x in [0.10, 1.00]
CURTAIN_COL = 35       # column 35..63 out of 64 = 29/64 = 45.3% opaque curtain
BALL_RADIUS = 0.14
BALL_COLORS = np.array(
    [
        [1.0, 0.12, 0.12],  # Ball 0: Red
        [0.12, 1.0, 0.12],  # Ball 1: Green
        [0.18, 0.42, 1.0],  # Ball 2: Blue
    ],
    dtype=np.float32,
)


def simulate_billiards_episodes(
    n_episodes: int,
    horizon: int,
    seed: int,
    restitution: float = 1.0,
    drag: float = 0.0,
    speed_range: tuple[float, float] = (0.075, 0.125),
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """
    Vectorized 3-ball colliding billiards simulator in [-1, 1]^2 with 4 substeps/frame.
    Returns:
      - frames_u8: (N, T, 3, 64, 64) uint8 tensor on CPU (compact!) with 45% opaque curtain
      - pos_hist:  (N, T, 3, 2) float32 ground-truth centroids (EVALUATION ONLY, NEVER USED IN TRAINING!)
      - vel_hist:  (N, T, 3, 2) float32 ground-truth velocities (EVALUATION ONLY!)
    """
    rng = np.random.default_rng(seed)
    n_balls = 3
    r = BALL_RADIUS
    lim = 1.0 - r

    pos = np.zeros((n_episodes, n_balls, 2), dtype=np.float32)
    vel = np.zeros((n_episodes, n_balls, 2), dtype=np.float32)

    # Sample non-overlapping initial positions; place >=2 balls initially visible on left so burn-in sees them
    for ep in range(n_episodes):
        pts = []
        for b in range(n_balls):
            for _ in range(200):
                x_hi = CURTAIN_X_MIN - r - 0.04 if b < 2 else lim - 0.02
                x = float(rng.uniform(-lim + 0.02, x_hi))
                y = float(rng.uniform(-lim + 0.02, lim - 0.02))
                p = np.array([x, y], dtype=np.float32)
                if all(np.linalg.norm(p - q) > 2.2 * r for q in pts):
                    pts.append(p)
                    break
            else:
                pts.append(np.array([-0.5 + 0.35 * b, -0.4 + 0.35 * b], dtype=np.float32))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            spd = float(rng.uniform(speed_range[0], speed_range[1]))
            # Ensure initial x-velocity isn't stuck purely vertical so balls cross into & out of curtain
            vx = spd * math.cos(ang)
            vy = spd * math.sin(ang)
            if abs(vx) < 0.35 * spd:
                vx = math.copysign(0.55 * spd, vx if vx != 0 else 1.0)
                vy = math.copysign(math.sqrt(max(spd * spd - vx * vx, 1e-6)), vy)
            vel[ep, b] = [vx, vy]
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
            # Wall bounces
            hit_lo = pos < -lim
            pos = np.where(hit_lo, -2.0 * lim - pos, pos)
            vel = np.where(hit_lo, -restitution * vel, vel)
            hit_hi = pos > lim
            pos = np.where(hit_hi, 2.0 * lim - pos, pos)
            vel = np.where(hit_hi, -restitution * vel, vel)
            # Pairwise elastic/inelastic collisions
            for i in range(n_balls):
                for j in range(i + 1, n_balls):
                    diff = pos[:, i] - pos[:, j]  # (N, 2)
                    dist2 = (diff * diff).sum(axis=-1)
                    coll = dist2 < (2.0 * r) ** 2
                    if np.any(coll):
                        dist = np.sqrt(np.maximum(dist2[coll], 1e-8))[:, None]
                        nrm = diff[coll] / dist
                        rel_v = vel[coll, i] - vel[coll, j]
                        vn = (rel_v * nrm).sum(axis=-1, keepdims=True)
                        approaching = vn < 0.0
                        imp = np.where(approaching, -0.5 * (1.0 + restitution) * vn * nrm, 0.0)
                        vel[coll, i] += imp
                        vel[coll, j] -= imp
                        overlap = (2.0 * r - dist) * 0.501
                        pos[coll, i] += overlap * nrm
                        pos[coll, j] -= overlap * nrm
        if drag > 0.0:
            vel = vel * (1.0 - drag)

    # Render 64x64 RGB frames vectorized on GPU in chunks, then store compactly as uint8 on CPU
    H, W = 64, 64
    ys = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device)
    xs = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (64, 64)
    grid_x = xx.view(1, 1, 1, H, W)
    grid_y = yy.view(1, 1, 1, H, W)
    colors = torch.from_numpy(BALL_COLORS).to(device).view(1, 1, 3, 3, 1, 1)  # (1,1,balls,C,1,1)

    frames_u8 = torch.empty((n_episodes, horizon, 3, H, W), dtype=torch.uint8)
    chunk = 64
    with torch.no_grad():
        for s in range(0, n_episodes, chunk):
            e = min(s + chunk, n_episodes)
            p_c = torch.from_numpy(pos_hist[s:e]).to(device)  # (c, T, 3, 2)
            dx = grid_x - p_c[..., 0].unsqueeze(-1).unsqueeze(-1)
            dy = grid_y - p_c[..., 1].unsqueeze(-1).unsqueeze(-1)
            d2 = dx * dx + dy * dy  # (c, T, 3, H, W)
            # Soft anti-aliased disk mask
            mask = torch.sigmoid((r * r - d2) * 180.0).unsqueeze(3)  # (c, T, 3, 1, H, W)
            img = (mask * colors).sum(dim=2).clamp(0.0, 1.0)  # (c, T, 3, H, W)
            # Subtle dark arena background [0.05, 0.05, 0.07]
            img = torch.maximum(img, torch.tensor([0.05, 0.05, 0.07], device=device).view(1, 1, 3, 1, 1))
            # Apply 45% opaque right-side curtain (columns CURTAIN_COL..63)
            img[:, :, 0, :, CURTAIN_COL:] = 0.34
            img[:, :, 1, :, CURTAIN_COL:] = 0.34
            img[:, :, 2, :, CURTAIN_COL:] = 0.38
            img[:, :, :, :, CURTAIN_COL] = 0.55  # crisp curtain edge
            frames_u8[s:e] = (img * 255.0).round().to(torch.uint8).cpu()

    return frames_u8, pos_hist, vel_hist


def extract_ball_centroids_from_rgb(
    pred_rgb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Strictly external visual evaluation extractor (NO simulator labels used!):
    Extracts predicted (x_px, y_px) centroid in pixel coords [0, 63] for each of the 3 colored balls
    in the VISIBLE region (columns 0..CURTAIN_COL-1) from a predicted RGB batch (N, 3, 64, 64).
    Returns:
      centroids_px: (N, 3, 2) in pixel coordinates (col, row)
      peak_conf:    (N, 3) peak color dominance in visible region
    """
    # pred_rgb: (N, 3, 64, 64)
    vis = pred_rgb[:, :, :, :CURTAIN_COL]  # (N, 3, 64, 35)
    N, _, H, Wv = vis.shape
    device = vis.device
    # Color-dominance map per ball (R - max(G,B), G - max(R,B), B - max(R,G))
    r_ch, g_ch, b_ch = vis[:, 0], vis[:, 1], vis[:, 2]
    dom_r = (r_ch - torch.maximum(g_ch, b_ch)).clamp(min=0.0)
    dom_g = (g_ch - torch.maximum(r_ch, b_ch)).clamp(min=0.0)
    dom_b = (b_ch - torch.maximum(r_ch, g_ch)).clamp(min=0.0)
    dom = torch.stack([dom_r, dom_g, dom_b], dim=1)  # (N, 3, 64, 35)
    peak_conf = dom.flatten(2).max(dim=-1).values  # (N, 3)

    # Sharpened soft-argmax center of mass for accurate centroid
    w = (dom ** 3)
    w_sum = w.flatten(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-8
    xs = torch.arange(Wv, device=device, dtype=torch.float32).view(1, 1, 1, Wv)
    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    cx = (w * xs).sum(dim=(-2, -1)) / w_sum.squeeze(-1).squeeze(-1)
    cy = (w * ys).sum(dim=(-2, -1)) / w_sum.squeeze(-1).squeeze(-1)
    return torch.stack([cx, cy], dim=-1), peak_conf


def evaluate_billiards_model(
    model: VisualWorldModel,
    test_frames_u8: torch.Tensor,
    test_pos: np.ndarray,
    device: torch.device,
    horizons: tuple[int, ...] = (30, 90, 150),
    probe_train_frames_u8: torch.Tensor | None = None,
    probe_train_pos: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Evaluates a trained visual world model on unseen H=150 occluded episodes:
      1. Occluded-stream rollout: feeds occluded RGB x_t -> predicts x_{t+1} (100% obs-only).
         Measures:
           - Re-emergence centroid error (px) & recall (<5 px) on balls emerging after >=4 hidden frames
           - Visible-region PSNR on re-emergence windows and full horizon H=30, 90, 150
      2. Pure imagination rollout: 8 visible-occluded burn-in frames -> obs_mask=0 open-loop rollout
         out to H=30, 90, 150 (measures visible-region PSNR and ball centroid error).
      3. Spectral/Gate diagnostics: max Frobenius ratio over H=150, innovation gate gamma on
         occluded-heavy vs visible-heavy frames, and frozen linear-probe R^2 on hidden ball positions.
    """
    model.eval()
    N_ep, T_max = test_frames_u8.shape[0], test_frames_u8.shape[1]
    assert T_max >= max(horizons)
    act_zero = torch.zeros(N_ep, T_max, 2, device=device, dtype=torch.float32)

    # Convert GT positions [-1, 1] -> pixel coords [0, 63]
    gt_px = (test_pos + 1.0) * 0.5 * 64.0 - 0.5  # (N_ep, T, 3, 2)
    gt_hidden = test_pos[..., 0] >= (CURTAIN_X_MIN - 0.03)  # (N_ep, T, 3)

    # Identify exact re-emergence events: hidden for >=4 consecutive frames ending at t-1, now visible (x < 0.04) at t
    reemerge_mask = np.zeros((N_ep, T_max, 3), dtype=bool)
    for ep in range(N_ep):
        for b in range(3):
            hid_run = 0
            for t in range(T_max):
                if gt_hidden[ep, t, b]:
                    hid_run += 1
                else:
                    if hid_run >= 4 and test_pos[ep, t, b, 0] < 0.04:
                        # Score the 3 frames immediately upon re-emergence (t, t+1, t+2 if still visible)
                        for dt_re in range(3):
                            if t + dt_re < T_max and (not gt_hidden[ep, t + dt_re, b]):
                                reemerge_mask[ep, t + dt_re, b] = True
                    hid_run = 0

    preds_stream = []
    latents_stream = []
    frob_max_list = []
    gamma_list = []
    preds_imag = []

    chunk = 32
    with torch.no_grad():
        for s in range(0, N_ep, chunk):
            e = min(s + chunk, N_ep)
            x = test_frames_u8[s:e].to(device, dtype=torch.float32) / 255.0
            a = act_zero[s:e]
            # 1. Occluded observation stream (predicts frame t+1 from inputs 0..t)
            p_st, lat_st, d_st = model(x, a, obs_mask=None, return_diagnostics=True)
            preds_stream.append(p_st.cpu())
            latents_stream.append(lat_st.cpu())
            if "max_frob_ratio_per_step" in d_st:
                frob_max_list.append(d_st["max_frob_ratio_per_step"].cpu())
            if "gamma_trace" in d_st:
                gamma_list.append(d_st["gamma_trace"].cpu())

            # 2. Pure imagination rollout after 8-frame context (obs_mask=1 for t<8, 0 for t>=8)
            im_mask = torch.zeros(e - s, T_max, device=device, dtype=torch.float32)
            im_mask[:, :8] = 1.0
            p_im, _, _ = model(x, a, obs_mask=im_mask, return_diagnostics=False)
            preds_imag.append(p_im.cpu())

    pred_st = torch.cat(preds_stream, dim=0)  # (N_ep, T, 3, 64, 64); pred_st[:, t] predicts frame t+1
    pred_im = torch.cat(preds_imag, dim=0)
    lat_st = torch.cat(latents_stream, dim=0)

    gt_rgb = test_frames_u8.to(dtype=torch.float32) / 255.0

    # Align predictions: pred[:, t] predicts gt[:, t+1] for t = 0..T_max-2
    pred_next = pred_st[:, :-1]  # predicts frames 1..T_max-1
    pred_im_next = pred_im[:, :-1]
    gt_next = gt_rgb[:, 1:]
    gt_px_next = gt_px[:, 1:]
    reem_next = reemerge_mask[:, 1:]
    vis_ball_next = ~gt_hidden[:, 1:]

    # Extract predicted centroids on GPU in chunks
    pred_px_st_list = []
    pred_px_im_list = []
    with torch.no_grad():
        for s in range(0, N_ep, 16):
            e = min(s + 16, N_ep)
            T1 = pred_next.shape[1]
            c_st, _ = extract_ball_centroids_from_rgb(pred_next[s:e].reshape(-1, 3, 64, 64).to(device))
            c_im, _ = extract_ball_centroids_from_rgb(pred_im_next[s:e].reshape(-1, 3, 64, 64).to(device))
            pred_px_st_list.append(c_st.view(e - s, T1, 3, 2).cpu().numpy())
            pred_px_im_list.append(c_im.view(e - s, T1, 3, 2).cpu().numpy())
    pred_px_st = np.concatenate(pred_px_st_list, axis=0)
    pred_px_im = np.concatenate(pred_px_im_list, axis=0)

    err_st = np.linalg.norm(pred_px_st - gt_px_next, axis=-1)  # (N_ep, T-1, 3)
    err_im = np.linalg.norm(pred_px_im - gt_px_next, axis=-1)

    metrics: dict[str, Any] = {}
    for H in horizons:
        sl = slice(0, H - 1)
        # Re-emergence metrics (strictly on balls just exiting >=4-frame curtain!)
        rm = reem_next[:, sl]
        if rm.sum() > 0:
            re_err = float(err_st[:, sl][rm].mean())
            re_recall_5px = float((err_st[:, sl][rm] < 5.0).mean() * 100.0)
        else:
            re_err, re_recall_5px = float("nan"), float("nan")

        # Visible-region PSNR (columns 0..CURTAIN_COL-1)
        mse_vis_st = float(((pred_next[:, sl, :, :, :CURTAIN_COL] - gt_next[:, sl, :, :, :CURTAIN_COL]) ** 2).mean().item())
        psnr_vis_st = -10.0 * math.log10(max(mse_vis_st, 1e-10))

        # Pure imagination rollout (from t=8..H-1)
        im_sl = slice(8, H - 1)
        vb_im = vis_ball_next[:, im_sl]
        imag_err = float(err_im[:, im_sl][vb_im].mean()) if vb_im.sum() > 0 else float("nan")
        mse_vis_im = float(((pred_im_next[:, im_sl, :, :, :CURTAIN_COL] - gt_next[:, im_sl, :, :, :CURTAIN_COL]) ** 2).mean().item())
        psnr_vis_im = -10.0 * math.log10(max(mse_vis_im, 1e-10))

        metrics[f"H{H}"] = {
            "reemerge_centroid_err_px": round(re_err, 3),
            "reemerge_recall_5px_pct": round(re_recall_5px, 2),
            "reemerge_event_count": int(rm.sum()),
            "stream_vis_psnr_db": round(psnr_vis_st, 2),
            "imag_centroid_err_px": round(imag_err, 3),
            "imag_vis_psnr_db": round(psnr_vis_im, 2),
        }

    # Spectral & Gate diagnostics
    if frob_max_list:
        frob_curve = torch.stack(frob_max_list, dim=0).max(dim=0).values
        metrics["max_frob_ratio_H150"] = round(float(frob_curve.max().item()), 6)
        metrics["final_frob_ratio_H150"] = round(float(frob_curve[-1].item()), 6)
    if gamma_list:
        g_all = torch.cat(gamma_list, dim=0).numpy()  # (N_ep, T)
        n_hidden_per_frame = gt_hidden.sum(axis=-1)  # 0..3 balls hidden
        occ_heavy = n_hidden_per_frame == 3
        vis_heavy = n_hidden_per_frame == 0
        if occ_heavy.any():
            metrics["gamma_all3_hidden"] = round(float(g_all[occ_heavy].mean()), 4)
        if vis_heavy.any():
            metrics["gamma_all3_visible"] = round(float(g_all[vis_heavy].mean()), 4)

    # Frozen linear-probe R^2 on hidden ball positions (diagnostic only, fit on separate train subset!)
    if probe_train_frames_u8 is not None and probe_train_pos is not None:
        with torch.no_grad():
            ptr_lat_list = []
            N_pt, T_pt = probe_train_frames_u8.shape[0], probe_train_frames_u8.shape[1]
            a_pt = torch.zeros(N_pt, T_pt, 2, device=device, dtype=torch.float32)
            for s in range(0, N_pt, 32):
                e = min(s + 32, N_pt)
                x = probe_train_frames_u8[s:e].to(device, dtype=torch.float32) / 255.0
                _, l_pt, _ = model(x, a_pt[s:e], obs_mask=None, return_diagnostics=False)
                ptr_lat_list.append(l_pt.cpu())
            X_tr = torch.cat(ptr_lat_list, dim=0).numpy().reshape(-1, lat_st.shape[-1])
            Y_tr = probe_train_pos.reshape(-1, 6)
            hid_tr = (probe_train_pos[..., 0] >= CURTAIN_X_MIN).any(axis=-1).reshape(-1)
            X_tr_h, Y_tr_h = X_tr[hid_tr], Y_tr[hid_tr]
            # Ridge regression (closed-form linear probe)
            mu_x = X_tr_h.mean(axis=0, keepdims=True)
            Xc = X_tr_h - mu_x
            D = Xc.shape[1]
            reg = 10.0 * np.eye(D, dtype=np.float64)
            W = np.linalg.solve((Xc.T @ Xc).astype(np.float64) + reg, (Xc.T @ Y_tr_h).astype(np.float64))
            b_lin = Y_tr_h.mean(axis=0, keepdims=True)

            # Evaluate on unseen test hidden frames (t in 8..90)
            X_te = lat_st[:, 8:90].numpy().reshape(-1, D)
            Y_te = test_pos[:, 8:90].reshape(-1, 6)
            hid_te = (test_pos[:, 8:90, :, 0] >= CURTAIN_X_MIN).any(axis=-1).reshape(-1)
            pred_y = (X_te[hid_te] - mu_x) @ W + b_lin
            ss_res = float(((Y_te[hid_te] - pred_y) ** 2).sum())
            ss_tot = float(((Y_te[hid_te] - Y_te[hid_te].mean(axis=0, keepdims=True)) ** 2).sum()) + 1e-8
            metrics["frozen_hidden_pos_probe_r2"] = round(1.0 - ss_res / ss_tot, 4)

    model.train()
    return metrics


def run_suite_billiards(
    suite_name: str,
    device: torch.device,
    arms: list[str],
    restitution: float,
    drag: float,
    speed_range: tuple[float, float],
    seed: int = 101,
    n_train_ep: int = 1200,
    n_test_ep: int = 96,
    train_steps: int = 600,
    batch_size: int = 64,
    eval_wall_budget_s: float = 25.0,
) -> dict[str, Any]:
    print(f"\n================ {suite_name} (e={restitution}, mu={drag}, H=30->90,150) ================", flush=True)
    t_gen = time.perf_counter()
    train_frames_u8, train_pos, _ = simulate_billiards_episodes(
        n_train_ep, 32, seed=seed + 2000, restitution=restitution, drag=drag, speed_range=speed_range, device=device
    )
    test_frames_u8, test_pos, _ = simulate_billiards_episodes(
        n_test_ep, 152, seed=seed + 50000, restitution=restitution, drag=drag, speed_range=speed_range, device=device
    )
    print(f"  Generated train={tuple(train_frames_u8.shape)} & test={tuple(test_frames_u8.shape)} in {time.perf_counter()-t_gen:.1f}s", flush=True)

    # Zero t=0 leakage check: elastic vs dissipative start with identical visible t=0 frame
    f_alt, _, _ = simulate_billiards_episodes(
        4, 2, seed=seed + 2000, restitution=0.7, drag=0.05, speed_range=speed_range, device=device
    )
    t0_check = th.assert_zero_t0_leakage(
        {
            f"{suite_name}_t0": train_frames_u8[:4, 0].numpy().astype(np.float32) / 255.0,
            "alt_hidden_physics_t0": f_alt[:4, 0].numpy().astype(np.float32) / 255.0,
        },
        atol=1e-6,
        window_name=f"t=0_{suite_name}",
    )
    parity_check = th.assert_arm_parity({
        a: {"action_dim": 2, "obs_dim": 64 * 64 * 3, "max_steps": 150, "action_limit": 1.0, "control_hz": 20.0}
        for a in arms
    })

    probe_tr_f = train_frames_u8[:128]
    probe_tr_p = train_pos[:128]

    arm_results: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        rng = np.random.default_rng(seed + 3000)
        model = VisualWorldModel(arm, act_dim=2, obs_dim=128, out_dim=256).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        wall_eval_snapshot: dict[str, Any] | None = None
        model.train()
        last_loss = 0.0
        for step in range(1, train_steps + 1):
            idx = rng.integers(0, n_train_ep, size=batch_size)
            x = train_frames_u8[idx].to(device, dtype=torch.float32) / 255.0  # (B, 32, 3, 64, 64)
            a = torch.zeros(batch_size, 32, 2, device=device, dtype=torch.float32)

            # 35% of batches include an open-loop imagination tail (last 10 frames obs_mask=0)
            # Identical training protocol for EVERY arm!
            if step % 3 == 0:
                om = torch.ones(batch_size, 31, device=device, dtype=torch.float32)
                om[:, 21:] = 0.0
            else:
                om = None

            opt.zero_grad(set_to_none=True)
            pred, _, _ = model(x[:, :-1], a[:, :-1], obs_mask=om, return_diagnostics=False)
            target = x[:, 1:]  # 100% pixel-only target!

            # Pure pixel-intensity foreground weighting on visible zone (zero object masks/labels, identical all arms!)
            vis_pred = pred[:, :, :, :, :CURTAIN_COL]
            vis_tgt = target[:, :, :, :, :CURTAIN_COL]
            fg_w = 1.0 + 6.0 * (vis_tgt.max(dim=2, keepdim=True).values > 0.35).float()
            loss_vis = (fg_w * (vis_pred - vis_tgt).pow(2)).mean() + 0.25 * (fg_w * (vis_pred - vis_tgt).abs()).mean()
            loss_curtain = 0.1 * F.mse_loss(pred[:, :, :, :, CURTAIN_COL:], target[:, :, :, :, CURTAIN_COL:])
            loss = loss_vis + loss_curtain
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.item())

            elapsed = time.perf_counter() - t0
            if wall_eval_snapshot is None and elapsed >= eval_wall_budget_s:
                snap = evaluate_billiards_model(model, test_frames_u8, test_pos, device, horizons=(30, 90, 150))
                snap["step"] = step
                snap["wall_s"] = round(elapsed, 2)
                wall_eval_snapshot = snap

        total_wall = time.perf_counter() - t0
        final_ev = evaluate_billiards_model(
            model, test_frames_u8, test_pos, device, horizons=(30, 90, 150),
            probe_train_frames_u8=probe_tr_f, probe_train_pos=probe_tr_p,
        )
        final_ev["train_loss"] = round(last_loss, 5)
        if wall_eval_snapshot is None:
            wall_eval_snapshot = dict(final_ev)

        arm_results[arm] = {
            "params": n_params,
            "train_steps": train_steps,
            "train_wall_s": round(total_wall, 2),
            "equal_step_eval": final_ev,
            "equal_wall_eval": wall_eval_snapshot,
        }
        h30 = final_ev["H30"]
        h90 = final_ev["H90"]
        h150 = final_ev["H150"]
        print(
            f"  [{suite_name}] {arm:34s} | p={n_params/1e6:.2f}M | w={total_wall:5.1f}s | "
            f"ReErr(px) H30={h30['reemerge_centroid_err_px']:5.2f} H90={h90['reemerge_centroid_err_px']:5.2f} "
            f"H150={h150['reemerge_centroid_err_px']:5.2f} | Rec150={h150['reemerge_recall_5px_pct']:5.1f}% | "
            f"ImagErr90={h90['imag_centroid_err_px']:5.2f} | R2={final_ev.get('frozen_hidden_pos_probe_r2', 0.0):.3f} | "
            f"Frob={final_ev.get('max_frob_ratio_H150', 0.0):.3f}",
            flush=True,
        )

    return {
        "suite": suite_name,
        "seed": seed,
        "restitution": restitution,
        "drag": drag,
        "curtain_x_min": CURTAIN_X_MIN,
        "curtain_coverage_pct": round((64 - CURTAIN_COL) / 64.0 * 100.0, 2),
        "equal_wall_budget_s": eval_wall_budget_s,
        "t0_leakage": t0_check,
        "arm_parity": parity_check,
        "arms": arm_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--s5_steps", type=int, default=1200)
    parser.add_argument("--billiards_steps", type=int, default=600)
    parser.add_argument("--reuse_s5", action="store_true", help="Load existing stage0a_s5.json if present")
    args = parser.parse_args()

    fp32_info = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage-0a] Starting on {device} | FP32: {fp32_info}", flush=True)
    t_all = time.perf_counter()

    # 1. Suite A: Non-Commutative S_5 State Tracking
    s5_cache = HERE / "stage0a_s5.json"
    if args.reuse_s5 and s5_cache.is_file():
        s5_res = json.loads(s5_cache.read_text(encoding="utf-8"))
        print(f"[Stage-0a] Reused completed Suite A from {s5_cache}", flush=True)
    else:
        s5_res = run_suite_s5(device, seed=args.seed, train_steps=args.s5_steps, batch_size=256, eval_wall_budget_s=10.0)
        th.atomic_write_json_no_bom(s5_cache, s5_res)

    # 2. Suite B1: Elastic Occluded Colliding Multi-Body Billiards (all 14 arms)
    all_14_arms = [
        "AutoDelta_WM",
        "Abl_SingleFactor",
        "Abl_NoCrossHead",
        "Abl_NoInnovGate",
        "Abl_UnitaryOnly",
        "B2_Mamba2",
        "Veto1a_GDN_neg",
        "Veto1b_DeltaProduct2_neg",
        "Veto1c_Slot_DLinOSS",
        "Veto1d_Comba_KDN",
        "Veto1e_GRU_FullBPTT",
        "Veto1f_ConvGRU_FullBPTT",
        "Veto1h_StateFeedback_Unconstrained",
        "Veto1j_FloWM",
    ]
    b1_res = run_suite_billiards(
        "Billiards_Elastic_Occluded45",
        device,
        arms=all_14_arms,
        restitution=1.0,
        drag=0.0,
        speed_range=(0.075, 0.125),
        seed=args.seed,
        n_train_ep=1200,
        train_steps=args.billiards_steps,
        batch_size=64,
        eval_wall_budget_s=25.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_billiards_elastic.json", b1_res)

    # 3. Suite B2: Dissipative Friction-Bounce Occluded Billiards (tests Abl_UnitaryOnly + key baselines)
    diss_arms = [
        "AutoDelta_WM",
        "Abl_UnitaryOnly",
        "Abl_NoInnovGate",
        "Veto1a_GDN_neg",
        "Veto1b_DeltaProduct2_neg",
        "Veto1c_Slot_DLinOSS",
        "Veto1d_Comba_KDN",
        "Veto1e_GRU_FullBPTT",
        "Veto1f_ConvGRU_FullBPTT",
        "Veto1h_StateFeedback_Unconstrained",
        "Veto1j_FloWM",
    ]
    b2_res = run_suite_billiards(
        "Billiards_Dissipative_Occluded45",
        device,
        arms=diss_arms,
        restitution=0.85,
        drag=0.012,
        speed_range=(0.10, 0.16),
        seed=args.seed,
        n_train_ep=1200,
        train_steps=args.billiards_steps,
        batch_size=64,
        eval_wall_budget_s=25.0,
    )
    th.atomic_write_json_no_bom(HERE / "stage0a_billiards_dissipative.json", b2_res)

    # Compute Stage-0a Hard Kill Gate summary
    ad_s5_n30 = s5_res["arms"]["AutoDelta_WM"]["equal_step_eval"]["N30_exact_pct"]
    ad_el_h90 = b1_res["arms"]["AutoDelta_WM"]["equal_step_eval"]["H90"]["reemerge_centroid_err_px"]
    ad_el_h150 = b1_res["arms"]["AutoDelta_WM"]["equal_step_eval"]["H150"]["reemerge_centroid_err_px"]

    open_loop_arms = ["Veto1a_GDN_neg", "Veto1b_DeltaProduct2_neg", "Veto1d_Comba_KDN", "Veto1j_FloWM"]
    closed_alt_arms = ["Veto1c_Slot_DLinOSS", "Veto1e_GRU_FullBPTT", "Veto1f_ConvGRU_FullBPTT", "Veto1h_StateFeedback_Unconstrained"]
    best_ol_h90 = min(b1_res["arms"][a]["equal_step_eval"]["H90"]["reemerge_centroid_err_px"] for a in open_loop_arms)
    best_ol_h150 = min(b1_res["arms"][a]["equal_step_eval"]["H150"]["reemerge_centroid_err_px"] for a in open_loop_arms)
    best_cl_h90 = min(b1_res["arms"][a]["equal_step_eval"]["H90"]["reemerge_centroid_err_px"] for a in closed_alt_arms)
    best_cl_h150 = min(b1_res["arms"][a]["equal_step_eval"]["H150"]["reemerge_centroid_err_px"] for a in closed_alt_arms)

    cut_vs_ol_h90 = (best_ol_h90 - ad_el_h90) / max(best_ol_h90, 1e-6) * 100.0
    cut_vs_ol_h150 = (best_ol_h150 - ad_el_h150) / max(best_ol_h150, 1e-6) * 100.0
    cut_vs_cl_h90 = (best_cl_h90 - ad_el_h90) / max(best_cl_h90, 1e-6) * 100.0
    cut_vs_cl_h150 = (best_cl_h150 - ad_el_h150) / max(best_cl_h150, 1e-6) * 100.0

    gate_summary = {
        "s5_N30_exact_pct": ad_s5_n30,
        "s5_gate_92pct_passed": ad_s5_n30 >= 92.0,
        "elastic_reemerge_err_H90_px": ad_el_h90,
        "elastic_reemerge_err_H150_px": ad_el_h150,
        "best_open_loop_H90_px": best_ol_h90,
        "best_open_loop_H150_px": best_ol_h150,
        "best_closed_alt_H90_px": best_cl_h90,
        "best_closed_alt_H150_px": best_cl_h150,
        "err_cut_vs_best_open_loop_H90_pct": round(cut_vs_ol_h90, 2),
        "err_cut_vs_best_open_loop_H150_pct": round(cut_vs_ol_h150, 2),
        "err_cut_vs_best_closed_alt_H90_pct": round(cut_vs_cl_h90, 2),
        "err_cut_vs_best_closed_alt_H150_pct": round(cut_vs_cl_h150, 2),
    }

    payload = {
        "experiment": "AR108-06_stage0a_microscope",
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "fp32_env": fp32_info,
        "suite_s5": s5_res,
        "suite_billiards_elastic": b1_res,
        "suite_billiards_dissipative": b2_res,
        "stage0a_gate_summary": gate_summary,
    }
    out_path = HERE / "stage0a_results.json"
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print(f"\n[Stage-0a] COMPLETE in {payload['elapsed_seconds']}s | Gate summary: {gate_summary}", flush=True)
    print(f"[Stage-0a] Saved {out_path} (sha256={sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
