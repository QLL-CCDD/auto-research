#!/usr/bin/env python3
"""Stage-0a-Lite (<= 1.0 GPUh) for AR103-07 (TB-Shoot) — Absorbing 100% of Review #62 P0/P1 Patches.

Implements the exact two-step slim funnel mandated by External Review #62:
  Step A (P0-1 G27 Calibrated Manifold Audit + Gaussian Null Control):
    Evaluate held-out local-linear reconstruction R^2_local(r), net gain R^2_local(r) - R^2_global(r),
    and same-covariance Gaussian null R^2_null(r) across 5 frozen world-model regimes:
      1. P1_KS_AE (D=256 FNO-AE, 1D Chaotic KS N=128, d_a=16, H=50, H*d_a=800)
      2. P1_KS_AE_Dbot24 (P0-3 Counter-Ablation: Low-Dim AE Bottleneck D_bot=24)
      3. C1_Acrobot_Fourier_AE (D=192 Fourier/RBF-obs AE, Underactuated Acrobot d_a=1, H=50)
      4. C1_Acrobot_Fourier_JEPA (D=192 SIGReg-JEPA, Underactuated Acrobot d_a=1, H=50)
      5. C1_Acrobot_FrozenVis_WM (D=256 DINO-WM-style frozen visual encoder + learned f_theta, H=50)

  Step B (P0-2 + P0-3 + P1-2 Equal-Wall-Clock 16-Episode Open-Loop Showdown):
    All 11 arms run on IDENTICAL frozen WMs, IDENTICAL initializations, STRICTLY EQUAL GPU wall-clock
    (strict FP32, TF32=False), evaluated ONLY on ground-truth physical simulators:
      1. TB-Shoot-v2 (Ours: PCA-64 TD-kNN + refresh_every=4 + exact l1 merit + beta_H>=0.15*beta_0 + parallel scan)
      2. GlobalPCA-r (Veto-1D @ r = r_cv)
      3. GlobalPCA-2r (Veto-1D @ 2r)
      4. Adapt-ALM-MS (P0-3 Killer #1: Adaptive-rho_t + per-step lambda_t + Adam ALM-MS)
      5. 1VJP-Proj-ALM (P0-3 Killer #2: 0-SVD 1-NN soft pullback ALM-MS every 5 iters)
      6. LoMAP-ALM (Veto-1F: Local-SVD projection ALM-MS every 5 iters)
      7. TBPTT8-SS (P0-3 Killer #3: Jacob-Clipped / Truncated-BPTT K=8 Single-Shooting Adam)
      8. Spline-MPPI (P0-3 Killer #4: Time-Spline Warm-Start GPU-Batched MPPI)
      9. GRASP (ICML 2026 stop_gradient(s_t))
     10. Dream-MPC (Full-horizon Single-Shooting Adam)
     11. FullAmb-SQP (Veto-1G Full-Ambient Parallel SQP)
     + Gamma_vel ablation in {0.0, 0.25, 0.5} and TB-Shoot vs Global-PCA wall-clock overhead ratio audit!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from simulators import AcrobotVisualSim, KuramotoSivashinskySim
from stage0a_planners import (
    PCA64ManifoldIndex,
    TBShootV2Config,
    adaptive_alm_ms_plan,
    g27_heldout_r2_audit,
    spline_mppi_plan,
    tb_shoot_v2_plan,
    tbptt_clipped_ss_plan,
)
from tb_shoot import TBShootConfig, dream_mpc_ss_plan, grasp_plan
from world_models import (
    FNO1DDecoder,
    FNO1DEncoder,
    LatentDynamics,
    LatentWorldModel,
    build_replay_memory,
    train_world_model,
)


def set_strict_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# =============================================================================
# Fourier/RBF Sensor Observation for C1 Acrobot (Review #62 P1-2) & Frozen Visual Encoder (DINO-WM style)
# =============================================================================

def acrobot_fourier_obs(states: torch.Tensor) -> torch.Tensor:
    """High-curvature multi-harmonic Fourier + RBF sensor observation of Acrobot state (..., 4) -> (..., 64).

    Pure nonlinear physical sensors (zero synthetic W @ x):
      - 6 spatial harmonics of theta1, theta2, theta1+theta2 (36 dims)
      - 28 Gaussian RBF velocity/tip-position sensors
    """
    th1, th2, d1, d2 = states[..., 0], states[..., 1], states[..., 2], states[..., 3]
    feats = []
    for k in range(1, 7):
        feats.extend([
            torch.sin(k * th1), torch.cos(k * th1),
            torch.sin(k * th2), torch.cos(k * th2),
            torch.sin(k * (th1 + th2)), torch.cos(k * (th1 + th2)),
        ])
    # Smooth RBF grid over angular velocities [-6, 6]
    centers = torch.linspace(-6.0, 6.0, 12, device=states.device, dtype=states.dtype)
    rbf1 = torch.exp(-0.5 * ((d1.unsqueeze(-1) - centers) / 1.5) ** 2)
    rbf2 = torch.exp(-0.5 * ((d2.unsqueeze(-1) - centers) / 1.5) ** 2)
    # End-effector & elbow Cartesian coordinates (4 dims)
    x1, y1 = torch.sin(th1), -torch.cos(th1)
    x2, y2 = x1 + torch.sin(th1 + th2), y1 - torch.cos(th1 + th2)
    feats.extend([x1, y1, x2, y2])
    return torch.cat([torch.stack(feats, dim=-1), rbf1, rbf2], dim=-1)  # (..., 64)


class FourierMLPEncoder(nn.Module):
    def __init__(self, in_dim: int = 64, latent_dim: int = 192, use_ln: bool = False):
        super().__init__()
        layers = [
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        ]
        if use_ln:
            layers.append(nn.LayerNorm(latent_dim, elementwise_affine=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourierMLPDecoder(nn.Module):
    def __init__(self, latent_dim: int = 192, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class FrozenVisualPatchEncoder(nn.Module):
    """DINO-WM-style FROZEN multi-scale visual encoder mapping (B, 2, 32, 32) -> (B, 256) LayerNorm features.

    Crucially, encoder weights are FROZEN (never co-trained to collapse the task into a flat 4D bottleneck),
    preserving the genuine high-D curved visual manifold exactly as in DINO-WM (ICML 2025, arXiv:2411.04983).
    """

    def __init__(self, latent_dim: int = 256, seed: int = 2026):
        super().__init__()
        torch.manual_seed(seed)
        # Fixed multi-scale Gabor/patch spatial-frequency filterbank + smooth nonlinear pooling
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=5, stride=2, padding=2),   # 16x16
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),  # 8x8
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 2x2 -> 256!
        )
        self.ln = nn.LayerNorm(latent_dim, elementwise_affine=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.conv(x).flatten(1))


def train_dynamics_only_frozen_encoder(
    wm: LatentWorldModel,
    obs_traj: torch.Tensor,
    act_traj: torch.Tensor,
    n_steps: int = 1800,
    batch_size: int = 64,
    rollout_k: int = 8,
    lr: float = 1e-3,
    seed: int = 0,
) -> Dict[str, float]:
    """Train ONLY dynamics f_theta on pre-encoded frozen visual embeddings (exact DINO-WM training)."""
    torch.manual_seed(seed)
    device = obs_traj.device
    N_traj, T1 = obs_traj.shape[0], obs_traj.shape[1]
    T = T1 - 1

    wm.encoder.eval()
    with torch.no_grad():
        flat = obs_traj.reshape(-1, *obs_traj.shape[2:])
        zs = [wm.encode(flat[i : i + 512]) for i in range(0, flat.shape[0], 512)]
        z_traj = torch.cat(zs, dim=0).reshape(N_traj, T1, -1)

    opt = torch.optim.AdamW(wm.dynamics.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)
    wm.dynamics.train()
    last_loss = 0.0
    for _ in range(n_steps):
        tr_idx = torch.randint(0, N_traj, (batch_size,), device=device)
        t0 = torch.randint(0, T - rollout_k, (batch_size,), device=device)
        t_off = torch.arange(rollout_k + 1, device=device)[None, :] + t0[:, None]
        z_seq = z_traj[tr_idx[:, None].expand_as(t_off), t_off]
        a_seq = act_traj[tr_idx[:, None].expand(batch_size, rollout_k), t_off[:, :-1]]
        z_p = z_seq[:, 0]
        loss = torch.zeros((), device=device)
        for k in range(rollout_k):
            z_p = wm.step(z_p, a_seq[:, k])
            loss = loss + F.mse_loss(z_p, z_seq[:, k + 1])
        loss = loss / rollout_k
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.dynamics.parameters(), 2.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    return {"dyn_loss": last_loss}


# =============================================================================
# Helper: Run Full G27 Audit + Rollout Accuracy for Any Frozen WM
# =============================================================================

@torch.no_grad()
def evaluate_wm_g27(
    name: str,
    wm: LatentWorldModel,
    obs_tr: torch.Tensor,
    obs_ev: torch.Tensor,
    act_ev: torch.Tensor,
    gamma_vel: float = 0.25,
    m: int = 32,
) -> Tuple[Dict, PCA64ManifoldIndex]:
    N_tr, T1 = obs_tr.shape[0], obs_tr.shape[1]
    T = T1 - 1
    z_cur, z_next = build_replay_memory(wm, obs_tr, max_pairs=N_tr * T)
    idx = PCA64ManifoldIndex(z_cur, z_next, n_traj=N_tr, traj_len=T, gamma_vel=gamma_vel, pca_index_dim=64)

    N_e, Te1 = obs_ev.shape[0], obs_ev.shape[1]
    flat_ev = obs_ev.reshape(-1, *obs_ev.shape[2:])
    z_ev = torch.cat([wm.encode(flat_ev[i : i + 512]) for i in range(0, flat_ev.shape[0], 512)], dim=0).reshape(N_e, Te1, -1)

    z_q = z_ev[:, :-1].reshape(-1, wm.latent_dim)
    z_qn = z_ev[:, 1:].reshape(-1, wm.latent_dim)
    a_q = act_ev.reshape(-1, wm.action_dim)
    step = max(z_q.shape[0] // 256, 1)
    q_sel = torch.arange(0, z_q.shape[0], step, device=z_q.device)[:256]

    zq = z_q[q_sel]
    dz_t = z_qn[q_sel] - zq
    dz_p = wm.step(zq, a_q[q_sel]) - zq

    g27 = g27_heldout_r2_audit(name, idx, zq, dz_p, dz_t, m=m)

    # 1-step & 10-step rollout accuracy
    z_roll = wm.rollout(z_ev[:16, 0], act_ev[:16, :20])
    z_var = float(z_cur.var(dim=0).mean().item())
    g27["z_std_mean"] = float(z_cur.std(dim=0).mean().item())
    g27["wm_rel_mse_1step"] = float(((z_roll[:, 1] - z_ev[:16, 1]) ** 2).mean().item()) / max(z_var, 1e-8)
    g27["wm_rel_mse_10step"] = float(((z_roll[:, 10] - z_ev[:16, 10]) ** 2).mean().item()) / max(z_var, 1e-8)

    bm = g27["best_metrics"]
    print(
        f"  [G27 {name:26s}] r*={g27['cv_selected_r']:2d} | R2_loc={bm['r2_local_vs_glob']:.3f} "
        f"(self={bm['r2_local_self']:.3f}), R2_glob={bm['r2_global']:.3f}, GAIN={bm['net_gain_local_minus_global']:+.3f} | "
        f"NULL_self={bm['r2_null_local_self']:.3f} (null_gain={bm['null_gain_local_minus_global']:+.3f}) | "
        f"PASS={g27['passes_g27_gate']} (any_r={g27['any_passing_ranks']}) | "
        f"relMSE(1/10)={g27['wm_rel_mse_1step']:.4f}/{g27['wm_rel_mse_10step']:.4f}",
        flush=True,
    )
    return g27, idx


# =============================================================================
# Helper: Run 11-Arm Equal-Wall-Clock Open-Loop Showdown (16 Held-Out Pairs!)
# =============================================================================

def run_11arm_openloop_showdown(
    suite_name: str,
    wm: LatentWorldModel,
    idx: PCA64ManifoldIndex,
    r_cv: int,
    z_starts: torch.Tensor,      # (N_ep, D)
    z_goals: torch.Tensor,       # (N_ep, D)
    u_inits: torch.Tensor,       # (N_ep, H, da)
    eval_true_fn,                # (ep_i, actions) -> dict(true_cost, success, true_lat_cost, extra)
    budget_s: float = 0.50,
    n_episodes: int = 16,
    beta_0: float = 1.5,
) -> Dict:
    device = z_starts.device
    D = z_starts.shape[-1]
    r_use = max(4, min(r_cv, 20))
    r_2 = min(2 * r_use, D)
    U_g_r = idx.global_evecs[:, :r_use]
    U_g_2r = idx.global_evecs[:, :r_2]

    cfg_v2 = TBShootV2Config(
        m=32,
        gamma_vel=idx.gamma_vel,
        r_fixed=r_use,
        r_max=max(r_use, 20),
        chart_refresh_every=4,
        beta_0=beta_0,
        beta_floor_frac=0.15,
        tau_mult=0.5,
        n_outer=80,
        use_parallel_scan=True,
    )
    cfg_old = TBShootConfig(w_stage=cfg_v2.w_stage, w_term=cfg_v2.w_term, w_act=cfg_v2.w_act, w_u_reg=cfg_v2.w_u_reg)

    # Warmup GPU kernels once
    _ = tb_shoot_v2_plan(wm.step, z_starts[0], z_goals[0], u_inits[0], idx, TBShootV2Config(r_fixed=r_use, n_outer=1))
    torch.cuda.synchronize()

    arms = [
        ("TB-Shoot-v2", lambda z0, zg, ui, ep: tb_shoot_v2_plan(wm.step, z0, zg, ui, idx, cfg_v2, wall_clock_budget_s=budget_s)),
        (f"GlobalPCA-r({r_use})", lambda z0, zg, ui, ep: tb_shoot_v2_plan(wm.step, z0, zg, ui, idx, cfg_v2, wall_clock_budget_s=budget_s, global_basis=U_g_r)),
        (f"GlobalPCA-2r({r_2})", lambda z0, zg, ui, ep: tb_shoot_v2_plan(wm.step, z0, zg, ui, idx, cfg_v2, wall_clock_budget_s=budget_s, global_basis=U_g_2r)),
        ("Adapt-ALM-MS", lambda z0, zg, ui, ep: adaptive_alm_ms_plan(wm.step, z0, zg, ui, cfg_v2, budget_s, manifold_index=None, proj_mode="none")),
        ("1VJP-Proj-ALM", lambda z0, zg, ui, ep: adaptive_alm_ms_plan(wm.step, z0, zg, ui, cfg_v2, budget_s, manifold_index=idx, proj_mode="1nn", proj_every=5, proj_alpha=0.4)),
        ("LoMAP-ALM", lambda z0, zg, ui, ep: adaptive_alm_ms_plan(wm.step, z0, zg, ui, cfg_v2, budget_s, manifold_index=idx, proj_mode="lomap", proj_every=5, proj_alpha=0.4)),
        ("TBPTT8-SS", lambda z0, zg, ui, ep: tbptt_clipped_ss_plan(wm.step, z0, zg, ui, cfg_v2, budget_s, trunc_k=8)),
        ("Spline-MPPI", lambda z0, zg, ui, ep: spline_mppi_plan(wm.step, z0, zg, ui, cfg_v2, budget_s, n_samples=512, n_knots=10, seed=ep)),
        ("GRASP", lambda z0, zg, ui, ep: grasp_plan(wm.step, z0, zg, ui, cfg_old, n_iters=10000, wall_clock_budget_s=budget_s)),
        ("Dream-MPC", lambda z0, zg, ui, ep: dream_mpc_ss_plan(wm.step, z0, zg, ui, cfg_old, n_iters=10000, wall_clock_budget_s=budget_s)),
        ("FullAmb-SQP", lambda z0, zg, ui, ep: tb_shoot_v2_plan(wm.step, z0, zg, ui, idx, cfg_v2, wall_clock_budget_s=budget_s, full_ambient=True)),
    ]

    # Also evaluate Zero-Control baseline
    zero_costs, zero_succ = [], []
    for ep in range(n_episodes):
        ev0 = eval_true_fn(ep, torch.zeros_like(u_inits[ep]))
        zero_costs.append(ev0["true_cost"])
        zero_succ.append(ev0.get("success", 0.0))

    summary: Dict = {
        "suite": suite_name,
        "n_episodes": n_episodes,
        "budget_s": budget_s,
        "r_use": r_use,
        "zero_ctrl_true_cost": sum(zero_costs) / n_episodes,
        "zero_ctrl_success": sum(zero_succ) / n_episodes,
        "arms": {},
    }
    print(f"\n--- [{suite_name}] 11-Arm Equal-Wall-Clock ({budget_s:.2f}s/ep, n={n_episodes}, r={r_use}, zero_ctrl={summary['zero_ctrl_true_cost']:.4f}) ---", flush=True)

    for arm_name, fn in arms:
        t_costs, succs, gaps, walls, iters_list, defects, drifts, armijos = [], [], [], [], [], [], [], []
        for ep in range(n_episodes):
            torch.cuda.synchronize()
            out = fn(z_starts[ep], z_goals[ep], u_inits[ep], ep)
            torch.cuda.synchronize()
            ev = eval_true_fn(ep, out["actions"])
            t_costs.append(ev["true_cost"])
            succs.append(ev.get("success", 0.0))
            tlc = ev["true_lat_cost"]
            gaps.append(abs(tlc - out["imagined_cost"]) / max(abs(tlc), 1e-8))
            walls.append(out["wall_s"])
            iters_list.append(out.get("outer_iters", out.get("iters", 0)))
            if "full_ambient_defect" in out:
                defects.append(out["full_ambient_defect"])
                drifts.append(out["virtual_ol_drift"])
                armijos.append(out["armijo_monotone_rate"])

        mean_tc = sum(t_costs) / n_episodes
        std_tc = (sum((x - mean_tc) ** 2 for x in t_costs) / max(n_episodes - 1, 1)) ** 0.5
        entry = {
            "true_cost_mean": mean_tc,
            "true_cost_std": std_tc,
            "success_rate": sum(succs) / n_episodes,
            "imag_vs_true_gap_mean": sum(gaps) / n_episodes,
            "wall_s_mean": sum(walls) / n_episodes,
            "iters_mean": sum(iters_list) / n_episodes,
            "ms_per_iter": (sum(walls) / max(sum(iters_list), 1)) * 1000.0,
        }
        if defects:
            entry["full_ambient_defect_mean"] = sum(defects) / len(defects)
            entry["virtual_ol_drift_mean"] = sum(drifts) / len(drifts)
            entry["armijo_monotone_rate"] = sum(armijos) / len(armijos)
        summary["arms"][arm_name] = entry
        extra_str = f", def={entry['full_ambient_defect_mean']:.3f}, drift={entry['virtual_ol_drift_mean']:.3f}" if defects else ""
        print(
            f"  {arm_name:18s} | cost={mean_tc:7.4f}±{std_tc:5.3f} | SR={entry['success_rate']*100:5.1f}% | "
            f"gap={entry['imag_vs_true_gap_mean']:5.3f} | it={entry['iters_mean']:5.1f} ({entry['ms_per_iter']:5.2f}ms/it){extra_str}",
            flush=True,
        )

    # Compute exact relative advantage of TB-Shoot-v2 vs strongest competing arm!
    tb_cost = summary["arms"]["TB-Shoot-v2"]["true_cost_mean"]
    comp_arms = {k: v["true_cost_mean"] for k, v in summary["arms"].items() if k != "TB-Shoot-v2"}
    best_comp_name = min(comp_arms, key=comp_arms.get)
    best_comp_cost = comp_arms[best_comp_name]
    rel_gain_pct = (best_comp_cost - tb_cost) / max(abs(best_comp_cost), 1e-8) * 100.0

    tb_ms = summary["arms"]["TB-Shoot-v2"]["ms_per_iter"]
    gpca_ms = summary["arms"][f"GlobalPCA-r({r_use})"]["ms_per_iter"]
    summary["vs_strongest_competitor"] = {
        "strongest_competitor": best_comp_name,
        "strongest_competitor_cost": best_comp_cost,
        "tb_shoot_cost": tb_cost,
        "cost_reduction_pct": rel_gain_pct,
        "passes_25pct_gate": bool(rel_gain_pct >= 25.0),
        "tb_vs_gpca_iter_overhead_ratio": tb_ms / max(gpca_ms, 1e-6),
    }
    print(
        f"  ==> VERDICT [{suite_name}]: TB-Shoot={tb_cost:.4f} vs BestComp({best_comp_name})={best_comp_cost:.4f} "
        f"-> Delta={rel_gain_pct:+.1f}% (pass_25%={rel_gain_pct>=25.0}) | iter_overhead_vs_GPCA={tb_ms/max(gpca_ms,1e-6):.2f}x",
        flush=True,
    )
    return summary


def main() -> None:
    t_all = time.perf_counter()
    set_strict_fp32()
    device = torch.device("cuda")
    out_dir = Path("/root/qll/ar-exp/AR103-07/results")
    ckpt_dir = Path("/root/qll/ar-exp/AR103-07/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== AR103-07 Stage-0a-Lite (Review #62 Patched) on {torch.cuda.get_device_name(0)} ===", flush=True)
    report: Dict = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
        "g27_audits": {},
        "showdowns": {},
        "ablations": {},
    }

    # =========================================================================
    # SUITE 1: P1 1D Chaotic KS (N=128, d_a=16, H=50, H*d_a=800)
    #   + P0-3 Counter-Ablation: Low-Dim AE Bottleneck D_bot=24
    # =========================================================================
    print("\n[STEP 1] Loading P1_KS_AE (D=256) & training Low-Dim Bottleneck P1_KS_AE_Dbot24 (D=24)...", flush=True)
    ks_sim = KuramotoSivashinskySim(N=128, d_a=16, device=device)
    ks_tr = ks_sim.collect_dataset(n_traj=320, traj_len=60, seed=42)
    ks_ev = ks_sim.collect_dataset(n_traj=32, traj_len=60, seed=10042)

    wm_ks = LatentWorldModel(
        FNO1DEncoder(128, 256, 48), LatentDynamics(256, 16, 512, 3), FNO1DDecoder(128, 256, 48), mode="ae"
    ).to(device)
    wm_ks.load_state_dict(torch.load(ckpt_dir / "P1_KS_AE_step0b.pt", map_location=device))
    wm_ks.eval()
    for p in wm_ks.parameters():
        p.requires_grad_(False)

    g27_ks, idx_ks = evaluate_wm_g27("P1_KS_AE_D256", wm_ks, ks_tr["obs"], ks_ev["obs"], ks_ev["actions"], gamma_vel=0.25)
    report["g27_audits"]["P1_KS_AE_D256"] = g27_ks

    # P0-3 Low-Dim Bottleneck Counter-Ablation (D_bot=24)
    wm_ks_24 = LatentWorldModel(
        FNO1DEncoder(128, 24, 48), LatentDynamics(24, 16, 256, 3), FNO1DDecoder(128, 24, 48), mode="ae"
    ).to(device)
    train_world_model(wm_ks_24, ks_tr["obs"], ks_tr["actions"], n_steps=1200, batch_size=64, rollout_k=8, lr=1e-3, seed=0)
    torch.save(wm_ks_24.state_dict(), ckpt_dir / "P1_KS_AE_Dbot24.pt")
    g27_ks24, idx_ks24 = evaluate_wm_g27("P1_KS_AE_Dbot24", wm_ks_24, ks_tr["obs"], ks_ev["obs"], ks_ev["actions"], gamma_vel=0.25)
    report["g27_audits"]["P1_KS_AE_Dbot24"] = g27_ks24

    # =========================================================================
    # SUITE 2: C1 Underactuated Acrobot (d_a=1, H=50)
    #   (a) Fourier-obs AE (D=192)
    #   (b) Fourier-obs SIGReg-JEPA (D=192)
    #   (c) DINO-WM-style Frozen Visual Encoder WM (D=256)
    # =========================================================================
    print("\n[STEP 2] Training C1 Acrobot WMs (Fourier-AE, Fourier-SIGReg-JEPA, FrozenVis DINO-WM-style)...", flush=True)
    acro = AcrobotVisualSim(d_a=1, img_size=32, device=device)
    ac_tr = acro.collect_dataset(n_traj=480, traj_len=60, seed=43)
    ac_ev = acro.collect_dataset(n_traj=32, traj_len=60, seed=10043)

    f_obs_tr = acrobot_fourier_obs(ac_tr["states"])
    f_obs_ev = acrobot_fourier_obs(ac_ev["states"])

    # (a) C1 Fourier-AE (D=192, LayerNorm curved manifold)
    wm_ac_fae = LatentWorldModel(
        FourierMLPEncoder(64, 192, use_ln=True), LatentDynamics(192, 1, 384, 3), FourierMLPDecoder(192, 64), mode="ae"
    ).to(device)
    train_world_model(wm_ac_fae, f_obs_tr, ac_tr["actions"], n_steps=1600, batch_size=64, rollout_k=8, lr=1e-3, seed=0)
    torch.save(wm_ac_fae.state_dict(), ckpt_dir / "C1_Acrobot_Fourier_AE.pt")
    g27_ac_fae, idx_ac_fae = evaluate_wm_g27("C1_Acrobot_Fourier_AE", wm_ac_fae, f_obs_tr, f_obs_ev, ac_ev["actions"], gamma_vel=0.25)
    report["g27_audits"]["C1_Acrobot_Fourier_AE"] = g27_ac_fae

    # (b) C1 Fourier-SIGReg-JEPA (D=192)
    wm_ac_jepa = LatentWorldModel(
        FourierMLPEncoder(64, 192, use_ln=False), LatentDynamics(192, 1, 384, 3), None, mode="jepa"
    ).to(device)
    train_world_model(wm_ac_jepa, f_obs_tr, ac_tr["actions"], n_steps=1600, batch_size=64, rollout_k=8, lr=1e-3, sigreg_weight=0.5, seed=0)
    torch.save(wm_ac_jepa.state_dict(), ckpt_dir / "C1_Acrobot_Fourier_JEPA.pt")
    g27_ac_jepa, idx_ac_jepa = evaluate_wm_g27("C1_Acrobot_Fourier_JEPA", wm_ac_jepa, f_obs_tr, f_obs_ev, ac_ev["actions"], gamma_vel=0.25)
    report["g27_audits"]["C1_Acrobot_Fourier_JEPA"] = g27_ac_jepa

    # (c) C1 DINO-WM-style Frozen Visual Encoder WM (D=256)
    wm_ac_fvis = LatentWorldModel(
        FrozenVisualPatchEncoder(256, seed=2026), LatentDynamics(256, 1, 512, 3), None, mode="ae"
    ).to(device)
    train_dynamics_only_frozen_encoder(wm_ac_fvis, ac_tr["obs"], ac_tr["actions"], n_steps=1800, batch_size=64, rollout_k=8, lr=1e-3, seed=0)
    torch.save(wm_ac_fvis.state_dict(), ckpt_dir / "C1_Acrobot_FrozenVis_WM.pt")
    g27_ac_fvis, idx_ac_fvis = evaluate_wm_g27("C1_Acrobot_FrozenVis_WM", wm_ac_fvis, ac_tr["obs"], ac_ev["obs"], ac_ev["actions"], gamma_vel=0.25)
    report["g27_audits"]["C1_Acrobot_FrozenVis_WM"] = g27_ac_fvis

    # =========================================================================
    # STEP 3: 11-Arm Equal-Wall-Clock 16-Episode Open-Loop Showdowns
    # =========================================================================
    print("\n[STEP 3] Running 11-Arm Equal-Wall-Clock 16-Episode Open-Loop Showdowns...", flush=True)

    # --- Showdown 1: P1_KS_AE_D256 (Target Wave Tracking, 16 held-out pairs, H=50, d_a=16) ---
    N_ep = 16
    H_ks = 50
    u_starts_ks = ks_sim.sample_attractor_states(N_ep, seed=2001, burn_in=180)
    # 16 diverse reachable wave targets (shifted 2-mode profiles)
    phases = torch.linspace(0.0, 2.0 * math.pi, N_ep + 1, device=device)[:-1].unsqueeze(-1)
    u_goals_ks = 1.2 * torch.sin(2.0 * (2.0 * math.pi / ks_sim.L) * ks_sim.x[None, :] + phases)
    with torch.no_grad():
        z_s_ks = wm_ks.encode(u_starts_ks)
        z_g_ks = wm_ks.encode(u_goals_ks)
    u_inits_ks = torch.zeros((N_ep, H_ks, 16), device=device)

    def eval_ks(wm_use, ep_i: int, acts: torch.Tensor) -> Dict:
        with torch.no_grad():
            tr = ks_sim.rollout(u_starts_ks[ep_i : ep_i + 1], acts.unsqueeze(0)).squeeze(0)
            sm = ((tr[1:] - u_goals_ks[ep_i : ep_i + 1]) ** 2).mean(dim=-1)
            t_cost = float((sm.mean() + 2.0 * sm[-1]).item())
            z_tr = wm_use.encode(tr)
            zg = wm_use.encode(u_goals_ks[ep_i : ep_i + 1]).squeeze(0)
            w_s = torch.full((H_ks + 1,), 0.25, device=device); w_s[0] = 0.0; w_s[-1] = 10.0
            tlc = float((0.5 * (w_s * ((z_tr - zg) ** 2).sum(-1)).sum() + 0.5 * 1e-2 * (acts ** 2).sum()).item())
            return {"true_cost": t_cost, "success": float(sm[-1].item() < 0.8), "true_lat_cost": tlc}

    r_ks = max(8, g27_ks["cv_selected_r"])
    report["showdowns"]["P1_KS_AE_D256"] = run_11arm_openloop_showdown(
        "P1_KS_AE_D256", wm_ks, idx_ks, r_ks, z_s_ks, z_g_ks, u_inits_ks,
        lambda ep, a: eval_ks(wm_ks, ep, a), budget_s=0.45, n_episodes=N_ep, beta_0=1.0,
    )

    # P0-3 Counter-Ablation: Full-Ambient SQP on Low-Dim Bottleneck P1_KS_AE_Dbot24 (D=24)!
    with torch.no_grad():
        z_s_ks24 = wm_ks_24.encode(u_starts_ks)
        z_g_ks24 = wm_ks_24.encode(u_goals_ks)
    cfg_24 = TBShootV2Config(r_fixed=24, n_outer=80, use_parallel_scan=True)
    c24_list = []
    for ep in range(N_ep):
        out24 = tb_shoot_v2_plan(wm_ks_24.step, z_s_ks24[ep], z_g_ks24[ep], u_inits_ks[ep], idx_ks24, cfg_24, wall_clock_budget_s=0.45, full_ambient=True)
        c24_list.append(eval_ks(wm_ks_24, ep, out24["actions"])["true_cost"])
    report["ablations"]["P1_KS_AE_Dbot24_FullAmbSQP_cost"] = sum(c24_list) / N_ep
    print(f"  [P0-3 Counter-Ablation] Low-Dim Bottleneck D_bot=24 FullAmb-SQP true_cost = {sum(c24_list)/N_ep:.4f}", flush=True)

    # --- Showdown 2 & 3: C1 Acrobot Swing-Up (16 held-out starts, H=50, d_a=1) ---
    H_ac = 50
    g_ac = torch.Generator(device=device).manual_seed(2002)
    s_starts_ac = torch.cat([
        torch.randn((N_ep, 2), generator=g_ac, device=device) * 0.35,
        torch.randn((N_ep, 2), generator=g_ac, device=device) * 0.40,
    ], dim=-1)
    s_goal_ac = torch.tensor([math.pi, 0.0, 0.0, 0.0], device=device)
    t_seq = torch.linspace(0.0, 2.0 * math.pi, H_ac, device=device).unsqueeze(-1)
    u_inits_ac = torch.stack([0.25 * torch.sin(2.0 * t_seq + ep * 0.7) for ep in range(N_ep)], dim=0)

    def make_eval_acro(wm_use, obs_fn):
        with torch.no_grad():
            zg = wm_use.encode(obs_fn(s_goal_ac.unsqueeze(0))).squeeze(0)
        def _ev(ep_i: int, acts: torch.Tensor) -> Dict:
            with torch.no_grad():
                tr = acro.rollout(s_starts_ac[ep_i : ep_i + 1], acts.unsqueeze(0)).squeeze(0)
                pc = acro.physical_cost(tr[1:], s_goal_ac.unsqueeze(0))
                t_cost = float((pc.mean() + 2.0 * pc[-1]).item())
                max_h = float(acro.tip_height(tr[1:]).max().item())
                z_tr = wm_use.encode(obs_fn(tr))
                w_s = torch.full((H_ac + 1,), 0.25, device=device); w_s[0] = 0.0; w_s[-1] = 10.0
                tlc = float((0.5 * (w_s * ((z_tr - zg) ** 2).sum(-1)).sum() + 0.5 * 1e-2 * (acts ** 2).sum()).item())
                return {"true_cost": t_cost, "success": float(max_h >= 1.2), "true_lat_cost": tlc}
        return _ev, zg

    # Showdown 2: C1_Acrobot_Fourier_AE
    ev_fae, zg_fae = make_eval_acro(wm_ac_fae, acrobot_fourier_obs)
    with torch.no_grad():
        zs_fae = wm_ac_fae.encode(acrobot_fourier_obs(s_starts_ac))
    report["showdowns"]["C1_Acrobot_Fourier_AE"] = run_11arm_openloop_showdown(
        "C1_Acrobot_Fourier_AE", wm_ac_fae, idx_ac_fae, g27_ac_fae["cv_selected_r"],
        zs_fae, zg_fae.unsqueeze(0).expand(N_ep, -1), u_inits_ac,
        ev_fae, budget_s=0.40, n_episodes=N_ep, beta_0=1.5,
    )

    # Showdown 3: C1_Acrobot_FrozenVis_WM (DINO-WM-style frozen visual features D=256!)
    ev_fvis, zg_fvis = make_eval_acro(wm_ac_fvis, acro.render_obs)
    with torch.no_grad():
        zs_fvis = wm_ac_fvis.encode(acro.render_obs(s_starts_ac))
    report["showdowns"]["C1_Acrobot_FrozenVis_WM"] = run_11arm_openloop_showdown(
        "C1_Acrobot_FrozenVis_WM", wm_ac_fvis, idx_ac_fvis, g27_ac_fvis["cv_selected_r"],
        zs_fvis, zg_fvis.unsqueeze(0).expand(N_ep, -1), u_inits_ac,
        ev_fvis, budget_s=0.40, n_episodes=N_ep, beta_0=1.5,
    )

    # Showdown 4: C1_Acrobot_Fourier_JEPA (SIGReg-JEPA)
    ev_jepa, zg_jepa = make_eval_acro(wm_ac_jepa, acrobot_fourier_obs)
    with torch.no_grad():
        zs_jepa = wm_ac_jepa.encode(acrobot_fourier_obs(s_starts_ac))
    report["showdowns"]["C1_Acrobot_Fourier_JEPA"] = run_11arm_openloop_showdown(
        "C1_Acrobot_Fourier_JEPA", wm_ac_jepa, idx_ac_jepa, g27_ac_jepa["cv_selected_r"],
        zs_jepa, zg_jepa.unsqueeze(0).expand(N_ep, -1), u_inits_ac,
        ev_jepa, budget_s=0.40, n_episodes=N_ep, beta_0=1.5,
    )

    # P0-3 gamma_vel ablation in {0.0, 0.25, 0.5} on C1_Acrobot_FrozenVis_WM (8 episodes)
    gv_ablation = {}
    N_tr_ac, T_ac = ac_tr["obs"].shape[0], ac_tr["obs"].shape[1] - 1
    zc_fv, zn_fv = build_replay_memory(wm_ac_fvis, ac_tr["obs"], max_pairs=N_tr_ac * T_ac)
    for gv in [0.0, 0.25, 0.5]:
        idx_gv = PCA64ManifoldIndex(zc_fv, zn_fv, n_traj=N_tr_ac, traj_len=T_ac, gamma_vel=gv, pca_index_dim=64)
        cfg_gv = TBShootV2Config(m=32, gamma_vel=gv, r_fixed=max(4, min(g27_ac_fvis["cv_selected_r"], 16)), chart_refresh_every=4, beta_0=1.5, beta_floor_frac=0.15, n_outer=80)
        cs = []
        for ep in range(8):
            out = tb_shoot_v2_plan(wm_ac_fvis.step, zs_fvis[ep], zg_fvis, u_inits_ac[ep], idx_gv, cfg_gv, wall_clock_budget_s=0.40)
            cs.append(ev_fvis(ep, out["actions"])["true_cost"])
        gv_ablation[str(gv)] = sum(cs) / 8
    report["ablations"]["gamma_vel_C1_FrozenVis"] = gv_ablation
    print(f"  [P0-3 gamma_vel ablation on C1_FrozenVis] {gv_ablation}", flush=True)

    report["total_wall_s"] = time.perf_counter() - t_all
    report["total_gpuh"] = report["total_wall_s"] / 3600.0

    out_path = out_dir / "stage0a_lite_results.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\nSaved Stage-0a-Lite report to {out_path} ({report['total_wall_s']:.1f}s = {report['total_gpuh']:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
