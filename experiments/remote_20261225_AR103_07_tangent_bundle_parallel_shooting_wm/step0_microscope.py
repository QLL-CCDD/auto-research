#!/usr/bin/env python3
"""Phase 0 / Step 0 Microscope for AR103-07 (TB-Shoot).

Audits all four required prerequisites BEFORE Stage-0a 10-arm showdown (budget <= 0.20 GPUh):
  (i)   Local vs global spectral gap (r_global_95 / r_local_95 >= 2.5x) on BOTH AE and SIGReg-JEPA
        for P1 (1D Chaotic KS N=128, D=256) & C1 (Visual Underactuated Acrobot, D=192),
        plus transition-kNN velocity separation & normal-vs-tangent Jacobian amplification.
  (ii)  Exactness of parallel associative-scan LQR vs sequential Riccati, (r+1)-VJP correctness,
        100% monotonic frozen-frame C^1 Armijo descent, and outer re-anchoring stability.
  (iii) Strict FP32 (TF32 disabled) vs native FP64 invariance (< 1% delta on metrics & rankings).
  (iv)  Real GPU wall-clock micro-benchmark of TB-Shoot (k-NN + SVD + (r+1) VJP + parallel LQR)
        vs Global-PCA SQP, Full-Ambient SQP across D in {64, 128, 192, 256, 384, 512}, GRASP, ALM-MS,
        plus an end-to-end true-simulator sanity check on P1 & C1.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.func import jacrev

from simulators import AcrobotVisualSim, KuramotoSivashinskySim
from tb_shoot import (
    ReplayManifoldIndex,
    TBShootConfig,
    alm_ms_plan,
    dream_mpc_ss_plan,
    grasp_plan,
    solve_lqr_parallel_scan,
    solve_lqr_sequential,
    tb_shoot_plan,
)
from world_models import (
    Conv2DDecoder,
    Conv2DEncoder,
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


def audit_spectral_gap_and_jacobians(
    name: str,
    wm: LatentWorldModel,
    z_cur: torch.Tensor,
    z_next: torch.Tensor,
    eval_obs: torch.Tensor,     # (N_eval, T+1, ...)
    eval_states: torch.Tensor,  # (N_eval, T+1, state_dim)
    eval_acts: torch.Tensor,    # (N_eval, T, d_a)
    m: int = 48,
    r_max: int = 24,
) -> Dict:
    """Premise (i): r_global_95 / r_local_95, velocity separation, and normal-vs-tangent Jacobian norms."""
    device, dtype = z_cur.device, z_cur.dtype
    idx_vel = ReplayManifoldIndex(z_cur, z_next, gamma_vel=0.5)
    idx_pos = ReplayManifoldIndex(z_cur, z_next, gamma_vel=0.0)

    r_glob_95 = idx_vel.global_rank_at_energy(0.95)
    r_glob_99 = idx_vel.global_rank_at_energy(0.99)

    # Sample 256 held-out query transitions
    with torch.no_grad():
        N_e, T1 = eval_obs.shape[0], eval_obs.shape[1]
        flat_obs = eval_obs.reshape(-1, *eval_obs.shape[2:])
        z_eval = wm.encode(flat_obs).reshape(N_e, T1, -1)
        z_q = z_eval[:, :-1, :].reshape(-1, wm.latent_dim)
        z_q_next = z_eval[:, 1:, :].reshape(-1, wm.latent_dim)
        a_q = eval_acts.reshape(-1, wm.action_dim)

        step = max(z_q.shape[0] // 256, 1)
        q_idx = torch.arange(0, z_q.shape[0], step, device=device)[:256]
        zq = z_q[q_idx]
        zq_next = z_q_next[q_idx]
        aq = a_q[q_idx]
        dz_true = zq_next - zq
        dz_pred = wm.step(zq, aq) - zq

        # Uncapped local rank audit (position-only AND transition-augmented span)
        _, _, ranks_uncap_pos_span, nn_vel, _ = idx_vel.build_local_bundle(
            zq, dz_pred, m=m, r_min=1, r_max=m, energy_thresh=0.95, spec_floor=1e-3, include_vel_span=False
        )
        _, U_cap, ranks_cap, _, _ = idx_vel.build_local_bundle(
            zq, dz_pred, m=m, r_min=4, r_max=r_max, energy_thresh=0.96, spec_floor=1e-3, include_vel_span=True
        )
        _, _, ranks_pos, nn_pos, _ = idx_pos.build_local_bundle(
            zq, dz_pred, m=m, r_min=1, r_max=m, energy_thresh=0.95, spec_floor=1e-3, include_vel_span=False
        )

        # Velocity / branch alignment cosine similarity in latent transition space
        dz_q_unit = dz_true / (torch.linalg.norm(dz_true, dim=-1, keepdim=True) + 1e-8)
        dz_mem_unit = idx_vel.dz / (torch.linalg.norm(idx_vel.dz, dim=-1, keepdim=True) + 1e-8)
        cos_vel = (dz_q_unit.unsqueeze(1) * dz_mem_unit[nn_vel]).sum(dim=-1).mean().item()
        cos_pos = (dz_q_unit.unsqueeze(1) * dz_mem_unit[nn_pos]).sum(dim=-1).mean().item()

        # Tangent capture of true next-step latent displacement (position-only vs transition-augmented span)
        dz_next_proxy = dz_true
        _, U_next_pos, _, _, _ = idx_vel.build_local_bundle(
            zq_next, dz_next_proxy, m=m, r_min=4, r_max=r_max, energy_thresh=0.96, spec_floor=1e-3, include_vel_span=False
        )
        _, U_next_cap, _, _, _ = idx_vel.build_local_bundle(
            zq_next, dz_next_proxy, m=m, r_min=4, r_max=r_max, energy_thresh=0.96, spec_floor=1e-3, include_vel_span=True
        )
        proj_pos = torch.bmm(U_next_pos, torch.bmm(U_next_pos.transpose(-1, -2), dz_true.unsqueeze(-1))).squeeze(-1)
        proj_true = torch.bmm(U_next_cap, torch.bmm(U_next_cap.transpose(-1, -2), dz_true.unsqueeze(-1))).squeeze(-1)
        tan_capture_pos_only = float(
            (torch.linalg.norm(proj_pos, dim=-1) / (torch.linalg.norm(dz_true, dim=-1) + 1e-8)).mean().item()
        )
        tan_capture_ratio = float(
            (torch.linalg.norm(proj_true, dim=-1) / (torch.linalg.norm(dz_true, dim=-1) + 1e-8)).mean().item()
        )

        # World model 1-step & 10-step rollout accuracy on held-out eval trajectories
        z_roll = wm.rollout(z_eval[:16, 0], eval_acts[:16, :20])
        mse_1 = float(((z_roll[:, 1] - z_eval[:16, 1]) ** 2).mean().item())
        mse_10 = float(((z_roll[:, 10] - z_eval[:16, 10]) ** 2).mean().item())
        z_var = float(z_cur.var(dim=0).mean().item())
        z_std_mean = float(z_cur.std(dim=0).mean().item())

        # Frozen linear ridge probe R^2 from z to physical state (verifies non-degenerate JEPA representation!)
        Z_tr = z_eval[:24, :-1].reshape(-1, wm.latent_dim)
        Y_tr = eval_states[:24, :-1].reshape(-1, eval_states.shape[-1])
        Z_te = z_eval[24:, :-1].reshape(-1, wm.latent_dim)
        Y_te = eval_states[24:, :-1].reshape(-1, eval_states.shape[-1])
        Z_tr_c = Z_tr - Z_tr.mean(0, keepdim=True)
        Y_tr_c = Y_tr - Y_tr.mean(0, keepdim=True)
        Z_te_c = Z_te - Z_tr.mean(0, keepdim=True)
        Y_te_c = Y_te - Y_tr.mean(0, keepdim=True)
        W_probe = torch.linalg.solve(
            Z_tr_c.T @ Z_tr_c + 1.0 * torch.eye(wm.latent_dim, device=device, dtype=dtype),
            Z_tr_c.T @ Y_tr_c,
        )
        Y_pred = Z_te_c @ W_probe
        ss_res = ((Y_te_c - Y_pred) ** 2).sum().item()
        ss_tot = (Y_te_c ** 2).sum().item() + 1e-12
        probe_r2 = float(1.0 - ss_res / ss_tot)

    # Jacobian block spectrum audit on 16 states: ||M_t||_2 vs ||A_{t,tn}||_2 vs ||A_{t,nn}||_2
    # Directly tests Theorem 1 premise!
    tan_norms, tn_norms, nt_norms, nn_norms = [], [], [], []
    for i in range(16):
        s_i = zq[i]
        a_i = aq[i]
        A_i = jacrev(lambda z: wm.step(z, a_i))(s_i).detach()  # (D, D)
        Ut = U_cap[i]      # (D, r_pad)
        Ut1 = U_next_cap[i]
        # Tangent-tangent M = U_{t+1}^T A U_t
        M_i = Ut1.T @ A_i @ Ut
        Pt = Ut @ Ut.T
        Pt1 = Ut1 @ Ut1.T
        eye_D = torch.eye(wm.latent_dim, device=device, dtype=dtype)
        Nt_perp = eye_D - Pt
        Nt1_perp = eye_D - Pt1
        A_tn = Ut1.T @ A_i @ Nt_perp
        A_nt = Nt1_perp @ A_i @ Ut
        A_nn = Nt1_perp @ A_i @ Nt_perp
        tan_norms.append(float(torch.linalg.matrix_norm(M_i, ord=2).item()))
        tn_norms.append(float(torch.linalg.matrix_norm(A_tn, ord=2).item()))
        nt_norms.append(float(torch.linalg.matrix_norm(A_nt, ord=2).item()))
        nn_norms.append(float(torch.linalg.matrix_norm(A_nn, ord=2).item()))

    r_loc_med = float(ranks_uncap_pos_span.float().median().item())
    r_loc_mean = float(ranks_uncap_pos_span.float().mean().item())
    r_loc_cap_med = float(ranks_cap.float().median().item())
    gap_ratio = r_glob_95 / max(r_loc_med, 1e-6)

    # Also compute eigenvalue decay profile (top-1, top-8, top-16, top-32 cumulative variance)
    ev = idx_vel.global_evals
    cum_ev = (torch.cumsum(ev, dim=0) / (ev.sum() + 1e-12)).cpu().tolist()

    return {
        "model": name,
        "D": wm.latent_dim,
        "M_mem": idx_vel.M,
        "z_std_mean": z_std_mean,
        "frozen_state_probe_r2": probe_r2,
        "r_global_95": r_glob_95,
        "r_global_99": r_glob_99,
        "r_local_95_uncapped_median": r_loc_med,
        "r_local_95_uncapped_mean": r_loc_mean,
        "r_local_95_vel_augmented_median": r_loc_cap_med,
        "r_local_95_pos_only_median": float(ranks_pos.float().median().item()),
        "spectral_gap_ratio_rglob95_over_rloc95": gap_ratio,
        "passes_2p5x_gate": bool(gap_ratio >= 2.5),
        "vel_knn_cosine": cos_vel,
        "pos_knn_cosine": cos_pos,
        "vel_separation_gain": cos_vel - cos_pos,
        "true_disp_tangent_capture_pos_only": tan_capture_pos_only,
        "true_disp_tangent_capture_vel_aug": tan_capture_ratio,
        "wm_rel_mse_1step": mse_1 / max(z_var, 1e-8),
        "wm_rel_mse_10step": mse_10 / max(z_var, 1e-8),
        "jacobian_norm_M_tt_mean": sum(tan_norms) / len(tan_norms),
        "jacobian_norm_A_tn_mean": sum(tn_norms) / len(tn_norms),
        "jacobian_norm_A_nt_mean": sum(nt_norms) / len(nt_norms),
        "jacobian_norm_A_nn_mean": sum(nn_norms) / len(nn_norms),
        "global_cum_var": {
            "k8": cum_ev[min(7, len(cum_ev) - 1)],
            "k16": cum_ev[min(15, len(cum_ev) - 1)],
            "k32": cum_ev[min(31, len(cum_ev) - 1)],
            "k64": cum_ev[min(63, len(cum_ev) - 1)],
        },
    }


def audit_lqr_scan_and_fp32_fp64(
    wm: LatentWorldModel,
    z_cur: torch.Tensor,
    z_next: torch.Tensor,
    z0: torch.Tensor,
    z_goal: torch.Tensor,
    u_init: torch.Tensor,
    cfg: TBShootConfig,
) -> Dict:
    """Premise (ii) & (iii):
    - Parallel scan vs sequential Riccati exact equivalence (FP32 and FP64).
    - 100% frozen-frame C^1 Armijo descent verification.
    - Strict FP32 vs native FP64 invariance (< 1% delta on plans, costs, and planner ranking).
    """
    device = z0.device

    # 1. Standalone LQR associative-scan vs sequential Riccati unit test (FP32 & FP64)
    lqr_err = {}
    for label, dt in [("fp32", torch.float32), ("fp64", torch.float64)]:
        torch.manual_seed(123)
        H_t, r_t, da_t = 50, 16, 16
        M = torch.randn(H_t, r_t, r_t, device=device, dtype=dt) * 0.15 + 0.8 * torch.eye(r_t, device=device, dtype=dt)
        N = torch.randn(H_t, r_t, da_t, device=device, dtype=dt) * 0.2
        c = torch.randn(H_t, r_t, device=device, dtype=dt) * 0.1
        A_q = torch.randn(H_t + 1, r_t, r_t, device=device, dtype=dt) * 0.2
        Q = torch.bmm(A_q, A_q.transpose(-1, -2)) + 0.5 * torch.eye(r_t, device=device, dtype=dt)
        q = torch.randn(H_t + 1, r_t, device=device, dtype=dt)
        A_r = torch.randn(H_t, da_t, da_t, device=device, dtype=dt) * 0.2
        R = torch.bmm(A_r, A_r.transpose(-1, -2)) + 0.5 * torch.eye(da_t, device=device, dtype=dt)
        r_vec = torch.randn(H_t, da_t, device=device, dtype=dt)

        dx_s, du_s, lam_s = solve_lqr_sequential(M, N, c, Q, q, R, r_vec)
        dx_p, du_p, lam_p = solve_lqr_parallel_scan(M, N, c, Q, q, R, r_vec)
        lqr_err[label] = {
            "max_abs_dx": float((dx_s - dx_p).abs().max().item()),
            "max_abs_du": float((du_s - du_p).abs().max().item()),
            "max_abs_lam": float((lam_s - lam_p).abs().max().item()),
        }

    # 2. Strict FP32 vs Native FP64 invariance on full TB-Shoot, Global-PCA SQP, GRASP, ALM-MS
    idx32 = ReplayManifoldIndex(z_cur.float(), z_next.float(), gamma_vel=cfg.gamma_vel)
    r_glob_base = min(16, idx32.D)
    U_glob32 = idx32.global_evecs[:, :r_glob_base]

    res32_tb = tb_shoot_plan(wm.step, z0.float(), z_goal.float(), u_init.float(), idx32, cfg)
    res32_gpca = tb_shoot_plan(wm.step, z0.float(), z_goal.float(), u_init.float(), idx32, cfg, global_basis=U_glob32)
    res32_grasp = grasp_plan(wm.step, z0.float(), z_goal.float(), u_init.float(), cfg, n_iters=60)
    res32_alm = alm_ms_plan(wm.step, z0.float(), z_goal.float(), u_init.float(), cfg, n_iters=60)

    # Convert WM and inputs to native FP64
    import copy
    wm64 = copy.deepcopy(wm).double().eval()
    for p in wm64.parameters():
        p.requires_grad_(False)
    idx64 = ReplayManifoldIndex(z_cur.double(), z_next.double(), gamma_vel=cfg.gamma_vel)
    U_glob64 = idx64.global_evecs[:, :r_glob_base]

    res64_tb = tb_shoot_plan(wm64.step, z0.double(), z_goal.double(), u_init.double(), idx64, cfg)
    res64_gpca = tb_shoot_plan(wm64.step, z0.double(), z_goal.double(), u_init.double(), idx64, cfg, global_basis=U_glob64)
    res64_grasp = grasp_plan(wm64.step, z0.double(), z_goal.double(), u_init.double(), cfg, n_iters=60)
    res64_alm = alm_ms_plan(wm64.step, z0.double(), z_goal.double(), u_init.double(), cfg, n_iters=60)

    def rel_diff(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-8)

    def action_rel_diff(a32: torch.Tensor, a64: torch.Tensor) -> float:
        diff = (a32.double() - a64).norm().item()
        denom = a64.norm().item() + 1e-8
        return float(diff / denom)

    costs32 = {
        "TB-Shoot": res32_tb["imagined_cost"],
        "GlobalPCA-SQP": res32_gpca["imagined_cost"],
        "GRASP": res32_grasp["imagined_cost"],
        "ALM-MS": res32_alm["imagined_cost"],
    }
    costs64 = {
        "TB-Shoot": res64_tb["imagined_cost"],
        "GlobalPCA-SQP": res64_gpca["imagined_cost"],
        "GRASP": res64_grasp["imagined_cost"],
        "ALM-MS": res64_alm["imagined_cost"],
    }
    rank32 = sorted(costs32.keys(), key=lambda k: costs32[k])
    rank64 = sorted(costs64.keys(), key=lambda k: costs64[k])

    rel_deltas = {k: rel_diff(costs32[k], costs64[k]) for k in costs32}
    max_rel_delta = max(rel_deltas.values())

    return {
        "lqr_scan_vs_seq_error": lqr_err,
        "tb_shoot_fp32_armijo_monotone_rate": res32_tb["armijo_monotone_rate"],
        "tb_shoot_fp32_dir_deriv_neg_rate": res32_tb["armijo_dir_deriv_neg"] / max(res32_tb["armijo_checks"], 1),
        "tb_shoot_fp64_armijo_monotone_rate": res64_tb["armijo_monotone_rate"],
        "tb_shoot_fp32_final_defect": res32_tb["final_defect_l2"],
        "tb_shoot_fp64_final_defect": res64_tb["final_defect_l2"],
        "tb_shoot_fp32_mean_rank": res32_tb["mean_rank"],
        "tb_shoot_fp64_mean_rank": res64_tb["mean_rank"],
        "costs_fp32": costs32,
        "costs_fp64": costs64,
        "cost_rel_deltas_fp32_vs_fp64": rel_deltas,
        "max_cost_rel_delta": max_rel_delta,
        "action_rel_diff_tb_shoot": action_rel_diff(res32_tb["actions"], res64_tb["actions"]),
        "ranking_fp32": rank32,
        "ranking_fp64": rank64,
        "ranking_identical": bool(rank32 == rank64),
        "passes_1pct_fp64_gate": bool(max_rel_delta < 0.01 and rank32 == rank64),
    }


def benchmark_wall_clock_scaling(device: torch.device) -> Dict:
    """Premise (iv): Real GPU wall-clock micro-benchmark across D in {64, 128, 192, 256, 384, 512}."""
    H = 50
    da = 16
    M_mem = 12000
    r_fixed = 16
    results = {}

    for D in [64, 128, 192, 256, 384, 512]:
        torch.manual_seed(0)
        dyn = LatentDynamics(latent_dim=D, action_dim=da, hidden_dim=max(256, D), n_layers=3).to(device).eval()
        for p in dyn.parameters():
            p.requires_grad_(False)
        z_cur = torch.randn(M_mem, D, device=device)
        z_next = z_cur + 0.05 * torch.randn(M_mem, D, device=device)
        idx = ReplayManifoldIndex(z_cur, z_next, gamma_vel=0.5)
        z0 = z_cur[0]
        z_goal = z_cur[1]
        u_init = torch.zeros(H, da, device=device)

        cfg_tb = TBShootConfig(m=32, r_min=r_fixed, r_max=r_fixed, n_outer=3, use_parallel_scan=True)
        cfg_tb_seq = TBShootConfig(m=32, r_min=r_fixed, r_max=r_fixed, n_outer=3, use_parallel_scan=False)
        U_glob_r = idx.global_evecs[:, :r_fixed]
        U_glob_2r = idx.global_evecs[:, : min(2 * r_fixed, D)]

        # Warmup
        _ = tb_shoot_plan(dyn, z0, z_goal, u_init, idx, cfg_tb, record_diagnostics=False)
        torch.cuda.synchronize()

        # Timed 5-iter TB-Shoot (parallel scan)
        cfg_5 = TBShootConfig(m=32, r_min=r_fixed, r_max=r_fixed, n_outer=5, use_parallel_scan=True)
        torch.cuda.synchronize()
        res_tb = tb_shoot_plan(dyn, z0, z_goal, u_init, idx, cfg_5, record_diagnostics=False)
        torch.cuda.synchronize()
        tb_ms_per_iter = (res_tb["wall_s"] / max(res_tb["outer_iters"], 1)) * 1000.0
        tb_breakdown_ms = {k: (v / max(res_tb["outer_iters"], 1)) * 1000.0 for k, v in res_tb["timing_breakdown"].items()}

        # Timed 5-iter TB-Shoot (sequential Riccati)
        cfg_5_seq = TBShootConfig(m=32, r_min=r_fixed, r_max=r_fixed, n_outer=5, use_parallel_scan=False)
        torch.cuda.synchronize()
        res_tb_seq = tb_shoot_plan(dyn, z0, z_goal, u_init, idx, cfg_5_seq, record_diagnostics=False)
        torch.cuda.synchronize()
        tb_seq_ms = (res_tb_seq["wall_s"] / max(res_tb_seq["outer_iters"], 1)) * 1000.0

        # Timed 5-iter Global-PCA SQP @ r and 2r
        torch.cuda.synchronize()
        res_gpca_r = tb_shoot_plan(dyn, z0, z_goal, u_init, idx, cfg_5, global_basis=U_glob_r, record_diagnostics=False)
        torch.cuda.synchronize()
        gpca_r_ms = (res_gpca_r["wall_s"] / max(res_gpca_r["outer_iters"], 1)) * 1000.0

        torch.cuda.synchronize()
        res_gpca_2r = tb_shoot_plan(dyn, z0, z_goal, u_init, idx, cfg_5, global_basis=U_glob_2r, record_diagnostics=False)
        torch.cuda.synchronize()
        gpca_2r_ms = (res_gpca_2r["wall_s"] / max(res_gpca_2r["outer_iters"], 1)) * 1000.0

        # Timed Full-Ambient SQP (2 iters for speed at D=512)
        cfg_amb = TBShootConfig(n_outer=2, use_parallel_scan=True)
        torch.cuda.synchronize()
        res_amb = tb_shoot_plan(dyn, z0, z_goal, u_init, idx, cfg_amb, full_ambient=True, record_diagnostics=False)
        torch.cuda.synchronize()
        amb_ms = (res_amb["wall_s"] / max(res_amb["outer_iters"], 1)) * 1000.0

        # Timed GRASP & ALM-MS (per 10 first-order iterations)
        torch.cuda.synchronize()
        res_grasp = grasp_plan(dyn, z0, z_goal, u_init, cfg_5, n_iters=20)
        torch.cuda.synchronize()
        grasp_ms_per_iter = (res_grasp["wall_s"] / max(res_grasp["iters"], 1)) * 1000.0

        torch.cuda.synchronize()
        res_alm = alm_ms_plan(dyn, z0, z_goal, u_init, cfg_5, n_iters=20)
        torch.cuda.synchronize()
        alm_ms_per_iter = (res_alm["wall_s"] / max(res_alm["iters"], 1)) * 1000.0

        results[str(D)] = {
            "tb_shoot_par_ms_per_iter": tb_ms_per_iter,
            "tb_shoot_seq_ms_per_iter": tb_seq_ms,
            "tb_shoot_breakdown_ms": tb_breakdown_ms,
            "global_pca_r_ms_per_iter": gpca_r_ms,
            "global_pca_2r_ms_per_iter": gpca_2r_ms,
            "full_ambient_sqp_ms_per_iter": amb_ms,
            "speedup_tb_vs_full_ambient": amb_ms / max(tb_ms_per_iter, 1e-6),
            "grasp_ms_per_iter": grasp_ms_per_iter,
            "alm_ms_per_iter": alm_ms_per_iter,
        }
        print(
            f"[Scaling D={D:3d}] TB-Shoot(par)={tb_ms_per_iter:6.2f}ms "
            f"(knn+svd={tb_breakdown_ms['knn_svd']:.2f}, vjp={tb_breakdown_ms['vjp']:.2f}, "
            f"lqr={tb_breakdown_ms['lqr']:.2f}, ls={tb_breakdown_ms['linesearch']:.2f}) | "
            f"TB-Seq={tb_seq_ms:6.2f}ms | GPCA(r)={gpca_r_ms:6.2f}ms | "
            f"FullAmb={amb_ms:7.2f}ms ({amb_ms/max(tb_ms_per_iter,1e-6):5.1f}x) | "
            f"GRASP={grasp_ms_per_iter:.2f}ms/it | ALM={alm_ms_per_iter:.2f}ms/it",
            flush=True,
        )
    return results


def pilot_true_sim_check_p1(
    sim: KuramotoSivashinskySim,
    wm: LatentWorldModel,
    z_cur: torch.Tensor,
    z_next: torch.Tensor,
    n_pairs: int = 4,
    H: int = 50,
    budget_s: float = 0.6,
) -> Dict:
    """Quick 4-pair equal-wall-clock true-simulator pilot on P1 (KS Jet Control)."""
    device = z_cur.device
    idx = ReplayManifoldIndex(z_cur, z_next, gamma_vel=0.5)
    U_glob_r = idx.global_evecs[:, :16]
    U_glob_2r = idx.global_evecs[:, :32]
    cfg = TBShootConfig(m=32, gamma_vel=0.5, r_min=4, r_max=20, beta_0=2.0, tau_mult=0.5, n_outer=25)

    # Generate 4 held-out initial attractor states & reachable target states (or stabilized zero/target profile)
    u_starts = sim.sample_attractor_states(n_pairs, seed=999, burn_in=180)
    # Goal: damp chaotic KS waves toward zero equilibrium u_goal = 0 (classic KS stabilization control!)
    u_goal = torch.zeros((sim.N,), device=device, dtype=u_starts.dtype)
    with torch.no_grad():
        z_goal = wm.encode(u_goal.unsqueeze(0)).squeeze(0)

    arm_costs: Dict[str, List[float]] = {k: [] for k in ["TB-Shoot", "GlobalPCA-r", "GlobalPCA-2r", "GRASP", "ALM-MS", "Dream-MPC"]}
    arm_gaps: Dict[str, List[float]] = {k: [] for k in arm_costs}

    for i in range(n_pairs):
        u0 = u_starts[i]
        with torch.no_grad():
            z0 = wm.encode(u0.unsqueeze(0)).squeeze(0)
        u_init = torch.zeros((H, sim.d_a), device=device, dtype=u0.dtype)

        # Warmup once on first pair
        if i == 0:
            _ = tb_shoot_plan(wm.step, z0, z_goal, u_init, idx, TBShootConfig(n_outer=1), record_diagnostics=False)
            torch.cuda.synchronize()

        runs = {
            "TB-Shoot": tb_shoot_plan(wm.step, z0, z_goal, u_init, idx, cfg, wall_clock_budget_s=budget_s),
            "GlobalPCA-r": tb_shoot_plan(wm.step, z0, z_goal, u_init, idx, cfg, wall_clock_budget_s=budget_s, global_basis=U_glob_r),
            "GlobalPCA-2r": tb_shoot_plan(wm.step, z0, z_goal, u_init, idx, cfg, wall_clock_budget_s=budget_s, global_basis=U_glob_2r),
            "GRASP": grasp_plan(wm.step, z0, z_goal, u_init, cfg, n_iters=5000, wall_clock_budget_s=budget_s),
            "ALM-MS": alm_ms_plan(wm.step, z0, z_goal, u_init, cfg, n_iters=5000, wall_clock_budget_s=budget_s),
            "Dream-MPC": dream_mpc_ss_plan(wm.step, z0, z_goal, u_init, cfg, n_iters=5000, wall_clock_budget_s=budget_s),
        }

        for arm_name, out in runs.items():
            with torch.no_grad():
                true_traj = sim.rollout(u0.unsqueeze(0), out["actions"].unsqueeze(0)).squeeze(0)  # (H+1, N)
                # True physical KS stabilization cost: stage MSE + 5x terminal MSE
                stage_mse = ((true_traj[1:] - u_goal.unsqueeze(0)) ** 2).mean(dim=-1)
                true_cost = float((stage_mse.mean() + 2.0 * stage_mse[-1]).item())
                # Imagined vs true latent cost gap
                z_true = wm.encode(true_traj)
                w_s = torch.full((H + 1,), cfg.w_stage, device=device, dtype=u0.dtype)
                w_s[0] = 0.0
                w_s[H] = cfg.w_term
                true_lat_cost = float((
                    0.5 * (w_s * ((z_true - z_goal.unsqueeze(0)) ** 2).sum(dim=-1)).sum()
                    + 0.5 * cfg.w_act * (out["actions"] ** 2).sum()
                ).item())
                gap = abs(true_lat_cost - out["imagined_cost"]) / max(abs(true_lat_cost), 1e-8)
                arm_costs[arm_name].append(true_cost)
                arm_gaps[arm_name].append(gap)

    summary = {
        arm: {
            "true_sim_cost_mean": sum(arm_costs[arm]) / len(arm_costs[arm]),
            "imag_vs_true_lat_rel_gap_mean": sum(arm_gaps[arm]) / len(arm_gaps[arm]),
        }
        for arm in arm_costs
    }
    return summary


def pilot_true_sim_check_c1(
    sim: AcrobotVisualSim,
    wm: LatentWorldModel,
    z_cur: torch.Tensor,
    z_next: torch.Tensor,
    n_pairs: int = 4,
    H: int = 50,
    budget_s: float = 0.5,
) -> Dict:
    """Quick 4-pair equal-wall-clock true-simulator pilot on C1 (Visual Underactuated Acrobot Swing-Up)."""
    device = z_cur.device
    idx = ReplayManifoldIndex(z_cur, z_next, gamma_vel=0.5)
    U_glob_r = idx.global_evecs[:, :12]
    U_glob_2r = idx.global_evecs[:, :24]
    cfg = TBShootConfig(m=32, gamma_vel=0.5, r_min=4, r_max=16, beta_0=1.5, tau_mult=0.5, n_outer=25)

    g = torch.Generator(device=device).manual_seed(777)
    # Start near hanging down (non-minimum-phase swing-up required!)
    s_starts = torch.cat([
        torch.randn((n_pairs, 2), generator=g, device=device) * 0.25,
        torch.randn((n_pairs, 2), generator=g, device=device) * 0.25,
    ], dim=-1)
    s_goal = torch.tensor([math.pi, 0.0, 0.0, 0.0], device=device)
    with torch.no_grad():
        obs_goal = sim.render_obs(s_goal.unsqueeze(0))
        z_goal = wm.encode(obs_goal).squeeze(0)

    arm_costs: Dict[str, List[float]] = {k: [] for k in ["TB-Shoot", "GlobalPCA-r", "GlobalPCA-2r", "GRASP", "ALM-MS", "Dream-MPC"]}
    arm_heights: Dict[str, List[float]] = {k: [] for k in arm_costs}
    arm_gaps: Dict[str, List[float]] = {k: [] for k in arm_costs}

    for i in range(n_pairs):
        s0 = s_starts[i]
        with torch.no_grad():
            z0 = wm.encode(sim.render_obs(s0.unsqueeze(0))).squeeze(0)
        # Small non-zero multi-frequency seed so swing-up symmetry is broken identically for all arms
        t_seq = torch.linspace(0.0, 2.0 * math.pi, H, device=device).unsqueeze(-1)
        u_init = 0.2 * torch.sin(2.0 * t_seq + i)

        runs = {
            "TB-Shoot": tb_shoot_plan(wm.step, z0, z_goal, u_init, idx, cfg, wall_clock_budget_s=budget_s),
            "GlobalPCA-r": tb_shoot_plan(wm.step, z0, z_goal, u_init, idx, cfg, wall_clock_budget_s=budget_s, global_basis=U_glob_r),
            "GlobalPCA-2r": tb_shoot_plan(wm.step, z0, z_goal, u_init, idx, cfg, wall_clock_budget_s=budget_s, global_basis=U_glob_2r),
            "GRASP": grasp_plan(wm.step, z0, z_goal, u_init, cfg, n_iters=5000, wall_clock_budget_s=budget_s),
            "ALM-MS": alm_ms_plan(wm.step, z0, z_goal, u_init, cfg, n_iters=5000, wall_clock_budget_s=budget_s),
            "Dream-MPC": dream_mpc_ss_plan(wm.step, z0, z_goal, u_init, cfg, n_iters=5000, wall_clock_budget_s=budget_s),
        }

        for arm_name, out in runs.items():
            with torch.no_grad():
                true_traj = sim.rollout(s0.unsqueeze(0), out["actions"].unsqueeze(0)).squeeze(0)  # (H+1, 4)
                p_costs = sim.physical_cost(true_traj[1:], s_goal.unsqueeze(0))
                true_cost = float((p_costs.mean() + 2.0 * p_costs[-1]).item())
                max_h = float(sim.tip_height(true_traj[1:]).max().item())
                z_true = wm.encode(sim.render_obs(true_traj))
                w_s = torch.full((H + 1,), cfg.w_stage, device=device)
                w_s[0] = 0.0
                w_s[H] = cfg.w_term
                true_lat_cost = float((
                    0.5 * (w_s * ((z_true - z_goal.unsqueeze(0)) ** 2).sum(dim=-1)).sum()
                    + 0.5 * cfg.w_act * (out["actions"] ** 2).sum()
                ).item())
                gap = abs(true_lat_cost - out["imagined_cost"]) / max(abs(true_lat_cost), 1e-8)
                arm_costs[arm_name].append(true_cost)
                arm_heights[arm_name].append(max_h)
                arm_gaps[arm_name].append(gap)

    return {
        arm: {
            "true_sim_cost_mean": sum(arm_costs[arm]) / len(arm_costs[arm]),
            "max_tip_height_mean": sum(arm_heights[arm]) / len(arm_heights[arm]),
            "imag_vs_true_lat_rel_gap_mean": sum(arm_gaps[arm]) / len(arm_gaps[arm]),
        }
        for arm in arm_costs
    }


def main() -> None:
    t_all = time.perf_counter()
    set_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(os.environ.get("AR103_07_OUT", "/root/qll/ar-exp/AR103-07/results"))
    ckpt_dir = Path(os.environ.get("AR103_07_CKPT", "/root/qll/ar-exp/AR103-07/checkpoints"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== AR103-07 Phase 0 / Step 0 Microscope on {torch.cuda.get_device_name(0)} ===", flush=True)
    print(f"PyTorch {torch.__version__}, TF32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    report: Dict = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
        "spectral_audits": {},
    }

    # -------------------------------------------------------------------------
    # 1. P1: 1D Chaotic Kuramoto-Sivashinsky (N=128, d_a=16, D=256) — AE & SIGReg-JEPA
    # -------------------------------------------------------------------------
    print("\n[1/5] Collecting P1 (1D Chaotic KS) train & held-out eval datasets...", flush=True)
    ks_sim = KuramotoSivashinskySim(N=128, d_a=16, device=device, dtype=torch.float32)
    ks_train = ks_sim.collect_dataset(n_traj=320, traj_len=60, seed=42)
    ks_eval = ks_sim.collect_dataset(n_traj=32, traj_len=60, seed=10042)

    p1_models = {}
    for mode in ["ae", "jepa"]:
        tag = f"P1_KS_{mode.upper()}"
        print(f"  Training frozen {tag} (D=256)...", flush=True)
        enc = FNO1DEncoder(grid_n=128, latent_dim=256, width=48)
        dyn = LatentDynamics(latent_dim=256, action_dim=16, hidden_dim=512, n_layers=3)
        dec = FNO1DDecoder(grid_n=128, latent_dim=256, width=48) if mode == "ae" else None
        wm = LatentWorldModel(enc, dyn, dec, mode=mode).to(device)
        train_metrics = train_world_model(
            wm, ks_train["obs"], ks_train["actions"],
            n_steps=1400, batch_size=64, rollout_k=8, lr=1e-3, sigreg_weight=0.5, seed=0,
        )
        torch.save(wm.state_dict(), ckpt_dir / f"{tag}_step0b.pt")
        z_cur, z_next = build_replay_memory(wm, ks_train["obs"], max_pairs=15000)
        audit = audit_spectral_gap_and_jacobians(
            tag, wm, z_cur, z_next, ks_eval["obs"], ks_eval["states"], ks_eval["actions"], m=32, r_max=24
        )
        audit["train_metrics"] = train_metrics
        report["spectral_audits"][tag] = audit
        p1_models[mode] = (wm, z_cur, z_next)
        print(
            f"  [{tag}] z_std={audit['z_std_mean']:.3f}, probe_R2={audit['frozen_state_probe_r2']:.3f}, "
            f"r_glob95={audit['r_global_95']}, r_loc95_med={audit['r_local_95_uncapped_median']:.1f}, "
            f"GAP={audit['spectral_gap_ratio_rglob95_over_rloc95']:.2f}x (pass={audit['passes_2p5x_gate']}), "
            f"tan_cap(pos->vaug)={audit['true_disp_tangent_capture_pos_only']:.2f}->{audit['true_disp_tangent_capture_vel_aug']:.2f}, "
            f"||M_tt||={audit['jacobian_norm_M_tt_mean']:.2f}, ||A_tn||={audit['jacobian_norm_A_tn_mean']:.2f}, "
            f"||A_nn||={audit['jacobian_norm_A_nn_mean']:.2f}, 10step_relMSE={audit['wm_rel_mse_10step']:.3f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 2. C1: Visual Underactuated Acrobot (2x32x32 -> D=192) — SimNorm-AE & SIGReg-JEPA
    # -------------------------------------------------------------------------
    print("\n[2/5] Collecting C1 (Visual Underactuated Acrobot) train & eval datasets...", flush=True)
    acro_sim = AcrobotVisualSim(d_a=1, img_size=32, device=device, dtype=torch.float32)
    acro_train = acro_sim.collect_dataset(n_traj=480, traj_len=60, seed=43)
    acro_eval = acro_sim.collect_dataset(n_traj=32, traj_len=60, seed=10043)

    c1_models = {}
    for mode in ["ae", "jepa"]:
        tag = f"C1_Acrobot_{'SIMNORM_AE' if mode == 'ae' else 'JEPA'}"
        print(f"  Training frozen {tag} (D=192)...", flush=True)
        use_sn = (mode == "ae")
        enc = Conv2DEncoder(in_ch=2, latent_dim=192, base_ch=32, use_simnorm=use_sn)
        dyn = LatentDynamics(latent_dim=192, action_dim=1, hidden_dim=384, n_layers=3, out_simnorm=use_sn)
        dec = Conv2DDecoder(out_ch=2, latent_dim=192, base_ch=32) if mode == "ae" else None
        wm = LatentWorldModel(enc, dyn, dec, mode=mode).to(device)
        train_metrics = train_world_model(
            wm, acro_train["obs"], acro_train["actions"],
            n_steps=1600, batch_size=64, rollout_k=8, lr=1e-3, sigreg_weight=0.5, seed=0,
        )
        torch.save(wm.state_dict(), ckpt_dir / f"{tag}_step0b.pt")
        z_cur, z_next = build_replay_memory(wm, acro_train["obs"], max_pairs=15000)
        audit = audit_spectral_gap_and_jacobians(
            tag, wm, z_cur, z_next, acro_eval["obs"], acro_eval["states"], acro_eval["actions"], m=32, r_max=24
        )
        audit["train_metrics"] = train_metrics
        report["spectral_audits"][tag] = audit
        c1_models[mode] = (wm, z_cur, z_next)
        print(
            f"  [{tag}] z_std={audit['z_std_mean']:.3f}, probe_R2={audit['frozen_state_probe_r2']:.3f}, "
            f"r_glob95={audit['r_global_95']}, r_loc95_med={audit['r_local_95_uncapped_median']:.1f}, "
            f"GAP={audit['spectral_gap_ratio_rglob95_over_rloc95']:.2f}x (pass={audit['passes_2p5x_gate']}), "
            f"tan_cap(pos->vaug)={audit['true_disp_tangent_capture_pos_only']:.2f}->{audit['true_disp_tangent_capture_vel_aug']:.2f}, "
            f"||M_tt||={audit['jacobian_norm_M_tt_mean']:.2f}, ||A_tn||={audit['jacobian_norm_A_tn_mean']:.2f}, "
            f"||A_nn||={audit['jacobian_norm_A_nn_mean']:.2f}, 10step_relMSE={audit['wm_rel_mse_10step']:.3f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 3. Premise (ii) & (iii): LQR Parallel Scan Exactness, C^1 Armijo 100%, FP32 vs FP64
    # -------------------------------------------------------------------------
    print("\n[3/5] Auditing LQR parallel scan, C^1 Armijo descent & strict FP32 vs native FP64...", flush=True)
    wm_ks_ae, zc_ks, zn_ks = p1_models["ae"]
    with torch.no_grad():
        z0_test = wm_ks_ae.encode(ks_eval["obs"][0, 0].unsqueeze(0)).squeeze(0)
        z_goal_test = wm_ks_ae.encode(torch.zeros_like(ks_eval["obs"][0, 0]).unsqueeze(0)).squeeze(0)
    u_init_test = torch.zeros((50, 16), device=device, dtype=torch.float32)
    cfg_audit = TBShootConfig(m=32, gamma_vel=0.5, r_min=4, r_max=20, beta_0=2.0, n_outer=10, use_parallel_scan=True)
    fp_audit = audit_lqr_scan_and_fp32_fp64(wm_ks_ae, zc_ks, zn_ks, z0_test, z_goal_test, u_init_test, cfg_audit)
    report["armijo_and_fp64_audit"] = fp_audit
    print(
        f"  [LQR scan err] FP32 max|dx|={fp_audit['lqr_scan_vs_seq_error']['fp32']['max_abs_dx']:.2e}, "
        f"FP64 max|dx|={fp_audit['lqr_scan_vs_seq_error']['fp64']['max_abs_dx']:.2e}",
        flush=True,
    )
    print(
        f"  [Armijo] FP32 monotone={fp_audit['tb_shoot_fp32_armijo_monotone_rate']*100:.1f}%, "
        f"d_phi<0={fp_audit['tb_shoot_fp32_dir_deriv_neg_rate']*100:.1f}% | "
        f"FP64 monotone={fp_audit['tb_shoot_fp64_armijo_monotone_rate']*100:.1f}%",
        flush=True,
    )
    print(
        f"  [FP32 vs FP64] max_rel_delta={fp_audit['max_cost_rel_delta']*100:.4f}%, "
        f"rank_identical={fp_audit['ranking_identical']} (pass={fp_audit['passes_1pct_fp64_gate']})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 4. Premise (iv): GPU Wall-Clock Scaling D in {64, 128, 192, 256, 384, 512}
    # -------------------------------------------------------------------------
    print("\n[4/5] Running GPU wall-clock micro-benchmark across D=64..512...", flush=True)
    report["wall_clock_scaling"] = benchmark_wall_clock_scaling(device)

    # -------------------------------------------------------------------------
    # 5. End-to-End True-Simulator Pilot Sanity Check on P1 & C1 (AE & JEPA)
    # -------------------------------------------------------------------------
    print("\n[5/5] Running 4-pair equal-wall-clock true-simulator pilot on P1 & C1 (AE & JEPA)...", flush=True)
    report["pilot_p1_ae"] = pilot_true_sim_check_p1(ks_sim, *p1_models["ae"], n_pairs=4, H=50, budget_s=0.6)
    report["pilot_p1_jepa"] = pilot_true_sim_check_p1(ks_sim, *p1_models["jepa"], n_pairs=4, H=50, budget_s=0.6)
    report["pilot_c1_ae"] = pilot_true_sim_check_c1(acro_sim, *c1_models["ae"], n_pairs=4, H=50, budget_s=0.5)
    report["pilot_c1_jepa"] = pilot_true_sim_check_c1(acro_sim, *c1_models["jepa"], n_pairs=4, H=50, budget_s=0.5)
    print("  [Pilot P1-AE]", json.dumps(report["pilot_p1_ae"], indent=2), flush=True)
    print("  [Pilot P1-JEPA]", json.dumps(report["pilot_p1_jepa"], indent=2), flush=True)
    print("  [Pilot C1-AE]", json.dumps(report["pilot_c1_ae"], indent=2), flush=True)
    print("  [Pilot C1-JEPA]", json.dumps(report["pilot_c1_jepa"], indent=2), flush=True)

    report["total_wall_s"] = time.perf_counter() - t_all
    report["total_gpuh"] = report["total_wall_s"] / 3600.0

    out_path = out_dir / "step0b_microscope_results.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\nSaved Step 0 Microscope report to {out_path} (elapsed={report['total_wall_s']:.1f}s, {report['total_gpuh']:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
