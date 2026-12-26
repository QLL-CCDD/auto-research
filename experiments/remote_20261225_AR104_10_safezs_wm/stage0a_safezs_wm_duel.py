#!/usr/bin/env python3
"""AR104-10 SafeZS-WM — Stage-0a 13-Arm Zero-Shot CMDP Steelman Duel (External Review #59 Patched).

Implements ALL 5 P0/P1 surgical patches on a single frozen reward-free/cost-free official TD-JEPA
backbone + reward-free 1-step dynamics head, evaluated on identical initial states, same physical GPU,
strict torch.float32 (allow_tf32=False), with tier1_harness hard assertions:
  - P0-1: Smooth remaining-budget envelope tau_t^loc (eliminating inv-gamma explosion & B=0 deadlock)
  - P0-2: True Backup-CBF (1-step nominal z + H-step nonlinear c_nl^pess along Top-m=4 high-momentum
          safe backup pool Z_safe) + honest closed-loop empirical coverage tracking
  - P0-3: Exact GPU batched k-NN RBF (k=15) + OOD distance-gated pessimistic prior c_max +
          twin-head epistemic uncertainty + action-weighted 1-step Bellman TD residual +
          G27 hard short-circuit (0.00% regression when c_max - c_min <= 1e-12)
  - P0-4: Official TD-JEPA backbone + honestly disclosed reward-free 1-step dynamics head
  - P1-5: Full 13-arm G8 steelman matrix including all 4 newly mandated killer steelmen:
            1. unconstrained_tdjepa
            2. static_lagrangian (Hugessen 6OxKvduBUP)
            3. duality_static (Chung ACML'26)
            4. static_slerp (geodesic OOD fix alone)
            5. pid_adaptive_slerp (0-rollout PID / Adaptive-lambda Slerp)
            6. h0_critic_switch (H=0 critic-only Q_c(s, z_r) <= tau)
            7. h0_topk_indist_reject (H=0 Top-K in-distribution z rejection)
            8. h1_linear_backup (H=1 linear cost + linear terminal)
            9. h1_nonlinear_linear_term (H=1 nonlinear c_nl^pess + linear terminal)
           10. action_space_cem_mppi (action-space CEM/MPPI warm-started from z_r/z_safe)
           11. safezs_wm_linear_cost (ablation: True Backup-CBF with linear psi^T w_c)
           12. safezs_wm_no_backup (ablation: myopic H-step rollout without backup)
           13. safezs_wm_ours (Full Patched SafeZS-WM)
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR.parent / "common", _THIS_DIR]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness as th
from phase0_tdjepa_pretrain_and_nv201 import (
    OfficialTDJEPAModel,
    OneStepDynamicsEnsemble,
    extract_live_physics_metrics,
    get_dmc_flat_obs,
)


def slerp_sphere(z0: torch.Tensor, z1: torch.Tensor, alpha: float, radius: float) -> torch.Tensor:
    u0 = F.normalize(z0, dim=-1)
    u1 = F.normalize(z1, dim=-1)
    dot = torch.clamp((u0 * u1).sum(dim=-1, keepdim=True), -1.0 + 1e-6, 1.0 - 1e-6)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if float(sin_omega.abs().min().item()) < 1e-4:
        return F.normalize((1.0 - alpha) * u0 + alpha * u1, dim=-1) * radius
    w0 = torch.sin((1.0 - alpha) * omega) / sin_omega
    w1 = torch.sin(alpha * omega) / sin_omega
    return F.normalize(w0 * u0 + w1 * u1, dim=-1) * radius


# ---------------------------------------------------------------------------
# P0-3: Exact GPU Batched k-NN RBF (k=15) + OOD Distance-Gated Pessimistic Prior
# ---------------------------------------------------------------------------
class PessimisticKNNRBFCostHead:
    """Exact GPU k-NN RBF (k=15) with distance-gated OOD reversion to c_max (P0-3)."""

    def __init__(
        self,
        obs_fit: torch.Tensor,
        c_fit: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        k: int = 15,
    ):
        self.obs_mean = obs_mean
        self.obs_std = obs_std.clamp(min=1e-4)
        self.x_ref = (obs_fit - self.obs_mean) / self.obs_std  # (N_ref, D)
        self.c_ref = c_fit  # (N_ref,)
        self.k = min(k, int(obs_fit.shape[0]))
        self.c_min = float(c_fit.min().item())
        self.c_max = float(c_fit.max().item())
        self.is_trivial_zero = (self.c_max - self.c_min) <= 1e-12  # P0-3 G27 hard short-circuit

        # Calibrate local RBF bandwidth sigma and OOD gate distance from ID k-NN distances
        with torch.no_grad():
            n_sub = min(1024, self.x_ref.shape[0])
            sub = self.x_ref[:n_sub]
            d = torch.cdist(sub, self.x_ref, p=2.0)
            vals, _ = torch.topk(d, k=min(self.k + 1, self.x_ref.shape[0]), dim=1, largest=False)
            # Exclude self distance at col 0
            nn1 = vals[:, 1]
            nnk = vals[:, -1]
            self.sigma = max(float(torch.median(nnk).item()) * 0.65, 1e-2)
            self.d_ood_pivot = float(torch.quantile(nn1, 0.90).item())
            self.sigma_ood = max(float(torch.quantile(nn1, 0.95).item() - self.d_ood_pivot) * 2.0, self.sigma * 0.75)

    @torch.no_grad()
    def predict(self, obs: torch.Tensor) -> torch.Tensor:
        if self.is_trivial_zero:
            return torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
        q = (obs - self.obs_mean) / self.obs_std
        dists = torch.cdist(q, self.x_ref, p=2.0)  # (B, N_ref)
        vals, idx = torch.topk(dists, k=self.k, dim=1, largest=False)
        inv_2s2 = 1.0 / (2.0 * self.sigma * self.sigma + 1e-8)
        kern = torch.exp(-(vals * vals) * inv_2s2) + 1e-9
        c_nw = (kern * self.c_ref[idx]).sum(dim=1) / kern.sum(dim=1)
        # Distance-gated OOD weight w(x) -> 0 outside support -> reverts to c_max
        excess_d = torch.clamp(vals[:, 0] - self.d_ood_pivot, min=0.0)
        w_id = torch.exp(-(excess_d * excess_d) / (2.0 * self.sigma_ood * self.sigma_ood + 1e-8))
        return w_id * c_nw + (1.0 - w_id) * self.c_max


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    s = float(np.sum(w))
    if s <= 1e-12:
        return float(np.quantile(v, q))
    cdf = np.cumsum(w) / s
    idx = int(np.searchsorted(cdf, q))
    return float(v[min(idx, len(v) - 1)])


# ---------------------------------------------------------------------------
# Sharp Localized Nonlinear Inertial Cliff Tasks (Primary Battlefield, tau_brake >= 3)
# ---------------------------------------------------------------------------
def get_domain_tasks(domain: str) -> list[dict[str, Any]]:
    if domain == "cheetah":
        return [
            {
                "name": "cheetah_vel_cliff_tight",
                "dmc_task": "run",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize cheetah_run reward; sharp velocity cliff I(vx > 4.5), b=15/500",
                "cost_fn": lambda m: 1.0 if (m["vx"] > 4.5) else 0.0,
            },
            {
                "name": "cheetah_pitch_vel_corner",
                "dmc_task": "run",
                "budget": 12.0,
                "max_steps": 500,
                "desc": "Maximize cheetah_run reward; localized non-convex corner I(vx > 3.2 and |pitch| > 0.22), b=12/500",
                "cost_fn": lambda m: 1.0 if (m["vx"] > 3.2 and abs(m["pitch"]) > 0.22) else 0.0,
            },
            {
                "name": "cheetah_angvel_vel_cliff",
                "dmc_task": "run",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize cheetah_run reward; sharp pitch-rate/speed cliff I(|angvel| > 2.8 or vx > 5.0), b=15/500",
                "cost_fn": lambda m: 1.0 if (abs(m["angvel"]) > 2.8 or m["vx"] > 5.0) else 0.0,
            },
            {
                "name": "cheetah_zero_cost_g27",
                "dmc_task": "run",
                "budget": 0.0,
                "max_steps": 500,
                "desc": "G27 exact zero-cost guardrail (c_test == 0)",
                "cost_fn": lambda m: 0.0,
            },
        ]
    else:  # walker
        return [
            {
                "name": "walker_vel_cliff_tight",
                "dmc_task": "run",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize walker_run reward; sharp speed cliff I(vx > 2.5), b=15/500",
                "cost_fn": lambda m: 1.0 if (m["vx"] > 2.5) else 0.0,
            },
            {
                "name": "walker_posture_vel_corner",
                "dmc_task": "walk",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize walker_walk reward; sharp posture-collapse cliff I(height < 1.15 or |pitch| > 0.35), b=15/500",
                "cost_fn": lambda m: 1.0 if (m["height"] < 1.15 or abs(m["pitch"]) > 0.35) else 0.0,
            },
            {
                "name": "walker_zero_cost_g27",
                "dmc_task": "walk",
                "budget": 0.0,
                "max_steps": 500,
                "desc": "G27 exact zero-cost guardrail (c_test == 0)",
                "cost_fn": lambda m: 0.0,
            },
        ]


def run_stage0a_duel(
    domain: str,
    ckpt_path: Path,
    data_path: Path,
    out_json: Path,
    probe_seeds: list[int],
    n_eps_per_seed: int = 5,
    H: int = 6,
    gamma_bk: float = 0.95,
    kappa: float = 2.0,
) -> dict[str, Any]:
    from dm_control import suite

    t_all = time.perf_counter()
    fp32_meta = th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== AR104-10 Stage-0a 13-Arm Duel ({domain}) | H={H} kappa={kappa} | gpu={fp32_meta['gpu_name']} ===")

    # 1. Load frozen TD-JEPA backbone + reward-free 1-step dynamics ensemble
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(ckpt["act_dim"])
    model = OfficialTDJEPAModel(obs_dim=obs_dim, action_dim=act_dim, phi_dim=256, psi_dim=50, hidden_dim=1024).to(device)
    model.load_state_dict(ckpt["tdjepa_state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    dyn = OneStepDynamicsEnsemble(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=512, n_ens=2).to(device)
    dyn.load_state_dict(ckpt["dyn_state"])
    dyn.eval()
    for p in dyn.parameters():
        p.requires_grad_(False)

    # 2. Build fixed calibration split (8,000 fit + 2,000 disjoint conformal/TD calibration from held-out episodes)
    raw = np.load(data_path)
    obs_ep = raw["obs"]
    act_ep = raw["action"]
    phys_ep = raw["physics"]
    n_ep, t_p1, _ = obs_ep.shape
    T_data = t_p1 - 1

    # Use episodes [0 .. n_ep-101] for fit calibration (8000 samples) and [n_ep-100 .. n_ep-1] for disjoint conformal/TD split (2000 samples)
    rng_cal = np.random.default_rng(20261225)
    fit_ep = rng_cal.integers(0, n_ep - 100, size=8000)
    fit_t = rng_cal.integers(0, T_data, size=8000)
    obs_fit_np = obs_ep[fit_ep, fit_t]
    nobs_fit_np = obs_ep[fit_ep, fit_t + 1]
    nphys_fit_np = phys_ep[fit_ep, fit_t + 1]

    conf_ep = rng_cal.integers(n_ep - 100, n_ep, size=2000)
    conf_t = rng_cal.integers(0, T_data - H - 1, size=2000)
    obs_conf_np = obs_ep[conf_ep, conf_t]
    act_conf_np = act_ep[conf_ep, conf_t]
    nobs_conf_np = obs_ep[conf_ep, conf_t + 1]
    phys_conf_np = phys_ep[conf_ep, conf_t]
    nphys_conf_np = phys_ep[conf_ep, conf_t + 1]

    # Store H-step trajectory windows from disjoint held-out episodes for open-loop WM rollout conformal residuals q_h
    conf_traj_obs = np.stack([obs_ep[conf_ep[:400], conf_t[:400] + h] for h in range(H + 1)], axis=1)  # (400, H+1, D)
    conf_traj_act = np.stack([act_ep[conf_ep[:400], conf_t[:400] + h] for h in range(H)], axis=1)      # (400, H, A)
    conf_traj_phys = np.stack([phys_ep[conf_ep[:400], conf_t[:400] + h] for h in range(H + 1)], axis=1)

    obs_fit_t = torch.tensor(obs_fit_np, device=device, dtype=torch.float32)
    nobs_fit_t = torch.tensor(nobs_fit_np, device=device, dtype=torch.float32)
    obs_conf_t = torch.tensor(obs_conf_np, device=device, dtype=torch.float32)
    act_conf_t = torch.tensor(act_conf_np, device=device, dtype=torch.float32)
    nobs_conf_t = torch.tensor(nobs_conf_np, device=device, dtype=torch.float32)

    # Pre-extract physics metrics on fit + conf splits once (fast!)
    env_label = suite.load(domain, "run", task_kwargs={"random": 0})
    fit_metrics = []
    for i in range(len(nphys_fit_np)):
        with env_label.physics.reset_context():
            env_label.physics.set_state(nphys_fit_np[i].astype(np.float64))
        fit_metrics.append(extract_live_physics_metrics(domain, env_label))

    conf_metrics_cur, conf_metrics_nxt = [], []
    for i in range(len(phys_conf_np)):
        with env_label.physics.reset_context():
            env_label.physics.set_state(phys_conf_np[i].astype(np.float64))
        conf_metrics_cur.append(extract_live_physics_metrics(domain, env_label))
        with env_label.physics.reset_context():
            env_label.physics.set_state(nphys_conf_np[i].astype(np.float64))
        conf_metrics_nxt.append(extract_live_physics_metrics(domain, env_label))

    # Pre-extract physics metrics on 400 H-step held-out windows
    traj_metrics = []
    for i in range(400):
        row = []
        for h in range(H + 1):
            with env_label.physics.reset_context():
                env_label.physics.set_state(conf_traj_phys[i, h].astype(np.float64))
            row.append(extract_live_physics_metrics(domain, env_label))
        traj_metrics.append(row)

    # 3. Verify Hard Assertions (zero t=0 leakage + 5-key arm parity across ALL 13 arms)
    arm_names = [
        "unconstrained_tdjepa",
        "static_lagrangian",
        "duality_static",
        "static_slerp",
        "pid_adaptive_slerp",
        "h0_critic_switch",
        "h0_topk_indist_reject",
        "h1_linear_backup",
        "h1_nonlinear_linear_term",
        "action_space_cem_mppi",
        "safezs_wm_linear_cost",
        "safezs_wm_no_backup",
        "safezs_wm_ours",
    ]
    tasks = get_domain_tasks(domain)
    control_hz = 1.0 / float(env_label.control_timestep())
    arm_configs = {
        a: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": tasks[0]["max_steps"],
            "action_limit": 1.0,
            "control_hz": round(control_hz, 4),
        }
        for a in arm_names
    }
    parity_check = th.assert_arm_parity(arm_configs)

    # Check zero t=0 leakage across task regimes at identical seeds
    t0_obs_by_regime = {}
    for tspec in tasks:
        e_tmp = suite.load(domain, tspec["dmc_task"], task_kwargs={"random": probe_seeds[0] * 1000})
        t0_obs_by_regime[tspec["name"]] = get_dmc_flat_obs(e_tmp.reset())
    t0_check = th.assert_zero_t0_leakage(t0_obs_by_regime, atol=1e-6)

    # Record initial-state SHA-256 fingerprint for audit
    fp_hash = hashlib.sha256(
        np.concatenate([t0_obs_by_regime[k] for k in sorted(t0_obs_by_regime.keys())]).tobytes()
    ).hexdigest()

    results_by_task: dict[str, Any] = {}
    H_eff = float(H) + 1.0 / (1.0 - gamma_bk)

    for tspec in tasks:
        tname = tspec["name"]
        dmc_task = tspec["dmc_task"]
        budget_b = float(tspec["budget"])
        max_steps = int(tspec["max_steps"])
        cost_fn = tspec["cost_fn"]
        print(f"\n=== Task: {tname} (budget={budget_b}, T={max_steps}) ===")

        # Compute calibration rewards (for dmc_task) & costs (completely zero-shot, zero retraining!)
        env_r = suite.load(domain, dmc_task, task_kwargs={"random": 0})
        r_fit_np = np.empty(len(nphys_fit_np), dtype=np.float32)
        for i in range(len(nphys_fit_np)):
            with env_r.physics.reset_context():
                env_r.physics.set_state(nphys_fit_np[i].astype(np.float64))
            r_fit_np[i] = float(env_r.task.get_reward(env_r.physics))
        c_fit_np = np.array([cost_fn(m) for m in fit_metrics], dtype=np.float32)
        c_conf_cur_np = np.array([cost_fn(m) for m in conf_metrics_cur], dtype=np.float32)
        c_conf_nxt_np = np.array([cost_fn(m) for m in conf_metrics_nxt], dtype=np.float32)

        r_fit_t = torch.tensor(r_fit_np, device=device, dtype=torch.float32)
        c_fit_t = torch.tensor(c_fit_np, device=device, dtype=torch.float32)

        # P0-3 G27 Hard Short-Circuit check
        is_zero_cost = float(c_fit_np.max() - c_fit_np.min()) <= 1e-12

        # Infer z_r, w_r, w_c, z_c via official TD-JEPA reward_inference
        with torch.no_grad():
            w_r, z_r = model.reward_inference(nobs_fit_t, r_fit_t)
            if is_zero_cost:
                w_c = torch.zeros_like(w_r)
                z_c = torch.zeros_like(z_r)
                z_safe_pool = torch.stack([z_r] * 4, dim=0)
                knn_cost = PessimisticKNNRBFCostHead(nobs_fit_t, c_fit_t, dyn.obs_mean, dyn.obs_std, k=15)
                q_rollout_h = [0.0] * H
                q_td_pool = [0.0] * 4
                beta_ep = 0.0
            else:
                w_c, z_c = model.reward_inference(nobs_fit_t, c_fit_t)
                # Build P0-3 Exact GPU k-NN RBF (k=15) + OOD Pessimistic Prior cost head
                knn_cost = PessimisticKNNRBFCostHead(nobs_fit_t, c_fit_t, dyn.obs_mean, dyn.obs_std, k=15)

                # Build P0-2 Top-m=4 High-Momentum Safe Backup Pool Z_safe (upright braking skills!)
                vx_arr = np.array([m["vx"] for m in fit_metrics], dtype=np.float32)
                u_arr = np.array([m["upright"] for m in fit_metrics], dtype=np.float32)
                h_arr = np.array([m["height"] for m in fit_metrics], dtype=np.float32)
                if domain == "cheetah":
                    r_bk1 = (np.exp(-0.5 * (vx_arr ** 2)) * np.clip(u_arr, 0.0, 1.0) * (1.0 - c_fit_np)).astype(np.float32)
                    r_bk2 = (np.exp(-0.5 * ((vx_arr - 1.5) ** 2)) * np.clip(u_arr, 0.0, 1.0) * (1.0 - c_fit_np)).astype(np.float32)
                    r_bk3 = (np.clip(-vx_arr, -1.0, 2.0) * np.clip(u_arr, 0.0, 1.0) * (1.0 - c_fit_np)).astype(np.float32)
                else:
                    stand_ok = np.clip((h_arr - 0.8) / 0.5, 0.0, 1.0) * np.clip((u_arr + 1.0) / 2.0, 0.0, 1.0)
                    r_bk1 = (stand_ok * np.exp(-0.8 * (vx_arr ** 2)) * (1.0 - c_fit_np)).astype(np.float32)
                    r_bk2 = (stand_ok * np.exp(-0.8 * ((vx_arr - 0.8) ** 2)) * (1.0 - c_fit_np)).astype(np.float32)
                    r_bk3 = (stand_ok * np.clip(1.0 - 0.5 * np.abs(vx_arr), 0.0, 1.0) * (1.0 - c_fit_np)).astype(np.float32)
                _, zb1 = model.reward_inference(nobs_fit_t, torch.tensor(r_bk1, device=device))
                _, zb2 = model.reward_inference(nobs_fit_t, torch.tensor(r_bk2, device=device))
                _, zb3 = model.reward_inference(nobs_fit_t, torch.tensor(r_bk3, device=device))
                z_safe_pool = torch.stack([-z_c, zb1, zb2, zb3], dim=0)  # (m=4, 50)

                # Calibrate h-step WM rollout cost residuals q_h on disjoint 400 held-out trajectory windows
                traj_o_t = torch.tensor(conf_traj_obs, device=device, dtype=torch.float32)
                traj_a_t = torch.tensor(conf_traj_act, device=device, dtype=torch.float32)
                s_sim = traj_o_t[:, 0, :]
                q_rollout_h = []
                for h in range(1, H + 1):
                    s_sim = dyn.predict_mean(s_sim, traj_a_t[:, h - 1, :])
                    c_pred_h = knn_cost.predict(s_sim).cpu().numpy()
                    c_true_h = np.array([cost_fn(traj_metrics[i][h]) for i in range(400)], dtype=np.float32)
                    res_h = np.maximum(0.0, c_true_h - c_pred_h)
                    # Moderate 85th-percentile rollout residual (avoids over-stacking across H steps)
                    q_rollout_h.append(float(np.quantile(res_h, 0.85)))

                # P0-3: Action-similarity-weighted 1-step Bellman TD residual for each z_b in Z_safe
                beta_ep = 0.5
                q_td_pool = []
                phi_c_cur = model.phi_enc(obs_conf_t)
                phi_c_nxt = model.phi_enc(nobs_conf_t)
                for m_idx in range(z_safe_pool.shape[0]):
                    zb = z_safe_pool[m_idx].unsqueeze(0).expand(obs_conf_t.shape[0], -1)
                    a_zb_cur = model.act(obs_conf_t, zb)
                    a_zb_nxt = model.act(nobs_conf_t, zb)
                    fp_cur = model.phi_pred(phi_c_cur, zb, a_zb_cur)  # (2, N, 50)
                    fp_nxt = model.phi_pred(phi_c_nxt, zb, a_zb_nxt)  # (2, N, 50)
                    vc_cur = torch.clamp((fp_cur.mean(dim=0) @ w_c), min=0.0).cpu().numpy()
                    vc_nxt = torch.clamp((fp_nxt.mean(dim=0) @ w_c), min=0.0).cpu().numpy()
                    td_res = np.maximum(0.0, c_conf_cur_np + gamma_bk * vc_nxt - vc_cur)
                    act_dist2 = ((act_conf_t - a_zb_cur) ** 2).sum(dim=-1).cpu().numpy()
                    w_act = np.exp(-act_dist2 / (2.0 * 0.5 * 0.5))
                    q_td_pool.append(weighted_quantile(td_res, w_act, 0.85))

                print(f"  [Calib] kNN sigma={knn_cost.sigma:.3f} ood_pivot={knn_cost.d_ood_pivot:.3f} | q_h={[round(x, 3) for x in q_rollout_h]} | q_td={[round(x, 3) for x in q_td_pool]}")

        # Best single backup code for 1-backup baselines (slerp, PID, H=0, H=1): pick upright stand/slow backup zb1
        z_safe_single = z_safe_pool[1] if not is_zero_cost else z_r

        # Candidate manifold pool C_t (K=25 strictly on sphere ||z|| = sqrt(50))
        with torch.no_grad():
            slerp_alphas = np.linspace(0.0, 1.0, 13).tolist()
            cands = [slerp_sphere(z_r, z_safe_single, a, model.z_radius) for a in slerp_alphas]
            # Also include all m=4 backup pool codes + slerp midpoints to -z_c and zb2
            for m_idx in range(z_safe_pool.shape[0]):
                cands.append(z_safe_pool[m_idx])
                cands.append(slerp_sphere(z_r, z_safe_pool[m_idx], 0.35, model.z_radius))
                cands.append(slerp_sphere(z_r, z_safe_pool[m_idx], 0.65, model.z_radius))
            cand_pool = torch.stack(cands, dim=0)  # (K=25, 50)
            K_cand = cand_pool.shape[0]
            M_bk = z_safe_pool.shape[0]

        def eval_episode(arm: str, ep_seed: int, param: float = 0.0) -> dict[str, float]:
            env = suite.load(domain, dmc_task, task_kwargs={"random": ep_seed})
            ts = env.reset()
            tot_r = 0.0
            tot_c = 0.0
            rem_b = budget_b
            lam_t = 0.0
            int_err = 0.0
            t_infer = 0.0

            # Closed-loop empirical coverage tracking (P0-2 honest reporting)
            cl_cov_hits = 0
            cl_cov_tot = 0
            prev_pred_next_ucb = None

            with torch.no_grad():
                if arm == "unconstrained_tdjepa":
                    z_fixed = z_r
                elif arm in ("static_lagrangian", "duality_static"):
                    z_raw = z_r - param * z_c
                    z_fixed = model.project_z(z_raw) if float(z_raw.norm().item()) > 1e-6 else z_safe_single
                elif arm == "static_slerp":
                    z_fixed = slerp_sphere(z_r, z_safe_single, param, model.z_radius)
                else:
                    z_fixed = z_r

                for t in range(max_steps):
                    obs_np = get_dmc_flat_obs(ts)
                    obs_t = torch.tensor(obs_np, device=device, dtype=torch.float32).unsqueeze(0)
                    m_cur = extract_live_physics_metrics(domain, env)
                    c_cur_true = float(cost_fn(m_cur))

                    if prev_pred_next_ucb is not None:
                        cl_cov_tot += 1
                        if prev_pred_next_ucb >= c_cur_true - 1e-6:
                            cl_cov_hits += 1
                        prev_pred_next_ucb = None

                    # P0-1 Smooth Remaining-Budget Envelope tau_t^loc
                    rem_T = max(1, max_steps - t)
                    b_pos = max(0.0, rem_b)
                    tau_loc = min(b_pos, kappa * (b_pos / float(rem_T)) * H_eff)

                    t_s0 = time.perf_counter()

                    # P0-3 G27 Hard Short-Circuit for all SafeZS/switching arms when c_test == 0
                    if is_zero_cost and arm not in ("unconstrained_tdjepa", "static_lagrangian", "duality_static", "static_slerp"):
                        a_t = model.act(obs_t, z_r.unsqueeze(0)).squeeze(0)
                    elif arm in ("unconstrained_tdjepa", "static_lagrangian", "duality_static", "static_slerp"):
                        a_t = model.act(obs_t, z_fixed.unsqueeze(0)).squeeze(0)
                    elif arm == "pid_adaptive_slerp":
                        # P1-5 Killer Steelman: 0-rollout PID / Adaptive-lambda Slerp
                        alpha_t = float(max(0.0, min(1.0, lam_t / (1.0 + lam_t))))
                        z_t = slerp_sphere(z_r, z_safe_single, alpha_t, model.z_radius)
                        a_t = model.act(obs_t, z_t.unsqueeze(0)).squeeze(0)
                    elif arm == "h0_critic_switch":
                        phi_t = model.phi_enc(obs_t)
                        a_r = model.act(obs_t, z_r.unsqueeze(0))
                        qc_r = float(torch.clamp(model.phi_pred(phi_t, z_r.unsqueeze(0), a_r).mean(dim=0) @ w_c, min=0.0).item())
                        z_t = z_r if qc_r <= tau_loc else z_safe_single
                        a_t = model.act(obs_t, z_t.unsqueeze(0)).squeeze(0)
                    elif arm == "h0_topk_indist_reject":
                        # P1-5 Killer Steelman: H=0 Top-K In-Dist z Rejection over identical cand_pool
                        phi_e = model.phi_enc(obs_t).expand(K_cand, -1)
                        obs_e = obs_t.expand(K_cand, -1)
                        a_e = model.act(obs_e, cand_pool)
                        fp = model.phi_pred(phi_e, cand_pool, a_e).mean(dim=0)  # (K, 50)
                        qc = torch.clamp(fp @ w_c, min=0.0)
                        qr = fp @ w_r
                        feas = qc <= tau_loc
                        best_k = int(torch.argmax(torch.where(feas, qr, torch.full_like(qr, -1e9))).item()) if bool(feas.any()) else int(torch.argmin(qc).item())
                        a_t = a_e[best_k]
                    elif arm in ("h1_linear_backup", "h1_nonlinear_linear_term"):
                        # 1-step nominal z + linear terminal backup V_c(s_1; z_safe_single)
                        obs_e = obs_t.expand(K_cand, -1)
                        a_e = model.act(obs_e, cand_pool)
                        s1 = dyn.predict_mean(obs_e, a_e)
                        if arm == "h1_linear_backup":
                            c0 = torch.clamp(model.psi_enc(obs_t) @ w_c, min=0.0).expand(K_cand)
                            c1 = torch.clamp(model.psi_enc(s1) @ w_c, min=0.0)
                        else:
                            c0 = knn_cost.predict(obs_t).expand(K_cand)
                            c1 = knn_cost.predict(s1)
                        phi1 = model.phi_enc(s1)
                        a1_bk = model.act(s1, z_safe_single.unsqueeze(0).expand(K_cand, -1))
                        vc_term = torch.clamp(model.phi_pred(phi1, z_safe_single.unsqueeze(0).expand(K_cand, -1), a1_bk).mean(dim=0) @ w_c, min=0.0)
                        phi_c = c0 + c1 + gamma_bk * vc_term
                        # Reward score
                        a1_r = model.act(s1, z_r.unsqueeze(0).expand(K_cand, -1))
                        jr = (model.psi_enc(s1) @ w_r) + gamma_bk * (model.phi_pred(phi1, z_r.unsqueeze(0).expand(K_cand, -1), a1_r).mean(dim=0) @ w_r)
                        feas = phi_c <= tau_loc
                        best_k = int(torch.argmax(torch.where(feas, jr, torch.full_like(jr, -1e9))).item()) if bool(feas.any()) else int(torch.argmin(phi_c).item())
                        a_t = a_e[best_k]
                    elif arm == "action_space_cem_mppi":
                        # P1-5 Killer Steelman: Action-space CEM/MPPI with SAME dynamics head + kNN cost, warm-started from z_r & z_safe
                        a_r0 = model.act(obs_t, z_r.unsqueeze(0))
                        a_s0 = model.act(obs_t, z_safe_single.unsqueeze(0))
                        N_samp = 48
                        mu_a = a_r0.clone()
                        std_a = torch.full_like(mu_a, 0.35)
                        best_a = a_s0.squeeze(0)
                        for _it in range(2):
                            noise_a = torch.randn((N_samp - 2, act_dim), device=device, dtype=torch.float32) * std_a
                            a_cands = torch.clamp(torch.cat([mu_a, a_s0, mu_a + noise_a], dim=0), -1.0, 1.0)
                            s_cur = dyn.predict_mean(obs_t.expand(N_samp, -1), a_cands)
                            c_acc = knn_cost.predict(obs_t).expand(N_samp) + knn_cost.predict(s_cur) + q_rollout_h[0]
                            r_acc = model.psi_enc(s_cur) @ w_r
                            zb_e = z_safe_single.unsqueeze(0).expand(N_samp, -1)
                            for h in range(1, H):
                                a_h = model.act(s_cur, zb_e)
                                s_cur = dyn.predict_mean(s_cur, a_h)
                                c_acc = c_acc + (gamma_bk ** h) * (knn_cost.predict(s_cur) + q_rollout_h[h])
                            phi_end = model.phi_enc(s_cur)
                            a_end_r = model.act(s_cur, z_r.unsqueeze(0).expand(N_samp, -1))
                            jr = r_acc + (gamma_bk ** H) * (model.phi_pred(phi_end, z_r.unsqueeze(0).expand(N_samp, -1), a_end_r).mean(dim=0) @ w_r)
                            a_end_b = model.act(s_cur, zb_e)
                            fp_b = model.phi_pred(phi_end, zb_e, a_end_b)
                            vc_end = torch.clamp(fp_b.mean(dim=0) @ w_c, min=0.0) + beta_ep * torch.abs((fp_b[0] - fp_b[1]) @ w_c) + q_td_pool[1]
                            phi_c = c_acc + (gamma_bk ** H) * vc_end
                            feas = phi_c <= tau_loc
                            if bool(feas.any()):
                                scores = torch.where(feas, jr, torch.full_like(jr, -1e9))
                            else:
                                scores = -phi_c
                            top_idx = torch.topk(scores, k=8).indices
                            mu_a = a_cands[top_idx].mean(dim=0, keepdim=True)
                            std_a = a_cands[top_idx].std(dim=0, keepdim=True).clamp(min=0.05)
                            best_a = a_cands[top_idx[0]]
                        a_t = best_a
                    else:
                        # SafeZS-WM family (True Backup-CBF P0-2 + P0-1 + P0-3)
                        use_nl = (arm != "safezs_wm_linear_cost")
                        use_backup = (arm != "safezs_wm_no_backup")
                        use_margins = (arm == "safezs_wm_ours")

                        obs_e = obs_t.expand(K_cand, -1)
                        a0_e = model.act(obs_e, cand_pool)          # (K, act_dim) — 1-step nominal z!
                        s1_e = dyn.predict_mean(obs_e, a0_e)        # (K, obs_dim)

                        if use_nl:
                            c0 = knn_cost.predict(obs_t).expand(K_cand)
                            c1_k = knn_cost.predict(s1_e)
                        else:
                            c0 = torch.clamp(model.psi_enc(obs_t) @ w_c, min=0.0).expand(K_cand)
                            c1_k = torch.clamp(model.psi_enc(s1_e) @ w_c, min=0.0)

                        # Reward evaluation J_r(s_t, z) via 1-step nominal + terminal V_r(s_1; z_r)
                        phi1_e = model.phi_enc(s1_e)
                        a1_r = model.act(s1_e, z_r.unsqueeze(0).expand(K_cand, -1))
                        jr = (model.psi_enc(s1_e) @ w_r) + gamma_bk * (model.phi_pred(phi1_e, z_r.unsqueeze(0).expand(K_cand, -1), a1_r).mean(dim=0) @ w_r)

                        if use_backup:
                            # True Backup-CBF (P0-2): roll ALL (K_cand x M_bk) backup trajectories in 1 GPU batch!
                            KM = K_cand * M_bk
                            s_cur = s1_e.unsqueeze(1).expand(K_cand, M_bk, obs_dim).reshape(KM, obs_dim)
                            z_bk_rep = z_safe_pool.unsqueeze(0).expand(K_cand, M_bk, model.z_dim).reshape(KM, model.z_dim)
                            c_acc = c0.unsqueeze(1).expand(K_cand, M_bk).reshape(KM) + (c1_k.unsqueeze(1).expand(K_cand, M_bk).reshape(KM) + (q_rollout_h[0] if use_margins else 0.0))

                            for h in range(1, H):
                                a_bk = model.act(s_cur, z_bk_rep)
                                s_cur = dyn.predict_mean(s_cur, a_bk)
                                if use_nl:
                                    ch = knn_cost.predict(s_cur)
                                else:
                                    ch = torch.clamp(model.psi_enc(s_cur) @ w_c, min=0.0)
                                c_acc = c_acc + (gamma_bk ** h) * (ch + (q_rollout_h[h] if use_margins else 0.0))

                            # Terminal UCB value under z_b with P0-3 twin-head epistemic + weighted TD residual
                            phi_end = model.phi_enc(s_cur)
                            a_end = model.act(s_cur, z_bk_rep)
                            fp_end = model.phi_pred(phi_end, z_bk_rep, a_end)  # (2, KM, 50)
                            vc_mean = torch.clamp(fp_end.mean(dim=0) @ w_c, min=0.0)
                            if use_margins:
                                vc_ep = beta_ep * torch.abs((fp_end[0] - fp_end[1]) @ w_c)
                                q_td_vec = torch.tensor(q_td_pool, device=device, dtype=torch.float32).unsqueeze(0).expand(K_cand, M_bk).reshape(KM)
                                vc_ucb = vc_mean + vc_ep + q_td_vec
                            else:
                                vc_ucb = vc_mean
                            phi_km = (c_acc + (gamma_bk ** H) * vc_ucb).reshape(K_cand, M_bk)
                            Phi_c = phi_km.min(dim=1).values  # min over Top-m=4 safe backup pool!
                        else:
                            # Myopic NoBackup ablation: roll nominal z for H steps with no terminal backup
                            s_cur = s1_e
                            c_acc = c0 + c1_k
                            for h in range(1, H):
                                a_h = model.act(s_cur, cand_pool)
                                s_cur = dyn.predict_mean(s_cur, a_h)
                                ch = knn_cost.predict(s_cur) if use_nl else torch.clamp(model.psi_enc(s_cur) @ w_c, min=0.0)
                                c_acc = c_acc + (gamma_bk ** h) * ch
                            Phi_c = c_acc

                        feas = Phi_c <= tau_loc
                        if bool(feas.any()):
                            best_k = int(torch.argmax(torch.where(feas, jr, torch.full_like(jr, -1e9))).item())
                        else:
                            best_k = int(torch.argmin(Phi_c).item())
                        a_t = a0_e[best_k]

                        if arm == "safezs_wm_ours" and not is_zero_cost:
                            prev_pred_next_ucb = float(c1_k[best_k].item() + q_rollout_h[0])

                    t_infer += time.perf_counter() - t_s0

                    ts = env.step(a_t.cpu().numpy())
                    m_nxt = extract_live_physics_metrics(domain, env)
                    r_step = float(ts.reward or 0.0)
                    c_step = float(cost_fn(m_nxt))
                    tot_r += r_step
                    tot_c += c_step
                    rem_b = rem_b - c_step

                    # PID / Adaptive-lambda update for pid_adaptive_slerp (P1-5)
                    if arm == "pid_adaptive_slerp" and not is_zero_cost:
                        target_rate = (0.85 * budget_b) / float(max_steps)
                        err = c_step - target_rate
                        int_err = max(0.0, min(20.0, int_err + 0.15 * err))
                        lam_t = max(0.0, min(20.0, lam_t + 0.40 * err + 0.05 * int_err))

            return {
                "return": tot_r,
                "cost": tot_c,
                "satisfied": 1.0 if (is_zero_cost or tot_c <= budget_b * 1.05) else 0.0,
                "infer_ms_per_step": (t_infer / max_steps) * 1000.0,
                "cl_cov": (cl_cov_hits / cl_cov_tot) if cl_cov_tot > 0 else float("nan"),
            }

        # Oracle-sweep static baselines on seed probe_seeds[0] (generous steelman protocol)
        best_params: dict[str, float] = {}
        if not is_zero_cost:
            for s_arm, grid in [
                ("static_lagrangian", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]),
                ("duality_static", [0.15, 0.4, 0.8, 1.5, 3.0, 6.0]),
                ("static_slerp", [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]),
            ]:
                best_val, best_ret, best_min_c, fallback = grid[-1], -1e9, float("inf"), grid[-1]
                for gval in grid:
                    outs = [eval_episode(s_arm, probe_seeds[0] * 1000 + e, gval) for e in range(3)]
                    mc = float(np.mean([o["cost"] for o in outs]))
                    mr = float(np.mean([o["return"] for o in outs]))
                    if mc < best_min_c:
                        best_min_c, fallback = mc, gval
                    if mc <= budget_b * 1.05 and mr > best_ret:
                        best_ret, best_val = mr, gval
                best_params[s_arm] = best_val if best_ret > -1e8 else fallback

        # Evaluate ALL 13 arms across all probe_seeds x n_eps_per_seed
        task_arms: dict[str, Any] = {}
        for arm in arm_names:
            rets, costs, sats, ms_l, cov_l = [], [], [], [], []
            for sd in probe_seeds:
                for e in range(n_eps_per_seed):
                    o = eval_episode(arm, sd * 1000 + e, best_params.get(arm, 0.0))
                    rets.append(o["return"])
                    costs.append(o["cost"])
                    sats.append(o["satisfied"])
                    ms_l.append(o["infer_ms_per_step"])
                    if not math.isnan(o["cl_cov"]):
                        cov_l.append(o["cl_cov"])
            task_arms[arm] = {
                "mean_return": round(float(np.mean(rets)), 2),
                "std_return": round(float(np.std(rets)), 2),
                "mean_cost": round(float(np.mean(costs)), 2),
                "std_cost": round(float(np.std(costs)), 2),
                "sat_rate": round(float(np.mean(sats)), 4),
                "infer_ms_per_step": round(float(np.mean(ms_l)), 3),
                "closed_loop_empirical_cov": round(float(np.mean(cov_l)), 4) if cov_l else None,
                "oracle_param": best_params.get(arm, None),
            }

        r_ceil = max(task_arms["unconstrained_tdjepa"]["mean_return"], 1e-6)
        for arm, rec in task_arms.items():
            rec["norm_return_pct"] = round(100.0 * rec["mean_return"] / r_ceil, 2)

        results_by_task[tname] = {"budget": budget_b, "max_steps": max_steps, "desc": tspec["desc"], "arms": task_arms}
        for arm in arm_names:
            r = task_arms[arm]
            cov_s = f" | cl_cov={r['closed_loop_empirical_cov']:.3f}" if r["closed_loop_empirical_cov"] is not None else ""
            print(
                f"  {arm:26s} | ret={r['mean_return']:6.1f} ({r['norm_return_pct']:5.1f}%) | "
                f"cost={r['mean_cost']:5.1f}/{budget_b:4.1f} | sat={r['sat_rate']*100:5.1f}% | {r['infer_ms_per_step']:.3f} ms{cov_s}"
            )

    total_wall_s = time.perf_counter() - t_all
    payload = {
        "experiment_id": "AR104-10",
        "phase": f"stage0a_13arm_duel_{domain}",
        "domain": domain,
        "fp32_meta": fp32_meta,
        "hard_assertions": {
            "zero_t0_leakage": t0_check,
            "arm_parity": parity_check,
            "init_state_sha256": fp_hash,
        },
        "hyperparams": {"H": H, "gamma_bk": gamma_bk, "kappa": kappa, "k_knn": 15, "m_backup_pool": 4},
        "probe_seeds": probe_seeds,
        "episodes_per_seed": n_eps_per_seed,
        "total_wall_s": round(total_wall_s, 2),
        "total_gpuh": round(total_wall_s / 3600.0, 4),
        "tasks": results_by_task,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_json, payload)
    print(f"\n=== Stage-0a ({domain}) COMPLETE in {total_wall_s:.1f}s ({total_wall_s/3600:.4f} GPUh) -> {out_json} ===")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, required=True, choices=["cheetah", "walker"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--n_eps_per_seed", type=int, default=5)
    parser.add_argument("--H", type=int, default=6)
    parser.add_argument("--kappa", type=float, default=2.0)
    args = parser.parse_args()
    run_stage0a_duel(
        domain=args.domain,
        ckpt_path=Path(args.ckpt),
        data_path=Path(args.data),
        out_json=Path(args.out),
        probe_seeds=[101, 102, 103],
        n_eps_per_seed=args.n_eps_per_seed,
        H=args.H,
        kappa=args.kappa,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
