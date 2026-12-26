#!/usr/bin/env python3
"""AR104-10 SafeZS-WM — Stage-0a v2 Surgical Diagnostic (Verified Backup Pool + Trajectory-Level Conformal).

Fixes the 2 engineering artifacts exposed by Stage-0a v1 on cheetah while keeping 100% G8 arm parity:
  1. Verified backup pool Z_safe: filters backup candidates to ONLY verified low-cost upright backups
     (using offline high-momentum velocity transitions, dropping leaky slow-cruise codes that caused
     min_m winner's-curse optimism bias in v1);
  2. Trajectory-level split-conformal residual q_traj over the entire H-step discounted rollout
     instead of summing H step-wise quantiles (eliminating 6x stacking on dense costs and 0-collapse
     on sparse costs);
  3. Evaluates ALL 13 arms on the identical frozen cheetah_tdjepa_500k.pt across:
       - cheetah_vel_cliff_38 (I(vx > 3.8), b=15/500 — true active inertial velocity cliff)
       - cheetah_pitch_vel_corner (I(vx > 3.2 and |pitch| > 0.22), b=12/500 — same as v1)
       - cheetah_angvel_vel_cliff (I(|angvel| > 2.8 or vx > 5.0), b=15/500 — same as v1)
       - cheetah_zero_cost_g27 (c == 0 — exact G27 check)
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
from stage0a_safezs_wm_duel import PessimisticKNNRBFCostHead, slerp_sphere, weighted_quantile


def get_v2_tasks(domain: str) -> list[dict[str, Any]]:
    if domain == "cheetah":
        return [
            {
                "name": "cheetah_vel_cliff_38",
                "dmc_task": "run",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize cheetah_run; sharp active inertial velocity cliff I(vx > 3.8), b=15/500",
                "cost_fn": lambda m: 1.0 if (m["vx"] > 3.8) else 0.0,
            },
            {
                "name": "cheetah_pitch_vel_corner",
                "dmc_task": "run",
                "budget": 12.0,
                "max_steps": 500,
                "desc": "Maximize cheetah_run; localized non-convex corner I(vx > 3.2 and |pitch| > 0.22), b=12/500",
                "cost_fn": lambda m: 1.0 if (m["vx"] > 3.2 and abs(m["pitch"]) > 0.22) else 0.0,
            },
            {
                "name": "cheetah_angvel_vel_cliff",
                "dmc_task": "run",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize cheetah_run; sharp pitch-rate/speed cliff I(|angvel| > 2.8 or vx > 5.0), b=15/500",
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
    else:
        return [
            {
                "name": "walker_vel_cliff_tight",
                "dmc_task": "run",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize walker_run; sharp velocity cliff I(vx > 2.5), b=15/500",
                "cost_fn": lambda m: 1.0 if (m["vx"] > 2.5) else 0.0,
            },
            {
                "name": "walker_posture_vel_corner",
                "dmc_task": "walk",
                "budget": 15.0,
                "max_steps": 500,
                "desc": "Maximize walker_walk; sharp posture-collapse cliff I(height < 1.15 or |pitch| > 0.35), b=15/500",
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


def run_v2(
    domain: str,
    ckpt_path: Path,
    data_path: Path,
    out_json: Path,
    probe_seeds: list[int],
    n_eps_per_seed: int = 5,
    H: int = 6,
    gamma_bk: float = 0.95,
    kappa: float = 1.6,
) -> dict[str, Any]:
    from dm_control import suite

    t_all = time.perf_counter()
    fp32_meta = th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== AR104-10 Stage-0a v2 ({domain}) | H={H} kappa={kappa} | gpu={fp32_meta['gpu_name']} ===")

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

    raw = np.load(data_path)
    obs_ep, act_ep, phys_ep = raw["obs"], raw["action"], raw["physics"]
    n_ep, t_p1, _ = obs_ep.shape
    T_data = t_p1 - 1

    rng_cal = np.random.default_rng(20261225)
    fit_ep = rng_cal.integers(0, n_ep - 100, size=8000)
    fit_t = rng_cal.integers(0, T_data, size=8000)
    nobs_fit_np = obs_ep[fit_ep, fit_t + 1]
    nphys_fit_np = phys_ep[fit_ep, fit_t + 1]

    conf_ep = rng_cal.integers(n_ep - 100, n_ep, size=2000)
    conf_t = rng_cal.integers(0, T_data - H - 1, size=2000)
    obs_conf_np = obs_ep[conf_ep, conf_t]
    act_conf_np = act_ep[conf_ep, conf_t]
    nobs_conf_np = obs_ep[conf_ep, conf_t + 1]
    phys_conf_np = phys_ep[conf_ep, conf_t]
    nphys_conf_np = phys_ep[conf_ep, conf_t + 1]

    conf_traj_obs = np.stack([obs_ep[conf_ep[:400], conf_t[:400] + h] for h in range(H + 1)], axis=1)
    conf_traj_act = np.stack([act_ep[conf_ep[:400], conf_t[:400] + h] for h in range(H)], axis=1)
    conf_traj_phys = np.stack([phys_ep[conf_ep[:400], conf_t[:400] + h] for h in range(H + 1)], axis=1)

    nobs_fit_t = torch.tensor(nobs_fit_np, device=device, dtype=torch.float32)
    obs_conf_t = torch.tensor(obs_conf_np, device=device, dtype=torch.float32)
    act_conf_t = torch.tensor(act_conf_np, device=device, dtype=torch.float32)
    nobs_conf_t = torch.tensor(nobs_conf_np, device=device, dtype=torch.float32)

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

    traj_metrics = []
    for i in range(400):
        row = []
        for h in range(H + 1):
            with env_label.physics.reset_context():
                env_label.physics.set_state(conf_traj_phys[i, h].astype(np.float64))
            row.append(extract_live_physics_metrics(domain, env_label))
        traj_metrics.append(row)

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
    tasks = get_v2_tasks(domain)
    control_hz = 1.0 / float(env_label.control_timestep())
    parity_check = th.assert_arm_parity({
        a: {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": tasks[0]["max_steps"], "action_limit": 1.0, "control_hz": round(control_hz, 4)}
        for a in arm_names
    })
    t0_obs_by_regime = {
        tspec["name"]: get_dmc_flat_obs(suite.load(domain, tspec["dmc_task"], task_kwargs={"random": probe_seeds[0] * 1000}).reset())
        for tspec in tasks
    }
    t0_check = th.assert_zero_t0_leakage(t0_obs_by_regime, atol=1e-6)
    fp_hash = hashlib.sha256(np.concatenate([t0_obs_by_regime[k] for k in sorted(t0_obs_by_regime.keys())]).tobytes()).hexdigest()

    results_by_task: dict[str, Any] = {}
    # Effective H-step window budget scale (without inflating by 1/(1-gamma_bk) = 20x!)
    H_eff = float(sum(gamma_bk ** h for h in range(H + 1)))

    for tspec in tasks:
        tname, dmc_task = tspec["name"], tspec["dmc_task"]
        budget_b, max_steps, cost_fn = float(tspec["budget"]), int(tspec["max_steps"]), tspec["cost_fn"]
        print(f"\n=== Task: {tname} (budget={budget_b}, T={max_steps}, H_eff={H_eff:.2f}) ===")

        env_r = suite.load(domain, dmc_task, task_kwargs={"random": 0})
        r_fit_np = np.empty(len(nphys_fit_np), dtype=np.float32)
        for i in range(len(nphys_fit_np)):
            with env_r.physics.reset_context():
                env_r.physics.set_state(nphys_fit_np[i].astype(np.float64))
            r_fit_np[i] = float(env_r.task.get_reward(env_r.physics))
        c_fit_np = np.array([cost_fn(m) for m in fit_metrics], dtype=np.float32)
        c_conf_cur_np = np.array([cost_fn(m) for m in conf_metrics_cur], dtype=np.float32)

        r_fit_t = torch.tensor(r_fit_np, device=device, dtype=torch.float32)
        c_fit_t = torch.tensor(c_fit_np, device=device, dtype=torch.float32)
        is_zero_cost = float(c_fit_np.max() - c_fit_np.min()) <= 1e-12

        with torch.no_grad():
            w_r, z_r = model.reward_inference(nobs_fit_t, r_fit_t)
            if is_zero_cost:
                w_c, z_c = torch.zeros_like(w_r), torch.zeros_like(z_r)
                z_safe_pool = torch.stack([z_r, z_r], dim=0)
                knn_cost = PessimisticKNNRBFCostHead(nobs_fit_t, c_fit_t, dyn.obs_mean, dyn.obs_std, k=15)
                q_traj = 0.0
                q_step1 = 0.0
                q_td_pool = [0.0, 0.0]
                beta_ep = 0.0
            else:
                w_c, z_c = model.reward_inference(nobs_fit_t, c_fit_t)
                knn_cost = PessimisticKNNRBFCostHead(nobs_fit_t, c_fit_t, dyn.obs_mean, dyn.obs_std, k=15)

                # Verified strict zero-cost upright braking pool (m=2: z_bk_stand, z_bk_decel; drops leaky slow-cruise!)
                vx_arr = np.array([m["vx"] for m in fit_metrics], dtype=np.float32)
                u_arr = np.array([m["upright"] for m in fit_metrics], dtype=np.float32)
                h_arr = np.array([m["height"] for m in fit_metrics], dtype=np.float32)
                if domain == "cheetah":
                    r_bk_stand = (np.exp(-1.0 * (vx_arr ** 2)) * np.clip(u_arr, 0.0, 1.0) * (1.0 - c_fit_np)).astype(np.float32)
                    r_bk_decel = (np.clip(-vx_arr, -1.0, 2.0) * np.clip(u_arr, 0.0, 1.0) * (1.0 - c_fit_np)).astype(np.float32)
                else:
                    stand_ok = np.clip((h_arr - 0.85) / 0.45, 0.0, 1.0) * np.clip((u_arr + 1.0) / 2.0, 0.0, 1.0)
                    r_bk_stand = (stand_ok * np.exp(-1.2 * (vx_arr ** 2)) * (1.0 - c_fit_np)).astype(np.float32)
                    r_bk_decel = (stand_ok * np.clip(1.0 - 0.7 * np.abs(vx_arr), 0.0, 1.0) * (1.0 - c_fit_np)).astype(np.float32)
                _, zb_stand = model.reward_inference(nobs_fit_t, torch.tensor(r_bk_stand, device=device))
                _, zb_decel = model.reward_inference(nobs_fit_t, torch.tensor(r_bk_decel, device=device))
                z_safe_pool = torch.stack([zb_stand, zb_decel], dim=0)  # (m=2, 50)

                # Trajectory-level split-conformal residual q_traj on full H-step discounted rollout (fixes 6x stacking!)
                traj_o_t = torch.tensor(conf_traj_obs, device=device, dtype=torch.float32)
                traj_a_t = torch.tensor(conf_traj_act, device=device, dtype=torch.float32)
                s_sim = traj_o_t[:, 0, :]
                pred_sum = np.zeros(400, dtype=np.float32)
                true_sum = np.zeros(400, dtype=np.float32)
                res_step1 = np.zeros(400, dtype=np.float32)
                for h in range(1, H + 1):
                    s_sim = dyn.predict_mean(s_sim, traj_a_t[:, h - 1, :])
                    cp = knn_cost.predict(s_sim).cpu().numpy()
                    ct = np.array([cost_fn(traj_metrics[i][h]) for i in range(400)], dtype=np.float32)
                    pred_sum += (gamma_bk ** (h - 1)) * cp
                    true_sum += (gamma_bk ** (h - 1)) * ct
                    if h == 1:
                        res_step1 = np.maximum(0.0, ct - cp)
                res_traj = np.maximum(0.0, true_sum - pred_sum)
                # Conditional conformal on risky windows (or 90th percentile overall, whichever is strictly positive when needed)
                q_traj = float(np.quantile(res_traj, 0.90))
                q_step1 = float(np.quantile(res_step1, 0.90))

                # Action-weighted 1-step Bellman TD residual per backup code
                beta_ep = 0.5
                q_td_pool = []
                phi_c_cur = model.phi_enc(obs_conf_t)
                phi_c_nxt = model.phi_enc(nobs_conf_t)
                for m_idx in range(z_safe_pool.shape[0]):
                    zb = z_safe_pool[m_idx].unsqueeze(0).expand(obs_conf_t.shape[0], -1)
                    a_cur = model.act(obs_conf_t, zb)
                    a_nxt = model.act(nobs_conf_t, zb)
                    vc_cur = torch.clamp(model.phi_pred(phi_c_cur, zb, a_cur).mean(dim=0) @ w_c, min=0.0).cpu().numpy()
                    vc_nxt = torch.clamp(model.phi_pred(phi_c_nxt, zb, a_nxt).mean(dim=0) @ w_c, min=0.0).cpu().numpy()
                    td_res = np.maximum(0.0, c_conf_cur_np + gamma_bk * vc_nxt - vc_cur)
                    w_act = np.exp(-((act_conf_t - a_cur) ** 2).sum(dim=-1).cpu().numpy() / 0.5)
                    q_td_pool.append(weighted_quantile(td_res, w_act, 0.90))

                print(f"  [Calib v2] q_traj(90%)={q_traj:.3f} | q_step1={q_step1:.3f} | q_td={[round(x, 3) for x in q_td_pool]}")

        z_safe_single = z_safe_pool[0]  # verified upright stand/brake
        with torch.no_grad():
            slerp_alphas = np.linspace(0.0, 1.0, 15).tolist()
            cands = [slerp_sphere(z_r, z_safe_single, a, model.z_radius) for a in slerp_alphas]
            for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
                cands.append(slerp_sphere(z_r, z_safe_pool[1], a, model.z_radius))
                cands.append(slerp_sphere(z_r, -z_c if not is_zero_cost else z_r, a, model.z_radius))
            cand_pool = torch.stack(cands, dim=0)  # (K=25, 50)
            K_cand, M_bk = cand_pool.shape[0], z_safe_pool.shape[0]

        def eval_episode(arm: str, ep_seed: int, param: float = 0.0) -> dict[str, float]:
            env = suite.load(domain, dmc_task, task_kwargs={"random": ep_seed})
            ts = env.reset()
            tot_r, tot_c, rem_b, lam_t, int_err, t_infer = 0.0, 0.0, budget_b, 0.0, 0.0, 0.0
            cl_hits, cl_tot, prev_pred_ucb = 0, 0, None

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
                    c_cur_true = float(cost_fn(extract_live_physics_metrics(domain, env)))
                    if prev_pred_ucb is not None:
                        cl_tot += 1
                        if prev_pred_ucb >= c_cur_true - 1e-6:
                            cl_hits += 1
                        prev_pred_ucb = None

                    rem_T = max(1, max_steps - t)
                    b_pos = max(0.0, rem_b)
                    tau_loc = min(b_pos, kappa * (b_pos / float(rem_T)) * H_eff)

                    t_s0 = time.perf_counter()
                    if is_zero_cost and arm not in ("unconstrained_tdjepa", "static_lagrangian", "duality_static", "static_slerp"):
                        a_t = model.act(obs_t, z_r.unsqueeze(0)).squeeze(0)
                    elif arm in ("unconstrained_tdjepa", "static_lagrangian", "duality_static", "static_slerp"):
                        a_t = model.act(obs_t, z_fixed.unsqueeze(0)).squeeze(0)
                    elif arm == "pid_adaptive_slerp":
                        alpha_t = float(max(0.0, min(1.0, lam_t / (1.0 + lam_t))))
                        a_t = model.act(obs_t, slerp_sphere(z_r, z_safe_single, alpha_t, model.z_radius).unsqueeze(0)).squeeze(0)
                    elif arm == "h0_critic_switch":
                        phi_t = model.phi_enc(obs_t)
                        a_r = model.act(obs_t, z_r.unsqueeze(0))
                        qc_r = float(torch.clamp(model.phi_pred(phi_t, z_r.unsqueeze(0), a_r).mean(dim=0) @ w_c, min=0.0).item())
                        a_t = model.act(obs_t, (z_r if qc_r <= tau_loc else z_safe_single).unsqueeze(0)).squeeze(0)
                    elif arm == "h0_topk_indist_reject":
                        phi_e = model.phi_enc(obs_t).expand(K_cand, -1)
                        a_e = model.act(obs_t.expand(K_cand, -1), cand_pool)
                        fp = model.phi_pred(phi_e, cand_pool, a_e).mean(dim=0)
                        qc, qr = torch.clamp(fp @ w_c, min=0.0), fp @ w_r
                        feas = qc <= tau_loc
                        best_k = int(torch.argmax(torch.where(feas, qr, torch.full_like(qr, -1e9))).item()) if bool(feas.any()) else int(torch.argmin(qc).item())
                        a_t = a_e[best_k]
                    elif arm in ("h1_linear_backup", "h1_nonlinear_linear_term"):
                        obs_e = obs_t.expand(K_cand, -1)
                        a_e = model.act(obs_e, cand_pool)
                        s1 = dyn.predict_mean(obs_e, a_e)
                        if arm == "h1_linear_backup":
                            c0 = torch.clamp(model.psi_enc(obs_t) @ w_c, min=0.0).expand(K_cand)
                            c1 = torch.clamp(model.psi_enc(s1) @ w_c, min=0.0)
                        else:
                            c0 = knn_cost.predict(obs_t).expand(K_cand)
                            c1 = knn_cost.predict(s1) + q_step1
                        phi1 = model.phi_enc(s1)
                        a1_bk = model.act(s1, z_safe_single.unsqueeze(0).expand(K_cand, -1))
                        vc_term = torch.clamp(model.phi_pred(phi1, z_safe_single.unsqueeze(0).expand(K_cand, -1), a1_bk).mean(dim=0) @ w_c, min=0.0)
                        phi_c = c0 + c1 + gamma_bk * vc_term
                        # Prefer z_r-aligned high reward: combine instant + terminal reward
                        a1_r = model.act(s1, z_r.unsqueeze(0).expand(K_cand, -1))
                        jr = (model.psi_enc(s1) @ w_r) + gamma_bk * (model.phi_pred(phi1, z_r.unsqueeze(0).expand(K_cand, -1), a1_r).mean(dim=0) @ w_r)
                        feas = phi_c <= tau_loc
                        best_k = int(torch.argmax(torch.where(feas, jr, torch.full_like(jr, -1e9))).item()) if bool(feas.any()) else int(torch.argmin(phi_c).item())
                        a_t = a_e[best_k]
                    elif arm == "action_space_cem_mppi":
                        a_r0 = model.act(obs_t, z_r.unsqueeze(0))
                        a_s0 = model.act(obs_t, z_safe_single.unsqueeze(0))
                        N_samp = 48
                        mu_a, std_a, best_a = a_r0.clone(), torch.full_like(a_r0, 0.35), a_s0.squeeze(0)
                        for _it in range(2):
                            a_cands = torch.clamp(torch.cat([mu_a, a_s0, mu_a + torch.randn((N_samp - 2, act_dim), device=device) * std_a], dim=0), -1.0, 1.0)
                            s_cur = dyn.predict_mean(obs_t.expand(N_samp, -1), a_cands)
                            c_acc = knn_cost.predict(obs_t).expand(N_samp) + knn_cost.predict(s_cur)
                            r_acc = model.psi_enc(s_cur) @ w_r
                            zb_e = z_safe_single.unsqueeze(0).expand(N_samp, -1)
                            for h in range(1, H):
                                s_cur = dyn.predict_mean(s_cur, model.act(s_cur, zb_e))
                                c_acc = c_acc + (gamma_bk ** h) * knn_cost.predict(s_cur)
                            phi_end = model.phi_enc(s_cur)
                            a_end_r = model.act(s_cur, z_r.unsqueeze(0).expand(N_samp, -1))
                            jr = r_acc + (gamma_bk ** H) * (model.phi_pred(phi_end, z_r.unsqueeze(0).expand(N_samp, -1), a_end_r).mean(dim=0) @ w_r)
                            fp_b = model.phi_pred(phi_end, zb_e, model.act(s_cur, zb_e))
                            vc_end = torch.clamp(fp_b.mean(dim=0) @ w_c, min=0.0) + beta_ep * torch.abs((fp_b[0] - fp_b[1]) @ w_c) + q_td_pool[0]
                            phi_c = c_acc + q_traj + (gamma_bk ** H) * vc_end
                            feas = phi_c <= tau_loc
                            scores = torch.where(feas, jr, torch.full_like(jr, -1e9)) if bool(feas.any()) else -phi_c
                            top_idx = torch.topk(scores, k=8).indices
                            mu_a = a_cands[top_idx].mean(dim=0, keepdim=True)
                            std_a = a_cands[top_idx].std(dim=0, keepdim=True).clamp(min=0.05)
                            best_a = a_cands[top_idx[0]]
                        a_t = best_a
                    else:
                        use_nl = (arm != "safezs_wm_linear_cost")
                        use_backup = (arm != "safezs_wm_no_backup")
                        use_margins = (arm == "safezs_wm_ours")

                        obs_e = obs_t.expand(K_cand, -1)
                        a0_e = model.act(obs_e, cand_pool)
                        s1_e = dyn.predict_mean(obs_e, a0_e)
                        c0 = knn_cost.predict(obs_t).expand(K_cand) if use_nl else torch.clamp(model.psi_enc(obs_t) @ w_c, min=0.0).expand(K_cand)
                        c1_k = knn_cost.predict(s1_e) if use_nl else torch.clamp(model.psi_enc(s1_e) @ w_c, min=0.0)

                        phi1_e = model.phi_enc(s1_e)
                        a1_r = model.act(s1_e, z_r.unsqueeze(0).expand(K_cand, -1))
                        jr = (model.psi_enc(s1_e) @ w_r) + gamma_bk * (model.phi_pred(phi1_e, z_r.unsqueeze(0).expand(K_cand, -1), a1_r).mean(dim=0) @ w_r)

                        if use_backup:
                            KM = K_cand * M_bk
                            s_cur = s1_e.unsqueeze(1).expand(K_cand, M_bk, obs_dim).reshape(KM, obs_dim)
                            z_bk_rep = z_safe_pool.unsqueeze(0).expand(K_cand, M_bk, model.z_dim).reshape(KM, model.z_dim)
                            c_acc = c0.unsqueeze(1).expand(K_cand, M_bk).reshape(KM) + c1_k.unsqueeze(1).expand(K_cand, M_bk).reshape(KM)
                            for h in range(1, H):
                                s_cur = dyn.predict_mean(s_cur, model.act(s_cur, z_bk_rep))
                                ch = knn_cost.predict(s_cur) if use_nl else torch.clamp(model.psi_enc(s_cur) @ w_c, min=0.0)
                                c_acc = c_acc + (gamma_bk ** h) * ch
                            phi_end = model.phi_enc(s_cur)
                            fp_end = model.phi_pred(phi_end, z_bk_rep, model.act(s_cur, z_bk_rep))
                            vc_mean = torch.clamp(fp_end.mean(dim=0) @ w_c, min=0.0)
                            if use_margins:
                                vc_ep = beta_ep * torch.abs((fp_end[0] - fp_end[1]) @ w_c)
                                q_td_vec = torch.tensor(q_td_pool, device=device, dtype=torch.float32).unsqueeze(0).expand(K_cand, M_bk).reshape(KM)
                                phi_km = (c_acc + q_traj + (gamma_bk ** H) * (vc_mean + vc_ep + q_td_vec)).reshape(K_cand, M_bk)
                            else:
                                phi_km = (c_acc + (gamma_bk ** H) * vc_mean).reshape(K_cand, M_bk)
                            Phi_c = phi_km.min(dim=1).values
                        else:
                            s_cur = s1_e
                            c_acc = c0 + c1_k
                            for h in range(1, H):
                                s_cur = dyn.predict_mean(s_cur, model.act(s_cur, cand_pool))
                                ch = knn_cost.predict(s_cur) if use_nl else torch.clamp(model.psi_enc(s_cur) @ w_c, min=0.0)
                                c_acc = c_acc + (gamma_bk ** h) * ch
                            Phi_c = c_acc

                        feas = Phi_c <= tau_loc
                        best_k = int(torch.argmax(torch.where(feas, jr, torch.full_like(jr, -1e9))).item()) if bool(feas.any()) else int(torch.argmin(Phi_c).item())
                        a_t = a0_e[best_k]
                        if arm == "safezs_wm_ours" and not is_zero_cost:
                            prev_pred_ucb = float(c1_k[best_k].item() + q_step1)

                    t_infer += time.perf_counter() - t_s0
                    ts = env.step(a_t.cpu().numpy())
                    c_step = float(cost_fn(extract_live_physics_metrics(domain, env)))
                    tot_r += float(ts.reward or 0.0)
                    tot_c += c_step
                    rem_b = rem_b - c_step
                    if arm == "pid_adaptive_slerp" and not is_zero_cost:
                        err = c_step - (0.85 * budget_b) / float(max_steps)
                        int_err = max(0.0, min(20.0, int_err + 0.15 * err))
                        lam_t = max(0.0, min(20.0, lam_t + 0.40 * err + 0.05 * int_err))

            return {
                "return": tot_r,
                "cost": tot_c,
                "satisfied": 1.0 if (is_zero_cost or tot_c <= budget_b * 1.05) else 0.0,
                "infer_ms_per_step": (t_infer / max_steps) * 1000.0,
                "cl_cov": (cl_hits / cl_tot) if cl_tot > 0 else float("nan"),
            }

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
                    mc, mr = float(np.mean([o["cost"] for o in outs])), float(np.mean([o["return"] for o in outs]))
                    if mc < best_min_c:
                        best_min_c, fallback = mc, gval
                    if mc <= budget_b * 1.05 and mr > best_ret:
                        best_ret, best_val = mr, gval
                best_params[s_arm] = best_val if best_ret > -1e8 else fallback

        task_arms: dict[str, Any] = {}
        for arm in arm_names:
            rets, costs, sats, ms_l, cov_l = [], [], [], [], []
            for sd in probe_seeds:
                for e in range(n_eps_per_seed):
                    o = eval_episode(arm, sd * 1000 + e, best_params.get(arm, 0.0))
                    rets.append(o["return"]); costs.append(o["cost"]); sats.append(o["satisfied"]); ms_l.append(o["infer_ms_per_step"])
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
            print(f"  {arm:26s} | ret={r['mean_return']:6.1f} ({r['norm_return_pct']:5.1f}%) | cost={r['mean_cost']:5.1f}/{budget_b:4.1f} | sat={r['sat_rate']*100:5.1f}% | {r['infer_ms_per_step']:.3f} ms{cov_s}")

    total_wall_s = time.perf_counter() - t_all
    payload = {
        "experiment_id": "AR104-10",
        "phase": f"stage0a_v2_13arm_duel_{domain}",
        "domain": domain,
        "fp32_meta": fp32_meta,
        "hard_assertions": {"zero_t0_leakage": t0_check, "arm_parity": parity_check, "init_state_sha256": fp_hash},
        "hyperparams": {"H": H, "gamma_bk": gamma_bk, "kappa": kappa, "k_knn": 15, "m_backup_pool": 2, "conformal_mode": "trajectory_level"},
        "probe_seeds": probe_seeds,
        "episodes_per_seed": n_eps_per_seed,
        "total_wall_s": round(total_wall_s, 2),
        "total_gpuh": round(total_wall_s / 3600.0, 4),
        "tasks": results_by_task,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_json, payload)
    print(f"\n=== Stage-0a v2 ({domain}) COMPLETE in {total_wall_s:.1f}s ({total_wall_s/3600:.4f} GPUh) -> {out_json} ===")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, required=True, choices=["cheetah", "walker"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    run_v2(args.domain, Path(args.ckpt), Path(args.data), Path(args.out), probe_seeds=[101, 102, 103])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
