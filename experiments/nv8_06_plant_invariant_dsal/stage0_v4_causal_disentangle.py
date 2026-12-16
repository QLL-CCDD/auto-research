#!/usr/bin/env python3
"""
NV8-06 Stage-0 v4: Single-Variable Causal Disentanglement & Full-Capacity Steelman Duel
=======================================================================================
Resolves the exact causal decomposition discovered in v3:
  - Upgrades backbone to 3-block residual continuous head (160 epochs) so nominal R0_nom >= 65%
    (eliminating the v3 51.7% Gate-0 floor deadzone).
  - Cleanly separates the 2 physical components vs TeAR-style hard-clip baseline:
      1. dsal_nom               : Full-strength DSAL (2612.14443), zero_plant=True
      2. steelman_roboada_idm   : Full-strength RoboAda-style (2611.30209) bounded 16-step ridge IDM wrapper
      3. ablation_tear_clip     : TeAR-style (2609.36182 Eq.6) counterfactual hard-clip scaling/bias (no lag, no retiming)
      4. ours_retime_only       : Saturation-Preserving Continuous-Time Retiming ONLY (gamma=1, preserves contact res)
      5. ours_retime_fwd_hist   : Saturation-Preserving Retiming + consistent forward-plant history (tests R3_act045 gap)
      6. ours_retime_lag_fwd    : Saturation-Preserving Retiming + mild lag gamma in [0.55,1.0] + consistent fwd history
  - Evaluates all 6 arms identically on Square-PH & Can-PH across R0_nom..R4_act180 (strict FP32, t=0 diff=0.0).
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
import stage0_pi_dsal_probe as p0


class DeepPlantDSALHead(nn.Module):
    """3-block residual 1-step continuous-time action head (<2.5M params) with 64-D end-to-end PlantEncoder."""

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

        self.t_freqs = nn.Parameter(torch.linspace(1.0, 16.0, 16) * math.pi, requires_grad=False)
        self.ctx_proj = nn.Sequential(
            nn.Linear(obs_dim + act_dim + plant_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(32, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * 2),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
            )
            for _ in range(3)
        ])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_head = nn.Linear(hidden, act_dim)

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
        z_p = self.plant_enc(hist_feat.reshape(hist_feat.shape[0], -1))
        phi_hat = self.aux_plant_head(z_p)
        if zero_plant:
            z_p = torch.zeros_like(z_p)
        elif self.training and phi_noise_std > 0.0:
            z_p = z_p + torch.randn_like(z_p) * phi_noise_std
        ctx = self.ctx_proj(torch.cat([obs, a_s, z_p], dim=-1))
        tau_norm = (taus / (self.horizon * dt)).unsqueeze(-1)
        angles = tau_norm * self.t_freqs.view(1, 1, -1)
        t_emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        gamma_t, beta_t = self.time_mlp(t_emb).chunk(2, dim=-1)
        h = ctx.unsqueeze(1) * (1.0 + 0.25 * gamma_t) + beta_t
        for blk in self.blocks:
            h = h + blk(h)
        out = self.out_head(self.out_norm(h))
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


def synth_v4_batch(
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
    B, L, _ = h_dx.shape
    H = taus_grid.shape[0]
    H_ext = f_ac.shape[1]
    device = h_dx.device
    g_116 = g.view(1, 1, 6)

    if arm == "dsal_nom":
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

    # Broad continuous plant shift distribution (32% clean nominal to keep nominal precision sharp)
    is_shift = (torch.rand((B, 1), device=device) < 0.68).float()
    log_a0 = torch.empty((B, 1), device=device).uniform_(math.log(0.35), math.log(2.10))
    log_aj = torch.empty((B, 6), device=device).uniform_(-0.08, 0.08)
    alpha = torch.exp((log_a0 + log_aj) * is_shift)

    has_bias = (torch.rand((B, 1), device=device) < 0.55).float() * is_shift
    b_xy = torch.empty((B, 2), device=device).uniform_(-0.25, 0.25)
    b_z = torch.empty((B, 1), device=device).uniform_(-0.65, 0.25)
    b_rot = torch.empty((B, 3), device=device).uniform_(-0.18, 0.18)
    bias = torch.cat([b_xy, b_z, b_rot], dim=-1) * has_bias

    use_lag = (arm == "ours_retime_lag_fwd")
    if use_lag:
        has_lag = (torch.rand((B, 1), device=device) < 0.45).float() * is_shift
        g_raw = torch.empty((B, 1), device=device).uniform_(0.55, 0.90)
        gamma = 1.0 - has_lag * (1.0 - g_raw)
    else:
        gamma = torch.ones((B, 1), device=device)

    alpha_1 = alpha.unsqueeze(1)
    bias_1 = bias.unsqueeze(1)
    gamma_1 = gamma.unsqueeze(1)
    lead_gain = torch.clamp((1.0 - gamma_1) / gamma_1, max=0.80)

    # History synthesis
    lead_h = h_ac + lead_gain * torch.clamp(h_ac - h_acp, -0.6, 0.6)
    a_h_raw = (lead_h - bias_1) / alpha_1
    a_h_exec = torch.clamp(a_h_raw, -1.0, 1.0)
    clip_loss = a_h_raw - a_h_exec

    use_fwd_hist = arm in ("ours_retime_fwd_hist", "ours_retime_lag_fwd")
    if use_fwd_hist:
        # Consistent forward-plant simulation preserving scaled demonstration contact residual:
        # e_nom = h_dx - g * h_ac; real_dx = (1-gamma)*prev + gamma * g*(alpha*a_exec + bias) + 0.5*e_nom_contact
        e_nom = h_dx - g_116 * h_ac
        # Only attenuate free-space jitter while keeping large rigid-contact blocking residual
        dx_h_cf = torch.zeros_like(h_dx)
        prev_v = g.unsqueeze(0) * h_acp[:, 0, :]
        for j in range(L):
            free_v = (1.0 - gamma) * prev_v + gamma * (g.unsqueeze(0) * (alpha * a_h_exec[:, j, :] + bias))
            # Blend 35% of real demonstration contact residual so free-space alpha stays crisp while contact stays recognizable
            cur_v = free_v + 0.35 * e_nom[:, j, :]
            dx_h_cf[:, j, :] = cur_v
            prev_v = cur_v
    else:
        dx_h_cf = h_dx - gamma_1 * alpha_1 * g_116 * clip_loss

    h_val_cf = h_val.clone()
    drop_mask = torch.rand((B,), device=device) < 0.25
    if drop_mask.any():
        k_drop = torch.randint(1, L + 1, (B,), device=device)
        ar = torch.arange(L, device=device).unsqueeze(0)
        zero_prefix = (ar < k_drop.unsqueeze(1)) & drop_mask.unsqueeze(1)
        h_val_cf = torch.where(zero_prefix, torch.zeros_like(h_val_cf), h_val_cf)

    hist_feat = p0.make_hist_features(dx_h_cf, a_h_exec, h_val_cf, g)

    # Future target synthesis
    lead_f = f_ac[:, :, :6] + lead_gain * torch.clamp(f_ac[:, :, :6] - f_acp, -0.6, 0.6)
    if arm == "ablation_tear_clip":
        y_tgt = f_ac[:, :H, :].clone()
        y_tgt[:, :, :6] = torch.clamp((f_ac[:, :H, :6] - bias_1) / alpha_1, -1.0, 1.0)
    else:
        # Saturation-Preserving Continuous-Time Retiming (direction-preserving + synchronized gripper!)
        pos_margin = torch.clamp(alpha_1 + bias_1, min=0.10)
        neg_margin = torch.clamp(alpha_1 - bias_1, min=0.10)
        req_pos = torch.where(lead_f > 1e-5, pos_margin / torch.clamp(lead_f, min=1e-5), torch.ones_like(lead_f))
        req_neg = torch.where(lead_f < -1e-5, neg_margin / torch.clamp(-lead_f, min=1e-5), torch.ones_like(lead_f))
        rho_axis = torch.minimum(torch.ones_like(lead_f), torch.minimum(req_pos, req_neg))
        # Floor rho >= 0.35 so low-gain tasks never stall past 400-step horizon while still preserving 3D direction
        rho = torch.clamp(rho_axis.min(dim=-1).values, min=0.35, max=1.0)
        rho = torch.where(is_shift > 0.5, rho, torch.ones_like(rho))
        s_dil = 1.0 / rho
        t_end = torch.cumsum(s_dil * dt, dim=-1)
        cmp = t_end.unsqueeze(1) >= taus_grid.view(1, H, 1)
        has_hit = cmp.any(dim=-1)
        idx_m = torch.where(has_hit, cmp.float().argmax(dim=-1), torch.full((B, H), H_ext - 1, device=device, dtype=torch.long))
        u_sel = torch.gather(lead_f, 1, idx_m.unsqueeze(-1).expand(B, H, 6))
        rho_sel = torch.gather(rho, 1, idx_m).unsqueeze(-1)
        grip_sel = torch.gather(f_ac[:, :, 6], 1, idx_m)
        a_arm_ret = torch.clamp((rho_sel * u_sel - bias_1) / alpha_1, -1.0, 1.0)
        y_tgt = torch.cat([a_arm_ret, grip_sel.unsqueeze(-1)], dim=-1)

    a_s = torch.zeros((B, 7), device=device, dtype=torch.float32)
    a_s[:, :6] = a_h_exec[:, -1, :] * h_val_cf[:, -1:]
    a_s[:, 6] = f_ac[:, 0, 6]
    gate = (torch.rand((B, 1), device=device) < 0.50).float() * h_val_cf[:, -1:]
    da_err = (a_s[:, :6] - y_tgt[:, 0, :6]) * gate
    exp_k = torch.exp(-6.0 * taus_grid).view(1, H, 1)
    y_tgt[:, :, :6] = torch.clamp(y_tgt[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)

    phi_tgt = torch.cat([torch.log(alpha), bias, gamma], dim=-1)
    return hist_feat, a_s, y_tgt, phi_tgt


def train_v4_task(task: str, hdf5_path: str, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = p0.load_demos_with_dx(hdf5_path, max_demos=max_demos)
    g_np, gain_meta = p0.calibrate_per_axis_gains(demos)
    win, obs_norm = p0.build_offline_windows(demos, hist_len=6, pred_horizon=16, ext_horizon=20)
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

    train_arms = [
        ("dsal_nom", 101),
        ("ablation_tear_clip", 201),
        ("ours_retime_only", 301),
        ("ours_retime_fwd_hist", 401),
        ("ours_retime_lag_fwd", 501),
    ]
    weights, infer_ms, n_params = {}, {}, {}

    for arm, off in train_arms:
        torch.manual_seed(seed * 10000 + off)
        model = DeepPlantDSALHead(obs_dim=obs_dim, hist_len=6, act_dim=act_dim, horizon=H, hidden=512, plant_dim=64).to(device)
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
                hist_feat, a_in, y_tgt, phi_tgt = synth_v4_batch(
                    arm, t_hdx[idx], t_hacp[idx], t_hac[idx], t_hval[idx],
                    t_fac[idx], t_facp[idx], g_t, taus_grid, dt=dt,
                )
                taus_b = taus_grid.unsqueeze(0).expand(ob.shape[0], -1)
                zero_p = (arm == "dsal_nom")
                pred, phi_hat = model.forward_taus(ob, a_in, hist_feat, taus_b, dt=dt, zero_plant=zero_p, phi_noise_std=0.0 if zero_p else 0.02)
                loss_act = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                loss = loss_act if zero_p else (loss_act + 0.05 * F.mse_loss(phi_hat, phi_tgt))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        ob1 = t_obs[:1]
        a1 = torch.zeros((1, act_dim), device=device, dtype=torch.float32)
        h1 = torch.zeros((1, 6, 19), device=device, dtype=torch.float32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                _ = model.sample_chunk(ob1, a1, h1, dt=dt, zero_plant=(arm == "dsal_nom"))
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        infer_ms[arm] = round(ms, 3)
        weights[arm] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"  [NV8-06 v4 s={seed} {task}] {arm:22s} params={n_params[arm]/1e6:.2f}M done in {time.time()-t_st:.1f}s | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "obs_norm": obs_norm.to_dict(),
        "g_6d": g_np.tolist(), "gain_meta": gain_meta, "hist_len": 6,
        "weights": weights, "infer_ms": infer_ms, "n_params": n_params,
    }


def _init_v4_worker(bundle: dict[str, Any]) -> None:
    os.environ.pop("PYOPENGL_PLATFORM", None)
    os.environ["MUJOCO_GL"] = "osmesa"
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    import robosuite as suite

    obs_norm = p0.Normalizer.from_dict(bundle["obs_norm"])
    g_6d = np.asarray(bundle["g_6d"], dtype=np.float64)
    hist_len = int(bundle["hist_len"])
    ea = bundle["env_args"]

    envs, bids = {}, {}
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
        m = DeepPlantDSALHead(obs_dim=obs_dim, hist_len=hist_len, act_dim=7, horizon=16, hidden=512, plant_dim=64)
        m.load_state_dict(sd)
        m.eval()
        models[arm] = m

    p0._W = {"envs": envs, "bids": bids, "obs_norm": obs_norm, "g_6d": g_6d, "hist_len": hist_len, "models": models}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--probe-seeds", default="101")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=14)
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
        "steelman_roboada_idm",
        "ablation_tear_clip",
        "ours_retime_only",
        "ours_retime_fwd_hist",
        "ours_retime_lag_fwd",
    ]
    regimes = ["R0_nom", "R1_load35", "R2_kp035", "R3_act045", "R4_act180"]

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in arms
    })
    print("NV8_06_V4_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, probe_seeds, episodes_per_task_seed=int(args.n_eval))
    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = {rk: {a: [] for a in arms} for rk in regimes}
    infer_meta, t0_obs = {}, {}

    for seed in probe_seeds:
        for task in tasks:
            ckpt = out_dir / f"nv8_06_v4_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_v4_task(task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"), device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(bundle, ckpt)
            infer_meta[task] = bundle["infer_ms"]

            jobs = []
            task_specs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            for sp in task_specs:
                for rk in regimes:
                    for arm in arms:
                        jobs.append({
                            "ep_key": sp["ep_key"], "task": task, "train_seed": seed,
                            "init_state_idx": sp["init_state_idx"], "arm": arm, "regime": rk,
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (arm == "ours_retime_fwd_hist" and sp["init_state_idx"] == task_specs[0]["init_state_idx"]),
                        })

            ctx = multiprocessing.get_context("spawn")
            te = time.time()
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx, initializer=_init_v4_worker, initargs=(bundle,)) as ex:
                for r in ex.map(p0._eval_one_ep, jobs, chunksize=4):
                    if "t0_obs" in r:
                        t0_obs[f"{task}_{r['regime']}"] = np.asarray(r.pop("t0_obs"), dtype=np.float64)
                    res_by_reg[r["regime"]][r["arm"]].append(r)
            print(f"  [V4 EVAL s={seed} {task}] {len(jobs)} eps in {time.time()-te:.1f}s", flush=True)

    t0_checks = {task: th.assert_zero_t0_leakage({rk: t0_obs[f"{task}_{rk}"] for rk in regimes}, atol=1e-6) for task in tasks}
    print("NV8_06_V4_ZERO_T0_OK:", {k: v["max_abs_diff"] for k, v in t0_checks.items()}, flush=True)

    summary = {}
    for rk in regimes:
        summary[rk] = {}
        print(f"\n[{rk}]")
        for arm in arms:
            eps = res_by_reg[rk][arm]
            sr = float(np.mean([e["success"] for e in eps]))
            bj = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
            per_task = {t: round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t])), 2) for t in tasks}
            summary[rk][arm] = {"sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "n": len(eps), "per_task_sr_pct": per_task, "b_jerk_p95": round(bj, 1)}
            print(f"  {arm:22s} | SR={100*sr:5.1f}% {per_task} | bJerk95={bj:7.1f}", flush=True)

    shift_regs = ["R1_load35", "R2_kp035", "R3_act045", "R4_act180"]
    pooled_shift = {}
    print("\n[POOLED_SHIFT R1..R4]")
    for arm in arms:
        eps = [e for rk in shift_regs for e in res_by_reg[rk][arm]]
        sr = float(np.mean([e["success"] for e in eps]))
        bj = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
        per_task = {t: round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t])), 2) for t in tasks}
        pooled_shift[arm] = {"sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "n": len(eps), "per_task_sr_pct": per_task, "b_jerk_p95": round(bj, 1)}
        print(f"  {arm:22s} | ShiftSR={100*sr:5.1f}% {per_task} | bJerk95={bj:7.1f}", flush=True)

    # Compare each candidate ours arm against ablation_tear_clip and dsal_nom
    paired_vs_tear = {}
    tear_map = {(e["regime"], e["ep_key"]): int(e["success"]) for rk in shift_regs for e in res_by_reg[rk]["ablation_tear_clip"]}
    dsal_map = {(e["regime"], e["ep_key"]): int(e["success"]) for rk in shift_regs for e in res_by_reg[rk]["dsal_nom"]}
    ra_map = {(e["regime"], e["ep_key"]): int(e["success"]) for rk in shift_regs for e in res_by_reg[rk]["steelman_roboada_idm"]}
    keys = sorted(tear_map.keys())
    for cand in ["ours_retime_only", "ours_retime_fwd_hist", "ours_retime_lag_fwd"]:
        c_map = {(e["regime"], e["ep_key"]): int(e["success"]) for rk in shift_regs for e in res_by_reg[rk][cand]}
        paired_vs_tear[cand] = {}
        for rname, rmap in [("dsal_nom", dsal_map), ("steelman_roboada_idm", ra_map), ("ablation_tear_clip", tear_map)]:
            o_arr = np.array([c_map[k] for k in keys], dtype=np.float64)
            r_arr = np.array([rmap[k] for k in keys], dtype=np.float64)
            w = int(np.sum((o_arr == 1) & (r_arr == 0)))
            l = int(np.sum((o_arr == 0) & (r_arr == 1)))
            diff = float(np.mean(o_arr - r_arr))
            n_d = w + l
            pval = 1.0 if n_d == 0 else min(1.0, 2.0 * sum(math.comb(n_d, j) for j in range(min(w, l) + 1)) * (0.5 ** n_d))
            paired_vs_tear[cand][rname] = {"delta_pp": round(100.0 * diff, 2), "wins": w, "losses": l, "p_mcnemar": pval}
            print(f"  [{cand:20s} vs {rname:20s}] {100*diff:+6.2f}pp (W-L={w}-{l}, p={pval:.3e})", flush=True)

    nom_oracle = max(summary["R0_nom"]["dsal_nom"]["sr"], max(summary["R0_nom"][c]["sr"] for c in ["ours_retime_only", "ours_retime_fwd_hist", "ours_retime_lag_fwd"]))
    gate0 = th.evaluate_gate0_probe(
        nom_oracle,
        {
            "dsal_nom_shift": pooled_shift["dsal_nom"]["sr"],
            "steelman_roboada_idm_shift": pooled_shift["steelman_roboada_idm"]["sr"],
            "ablation_tear_clip_shift": pooled_shift["ablation_tear_clip"]["sr"],
        },
        probe_seeds,
        holdout_seeds,
    )
    print("\nV4_GATE0:", json.dumps(gate0, ensure_ascii=False), flush=True)

    payload = {
        "meta": {
            "idea_id": "NV8-06", "method": "PI-DSAL", "version": "v4_causal_disentangle",
            "tasks": tasks, "probe_seeds": probe_seeds, "holdout_seeds_reserved": holdout_seeds,
            "max_demos": int(args.max_demos), "epochs": int(args.epochs),
            "n_eval_per_task_regime": int(args.n_eval), "elapsed_sec": round(time.time() - t0, 1),
            "fp32": fp, "parity": parity, "t0_checks": t0_checks, "infer_ms": infer_meta,
        },
        "summary_by_regime": summary,
        "pooled_shift": pooled_shift,
        "paired_vs_rivals": paired_vs_tear,
        "gate0": gate0,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "stage0_pi_dsal_v4_results.json"
    th.atomic_write_json_no_bom(out_json, payload)
    print(f"SAVED: {out_json} (elapsed={time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
