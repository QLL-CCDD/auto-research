#!/usr/bin/env python3
"""
NV8-05 Tier-2 Suite-B: Clean Dual-Camera Real RGB 7-Arm x 3 Disjoint Holdout Seeds
===================================================================================
Directly resolves all Tier-2 RGB guardrails from [VERDICT: CLEAN_GO_TIER2]:
  1. Separate Dual-Camera Encoders (`agentview` and `robot0_eye_in_hand` have
     independent SpatialSoftmax ConvNets — NO shared weights across cameras).
  2. 100% Symmetric Clean Protocol across ALL 7 arms:
     - `use_hermite = False` for every arm
     - `use_as_anchor = False` for every 1-step head
     - Strictly gated `da_err = (a_in - y[:,0]) * gate` (40% clean windows untouched)
     - Real MuJoCo `sim.data.xfrc_applied` 100N/8Nm wrench impulses (`R1_xfrc_d2`)
       + compliant dynamics mismatch `kp=80` (`R2_softkp_d2`) + nominal (`R0_nom_d1`)
  3. 7-Arm Steelman Lineup (strict FP32, demos=200, holdout_seeds=[1,2,3] disjoint from probe_seed=0):
     - `rgb_unet1d_flow16_ema`  : 16-NFE 1D-CNN Conditional UNet + FiLM + EMA
     - `rgb_esp_1step_clean`    : 1-Step Energy-Score Policy K=4 (2610.07696 / 2510.12483)
     - `rgb_dsal_clean_gated`   : Faithful DSAL 1st-order action-only ODE (2612.14443)
     - `rgb_pars_clean`         : PARS offline SE(3) perturbation + masked prefix (2609.33049)
     - `rgb_sa_1st_k6_clean`    : Tuned 1st-order SE(3) state-action contraction (k=6.0)
     - `rgb_ours_2nd_naive`     : SA-DSAL 2nd-order zero-drift tube (no visual noise decoupling)
     - `rgb_ours_2nd_decoupled` : Locked primary visuomotor method (SA-DSAL 2nd-order + visual stop-shortcut)
"""
from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.multiprocessing as tmp
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sp_stats

try:
    tmp.set_sharing_strategy("file_system")
except Exception:
    pass

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base
import rgb_visuomotor_duel_v6 as v6
import rgb_full200_esp_v7 as v7
import run_tier2_state_unet_suite as t2s

ARMS_ORDER = [
    "rgb_unet1d_flow16_ema",
    "rgb_esp_1step_clean",
    "rgb_dsal_clean_gated",
    "rgb_pars_clean",
    "rgb_sa_1st_k6_clean",
    "rgb_ours_2nd_naive",
    "rgb_ours_2nd_decoupled",
]
LOCKED_PRIMARY = "rgb_ours_2nd_decoupled"


def _make_cam_cnn(out_per_cam: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.SiLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        nn.Conv2d(64, out_per_cam // 2, 3, stride=1, padding=1),
    )


class SeparateDualCamSpatialSoftmaxEncoder(nn.Module):
    """Independent per-camera SpatialSoftmax ConvNets (agentview & eye_in_hand never share weights)."""
    def __init__(self, out_per_cam: int = 64):
        super().__init__()
        self.av_net = _make_cam_cnn(out_per_cam)
        self.wr_net = _make_cam_cnn(out_per_cam)
        self.proj = nn.Sequential(nn.Linear(out_per_cam * 2, 128), nn.LayerNorm(128), nn.SiLU())

    @staticmethod
    def _spatial_softmax(feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        prob = F.softmax(feat.reshape(B, C, H * W), dim=-1)
        ys = torch.linspace(-1.0, 1.0, H, device=feat.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, W, device=feat.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ex = torch.sum(prob * gx.reshape(1, 1, -1), dim=-1)
        ey = torch.sum(prob * gy.reshape(1, 1, -1), dim=-1)
        return torch.cat([ex, ey], dim=-1)

    def forward(self, av: torch.Tensor, wr: torch.Tensor) -> torch.Tensor:
        f_av = self._spatial_softmax(self.av_net(av))
        f_wr = self._spatial_softmax(self.wr_net(wr))
        return self.proj(torch.cat([f_av, f_wr], dim=-1))


class CleanVisuomotorPolicy(nn.Module):
    def __init__(self, arm: str, proprio_dim: int = 18, act_dim: int = 7, horizon: int = 16):
        super().__init__()
        self.arm = arm
        self.vis_enc = SeparateDualCamSpatialSoftmaxEncoder(out_per_cam=64)
        cond_dim = 128 + proprio_dim
        if arm == "rgb_unet1d_flow16_ema":
            self.head = t2s.ConditionalUnet1DFlowHead(cond_dim, act_dim, horizon, base_ch=96)
        elif arm == "rgb_esp_1step_clean":
            self.head = v7.ESP1StepHead(cond_dim, act_dim, horizon, z_dim=32, hidden=512, depth=3)
        else:
            # Strict clean 1-step continuous solution map (use_as_anchor=False for ALL arms)
            self.head = base.ContinuousDSALHead(
                cond_dim, act_dim, horizon, hidden=512, depth=3, use_as_anchor=False
            )


def train_rgb_task_seed(
    task: str,
    hdf5_path: str,
    cache_path: Path,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    demos, env_args = v6.render_or_load_rgb_demos(hdf5_path, cache_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = v6.calibrate_proprio_se3_gains(demos)
    all_pr = np.concatenate([d["proprio"] for d in demos], axis=0)
    pr_norm = base.Normalizer(all_pr.mean(0), all_pr.std(0))

    H, dt = 16, 0.05
    av_l, wr_l, pr2_l, prev_l, ch_l, mk_l = [], [], [], [], [], []
    for d in demos:
        T = len(d["actions"])
        av, wr, pr, act = d["agentview"], d["wrist"], d["proprio"], d["actions"]
        for t in range(T):
            av_l.append(av[t]); wr_l.append(wr[t])
            pr2_l.append(np.concatenate([pr[max(0, t - 1)], pr[t]], axis=-1))
            prev_l.append(act[t - 1] if t > 0 else np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
            ch = np.zeros((H, 7), dtype=np.float32); mk = np.zeros((H,), dtype=np.float32)
            rem = min(H, T - t)
            ch[:rem] = act[t : t + rem]; mk[:rem] = 1.0
            if rem < H: ch[rem:] = act[T - 1]
            ch_l.append(ch); mk_l.append(mk)

    # Keep uint8 images in CPU/GPU cleanly (200 demos ~30k frames * 2 * 84*84*3 ~1.2GB uint8 -> fits easily on 48GB L40S!)
    t_av = torch.from_numpy(np.stack(av_l)).permute(0, 3, 1, 2).contiguous().to(device)
    t_wr = torch.from_numpy(np.stack(wr_l)).permute(0, 3, 1, 2).contiguous().to(device)
    t_pr2 = torch.from_numpy(np.stack(pr2_l)).to(device)
    t_prev = torch.from_numpy(np.stack(prev_l)).to(device)
    t_ch = torch.from_numpy(np.stack(ch_l)).to(device)
    t_mk = torch.from_numpy(np.stack(mk_l)).to(device)
    N_total = t_pr2.shape[0]

    pr_mean = torch.from_numpy(pr_norm.mean).to(device)
    pr_std = torch.from_numpy(pr_norm.std).to(device)
    def norm_pr(raw2: torch.Tensor) -> torch.Tensor:
        return torch.cat([(raw2[:, :9] - pr_mean) / pr_std, (raw2[:, 9:18] - pr_mean) / pr_std], dim=-1)

    g_p = torch.from_numpy(g_p_np).to(device)
    g_r = torch.from_numpy(g_r_np).to(device)
    taus = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt
    p_perturb, pos_sigma, rot_sigma, act_sigma, omega = 0.60, 0.025, 0.12, 0.25, 6.0
    k_1st = 6.0
    exp_dsal = torch.exp(-6.0 * taus).view(1, H, 1)
    k_dt_exp = (k_1st * dt * torch.exp(-k_1st * taus)).view(1, H, 1)
    exp_k = torch.exp(-k_1st * taus).view(1, H, 1)
    w2_tau_dt_exp = ((omega ** 2) * taus * dt * torch.exp(-omega * taus)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus) * torch.exp(-omega * taus)).view(1, H, 1)
    pars_mask = torch.ones((1, H), device=device, dtype=torch.float32)
    pars_mask[:, :4] = 0.0

    arm_offsets = {a: 6100 + 50 * i for i, a in enumerate(ARMS_ORDER)}
    weights, infer_ms, param_counts = {}, {}, {}

    for arm in ARMS_ORDER:
        torch.manual_seed(seed * 1000 + arm_offsets[arm])
        np.random.seed(seed * 1000 + arm_offsets[arm])
        pol = CleanVisuomotorPolicy(arm).to(device)
        ema_pol = deepcopy(pol).eval() if arm == "rgb_unet1d_flow16_ema" else None
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        step_cnt = 0

        for ep in range(epochs):
            perm = torch.randperm(N_total, device=device)
            for s in range(0, N_total, batch_size):
                idx = perm[s : s + batch_size]
                av = v6.random_shift_batch(t_av[idx].float() / 255.0, pad=4)
                wr = v6.random_shift_batch(t_wr[idx].float() / 255.0, pad=4)
                pr_raw, a_s, y, mk = t_pr2[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = pr_raw.shape[0]
                z_vis = pol.vis_enc(av, wr)

                if arm == "rgb_unet1d_flow16_ema":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    z0 = torch.randn_like(y)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = pol.head(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y, tf)
                    loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm == "rgb_esp_1step_clean":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = pol.head(c_rep, z_k).reshape(B, K, H, 7)
                    loss = v7.energy_score_loss(preds_k, y, mk)
                else:
                    gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
                    loss_mk = mk
                    if arm == "rgb_dsal_clean_gated":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(pr_raw)
                        da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                        y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_dsal * da_err.unsqueeze(1), -1.0, 1.0)
                    elif arm == "rgb_pars_clean":
                        a_in = a_s.clone()
                        pr_in = norm_pr(v6.perturb_proprio_se3(pr_raw, dp, dth, None, g_p, g_r))
                        y_tgt = y.clone()
                        loss_mk = mk * (1.0 - gate + gate * pars_mask)
                    elif arm == "rgb_sa_1st_k6_clean":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        actual_da = a_in[:, :6] - a_s[:, :6]
                        pr_in = norm_pr(v6.perturb_proprio_se3(pr_raw, dp, dth, actual_da, g_p, g_r))
                        da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    else:
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        actual_da = a_in[:, :6] - a_s[:, :6]
                        pr_in = norm_pr(v6.perturb_proprio_se3(pr_raw, dp, dth, actual_da, g_p, g_r))
                        da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        if arm == "rgb_ours_2nd_decoupled":
                            z_vis = z_vis + gate * (0.20 * torch.randn_like(z_vis))
                    cond = torch.cat([z_vis, pr_in], dim=-1)
                    pred = pol.head.forward_taus(cond, a_in, taus.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * loss_mk).sum() / (loss_mk.sum() + 1e-8)

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
                step_cnt += 1
                if ema_pol is not None:
                    decay = min(0.995, (1.0 + step_cnt) / (10.0 + step_cnt))
                    with torch.no_grad():
                        for ep_p, p in zip(ema_pol.parameters(), pol.parameters()):
                            ep_p.mul_(decay).add_(p, alpha=1.0 - decay)
            sched.step()

        eval_pol = (ema_pol if ema_pol is not None else pol).eval()
        av1, wr1 = t_av[:1].float() / 255.0, t_wr[:1].float() / 255.0
        pr1, a1 = norm_pr(t_pr2[:1]), t_prev[:1]
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                c1 = torch.cat([eval_pol.vis_enc(av1, wr1), pr1], dim=-1)
                if arm == "rgb_unet1d_flow16_ema": _ = eval_pol.head.sample(c1, n_steps=16)
                elif arm == "rgb_esp_1step_clean": _ = eval_pol.head.sample_1step(c1)
                else: _ = eval_pol.head.sample_chunk(c1, a1, dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        n_p = sum(p.numel() for p in eval_pol.parameters())
        infer_ms[arm], param_counts[arm] = round(ms, 3), int(n_p)
        weights[arm] = {k: v.detach().cpu() for k, v in eval_pol.state_dict().items()}
        print(f"  [T2-RGB s={seed} {task}] {arm:24s} done in {time.time()-t_st:.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "pr_norm": pr_norm.to_dict(),
        "weights": weights, "gain_meta": gain_meta, "infer_ms": infer_ms, "params": param_counts,
    }


_WRGB: dict[str, Any] = {}


def _init_wrgb(ckpt_path: str) -> None:
    global _WRGB
    os.environ.setdefault("MUJOCO_GL", "egl")
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(1)
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    import robosuite as suite
    pr_norm = base.Normalizer.from_dict(bundle["pr_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=84, camera_widths=84, hard_reset=False,
    )
    env_nom = suite.make(ea["env_name"], **deepcopy(kw))
    soft_kw = deepcopy(kw)
    if "controller_configs" in soft_kw and isinstance(soft_kw["controller_configs"], dict):
        soft_kw["controller_configs"]["kp"] = 80
    env_soft = suite.make(ea["env_name"], **soft_kw)
    bid_nom = env_nom.sim.model.body_name2id("robot0_link7")
    bid_soft = env_soft.sim.model.body_name2id("robot0_link7")
    models = {}
    for arm, sd in bundle["weights"].items():
        pol = CleanVisuomotorPolicy(arm)
        pol.load_state_dict(sd); pol.eval()
        models[arm] = pol
    _WRGB = {"env_nom": env_nom, "env_soft": env_soft, "bid_nom": bid_nom, "bid_soft": bid_soft, "pr_norm": pr_norm, "models": models}


def _eval_wrgb_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime = job["arm"], job["regime"]
    delay_steps, max_steps, init_idx = int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    force_mag = float(job.get("force_mag", 100.0 if regime == "R1_xfrc_d2" else 0.0))
    torque_mag = float(job.get("torque_mag", 8.0 if regime == "R1_xfrc_d2" else 0.0))
    use_soft = bool(job.get("use_soft", regime == "R2_softkp_d2"))
    dt, action_stride = 0.05, 4

    env = _WRGB["env_soft"] if use_soft else _WRGB["env_nom"]
    bid = _WRGB["bid_soft"] if use_soft else _WRGB["bid_nom"]
    pr_norm, pol = _WRGB["pr_norm"], _WRGB["models"][arm]

    np.random.seed(init_idx)
    obs = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    pr0 = v6.extract_proprio_env(obs)
    t0_obs = pr0.copy() if job.get("return_t0_obs", False) else None
    pr_hist = [pr_norm.encode_np(pr0), pr_norm.encode_np(pr0)]
    cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    xfrc_schedule: dict[int, np.ndarray] = {}
    if force_mag > 0.0 or torque_mag > 0.0:
        for t_imp in (20, 55, 90):
            w = np.zeros(6, dtype=np.float64)
            f_dir = disturb_rng.randn(3); f_dir /= np.linalg.norm(f_dir) + 1e-8
            t_dir = disturb_rng.randn(3); t_dir /= np.linalg.norm(t_dir) + 1e-8
            w[:3] = f_dir * force_mag; w[3:6] = t_dir * torque_mag
            xfrc_schedule[t_imp] = w; xfrc_schedule[t_imp + 1] = w

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)

    def _plan(av_np: np.ndarray, wr_np: np.ndarray, pr_cat: np.ndarray, a_s_np: np.ndarray) -> np.ndarray:
        av_t = torch.from_numpy(av_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        wr_t = torch.from_numpy(wr_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        pr_t = torch.from_numpy(pr_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            cond = torch.cat([pol.vis_enc(av_t, wr_t), pr_t], dim=-1)
            if arm == "rgb_unet1d_flow16_ema": ch = pol.head.sample(cond, n_steps=16, generator=gen)[0].numpy()
            elif arm == "rgb_esp_1step_clean": ch = pol.head.sample_1step(cond, generator=gen)[0].numpy()
            else: ch = pol.head.sample_chunk(cond, as_t, dt=dt)[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(cur_av, cur_wr, np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev)
    chunk_ptr = 0; pending = None; pending_ready_t = -1
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None; success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (cur_av.copy(), cur_wr.copy(), np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev.copy())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0; pending = None; pending_ready_t = -1; switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1
        env.sim.data.xfrc_applied[bid, :] = xfrc_schedule[t] if t in xfrc_schedule else 0.0

        obs, reward, done, info = env.step(act)
        exec_acts.append(act.copy()); b_flags.append(switched)
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass
        a_prev = act.copy()
        cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
        pr_hist.append(pr_norm.encode_np(v6.extract_proprio_env(obs)))
        if len(pr_hist) > 4: pr_hist.pop(0)
        if env._check_success(): success = True; break
        if done: break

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
    res = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"],
        "init_state_idx": init_idx, "arm": arm, "regime": regime,
        "success": bool(success), "steps": int(len(exec_acts)),
        "boundary_jerk_p95": round(b_j95, 2), "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=1, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert 0 not in seeds, "G5 violation: probe_seed=0 must remain disjoint from holdout_seeds!"

    regimes = [
        ("R0_nom_d1", 1, 0.0, 0.0, False),
        ("R1_xfrc_d2", 2, 100.0, 8.0, False),
        ("R2_softkp_d2", 2, 0.0, 0.0, True),
    ]
    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 18, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in ARMS_ORDER
    })
    print(f"TIER2_RGB_CLEAN_PARITY_OK: {ARMS_ORDER} | GPU={fp['gpu_name']} | seeds={seeds}", flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval), base_offset=600_000)
    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = {rk: {a: [] for a in ARMS_ORDER} for rk, *_ in regimes}
    t0_obs, infer_meta, param_meta, gain_meta = {}, {}, {}, {}

    for seed in seeds:
        ts = time.time()
        for task in tasks:
            h5_path = str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5")
            c_path = cache_dir / f"{task}_rgb84_d{args.max_demos}.npz"
            ckpt = out_dir / f"t2_rgb_ckpt_{task}_d{args.max_demos}_e{args.epochs}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_rgb_task_seed(task, h5_path, c_path, device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(bundle, ckpt)
            infer_meta[f"{task}_s{seed}"] = bundle["infer_ms"]
            param_meta[task] = bundle["params"]
            gain_meta[task] = bundle["gain_meta"]

            task_specs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            jobs = []
            for rk, d_st, f_m, t_m, u_s in regimes:
                for sp in task_specs:
                    for arm in ARMS_ORDER:
                        jobs.append({
                            "ep_key": sp["ep_key"], "task": task, "train_seed": seed,
                            "init_state_idx": sp["init_state_idx"], "arm": arm, "regime": rk,
                            "delay_steps": d_st, "force_mag": f_m, "torque_mag": t_m, "use_soft": u_s,
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (arm == LOCKED_PRIMARY and sp["init_state_idx"] == task_specs[0]["init_state_idx"]),
                        })

            ctx = multiprocessing.get_context("spawn")
            te = time.time()
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx, initializer=_init_wrgb, initargs=(str(ckpt),)) as ex:
                for r in ex.map(_eval_wrgb_ep, jobs, chunksize=2):
                    if "t0_obs" in r:
                        t0_obs[f"{task}_s{seed}_{r['regime']}"] = np.asarray(r.pop("t0_obs"), dtype=np.float64)
                    res_by_reg[r["regime"]][r["arm"]].append(r)

            print(f"  [T2-RGB EVAL s={seed} {task}] {len(jobs)} eps in {time.time()-te:.1f}s", flush=True)
            for rk, *_ in regimes:
                for arm in ARMS_ORDER:
                    e_sub = [e for e in res_by_reg[rk][arm] if e["task"] == task and e["train_seed"] == seed]
                    sr = 100.0 * sum(1 for e in e_sub if e["success"]) / max(1, len(e_sub))
                    bj = float(np.mean([e["boundary_jerk_p95"] for e in e_sub]))
                    print(f"    [T2-RGB s={seed} {task:9s} {rk:12s}] {arm:24s} | SR={sr:5.1f}% | bJerk95={bj:7.1f}", flush=True)
        print(f"[TIER2-RGB SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s (seed_sec={time.time()-ts:.1f}s)", flush=True)

    t0_rec = {
        f"{t}_s{s}": th.assert_zero_t0_leakage({rk: t0_obs[f"{t}_s{s}_{rk}"] for rk, *_ in regimes}, atol=1e-6)
        for s in seeds for t in tasks
    }
    print("TIER2_RGB_ZERO_T0_OK:", all(v["zero_t0_leakage_verified"] for v in t0_rec.values()), flush=True)

    summary_by_regime, per_task_stratified, cold_water_by_regime = {}, {}, {}
    for rk, *_ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm in ARMS_ORDER:
            eps = amap[arm]
            per_s = [round(100.0 * sum(1 for e in eps if e["train_seed"] == s and e["success"]) / max(1, sum(1 for e in eps if e["train_seed"] == s)), 2) for s in seeds]
            pt = {}
            for t in tasks:
                ts_srs = [round(100.0 * sum(1 for e in eps if e["task"] == t and e["train_seed"] == s and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t and e["train_seed"] == s)), 2) for s in seeds]
                pt[t] = {"sr_mean_pct": round(float(np.mean(ts_srs)), 2), "sr_std_ddof1_pct": round(float(np.std(ts_srs, ddof=1)), 2), "seed_srs": ts_srs}
            stats[arm] = {
                "n": len(eps), "sr_pct": round(float(np.mean(per_s)), 2),
                "seed_std_ddof1_pp": round(float(np.std(per_s, ddof=1)), 2),
                "seed_srs": per_s, "per_task": pt,
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        ours_s = stats[LOCKED_PRIMARY]["seed_srs"]
        seed_cmp = {a: t2s.compute_seed_paired_stats(ours_s, stats[a]["seed_srs"]) for a in ARMS_ORDER if a != LOCKED_PRIMARY}
        summary_by_regime[rk] = {"arms": stats, "seed_paired_vs_ours": seed_cmp}

        per_task_stratified[rk] = {}
        for t in tasks:
            ours_t = [e for e in amap[LOCKED_PRIMARY] if e["task"] == t]
            raw_ps, t_cmp = {}, {}
            for ba in ARMS_ORDER:
                if ba == LOCKED_PRIMARY: continue
                b_t = [e for e in amap[ba] if e["task"] == t]
                mc = th.exact_mcnemar_test([e["success"] for e in ours_t], [e["success"] for e in b_t])
                ci = th.clustered_bootstrap_ci_pp(ours_t, b_t, cluster_key="train_seed")
                raw_ps[ba] = mc["exact_mcnemar_p"]
                t_cmp[ba] = {"mcnemar": mc, "seed_cluster_ci95": ci}
            for kb, hp in th.holm_bonferroni(raw_ps).items():
                t_cmp[kb]["holm_p"] = hp
            per_task_stratified[rk][t] = t_cmp

        cold_water_by_regime[rk] = th.evaluate_arms_and_cold_water(
            arm_episodes=amap,
            ours_key=LOCKED_PRIMARY,
            init_or_vanilla_keys=["rgb_dsal_clean_gated"],
            tuned_baseline_keys=["rgb_unet1d_flow16_ema", "rgb_esp_1step_clean", "rgb_pars_clean", "rgb_sa_1st_k6_clean", "rgb_ours_2nd_naive"],
            veto1_keys=[],
            cluster_key="task",
        )

    payload = {
        "experiment_id": "NV8-05_Tier2_SuiteB_Clean_SeparateDualCam_RGB",
        "locked_primary_method": LOCKED_PRIMARY,
        "protocol": {
            "tasks": tasks, "holdout_seeds": seeds, "disjoint_from_probe_seed_0": True,
            "separate_camera_encoders": True, "symmetric_use_hermite": False,
            "strictly_gated_da_err": True, "real_mujoco_xfrc_applied": True,
            "demos_per_task": int(args.max_demos), "epochs": int(args.epochs),
            "batch_size": int(args.batch_size), "n_eval_per_task_seed": int(args.n_eval),
            "n_total_per_regime": len(tasks) * len(seeds) * int(args.n_eval), "std_ddof": 1,
        },
        "fp32_receipt": fp, "arm_parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "infer_ms": infer_meta, "param_counts": param_meta, "offline_se3_gains": gain_meta,
        "summary_by_regime": summary_by_regime, "per_task_stratified_stats": per_task_stratified,
        "cold_water_by_regime": cold_water_by_regime, "total_elapsed_sec": round(time.time() - t0, 2),
        "episodes_by_regime": res_by_reg,
    }
    th.atomic_write_json_no_bom(Path(args.out_json), payload)
    print(f"[TIER2 SUITE-B RGB SAVED] {args.out_json} | total_elapsed={payload['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
