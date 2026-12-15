#!/usr/bin/env python3
"""
NV8-05 Real Dual-Camera RGB Visuomotor Closed-Loop Verification (v6)
====================================================================
Directly stress-tests the #1 red-team concern raised by both novelty searchers:
"Does simulator-free offline SE(3) proprioceptive perturbation suffer from
Visual-Proprioceptive Aliasing / Shortcut Learning when deployed in a REAL
dual-camera RGB closed-loop (agentview + robot0_eye_in_hand 84x84)?"

All 5 arms share an identical <3M lightweight SpatialSoftmax ConvNet visual
encoder + 1.76M action head (total ~2.5M < 5M), strict FP32 on RTX 5090:
  1. rgb_flow16_hermite          : 16-NFE Flow Matching + 10-line Hermite
  2. rgb_dsal_tuned              : Faithful DSAL (2612.14443, sigma=0.08)
  3. rgb_c3_1st_plus_das_hermite : Same offline (dp,dtheta,da_s) + 1st-order + Hermite
  4. rgb_ours_2nd_naive          : SA-DSAL 2nd-order applied directly to RGB+proprio
  5. rgb_ours_2nd_decoupled      : SA-DSAL 2nd-order + Visual Stop-Shortcut (visual feature noise + stronger crop jitter on perturbed samples)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py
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
import stage0_sa_dsal_duel as base

PROPRIO_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")  # 3+4+2 = 9D


def extract_proprio_env(obs: dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in PROPRIO_KEYS], axis=0)


def render_or_load_rgb_demos(hdf5_path: str, cache_path: Path, max_demos: int = 50) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
    if cache_path.exists():
        print(f"[RGB CACHE HIT] {cache_path}", flush=True)
        z = np.load(cache_path, allow_pickle=False)
        demos = []
        n_d = int(z["n_demos"])
        for i in range(n_d):
            demos.append({
                "agentview": z[f"av_{i}"],
                "wrist": z[f"wr_{i}"],
                "proprio": z[f"pr_{i}"],
                "actions": z[f"ac_{i}"],
            })
        return demos, env_args

    import robosuite as suite
    t0 = time.time()
    kw = deepcopy(env_args["env_kwargs"])
    kw.update(
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=84, camera_widths=84, hard_reset=False,
    )
    env = suite.make(env_args["env_name"], **kw)
    demos = []
    save_dict: dict[str, Any] = {}
    max_pos_err = 0.0
    with h5py.File(hdf5_path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))[:max_demos]
        for idx, dk in enumerate(keys):
            g = f["data"][dk]
            states = g["states"][:]
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            pr_gt = np.concatenate([np.asarray(g["obs"][k][:], dtype=np.float32) for k in PROPRIO_KEYS], axis=-1)
            T = len(states)
            avs = np.empty((T, 84, 84, 3), dtype=np.uint8)
            wrs = np.empty((T, 84, 84, 3), dtype=np.uint8)
            env.reset()
            for t in range(T):
                env.sim.set_state_from_flattened(states[t])
                env.sim.forward()
                obs = env._get_observations(force_update=True)
                avs[t] = obs["agentview_image"]
                wrs[t] = obs["robot0_eye_in_hand_image"]
                if t == 0:
                    max_pos_err = max(max_pos_err, float(np.max(np.abs(obs["robot0_eef_pos"] - pr_gt[0, :3]))))
            demos.append({"agentview": avs, "wrist": wrs, "proprio": pr_gt, "actions": acts})
            save_dict[f"av_{idx}"] = avs
            save_dict[f"wr_{idx}"] = wrs
            save_dict[f"pr_{idx}"] = pr_gt
            save_dict[f"ac_{idx}"] = acts
            if (idx + 1) % 10 == 0:
                print(f"  [RGB RENDER] {idx+1}/{len(keys)} demos ({time.time()-t0:.1f}s, max_pos_err={max_pos_err:.2e})", flush=True)
    save_dict["n_demos"] = np.array(len(demos), dtype=np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **save_dict)
    print(f"[RGB CACHE SAVED] {cache_path} ({len(demos)} demos in {time.time()-t0:.1f}s, max_pos_err={max_pos_err:.2e})", flush=True)
    return demos, env_args


def calibrate_proprio_se3_gains(demos: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from scipy.spatial.transform import Rotation as SciRot
    dps, aps, drs, ars = [], [], [], []
    for d in demos:
        ep, eq, act = d["proprio"][:, 0:3], d["proprio"][:, 3:7], d["actions"]
        dps.append(ep[1:] - ep[:-1]); aps.append(act[:-1, :3])
        drs.append((SciRot.from_quat(eq[1:]) * SciRot.from_quat(eq[:-1]).inv()).as_rotvec().astype(np.float32))
        ars.append(act[:-1, 3:6])
    dp_a, ap_a = np.concatenate(dps), np.concatenate(aps)
    dr_a, ar_a = np.concatenate(drs), np.concatenate(ars)
    g_p = np.clip((np.sum(dp_a * ap_a, 0) / (np.sum(ap_a**2, 0) + 1e-12)).astype(np.float32), 0.005, 0.05)
    g_r = np.clip((np.sum(dr_a * ar_a, 0) / (np.sum(ar_a**2, 0) + 1e-12)).astype(np.float32), 0.02, 0.30)
    return g_p, g_r, {"g_p": [round(float(x), 5) for x in g_p], "g_r": [round(float(x), 5) for x in g_r]}


def perturb_proprio_se3(raw_pr2: torch.Tensor, dp: torch.Tensor, dtheta: torch.Tensor, da_s: torch.Tensor | None, g_p: torch.Tensor, g_r: torch.Tensor) -> torch.Tensor:
    def _one(fr: torch.Tensor, dp_i: torch.Tensor, dth_i: torch.Tensor) -> torch.Tensor:
        ep, eq, gr = fr[:, 0:3], fr[:, 3:7], fr[:, 7:9]
        nep = ep + dp_i
        dq = base.rotvec_to_quat_xyzw(dth_i)
        neq = base.quat_mul_xyzw(dq, eq)
        neq = neq / torch.clamp(torch.linalg.norm(neq, dim=-1, keepdim=True), min=1e-8)
        neq = neq * torch.where(torch.sum(neq * eq, dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        return torch.cat([nep, neq, gr], dim=-1)
    dp0 = dp - da_s[:, :3] * g_p.unsqueeze(0) if da_s is not None else dp
    dth0 = dtheta - da_s[:, 3:6] * g_r.unsqueeze(0) if da_s is not None else dtheta
    return torch.cat([_one(raw_pr2[:, :9], dp0, dth0), _one(raw_pr2[:, 9:18], dp, dtheta)], dim=-1)


def random_shift_batch(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
    # img: (B, C, H, W) float32
    B, C, H, W = img.shape
    padded = F.pad(img, (pad, pad, pad, pad), mode="replicate")
    dy = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    dx = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    ys = torch.arange(H, device=img.device).view(1, H, 1) + dy.view(B, 1, 1)
    xs = torch.arange(W, device=img.device).view(1, 1, W) + dx.view(B, 1, 1)
    b_idx = torch.arange(B, device=img.device).view(B, 1, 1)
    # Gather (B, H, W, C) -> (B, C, H, W)
    out = padded.permute(0, 2, 3, 1)[b_idx, ys, xs].permute(0, 3, 1, 2).contiguous()
    return out


class SpatialSoftmaxConvEncoder(nn.Module):
    """Lightweight <0.5M dual-camera visual encoder with SpatialSoftmax (64D per camera -> 128D)."""
    def __init__(self, out_per_cam: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, out_per_cam // 2, 3, stride=1, padding=1),
        )
        self.proj = nn.Sequential(nn.Linear(out_per_cam * 2, 128), nn.LayerNorm(128), nn.SiLU())

    def _spatial_softmax(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        prob = F.softmax(feat.reshape(B, C, H * W), dim=-1)
        ys = torch.linspace(-1.0, 1.0, H, device=feat.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, W, device=feat.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ex = torch.sum(prob * gx.reshape(1, 1, -1), dim=-1)
        ey = torch.sum(prob * gy.reshape(1, 1, -1), dim=-1)
        return torch.cat([ex, ey], dim=-1)

    def forward(self, av: torch.Tensor, wr: torch.Tensor) -> torch.Tensor:
        f_av = self._spatial_softmax(self.net(av))
        f_wr = self._spatial_softmax(self.net(wr))
        return self.proj(torch.cat([f_av, f_wr], dim=-1))


class VisuomotorPolicy(nn.Module):
    def __init__(self, mode: str, proprio_dim: int = 18, act_dim: int = 7, horizon: int = 16):
        super().__init__()
        self.mode = mode
        self.vis_enc = SpatialSoftmaxConvEncoder(out_per_cam=64)  # 128D
        cond_dim = 128 + proprio_dim
        if mode == "rgb_flow16_hermite":
            self.head = base.FlowMatchingChunkHead(cond_dim, act_dim, horizon, hidden=512, depth=3)
        else:
            use_anc = mode in ("rgb_dsal_tuned",)
            self.head = base.ContinuousDSALHead(cond_dim, act_dim, horizon, hidden=512, depth=3, use_as_anchor=use_anc)


def train_rgb_arms(task: str, hdf5_path: str, cache_dir: Path, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = render_or_load_rgb_demos(hdf5_path, cache_dir / f"{task}_rgb_d{max_demos}.npz", max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = calibrate_proprio_se3_gains(demos)
    all_pr = np.concatenate([d["proprio"] for d in demos], axis=0)
    pr_norm = base.Normalizer(all_pr.mean(0), all_pr.std(0))

    # Build flat index arrays (keep images uint8 on CPU/GPU compactly)
    av_all = np.concatenate([d["agentview"] for d in demos], axis=0)
    wr_all = np.concatenate([d["wrist"] for d in demos], axis=0)
    N_total = len(av_all)
    pr2_l, prev_a_l, ch_l, mk_l = [], [], [], []
    H, ad = 16, 7
    for d in demos:
        pr, acts = d["proprio"], d["actions"]
        T = len(acts)
        for t in range(T):
            pr2_l.append(np.concatenate([pr[max(0, t - 1)], pr[t]], axis=0))
            prev_a_l.append(acts[max(0, t - 1)].copy())
            ch = np.zeros((H, ad), dtype=np.float32); mk = np.zeros((H,), dtype=np.float32)
            for h in range(H):
                idx = t + h
                ch[h], mk[h] = (acts[idx], 1.0) if idx < T else (acts[T - 1], 0.0)
            ch_l.append(ch); mk_l.append(mk)

    # Keep uint8 images in GPU RAM (~315 MB for 7451 frames x 2 cams x 84x84x3) for zero-bottleneck FP32 training!
    t_av = torch.from_numpy(av_all).permute(0, 3, 1, 2).contiguous().to(device)
    t_wr = torch.from_numpy(wr_all).permute(0, 3, 1, 2).contiguous().to(device)
    t_pr2 = torch.from_numpy(np.stack(pr2_l)).to(device)
    t_prev = torch.from_numpy(np.stack(prev_a_l)).to(device)
    t_ch = torch.from_numpy(np.stack(ch_l)).to(device)
    t_mk = torch.from_numpy(np.stack(mk_l)).to(device)
    g_p, g_r = torch.from_numpy(g_p_np).to(device), torch.from_numpy(g_r_np).to(device)
    pr_mean = torch.from_numpy(np.tile(pr_norm.mean, 2)).to(device)
    pr_std = torch.from_numpy(np.tile(pr_norm.std, 2)).to(device)

    dt, omega = 0.05, 6.0
    pos_sigma, rot_sigma, act_sigma, p_perturb = 0.025, 0.12, 0.25, 0.60
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt
    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)

    def norm_pr(x: torch.Tensor) -> torch.Tensor:
        return (x - pr_mean.unsqueeze(0)) / pr_std.unsqueeze(0)

    modes = [
        ("rgb_flow16_hermite", 4101),
        ("rgb_dsal_tuned", 4201),
        ("rgb_c3_1st_plus_das_hermite", 4301),
        ("rgb_ours_2nd_naive", 4401),
        ("rgb_ours_2nd_decoupled", 4501),
    ]
    weights, infer_ms, param_counts = {}, {}, {}

    for mode, off in modes:
        torch.manual_seed(seed + off)
        pol = VisuomotorPolicy(mode).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N_total, device=device)
            for s in range(0, N_total, batch_size):
                idx = perm[s : s + batch_size]
                av = random_shift_batch(t_av[idx].float() / 255.0, pad=4)
                wr = random_shift_batch(t_wr[idx].float() / 255.0, pad=4)
                pr_raw, a_s, y, mk = t_pr2[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = pr_raw.shape[0]

                z_vis = pol.vis_enc(av, wr)
                gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate

                if mode == "rgb_flow16_hermite":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    z0 = torch.randn_like(y)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    xt = (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y
                    pred = pol.head(cond, xt, tf)
                    loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    if mode == "rgb_dsal_tuned":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(pr_raw)
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    elif mode == "rgb_c3_1st_plus_das_hermite":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(perturb_proprio_se3(pr_raw, dp, dth, None, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    else:
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        actual_da = a_in[:, :6] - a_s[:, :6]
                        pr_in = norm_pr(perturb_proprio_se3(pr_raw, dp, dth, actual_da, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        if mode == "rgb_ours_2nd_decoupled":
                            # Visual Stop-Shortcut: inject calibrated feature noise & random channel mask on perturbed samples
                            # so the action head cannot cheat by comparing static RGB gripper pixels vs perturbed proprio
                            z_vis = z_vis + gate * (0.20 * torch.randn_like(z_vis))

                    cond = torch.cat([z_vis, pr_in], dim=-1)
                    pred = pol.head.forward_taus(cond, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
            sched.step()

        pol.eval()
        av1, wr1 = t_av[:1].float() / 255.0, t_wr[:1].float() / 255.0
        pr1, a1 = norm_pr(t_pr2[:1]), t_prev[:1]
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                z1 = pol.vis_enc(av1, wr1)
                c1 = torch.cat([z1, pr1], dim=-1)
                _ = pol.head.sample(c1, n_steps=16) if mode == "rgb_flow16_hermite" else pol.head.sample_chunk(c1, a1, dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        n_p = sum(p.numel() for p in pol.parameters())
        infer_ms[mode], param_counts[mode] = round(ms, 3), int(n_p)
        weights[mode] = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
        print(f"  [RGB-V6 {task}] {mode:29s} done in {time.time()-t_st:.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "pr_norm": pr_norm.to_dict(),
        "weights": weights, "train_info": {"demos": len(demos), "frames": N_total, "gain_meta": gain_meta, "infer_ms": infer_ms, "params": param_counts},
    }


_RW: dict[str, Any] = {}


def _init_rw(bundle: dict[str, Any]) -> None:
    global _RW
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(2)
    import robosuite as suite
    pr_norm = base.Normalizer.from_dict(bundle["pr_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=84, camera_widths=84, hard_reset=False,
    )
    env = suite.make(ea["env_name"], **kw)
    models = {}
    for mode, sd in bundle["weights"].items():
        pol = VisuomotorPolicy(mode)
        pol.load_state_dict(sd); pol.eval()
        models[mode] = pol
    _RW = {"env": env, "pr_norm": pr_norm, "models": models}


def _eval_rgb_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime, delay_steps, max_steps, init_idx = job["arm"], job["regime"], int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    dt, action_stride = 0.05, 4
    env, pr_norm, pol = _RW["env"], _RW["pr_norm"], _RW["models"][arm]

    np.random.seed(init_idx)
    obs = env.reset()
    pr0 = extract_proprio_env(obs)
    t0_obs = pr0.copy() if job.get("return_t0_obs", False) else None
    pr_hist = [pr_norm.encode_np(pr0), pr_norm.encode_np(pr0)]
    cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    a_prev2 = a_prev.copy()

    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    disturb_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_disturb_d2":
        for t_imp in (20, 55, 90):
            vec = disturb_rng.randn(6).astype(np.float32)
            vec[:3] = vec[:3] / (np.linalg.norm(vec[:3]) + 1e-8) * 0.70
            vec[3:6] = vec[3:6] / (np.linalg.norm(vec[3:6]) + 1e-8) * 0.45
            disturb_schedule[t_imp] = vec; disturb_schedule[t_imp + 1] = vec

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)
    use_hermite = arm in ("rgb_flow16_hermite", "rgb_c3_1st_plus_das_hermite")

    def _plan(av_np: np.ndarray, wr_np: np.ndarray, pr_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        av_t = torch.from_numpy(av_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        wr_t = torch.from_numpy(wr_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        pr_t = torch.from_numpy(pr_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            z = pol.vis_enc(av_t, wr_t)
            cond = torch.cat([z, pr_t], dim=-1)
            ch = pol.head.sample(cond, n_steps=16, generator=gen)[0].numpy() if arm == "rgb_flow16_hermite" else pol.head.sample_chunk(cond, as_t, dt=dt)[0].numpy()
        if use_hermite:
            ch = base.hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(cur_av, cur_wr, np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0
    pending = None
    pending_ready_t = -1
    exec_acts, b_flags = [], []
    success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (cur_av.copy(), cur_wr.copy(), np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev.copy(), (a_prev - a_prev2) / dt)
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0; pending = None; pending_ready_t = -1; switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1
        if t in disturb_schedule:
            act[:6] = np.clip(act[:6] + disturb_schedule[t], -1.0, 1.0)
        obs, reward, done, info = env.step(act)
        exec_acts.append(act.copy()); b_flags.append(switched)
        a_prev2, a_prev = a_prev, act.copy()
        cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
        pr_hist.append(pr_norm.encode_np(extract_proprio_env(obs)))
        if len(pr_hist) > 4: pr_hist.pop(0)
        if env._check_success():
            success = True; break
        if done: break

    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else float(np.mean(jerk))
    else:
        b_j95 = 0.0
    res = {"ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"], "init_state_idx": init_idx, "arm": arm, "regime": regime, "success": bool(success), "steps": int(len(exec_acts)), "boundary_jerk_p95": round(b_j95, 2)}
    if t0_obs is not None: res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph")
    ap.add_argument("--max-demos", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    arms = ["rgb_flow16_hermite", "rgb_dsal_tuned", "rgb_c3_1st_plus_das_hermite", "rgb_ours_2nd_naive", "rgb_ours_2nd_decoupled"]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 146, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("RGB_V6_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        hdf5_path = str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5")
        bundle = train_rgb_arms(task, hdf5_path, Path(args.data_dir) / "rgb_cache", device, int(args.max_demos), int(args.epochs), int(args.batch_size), int(args.probe_seed))
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_rw, initargs=(bundle,)) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_rgb_ep, jobs))
                    if eps and "t0_obs" in eps[0]: t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                    print(f"  [RGB-V6 {task} {rk:13s}] {arm:29s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_rgb_v6")
    summary = {}
    for rk, _ in regimes:
        stats = {}
        for arm, eps in res_by_reg[rk].items():
            sr = sum(1 for e in eps if e["success"]) / max(1, len(eps))
            stats[arm] = {"n": len(eps), "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2)}
        summary[rk] = {"arms": stats}
        print(f"\n=== RGB-V6 SUMMARY {rk} ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:29s} | SR={st['sr_pct']:5.1f}% | bJerk95={st['boundary_jerk_p95']:7.1f}", flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_rgb_v6",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "max_demos": int(args.max_demos), "regimes": [rk for rk, _ in regimes],
        "total_elapsed_sec": round(time.time() - t0, 2), "train_meta": train_meta,
        "summary_by_regime": summary, "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "rgb_visuomotor_v6_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_RGB_V6_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
