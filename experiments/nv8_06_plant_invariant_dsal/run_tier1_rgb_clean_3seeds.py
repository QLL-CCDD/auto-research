#!/usr/bin/env python3
"""
NV8-06 (PI-DSAL) Real Dual-Camera RGB Closed-Loop 5-Arm x 3 Holdout Seeds Verification
=======================================================================================
Verifies that Saturation-Preserving Retiming + Forward-Plant History (`ours_retime_fwd_hist`)
transfers cleanly to real dual-camera 84x84 RGB visuomotor closed-loop control
(`agentview` + `robot0_eye_in_hand`, independent per-camera SpatialSoftmax ConvNets)
under severe plant shifts (`R1_load35`, `R2_kp035`, `R3_act045`, `R4_act180`) and nominal (`R0_nom`).

5 Arms (4 trained RGB models + 1 training-free Veto-1 wrapper, strict FP32, holdout_seeds=[1,2,3] disjoint from probe_seed=101):
  1. rgb_dsal_nom                 : Nominal DSAL (2612.14443)
  2. rgb_veto1_hermite_lpf2       : Veto-1 1-step + Hermite/2nd-order LPF on rgb_dsal_nom
  3. rgb_ablation_tear_clip_fh    : Single-variable control (EXACT same fwd_hist, TeAR hard-clip instead of retiming)
  4. rgb_ours_retime_only         : Ablation without consistent forward-plant history
  5. rgb_ours_retime_fwd_hist     : Locked primary PI-DSAL method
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

import h5py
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
import stage0_pi_dsal_probe as p0
import stage0_v4_causal_disentangle as v4
import stage0_v5_fair_2x2_audit as v5

PROPRIO_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
TRAIN_ARMS = [
    "rgb_dsal_nom",
    "rgb_ablation_tear_clip_fh",
    "rgb_ours_retime_only",
    "rgb_ours_retime_fwd_hist",
]
ALL_ARMS = [
    "rgb_dsal_nom",
    "rgb_veto1_hermite_lpf2",
    "rgb_ablation_tear_clip_fh",
    "rgb_ours_retime_only",
    "rgb_ours_retime_fwd_hist",
]
REGIMES = ["R0_nom", "R1_load35", "R2_kp035", "R3_act045", "R4_act180"]
SHIFT_REGIMES = ["R1_load35", "R2_kp035", "R3_act045", "R4_act180"]
LOCKED_PRIMARY = "rgb_ours_retime_fwd_hist"


def extract_proprio_env(obs: dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in PROPRIO_KEYS], axis=0)


def random_shift_batch(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
    B, C, H, W = img.shape
    padded = F.pad(img, (pad, pad, pad, pad), mode="replicate")
    dy = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    dx = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    ys = torch.arange(H, device=img.device).view(1, H, 1) + dy.view(B, 1, 1)
    xs = torch.arange(W, device=img.device).view(1, 1, W) + dx.view(B, 1, 1)
    b_idx = torch.arange(B, device=img.device).view(B, 1, 1)
    return padded.permute(0, 2, 3, 1)[b_idx, ys, xs].permute(0, 3, 1, 2).contiguous()


def _make_cam_cnn(out_per_cam: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.SiLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        nn.Conv2d(64, out_per_cam // 2, 3, stride=1, padding=1),
    )


class SeparateDualCamSpatialSoftmaxEncoder(nn.Module):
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
        return self.proj(torch.cat([self._spatial_softmax(self.av_net(av)), self._spatial_softmax(self.wr_net(wr))], dim=-1))


class RGBPlantInvariantPolicy(nn.Module):
    def __init__(self, proprio_dim: int = 18, hist_len: int = 8, act_dim: int = 7, horizon: int = 16):
        super().__init__()
        self.vis_enc = SeparateDualCamSpatialSoftmaxEncoder(out_per_cam=64)
        self.head = p0.PlantInvariantDSALHead(
            obs_dim=128 + proprio_dim, hist_len=hist_len, act_dim=act_dim, horizon=horizon, hidden=512, plant_dim=64
        )


def load_rgb_demos_from_cache(hdf5_path: str, cache_path: Path, max_demos: int = 200) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    import json
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
    assert cache_path.exists(), f"Missing pre-rendered RGB cache: {cache_path}"
    print(f"[RGB CACHE HIT] {cache_path}", flush=True)
    z = np.load(cache_path, allow_pickle=False)
    n_d = min(int(z["n_demos"]), max_demos)
    demos = [
        {"agentview": z[f"av_{i}"], "wrist": z[f"wr_{i}"], "proprio": z[f"pr_{i}"], "actions": z[f"ac_{i}"]}
        for i in range(n_d)
    ]
    return demos, env_args


def train_rgb_pi_dsal_task_seed(
    task: str,
    hdf5_path: str,
    cache_path: Path,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    demos, env_args = load_rgb_demos_from_cache(hdf5_path, cache_path, max_demos=max_demos)
    all_pr = np.concatenate([d["proprio"] for d in demos], axis=0)
    pr_norm = p0.Normalizer(all_pr.mean(0), all_pr.std(0))

    # Calibrate 6D EEF step gain g_6d from offline demos
    dxs_all, acs_all = [], []
    demo_dxs = []
    for d in demos:
        pr, acts = d["proprio"], d["actions"]
        T = len(acts)
        dx_seq = np.zeros((T, 6), dtype=np.float32)
        for t in range(1, T):
            dx_seq[t] = p0._delta_pose_6d(pr[t - 1, :3], pr[t - 1, 3:7], pr[t, :3], pr[t, 3:7])
        demo_dxs.append(dx_seq)
        dxs_all.append(dx_seq[1:])
        acs_all.append(acts[:-1, :6])
    dx_cat, ac_cat = np.concatenate(dxs_all, 0), np.concatenate(acs_all, 0)
    g_6d = np.clip((np.sum(dx_cat * ac_cat, 0) / (np.sum(ac_cat ** 2, 0) + 1e-12)).astype(np.float32), 0.005, 0.30)

    L, H, H_ext, dt = 8, 16, 40, 0.05
    av_l, wr_l, pr2_l, hdx_l, hac_l, hacp_l, hval_l, fac_l, facp_l, fmk_l = [], [], [], [], [], [], [], [], [], []
    for d, dx_seq in zip(demos, demo_dxs):
        av, wr, pr, acts = d["agentview"], d["wrist"], d["proprio"], d["actions"]
        T = len(acts)
        for t in range(T):
            av_l.append(av[t]); wr_l.append(wr[t])
            pr2_l.append(np.concatenate([pr[max(0, t - 1)], pr[t]], axis=0))
            h_dx = np.zeros((L, 6), dtype=np.float32)
            h_ac = np.zeros((L, 6), dtype=np.float32)
            h_acp = np.zeros((L, 6), dtype=np.float32)
            h_val = np.zeros((L,), dtype=np.float32)
            for j in range(L):
                idx = t - L + j
                if idx >= 0:
                    h_dx[j] = dx_seq[idx + 1] if (idx + 1) < T else 0.0
                    h_ac[j] = acts[idx, :6]
                    h_acp[j] = acts[max(0, idx - 1), :6]
                    h_val[j] = 1.0
            f_ac = np.zeros((H_ext, 7), dtype=np.float32)
            f_acp = np.zeros((H_ext, 6), dtype=np.float32)
            f_mk = np.zeros((H,), dtype=np.float32)
            for k in range(H_ext):
                idx = min(T - 1, t + k)
                f_ac[k] = acts[idx]
                f_acp[k] = acts[max(0, idx - 1), :6]
                if k < H and (t + k) < T:
                    f_mk[k] = 1.0
            hdx_l.append(h_dx); hac_l.append(h_ac); hacp_l.append(h_acp); hval_l.append(h_val)
            fac_l.append(f_ac); facp_l.append(f_acp); fmk_l.append(f_mk)

    t_av = torch.from_numpy(np.stack(av_l)).permute(0, 3, 1, 2).contiguous().to(device)
    t_wr = torch.from_numpy(np.stack(wr_l)).permute(0, 3, 1, 2).contiguous().to(device)
    t_pr2 = torch.from_numpy(np.stack(pr2_l)).to(device)
    t_hdx = torch.from_numpy(np.stack(hdx_l)).to(device)
    t_hac = torch.from_numpy(np.stack(hac_l)).to(device)
    t_hacp = torch.from_numpy(np.stack(hacp_l)).to(device)
    t_hval = torch.from_numpy(np.stack(hval_l)).to(device)
    t_fac = torch.from_numpy(np.stack(fac_l)).to(device)
    t_facp = torch.from_numpy(np.stack(facp_l)).to(device)
    t_fmk = torch.from_numpy(np.stack(fmk_l)).to(device)
    N_total = t_pr2.shape[0]

    pr_mean = torch.from_numpy(np.tile(pr_norm.mean, 2)).to(device)
    pr_std = torch.from_numpy(np.tile(pr_norm.std, 2)).to(device)
    g_t = torch.from_numpy(g_6d).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    arm_offsets = {a: 7100 + 50 * i for i, a in enumerate(TRAIN_ARMS)}
    weights, infer_ms, param_counts = {}, {}, {}

    for arm in TRAIN_ARMS:
        torch.manual_seed(seed * 1000 + arm_offsets[arm])
        np.random.seed(seed * 1000 + arm_offsets[arm])
        pol = RGBPlantInvariantPolicy(proprio_dim=18, hist_len=L, act_dim=7, horizon=H).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        for ep in range(epochs):
            perm = torch.randperm(N_total, device=device)
            for s in range(0, N_total, batch_size):
                idx = perm[s : s + batch_size]
                av = random_shift_batch(t_av[idx].float() / 255.0, pad=4)
                wr = random_shift_batch(t_wr[idx].float() / 255.0, pad=4)
                pr_n = (t_pr2[idx] - pr_mean) / pr_std
                mk = t_fmk[idx]
                B = pr_n.shape[0]

                if arm == "rgb_ablation_tear_clip_fh":
                    hf, a_in, y_tgt, phi_tgt = v5.synth_v5_control_batch(
                        "ablation_tear_clip_fwd_hist",
                        t_hdx[idx], t_hacp[idx], t_hac[idx], t_hval[idx], t_fac[idx], t_facp[idx], g_t, taus_grid, dt=dt,
                    )
                else:
                    v4_arm = arm.replace("rgb_", "")
                    hf, a_in, y_tgt, phi_tgt = v4.synth_v4_batch(
                        v4_arm,
                        t_hdx[idx], t_hacp[idx], t_hac[idx], t_hval[idx], t_fac[idx], t_facp[idx], g_t, taus_grid, dt=dt,
                    )

                z_vis = pol.vis_enc(av, wr)
                obs_in = torch.cat([z_vis, pr_n], dim=-1)
                pred, phi_hat = pol.head.forward_taus(
                    obs_in, a_in, hf, taus_grid.unsqueeze(0).expand(B, -1), dt=dt,
                    zero_plant=(arm == "rgb_dsal_nom"),
                )
                act_loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                phi_loss = 0.0 if arm == "rgb_dsal_nom" else 0.10 * F.mse_loss(phi_hat, phi_tgt)
                loss = act_loss + phi_loss

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
            sched.step()

        pol.eval()
        av1, wr1 = t_av[:1].float() / 255.0, t_wr[:1].float() / 255.0
        pr1 = (t_pr2[:1] - pr_mean) / pr_std
        a1 = torch.zeros((1, 7), device=device, dtype=torch.float32)
        hf1 = torch.zeros((1, L, 19), device=device, dtype=torch.float32)
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                o1 = torch.cat([pol.vis_enc(av1, wr1), pr1], dim=-1)
                _ = pol.head.sample_chunk(o1, a1, hf1, dt=dt, zero_plant=(arm == "rgb_dsal_nom"))
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        n_p = sum(p.numel() for p in pol.parameters())
        infer_ms[arm], param_counts[arm] = round(ms, 3), int(n_p)
        weights[arm] = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
        print(f"  [PI-RGB s={seed} {task}] {arm:28s} done in {time.time()-t_st:.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "pr_norm": pr_norm.to_dict(),
        "g_6d": g_6d.tolist(), "hist_len": L, "weights": weights,
        "infer_ms": infer_ms, "params": param_counts,
    }


_WPI: dict[str, Any] = {}


def _init_wpi(ckpt_path: str) -> None:
    global _WPI
    os.environ.setdefault("MUJOCO_GL", "egl")
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(1)
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    import robosuite as suite
    pr_norm = p0.Normalizer.from_dict(bundle["pr_norm"])
    g_6d = np.asarray(bundle["g_6d"], dtype=np.float64)
    L = int(bundle["hist_len"])
    ea = bundle["env_args"]
    base_kw = deepcopy(ea["env_kwargs"])
    base_kw.update(
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=84, camera_widths=84, hard_reset=False,
    )
    envs, bids = {}, {}
    for kp_tag, kp_sc in (("kp100", 1.0), ("kp035", 0.35)):
        kw = deepcopy(base_kw)
        if kp_sc != 1.0 and "controller_configs" in kw and isinstance(kw["controller_configs"], dict):
            kp0 = kw["controller_configs"].get("kp", 150)
            kw["controller_configs"]["kp"] = [float(x) * kp_sc for x in kp0] if isinstance(kp0, (list, tuple)) else float(kp0) * kp_sc
        env = suite.make(ea["env_name"], **kw)
        envs[kp_tag] = env
        bids[kp_tag] = env.sim.model.body_name2id("robot0_link7")

    models = {}
    for arm, sd in bundle["weights"].items():
        pol = RGBPlantInvariantPolicy(proprio_dim=18, hist_len=L, act_dim=7, horizon=16)
        pol.load_state_dict(sd); pol.eval()
        models[arm] = pol
    _WPI = {"envs": envs, "bids": bids, "pr_norm": pr_norm, "g_6d": g_6d, "hist_len": L, "models": models}


def _eval_wpi_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime = job["arm"], job["regime"]
    init_idx, max_steps = int(job["init_state_idx"]), int(job["max_steps"])
    dt, action_stride, delay_steps = 0.05, 4, 1

    kp_tag = "kp035" if regime == "R2_kp035" else "kp100"
    env, bid = _WPI["envs"][kp_tag], _WPI["bids"][kp_tag]
    pr_norm, g_6d, L = _WPI["pr_norm"], _WPI["g_6d"], _WPI["hist_len"]
    base_arm = "rgb_dsal_nom" if arm == "rgb_veto1_hermite_lpf2" else arm
    pol = _WPI["models"][base_arm]

    fz_bias = -35.0 if regime == "R1_load35" else 0.0
    act_sc = 0.45 if regime == "R3_act045" else (1.80 if regime == "R4_act180" else 1.0)

    np.random.seed(init_idx)
    obs = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    pr0 = extract_proprio_env(obs)
    t0_obs = pr0.copy() if job.get("return_t0_obs", False) else None
    pr_hist = [pr_norm.encode_np(pr0), pr_norm.encode_np(pr0)]
    cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    h_dx = np.zeros((L, 6), dtype=np.float32)
    h_ac = np.zeros((L, 6), dtype=np.float32)
    h_val = np.zeros((L,), dtype=np.float32)
    lpf_y1 = np.zeros(6, dtype=np.float64)
    lpf_y2 = np.zeros(6, dtype=np.float64)

    def _build_hf() -> torch.Tensor:
        return p0.make_hist_features(
            torch.from_numpy(h_dx[None]), torch.from_numpy(h_ac[None]), torch.from_numpy(h_val[None]),
            torch.from_numpy(g_6d.astype(np.float32)),
        )

    def _plan(av_np: np.ndarray, wr_np: np.ndarray, pr_cat: np.ndarray, a_s_np: np.ndarray, hf_t: torch.Tensor) -> np.ndarray:
        av_t = torch.from_numpy(av_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        wr_t = torch.from_numpy(wr_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        pr_t = torch.from_numpy(pr_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            o_t = torch.cat([pol.vis_enc(av_t, wr_t), pr_t], dim=-1)
            ch = pol.head.sample_chunk(o_t, as_t, hf_t, dt=dt, zero_plant=(base_arm == "rgb_dsal_nom"))[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(cur_av, cur_wr, np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev, _build_hf())
    chunk_ptr = 0; pending = None; pending_ready_t = -1
    prev_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    prev_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64).copy()
    exec_acts, b_flags = [], []
    success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (cur_av.copy(), cur_wr.copy(), np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev.copy(), _build_hf())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            new_ch = new_ch[min(delay_steps, len(new_ch) - 1) :]
            if arm == "rgb_veto1_hermite_lpf2":
                a0 = a_prev[:6].astype(np.float64)
                for k_b in range(min(3, len(new_ch))):
                    u = (k_b + 1) / 4.0
                    h00 = 2 * u**3 - 3 * u**2 + 1
                    new_ch[k_b, :6] = np.clip(h00 * a0 + (1.0 - h00) * new_ch[k_b, :6], -1.0, 1.0)
            cur_chunk = new_ch; chunk_ptr = 0; pending = None; pending_ready_t = -1; switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1
        if arm == "rgb_veto1_hermite_lpf2":
            lpf_y1 = 0.65 * act[:6].astype(np.float64) + 0.35 * lpf_y1
            lpf_y2 = 0.65 * lpf_y1 + 0.35 * lpf_y2
            act[:6] = np.clip(lpf_y2, -1.0, 1.0).astype(np.float32)

        a_send = act.copy()
        a_phys = a_send.copy()
        a_phys[:6] = np.clip(a_phys[:6] * act_sc, -1.0, 1.0)
        if fz_bias != 0.0:
            env.sim.data.xfrc_applied[bid, 2] = fz_bias
        else:
            env.sim.data.xfrc_applied[bid, :] = 0.0

        obs, _, done, _ = env.step(a_phys)
        exec_acts.append(a_send.copy()); b_flags.append(switched)

        cur_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        cur_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
        dx_real = p0._delta_pose_6d(prev_pos, prev_quat, cur_pos, cur_quat)
        h_dx[:-1] = h_dx[1:]; h_ac[:-1] = h_ac[1:]; h_val[:-1] = h_val[1:]
        h_dx[-1] = dx_real; h_ac[-1] = a_send[:6]; h_val[-1] = 1.0
        prev_pos, prev_quat = cur_pos.copy(), cur_quat.copy()
        a_prev = a_send.copy()
        cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
        pr_hist.append(pr_norm.encode_np(extract_proprio_env(obs)))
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
    res = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"],
        "init_state_idx": init_idx, "arm": arm, "regime": regime,
        "success": bool(success), "steps": int(len(exec_acts)), "boundary_jerk_p95": round(b_j95, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def compute_seed_paired_stats(ours_s: list[float], base_s: list[float]) -> dict[str, Any]:
    diff = np.asarray(ours_s, dtype=np.float64) - np.asarray(base_s, dtype=np.float64)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    wins = int(np.sum(diff > 0))
    if len(diff) > 1 and std_d > 1e-12:
        t_stat, p_val = sp_stats.ttest_rel(ours_s, base_s)
        t_stat, p_val = float(t_stat), float(p_val)
    else:
        t_stat, p_val = (float("inf") if mean_d > 0 else 0.0), (0.0 if abs(mean_d) > 1e-12 else 1.0)
    return {
        "delta_mean_pp": round(mean_d, 2), "delta_std_ddof1_pp": round(std_d, 2),
        "seed_wins": wins, "n_seeds": len(diff),
        "paired_t_stat": round(t_stat, 4) if math.isfinite(t_stat) else None, "paired_t_p": round(p_val, 6),
    }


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
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=1, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert 101 not in seeds, "G5 violation: probe_seed=101 must remain disjoint!"

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 18, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in ALL_ARMS
    })
    print(f"NV8_06_RGB_PARITY_OK: {ALL_ARMS} | GPU={fp['gpu_name']} | seeds={seeds}", flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval), base_offset=700_000)
    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = {rk: {a: [] for a in ALL_ARMS} for rk in REGIMES}
    t0_obs, infer_meta, param_meta = {}, {}, {}

    for seed in seeds:
        ts = time.time()
        for task in tasks:
            h5_path = str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5")
            c_path = cache_dir / f"{task}_rgb84_d{args.max_demos}.npz"
            ckpt = out_dir / f"nv8_06_rgb_ckpt_{task}_d{args.max_demos}_e{args.epochs}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_rgb_pi_dsal_task_seed(task, h5_path, c_path, device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(bundle, ckpt)
            infer_meta[f"{task}_s{seed}"] = bundle["infer_ms"]
            param_meta[task] = bundle["params"]

            task_specs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            jobs = [
                {
                    "ep_key": sp["ep_key"], "task": task, "train_seed": seed,
                    "init_state_idx": sp["init_state_idx"], "arm": arm, "regime": rk,
                    "max_steps": int(args.max_steps),
                    "return_t0_obs": (arm == LOCKED_PRIMARY and sp["init_state_idx"] == task_specs[0]["init_state_idx"]),
                }
                for rk in REGIMES for sp in task_specs for arm in ALL_ARMS
            ]
            ctx = multiprocessing.get_context("spawn")
            te = time.time()
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx, initializer=_init_wpi, initargs=(str(ckpt),)) as ex:
                for r in ex.map(_eval_wpi_ep, jobs, chunksize=2):
                    if "t0_obs" in r:
                        t0_obs[f"{task}_s{seed}_{r['regime']}"] = np.asarray(r.pop("t0_obs"), dtype=np.float64)
                    res_by_reg[r["regime"]][r["arm"]].append(r)

            print(f"  [PI-RGB EVAL s={seed} {task}] {len(jobs)} eps in {time.time()-te:.1f}s", flush=True)
            for rk in REGIMES:
                o_e = [e for e in res_by_reg[rk][LOCKED_PRIMARY] if e["task"] == task and e["train_seed"] == seed]
                t_e = [e for e in res_by_reg[rk]["rgb_ablation_tear_clip_fh"] if e["task"] == task and e["train_seed"] == seed]
                d_e = [e for e in res_by_reg[rk]["rgb_dsal_nom"] if e["task"] == task and e["train_seed"] == seed]
                print(
                    f"    [PI-RGB s={seed} {task:9s} {rk:9s}] ours={100*np.mean([e['success'] for e in o_e]):5.1f}% "
                    f"| tear_fh={100*np.mean([e['success'] for e in t_e]):5.1f}% "
                    f"| dsal={100*np.mean([e['success'] for e in d_e]):5.1f}%",
                    flush=True,
                )
        print(f"[NV8-06 RGB SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s (seed_sec={time.time()-ts:.1f}s)", flush=True)

    t0_rec = {
        f"{t}_s{s}": th.assert_zero_t0_leakage({rk: t0_obs[f"{t}_s{s}_{rk}"] for rk in REGIMES}, atol=1e-6)
        for s in seeds for t in tasks
    }
    print("NV8_06_RGB_ZERO_T0_OK:", all(v["zero_t0_leakage_verified"] for v in t0_rec.values()), flush=True)

    def summarize(amap: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        stats = {}
        for arm in ALL_ARMS:
            eps = amap[arm]
            per_s = [round(100.0 * float(np.mean([e["success"] for e in eps if e["train_seed"] == s])), 2) for s in seeds]
            pt = {
                t: {
                    "sr_mean_pct": round(float(np.mean([100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t and e["train_seed"] == s])) for s in seeds])), 2),
                    "seed_srs": [round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t and e["train_seed"] == s])), 2) for s in seeds],
                }
                for t in tasks
            }
            stats[arm] = {
                "n": len(eps), "sr_pct": round(float(np.mean(per_s)), 2),
                "seed_std_ddof1_pp": round(float(np.std(per_s, ddof=1)), 2),
                "seed_srs": per_s, "per_task": pt,
                "b_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 1),
            }
        ours_s = stats[LOCKED_PRIMARY]["seed_srs"]
        seed_p = {a: compute_seed_paired_stats(ours_s, stats[a]["seed_srs"]) for a in ALL_ARMS if a != LOCKED_PRIMARY}
        o_map = {(e["regime"], e["ep_key"]): int(e["success"]) for e in amap[LOCKED_PRIMARY]}
        keys = sorted(o_map.keys())
        mc_map, raw_ps = {}, {}
        for a in ALL_ARMS:
            if a == LOCKED_PRIMARY: continue
            r_map = {(e["regime"], e["ep_key"]): int(e["success"]) for e in amap[a]}
            mc = th.exact_mcnemar_test([o_map[k] for k in keys], [r_map[k] for k in keys])
            raw_ps[a] = mc["exact_mcnemar_p"]; mc_map[a] = mc
        for a, hp in th.holm_bonferroni(raw_ps).items():
            mc_map[a]["holm_p"] = hp
        return {"arms": stats, "seed_paired_vs_ours": seed_p, "mcnemar_vs_ours": mc_map}

    summary_by_regime = {rk: summarize(res_by_reg[rk]) for rk in REGIMES}
    pooled_eps = {a: [e for rk in SHIFT_REGIMES for e in res_by_reg[rk][a]] for a in ALL_ARMS}
    pooled_summary = summarize(pooled_eps)
    cold_water = th.evaluate_arms_and_cold_water(
        arm_episodes=pooled_eps, ours_key=LOCKED_PRIMARY,
        init_or_vanilla_keys=["rgb_dsal_nom"],
        tuned_baseline_keys=["rgb_ablation_tear_clip_fh", "rgb_ours_retime_only"],
        veto1_keys=["rgb_veto1_hermite_lpf2"], cluster_key="train_seed",
    )

    payload = {
        "experiment_id": "NV8-06_PI_DSAL_RealDualCamRGB_5Arm_3HoldoutSeeds",
        "locked_primary_method": LOCKED_PRIMARY,
        "protocol": {
            "tasks": tasks, "holdout_seeds": seeds, "disjoint_from_probe_seed_101": True,
            "separate_camera_encoders": True, "demos_per_task": int(args.max_demos),
            "epochs": int(args.epochs), "n_eval_per_task_seed": int(args.n_eval),
            "n_pooled_shift": len(SHIFT_REGIMES) * len(tasks) * len(seeds) * int(args.n_eval), "std_ddof": 1,
        },
        "fp32_receipt": fp, "arm_parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "infer_ms": infer_meta, "param_counts": param_meta,
        "summary_by_regime": summary_by_regime, "pooled_shift_summary": pooled_summary,
        "cold_water_pooled_shift": cold_water, "total_elapsed_sec": round(time.time() - t0, 2),
        "episodes_by_regime": res_by_reg,
    }
    th.atomic_write_json_no_bom(Path(args.out_json), payload)
    print(f"[NV8-06 RGB SAVED] {args.out_json} | total_elapsed={payload['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
