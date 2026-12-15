#!/usr/bin/env python3
"""
NV8-05 Real Dual-Camera RGB Full-Data (demos=200) 6-Arm Main Table Duel (v7)
============================================================================
Full-data (200 demos) real dual-camera RGB (agentview + robot0_eye_in_hand 84x84)
on Square-PH + Can-PH (n=100 per regime, strict FP32 on RTX 5090), eliminating
any LOW_BASE concern and directly confronting ESP / Energy Policy (2510.12483 / 2610.07696):
  1. rgb_flow16_hermite          : 16-NFE Flow Matching + 10-line Hermite
  2. rgb_esp_1step_hermite       : ESP / Energy Policy (K=4 Energy Score 1-step) + Hermite
  3. rgb_dsal_tuned              : Faithful DSAL (2612.14443, sigma=0.08)
  4. rgb_c3_1st_plus_das_hermite : Offline (dp,dtheta,da_s) + 1st-order + Hermite
  5. rgb_ours_2nd_naive          : SA-DSAL 2nd-order naive RGB
  6. rgb_ours_2nd_decoupled      : SA-DSAL 2nd-order + Visual Stop-Shortcut
"""
from __future__ import annotations

import argparse
import multiprocessing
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
import stage0_sa_dsal_duel as base
import rgb_visuomotor_duel_v6 as v6


class ESP1StepHead(nn.Module):
    """Faithful teacher-free 1-step Energy-Score Policy (arXiv:2510.12483 / 2610.07696)."""
    def __init__(self, cond_dim: int, act_dim: int = 7, horizon: int = 16, z_dim: int = 32, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon, self.act_dim, self.z_dim = horizon, act_dim, z_dim
        self.in_proj = nn.Linear(cond_dim + z_dim, hidden)
        self.blocks = nn.ModuleList([base.ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, cond: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B = cond.shape[0]
        h = F.silu(self.in_proj(torch.cat([cond, z], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample_1step(self, cond: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        z = torch.randn((cond.shape[0], self.z_dim), device=cond.device, dtype=torch.float32, generator=generator)
        return torch.clamp(self.forward(cond, z), -1.0, 1.0)


def energy_score_loss(preds_k: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # preds_k: (B, K, H, D), target: (B, H, D), mask: (B, H)
    B, K, H, D = preds_k.shape
    w = mask.view(B, 1, H, 1)
    diff_t = (preds_k - target.unsqueeze(1)) * w
    term1 = torch.sqrt(torch.sum(diff_t * diff_t, dim=(-2, -1)) + 1e-6).mean(dim=1)
    # Pairwise repulsion among K samples
    p_i = preds_k.unsqueeze(2) * w.unsqueeze(2)
    p_j = preds_k.unsqueeze(1) * w.unsqueeze(2)
    dist_ij = torch.sqrt(torch.sum((p_i - p_j) ** 2, dim=(-2, -1)) + 1e-6)
    eye = torch.eye(K, device=preds_k.device, dtype=torch.bool).unsqueeze(0)
    term2 = dist_ij.masked_fill(eye, 0.0).sum(dim=(1, 2)) / (2.0 * K * max(1, K - 1))
    return (term1 - term2).mean()


class VisuomotorPolicyV7(nn.Module):
    def __init__(self, mode: str, proprio_dim: int = 18, act_dim: int = 7, horizon: int = 16):
        super().__init__()
        self.mode = mode
        self.vis_enc = v6.SpatialSoftmaxConvEncoder(out_per_cam=64)
        cond_dim = 128 + proprio_dim
        if mode == "rgb_flow16_hermite":
            self.head = base.FlowMatchingChunkHead(cond_dim, act_dim, horizon, hidden=512, depth=3)
        elif mode == "rgb_esp_1step_hermite":
            self.head = ESP1StepHead(cond_dim, act_dim, horizon, z_dim=32, hidden=512, depth=3)
        else:
            use_anc = mode in ("rgb_dsal_tuned",)
            self.head = base.ContinuousDSALHead(cond_dim, act_dim, horizon, hidden=512, depth=3, use_as_anchor=use_anc)


def train_v7_task(task: str, hdf5_path: str, cache_dir: Path, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = v6.render_or_load_rgb_demos(hdf5_path, cache_dir / f"{task}_rgb_d{max_demos}.npz", max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = v6.calibrate_proprio_se3_gains(demos)
    all_pr = np.concatenate([d["proprio"] for d in demos], axis=0)
    pr_norm = base.Normalizer(all_pr.mean(0), all_pr.std(0))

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
        ("rgb_flow16_hermite", 5101),
        ("rgb_esp_1step_hermite", 5151),
        ("rgb_dsal_tuned", 5201),
        ("rgb_c3_1st_plus_das_hermite", 5301),
        ("rgb_ours_2nd_naive", 5401),
        ("rgb_ours_2nd_decoupled", 5501),
    ]
    weights, infer_ms, param_counts = {}, {}, {}

    for mode, off in modes:
        torch.manual_seed(seed + off)
        pol = VisuomotorPolicyV7(mode).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N_total, device=device)
            for s in range(0, N_total, batch_size):
                idx = perm[s : s + batch_size]
                av = v6.random_shift_batch(t_av[idx].float() / 255.0, pad=4)
                wr = v6.random_shift_batch(t_wr[idx].float() / 255.0, pad=4)
                pr_raw, a_s, y, mk = t_pr2[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = pr_raw.shape[0]
                z_vis = pol.vis_enc(av, wr)

                if mode == "rgb_flow16_hermite":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    z0 = torch.randn_like(y)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = pol.head(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y, tf)
                    loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif mode == "rgb_esp_1step_hermite":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = pol.head(c_rep, z_k).reshape(B, K, H, ad)
                    loss = energy_score_loss(preds_k, y, mk)
                else:
                    gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
                    if mode == "rgb_dsal_tuned":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(pr_raw)
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    elif mode == "rgb_c3_1st_plus_das_hermite":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(v6.perturb_proprio_se3(pr_raw, dp, dth, None, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    else:
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        actual_da = a_in[:, :6] - a_s[:, :6]
                        pr_in = norm_pr(v6.perturb_proprio_se3(pr_raw, dp, dth, actual_da, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        if mode == "rgb_ours_2nd_decoupled":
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
                c1 = torch.cat([pol.vis_enc(av1, wr1), pr1], dim=-1)
                if mode == "rgb_flow16_hermite": _ = pol.head.sample(c1, n_steps=16)
                elif mode == "rgb_esp_1step_hermite": _ = pol.head.sample_1step(c1)
                else: _ = pol.head.sample_chunk(c1, a1, dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        n_p = sum(p.numel() for p in pol.parameters())
        infer_ms[mode], param_counts[mode] = round(ms, 3), int(n_p)
        weights[mode] = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
        print(f"  [RGB-V7-200 {task}] {mode:29s} done in {time.time()-t_st:.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "pr_norm": pr_norm.to_dict(),
        "weights": weights, "train_info": {"demos": len(demos), "frames": N_total, "gain_meta": gain_meta, "infer_ms": infer_ms, "params": param_counts},
    }


_RW7: dict[str, Any] = {}


def _init_rw7(bundle: dict[str, Any]) -> None:
    global _RW7
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(2)
    import robosuite as suite
    pr_norm = base.Normalizer.from_dict(bundle["pr_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True, camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=84, camera_widths=84, hard_reset=False)
    env = suite.make(ea["env_name"], **kw)
    models = {}
    for mode, sd in bundle["weights"].items():
        pol = VisuomotorPolicyV7(mode)
        pol.load_state_dict(sd); pol.eval()
        models[mode] = pol
    _RW7 = {"env": env, "pr_norm": pr_norm, "models": models}


def _eval_rgb7_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime, delay_steps, max_steps, init_idx = job["arm"], job["regime"], int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    dt, action_stride = 0.05, 4
    env, pr_norm, pol = _RW7["env"], _RW7["pr_norm"], _RW7["models"][arm]

    np.random.seed(init_idx)
    obs = env.reset()
    pr0 = v6.extract_proprio_env(obs)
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
    use_hermite = arm in ("rgb_flow16_hermite", "rgb_esp_1step_hermite", "rgb_c3_1st_plus_das_hermite")

    def _plan(av_np: np.ndarray, wr_np: np.ndarray, pr_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        av_t = torch.from_numpy(av_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        wr_t = torch.from_numpy(wr_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        pr_t = torch.from_numpy(pr_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            cond = torch.cat([pol.vis_enc(av_t, wr_t), pr_t], dim=-1)
            if arm == "rgb_flow16_hermite": ch = pol.head.sample(cond, n_steps=16, generator=gen)[0].numpy()
            elif arm == "rgb_esp_1step_hermite": ch = pol.head.sample_1step(cond, generator=gen)[0].numpy()
            else: ch = pol.head.sample_chunk(cond, as_t, dt=dt)[0].numpy()
        if use_hermite:
            ch = base.hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(cur_av, cur_wr, np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0; pending = None; pending_ready_t = -1
    exec_acts, b_flags = [], []; success = False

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
        pr_hist.append(pr_norm.encode_np(v6.extract_proprio_env(obs)))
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
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=100)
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
    arms = ["rgb_flow16_hermite", "rgb_esp_1step_hermite", "rgb_dsal_tuned", "rgb_c3_1st_plus_das_hermite", "rgb_ours_2nd_naive", "rgb_ours_2nd_decoupled"]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 146, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("RGB_V7_200_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        ckpt = out_dir / f"v7_rgb_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{int(args.probe_seed)}.pt"
        if ckpt.exists():
            bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
        else:
            bundle = train_v7_task(task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"), Path(args.data_dir) / "rgb_cache", device, int(args.max_demos), int(args.epochs), int(args.batch_size), int(args.probe_seed))
            torch.save(bundle, ckpt)
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_rw7, initargs=(bundle,)) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_rgb7_ep, jobs))
                    if eps and "t0_obs" in eps[0]: t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    print(f"  [RGB-V7-200 {task} {rk:13s}] {arm:29s} | SR={sr_t:5.1f}%", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_rgb_v7")
    summary, cold_water, gate0_receipts = {}, {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm, eps in amap.items():
            n = len(eps); sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {"n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "per_task_sr_pct": pt, "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2)}
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=stats["rgb_flow16_hermite"]["sr"],
            baseline_srs={"rgb_esp_1step_hermite": stats["rgb_esp_1step_hermite"]["sr"], "rgb_dsal_tuned": stats["rgb_dsal_tuned"]["sr"], "rgb_c3_1st_plus_das_hermite": stats["rgb_c3_1st_plus_das_hermite"]["sr"]},
            probe_seeds=[int(args.probe_seed)], tier1_holdout_seeds=[1, 2, 3, 4],
        )
        cw = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("rgb_esp_1step_hermite", "rgb_dsal_tuned", "rgb_c3_1st_plus_das_hermite", "rgb_ours_2nd_naive", "rgb_ours_2nd_decoupled")},
            ours_key="rgb_ours_2nd_decoupled", init_or_vanilla_keys=["rgb_dsal_tuned"], tuned_baseline_keys=["rgb_esp_1step_hermite", "rgb_c3_1st_plus_das_hermite"], veto1_keys=["rgb_ours_2nd_naive"], cluster_key="task",
        )
        summary[rk], cold_water[rk], gate0_receipts[rk] = {"arms": stats}, cw, g0
        print(f"\n=== RGB-V7-200 {rk} | g0={g0['verdict']} | decoupled_delta={cw['delta_net_pp']:+.2f}pp (best={cw['strongest_reference_key']}) ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:29s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f}", flush=True)
        print(cw["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_rgb_full200_v7",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "max_demos": int(args.max_demos), "regimes": [rk for rk, _ in regimes],
        "total_elapsed_sec": round(time.time() - t0, 2), "train_meta": train_meta,
        "gate0_receipts": gate0_receipts, "summary_by_regime": summary, "cold_water_by_regime": cold_water,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "rgb_full200_v7_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_RGB_V7_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
