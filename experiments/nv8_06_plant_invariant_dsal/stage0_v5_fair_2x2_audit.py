#!/usr/bin/env python3
"""
NV8-06 Stage-0 v5: Forensic 2x2 Single-Variable Causal Audit & Veto-1 Steelman Check
=====================================================================================
Directly resolves the 2x2 causal confound discovered in Stage-0 v4:
  In v4, `ours_retime_fwd_hist` (52.1%) beat `ablation_tear_clip` (39.2%) by +12.92pp,
  BUT `ablation_tear_clip` used `use_fwd_hist=False` while `ours_retime_fwd_hist` used
  `use_fwd_hist=True` (and `ours_retime_only` with `use_fwd_hist=False` scored 38.3%, -0.83pp vs tear_clip).

This script runs a strictly fair, same-GPU (RTX 5090), same-CRN-seed, strict-FP32 2x2 audit by
reusing the exact v4 checkpoints (`dsal_nom`, `ablation_tear_clip`, `ours_retime_only`,
`ours_retime_fwd_hist`, `ours_retime_lag_fwd`) and adding ONLY the missing single-variable controls:
  1. ablation_tear_clip_fwd_hist : EXACT same `use_fwd_hist=True` (0.35*e_nom) as ours_retime_fwd_hist,
                                   ONLY replacing Saturation-Preserving Retiming with TeAR hard-clip!
  2. ablation_tear_clip_free0    : `use_fwd_hist=True` with 0.0*e_nom (pure free-space plant) + TeAR hard-clip,
                                   testing whether 0.35*e_nom contact-residual blending has causal value.
  3. veto1_hermite_lpf2          : Mandatory 1-step + Hermite/2nd-order LPF Veto-1 wrapper on dsal_nom.
  4. veto1_clean_dob_i           : Unhandicapped 3-line anti-windup integral DOB wrapper on dsal_nom
                                   (NO broken is_moving gate, full [-0.95, 0.95] authority).

Verdict Rule:
  `ours_retime_fwd_hist` (or `ours_retime_lag_fwd`) MUST beat EVERY single-variable ablation
  (especially `ablation_tear_clip_fwd_hist`) and EVERY Veto-1 steelman by >= +5.0 pp on pooled shifts
  without regressing on Square-PH or R0_nom; otherwise NV8-06 is FALSIFIED (causal confound / TeAR parity).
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
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_pi_dsal_probe as p0
import stage0_v4_causal_disentangle as v4


def synth_v5_control_batch(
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
    """Exact identical plant distribution & forward-history formula as v4 `ours_retime_fwd_hist`,
    with ONLY the future target swapped to TeAR hard-clip (and e_nom weight=0.0 for free0)."""
    B, L, _ = h_dx.shape
    H = taus_grid.shape[0]
    device = h_dx.device
    g_116 = g.view(1, 1, 6)

    is_shift = (torch.rand((B, 1), device=device) < 0.68).float()
    log_a0 = torch.empty((B, 1), device=device).uniform_(math.log(0.35), math.log(2.10))
    log_aj = torch.empty((B, 6), device=device).uniform_(-0.08, 0.08)
    alpha = torch.exp((log_a0 + log_aj) * is_shift)

    has_bias = (torch.rand((B, 1), device=device) < 0.55).float() * is_shift
    b_xy = torch.empty((B, 2), device=device).uniform_(-0.25, 0.25)
    b_z = torch.empty((B, 1), device=device).uniform_(-0.65, 0.25)
    b_rot = torch.empty((B, 3), device=device).uniform_(-0.18, 0.18)
    bias = torch.cat([b_xy, b_z, b_rot], dim=-1) * has_bias

    gamma = torch.ones((B, 1), device=device)
    alpha_1 = alpha.unsqueeze(1)
    bias_1 = bias.unsqueeze(1)

    a_h_raw = (h_ac - bias_1) / alpha_1
    a_h_exec = torch.clamp(a_h_raw, -1.0, 1.0)

    e_nom = h_dx - g_116 * h_ac
    e_weight = 0.0 if arm == "ablation_tear_clip_free0" else 0.35
    dx_h_cf = torch.zeros_like(h_dx)
    prev_v = g.unsqueeze(0) * h_acp[:, 0, :]
    for j in range(L):
        free_v = (1.0 - gamma) * prev_v + gamma * (g.unsqueeze(0) * (alpha * a_h_exec[:, j, :] + bias))
        cur_v = free_v + e_weight * e_nom[:, j, :]
        dx_h_cf[:, j, :] = cur_v
        prev_v = cur_v

    h_val_cf = h_val.clone()
    drop_mask = torch.rand((B,), device=device) < 0.25
    if drop_mask.any():
        k_drop = torch.randint(1, L + 1, (B,), device=device)
        ar = torch.arange(L, device=device).unsqueeze(0)
        zero_prefix = (ar < k_drop.unsqueeze(1)) & drop_mask.unsqueeze(1)
        h_val_cf = torch.where(zero_prefix, torch.zeros_like(h_val_cf), h_val_cf)

    hist_feat = p0.make_hist_features(dx_h_cf, a_h_exec, h_val_cf, g)

    # Pure TeAR hard-clip future target (NO retiming!)
    y_tgt = f_ac[:, :H, :].clone()
    y_tgt[:, :, :6] = torch.clamp((f_ac[:, :H, :6] - bias_1) / alpha_1, -1.0, 1.0)

    a_s = torch.zeros((B, 7), device=device, dtype=torch.float32)
    a_s[:, :6] = a_h_exec[:, -1, :] * h_val_cf[:, -1:]
    a_s[:, 6] = f_ac[:, 0, 6]
    gate = (torch.rand((B, 1), device=device) < 0.50).float() * h_val_cf[:, -1:]
    da_err = (a_s[:, :6] - y_tgt[:, 0, :6]) * gate
    exp_k = torch.exp(-6.0 * taus_grid).view(1, H, 1)
    y_tgt[:, :, :6] = torch.clamp(y_tgt[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)

    phi_tgt = torch.cat([torch.log(alpha), bias, gamma], dim=-1)
    return hist_feat, a_s, y_tgt, phi_tgt


def train_v5_missing_controls(
    task: str,
    hdf5_path: str,
    v4_bundle: dict[str, Any],
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    demos, _ = p0.load_demos_with_dx(hdf5_path, max_demos=max_demos)
    g_np = np.asarray(v4_bundle["g_6d"], dtype=np.float32)
    win, _ = p0.build_offline_windows(demos, hist_len=6, pred_horizon=16, ext_horizon=20)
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

    new_arms = [
        ("ablation_tear_clip_fwd_hist", 601),
        ("ablation_tear_clip_free0", 701),
    ]
    out_bundle = deepcopy(v4_bundle)
    for arm, off in new_arms:
        torch.manual_seed(seed * 10000 + off)
        model = v4.DeepPlantDSALHead(obs_dim=obs_dim, hist_len=6, act_dim=act_dim, horizon=H, hidden=512, plant_dim=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        for _ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob = t_obs[idx]
                mk = t_fmk[idx]
                hist_feat, a_in, y_tgt, phi_tgt = synth_v5_control_batch(
                    arm, t_hdx[idx], t_hacp[idx], t_hac[idx], t_hval[idx],
                    t_fac[idx], t_facp[idx], g_t, taus_grid, dt=dt,
                )
                taus_b = taus_grid.unsqueeze(0).expand(ob.shape[0], -1)
                pred, phi_hat = model.forward_taus(ob, a_in, hist_feat, taus_b, dt=dt, zero_plant=False, phi_noise_std=0.02)
                loss_act = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                loss = loss_act + 0.05 * F.mse_loss(phi_hat, phi_tgt)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        out_bundle["weights"][arm] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        out_bundle["n_params"][arm] = sum(p.numel() for p in model.parameters())
        print(f"  [NV8-06 v5 s={seed} {task}] {arm:28s} done in {time.time()-t_st:.1f}s", flush=True)
    return out_bundle


def _eval_v5_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    if arm not in ("veto1_hermite_lpf2", "veto1_clean_dob_i"):
        return p0._eval_one_ep(job)

    regime = job["regime"]
    init_idx = int(job["init_state_idx"])
    max_steps = int(job["max_steps"])
    dt, action_stride, delay_steps = 0.05, 4, 1

    kp_tag = "kp035" if regime == "R2_kp035" else "kp100"
    env = p0._W["envs"][kp_tag]
    bid = p0._W["bids"][kp_tag]
    obs_norm = p0._W["obs_norm"]
    g_6d = p0._W["g_6d"]
    L = p0._W["hist_len"]
    model = p0._W["models"]["dsal_nom"]

    fz_bias = -35.0 if regime == "R1_load35" else 0.0
    act_sc = 0.45 if regime == "R3_act045" else (1.80 if regime == "R4_act180" else 1.0)

    np.random.seed(init_idx)
    obs_dict = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    obs0_raw = p0.extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    h_dx = np.zeros((L, 6), dtype=np.float32)
    h_ac = np.zeros((L, 6), dtype=np.float32)
    h_val = np.zeros((L,), dtype=np.float32)

    # Clean 3-line anti-windup integral DOB state (no broken velocity gate!)
    d_hat = np.zeros(6, dtype=np.float64)
    # 2nd-order LPF state for veto1_hermite_lpf2
    lpf_y1 = np.zeros(6, dtype=np.float64)
    lpf_y2 = np.zeros(6, dtype=np.float64)

    def _build_hfeat() -> torch.Tensor:
        return p0.make_hist_features(
            torch.from_numpy(h_dx[None]),
            torch.from_numpy(h_ac[None]),
            torch.from_numpy(h_val[None]),
            torch.from_numpy(g_6d.astype(np.float32)),
        )

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray, hf_t: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            ch = model.sample_chunk(
                torch.from_numpy(ob_cat.astype(np.float32))[None],
                torch.from_numpy(a_s_np.astype(np.float32))[None],
                hf_t,
                dt=dt,
                zero_plant=True,
            )[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev, _build_hfeat())
    chunk_ptr = 0
    pending = None
    pending_ready_t = -1

    prev_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float64).copy()
    prev_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float64).copy()
    prev_a_cmd = np.zeros(6, dtype=np.float64)

    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev.copy(), _build_hfeat())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            new_ch = new_ch[min(delay_steps, len(new_ch) - 1) :]
            if arm == "veto1_hermite_lpf2":
                # Cubic Hermite boundary blend over first 3 steps from a_prev
                a0 = a_prev[:6].astype(np.float64)
                for k_b in range(min(3, len(new_ch))):
                    u = (k_b + 1) / 4.0
                    h00 = 2 * u**3 - 3 * u**2 + 1
                    new_ch[k_b, :6] = np.clip(h00 * a0 + (1.0 - h00) * new_ch[k_b, :6], -1.0, 1.0)
            cur_chunk = new_ch
            chunk_ptr = 0
            pending = None
            pending_ready_t = -1
            switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1

        if arm == "veto1_hermite_lpf2":
            # Cascaded 2nd-order LPF (critically damped, alpha_f=0.65)
            lpf_y1 = 0.65 * act[:6].astype(np.float64) + 0.35 * lpf_y1
            lpf_y2 = 0.65 * lpf_y1 + 0.35 * lpf_y2
            act[:6] = np.clip(lpf_y2, -1.0, 1.0).astype(np.float32)
        elif arm == "veto1_clean_dob_i" and t > 0:
            # 3-line unhandicapped anti-windup integral DOB (no broken is_moving gate!)
            res_n = np.clip(h_dx[-1].astype(np.float64) / g_6d - prev_a_cmd, -1.5, 1.5)
            d_hat = np.clip(0.80 * d_hat + 0.20 * res_n, -0.95, 0.95)
            act[:6] = np.clip(act[:6].astype(np.float64) - d_hat, -1.0, 1.0).astype(np.float32)

        a_send = act.copy()
        a_phys = a_send.copy()
        a_phys[:6] = np.clip(a_phys[:6] * act_sc, -1.0, 1.0)
        if fz_bias != 0.0:
            env.sim.data.xfrc_applied[bid, 2] = fz_bias
        else:
            env.sim.data.xfrc_applied[bid, :] = 0.0

        obs_dict, _, done, _ = env.step(a_phys)
        exec_acts.append(a_send.copy())
        b_flags.append(switched)

        cur_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float64)
        cur_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float64)
        dx_real = p0._delta_pose_6d(prev_pos, prev_quat, cur_pos, cur_quat)

        h_dx[:-1] = h_dx[1:]
        h_ac[:-1] = h_ac[1:]
        h_val[:-1] = h_val[1:]
        h_dx[-1] = dx_real
        h_ac[-1] = a_send[:6]
        h_val[-1] = 1.0

        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        prev_pos = cur_pos.copy()
        prev_quat = cur_quat.copy()
        prev_a_cmd = a_send[:6].astype(np.float64).copy()
        a_prev = a_send.copy()
        obs_hist.append(obs_norm.encode_np(p0.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)

        if env._check_success():
            success = True
            break
        if done:
            break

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

    out = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"],
        "init_state_idx": init_idx, "arm": arm, "regime": regime,
        "success": bool(success), "steps": int(len(exec_acts)),
        "boundary_jerk_p95": round(b_j95, 2), "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        out["t0_obs"] = t0_obs.tolist()
    return out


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
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)

    v4_json = out_dir / "stage0_pi_dsal_v4_results.json"
    v4_data = json.loads(v4_json.read_text(encoding="utf-8"))

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    probe_seeds = [int(s) for s in args.probe_seeds.split(",") if s.strip()]
    holdout_seeds = [1, 2, 3]
    new_eval_arms = [
        "ablation_tear_clip_fwd_hist",
        "ablation_tear_clip_free0",
        "veto1_hermite_lpf2",
        "veto1_clean_dob_i",
    ]
    all_arms = [
        "dsal_nom",
        "veto1_hermite_lpf2",
        "veto1_clean_dob_i",
        "steelman_roboada_idm",
        "ablation_tear_clip",
        "ablation_tear_clip_free0",
        "ablation_tear_clip_fwd_hist",
        "ours_retime_only",
        "ours_retime_fwd_hist",
        "ours_retime_lag_fwd",
    ]
    regimes = ["R0_nom", "R1_load35", "R2_kp035", "R3_act045", "R4_act180"]

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in all_arms
    })
    print("NV8_06_V5_PARITY_OK:", len(parity["arms_checked"]), flush=True)

    specs = th.make_crn_episode_specs(tasks, probe_seeds, episodes_per_task_seed=int(args.n_eval))
    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = deepcopy(v4_data["episodes_by_regime"])
    for rk in regimes:
        for a in new_eval_arms:
            res_by_reg[rk][a] = []

    t0_obs = {}
    for seed in probe_seeds:
        for task in tasks:
            v4_ckpt = out_dir / f"nv8_06_v4_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            v4_bundle = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
            v5_ckpt = out_dir / f"nv8_06_v5_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if v5_ckpt.exists():
                bundle = torch.load(v5_ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_v5_missing_controls(
                    task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"),
                    v4_bundle, device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed,
                )
                torch.save(bundle, v5_ckpt)

            jobs = []
            task_specs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            for sp in task_specs:
                for rk in regimes:
                    for arm in new_eval_arms:
                        jobs.append({
                            "ep_key": sp["ep_key"], "task": task, "train_seed": seed,
                            "init_state_idx": sp["init_state_idx"], "arm": arm, "regime": rk,
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (arm == "ablation_tear_clip_fwd_hist" and sp["init_state_idx"] == task_specs[0]["init_state_idx"]),
                        })

            ctx = multiprocessing.get_context("spawn")
            te = time.time()
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx, initializer=v4._init_v4_worker, initargs=(bundle,)) as ex:
                for r in ex.map(_eval_v5_ep, jobs, chunksize=4):
                    if "t0_obs" in r:
                        t0_obs[f"{task}_{r['regime']}"] = np.asarray(r.pop("t0_obs"), dtype=np.float64)
                    res_by_reg[r["regime"]][r["arm"]].append(r)
            print(f"  [V5 EVAL s={seed} {task}] {len(jobs)} eps in {time.time()-te:.1f}s", flush=True)

    t0_checks = {task: th.assert_zero_t0_leakage({rk: t0_obs[f"{task}_{rk}"] for rk in regimes}, atol=1e-6) for task in tasks}
    print("NV8_06_V5_ZERO_T0_OK:", {k: v["max_abs_diff"] for k, v in t0_checks.items()}, flush=True)

    summary = {}
    for rk in regimes:
        summary[rk] = {}
        print(f"\n[{rk}]")
        for arm in all_arms:
            eps = res_by_reg[rk][arm]
            sr = float(np.mean([e["success"] for e in eps]))
            bj = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
            per_task = {t: round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t])), 2) for t in tasks}
            summary[rk][arm] = {"sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "n": len(eps), "per_task_sr_pct": per_task, "b_jerk_p95": round(bj, 1)}
            print(f"  {arm:28s} | SR={100*sr:5.1f}% {per_task} | bJerk95={bj:7.1f}", flush=True)

    shift_regs = ["R1_load35", "R2_kp035", "R3_act045", "R4_act180"]
    pooled_shift = {}
    print("\n[POOLED_SHIFT R1..R4 — COMPLETE 2x2 + VETO-1 TABLE]")
    for arm in all_arms:
        eps = [e for rk in shift_regs for e in res_by_reg[rk][arm]]
        sr = float(np.mean([e["success"] for e in eps]))
        bj = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
        per_task = {t: round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t])), 2) for t in tasks}
        pooled_shift[arm] = {"sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "n": len(eps), "per_task_sr_pct": per_task, "b_jerk_p95": round(bj, 1)}
        print(f"  {arm:28s} | ShiftSR={100*sr:5.1f}% {per_task} | bJerk95={bj:7.1f}", flush=True)

    paired = {}
    rivals = ["dsal_nom", "veto1_hermite_lpf2", "veto1_clean_dob_i", "steelman_roboada_idm", "ablation_tear_clip", "ablation_tear_clip_free0", "ablation_tear_clip_fwd_hist"]
    rival_maps = {r: {(e["regime"], e["ep_key"]): int(e["success"]) for rk in shift_regs for e in res_by_reg[rk][r]} for r in rivals}
    keys = sorted(rival_maps["dsal_nom"].keys())
    print("\n[SINGLE-VARIABLE PAIRED MCNEMAR DUEL]")
    for cand in ["ours_retime_fwd_hist", "ours_retime_lag_fwd"]:
        c_map = {(e["regime"], e["ep_key"]): int(e["success"]) for rk in shift_regs for e in res_by_reg[rk][cand]}
        paired[cand] = {}
        for rname in rivals:
            o_arr = np.array([c_map[k] for k in keys], dtype=np.float64)
            r_arr = np.array([rival_maps[rname][k] for k in keys], dtype=np.float64)
            w = int(np.sum((o_arr == 1) & (r_arr == 0)))
            l = int(np.sum((o_arr == 0) & (r_arr == 1)))
            diff = float(np.mean(o_arr - r_arr))
            n_d = w + l
            pval = 1.0 if n_d == 0 else min(1.0, 2.0 * sum(math.comb(n_d, j) for j in range(min(w, l) + 1)) * (0.5 ** n_d))
            paired[cand][rname] = {"delta_pp": round(100.0 * diff, 2), "wins": w, "losses": l, "p_mcnemar": pval}
            print(f"  [{cand:20s} vs {rname:28s}] {100*diff:+6.2f}pp (W-L={w}-{l}, p={pval:.3e})", flush=True)

    payload = {
        "meta": {
            "idea_id": "NV8-06", "method": "PI-DSAL", "version": "v5_fair_2x2_audit",
            "tasks": tasks, "probe_seeds": probe_seeds, "holdout_seeds_reserved": holdout_seeds,
            "max_demos": int(args.max_demos), "epochs": int(args.epochs),
            "n_eval_per_task_regime": int(args.n_eval), "elapsed_sec": round(time.time() - t0, 1),
            "fp32": fp, "parity": parity, "t0_checks": t0_checks,
        },
        "summary_by_regime": summary,
        "pooled_shift": pooled_shift,
        "paired_vs_rivals": paired,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "stage0_pi_dsal_v5_fair_2x2_results.json"
    th.atomic_write_json_no_bom(out_json, payload)
    print(f"SAVED: {out_json} (elapsed={time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
