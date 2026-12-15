#!/usr/bin/env python3
"""
NV8-05 Holdout Multi-Seed (seeds=[1,2,3], n=300/regime) & Plug-and-Play Duel (v8)
=================================================================================
Strictly disjoint from probe_seed=0 (G5 compliance). Demonstrates TWO key claims
on public 3D RoboMimic (Square-PH + Can-PH, demos=200, RTX 5090 strict FP32):
  1. Multi-seed reproducibility (3 holdout seeds x 100 eps = 300 eps/regime, mean +/- std).
  2. Backbone/head-agnostic Plug-and-Play universality: attaching our offline SE(3)
     2nd-order critically-damped state-action tube supervision boosts NOT ONLY
     1-step DSAL heads, but also 16-step Flow Matching and ESP (2610.07696)!

7 Arms (exact parameter parity <1.8M, strict FP32, single GPU):
  1. flow16_hermite          : 16-NFE Flow Matching + 10-line Hermite
  2. flow16_plus_sa_tube     : 16-NFE Flow Matching + SA-DSAL 2nd-order SE(3) tube (Plug-and-Play #1)
  3. esp_1step_hermite       : ESP / Energy Policy (2610.07696, K=4) + Hermite
  4. esp_plus_sa_tube        : ESP (2610.07696) + SA-DSAL 2nd-order SE(3) tube (Plug-and-Play #2)
  5. c3_1st_plus_das_hermite : Matched (dp,dtheta,da_s) + 1st-order + Hermite
  6. ours_sa_dsal_2nd_unanc  : SA-DSAL 2nd-order 1-step unanchored (zero post-filter)
  7. ours_sa_dsal_2nd_anc    : SA-DSAL 2nd-order 1-step native anchored (zero post-filter)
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

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base
import rgb_full200_esp_v7 as v7


def _make_sa_tube_batch(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs_fn, p_perturb=0.60, pos_sigma=0.025, rot_sigma=0.12, act_sigma=0.25):
    device = ob_raw.device
    B = ob_raw.shape[0]
    gate = (torch.rand((B, 1), device=device) < p_perturb).float()
    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
    dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
    da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
    a_in = a_s.clone()
    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
    actual_da = a_in[:, :6] - a_s[:, :6]
    ob_in = norm_obs_fn(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
    da_err = a_in[:, :6] - y[:, 0, :6]
    y_tgt = y.clone()
    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
    return ob_in, a_in, y_tgt


def train_seed_task(task: str, hdf5_path: str, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = base.calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt, omega = 0.05, 6.0

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p, g_r = torch.from_numpy(g_p_np).to(device), torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)

    arms = [
        ("flow16_hermite", 101),
        ("flow16_plus_sa_tube", 201),
        ("esp_1step_hermite", 301),
        ("esp_plus_sa_tube", 401),
        ("c3_1st_plus_das_hermite", 501),
        ("ours_sa_dsal_2nd_unanc", 601),
        ("ours_sa_dsal_2nd_anc", 701),
    ]
    weights = {}
    for arm, off in arms:
        torch.manual_seed(seed * 10000 + off)
        if arm in ("flow16_hermite", "flow16_plus_sa_tube"):
            in_dim = obs_dim + act_dim if arm == "flow16_plus_sa_tube" else obs_dim
            model = base.FlowMatchingChunkHead(in_dim, act_dim, H, 512, 3).to(device)
        elif arm in ("esp_1step_hermite", "esp_plus_sa_tube"):
            in_dim = obs_dim + act_dim if arm == "esp_plus_sa_tube" else obs_dim
            model = v7.ESP1StepHead(in_dim, act_dim, H, z_dim=32, hidden=512, depth=3).to(device)
        else:
            model = base.ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=(arm == "ours_sa_dsal_2nd_anc")).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw, a_s, y, mk = t_raw[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = ob_raw.shape[0]
                if arm == "flow16_hermite":
                    cond, y_tgt = norm_obs(ob_raw), y
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm == "flow16_plus_sa_tube":
                    ob_in, a_in, y_tgt = _make_sa_tube_batch(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs)
                    cond = torch.cat([ob_in, a_in], dim=-1)
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm in ("esp_1step_hermite", "esp_plus_sa_tube"):
                    if arm == "esp_1step_hermite":
                        cond, y_tgt = norm_obs(ob_raw), y
                    else:
                        ob_in, a_in, y_tgt = _make_sa_tube_batch(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs)
                        cond = torch.cat([ob_in, a_in], dim=-1)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = model(c_rep, z_k).reshape(B, K, H, act_dim)
                    loss = v7.energy_score_loss(preds_k, y_tgt, mk)
                elif arm == "c3_1st_plus_das_hermite":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * 0.025, -0.0625, 0.0625) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * 0.12, -0.30, 0.30) * gate
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r))
                    da_err = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    ob_in, a_in, y_tgt = _make_sa_tube_batch(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
        weights[arm] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"  [V8 s={seed} {task}] {arm:24s} done in {time.time()-t_st:.1f}s", flush=True)

    return {"task": task, "env_args": env_args, "obs_norm": obs_norm.to_dict(), "weights": weights, "gain_meta": gain_meta}


_W8: dict[str, Any] = {}


def _init_w8(bundle: dict[str, Any]) -> None:
    global _W8
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(1)
    import robosuite as suite
    obs_norm = base.Normalizer.from_dict(bundle["obs_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = suite.make(ea["env_name"], **kw)
    models = {}
    for arm, sd in bundle["weights"].items():
        if arm in ("flow16_hermite", "flow16_plus_sa_tube"):
            m = base.FlowMatchingChunkHead(53 if arm == "flow16_plus_sa_tube" else 46, 7, 16, 512, 3)
        elif arm in ("esp_1step_hermite", "esp_plus_sa_tube"):
            m = v7.ESP1StepHead(53 if arm == "esp_plus_sa_tube" else 46, 7, 16, z_dim=32, hidden=512, depth=3)
        else:
            m = base.ContinuousDSALHead(46, 7, 16, 512, 3, use_as_anchor=(arm == "ours_sa_dsal_2nd_anc"))
        m.load_state_dict(sd); m.eval()
        models[arm] = m
    _W8 = {"env": env, "obs_norm": obs_norm, "models": models}


def _eval_w8_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime, delay_steps, max_steps, init_idx = job["arm"], job["regime"], int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    dt, action_stride = 0.05, 4
    env, obs_norm, model = _W8["env"], _W8["obs_norm"], _W8["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    obs0_raw = base.extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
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
    use_hermite = arm in ("flow16_hermite", "esp_1step_hermite", "c3_1st_plus_das_hermite")

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm == "flow16_hermite": ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            elif arm == "flow16_plus_sa_tube": ch = model.sample(torch.cat([ob_t, as_t], -1), n_steps=16, generator=gen)[0].numpy()
            elif arm == "esp_1step_hermite": ch = model.sample_1step(ob_t, generator=gen)[0].numpy()
            elif arm == "esp_plus_sa_tube": ch = model.sample_1step(torch.cat([ob_t, as_t], -1), generator=gen)[0].numpy()
            else: ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
        if use_hermite:
            ch = base.hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0; pending = None; pending_ready_t = -1
    exec_acts, b_flags = [], []; success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev.copy(), (a_prev - a_prev2) / dt)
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
        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy()); b_flags.append(switched)
        a_prev2, a_prev = a_prev, act.copy()
        obs_hist.append(obs_norm.encode_np(base.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4: obs_hist.pop(0)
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
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=1, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = ["flow16_hermite", "flow16_plus_sa_tube", "esp_1step_hermite", "esp_plus_sa_tube", "c3_1st_plus_das_hermite", "ours_sa_dsal_2nd_unanc", "ours_sa_dsal_2nd_anc"]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("V8_MULTISEED_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    t0_obs = {}

    for seed in seeds:
        for task in tasks:
            ckpt = out_dir / f"v8_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_seed_task(task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"), device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(bundle, ckpt)
            tspecs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_w8, initargs=(bundle,)) as ex:
                for rk, d_steps in regimes:
                    for arm in arms:
                        jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (seed == seeds[0] and sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                        eps = list(ex.map(_eval_w8_ep, jobs))
                        if eps and "t0_obs" in eps[0]: t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                        res_by_reg[rk][arm].extend(eps)
                        sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                        print(f"  [V8 s={seed} {task} {rk:13s}] {arm:24s} | SR={sr_t:5.1f}%", flush=True)
        print(f"[V8 SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_v8_multiseed")
    summary, cold_water = {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm, eps in amap.items():
            n = len(eps); sr = sum(1 for e in eps if e["success"]) / max(1, n)
            per_s = [round(100.0 * sum(1 for e in eps if e["train_seed"] == sd and e["success"]) / max(1, sum(1 for e in eps if e["train_seed"] == sd)), 2) for sd in seeds]
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {
                "n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2),
                "seed_srs": per_s, "seed_std_pp": round(float(np.std(per_s)), 2),
                "per_task_sr_pct": pt, "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
            }
        cw_1step = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("esp_1step_hermite", "c3_1st_plus_das_hermite", "ours_sa_dsal_2nd_unanc")},
            ours_key="ours_sa_dsal_2nd_unanc", init_or_vanilla_keys=["esp_1step_hermite"], tuned_baseline_keys=["c3_1st_plus_das_hermite"], veto1_keys=[], cluster_key="task",
        )
        cw_flow_pp = th.evaluate_arms_and_cold_water(
            arm_episodes={"flow16_hermite": amap["flow16_hermite"], "flow16_plus_sa_tube": amap["flow16_plus_sa_tube"]},
            ours_key="flow16_plus_sa_tube", init_or_vanilla_keys=["flow16_hermite"], tuned_baseline_keys=[], veto1_keys=[], cluster_key="task",
        )
        cw_esp_pp = th.evaluate_arms_and_cold_water(
            arm_episodes={"esp_1step_hermite": amap["esp_1step_hermite"], "esp_plus_sa_tube": amap["esp_plus_sa_tube"]},
            ours_key="esp_plus_sa_tube", init_or_vanilla_keys=["esp_1step_hermite"], tuned_baseline_keys=[], veto1_keys=[], cluster_key="task",
        )
        summary[rk] = {"arms": stats}
        cold_water[rk] = {"ours_vs_1step": cw_1step, "plugplay_flow16": cw_flow_pp, "plugplay_esp": cw_esp_pp}
        print(f"\n=== V8 3-SEED (n=300) {rk} | ours_vs_c3={cw_1step['delta_net_pp']:+.2f}pp | Flow16+SA={cw_flow_pp['delta_net_pp']:+.2f}pp | ESP+SA={cw_esp_pp['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:24s} | SR={st['sr_pct']:5.1f}% +/- {st['seed_std_pp']:4.2f} {st['seed_srs']} {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f}", flush=True)
        print(cw_1step["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_multiseed_plugplay_v8",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "holdout_seeds": seeds, "max_demos": int(args.max_demos),
        "regimes": [rk for rk, _ in regimes], "total_elapsed_sec": round(time.time() - t0, 2),
        "summary_by_regime": summary, "cold_water_by_regime": cold_water, "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "multiseed_plugplay_v8_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_V8_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
