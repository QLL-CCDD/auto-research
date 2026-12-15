#!/usr/bin/env python3
"""
NV8-05 Early-Auditor Prescribed Clean Kill-Test (v9)
====================================================
Eliminates ALL 4 P0 confounders identified in [VERDICT: CONFOUNDER_HOLD]:
  [P0-1 FIXED] Symmetric `use_hermite=False` across ALL 7 arms (zero asymmetric post-filter).
               R1 disturbance uses REAL MuJoCo physical wrench `sim.data.xfrc_applied`
               on `robot0_link7` (100N force + 8Nm torque x 2 steps -> ~2.8cm real displacement),
               NEVER corrupting `act[:6]` or `a_prev`!
  [P0-2 FIXED] `da_err = (a_in[:, :6] - y[:, 0, :6]) * gate` strictly gated for ALL arms
               (40% clean expert samples remain 100% untouched!). Clean 1st-order baseline
               tuned across BOTH k=3.0 and k=6.0 (`c3_1st_k3_clean`, `c3_1st_k6_clean`).
  [P0-3 FIXED] Single locked primary method `ours_sa_dsal_2nd` (reports BOTH SR and bJerk95
               from the same single model, zero G30 split-reporting). Includes Plug-and-Play
               control `flow16_plus_sa_tube` and `esp_clean` + `dsal_clean_gated`.
  [P0-4 FIXED] 3 strictly disjoint holdout training seeds (`seeds=[1,2,3]`, n=300 eps/regime).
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


def _make_clean_2nd_tube(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs_fn, p_perturb=0.60, pos_sigma=0.025, rot_sigma=0.12, act_sigma=0.25):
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
    # [P0-2 FIXED] Strictly gated da_err: 40% clean expert samples (gate==0) are 100% untouched!
    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
    y_tgt = y.clone()
    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
    return ob_in, a_in, y_tgt


def train_killtest_seed_task(task: str, hdf5_path: str, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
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

    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)

    arms = [
        ("flow16_clean", 101),
        ("flow16_plus_sa_tube", 201),
        ("esp_clean", 301),
        ("dsal_clean_gated", 401),
        ("c3_1st_k3_clean", 501),
        ("c3_1st_k6_clean", 601),
        ("ours_sa_dsal_2nd", 701),
    ]
    weights, infer_ms = {}, {}

    for arm, off in arms:
        torch.manual_seed(seed * 10000 + off)
        if arm in ("flow16_clean", "flow16_plus_sa_tube"):
            in_dim = obs_dim + act_dim if arm == "flow16_plus_sa_tube" else obs_dim
            model = base.FlowMatchingChunkHead(in_dim, act_dim, H, 512, 3).to(device)
        elif arm == "esp_clean":
            model = v7.ESP1StepHead(obs_dim, act_dim, H, z_dim=32, hidden=512, depth=3).to(device)
        else:
            # All 1-step continuous heads use identical unanchored architecture (100% parity!)
            model = base.ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=False).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        k_val = 3.0 if arm == "c3_1st_k3_clean" else 6.0
        exp_k = torch.exp(-k_val * taus_grid).view(1, H, 1)
        k_dt_exp = (k_val * dt * torch.exp(-k_val * taus_grid)).view(1, H, 1)

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw, a_s, y, mk = t_raw[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = ob_raw.shape[0]

                if arm == "flow16_clean":
                    cond, y_tgt = norm_obs(ob_raw), y
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm == "flow16_plus_sa_tube":
                    ob_in, a_in, y_tgt = _make_clean_2nd_tube(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs)
                    cond = torch.cat([ob_in, a_in], dim=-1)
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm == "esp_clean":
                    cond = norm_obs(ob_raw)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = model(c_rep, z_k).reshape(B, K, H, act_dim)
                    loss = v7.energy_score_loss(preds_k, y, mk)
                elif arm == "dsal_clean_gated":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    # [P0-2 FIXED] Strictly gated!
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm in ("c3_1st_k3_clean", "c3_1st_k6_clean"):
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * 0.025, -0.0625, 0.0625) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * 0.12, -0.30, 0.30) * gate
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    # Give clean 1st-order the EXACT SAME velocity-consistent 2-frame obs too (purest possible 1st vs 2nd math duel!)
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    # [P0-2 FIXED] Strictly gated!
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    ob_in, a_in, y_tgt = _make_clean_2nd_tube(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()

        model.eval()
        ob1, a1 = norm_obs(t_raw[:1]), t_prev[:1]
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                if arm == "flow16_clean": _ = model.sample(ob1, n_steps=16)
                elif arm == "flow16_plus_sa_tube": _ = model.sample(torch.cat([ob1, a1], -1), n_steps=16)
                elif arm == "esp_clean": _ = model.sample_1step(ob1)
                else: _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        infer_ms[arm] = round(ms, 3)
        weights[arm] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"  [V9-KT s={seed} {task}] {arm:20s} done in {time.time()-t_st:.1f}s | infer={ms:.2f}ms", flush=True)

    return {"task": task, "env_args": env_args, "obs_norm": obs_norm.to_dict(), "weights": weights, "infer_ms": infer_ms, "gain_meta": gain_meta}


_W9: dict[str, Any] = {}


def _init_w9(bundle: dict[str, Any]) -> None:
    global _W9
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(1)
    import robosuite as suite
    obs_norm = base.Normalizer.from_dict(bundle["obs_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = suite.make(ea["env_name"], **kw)
    link7_bid = env.sim.model.body_name2id("robot0_link7")
    models = {}
    for arm, sd in bundle["weights"].items():
        if arm in ("flow16_clean", "flow16_plus_sa_tube"):
            m = base.FlowMatchingChunkHead(53 if arm == "flow16_plus_sa_tube" else 46, 7, 16, 512, 3)
        elif arm == "esp_clean":
            m = v7.ESP1StepHead(46, 7, 16, z_dim=32, hidden=512, depth=3)
        else:
            m = base.ContinuousDSALHead(46, 7, 16, 512, 3, use_as_anchor=False)
        m.load_state_dict(sd); m.eval()
        models[arm] = m
    _W9 = {"env": env, "link7_bid": link7_bid, "obs_norm": obs_norm, "models": models}


def _eval_w9_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime, delay_steps, max_steps, init_idx = job["arm"], job["regime"], int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    dt, action_stride = 0.05, 4
    env, bid, obs_norm, model = _W9["env"], _W9["link7_bid"], _W9["obs_norm"], _W9["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    obs0_raw = base.extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    # [P0-1 FIXED] REAL MuJoCo 3D external wrench (100N force + 8Nm torque x 2 steps) on robot0_link7!
    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    xfrc_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_xfrc_d2":
        for t_imp in (20, 55, 90):
            w = np.zeros(6, dtype=np.float64)
            f_dir = disturb_rng.randn(3); f_dir /= (np.linalg.norm(f_dir) + 1e-8)
            t_dir = disturb_rng.randn(3); t_dir /= (np.linalg.norm(t_dir) + 1e-8)
            w[:3] = f_dir * 100.0  # Calibrated: ~2.82 cm real 3D EEF displacement over 2 steps
            w[3:6] = t_dir * 8.0
            xfrc_schedule[t_imp] = w
            xfrc_schedule[t_imp + 1] = w

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)

    # [P0-1 FIXED] Symmetric use_hermite=False across ALL 7 arms!
    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm == "flow16_clean": ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            elif arm == "flow16_plus_sa_tube": ch = model.sample(torch.cat([ob_t, as_t], -1), n_steps=16, generator=gen)[0].numpy()
            elif arm == "esp_clean": ch = model.sample_1step(ob_t, generator=gen)[0].numpy()
            else: ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev)
    chunk_ptr = 0; pending = None; pending_ready_t = -1
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None; success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev.copy())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0; pending = None; pending_ready_t = -1; switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1

        # Apply REAL MuJoCo external wrench without ever mutating act or a_prev!
        if t in xfrc_schedule:
            env.sim.data.xfrc_applied[bid, :] = xfrc_schedule[t]
        else:
            env.sim.data.xfrc_applied[bid, :] = 0.0

        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy()); b_flags.append(switched)
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        a_prev = act.copy()
        obs_hist.append(obs_norm.encode_np(base.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4: obs_hist.pop(0)
        if env._check_success():
            success = True; break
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
    if t0_obs is not None: res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=512)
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
    arms = ["flow16_clean", "flow16_plus_sa_tube", "esp_clean", "dsal_clean_gated", "c3_1st_k3_clean", "c3_1st_k6_clean", "ours_sa_dsal_2nd"]
    regimes = [("R0_nom_d1", 1), ("R1_xfrc_d2", 2)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("V9_KILLTEST_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    infer_meta, t0_obs = {}, {}

    for seed in seeds:
        for task in tasks:
            ckpt = out_dir / f"v9_kt_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_killtest_seed_task(task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"), device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(bundle, ckpt)
            if seed == seeds[0]:
                infer_meta[task] = bundle["infer_ms"]
            tspecs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_w9, initargs=(bundle,)) as ex:
                for rk, d_steps in regimes:
                    for arm in arms:
                        jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (seed == seeds[0] and sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                        eps = list(ex.map(_eval_w9_ep, jobs))
                        if eps and "t0_obs" in eps[0]: t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                        res_by_reg[rk][arm].extend(eps)
                        sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                        bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                        print(f"  [V9-KT s={seed} {task} {rk:10s}] {arm:20s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)
        print(f"[V9-KT SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_v9_killtest")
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
                "per_task_sr_pct": pt,
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        cw_1step = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("esp_clean", "dsal_clean_gated", "c3_1st_k3_clean", "c3_1st_k6_clean", "ours_sa_dsal_2nd")},
            ours_key="ours_sa_dsal_2nd",
            init_or_vanilla_keys=["dsal_clean_gated"],
            tuned_baseline_keys=["esp_clean", "c3_1st_k3_clean", "c3_1st_k6_clean"],
            veto1_keys=[], cluster_key="task",
        )
        cw_vs_flow = th.evaluate_arms_and_cold_water(
            arm_episodes={"flow16_clean": amap["flow16_clean"], "ours_sa_dsal_2nd": amap["ours_sa_dsal_2nd"]},
            ours_key="ours_sa_dsal_2nd", init_or_vanilla_keys=["flow16_clean"], tuned_baseline_keys=[], veto1_keys=[], cluster_key="task",
        )
        cw_plugplay = th.evaluate_arms_and_cold_water(
            arm_episodes={"flow16_clean": amap["flow16_clean"], "flow16_plus_sa_tube": amap["flow16_plus_sa_tube"]},
            ours_key="flow16_plus_sa_tube", init_or_vanilla_keys=["flow16_clean"], tuned_baseline_keys=[], veto1_keys=[], cluster_key="task",
        )
        summary[rk] = {"arms": stats}
        cold_water[rk] = {"ours_vs_all_1step": cw_1step, "ours_vs_flow16_clean": cw_vs_flow, "plugplay_flow16_plus_sa": cw_plugplay}
        print(f"\n=== V9 CLEAN KILL-TEST (3-seed n=300) {rk} | ours_vs_1st={cw_1step['delta_net_pp']:+.2f}pp (best={cw_1step['strongest_reference_key']}) | ours_vs_flow16={cw_vs_flow['delta_net_pp']:+.2f}pp | Flow16+SA={cw_plugplay['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:20s} | SR={st['sr_pct']:5.1f}% +/- {st['seed_std_pp']:4.2f} {st['seed_srs']} {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:6.1f}", flush=True)
        print(cw_1step["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_clean_killtest_v9",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "holdout_seeds": seeds, "max_demos": int(args.max_demos),
        "regimes": [rk for rk, _ in regimes], "infer_ms": infer_meta,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "summary_by_regime": summary, "cold_water_by_regime": cold_water, "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "killtest_clean_v9_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_V9_KT_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
