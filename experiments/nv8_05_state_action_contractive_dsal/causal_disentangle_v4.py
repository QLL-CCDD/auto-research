#!/usr/bin/env python3
"""
NV8-05 Causal Disentanglement Ablation (v4)
===========================================
Isolates the EXACT causal source of SA-DSAL's +12 to +23 pp gain in v3 by giving
EVERY baseline arm the EXACT SAME (dp, dtheta, da_s=0.25) perturbations and
EXACT SAME unanchored architecture:
  1. c1_veto1a_state_plus_das   : SE(3) state noise + da_s=0.25 + DSAL 1st-order vel target (no state recovery)
  2. c2_veto1c_static_plus_das  : SE(3) state noise + da_s=0.25 + static linear recovery + 1st-order vel + Hermite
  3. c3_ablation_1st_plus_das   : SE(3) state noise + da_s=0.25 + 1st-order exp state recovery + 1st-order vel + Hermite
  4. c4_ours_2nd_no_velobs      : 2nd-order critically-damped zero-drift target, WITHOUT velocity-consistent frame-0 shift
  5. c5_ours_2nd_full_unanc     : Full SA-DSAL 2nd-order unanchored (reused from forensic_ckpt)
  6. c6_ours_2nd_full_anc       : Full SA-DSAL 2nd-order native anchored zero-postfilter (reused from v2 ckpt)
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
import forensic_fair_duel as ffd


def train_v4_arms(
    task: str,
    hdf5_path: str,
    out_dir: Path,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
    omega: float = 6.0,
    pos_sigma: float = 0.025,
    rot_sigma: float = 0.12,
    act_sigma: float = 0.25,
    p_perturb: float = 0.60,
) -> dict[str, Any]:
    f_ckpt = out_dir / f"forensic_ckpt_{task}_d{max_demos}_e{epochs}_s{seed}.pt"
    f_bundle = torch.load(f_ckpt, map_location="cpu", weights_only=False)
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = base.calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt = 0.05

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p = torch.from_numpy(g_p_np).to(device)
    g_r = torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    lin_mask = torch.zeros((1, H, 1), device=device, dtype=torch.float32)
    lin_mask[:, :8, :] = 1.0 / 8.0

    def _fit(mode: str, seed_off: int) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed + seed_off)
        model = base.ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=False).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw, a_s, y, mk = t_raw[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = ob_raw.shape[0]
                gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
                da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate

                a_in = a_s.clone()
                a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r))
                da_err = a_in[:, :6] - y[:, 0, :6]
                y_tgt = y.clone()

                if mode == "c1_veto1a_state_plus_das":
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                elif mode == "c2_veto1c_static_plus_das":
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * lin_mask + exp_k * da_err[:, :3].unsqueeze(1)
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * lin_mask + exp_k * da_err[:, 3:6].unsqueeze(1)
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)
                elif mode == "c3_ablation_1st_plus_das":
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1)
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1)
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)
                elif mode == "c4_ours_2nd_no_velobs":
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)
                else:
                    raise ValueError(mode)

                pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        print(f"  [V4 {task}] {mode:28s} done in {time.time()-t_st:.1f}s", flush=True)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    weights = {
        "oracle_flow16_hermite": f_bundle["weights"]["oracle_flow16_hermite"],
        "c5_ours_2nd_full_unanc": f_bundle["weights"]["ours_sa_dsal_2nd_unanchored"],
        "c6_ours_2nd_full_anc": f_bundle["weights"]["ours_sa_dsal_2nd_anchored"],
    }
    anchor_map = {
        "c1_veto1a_state_plus_das": False,
        "c2_veto1c_static_plus_das": False,
        "c3_ablation_1st_plus_das": False,
        "c4_ours_2nd_no_velobs": False,
        "c5_ours_2nd_full_unanc": False,
        "c6_ours_2nd_full_anc": True,
    }
    for mode, off in [("c1_veto1a_state_plus_das", 2101), ("c2_veto1c_static_plus_das", 2201), ("c3_ablation_1st_plus_das", 2301), ("c4_ours_2nd_no_velobs", 2401)]:
        weights[mode] = _fit(mode, off)

    return {
        "task": task, "env_args": env_args, "obs_norm": obs_norm.to_dict(),
        "weights": weights, "anchor_map": anchor_map,
        "train_info": {"demos": len(demos), "windows": N, "gain_meta": gain_meta},
    }


def _eval_v4_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    regime = job["regime"]
    delay_steps = int(job["delay_steps"])
    max_steps = int(job["max_steps"])
    init_idx = int(job["init_state_idx"])
    dt, action_stride = 0.05, 4

    env = ffd._FW["env_soft"] if regime == "R2_softkp_d1" else ffd._FW["env_nom"]
    obs_norm = ffd._FW["obs_norm"]
    model = ffd._FW["models"][arm]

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
            disturb_schedule[t_imp] = vec
            disturb_schedule[t_imp + 1] = vec

    # Give Veto-1 / 1st-order baselines full 10-line Hermite bridge; Ours runs NATIVE zero post-filter!
    use_hermite = arm in ("c1_veto1a_state_plus_das", "c2_veto1c_static_plus_das", "c3_ablation_1st_plus_das")
    pending_obs = pending_as = pending_vs = None
    pending_ready_t = -1
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
        if use_hermite:
            ch = base.hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending_obs = np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0)
            pending_as = a_prev.copy()
            pending_vs = (a_prev - a_prev2) / dt
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending_obs is not None:
            new_chunk = _plan(pending_obs, pending_as, pending_vs)
            cur_chunk = new_chunk[min(delay_steps, len(new_chunk) - 1) :]
            chunk_ptr = 0
            pending_obs = None
            pending_ready_t = -1
            switched = True
        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1
        if t in disturb_schedule:
            act[:6] = np.clip(act[:6] + disturb_schedule[t], -1.0, 1.0)
        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy())
        b_flags.append(switched)
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass
        a_prev2, a_prev = a_prev, act.copy()
        obs_hist.append(obs_norm.encode_np(base.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)
        if env._check_success():
            success = True
            break
        if done:
            break

    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        mean_j = float(np.mean(jerk))
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else mean_j
    else:
        mean_j = b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0
    res = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"],
        "init_state_idx": init_idx, "arm": arm, "regime": regime, "delay_steps": delay_steps,
        "success": bool(success), "steps": int(len(exec_acts)),
        "mean_jerk": round(mean_j, 2), "boundary_jerk_p95": round(b_j95, 2), "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--max-demos", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    task_files = {t: str(Path(args.data_dir) / f"{t}_low_dim_v141.hdf5") for t in tasks}
    arms = [
        "c1_veto1a_state_plus_das",
        "c2_veto1c_static_plus_das",
        "c3_ablation_1st_plus_das",
        "c4_ours_2nd_no_velobs",
        "c5_ours_2nd_full_unanc",
        "c6_ours_2nd_full_anc",
    ]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2), ("R2_softkp_d1", 1)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("V4_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    t0_obs = {}

    for task in tasks:
        bundle = train_v4_arms(task, task_files[task], out_dir, device, int(args.max_demos), int(args.epochs), int(args.batch_size), int(args.probe_seed))
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=ffd._init_fw, initargs=(bundle,)) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_v4_ep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                    print(f"  [V4 {task} {rk:13s}] {arm:28s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_v4")
    summary, cold_water = {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm, eps in amap.items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {
                "n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "per_task_sr_pct": pt,
                "mean_jerk": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        cw_no_vo = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("c1_veto1a_state_plus_das", "c2_veto1c_static_plus_das", "c3_ablation_1st_plus_das", "c4_ours_2nd_no_velobs")},
            ours_key="c4_ours_2nd_no_velobs",
            init_or_vanilla_keys=["c1_veto1a_state_plus_das"],
            tuned_baseline_keys=["c3_ablation_1st_plus_das"],
            veto1_keys=["c2_veto1c_static_plus_das"],
            cluster_key="task",
        )
        cw_full = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("c1_veto1a_state_plus_das", "c2_veto1c_static_plus_das", "c3_ablation_1st_plus_das", "c5_ours_2nd_full_unanc")},
            ours_key="c5_ours_2nd_full_unanc",
            init_or_vanilla_keys=["c1_veto1a_state_plus_das"],
            tuned_baseline_keys=["c3_ablation_1st_plus_das"],
            veto1_keys=["c2_veto1c_static_plus_das"],
            cluster_key="task",
        )
        summary[rk] = {"arms": stats}
        cold_water[rk] = {"c4_2nd_pure_math_vs_das_baselines": cw_no_vo, "c5_2nd_full_vs_das_baselines": cw_full}
        print(f"\n=== V4 CAUSAL {rk} | c4_pure_2nd={cw_no_vo['delta_net_pp']:+.2f}pp (best={cw_no_vo['strongest_reference_key']}) | c5_full={cw_full['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:28s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:6.1f}", flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_causal_v4",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "max_demos": int(args.max_demos), "regimes": [rk for rk, _ in regimes],
        "n_eval_per_task": int(args.n_eval), "total_elapsed_sec": round(time.time() - t0, 2),
        "summary_by_regime": summary, "cold_water_by_regime": cold_water, "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "causal_disentangle_v4_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_V4_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
