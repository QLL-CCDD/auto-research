#!/usr/bin/env python3
"""
NV8-05 Full-Data (demos=200) 5-Arm Verification (v5)
====================================================
Verifies SA-DSAL under full 200 demonstrations (where oracle_flow16_hermite >= 75-80%,
strictly clearing Gate-0 min_solvable_sr >= 0.60) against the strongest v3/v4 baselines:
  1. oracle_flow16_hermite      : 16-NFE Flow Matching + 10-line Hermite
  2. dsal_tuned_s008            : Faithful DSAL (2612.14443, tuned sigma=0.08)
  3. c3_ablation_1st_plus_das   : Strongest 1-step baseline from v4 (same dp/dtheta/da_s=0.25 + 1st-order + Hermite)
  4. c5_ours_2nd_full_unanc     : SA-DSAL 2nd-order critically-damped unanchored (native zero post-filter)
  5. c6_ours_2nd_full_anc       : SA-DSAL 2nd-order critically-damped native anchored (zero post-filter)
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


def train_full200(task: str, hdf5_path: str, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = base.calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt, omega = 0.05, 6.0
    pos_sigma, rot_sigma, act_sigma, p_perturb = 0.025, 0.12, 0.25, 0.60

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

    weights, infer_ms = {}, {}

    # 1. oracle_flow16_hermite
    torch.manual_seed(seed + 101)
    mf = base.FlowMatchingChunkHead(obs_dim, act_dim, H, 512, 3).to(device)
    opt = torch.optim.AdamW(mf.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t_obs_n = norm_obs(t_raw)
    t_st = time.time()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            ob, y, mk = t_obs_n[idx], t_ch[idx], t_mk[idx]
            z0 = torch.randn_like(y)
            tf = torch.rand((ob.shape[0],), device=device, dtype=torch.float32)
            xt = (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y
            pred = mf(ob, xt, tf)
            loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mf.parameters(), 1.0); opt.step()
        sched.step()
    mf.eval()
    if device.type == "cuda": torch.cuda.synchronize()
    tl = time.time()
    for _ in range(30): _ = mf.sample(t_obs_n[:1], n_steps=16)
    if device.type == "cuda": torch.cuda.synchronize()
    infer_ms["oracle_flow16_hermite"] = round(1000.0 * (time.time() - tl) / 30.0, 3)
    weights["oracle_flow16_hermite"] = {k: v.detach().cpu() for k, v in mf.state_dict().items()}
    print(f"  [V5-200 {task}] flow16 done in {time.time()-t_st:.1f}s | infer={infer_ms['oracle_flow16_hermite']}ms", flush=True)

    # 2-5. 1-step continuous heads
    specs_1s = [
        ("dsal_tuned_s008", True, 3101),
        ("c3_ablation_1st_plus_das", False, 3201),
        ("c5_ours_2nd_full_unanc", False, 3301),
        ("c6_ours_2nd_full_anc", True, 3401),
    ]
    anchor_map = {m: anc for m, anc, _ in specs_1s}
    for mode, use_anc, off in specs_1s:
        torch.manual_seed(seed + off)
        m = base.ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=use_anc).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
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

                if mode == "dsal_tuned_s008":
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    da_err = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                elif mode == "c3_ablation_1st_plus_das":
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r))
                    da_err = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                else:
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    da_err = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)

                pred = m.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            sched.step()
        m.eval()
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        for _ in range(50): _ = m.sample_chunk(t_obs_n[:1], t_prev[:1], dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        infer_ms[mode] = round(1000.0 * (time.time() - tl) / 50.0, 3)
        weights[mode] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        print(f"  [V5-200 {task}] {mode:26s} done in {time.time()-t_st:.1f}s | infer={infer_ms[mode]}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "obs_norm": obs_norm.to_dict(),
        "weights": weights, "anchor_map": anchor_map,
        "train_info": {"demos": len(demos), "windows": N, "gain_meta": gain_meta, "infer_ms": infer_ms},
    }


def _eval_v5_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    if arm == "oracle_flow16_hermite":
        return ffd._eval_fep(job)
    # Reuse v4 evaluator where c3 gets Hermite and c5/c6/dsal run native
    import causal_disentangle_v4 as v4
    return v4._eval_v4_ep(job)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=200)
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
    arms = ["oracle_flow16_hermite", "dsal_tuned_s008", "c3_ablation_1st_plus_das", "c5_ours_2nd_full_unanc", "c6_ours_2nd_full_anc"]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2), ("R2_softkp_d1", 1)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("V5_200_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        ckpt = out_dir / f"v5_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{int(args.probe_seed)}.pt"
        bundle = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt.exists() else train_full200(task, task_files[task], device, int(args.max_demos), int(args.epochs), int(args.batch_size), int(args.probe_seed))
        if not ckpt.exists():
            torch.save(bundle, ckpt)
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=ffd._init_fw, initargs=(bundle,)) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_v5_ep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    print(f"  [V5-200 {task} {rk:13s}] {arm:26s} | SR={sr_t:5.1f}%", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_v5_200")
    summary, cold_water, gate0_receipts = {}, {}, {}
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
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=stats["oracle_flow16_hermite"]["sr"],
            baseline_srs={"dsal_tuned_s008": stats["dsal_tuned_s008"]["sr"], "c3_ablation_1st_plus_das": stats["c3_ablation_1st_plus_das"]["sr"]},
            probe_seeds=[int(args.probe_seed)], tier1_holdout_seeds=[1, 2, 3, 4],
        )
        cw5 = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_tuned_s008", "c3_ablation_1st_plus_das", "c5_ours_2nd_full_unanc")},
            ours_key="c5_ours_2nd_full_unanc", init_or_vanilla_keys=["dsal_tuned_s008"], tuned_baseline_keys=["c3_ablation_1st_plus_das"], veto1_keys=[], cluster_key="task",
        )
        cw6 = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_tuned_s008", "c3_ablation_1st_plus_das", "c6_ours_2nd_full_anc")},
            ours_key="c6_ours_2nd_full_anc", init_or_vanilla_keys=["dsal_tuned_s008"], tuned_baseline_keys=["c3_ablation_1st_plus_das"], veto1_keys=[], cluster_key="task",
        )
        summary[rk], cold_water[rk], gate0_receipts[rk] = {"arms": stats}, {"c5_unanc": cw5, "c6_anc": cw6}, g0
        print(f"\n=== V5-200 {rk} | g0={g0['verdict']} | c5_delta={cw5['delta_net_pp']:+.2f}pp | c6_delta={cw6['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:26s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:6.1f}", flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_full200_v5",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "max_demos": int(args.max_demos), "regimes": [rk for rk, _ in regimes],
        "n_eval_per_task": int(args.n_eval), "total_elapsed_sec": round(time.time() - t0, 2),
        "train_meta": train_meta, "gate0_receipts": gate0_receipts,
        "summary_by_regime": summary, "cold_water_by_regime": cold_water, "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "full200_v5_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_V5_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
