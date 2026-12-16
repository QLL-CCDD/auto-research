#!/usr/bin/env python3
"""
NV8-06 (PI-DSAL) Tier-1 Full 10-Arm x 3 Disjoint Holdout Seeds Benchmark
=========================================================================
Strictly isolated from probe_seed=101 (holdout_seeds=[1, 2, 3]), single-GPU
strict FP32 (allow_tf32=False), running all 10 arms (v4 6 arms + v5 4 single-
variable & Veto-1 controls) together on the SAME physical GPU (G12 parity)
across Square-PH + Can-PH (demos=200, n=50 eps/task/seed => n=300/regime,
n=1200 pooled shift across R1..R4).
Locked primary method: `ours_retime_fwd_hist` (G10 compliance).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as tmp
from scipy import stats as sp_stats

try:
    tmp.set_sharing_strategy("file_system")
except Exception:
    pass


def _init_v4_worker_from_path(ckpt_path: str) -> None:
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    v4._init_v4_worker(bundle)

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_pi_dsal_probe as p0
import stage0_v4_causal_disentangle as v4
import stage0_v5_fair_2x2_audit as v5

V4_ARMS = [
    "dsal_nom",
    "steelman_roboada_idm",
    "ablation_tear_clip",
    "ours_retime_only",
    "ours_retime_fwd_hist",
    "ours_retime_lag_fwd",
]
V5_ARMS = [
    "ablation_tear_clip_fwd_hist",
    "ablation_tear_clip_free0",
    "veto1_hermite_lpf2",
    "veto1_clean_dob_i",
]
ALL_ARMS = [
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
REGIMES = ["R0_nom", "R1_load35", "R2_kp035", "R3_act045", "R4_act180"]
SHIFT_REGIMES = ["R1_load35", "R2_kp035", "R3_act045", "R4_act180"]
LOCKED_PRIMARY = "ours_retime_fwd_hist"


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
        "delta_mean_pp": round(mean_d, 2),
        "delta_std_ddof1_pp": round(std_d, 2),
        "seed_wins": wins,
        "n_seeds": len(diff),
        "paired_t_stat": round(t_stat, 4) if math.isfinite(t_stat) else None,
        "paired_t_p": round(p_val, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=1, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert 101 not in seeds, "G5 violation: probe_seed=101 must be disjoint from holdout_seeds!"

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in ALL_ARMS
    })
    print(f"NV8_06_TIER1_PARITY_OK: {len(ALL_ARMS)} arms | GPU={fp['gpu_name']} | seeds={seeds}", flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval), base_offset=300_000)
    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = {rk: {a: [] for a in ALL_ARMS} for rk in REGIMES}
    infer_meta, t0_obs = {}, {}

    for seed in seeds:
        ts = time.time()
        for task in tasks:
            h5_path = str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5")
            v4_ckpt = out_dir / f"nv8_06_t1_v4_{task}_d{args.max_demos}_e{args.epochs}_s{seed}.pt"
            if v4_ckpt.exists():
                v4_bundle = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
            else:
                v4_bundle = v4.train_v4_task(task, h5_path, device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(v4_bundle, v4_ckpt)
            infer_meta[f"{task}_s{seed}"] = v4_bundle.get("infer_ms", {})

            v5_ckpt = out_dir / f"nv8_06_t1_v5_{task}_d{args.max_demos}_e{args.epochs}_s{seed}.pt"
            if v5_ckpt.exists():
                v5_bundle = torch.load(v5_ckpt, map_location="cpu", weights_only=False)
            else:
                v5_bundle = v5.train_v5_missing_controls(task, h5_path, v4_bundle, device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(v5_bundle, v5_ckpt)

            task_specs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            ctx = multiprocessing.get_context("spawn")

            v4_jobs = [
                {
                    "ep_key": sp["ep_key"], "task": task, "train_seed": seed,
                    "init_state_idx": sp["init_state_idx"], "arm": arm, "regime": rk,
                    "max_steps": int(args.max_steps),
                    "return_t0_obs": (arm == LOCKED_PRIMARY and sp["init_state_idx"] == task_specs[0]["init_state_idx"]),
                }
                for sp in task_specs for rk in REGIMES for arm in V4_ARMS
            ]
            te = time.time()
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx, initializer=_init_v4_worker_from_path, initargs=(str(v4_ckpt),)) as ex:
                for r in ex.map(p0._eval_one_ep, v4_jobs, chunksize=4):
                    if "t0_obs" in r:
                        t0_obs[f"{task}_s{seed}_{r['regime']}"] = np.asarray(r.pop("t0_obs"), dtype=np.float64)
                    res_by_reg[r["regime"]][r["arm"]].append(r)

            v5_jobs = [
                {
                    "ep_key": sp["ep_key"], "task": task, "train_seed": seed,
                    "init_state_idx": sp["init_state_idx"], "arm": arm, "regime": rk,
                    "max_steps": int(args.max_steps),
                    "return_t0_obs": False,
                }
                for sp in task_specs for rk in REGIMES for arm in V5_ARMS
            ]
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx, initializer=_init_v4_worker_from_path, initargs=(str(v5_ckpt),)) as ex:
                for r in ex.map(v5._eval_v5_ep, v5_jobs, chunksize=4):
                    res_by_reg[r["regime"]][r["arm"]].append(r)

            print(f"  [T1 EVAL s={seed} {task}] {len(v4_jobs)+len(v5_jobs)} eps in {time.time()-te:.1f}s", flush=True)
            for rk in ("R0_nom", "R1_load35", "R2_kp035", "R3_act045", "R4_act180"):
                ours_e = [e for e in res_by_reg[rk][LOCKED_PRIMARY] if e["task"] == task and e["train_seed"] == seed]
                tear_e = [e for e in res_by_reg[rk]["ablation_tear_clip_fwd_hist"] if e["task"] == task and e["train_seed"] == seed]
                dsal_e = [e for e in res_by_reg[rk]["dsal_nom"] if e["task"] == task and e["train_seed"] == seed]
                print(
                    f"    s={seed} {task:9s} {rk:9s} | ours={100*np.mean([e['success'] for e in ours_e]):5.1f}% "
                    f"| tear_fh={100*np.mean([e['success'] for e in tear_e]):5.1f}% "
                    f"| dsal={100*np.mean([e['success'] for e in dsal_e]):5.1f}%",
                    flush=True,
                )
        print(f"[TIER1 SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s (seed_sec={time.time()-ts:.1f}s)", flush=True)

    t0_checks = {
        f"{task}_s{seed}": th.assert_zero_t0_leakage({rk: t0_obs[f"{task}_s{seed}_{rk}"] for rk in REGIMES}, atol=1e-6)
        for seed in seeds for task in tasks
    }
    print("NV8_06_TIER1_ZERO_T0_OK:", all(v["zero_t0_leakage_verified"] for v in t0_checks.values()), flush=True)

    def summarize_eps(arm_to_eps: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        arms_stat = {}
        for arm in ALL_ARMS:
            eps = arm_to_eps[arm]
            per_s = [round(100.0 * float(np.mean([e["success"] for e in eps if e["train_seed"] == s])), 2) for s in seeds]
            per_t = {}
            for t in tasks:
                ts_srs = [round(100.0 * float(np.mean([e["success"] for e in eps if e["task"] == t and e["train_seed"] == s])), 2) for s in seeds]
                per_t[t] = {
                    "sr_mean_pct": round(float(np.mean(ts_srs)), 2),
                    "sr_std_ddof1_pct": round(float(np.std(ts_srs, ddof=1)), 2) if len(ts_srs) > 1 else 0.0,
                    "seed_srs": ts_srs,
                }
            arms_stat[arm] = {
                "n": len(eps),
                "sr_pct": round(float(np.mean(per_s)), 2),
                "seed_std_ddof1_pp": round(float(np.std(per_s, ddof=1)), 2) if len(per_s) > 1 else 0.0,
                "seed_srs": per_s,
                "per_task": per_t,
                "b_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 1),
            }
        ours_s = arms_stat[LOCKED_PRIMARY]["seed_srs"]
        seed_paired = {a: compute_seed_paired_stats(ours_s, arms_stat[a]["seed_srs"]) for a in ALL_ARMS if a != LOCKED_PRIMARY}
        o_map = {(e["regime"], e["ep_key"]): int(e["success"]) for e in arm_to_eps[LOCKED_PRIMARY]}
        keys = sorted(o_map.keys())
        mcnemar = {}
        raw_ps = {}
        for a in ALL_ARMS:
            if a == LOCKED_PRIMARY:
                continue
            r_map = {(e["regime"], e["ep_key"]): int(e["success"]) for e in arm_to_eps[a]}
            mc = th.exact_mcnemar_test([o_map[k] for k in keys], [r_map[k] for k in keys])
            raw_ps[a] = mc["exact_mcnemar_p"]
            mcnemar[a] = mc
        holm = th.holm_bonferroni(raw_ps)
        for a, hp in holm.items():
            mcnemar[a]["holm_p"] = hp
        return {"arms": arms_stat, "seed_paired_vs_ours": seed_paired, "mcnemar_vs_ours": mcnemar}

    summary_by_regime = {rk: summarize_eps(res_by_reg[rk]) for rk in REGIMES}
    pooled_shift_eps = {a: [e for rk in SHIFT_REGIMES for e in res_by_reg[rk][a]] for a in ALL_ARMS}
    pooled_shift_summary = summarize_eps(pooled_shift_eps)
    cold_water = th.evaluate_arms_and_cold_water(
        arm_episodes=pooled_shift_eps,
        ours_key=LOCKED_PRIMARY,
        init_or_vanilla_keys=["dsal_nom", "steelman_roboada_idm"],
        tuned_baseline_keys=["ablation_tear_clip", "ablation_tear_clip_free0", "ablation_tear_clip_fwd_hist", "ours_retime_only"],
        veto1_keys=["veto1_hermite_lpf2", "veto1_clean_dob_i"],
        cluster_key="train_seed",
    )

    print("\n=== NV8-06 TIER-1 POOLED SHIFT (R1..R4, 3 HOLDOUT SEEDS, n=1200/arm) ===", flush=True)
    for a in ALL_ARMS:
        st = pooled_shift_summary["arms"][a]
        print(f"  {a:28s} | {st['sr_pct']:5.1f}% ±{st['seed_std_ddof1_pp']:4.1f} | seeds={st['seed_srs']} | bJerk={st['b_jerk_p95']:7.1f}", flush=True)

    payload = {
        "experiment_id": "NV8-06_Tier1_PI_DSAL_3HoldoutSeeds_10Arm",
        "locked_primary_method": LOCKED_PRIMARY,
        "protocol": {
            "tasks": tasks,
            "holdout_seeds": seeds,
            "disjoint_from_probe_seed_101": True,
            "demos_per_task": int(args.max_demos),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "n_eval_per_task_seed": int(args.n_eval),
            "n_per_regime": len(tasks) * len(seeds) * int(args.n_eval),
            "n_pooled_shift": len(SHIFT_REGIMES) * len(tasks) * len(seeds) * int(args.n_eval),
            "std_ddof": 1,
        },
        "fp32_receipt": fp,
        "arm_parity_receipt": parity,
        "t0_checks": t0_checks,
        "infer_ms": infer_meta,
        "summary_by_regime": summary_by_regime,
        "pooled_shift_summary": pooled_shift_summary,
        "cold_water_pooled_shift": cold_water,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "episodes_by_regime": res_by_reg,
    }
    th.atomic_write_json_no_bom(Path(args.out_json), payload)
    print(f"[TIER1 SAVED] {args.out_json} | total_elapsed={payload['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
