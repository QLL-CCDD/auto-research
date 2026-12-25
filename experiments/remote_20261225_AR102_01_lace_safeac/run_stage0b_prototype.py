#!/usr/bin/env python3
"""Stage-0b: Full Prototype Duel (with all External-Review P0 Veto-1 killer baselines + 10x reward scale test).

Arms (same physical GPU, identical SiLU MLP architecture, strict FP32, probe_seeds=[101, 102]):
  1. B0_SAC_Lag
  2. Veto1a_PID_SAC_Lag
  3. Veto1b_Clipped_LogDual
  4. Veto1d_Adam_Dual_Lag
  5. Veto1g_RewardNorm_Adam_Dual    (P0-4 killer #2: scale-invariant log-lambda Adam)
  6. Veto1f_SoftCov_DualNewton      (P0-4 killer #1: 2-line zero-Hessian K=8 SAC soft-cov m x m Dual-Newton)
  7. Veto1c_PAVE_Lag                (reward-only PAVE)
  8. Veto1e_Separate_PAVE_PID       (P0-4 killer #3: decoupled PAVE on Q_R and -Q_C + PID-Lag)
  9. Abl_1stOrder_ActionCSPO        (H_lambda = -I isotropic first-order ablation)
 10. Ours_LaCE_SafeAC               (coupled LaCE + m x m coupled Schur-complement Dual-Newton)

Plus 10x reward-scaling stress test on Safe-Hopper-v4 (seed 101) comparing:
  PID_Lag, Clipped_LogDual, RewardNorm_Adam_Dual, SoftCov_DualNewton, Ours_LaCE_SafeAC.

Outputs: results/stage0b_prototype_duel.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE.parent / "common",
    _HERE.parent.parent / "experiments" / "common",
    _HERE,
):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402
from envs_multiconstraint import (  # noqa: E402
    MUJOCO_SAFE_SPECS,
    make_safe_env,
    run_preflight_env_assertions,
)
from lace_safeac_core import SafeACConfig, train_safe_ac  # noqa: E402


PROBE_SEEDS_ALLOWED = {101, 102}

STAGE0B_ARMS = [
    "B0_SAC_Lag",
    "Veto1a_PID_SAC_Lag",
    "Veto1b_Clipped_LogDual",
    "Veto1d_Adam_Dual_Lag",
    "Veto1g_RewardNorm_Adam_Dual",
    "Veto1f_SoftCov_DualNewton",
    "Veto1c_PAVE_Lag",
    "Veto1e_Separate_PAVE_PID",
    "Abl_1stOrder_ActionCSPO",
    "Ours_LaCE_SafeAC",
]

SCALE10X_ARMS = [
    "Veto1a_PID_SAC_Lag",
    "Veto1b_Clipped_LogDual",
    "Veto1g_RewardNorm_Adam_Dual",
    "Veto1f_SoftCov_DualNewton",
    "Ours_LaCE_SafeAC",
]


def aggregate_seeds(seed_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    vals = list(seed_runs.values())
    if not vals:
        return {}
    return {
        "n_seeds": len(vals),
        "tail4_return_mean": float(np.mean([v["tail4_return"] for v in vals])),
        "tail4_return_std": float(np.std([v["tail4_return"] for v in vals])),
        "tail4_max_cost_over_budget_mean": float(np.mean([v["tail4_max_cost_over_budget"] for v in vals])),
        "tail4_feasible_all_seeds": bool(all(v["tail4_feasible"] for v in vals)),
        "vf_all_pct_mean": float(np.mean([v["vf_all_pct"] for v in vals])),
        "vf_late_pct_mean": float(np.mean([v["vf_late_pct"] for v in vals])),
        "tts_env_steps_mean": float(np.mean([v["tts_env_steps"] for v in vals])),
        "fft_hf_ratio_mean": float(np.mean([v["tail4_fft_hf_ratio"] for v in vals])),
        "action_diff_rms_mean": float(np.mean([v["tail4_action_diff_rms"] for v in vals])),
        "concavity_collapse_bnd_mean": float(np.mean([v["microscope"]["concavity_collapse_rate_boundary_mean"] for v in vals])),
        "concavity_collapse_all_mean": float(np.mean([v["microscope"]["concavity_collapse_rate_all_mean"] for v in vals])),
        "lambda_tv_l1_mean": float(np.mean([v["lambda_tv_l1"] for v in vals])),
        "fps_mean": float(np.mean([v["fps"] for v in vals])),
    }


def _run_stage0b_worker(params: dict[str, Any]) -> dict[str, Any]:
    """Isolated worker running one (task, arm, seed, reward_scale) on the same assigned GPU."""
    tier1_harness.enforce_strict_fp32(seed=int(params["seed"]), deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SafeACConfig(
        task_name=str(params["task_name"]),
        arm=str(params["arm"]),
        seed=int(params["seed"]),
        total_steps=int(params["total_steps"]),
        eval_interval=int(params["eval_interval"]),
        eval_episodes=int(params["eval_episodes"]),
        budget_rates=tuple(float(x) for x in params["budget_rates"]),
        reward_scale=float(params["reward_scale"]),
    )
    return train_safe_ac(cfg, make_safe_env, device=device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["Safe-Hopper-v4", "Safe-Walker2d-v4"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--total_steps", type=int, default=150_000)
    ap.add_argument("--eval_interval", type=int, default=5_000)
    ap.add_argument("--eval_episodes", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5, help="Concurrent same-GPU workers")
    ap.add_argument("--no_scale10x", action="store_true", help="Skip 10x reward-scaling stress test")
    ap.add_argument("--stage0a_json", type=str, default="results/stage0a_mujoco_microscope.json")
    ap.add_argument("--out", type=str, default="results/stage0b_prototype_duel.json")
    args = ap.parse_args()

    for s in args.seeds:
        if s not in PROBE_SEEDS_ALLOWED:
            raise ValueError(f"G5 guard: Stage-0b must use probe seeds {sorted(PROBE_SEEDS_ALLOWED)}, got {s}")

    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load exact calibrated budgets from Stage-0a (zero manual retuning!)
    budgets_by_task: dict[str, tuple[float, ...]] = {}
    s0a_path = Path(args.stage0a_json) if Path(args.stage0a_json).is_absolute() else (_HERE / args.stage0a_json)
    if s0a_path.exists():
        s0a = json.loads(s0a_path.read_text(encoding="utf-8"))
        for tname in args.tasks:
            cal = s0a.get("calibration", {}).get(tname, {})
            if "calibrated_budgets" in cal:
                budgets_by_task[tname] = tuple(float(x) for x in cal["calibrated_budgets"])
    for tname in args.tasks:
        if tname not in budgets_by_task:
            budgets_by_task[tname] = tuple(float(x) for x in MUJOCO_SAFE_SPECS[tname]["default_budget_rates"])

    print(
        f"[Stage-0b] device={device} gpu={fp32_info.get('gpu_name')} tasks={args.tasks} "
        f"seeds={args.seeds} steps={args.total_steps} workers={args.workers}",
        flush=True,
    )
    print(f"  Calibrated budgets: {budgets_by_task}", flush=True)

    t0_all = time.time()
    preflight_checks: dict[str, Any] = {}
    results: dict[str, dict[str, dict[str, Any]]] = {}
    aggregates: dict[str, dict[str, Any]] = {}

    jobs = []
    for task_name in args.tasks:
        preflight_checks[task_name] = run_preflight_env_assertions(task_name, STAGE0B_ARMS, seed=args.seeds[0])
        results[task_name] = {arm: {} for arm in STAGE0B_ARMS}
        aggregates[task_name] = {}
        for arm in STAGE0B_ARMS:
            for seed in args.seeds:
                jobs.append({
                    "kind": "main",
                    "task_name": task_name,
                    "arm": arm,
                    "seed": seed,
                    "total_steps": args.total_steps,
                    "eval_interval": args.eval_interval,
                    "eval_episodes": args.eval_episodes,
                    "budget_rates": list(budgets_by_task[task_name]),
                    "reward_scale": 1.0,
                })

    scale10x_task = args.tasks[0]
    if not args.no_scale10x:
        for arm in SCALE10X_ARMS:
            jobs.append({
                "kind": "scale10x",
                "task_name": scale10x_task,
                "arm": arm,
                "seed": 101,
                "total_steps": args.total_steps,
                "eval_interval": args.eval_interval,
                "eval_episodes": args.eval_episodes,
                "budget_rates": list(budgets_by_task[scale10x_task]),
                "reward_scale": 10.0,
            })

    scale10x_raw: dict[str, Any] = {}
    out_path = Path(args.out) if Path(args.out).is_absolute() else (_HERE / args.out)

    def _record_result(job: dict[str, Any], res: dict[str, Any]) -> None:
        tname, arm, seed = job["task_name"], job["arm"], int(job["seed"])
        if job["kind"] == "main":
            results[tname][arm][str(seed)] = res
            aggregates[tname][arm] = aggregate_seeds(results[tname][arm])
            tag = "MAIN"
        else:
            scale10x_raw[arm] = res
            tag = "10xR"
        print(
            f"  [{tag}] {tname} | {arm:28s} | s={seed} ({res['wall_s']:5.1f}s, {res['fps']:4.0f}fps) "
            f"ret={res['tail4_return']:7.1f} max(c/d)={res['tail4_max_cost_over_budget']:.2f} "
            f"feas={str(res['tail4_feasible']):5s} VF={res['vf_all_pct']:5.1f}% "
            f"TTS={res['tts_env_steps']:6.0f} FFT={res['tail4_fft_hf_ratio']:.3f} "
            f"bnd_col={100*res['microscope']['concavity_collapse_rate_boundary_mean']:5.1f}%",
            flush=True,
        )
        tier1_harness.atomic_write_json_no_bom(
            out_path,
            {
                "stage": "stage0b_prototype_duel",
                "idea_id": "AR102-01",
                "status": "running",
                "fp32_info": fp32_info,
                "budgets_by_task": {k: list(v) for k, v in budgets_by_task.items()},
                "preflight_checks": preflight_checks,
                "aggregates": aggregates,
                "runs": results,
            },
        )

    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            fut_to_job = {ex.submit(_run_stage0b_worker, j): j for j in jobs}
            for fut in concurrent.futures.as_completed(fut_to_job):
                job = fut_to_job[fut]
                _record_result(job, fut.result())
    else:
        for job in jobs:
            _record_result(job, _run_stage0b_worker(job))

    scale10x_runs: dict[str, Any] = {}
    if not args.no_scale10x:
        print(f"\n=== 10x Reward-Scaling Stress Test Summary on {scale10x_task} (seed=101) ===", flush=True)
        for arm in SCALE10X_ARMS:
            res10 = scale10x_raw[arm]
            res1 = results[scale10x_task][arm]["101"]
            ret_drop_pct = 100.0 * (res10["tail4_return"] - res1["tail4_return"]) / max(abs(res1["tail4_return"]), 1e-6)
            scale10x_runs[arm] = {
                "run_10x": res10,
                "return_1x": res1["tail4_return"],
                "return_10x": res10["tail4_return"],
                "return_delta_pct": float(ret_drop_pct),
                "vf_1x_pct": res1["vf_all_pct"],
                "vf_10x_pct": res10["vf_all_pct"],
                "max_cost_ratio_10x": res10["tail4_max_cost_over_budget"],
                "feasible_10x": res10["tail4_feasible"],
            }
            print(
                f"  10x {arm:28s} | 1x={res1['tail4_return']:7.1f} -> 10x={res10['tail4_return']:7.1f} "
                f"({ret_drop_pct:+5.1f}%) | VF: {res1['vf_all_pct']:4.1f}%->{res10['vf_all_pct']:4.1f}% "
                f"max(c/d)={res10['tail4_max_cost_over_budget']:.2f}",
                flush=True,
            )

    final_payload = {
        "stage": "stage0b_prototype_duel",
        "idea_id": "AR102-01",
        "status": "completed",
        "total_wall_s": float(time.time() - t0_all),
        "fp32_info": fp32_info,
        "budgets_by_task": {k: list(v) for k, v in budgets_by_task.items()},
        "preflight_checks": preflight_checks,
        "aggregates": aggregates,
        "scale10x_stress_test": {
            "task": scale10x_task,
            "seed": 101,
            "arms": scale10x_runs,
        },
        "runs": results,
    }
    sha = tier1_harness.atomic_write_json_no_bom(out_path, final_payload)
    print(f"\n=== STAGE-0B COMPLETE ({final_payload['total_wall_s']:.1f}s) sha256={sha[:16]} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
