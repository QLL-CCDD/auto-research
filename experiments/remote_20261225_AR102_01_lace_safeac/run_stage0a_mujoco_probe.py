#!/usr/bin/env python3
"""Stage-0a Part 2: Non-Navigation m=3 Multi-Constraint MuJoCo Microscope Probe for AR102-01.

Implements External-Review P0 calibration & pathology checks:
  1. Runs unconstrained Oracle_SAC and minimal-action C_min on probe_seed=101;
  2. Zero-manual budget calibration: d_j = C_min_j + rho * (C_oracle_j - C_min_j), rho = 0.30;
  3. Runs B0_SAC_Lag, Veto1a_PID_SAC_Lag, Veto1b_Clipped_LogDual on the exact calibrated m=3 budgets;
  4. Records exact autograd concavity_collapse_rate, q_c_nonconvex_rate, m x m H_dual off-diagonal
     coupling ratio, dual_curvature_chi dynamic range P95/P05, Spearman(chi, overshoot/lamjump),
     and VF/TTS/FFT roughness.

Outputs: results/stage0a_mujoco_microscope.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
    CONSTRAINT_NAMES,
    calibrate_budgets_from_oracle,
    make_safe_env,
    measure_min_action_cost_rates,
    run_preflight_env_assertions,
)
from lace_safeac_core import SafeACConfig, train_safe_ac  # noqa: E402


PROBE_SEEDS_ALLOWED = {101, 102}


def evaluate_stage0a_gate(task_results: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Stage-0a hard pass / abort criteria strictly per contract."""
    per_task_gate: dict[str, Any] = {}
    any_task_pass = False
    all_tasks_pass = True

    for task_name, arms_dict in task_results.items():
        oracle = arms_dict["Oracle_SAC"]
        oracle_ret = max(float(oracle["tail4_return"]), 1e-6)
        b0 = arms_dict["B0_SAC_Lag"]
        pid = arms_dict["Veto1a_PID_SAC_Lag"]

        b0_ratio = float(b0["tail4_return"]) / oracle_ret
        pid_ratio = float(pid["tail4_return"]) / oracle_ret
        b0_vf = float(b0["vf_all_pct"])
        pid_vf = float(pid["vf_all_pct"])
        b0_unsaturated = (b0_ratio < 0.90) or (b0_vf >= 15.0) or (not b0["tail4_feasible"])
        pid_unsaturated = (pid_ratio < 0.90) or (pid_vf >= 15.0) or (not pid["tail4_feasible"])
        headroom_pass = bool(b0_unsaturated and pid_unsaturated)

        b0_mic = b0["microscope"]
        pid_mic = pid["microscope"]
        clip_mic = arms_dict["Veto1b_Clipped_LogDual"]["microscope"]
        mics = [b0_mic, pid_mic, clip_mic]

        max_bnd_collapse = max(float(m["concavity_collapse_rate_boundary_mean"]) for m in mics)
        max_all_collapse = max(float(m["concavity_collapse_rate_all_mean"]) for m in mics)
        collapse_pass = (max_bnd_collapse >= 0.10) or (max_all_collapse >= 0.05)

        max_chi_span = max(float(m["chi_span_p95_over_p05"]) for m in mics)
        chi_span_pass = max_chi_span >= 5.0

        best_spearman = max(
            max(float(m["spearman_chi_vs_overshoot_r"]), float(m["spearman_chi_vs_lamjump_r"]))
            for m in mics
        )
        best_overshoot_ratio = max(float(m["overshoot_ratio_high_vs_low_collapse"]) for m in mics)
        causal_pass = (best_spearman >= 0.20) or (best_overshoot_ratio >= 1.5)

        mean_offdiag = float(np.mean([float(m["offdiag_coupling_ratio_mean"]) for m in mics]))

        task_pass = bool(headroom_pass and collapse_pass and chi_span_pass and causal_pass)
        any_task_pass = any_task_pass or task_pass
        all_tasks_pass = all_tasks_pass and task_pass

        per_task_gate[task_name] = {
            "oracle_tail4_return": float(oracle["tail4_return"]),
            "oracle_tail4_cost_rates": oracle["tail4_cost_rates"],
            "calibrated_budgets": b0["budget_rates_1x"],
            "b0_return_over_oracle": b0_ratio,
            "pid_return_over_oracle": pid_ratio,
            "b0_vf_all_pct": b0_vf,
            "pid_vf_all_pct": pid_vf,
            "headroom_pass": headroom_pass,
            "max_boundary_collapse_rate": max_bnd_collapse,
            "max_all_collapse_rate": max_all_collapse,
            "collapse_pass": collapse_pass,
            "max_chi_span_p95_p05": max_chi_span,
            "chi_span_pass": chi_span_pass,
            "best_spearman_chi_overshoot_or_lamjump": best_spearman,
            "best_overshoot_ratio_hi_lo": best_overshoot_ratio,
            "causal_pass": causal_pass,
            "mean_offdiag_coupling_ratio": mean_offdiag,
            "task_pass": task_pass,
        }

    return {
        "per_task": per_task_gate,
        "all_tasks_pass": all_tasks_pass,
        "any_task_pass": any_task_pass,
        "stage0a_verdict": "PASS" if all_tasks_pass else ("PARTIAL_PASS" if any_task_pass else "HARD_ABORT"),
    }


def _run_single_arm_worker(params: dict[str, Any]) -> dict[str, Any]:
    """Isolated worker running a single (task, arm, seed) on the same assigned physical GPU."""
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
    )
    return train_safe_ac(cfg, make_safe_env, device=device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["Safe-Hopper-v4", "Safe-Walker2d-v4"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--total_steps", type=int, default=200_000)
    ap.add_argument("--rho", type=float, default=0.30, help="Budget tightness rho in d = C_min + rho*(C_oracle - C_min)")
    ap.add_argument("--eval_interval", type=int, default=5_000)
    ap.add_argument("--eval_episodes", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1, help="Concurrent same-GPU worker processes")
    ap.add_argument("--out", type=str, default="results/stage0a_mujoco_microscope.json")
    args = ap.parse_args()

    if args.seed not in PROBE_SEEDS_ALLOWED:
        raise ValueError(f"G5 guard: Stage-0a must use probe seeds {sorted(PROBE_SEEDS_ALLOWED)}, got {args.seed}")

    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = ["Oracle_SAC", "B0_SAC_Lag", "Veto1a_PID_SAC_Lag", "Veto1b_Clipped_LogDual"]

    print(
        f"[Stage-0a m=3] device={device} gpu={fp32_info.get('gpu_name')} "
        f"seed={args.seed} steps={args.total_steps} rho={args.rho} workers={args.workers}",
        flush=True,
    )
    t0_all = time.time()

    preflight_checks: dict[str, Any] = {}
    calibration_info: dict[str, Any] = {}
    task_results: dict[str, Any] = {t: {} for t in args.tasks}
    c_mins: dict[str, np.ndarray] = {}

    for task_name in args.tasks:
        print(f"\n=== Preflight assertions for {task_name} ===", flush=True)
        preflight_checks[task_name] = run_preflight_env_assertions(task_name, arms, seed=args.seed)
        print(
            f"  t0_leakage={preflight_checks[task_name]['t0_leakage']} "
            f"| arm_parity=OK ({len(preflight_checks[task_name]['arm_parity']['arms_checked'])} arms)",
            flush=True,
        )
        c_mins[task_name] = measure_min_action_cost_rates(task_name, gamma=0.99, n_episodes=10, seed=args.seed)
        print(f"  C_min({CONSTRAINT_NAMES}) = {np.round(c_mins[task_name], 4).tolist()}", flush=True)

    # Phase A: Run Oracle_SAC across all tasks (in parallel when workers > 1) to calibrate budgets
    oracle_jobs = [
        {
            "task_name": t,
            "arm": "Oracle_SAC",
            "seed": args.seed,
            "total_steps": args.total_steps,
            "eval_interval": args.eval_interval,
            "eval_episodes": args.eval_episodes,
            "budget_rates": [0.20, 0.20, 0.20],
        }
        for t in args.tasks
    ]
    if args.workers > 1 and len(oracle_jobs) > 1:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(oracle_jobs)), mp_context=ctx) as ex:
            oracle_outs = list(ex.map(_run_single_arm_worker, oracle_jobs))
    else:
        oracle_outs = [_run_single_arm_worker(j) for j in oracle_jobs]

    budgets_by_task: dict[str, np.ndarray] = {}
    for task_name, oracle_res in zip(args.tasks, oracle_outs):
        task_results[task_name]["Oracle_SAC"] = oracle_res
        c_oracle = np.asarray(oracle_res["tail4_cost_rates"], dtype=np.float64)
        budgets = calibrate_budgets_from_oracle(c_oracle, c_mins[task_name], rho=args.rho)
        budgets_by_task[task_name] = budgets
        calibration_info[task_name] = {
            "constraint_names": list(CONSTRAINT_NAMES),
            "rho": float(args.rho),
            "c_min": [float(x) for x in c_mins[task_name]],
            "c_oracle": [float(x) for x in c_oracle],
            "calibrated_budgets": [float(x) for x in budgets],
            "oracle_tail4_return": float(oracle_res["tail4_return"]),
        }
        print(
            f"  DONE {task_name} Oracle_SAC ({oracle_res['wall_s']:5.1f}s, {oracle_res['fps']:5.0f} fps) | "
            f"ret={oracle_res['tail4_return']:7.1f} C_oracle={np.round(c_oracle, 3).tolist()} "
            f"-> CALIBRATED d_rate={np.round(budgets, 3).tolist()}",
            flush=True,
        )

    # Save incremental checkpoint after Oracle calibration
    tier1_harness.atomic_write_json_no_bom(
        _HERE / args.out,
        {
            "stage": "stage0a_part2_mujoco_microscope",
            "idea_id": "AR102-01",
            "status": "running_baselines",
            "seed": args.seed,
            "fp32_info": fp32_info,
            "preflight_checks": preflight_checks,
            "calibration": calibration_info,
            "tasks": task_results,
        },
    )

    # Phase B: Run all constrained baselines on exact calibrated budgets (parallel same-GPU if workers > 1)
    baseline_jobs = []
    for task_name in args.tasks:
        for arm in ("B0_SAC_Lag", "Veto1a_PID_SAC_Lag", "Veto1b_Clipped_LogDual"):
            baseline_jobs.append({
                "task_name": task_name,
                "arm": arm,
                "seed": args.seed,
                "total_steps": args.total_steps,
                "eval_interval": args.eval_interval,
                "eval_episodes": args.eval_episodes,
                "budget_rates": [float(x) for x in budgets_by_task[task_name]],
            })

    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            fut_to_job = {ex.submit(_run_single_arm_worker, j): j for j in baseline_jobs}
            for fut in concurrent.futures.as_completed(fut_to_job):
                res = fut.result()
                tname, arm = res["task_name"], res["arm"]
                task_results[tname][arm] = res
                m = res["microscope"]
                print(
                    f"  DONE {tname} | {arm:24s} ({res['wall_s']:5.1f}s, {res['fps']:5.0f} fps) | "
                    f"ret={res['tail4_return']:7.1f} max(c/d)={res['tail4_max_cost_over_budget']:.2f} "
                    f"VF={res['vf_all_pct']:5.1f}% TTS={res['tts_env_steps']:6.0f} FFT={res['tail4_fft_hf_ratio']:.3f} | "
                    f"bnd_col={100*m['concavity_collapse_rate_boundary_mean']:5.1f}% "
                    f"all_col={100*m['concavity_collapse_rate_all_mean']:5.1f}% "
                    f"qc_nc={100*m['q_c_nonconvex_rate_all_mean']:5.1f}% "
                    f"offdiag={m['offdiag_coupling_ratio_mean']:.2f} "
                    f"chi_span={m['chi_span_p95_over_p05']:6.1f}x "
                    f"rho_ov={m['spearman_chi_vs_overshoot_r']:+.3f} "
                    f"rho_lj={m['spearman_chi_vs_lamjump_r']:+.3f} "
                    f"ov_ratio={m['overshoot_ratio_high_vs_low_collapse']:.2f}x",
                    flush=True,
                )
    else:
        for j in baseline_jobs:
            res = _run_single_arm_worker(j)
            tname, arm = res["task_name"], res["arm"]
            task_results[tname][arm] = res
            m = res["microscope"]
            print(
                f"  DONE {tname} | {arm:24s} ({res['wall_s']:5.1f}s, {res['fps']:5.0f} fps) | "
                f"ret={res['tail4_return']:7.1f} max(c/d)={res['tail4_max_cost_over_budget']:.2f} "
                f"VF={res['vf_all_pct']:5.1f}% TTS={res['tts_env_steps']:6.0f} FFT={res['tail4_fft_hf_ratio']:.3f} | "
                f"bnd_col={100*m['concavity_collapse_rate_boundary_mean']:5.1f}% "
                f"all_col={100*m['concavity_collapse_rate_all_mean']:5.1f}% "
                f"qc_nc={100*m['q_c_nonconvex_rate_all_mean']:5.1f}% "
                f"offdiag={m['offdiag_coupling_ratio_mean']:.2f} "
                f"chi_span={m['chi_span_p95_over_p05']:6.1f}x "
                f"rho_ov={m['spearman_chi_vs_overshoot_r']:+.3f} "
                f"rho_lj={m['spearman_chi_vs_lamjump_r']:+.3f} "
                f"ov_ratio={m['overshoot_ratio_high_vs_low_collapse']:.2f}x",
                flush=True,
            )

    gate = evaluate_stage0a_gate(task_results)
    final_payload = {
        "stage": "stage0a_part2_mujoco_microscope",
        "idea_id": "AR102-01",
        "status": "completed",
        "seed": args.seed,
        "total_wall_s": float(time.time() - t0_all),
        "fp32_info": fp32_info,
        "preflight_checks": preflight_checks,
        "calibration": calibration_info,
        "gate_evaluation": gate,
        "tasks": task_results,
    }
    sha = tier1_harness.atomic_write_json_no_bom(_HERE / args.out, final_payload)
    print(f"\n=== STAGE-0A COMPLETE ({final_payload['total_wall_s']:.1f}s) sha256={sha[:16]} ===", flush=True)
    print(f"VERDICT: {gate['stage0a_verdict']}", flush=True)
    for tname, g in gate["per_task"].items():
        print(f"  {tname}: {g}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
