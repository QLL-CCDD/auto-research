#!/usr/bin/env python3
"""
Stage-0a Microscope Probe & Floor Calibration for AR104-02 (CertVeto-RL).

Incorporates all strategy-audit P0 patches:
  - Base SAC-LN (UTD=4) floor gate calibration (verify 20%-75% non-saturated headroom)
  - MetaWorld explicitly locked to native v2 dense reward
  - Phased curves (0-20k vs 50k-200k physics steps) logging bar_sigma_pi(t), std_i(J_hat_i),
    rejected-action Q overestimation rate, and Veto-ON / Veto-OFF Zero-Veto Deployment gap
  - Toxic baselines included directly in Stage-0a:
      sac, veto, veto_thompson, veto_ucb, veto_bc, veto_decaying_bc, veto_uncond_hinge, certveto_rl
  - Disjoint probe_seeds=[101, 102, 103] (holdout_seeds=[201..205] strictly forbidden)
  - Strict torch.float32 (allow_tf32=False), same physical GPU for all arms
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent, _THIS_DIR.parent.parent / "common"):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness  # noqa: E402
from certveto_core import (  # noqa: E402
    train_and_eval_arm,
    verify_seed_disjointness,
    verify_t0_and_parity,
)

PROBE_SEEDS = [101, 102, 103]
HOLDOUT_SEEDS = [201, 202, 203, 204, 205]


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {}
    on_rets = [r["final"]["veto_on_return"] for r in runs]
    off_rets = [r["final"]["veto_off_return"] for r in runs]
    on_srs = [r["final"]["veto_on_sr_pct"] for r in runs]
    off_srs = [r["final"]["veto_off_sr_pct"] for r in runs]
    gap_pcts = [r["final"]["zero_veto_gap"]["return_drop_pct"] for r in runs]
    gap_srs = [r["final"]["zero_veto_gap"]["sr_drop_pp"] for r in runs]
    q_overs = [r["final"]["eval_rejected_q_overest_rate"] for r in runs]
    train_q_overs = [r["final"]["train_q_overest_rate"] for r in runs]
    oods = [r["final"]["train_ood_exec_rate"] for r in runs]
    ents = [r["final"]["policy_entropy"] for r in runs]
    sigmas = [r["final"]["eval_bar_sigma_pi"] for r in runs]
    stdjs = [r["final"]["eval_std_j_hat"] for r in runs]

    # Phased aggregation: early (0-20k physics steps) vs late (50k-200k physics steps)
    phased: dict[str, Any] = {}
    for phase_name in ("early_0_20k", "mid_20k_50k", "late_50k_200k"):
        snaps = [h for r in runs for h in r["history"] if h.get("phase") == phase_name]
        if snaps:
            phased[phase_name] = {
                "n_snaps": len(snaps),
                "veto_on_return": float(np.mean([h["veto_on_return"] for h in snaps])),
                "veto_off_return": float(np.mean([h["veto_off_return"] for h in snaps])),
                "veto_on_sr_pct": float(np.mean([h["veto_on_sr_pct"] for h in snaps])),
                "veto_off_sr_pct": float(np.mean([h["veto_off_sr_pct"] for h in snaps])),
                "zero_veto_gap_ret_pct": float(np.mean([h["zero_veto_gap"]["return_drop_pct"] for h in snaps])),
                "zero_veto_gap_sr_pp": float(np.mean([h["zero_veto_gap"]["sr_drop_pp"] for h in snaps])),
                "eval_rejected_q_overest_rate": float(np.mean([h["eval_rejected_q_overest_rate"] for h in snaps])),
                "eval_bar_sigma_pi": float(np.mean([h["eval_bar_sigma_pi"] for h in snaps])),
                "eval_std_j_hat": float(np.mean([h["eval_std_j_hat"] for h in snaps])),
                "policy_entropy": float(np.mean([h["policy_entropy"] for h in snaps])),
                "recert_keep_rate": float(np.mean([h["recert_keep_rate"] for h in snaps])),
            }

    # Per-step mean curve across seeds
    curve: list[dict[str, Any]] = []
    if runs[0].get("history"):
        n_pts = len(runs[0]["history"])
        for idx in range(n_pts):
            pts = [r["history"][idx] for r in runs if len(r["history"]) > idx]
            curve.append({
                "physics_step": int(pts[0]["physics_step"]),
                "veto_on_return": float(np.mean([p["veto_on_return"] for p in pts])),
                "veto_off_return": float(np.mean([p["veto_off_return"] for p in pts])),
                "veto_on_sr_pct": float(np.mean([p["veto_on_sr_pct"] for p in pts])),
                "veto_off_sr_pct": float(np.mean([p["veto_off_sr_pct"] for p in pts])),
                "zero_veto_gap_ret_pct": float(np.mean([p["zero_veto_gap"]["return_drop_pct"] for p in pts])),
                "zero_veto_gap_sr_pp": float(np.mean([p["zero_veto_gap"]["sr_drop_pp"] for p in pts])),
                "eval_rejected_q_overest_rate": float(np.mean([p["eval_rejected_q_overest_rate"] for p in pts])),
                "eval_bar_sigma_pi": float(np.mean([p["eval_bar_sigma_pi"] for p in pts])),
                "eval_std_j_hat": float(np.mean([p["eval_std_j_hat"] for p in pts])),
                "policy_entropy": float(np.mean([p["policy_entropy"] for p in pts])),
                "train_ood_exec_rate": float(np.mean([p["train_ood_exec_rate"] for p in pts])),
            })

    n_scaling_agg: dict[str, Any] = {}
    if runs[0].get("n_scaling_probe"):
        for nk in runs[0]["n_scaling_probe"]:
            n_scaling_agg[nk] = {
                "mean_return": float(np.mean([r["n_scaling_probe"][nk]["mean_return"] for r in runs])),
                "sr_pct": float(np.mean([r["n_scaling_probe"][nk]["sr_pct"] for r in runs])),
                "ood_exec_rate": float(np.mean([r["n_scaling_probe"][nk]["ood_exec_rate"] for r in runs])),
                "rejected_q_overest_rate": float(
                    np.mean([r["n_scaling_probe"][nk]["rejected_q_overest_rate"] for r in runs])
                ),
            }

    return {
        "n_seeds": len(runs),
        "veto_on_return_mean": float(np.mean(on_rets)),
        "veto_on_return_std": float(np.std(on_rets)),
        "veto_off_return_mean": float(np.mean(off_rets)),
        "veto_off_return_std": float(np.std(off_rets)),
        "veto_on_sr_pct_mean": float(np.mean(on_srs)),
        "veto_off_sr_pct_mean": float(np.mean(off_srs)),
        "zero_veto_gap_ret_pct_mean": float(np.mean(gap_pcts)),
        "zero_veto_gap_sr_pp_mean": float(np.mean(gap_srs)),
        "eval_rejected_q_overest_rate_mean": float(np.mean(q_overs)),
        "train_rejected_q_overest_rate_mean": float(np.mean(train_q_overs)),
        "train_ood_exec_rate_mean": float(np.mean(oods)),
        "policy_entropy_mean": float(np.mean(ents)),
        "eval_bar_sigma_pi_mean": float(np.mean(sigmas)),
        "eval_std_j_hat_mean": float(np.mean(stdjs)),
        "phased": phased,
        "curve": curve,
        "n_scaling_probe": n_scaling_agg,
    }


def _default_eval_decision_steps(total_decision_steps: int, action_repeat: int) -> list[int]:
    """Dense early checkpoints (10k, 20k phys) + mid/late checkpoints (40k, 60k, ..., total)."""
    phys_targets = [10_000, 20_000, 40_000, 60_000, 80_000, 100_000, 120_000, 150_000, 200_000]
    steps = sorted({min(total_decision_steps, p // action_repeat) for p in phys_targets if (p // action_repeat) <= total_decision_steps})
    if total_decision_steps not in steps:
        steps.append(total_decision_steps)
    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-02 Stage-0a Microscope Probe")
    ap.add_argument(
        "--tasks",
        type=str,
        default="dmcontrol:hopper-hop,metaworld:pick-place-v2",
        help="Comma-separated suite:task list",
    )
    ap.add_argument(
        "--arms",
        type=str,
        default="sac,veto,veto_thompson,veto_ucb,veto_bc,veto_decaying_bc,veto_uncond_hinge,certveto_rl",
        help="Comma-separated arms to compare on the SAME physical GPU",
    )
    ap.add_argument("--seeds", type=str, default="101,102,103")
    ap.add_argument("--total_steps", type=int, default=75000, help="Decision steps (action_repeat=2 -> 150k physics steps)")
    ap.add_argument("--eval_episodes", type=int, default=10)
    ap.add_argument("--action_repeat", type=int, default=2)
    ap.add_argument("--n_candidates", type=int, default=16)
    ap.add_argument("--wm_horizon", type=int, default=3)
    ap.add_argument("--utd", type=int, default=4)
    ap.add_argument("--lambda_bc", type=float, default=0.5)
    ap.add_argument("--lambda_dom", type=float, default=0.25)
    ap.add_argument("--margin_mode", type=str, default="zero", choices=("zero", "scaled"))
    ap.add_argument("--fifo_window_steps", type=int, default=30000)
    ap.add_argument("--recert_interval", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=str, default="results/stage0a_microscope.json")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if set(seeds) & set(HOLDOUT_SEEDS):
        raise AssertionError(f"G5 BLOCKED: Stage-0a MUST NOT touch holdout_seeds={HOLDOUT_SEEDS}, got {seeds}")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [tuple(t.strip().split(":", 1)) for t in args.tasks.split(",") if t.strip()]
    eval_steps_list = _default_eval_decision_steps(args.total_steps, args.action_repeat)

    gpu_info = tier1_harness.enforce_strict_fp32(seed=seeds[0], deterministic=True)
    print(f"=== AR104-02 Stage-0a Microscope | GPU={gpu_info['gpu_name']} | UTD={args.utd} | strict_fp32=True ===", flush=True)

    prechecks: dict[str, Any] = {}
    for suite, task in tasks:
        key = f"{suite}:{task}"
        prechecks[key] = {
            "t0_and_parity": verify_t0_and_parity(suite, task, arms, action_repeat=args.action_repeat),
            "seed_disjointness": verify_seed_disjointness(
                suite, task, PROBE_SEEDS, HOLDOUT_SEEDS, action_repeat=args.action_repeat
            ),
        }
        print(
            f"[PRECHECK OK] {key}: reward_mode={prechecks[key]['t0_and_parity']['reward_mode']} "
            f"parity={prechecks[key]['t0_and_parity']['parity_config']}",
            flush=True,
        )

    cfg_overrides = {
        "n_candidates": args.n_candidates,
        "wm_horizon": args.wm_horizon,
        "utd": args.utd,
        "lambda_bc": args.lambda_bc,
        "lambda_dom": args.lambda_dom,
        "margin_mode": args.margin_mode,
        "fifo_window_steps": args.fifo_window_steps,
        "recert_interval": args.recert_interval,
    }

    t_global = time.perf_counter()
    all_runs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    summary: dict[str, dict[str, Any]] = {}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for suite, task in tasks:
        tkey = f"{suite}:{task}"
        all_runs[tkey] = {arm: [] for arm in arms}
        summary[tkey] = {}

        # Balanced wave scheduling: for each seed wave, run all arms concurrently on the SAME physical GPU
        # so every arm experiences identical GPU load and results checkpoint after each full seed wave!
        for seed in seeds:
            print(f"\n--- [{tkey}] Starting seed={seed} wave across {len(arms)} arms (workers={args.workers}) ---", flush=True)
            if args.workers > 1 and len(arms) > 1:
                ctx = torch.multiprocessing.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(args.workers, len(arms)), mp_context=ctx
                ) as ex:
                    fut_map = {
                        ex.submit(
                            train_and_eval_arm,
                            suite,
                            task,
                            arm,
                            seed,
                            args.total_steps,
                            eval_steps_list,
                            args.eval_episodes,
                            args.action_repeat,
                            cfg_overrides,
                            [4, 16, 64] if arm in ("veto", "veto_thompson", "veto_ucb", "certveto_rl") else None,
                        ): arm
                        for arm in arms
                    }
                    for fut in concurrent.futures.as_completed(fut_map):
                        arm_done = fut_map[fut]
                        all_runs[tkey][arm_done].append(fut.result())
            else:
                for arm in arms:
                    res = train_and_eval_arm(
                        suite=suite,
                        task=task,
                        arm=arm,
                        seed=seed,
                        total_steps=args.total_steps,
                        eval_steps_list=eval_steps_list,
                        eval_episodes=args.eval_episodes,
                        action_repeat=args.action_repeat,
                        cfg_overrides=cfg_overrides,
                        n_sweep_eval=[4, 16, 64] if arm in ("veto", "veto_thompson", "veto_ucb", "certveto_rl") else None,
                    )
                    all_runs[tkey][arm].append(res)

            for arm in arms:
                summary[tkey][arm] = aggregate_runs(all_runs[tkey][arm])

            payload_partial = {
                "stage": "stage0a_microscope",
                "idea_id": "AR104-02",
                "gpu_info": gpu_info,
                "protocol": {
                    "tasks": [f"{s}:{t}" for s, t in tasks],
                    "arms": arms,
                    "seeds": seeds,
                    "total_decision_steps": args.total_steps,
                    "total_physics_steps": args.total_steps * args.action_repeat,
                    "action_repeat": args.action_repeat,
                    "eval_decision_steps": eval_steps_list,
                    "eval_episodes": args.eval_episodes,
                    "n_candidates": args.n_candidates,
                    "wm_horizon": args.wm_horizon,
                    "utd": args.utd,
                    "margin_mode": args.margin_mode,
                    "fifo_window_steps": args.fifo_window_steps,
                    "recert_interval": args.recert_interval,
                    "max_steps": 1000 // args.action_repeat,
                },
                "prechecks": prechecks,
                "summary": summary,
                "runs": all_runs,
                "wall_sec_total": round(time.perf_counter() - t_global, 2),
                "status": f"completed_seed_{seed}",
            }
            tier1_harness.atomic_write_json_no_bom(out_path, payload_partial)

    gate_diag: dict[str, Any] = {}
    any_pathology_triggered = False
    for suite, task in tasks:
        tkey = f"{suite}:{task}"
        veto_sum = summary[tkey].get("veto", {})
        th_sum = summary[tkey].get("veto_thompson", {})
        ucb_sum = summary[tkey].get("veto_ucb", {})

        late = veto_sum.get("phased", {}).get("late_50k_200k", {})
        early = veto_sum.get("phased", {}).get("early_0_20k", {})

        gap_ret_pct = veto_sum.get("zero_veto_gap_ret_pct_mean", 0.0)
        gap_sr_pp = veto_sum.get("zero_veto_gap_sr_pp_mean", 0.0)
        q_ov = veto_sum.get("eval_rejected_q_overest_rate_mean", 0.0) * 100.0
        late_q_ov = late.get("eval_rejected_q_overest_rate", 0.0) * 100.0
        late_gap_ret = late.get("zero_veto_gap_ret_pct", 0.0)
        late_gap_sr = late.get("zero_veto_gap_sr_pp", 0.0)

        th_ood4 = th_sum.get("n_scaling_probe", {}).get("4", {}).get("ood_exec_rate", 0.0) * 100.0
        th_ood64 = th_sum.get("n_scaling_probe", {}).get("64", {}).get("ood_exec_rate", 0.0) * 100.0
        ucb_ood4 = ucb_sum.get("n_scaling_probe", {}).get("4", {}).get("ood_exec_rate", 0.0) * 100.0
        ucb_ood64 = ucb_sum.get("n_scaling_probe", {}).get("64", {}).get("ood_exec_rate", 0.0) * 100.0

        triggered = (
            (gap_ret_pct >= 15.0)
            or (gap_sr_pp >= 10.0)
            or (q_ov >= 30.0)
            or (late_gap_ret >= 15.0)
            or (late_gap_sr >= 10.0)
            or (late_q_ov >= 30.0)
            or ((th_ood64 - th_ood4) >= 5.0)
            or ((ucb_ood64 - ucb_ood4) >= 5.0)
        )
        if triggered:
            any_pathology_triggered = True
        gate_diag[tkey] = {
            "veto_final_gap_ret_pct": round(gap_ret_pct, 2),
            "veto_final_gap_sr_pp": round(gap_sr_pp, 2),
            "veto_final_q_overest_pct": round(q_ov, 2),
            "veto_early_0_20k_gap_ret_pct": round(early.get("zero_veto_gap_ret_pct", 0.0), 2),
            "veto_early_0_20k_q_overest_pct": round(early.get("eval_rejected_q_overest_rate", 0.0) * 100.0, 2),
            "veto_early_0_20k_bar_sigma_pi": round(early.get("eval_bar_sigma_pi", 0.0), 4),
            "veto_early_0_20k_std_j_hat": round(early.get("eval_std_j_hat", 0.0), 4),
            "veto_late_50k_200k_gap_ret_pct": round(late_gap_ret, 2),
            "veto_late_50k_200k_gap_sr_pp": round(late_gap_sr, 2),
            "veto_late_50k_200k_q_overest_pct": round(late_q_ov, 2),
            "veto_late_50k_200k_bar_sigma_pi": round(late.get("eval_bar_sigma_pi", 0.0), 4),
            "veto_late_50k_200k_std_j_hat": round(late.get("eval_std_j_hat", 0.0), 4),
            "thompson_ood_n4_pct": round(th_ood4, 2),
            "thompson_ood_n64_pct": round(th_ood64, 2),
            "ucb_ood_n4_pct": round(ucb_ood4, 2),
            "ucb_ood_n64_pct": round(ucb_ood64, 2),
            "pathology_signal": "PRESENT" if triggered else "ABSENT",
        }

    final_payload = {
        "stage": "stage0a_microscope",
        "idea_id": "AR104-02",
        "gpu_info": gpu_info,
        "protocol": {
            "tasks": [f"{s}:{t}" for s, t in tasks],
            "arms": arms,
            "seeds": seeds,
            "total_decision_steps": args.total_steps,
            "total_physics_steps": args.total_steps * args.action_repeat,
            "action_repeat": args.action_repeat,
            "eval_decision_steps": eval_steps_list,
            "eval_episodes": args.eval_episodes,
            "n_candidates": args.n_candidates,
            "wm_horizon": args.wm_horizon,
            "utd": args.utd,
            "margin_mode": args.margin_mode,
            "fifo_window_steps": args.fifo_window_steps,
            "recert_interval": args.recert_interval,
            "max_steps": 1000 // args.action_repeat,
        },
        "prechecks": prechecks,
        "summary": summary,
        "gate_diagnostics": gate_diag,
        "stage0a_verdict": "PASS" if any_pathology_triggered else "STOP_NO_PATHOLOGY",
        "runs": all_runs,
        "wall_sec_total": round(time.perf_counter() - t_global, 2),
        "status": "completed",
    }
    tier1_harness.atomic_write_json_no_bom(out_path, final_payload)
    print(f"\n=== STAGE-0A COMPLETE | VERDICT={final_payload['stage0a_verdict']} | wall={final_payload['wall_sec_total']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
