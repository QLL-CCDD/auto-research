#!/usr/bin/env python3
"""
Stage-0b Prototype Duel for AR104-02 (CertVeto-RL).

9-arm head-to-head on the SAME physical GPU under strict FP32 (allow_tf32=False):
  sac, veto, veto_qmin, veto_bc, veto_decaying_bc, veto_uncond_hinge,
  veto_cql_random, veto_thompson, certveto_rl
across 4 calibrated tasks (2 DMControl + 2 MetaWorld) on disjoint probe_seeds=[101,102,103].
Every evaluation logs BOTH Veto-ON and Veto-OFF (Zero-Veto Deployment).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
import time
from pathlib import Path
from typing import Any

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
from run_stage0a_microscope import (  # noqa: E402
    HOLDOUT_SEEDS,
    PROBE_SEEDS,
    _default_eval_decision_steps,
    aggregate_runs,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-02 Stage-0b Prototype Duel")
    ap.add_argument(
        "--tasks",
        type=str,
        default="dmcontrol:hopper-hop,dmcontrol:cartpole-swingup-sparse,metaworld:pick-place-v2,metaworld:push-v2",
    )
    ap.add_argument(
        "--arms",
        type=str,
        default="sac,veto,veto_qmin,veto_bc,veto_decaying_bc,veto_uncond_hinge,veto_cql_random,veto_thompson,certveto_rl",
    )
    ap.add_argument("--seeds", type=str, default="101,102,103")
    ap.add_argument("--total_steps", type=int, default=100000, help="Decision steps (action_repeat=2 -> 200k physics steps)")
    ap.add_argument("--eval_episodes", type=int, default=10)
    ap.add_argument("--action_repeat", type=int, default=2)
    ap.add_argument("--n_candidates", type=int, default=16)
    ap.add_argument("--wm_horizon", type=int, default=3)
    ap.add_argument("--utd", type=int, default=4)
    ap.add_argument("--lambda_bc", type=float, default=0.5)
    ap.add_argument("--lambda_dom", type=float, default=0.25)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--beta_ci", type=float, default=1.0)
    ap.add_argument("--ood_scale", type=float, default=1.25)
    ap.add_argument("--margin_mode", type=str, default="zero", choices=("zero", "scaled"))
    ap.add_argument("--fifo_window_steps", type=int, default=30000)
    ap.add_argument("--recert_interval", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=str, default="results/stage0b_duel.json")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if set(seeds) & set(HOLDOUT_SEEDS):
        raise AssertionError(f"G5 BLOCKED: Stage-0b MUST NOT touch holdout_seeds={HOLDOUT_SEEDS}, got {seeds}")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [tuple(t.strip().split(":", 1)) for t in args.tasks.split(",") if t.strip()]
    eval_steps_list = _default_eval_decision_steps(args.total_steps, args.action_repeat)

    gpu_info = tier1_harness.enforce_strict_fp32(seed=seeds[0], deterministic=True)
    print(f"=== AR104-02 Stage-0b Duel | GPU={gpu_info['gpu_name']} | UTD={args.utd} | strict_fp32=True ===", flush=True)

    prechecks: dict[str, Any] = {}
    for suite, task in tasks:
        key = f"{suite}:{task}"
        prechecks[key] = {
            "t0_and_parity": verify_t0_and_parity(suite, task, arms, action_repeat=args.action_repeat),
            "seed_disjointness": verify_seed_disjointness(
                suite, task, PROBE_SEEDS, HOLDOUT_SEEDS, action_repeat=args.action_repeat
            ),
        }

    cfg_overrides = {
        "n_candidates": args.n_candidates,
        "wm_horizon": args.wm_horizon,
        "utd": args.utd,
        "lambda_bc": args.lambda_bc,
        "lambda_dom": args.lambda_dom,
        "kappa": args.kappa,
        "beta_ci": args.beta_ci,
        "ood_scale": args.ood_scale,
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

        for seed in seeds:
            print(f"\n--- [{tkey}] Stage-0b seed={seed} wave across {len(arms)} arms (workers={args.workers}) ---", flush=True)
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
                            [4, 16, 64] if arm in ("veto", "veto_thompson", "certveto_rl") else None,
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
                        n_sweep_eval=[4, 16, 64] if arm in ("veto", "veto_thompson", "certveto_rl") else None,
                    )
                    all_runs[tkey][arm].append(res)

            for arm in arms:
                summary[tkey][arm] = aggregate_runs(all_runs[tkey][arm])

            payload_partial = {
                "stage": "stage0b_prototype_duel",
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

    comparisons: dict[str, Any] = {}
    for suite, task in tasks:
        tkey = f"{suite}:{task}"
        s = summary[tkey]
        ours = s.get("certveto_rl", {})

        def _rel_pct(a: float, b: float) -> float:
            return float(100.0 * (a - b) / max(abs(b), 1e-6))

        comp: dict[str, Any] = {}
        for base_arm in ("sac", "veto", "veto_qmin", "veto_bc", "veto_decaying_bc", "veto_uncond_hinge", "veto_cql_random", "veto_thompson"):
            if base_arm in s:
                b = s[base_arm]
                comp[f"on_ret_pct_vs_{base_arm}"] = round(_rel_pct(ours.get("veto_on_return_mean", 0.0), b.get("veto_on_return_mean", 0.0)), 2)
                comp[f"on_sr_pp_vs_{base_arm}"] = round(ours.get("veto_on_sr_pct_mean", 0.0) - b.get("veto_on_sr_pct_mean", 0.0), 2)
                comp[f"off_ret_pct_vs_{base_arm}"] = round(_rel_pct(ours.get("veto_off_return_mean", 0.0), b.get("veto_off_return_mean", 0.0)), 2)
                comp[f"off_sr_pp_vs_{base_arm}"] = round(ours.get("veto_off_sr_pct_mean", 0.0) - b.get("veto_off_sr_pct_mean", 0.0), 2)
        comparisons[tkey] = comp

    final_payload = {
        "stage": "stage0b_prototype_duel",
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
        "comparisons": comparisons,
        "runs": all_runs,
        "wall_sec_total": round(time.perf_counter() - t_global, 2),
        "status": "completed",
    }
    tier1_harness.atomic_write_json_no_bom(out_path, final_payload)
    print(f"\n=== STAGE-0B COMPLETE | wall={final_payload['wall_sec_total']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
