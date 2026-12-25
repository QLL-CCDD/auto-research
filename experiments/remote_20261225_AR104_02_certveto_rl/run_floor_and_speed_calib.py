#!/usr/bin/env python3
"""
Fast environment verification + SAC-LN (UTD=4) floor calibration & throughput benchmark
on probe_seed=101 (never touching holdout_seeds).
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tasks",
        type=str,
        default="dmcontrol:hopper-hop,dmcontrol:acrobot-swingup,dmcontrol:cartpole-swingup-sparse,metaworld:pick-place-v2,metaworld:push-v2",
    )
    ap.add_argument("--total_steps", type=int, default=40000, help="Decision steps (repeat=2 -> 80k physics steps)")
    ap.add_argument("--utd", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=str, default="results/floor_calib.json")
    args = ap.parse_args()

    tasks = [tuple(t.strip().split(":", 1)) for t in args.tasks.split(",") if t.strip()]
    gpu_info = tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    print(f"=== Floor & Speed Calibration | GPU={gpu_info['gpu_name']} | UTD={args.utd} ===", flush=True)

    env_checks: dict[str, Any] = {}
    valid_tasks: list[tuple[str, str]] = []
    for suite, task in tasks:
        tkey = f"{suite}:{task}"
        try:
            p = verify_t0_and_parity(suite, task, ["sac", "veto", "certveto_rl"], action_repeat=2)
            d = verify_seed_disjointness(suite, task, [101, 102, 103], [201, 202, 203, 204, 205], action_repeat=2)
            env_checks[tkey] = {"status": "ok", "t0_and_parity": p, "seed_disjointness": d}
            valid_tasks.append((suite, task))
            print(f"[ENV OK] {tkey} -> {p['reward_mode']} | {p['parity_config']}", flush=True)
        except Exception as exc:
            env_checks[tkey] = {"status": "error", "error": repr(exc)}
            print(f"[ENV ERR] {tkey} -> {exc!r}", flush=True)

    eval_steps = [5000, 10000, 20000, 30000, args.total_steps]
    eval_steps = sorted({min(args.total_steps, s) for s in eval_steps})

    runs: dict[str, Any] = {}
    t0 = time.perf_counter()
    if args.workers > 1 and len(valid_tasks) > 1:
        ctx = torch.multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(valid_tasks)), mp_context=ctx) as ex:
            fut_map = {
                ex.submit(
                    train_and_eval_arm,
                    suite,
                    task,
                    "sac",
                    101,
                    args.total_steps,
                    eval_steps,
                    10,
                    2,
                    {"utd": args.utd},
                    None,
                ): f"{suite}:{task}"
                for suite, task in valid_tasks
            }
            for fut in concurrent.futures.as_completed(fut_map):
                tkey = fut_map[fut]
                runs[tkey] = fut.result()
    else:
        for suite, task in valid_tasks:
            tkey = f"{suite}:{task}"
            runs[tkey] = train_and_eval_arm(
                suite=suite,
                task=task,
                arm="sac",
                seed=101,
                total_steps=args.total_steps,
                eval_steps_list=eval_steps,
                eval_episodes=10,
                action_repeat=2,
                cfg_overrides={"utd": args.utd},
                n_sweep_eval=None,
            )

    summary = {
        k: {
            "final_return": round(v["final"]["veto_off_return"], 2),
            "final_sr_pct": round(v["final"]["veto_off_sr_pct"], 2),
            "wall_sec": v["wall_sec_total"],
            "physics_steps": v["total_physics_steps"],
            "curve": [
                {
                    "phys": h["physics_step"],
                    "ret": round(h["veto_off_return"], 2),
                    "sr": round(h["veto_off_sr_pct"], 1),
                    "sig": round(h["eval_bar_sigma_pi"], 3),
                }
                for h in v["history"]
            ],
        }
        for k, v in runs.items()
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tier1_harness.atomic_write_json_no_bom(
        out_path,
        {
            "gpu_info": gpu_info,
            "env_checks": env_checks,
            "summary": summary,
            "wall_sec_total": round(time.perf_counter() - t0, 2),
        },
    )
    print("\n=== FLOOR CALIBRATION SUMMARY ===", flush=True)
    for k, s in summary.items():
        print(f"  {k:34s} | ret={s['final_return']:7.1f} | sr={s['final_sr_pct']:5.1f}% | wall={s['wall_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
