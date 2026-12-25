"""Parallel single-GPU slice launcher for AR101-01 Stage-0b (all 10 arms on same physical GPU)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from run_stage0b_dmc import ALL_ARMS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=str, required=True)
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--action-repeat", type=int, required=True)
    ap.add_argument("--gamma", type=float, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--train-steps", type=int, default=500000)
    ap.add_argument("--utd", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=50000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--max-parallel", type=int, default=5)
    ap.add_argument("--arms", type=str, nargs="*", default=None)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent / "run_stage0b_dmc.py"
    reg = f"g{args.gamma:.3f}_ar{args.action_repeat}"
    arms_to_run = args.arms if args.arms else ALL_ARMS

    jobs: list[tuple[str, Path, list[str]]] = []
    for seed in args.seeds:
        for arm in arms_to_run:
            tag = f"{args.domain}_{args.task}_{reg}_s{seed}_{arm}"
            out_json = out_dir / f"run_{tag}.json"
            if out_json.exists() and out_json.stat().st_size > 100:
                print(f"[SKIP existing] {out_json.name}", flush=True)
                continue
            cmd = [
                sys.executable,
                "-u",
                str(script),
                "--mode", "run",
                "--domain", args.domain,
                "--task", args.task,
                "--action-repeat", str(args.action_repeat),
                "--gamma", str(args.gamma),
                "--seed", str(seed),
                "--arm", arm,
                "--train-steps", str(args.train_steps),
                "--utd", str(args.utd),
                "--eval-every", str(args.eval_every),
                "--eval-episodes", str(args.eval_episodes),
                "--out", str(out_json),
            ]
            jobs.append((tag, out_json, cmd))

    print(
        f"[SLICE START] {args.domain}-{args.task} {reg} | queued={len(jobs)} | max_parallel={args.max_parallel}",
        flush=True,
    )
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["MUJOCO_GL"] = "egl"

    t0 = time.perf_counter()
    running: list[tuple[str, subprocess.Popen]] = []
    failed: list[tuple[str, int]] = []
    pending = list(jobs)

    while pending or running:
        while pending and len(running) < args.max_parallel:
            tag, _, cmd = pending.pop(0)
            print(f"[LAUNCH] {tag} (active={len(running)+1}, rem={len(pending)})", flush=True)
            proc = subprocess.Popen(cmd, env=env)
            running.append((tag, proc))
        time.sleep(2.0)
        still: list[tuple[str, subprocess.Popen]] = []
        for tag, proc in running:
            rc = proc.poll()
            if rc is None:
                still.append((tag, proc))
            else:
                elapsed = time.perf_counter() - t0
                print(f"[EXIT rc={rc}] {tag} (t={elapsed:.0f}s)", flush=True)
                if rc != 0:
                    failed.append((tag, rc))
        running = still

    total = time.perf_counter() - t0
    print(f"[SLICE DONE] {args.domain}-{args.task} {reg} | total={total:.1f}s | failed={failed}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
