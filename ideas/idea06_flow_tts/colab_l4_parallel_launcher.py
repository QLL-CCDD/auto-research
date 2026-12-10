#!/usr/bin/env python3
"""
6x Parallel Multi-Process GPU Saturator for Colab NVIDIA L4 (22.5 GB VRAM / 53 GB RAM / 12 vCPU).
Fixes the 4% single-process MuJoCo CPU bottleneck by running W=6 concurrent FP32 SmolVLA-v2 workers
(~14.5 / 22.5 GB VRAM, ~22 / 53 GB RAM) -> ~5-6x wall-clock speedup and high L4 GPU utilization!
Reuses SmolVLAFlowTTSEngine & eval_one from /content/colab_overnight_smolvla_scaling.py.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from typing import List, Tuple

sys.path.insert(0, "/content")
from colab_overnight_smolvla_scaling import (
    OUT_DIR,
    GPUPerfMonitor,
    SmolVLAFlowTTSEngine,
    eval_one,
)


def build_task_queue() -> List[Tuple[str, str, str, int, int, int]]:
    """Returns list of (tag, suite, method, n_samples, n_trials, seed) ordered by highest scientific value."""
    tasks: List[Tuple[str, str, str, int, int, int]] = []
    # P1: 4/4 All-LIBERO Main Table for SmolVLA-v2 (720d, 30 paired CRN eps/suite = 120 paired eps)
    m8 = ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "euler_1step", "medoid_bon", "mean_bon", "bid_coh"]
    for suite in ["libero_10", "libero_goal", "libero_spatial", "libero_object"]:
        for m in m8:
            tasks.append(("P1_4suites30", suite, m, 8 if m not in ("vanilla", "euler_1step") else 1, 3, 7))

    # P2: Test-Time Scaling Law N in {1, 2, 4, 8, 16, 32} on LIBERO-10 + LIBERO-Spatial (20 eps)
    for suite in ["libero_10", "libero_spatial"]:
        for N in [1, 2, 4, 8, 16, 32]:
            ms = ["vanilla"] if N == 1 else ["tweedie_proj", "tweedie_basin", "tweedie_max", "medoid_bon", "mean_bon"]
            for m in ms:
                tasks.append(("P2_Nscaling", suite, m, N, 2, 7))

    # P3: 3-Seed Stability (seeds=42, 123) on LIBERO-10 + LIBERO-Goal + LIBERO-Spatial (20 eps)
    for seed in [42, 123]:
        for suite in ["libero_10", "libero_goal", "libero_spatial"]:
            for m in ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "medoid_bon", "mean_bon", "bid_coh"]:
                tasks.append(("P3_3seed", suite, m, 8 if m != "vanilla" else 1, 2, seed))
    return tasks


def run_worker(worker_id: int, num_workers: int) -> None:
    tasks = build_task_queue()
    my_tasks = [t for idx, t in enumerate(tasks) if (idx % num_workers) == worker_id]
    out_path = os.path.join(OUT_DIR, f"colab_l4_par_w{worker_id}.json")
    data = json.load(open(out_path)) if os.path.exists(out_path) else {"worker_id": worker_id, "runs": {}}

    # Stagger model loads slightly to avoid peak CPU/disk spike at t=0
    time.sleep(worker_id * 3.0)
    engine = SmolVLAFlowTTSEngine("lerobot/smolvla_libero", device="cuda")
    print(f"[W{worker_id}] Ready! Assigned {len(my_tasks)}/{len(tasks)} tasks.", flush=True)

    for tag, suite, method, N, n_trials, seed in my_tasks:
        key = f"{tag}__{suite}__s{seed}__N{N}__{method}"
        if key in data["runs"]:
            continue
        rec = eval_one(engine, suite, method, n_samples=N, n_trials=n_trials, seed=seed)
        rec["tag"] = tag
        data["runs"][key] = rec
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, out_path)
        print(
            f"[W{worker_id} {tag:11s} {suite:14s} s={seed:3d} N={N:2d} {method:13s}] "
            f"SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) | lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
            flush=True,
        )
    print(f"[W{worker_id}] ALL {len(my_tasks)} ASSIGNED TASKS DONE!", flush=True)


def run_master(num_workers: int) -> None:
    import torch
    gpu_name = torch.cuda.get_device_name(0)
    ncpu = os.cpu_count() or 4
    w = min(num_workers, max(2, ncpu // 2))
    print(f"=== COLAB L4 PARALLEL MASTER | GPU={gpu_name} | vCPU={ncpu} | launching W={w} workers (FP32) ===", flush=True)
    # Pre-warm HF cache once in master before spawning workers so no download race!
    _ = SmolVLAFlowTTSEngine("lerobot/smolvla_libero", device="cpu")
    del _
    mon = GPUPerfMonitor(os.path.join(OUT_DIR, "colab_l4_parallel_perf.csv"), interval_s=30.0)
    mon.start()

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })

    procs = []
    for wid in range(w):
        p = subprocess.Popen(
            [sys.executable, "-u", __file__, "--worker_id", str(wid), "--num_workers", str(w)],
            env=env,
        )
        procs.append((wid, p))

    last_report = time.time()
    while any(p.poll() is None for _, p in procs):
        time.sleep(30)
        if time.time() - last_report >= 120:
            last_report = time.time()
            done_cnt = 0
            for wid in range(w):
                fp = os.path.join(OUT_DIR, f"colab_l4_par_w{wid}.json")
                if os.path.exists(fp):
                    try:
                        done_cnt += len(json.load(open(fp)).get("runs", {}))
                    except Exception:
                        pass
            alive = sum(1 for _, p in procs if p.poll() is None)
            print(f"[MASTER PERF] alive={alive}/{w} | completed_jobs={done_cnt}/{len(build_task_queue())} | {mon.summary()}", flush=True)

    mon.stop()
    rcs = {wid: p.returncode for wid, p in procs}
    print(f"=== COLAB L4 PARALLEL MASTER FINISHED | rcs={rcs} | PERF={mon.summary()} ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker_id", type=int, default=-1)
    ap.add_argument("--num_workers", type=int, default=6)
    args = ap.parse_args()
    if args.worker_id >= 0:
        run_worker(args.worker_id, args.num_workers)
    else:
        run_master(args.num_workers)
