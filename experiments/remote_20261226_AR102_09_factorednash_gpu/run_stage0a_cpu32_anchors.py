#!/usr/bin/env python3
"""0-GPU Standalone Exact Full-N Warmed 32-Core CPU Anchors for AR102-09 Stage-0a.

Strictly enforces CUDA_VISIBLE_DEVICES="" (0 GPU processes, 0 VRAM, never blocks A100 queue slots!).
Measures 100% UN-EXTRAPOLATED full-N wall-clock times across DEV_SEEDS = [101, 102, 103, 104, 105]
with mean ± sample std (ddof=1):
  - Stage games (full N, extrapolated=false): (2048, 16), (4096, 16), (16384, 8) for CPU32-HiGHS
    and CPU32-Charnes-IPM;
  - End-to-end MG carriers (full N, extrapolated=false): Blotto (4096x16, r=64, g=0.999) and
    MTD (4096x16, r=64, g=0.999) running the exact same Woodbury + Charnes-IPM algorithm on 32 cores.
"""

from __future__ import annotations

import os

# Enforce 0-GPU execution BEFORE importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR / "src"))

from benchmarks import make_blotto_mg, make_mtd_cyber_mg  # noqa: E402
from charnes_ipm import solve_charnes_cpu_mt, solve_highs_batch_cpu  # noqa: E402
from factored_solvers import solve_mg_factored_nash_cpu32  # noqa: E402

DEV_SEEDS: list[int] = [101, 102, 103, 104, 105]


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    return {
        "n": n,
        "ddof": 1,
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "values": [float(v) for v in vals],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="AR102-09 0-GPU Exact Full-N 32-Core CPU Anchors")
    ap.add_argument("--out", type=Path, default=EXP_DIR / "results" / "stage0a_cpu32_exact_anchors.json")
    ap.add_argument("--cpu-workers", type=int, default=32)
    args = ap.parse_args()

    n_workers = args.cpu_workers
    device = torch.device("cpu")
    print(f"=== AR102-09 0-GPU Exact Full-N {n_workers}-Core CPU Anchors (CUDA_VISIBLE_DEVICES='') ===", flush=True)
    t_all = time.perf_counter()

    stage_anchors = []
    # Exact full-N configs required by Coordinator Gate-1 directive (ZERO extrapolation!)
    for N, B in [(2048, 16), (4096, 16), (16384, 8)]:
        highs_t, highs_max_gap = [], []
        ipm_t, ipm_max_gap = [], []
        for sd in DEV_SEEDS:
            gen = torch.Generator(device="cpu").manual_seed(sd * 1000 + N + B)
            M_cpu = torch.empty((N, B, B), dtype=torch.float64).normal_(0.0, 10.0, generator=gen)

            rh = solve_highs_batch_cpu(M_cpu.numpy(), n_workers=n_workers, warmup=32)
            highs_t.append(float(rh["time_s"]))
            highs_max_gap.append(float(np.max(rh["gap"])))

            ri = solve_charnes_cpu_mt(M_cpu, tol=1e-10, max_iter=55, n_workers=n_workers, warmup=True)
            ipm_t.append(float(ri["time_s"]))
            ipm_max_gap.append(float(ri["gap"].max().item()))
            print(
                f"  Anchor S={N} B={B} seed={sd} (FULL N={N}, extrapolated=False): "
                f"HiGHS32={rh['time_s']:.3f}s (max_gap={np.max(rh['gap']):.2e}) | "
                f"CharnesIPM32={ri['time_s']:.3f}s (max_gap={ri['gap'].max().item():.2e})",
                flush=True,
            )

        row = {
            "tag": f"S{N}_B{B}",
            "N": N,
            "A": B,
            "B": B,
            "measured_n": N,
            "extrapolated": False,
            "n_workers": n_workers,
            "seeds": DEV_SEEDS,
            "cpu_highs_32c_time_s": mean_std_ddof1(highs_t),
            "cpu_highs_worst_gap": float(max(highs_max_gap)),
            "cpu_charnes_32c_time_s": mean_std_ddof1(ipm_t),
            "cpu_charnes_worst_gap": float(max(ipm_max_gap)),
        }
        stage_anchors.append(row)
        print(
            f"  => SUMMARY S={N} B={B} (FULL N): HiGHS32={row['cpu_highs_32c_time_s']['mean']:.3f}±{row['cpu_highs_32c_time_s']['std']:.3f}s | "
            f"IPM32={row['cpu_charnes_32c_time_s']['mean']:.3f}±{row['cpu_charnes_32c_time_s']['std']:.3f}s",
            flush=True,
        )

    # Full-N end-to-end MG carriers on 32-core CPU (same Woodbury + Charnes-IPM algorithm, zero extrapolation!)
    mg_anchors = {}
    for tag, bname in [
        ("blotto_dense_S4096_A16_r64_g0999", "blotto"),
        ("mtd_dense_S4096_A16_r64_g0999", "mtd"),
    ]:
        times, iters, res_list = [], [], []
        for sd in DEV_SEEDS:
            game = (
                make_blotto_mg(S=4096, A=16, B=16, r=64, gamma=0.999, device=device, seed=sd, cp_rank=0)
                if bname == "blotto"
                else make_mtd_cyber_mg(S=4096, A=16, B=16, r=64, gamma=0.999, device=device, seed=sd, cp_rank=0)
            )
            rc = solve_mg_factored_nash_cpu32(game, tol=1e-8, stage_tol=1e-11, max_iter=80, n_workers=n_workers)
            times.append(float(rc["time_s"]))
            iters.append(float(rc["outer_iters"]))
            res_list.append(float(rc["full_S_bellman_res"]))
            print(
                f"  MG Anchor {tag} seed={sd}: CPU32={rc['time_s']:.2f}s it={rc['outer_iters']} res={rc['full_S_bellman_res']:.2e}",
                flush=True,
            )
        mg_anchors[tag] = {
            "S": 4096, "A": 16, "B": 16, "r": 64, "gamma": 0.999,
            "measured_n": 4096,
            "extrapolated": False,
            "n_workers": n_workers,
            "seeds": DEV_SEEDS,
            "cpu32_time_s": mean_std_ddof1(times),
            "outer_iters": mean_std_ddof1(iters),
            "full_S_bellman_res": mean_std_ddof1(res_list),
        }

    total_s = time.perf_counter() - t_all
    payload = {
        "meta": {
            "topic_id": "AR102-09",
            "stage": "stage0a_0gpu_exact_full_n_cpu32_anchors",
            "gpu_used": False,
            "cuda_visible_devices": "",
            "cpu_count": os.cpu_count(),
            "cpu_workers_used": n_workers,
            "dev_seeds": DEV_SEEDS,
            "std_ddof": 1,
            "extrapolated": False,
            "platform": platform.platform(),
            "total_wall_s": total_s,
        },
        "stage_exact_full_n_anchors": stage_anchors,
        "mg_exact_full_n_anchors": mg_anchors,
    }
    atomic_write_json(args.out, payload)
    print(f"=== 0-GPU CPU32 Exact Anchors COMPLETE in {total_s:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
