"""Prebuild mixed BL-quad + wake-tri AirfRANS DEC complex cache using parallel CPU workers."""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.airfrans_mesh import build_airfrans_mixed_dec_sample


def _build_one(args: Tuple[str, str, str, float]) -> Tuple[str, bool, str]:
    root, sim_name, out_path, rot_angle = args
    p = Path(out_path)
    if p.exists() and p.stat().st_size > 0:
        return sim_name, True, "cached"
    try:
        samp = build_airfrans_mixed_dec_sample(
            root=root,
            sim_name=sim_name,
            target_outer_nodes=2400,
            rot_angle=rot_angle,
            seed=42,
        )
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: v for k, v in samp.items() if k != "sim_name"})
        tmp.replace(p)
        return sim_name, True, "ok"
    except Exception as e:
        return sim_name, False, f"{type(e).__name__}: {e}"


def main() -> None:
    data_root = os.environ.get("AIRFRANS_ROOT", "/home/dengke/qll/ar-exp/AR107-01/airfrans_data/Dataset")
    cache_dir = Path(os.environ.get("AIRFRANS_CACHE", "/home/dengke/qll/ar-exp/AR107-01/airfrans_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(data_root) / "manifest.json").read_text(encoding="utf-8"))

    scarce_train = manifest["scarce_train"]
    full_test = manifest["full_test"]
    aoa_test = manifest["aoa_test"]
    union_sims = sorted(set(scarce_train) | set(full_test) | set(aoa_test))

    jobs = [(data_root, s, str(cache_dir / "canon" / f"{s}.npz"), 0.0) for s in union_sims]
    # Add zero-shot 90 deg and 137 deg rigid rotations on first 32 full_test simulations
    for s in full_test[:32]:
        jobs.append((data_root, s, str(cache_dir / "rot90" / f"{s}.npz"), math.pi / 2.0))
        jobs.append((data_root, s, str(cache_dir / "rot137" / f"{s}.npz"), math.radians(137.0)))

    print(f"Building {len(jobs)} AirfRANS mixed DEC complexes with 16 workers...", flush=True)
    t0 = time.perf_counter()
    done = 0
    failed = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        for name, ok, msg in ex.map(_build_one, jobs):
            done += 1
            if not ok:
                failed.append((name, msg))
            if done % 100 == 0 or done == len(jobs):
                print(f"Cache progress: {done}/{len(jobs)} ({time.perf_counter()-t0:.1f}s) failed={len(failed)}", flush=True)
    if failed:
        print("FAILED SAMPLES:", failed[:10], flush=True)
        raise SystemExit(1)
    print(f"Cache build complete in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
