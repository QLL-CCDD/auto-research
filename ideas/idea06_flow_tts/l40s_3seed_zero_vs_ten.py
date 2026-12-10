#!/usr/bin/env python3
"""
3-Seed Paired-CRN Statistical Seal for "Zero Noise, One Step" (Idea 6):
Evaluates the core head-to-head trio (K10_rand vs K1_rand vs K1_zero) across
extra seeds {42, 123} (combined with seed=7 from kstep_discovery -> full 3-seed!)
on all 4 official LIBERO suites for BOTH Pi0.5 (3.3B) and SmolVLA-v1 (0.45B),
strict FP32, bit-exact paired CRN, automatic per-key resume.
"""
import argparse
import json
import os
import sys
import time
from typing import List, Tuple

ROOT = "/root/gpufree-data/vla_flow_tts"
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exp_d3_conformal"))

from l40s_kstep_tweedie_discovery import (
    Pi05KStepEngine,
    SmolVLAKStepEngine,
    eval_config,
)

SUITES = ["libero_10", "libero_spatial", "libero_goal", "libero_object"]
CORE_CONFIGS: List[Tuple[str, str, int]] = [
    ("K1_rand", "kstep", 1),
    ("K1_zero", "euler_1step_zero", 1),
    ("K1_mean8", "euler_1step_mean8", 1),
    ("K10_rand", "kstep", 10),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["pi05", "smolvla"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--n_trials", type=int, default=3)
    args = ap.parse_args()

    out_path = os.path.join(OUT_DIR, f"l40s_3seed_zero_vs_ten_{args.backbone}.json")
    data = json.load(open(out_path)) if os.path.exists(out_path) else {
        "backbone": args.backbone,
        "seeds": args.seeds,
        "n_trials": args.n_trials,
        "runs": {},
    }
    engine = SmolVLAKStepEngine("cuda") if args.backbone == "smolvla" else Pi05KStepEngine("cuda")

    for seed in args.seeds:
        for suite in SUITES:
            for cname, mode, k_steps in CORE_CONFIGS:
                key = f"s{seed}__{suite}__{cname}"
                if key in data["runs"]:
                    print(f"[SKIP] {key} already done (SR={data['runs'][key]['sr_pct']}%)", flush=True)
                    continue
                t0 = time.time()
                res = eval_config(engine, suite, mode, k_steps, args.n_trials, seed=seed)
                res["seed"] = seed
                data["runs"][key] = res
                with open(out_path, "w") as f:
                    json.dump(data, f, indent=2)
                print(
                    f"[DONE] {key:36s} | SR={res['sr_pct']:5.1f}% ({res['succ']}/{res['n']}) | "
                    f"ms={res['mean_ms']:6.1f} | steps={res['mean_steps']:5.1f} | wall={time.time()-t0:.1f}s",
                    flush=True,
                )
    print(f"=== ALL 3-SEED SEAL DONE FOR {args.backbone}: {len(data['runs'])} runs ===", flush=True)


if __name__ == "__main__":
    main()
