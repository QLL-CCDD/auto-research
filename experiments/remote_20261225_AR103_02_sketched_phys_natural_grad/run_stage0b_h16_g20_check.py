#!/usr/bin/env python3
"""
AR103-02 (PhysNG) Stage-0b G20 Anti-False-Negative Decisive Check:
Tests matched horizon (H=16 & H=8) and trust-region LR sweep (lr_tr in {5e-2, 2e-1})
on positional/ant and positional/humanoid (seed=0, B=2048, 6.55M steps, strict FP32)
to rule out any horizon or step-size confound before PASS/STOP verdict.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
for cand in (THIS_DIR / "common", THIS_DIR.parent / "common"):
    if (cand / "tier1_harness.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
import tier1_harness  # noqa: E402
from run_stage0b_duel import build_engine, run_task_arm_seed, EVAL_MAX_STEPS  # noqa: E402


def main():
    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0b_g20_h16_check.json"

    # (label, base_arm, horizon, actor_lr)
    ant_arms = [
        ("SHAC_H8_lr2e-3", "SHAC_H8", 8, 2e-3),
        ("Veto-1C_H16_lr2e-3", "Veto-1C_PerJointRMSNorm", 16, 2e-3),
        ("PolicyFisher_NPG_H16_lr5e-2", "PolicyFisher_NPG", 16, 5e-2),
        ("PolicyFisher_NPG_H16_lr2e-1", "PolicyFisher_NPG", 16, 2e-1),
        ("Global-PhysNG_r2_TR_H16_lr5e-2", "Global-PhysNG_r2_TR", 16, 5e-2),
        ("Global-PhysNG_r2_TR_H16_lr2e-1", "Global-PhysNG_r2_TR", 16, 2e-1),
    ]
    hum_arms = [
        ("SHAC_H8_lr2e-3", "SHAC_H8", 8, 2e-3),
        ("PolicyFisher_NPG_H16_lr2e-1", "PolicyFisher_NPG", 16, 2e-1),
        ("Global-PhysNG_r2_TR_H16_lr2e-1", "Global-PhysNG_r2_TR", 16, 2e-1),
    ]

    parity_cert = tier1_harness.assert_arm_parity({
        lbl: {"action_dim": 8, "obs_dim": 27, "max_steps": EVAL_MAX_STEPS, "action_limit": 1.0, "control_hz": 50}
        for lbl, _, _, _ in ant_arms
    })

    results = {"parity_cert": parity_cert, "max_steps": EVAL_MAX_STEPS, "tasks": {}}
    for env_name, arm_list in [("ant", ant_arms), ("humanoid", hum_arms)]:
        print(f"\n=== G20 H=16/H=8 & LR CHECK: positional/{env_name} (B=2048, 6.55M steps, seed=0) ===", flush=True)
        task_out = {}
        for label, base_arm, horiz, lr in arm_list:
            eng = build_engine(env_name, "positional", base_arm, batch_size=2048, actor_lr=lr, horizon_override=horiz)
            r = run_task_arm_seed(env_name, "positional", base_arm, seed=0, batch_size=2048, total_env_steps=6_553_600, actor_lr=lr, cached_engine=eng)
            r["label"] = label
            task_out[label] = r
            print(
                f"  {label:32s} | H={horiz:2d} lr={lr:.0e} | final_IQM={r['final_iqm']:8.1f} (best={r['best_iqm']:8.1f}) "
                f"| wall={r['train_wall_s']:6.1f}s | nan={r['any_nan']} | curve={[pt['iqm'] for pt in r['curve']]}",
                flush=True,
            )
            results["tasks"][f"positional/{env_name}"] = task_out
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
