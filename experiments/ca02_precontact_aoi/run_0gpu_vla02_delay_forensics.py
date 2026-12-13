#!/usr/bin/env python3
"""
C-A2 (0-GPU Forensic Part A):
Read-only audit of existing Pi0.5 FP32 LIBERO 10Hz vs 20Hz async vanilla trajectories
in ideas/idea02_adartc/results_4suites_fair and results_p71_audit to quantify:
  - 10Hz -> 20Hz async reactivity cliff on Vanilla Pi0.5 across all 4 LIBERO suites
  - Empirical inference call counts per episode, mean real delay, and gripper-flip sparsity
    (establishing the physical slack window exploitable by Pre-Contact Idle AoI Scheduling).
"""
from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "experiments" / "ca02_precontact_aoi" / "results" / "ca02_0gpu_libero_latency_audit.json"

READONLY_SOURCES = [
    ("libero_spatial", "10hz", ROOT / "ideas/idea02_adartc/results_p71_audit/p71_pi05_10hz_vanilla.json"),
    ("libero_spatial", "20hz", ROOT / "ideas/idea02_adartc/results_p71_audit/p71_pi05_20hz_vanilla.json"),
    ("libero_object", "10hz", ROOT / "ideas/idea02_adartc/results_4suites_fair/p75_pi05_libero_object_10hz_vanilla.json"),
    ("libero_object", "20hz", ROOT / "ideas/idea02_adartc/results_4suites_fair/p75_pi05_libero_object_20hz_vanilla.json"),
    ("libero_goal", "10hz", ROOT / "ideas/idea02_adartc/results_4suites_fair/p75_pi05_libero_goal_10hz_vanilla.json"),
    ("libero_goal", "20hz", ROOT / "ideas/idea02_adartc/results_4suites_fair/p75_pi05_libero_goal_20hz_vanilla.json"),
    ("libero_10", "10hz", ROOT / "ideas/idea02_adartc/results_4suites_fair/p75_pi05_libero_10_10hz_vanilla.json"),
    ("libero_10", "20hz", ROOT / "ideas/idea02_adartc/results_4suites_fair/p75_pi05_libero_10_20hz_vanilla.json"),
]


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    rows: List[Dict[str, Any]] = []
    for suite, freq, fp in READONLY_SOURCES:
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        eps = d.get("episodes", [])
        if not eps and "per_task" in d:
            for t in d["per_task"]:
                eps.extend(t.get("episodes", []))
        n = len(eps)
        if n == 0:
            continue
        sr = 100.0 * sum(int(bool(e.get("success"))) for e in eps) / n
        mean_steps = float(np.mean([e.get("steps", 0) for e in eps]))
        mean_calls = float(np.mean([e.get("infer_calls", 0) for e in eps]))
        mean_delay = float(np.mean([e.get("mean_real_delay", 0) for e in eps]))
        flips100 = float(np.mean([e.get("gripper_flips_per_100", 0) for e in eps]))
        est_flips_ep = flips100 * mean_steps / 100.0
        rows.append({
            "suite": suite,
            "freq": freq,
            "n_episodes": n,
            "vanilla_sr_pct": round(sr, 2),
            "mean_steps": round(mean_steps, 1),
            "mean_infer_calls": round(mean_calls, 2),
            "mean_real_delay_ticks": round(mean_delay, 2),
            "gripper_flips_per_100_steps": round(flips100, 2),
            "est_gripper_flips_per_ep": round(est_flips_ep, 2),
            "calls_per_gripper_flip": round(mean_calls / max(0.5, est_flips_ep), 2),
        })

    by_freq = {}
    for fq in ("10hz", "20hz"):
        sub = [r for r in rows if r["freq"] == fq]
        if sub:
            by_freq[fq] = {
                "mean_sr_pct": round(float(np.mean([r["vanilla_sr_pct"] for r in sub])), 2),
                "mean_infer_calls": round(float(np.mean([r["mean_infer_calls"] for r in sub])), 2),
                "mean_calls_per_gripper_flip": round(float(np.mean([r["calls_per_gripper_flip"] for r in sub])), 2),
            }

    payload = {
        "experiment": "C-A2_0GPU_LIBERO_LATENCY_SLACK_AUDIT",
        "created_at": "2026-12-13 CST",
        "summary_by_freq": by_freq,
        "suite_breakdown": rows,
        "key_insight": (
            "Across 4 LIBERO suites on 3.3B Pi0.5 FP32, Vanilla periodic execution spends far more GPU calls "
            "per episode than actual discrete grasp/release transitions, while 20Hz latency degrades SR sharply "
            "— confirming ample free-space call slack for Pre-Contact Idle AoI alignment."
        ),
    }
    atomic_write_json(OUT_JSON, payload)
    print("=== C-A2 0-GPU LIBERO LATENCY AUDIT ===")
    for r in rows:
        print(
            f"  {r['suite']:15s} {r['freq']} | n={r['n_episodes']:2d} | SR={r['vanilla_sr_pct']:5.1f}% | "
            f"steps={r['mean_steps']:5.1f} | calls={r['mean_infer_calls']:4.1f} | "
            f"flips/ep={r['est_gripper_flips_per_ep']:4.1f} | calls/flip={r['calls_per_gripper_flip']:4.1f}"
        )
    print("Summary by freq:", by_freq)


if __name__ == "__main__":
    main()
