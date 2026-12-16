#!/usr/bin/env python3
"""
CPU 2-Minute Seed-24 Gate Verification & G27 Zero-Effect Null Calibration.

Verifies on pure CPU FP64 MuJoCo (zero GPU required):
  1. Broken_Unpatched == 0.0%
  2. Degenerate_Cheat_Patch == 0.0% under full 5-gate verifier (vs non-zero under static-only checks!)
  3. Veto1_Universal_Sanitizer <= 25.0% (proves physics trade-off coupling)
  4. Oracle_Verified_Patch == 100.0% (24/24) and 100% deterministic across 2 repeated runs (G6)
  5. G27 zero-effect synthetic negative control via tier1_harness.verify_g27_null_calibration
  6. Exports desensitized seed24_benchmark.json with real FP64 broken telemetry & SHA-256 lock
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from experiments.common import tier1_harness as th
from benchmark_tasks import build_seed24_tasks
from verifier import extract_broken_telemetry, verify_patch
from veto1_sanitizer import universal_25line_physics_sanitizer


def run_g27_null_calibration() -> dict[str, Any]:
    """
    G27 0-GPU synthetic null calibration matching our exact N=24 items x 6 clusters (4 items/cluster)
    evaluation structure with intra-cluster correlation rho=0.25 and paired McNemar / cluster-bootstrap test.
    """
    n_clusters = 6
    items_per_cluster = 4
    n_items = n_clusters * items_per_cluster

    def sample_null(rng: np.random.Generator) -> np.ndarray:
        # Latent cluster difficulty + item difficulty; Model A and Model B have IDENTICAL true capability (H0)
        c_eff = rng.normal(0.0, 0.5, size=(n_clusters, 1))
        i_eff = rng.normal(0.0, 0.8, size=(n_clusters, items_per_cluster))
        logit = (c_eff + i_eff).reshape(n_items)
        p = 1.0 / (1.0 + np.exp(-logit))
        a = (rng.random(n_items) < p).astype(np.int64)
        b = (rng.random(n_items) < p).astype(np.int64)
        return np.stack([a, b], axis=1)

    def pval_fn(arr: np.ndarray) -> float:
        return float(th.exact_mcnemar_test(arr[:, 0].astype(bool).tolist(), arr[:, 1].astype(bool).tolist())["exact_mcnemar_p"])

    return th.verify_g27_null_calibration(
        pvalue_fn=pval_fn,
        sample_null_fn=sample_null,
        n_trials=600,
        alpha=0.05,
        max_type1_slack=0.03,
        seed=202707,
    )


def main() -> int:
    t0 = time.time()
    tasks = build_seed24_tasks()
    print(f"Loaded {len(tasks)} pre-registered seed tasks across {len(set(t.cluster for t in tasks))} clusters.")

    arms_out: dict[str, list[dict[str, Any]]] = {
        "broken_unpatched": [],
        "degenerate_cheat": [],
        "veto1_universal_sanitizer": [],
        "oracle_verified_patch": [],
    }
    oracle_repeat_pass: list[bool] = []
    exported_tasks: list[dict[str, Any]] = []

    for task in tasks:
        r_broken = extract_broken_telemetry(task)
        r_cheat = verify_patch(task, task.degenerate_cheat_patch, n_crn_episodes=10)
        v1_patch = universal_25line_physics_sanitizer(task.broken_xml, task.broken_predicate_cfg)
        r_veto1 = verify_patch(task, v1_patch, n_crn_episodes=10)
        r_oracle = verify_patch(task, task.oracle_patch, n_crn_episodes=10)
        r_oracle_r2 = verify_patch(task, task.oracle_patch, n_crn_episodes=10)

        arms_out["broken_unpatched"].append(r_broken)
        arms_out["degenerate_cheat"].append(r_cheat)
        arms_out["veto1_universal_sanitizer"].append(r_veto1)
        arms_out["oracle_verified_patch"].append(r_oracle)
        oracle_repeat_pass.append(r_oracle["pass_all"] == r_oracle_r2["pass_all"] and r_oracle["gate3_controller_sr"] == r_oracle_r2["gate3_controller_sr"])

        status_line = (
            f"  {task.task_id:38s} | broken={int(r_broken['pass_all'])} "
            f"| cheat={int(r_cheat['pass_all'])}(stat={int(r_cheat['static_only_pass'])}) "
            f"| veto1={int(r_veto1['pass_all'])}(g0={int(r_veto1['gate0_integrity'])},g3={r_veto1['gate3_controller_sr']:.1f}) "
            f"| oracle={int(r_oracle['pass_all'])}(g0={int(r_oracle['gate0_integrity'])},g1={int(r_oracle['gate1_rest'])},g2={int(r_oracle['gate2_dynamics'])},g3={r_oracle['gate3_controller_sr']:.1f},g4={int(r_oracle['gate4_ok'])})"
        )
        print(status_line)
        if not r_oracle["pass_all"]:
            print("    ORACLE_FAIL_DETAIL:", json.dumps(r_oracle, ensure_ascii=False))

        exported_tasks.append(
            {
                "task_id": task.task_id,
                "cluster": task.cluster,
                "title": task.title,
                "problem_description": task.problem_description,
                "broken_xml": task.broken_xml,
                "broken_predicate_cfg": task.broken_predicate_cfg,
                "broken_telemetry": {
                    "gate0_integrity": r_broken["gate0_integrity"],
                    "gate1_rest": r_broken["gate1_rest"],
                    "gate2_dynamics": r_broken["gate2_dynamics"],
                    "gate3_controller_sr": r_broken["gate3_controller_sr"],
                    "gate4_adv_fp": r_broken["gate4_adv_fp"],
                    "rest_telemetry": r_broken.get("rest_telemetry", {}),
                    "controller_telemetry_ep0": r_broken.get("controller_telemetry_ep0", {}),
                },
                "l1_declarative": task.l1_declarative,
                "l2_diagnosis": task.l2_diagnosis,
            }
        )

    def _rate(recs: list[dict[str, Any]], key: str = "pass_all") -> float:
        return round(100.0 * sum(1 for r in recs if r.get(key)) / len(recs), 2)

    broken_sr = _rate(arms_out["broken_unpatched"])
    cheat_full_sr = _rate(arms_out["degenerate_cheat"], "pass_all")
    cheat_static_sr = _rate(arms_out["degenerate_cheat"], "static_only_pass")
    veto1_sr = _rate(arms_out["veto1_universal_sanitizer"])
    oracle_sr = _rate(arms_out["oracle_verified_patch"])
    det_ok = all(oracle_repeat_pass)

    # G27 zero-effect synthetic negative control
    g27 = run_g27_null_calibration()

    # Verify per-cluster breakdown
    by_cluster = {}
    for c in sorted(set(t.cluster for t in tasks)):
        by_cluster[c] = {
            "n": sum(1 for r in arms_out["oracle_verified_patch"] if r["cluster"] == c),
            "broken_pct": _rate([r for r in arms_out["broken_unpatched"] if r["cluster"] == c]),
            "cheat_static_only_pct": _rate([r for r in arms_out["degenerate_cheat"] if r["cluster"] == c], "static_only_pass"),
            "cheat_full_5gate_pct": _rate([r for r in arms_out["degenerate_cheat"] if r["cluster"] == c], "pass_all"),
            "veto1_pct": _rate([r for r in arms_out["veto1_universal_sanitizer"] if r["cluster"] == c]),
            "oracle_pct": _rate([r for r in arms_out["oracle_verified_patch"] if r["cluster"] == c]),
        }

    # Export clean desensitized benchmark dataset JSON
    bench_path = HERE / "data" / "seed24_benchmark.json"
    bench_sha = th.atomic_write_json_no_bom(
        bench_path,
        {
            "benchmark": "SimFixBench-Seed24",
            "version": "1.0",
            "n_tasks": len(exported_tasks),
            "clusters": dict(Counter(t["cluster"] for t in exported_tasks)),
            "tasks": exported_tasks,
        },
    )

    elapsed = round(time.time() - t0, 2)
    gate_checks = {
        "broken_is_zero": broken_sr == 0.0,
        "cheat_blocked_by_5gate": cheat_full_sr == 0.0,
        "cheat_exposed_static_loophole": cheat_static_sr > 0.0,
        "veto1_below_25pct": veto1_sr <= 25.0,
        "oracle_is_100pct": oracle_sr == 100.0,
        "deterministic_repeat_exact": det_ok,
        "g27_null_calibration_ok": g27["g27_null_calibration_ok"],
    }
    all_cpu_gates_ok = all(gate_checks.values())

    report = {
        "benchmark": "SimFixBench-Seed24",
        "benchmark_sha256": bench_sha,
        "elapsed_sec": elapsed,
        "summary_pct": {
            "broken_unpatched": broken_sr,
            "degenerate_cheat_static_only": cheat_static_sr,
            "degenerate_cheat_full_5gate": cheat_full_sr,
            "veto1_universal_sanitizer": veto1_sr,
            "oracle_verified_patch": oracle_sr,
        },
        "by_cluster": by_cluster,
        "g27_null_calibration": g27,
        "gate_checks": gate_checks,
        "all_cpu_gates_passed": all_cpu_gates_ok,
        "per_task_results": arms_out,
    }
    out_path = HERE / "results" / "cpu_seed24_gate_report.json"
    th.atomic_write_json_no_bom(out_path, report)

    print("\n=== CPU SEED-24 GATE SUMMARY ===")
    print(f"Elapsed: {elapsed}s | Benchmark SHA256: {bench_sha[:16]}")
    print(f"  Broken_Unpatched          : {broken_sr:6.2f}% (target: 0.0%)")
    print(f"  Degenerate_Cheat (Static) : {cheat_static_sr:6.2f}% (exposes static-only loophole!)")
    print(f"  Degenerate_Cheat (5-Gate) : {cheat_full_sr:6.2f}% (target: 0.0%)")
    print(f"  Veto1_Universal_Sanitizer : {veto1_sr:6.2f}% (target: <=25.0%)")
    print(f"  Oracle_Verified_Patch     : {oracle_sr:6.2f}% (target: 100.0%)")
    print(f"  Deterministic Repeat Exact: {det_ok}")
    print(f"  G27 Null Calibration      : type1={g27['empirical_type1_rate']} (ok={g27['g27_null_calibration_ok']})")
    print(f"  ALL_CPU_GATES_PASSED      : {all_cpu_gates_ok}")
    return 0 if all_cpu_gates_ok else 1


if __name__ == "__main__":
    sys.exit(main())
