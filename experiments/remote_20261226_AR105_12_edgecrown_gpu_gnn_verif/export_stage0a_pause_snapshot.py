#!/usr/bin/env python3
"""Export a compact, G37-aggregated pause snapshot JSON from Stage-0a atomic checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from experiments.common.tier1_harness import atomic_write_json_no_bom as atomic_write_json
from experiments.remote_20261226_AR105_12_edgecrown_gpu_gnn_verif.run_stage0a_benchmark import (
    SEEDS,
    aggregate_suite_across_seeds,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    state = json.loads(Path(args.ckpt).read_text(encoding="utf-8"))
    runs: dict[str, Any] = state.get("runs", {})

    suite_order: list[str] = []
    for rkey, rval in runs.items():
        sn = rval["suite"]
        if sn not in suite_order:
            suite_order.append(sn)

    agg_suites: dict[str, Any] = {}
    per_seed_clean: dict[str, dict[str, Any]] = {}
    for sn in suite_order:
        sruns = [runs[f"{sn}__s{sd}"] for sd in SEEDS if f"{sn}__s{sd}" in runs]
        if not sruns:
            continue
        agg_suites[sn] = aggregate_suite_across_seeds(sruns)
        per_seed_clean[sn] = {
            f"s{r['seed']}": {k: v for k, v in r.items() if k != "_per_instance"}
            for r in sruns
        }

    total_s = float(state.get("elapsed_prev_s", 0.0))
    total_contr = sum(v["total_contradictions"] for v in agg_suites.values())
    total_inv_w = sum(v["total_invalid_witnesses"] for v in agg_suites.values())
    max_vram = max((v["edgecrown_peak_vram_mib_max"] for v in agg_suites.values()), default=0.0)

    payload = {
        "stage": "stage0a_partial_pause_snapshot",
        "pause_reason": "Paused at 2026-12-26 07:37 UTC per Qian Lei directive; atomic checkpoint preserved for 1-command resume.",
        "completed_suite_seed_runs": len(runs),
        "total_planned_suite_seed_runs": 54,
        "completed_full_3seed_suites": [sn for sn, v in agg_suites.items() if len(v["seeds"]) == 3],
        "remaining_suites_on_resume": [
            "MUTAG_GIN_fullAddDel_Q3", "MUTAG_SAGE_fullAddDel_Q3",
            "PROTEINS_GIN_fullAddDel_Q3", "PROTEINS_SAGE_fullAddDel_Q3",
            "ENZYMES_GIN_fullAddDel_Q3", "ENZYMES_SAGE_fullAddDel_Q3",
            "Cora_GCN3L_del2hop_Q3", "CiteSeer_GCN3L_del2hop_Q3",
        ],
        "elapsed_wall_s": round(total_s, 2),
        "elapsed_gpuh": round(total_s / 3600.0, 4),
        "g27_easy_zero_harm_guard": state.get("g27_guard"),
        "total_contradictions": total_contr,
        "total_invalid_witnesses": total_inv_w,
        "max_edgecrown_peak_vram_mib": round(max_vram, 1),
        "suites_3seed_aggregated": agg_suites,
        "suites_per_seed": per_seed_clean,
    }
    atomic_write_json(Path(args.out), payload)
    print(f"Exported {len(runs)} runs ({len(agg_suites)} suites, {total_s:.1f}s = {total_s/3600:.4f} GPUh, contr={total_contr}, inv_w={total_inv_w}, max_vram={max_vram:.1f}MiB)")
    for sn, v in agg_suites.items():
        ec = v["arms_3seed"]["EdgeCROWN-GPU"]
        c16 = v["arms_3seed"]["Veto1g-EdgeCROWN-CPU16-Warm"]
        sp = v["speedups_3seed"].get("N100_vs_Veto1g-EdgeCROWN-CPU16-Warm", {}).get("mean_x", 0.0)
        sp_v1b = v["speedups_3seed"].get("N100_vs_Veto1b-IBPBaB-GPU", {}).get("mean_x", 0.0)
        print(f"  {sn:28s} (seeds={v['seeds']}): exact={ec['exact_rate_pct_mean']:5.1f}±{ec['exact_rate_pct_std']:3.1f}% rob={ec['robust_rate_pct_mean']:5.1f}% gz={v['gray_zone_closed_pct_mean']:5.1f}% wall={ec['total_wall_s_mean']:5.2f}s fp64={ec['fp64_overhead_pct_mean']:4.1f}% vram={v['edgecrown_peak_vram_mib_max']:6.1f}MiB | vsCPU16={sp:4.2f}x vsV1b={sp_v1b:5.2f}x")


if __name__ == "__main__":
    main()
