"""Populate verbatim official JiaLi2000/FNM (ECAI 2023) + native fair rounding into Stage-0a JSONs.

Stubs unused `karateclub` import (only referenced by fair_walk in FNM/Embeddings.py) so verbatim
`fair_proportion` (OptStiefelGBB) + native exact fair assignment rounding runs cleanly across all
Stage-0a primary (graph, k) settings & HierFairSBM, merging into stage0a_full.json & stage0a_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from datasets import (
    generate_hier_fair_sbm,
    load_stage0a_real_graphs,
)
from stage0a_solvers import (
    evaluate_partition,
    run_fnm_with_native_rounding,
)


def avg_metrics(ms):
    keys = ms[0].keys()
    out = {}
    for k in keys:
        vals = [m[k] for m in ms]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = [0, 1, 2, 3, 4]
    full_p = args.results_dir / "stage0a_full.json"
    sum_p = args.results_dir / "stage0a_summary.json"
    full = json.loads(full_p.read_text(encoding="utf-8"))
    summ = json.loads(sum_p.read_text(encoding="utf-8"))

    # Build graph lookup
    real_gs = {g.name: g for g in load_stage0a_real_graphs(args.upstream_root, args.data_root)}
    for h in (0.25, 0.12, 0.05):
        sg = generate_hier_fair_sbm(h=h, n=400, seed=42)
        real_gs[sg.name] = sg

    def patch_rows(rows):
        for r in rows:
            m = r["methods"]
            if "FNM_NativeFairRounding_d20" in m and "error" in m["FNM_NativeFairRounding_d20"]:
                g = real_gs[r["graph"]]
                k = int(r["k"])
                H_fnm, km_fnm, fair_fnm, t_fnm = run_fnm_with_native_rounding(
                    args.upstream_root, g.W, g.groups, g.m, k, seeds=seeds[:3], delta=0.20
                )
                m["FNM_KMeans"] = {
                    "njw": avg_metrics([evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in km_fnm]),
                    "wall_s": float(t_fnm),
                }
                m["FNM_NativeFairRounding_d20"] = {
                    "njw": avg_metrics([evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in fair_fnm]),
                    "wall_s": float(t_fnm),
                }
                km_v = m["FNM_KMeans"]["njw"]
                nr_v = m["FNM_NativeFairRounding_d20"]["njw"]
                print(
                    f"  FNM {g.name:18s} k={k}: KMeans={km_v['minBal']:.3f}/{km_v['Ncut']:.3f} | "
                    f"NativeFairRound(d20)={nr_v['minBal']:.3f}/{nr_v['Ncut']:.3f} ({t_fnm:.2f}s)"
                )

    patch_rows(full["hier_fair_sbm_ghost"])
    patch_rows(full["real_runs_full"])

    # Refresh FNM aggregates in summary blocks
    for blk_key, filter_fn in [
        ("summary_all_real", lambda r: True),
        ("summary_collapsed_stratum", lambda r: r["stratum"] == "collapsed_main"),
        ("summary_guardrail_stratum", lambda r: r["stratum"] == "high_baseline_guardrail"),
    ]:
        rows = [r for r in full["real_runs_full"] if filter_fn(r)]
        for uk in ("FNM_KMeans", "FNM_NativeFairRounding_d20"):
            valid = [r for r in rows if uk in r["methods"] and "njw" in r["methods"][uk]]
            if valid:
                entry = {
                    "n_settings": len(valid),
                    "mean_minBal": float(np.mean([r["methods"][uk]["njw"]["minBal"] for r in valid])),
                    "mean_avgBal": float(np.mean([r["methods"][uk]["njw"]["avgBal"] for r in valid])),
                    "mean_Ncut": float(np.mean([r["methods"][uk]["njw"]["Ncut"] for r in valid])),
                }
                full[blk_key]["methods"][uk] = entry
                summ[blk_key]["methods"][uk] = entry

    dt = time.perf_counter() - t0
    full["meta"]["fnm_patch_wall_s"] = float(dt)
    summ["meta"]["fnm_patch_wall_s"] = float(dt)
    full_p.write_text(json.dumps(full, indent=2), encoding="utf-8")
    sum_p.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"FNM patch DONE in {dt:.1f}s")


if __name__ == "__main__":
    main()
