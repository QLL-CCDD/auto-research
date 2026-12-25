"""Aggregator for AR101-01 Stage-0b (v2 Patched, 10 Arms) DMControl Hard results."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from bs_dac_core import atomic_write_json

ALL_ARMS = [
    "Plain-MSE-SAC",
    "Global-HLG-2C",
    "Global-HLG-3C-ParamMatched",
    "Veto1a-HLG-B501",
    "Veto1a-TwoHot-B501",
    "DySEL-HLG",
    "Veto1b-Scalar-DAU-MSE",
    "Veto1b-Scalar-DAU-Huber",
    "Ours-BS-DAC-UniformMicro",
    "Ours-BS-DAC-Symlog",
]

BASELINES = [a for a in ALL_ARMS if not a.startswith("Ours-")]


def aggregate(runs_dir: str, preflight_path: str, out_path: str) -> dict[str, Any]:
    preflight = json.loads(Path(preflight_path).read_text(encoding="utf-8"))
    run_files = sorted(glob.glob(str(Path(runs_dir) / "run_*.json")))
    records = [json.loads(Path(f).read_text(encoding="utf-8")) for f in run_files]

    tasks = sorted({r["task"] for r in records})
    regimes = sorted({r["regime"] for r in records})
    seeds = sorted({int(r["seed"]) for r in records})

    summary: dict[str, Any] = {}
    for task in tasks:
        summary[task] = {}
        for reg in regimes:
            summary[task][reg] = {}
            for arm in ALL_ARMS:
                sub = [r for r in records if r["task"] == task and r["regime"] == reg and r["arm"] == arm]
                if not sub:
                    continue
                finals = [float(r["final_eval_return"]) for r in sub]
                aucs = [float(r["auc_eval_return"]) for r in sub]
                mc_maes = [float(r["final_mc_q_grounding_mae"]) for r in sub]
                cos12s = [float(r["final_twin_grad_cosine"]) for r in sub]
                rhos = [float(r["final_rho_av"]) for r in sub]
                summary[task][reg][arm] = {
                    "n_seeds": len(sub),
                    "final_return_mean": float(np.mean(finals)),
                    "final_return_seeds": {str(r["seed"]): float(r["final_eval_return"]) for r in sub},
                    "auc_return_mean": float(np.mean(aucs)),
                    "mc_q_grounding_mae_mean": float(np.mean(mc_maes)),
                    "twin_grad_cosine_mean": float(np.mean(cos12s)),
                    "empirical_rho_av_mean": float(np.mean(rhos)),
                    "steps_per_sec_mean": float(np.mean([float(r["steps_per_sec"]) for r in sub])),
                }

    # Evaluate both Ours variants against all 8 baselines on high-discount regime g0.995_ar1
    reg_high = "g0.995_ar1"
    reg_std = "g0.990_ar2"

    def _eval_ours(ours_arm: str) -> dict[str, Any]:
        vs_comp: dict[str, Any] = {}
        all_beat_6pct = True
        all_seeds_consistent = True
        for comp in BASELINES:
            task_rels = []
            seed_wins = 0
            seed_total = 0
            for task in tasks:
                if reg_high not in summary[task] or ours_arm not in summary[task][reg_high] or comp not in summary[task][reg_high]:
                    continue
                om = summary[task][reg_high][ours_arm]["final_return_mean"]
                cm = summary[task][reg_high][comp]["final_return_mean"]
                task_rels.append(100.0 * (om - cm) / max(abs(cm), 1.0))
                for s in seeds:
                    sk = str(s)
                    os_d = summary[task][reg_high][ours_arm]["final_return_seeds"]
                    cs_d = summary[task][reg_high][comp]["final_return_seeds"]
                    if sk in os_d and sk in cs_d:
                        seed_total += 1
                        if os_d[sk] > cs_d[sk]:
                            seed_wins += 1
            mean_rel = float(np.mean(task_rels)) if task_rels else 0.0
            beat = bool(mean_rel >= 6.0)
            cons = bool(seed_total > 0 and seed_wins == seed_total)
            vs_comp[comp] = {
                "mean_relative_gain_pct": mean_rel,
                "per_task_relative_gain_pct": {t: v for t, v in zip(tasks, task_rels)},
                "seed_wins": seed_wins,
                "seed_total": seed_total,
                "beats_6pct": beat,
                "all_seeds_consistent": cons,
            }
            all_beat_6pct = all_beat_6pct and beat
            all_seeds_consistent = all_seeds_consistent and cons

        std_deltas: dict[str, float] = {}
        for task in tasks:
            if reg_std in summary[task] and ours_arm in summary[task][reg_std] and "Global-HLG-2C" in summary[task][reg_std]:
                o = summary[task][reg_std][ours_arm]["final_return_mean"]
                b = summary[task][reg_std]["Global-HLG-2C"]["final_return_mean"]
                std_deltas[task] = float(100.0 * (o - b) / max(abs(b), 1.0))
        worst_std = min(std_deltas.values()) if std_deltas else -999.0
        std_guard = bool(worst_std >= -3.0)

        wall_ratio = float(preflight["isolated_timing_humanoid_walk_ar1"][ours_arm]["wall_ratio_vs_global_2c"])
        wall_guard = bool(wall_ratio <= 1.25)

        probe_cos = []
        probe_mae = []
        for task in tasks:
            if reg_high in summary[task] and ours_arm in summary[task][reg_high] and "Global-HLG-2C" in summary[task][reg_high]:
                oe = summary[task][reg_high][ours_arm]
                be = summary[task][reg_high]["Global-HLG-2C"]
                probe_cos.append(oe["twin_grad_cosine_mean"] > be["twin_grad_cosine_mean"])
                probe_mae.append(oe["mc_q_grounding_mae_mean"] < be["mc_q_grounding_mae_mean"])
        probe_ok = bool(any(probe_cos) or any(probe_mae))

        return {
            "vs_baselines_high_discount": vs_comp,
            "all_high_beat_6pct": all_beat_6pct,
            "all_seeds_consistent": all_seeds_consistent,
            "std_0.99_deltas_vs_global_2c_pct": std_deltas,
            "worst_std_0.99_delta_pct": worst_std,
            "std_guard_pass_ge_minus3pct": std_guard,
            "wall_ratio_vs_global_2c": wall_ratio,
            "wall_guard_pass_le_1.25x": wall_guard,
            "probe_positive_separation": probe_ok,
            "passed": bool(all_beat_6pct and all_seeds_consistent and std_guard and wall_guard and probe_ok),
        }

    # Check anti-floor criterion: gamma=0.99 strongest baseline >= 200/1000
    best_std_baseline = {}
    for task in tasks:
        if reg_std in summary[task]:
            vals = {a: summary[task][reg_std][a]["final_return_mean"] for a in BASELINES if a in summary[task][reg_std]}
            if vals:
                best_a = max(vals, key=lambda k: vals[k])
                best_std_baseline[task] = {"arm": best_a, "return": vals[best_a], "above_200_floor": bool(vals[best_a] >= 200.0)}

    gate_symlog = _eval_ours("Ours-BS-DAC-Symlog")
    gate_uniform = _eval_ours("Ours-BS-DAC-UniformMicro")

    payload = {
        "experiment_id": "AR101-01",
        "stage": "Stage-0b-DMControl-Hard-v2-10Arms",
        "preflight": preflight,
        "tasks": tasks,
        "regimes": regimes,
        "probe_seeds": seeds,
        "arms": ALL_ARMS,
        "n_runs": len(records),
        "best_std_0.99_baseline_floor_check": best_std_baseline,
        "summary": summary,
        "gate_0b": {
            "Ours-BS-DAC-Symlog": gate_symlog,
            "Ours-BS-DAC-UniformMicro": gate_uniform,
            "stage0b_passed": bool(gate_symlog["passed"] or gate_uniform["passed"]),
        },
        "runs": records,
    }
    atomic_write_json(out_path, payload)
    print(
        f"[Stage-0b v2 AGGREGATED] n_runs={len(records)} | symlog_pass={gate_symlog['passed']} | uniform_pass={gate_uniform['passed']}",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=str, required=True)
    ap.add_argument("--preflight", type=str, required=True)
    ap.add_argument("--out", type=str, default="stage0b_dmc_results.json")
    args = ap.parse_args()
    aggregate(args.runs_dir, args.preflight, args.out)


if __name__ == "__main__":
    main()
