"""Extract held-out subset (ep_idx >= start_ep_idx) from Phase-1 trajectory collection JSON
into exact eval_conformal_recovery.py vanilla format (saves a full redundant vanilla rollout)."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import numpy as np
import tyro


@dataclasses.dataclass
class Args:
    data_json: str
    out_json: str
    start_ep_idx: int = 4
    num_trials: int = 4
    tag: str = ""


def main(args: Args) -> None:
    with open(args.data_json) as f:
        data = json.load(f)

    end_ep = args.start_ep_idx + args.num_trials
    eps_out = []
    by_task: dict[int, list[dict]] = {}
    all_steps = []
    for ep in data["episodes"]:
        if args.start_ep_idx <= int(ep["ep_idx"]) < end_ep:
            rec = {
                "task_id": ep["task_id"],
                "ep_idx": ep["ep_idx"],
                "ep_seed": ep["ep_seed"],
                "success": bool(ep["success"]),
                "final_t": int(ep["final_t"]),
                "max_steps": int(ep["max_steps"]),
                "triggered": False,
                "first_trigger_t": None,
                "n_recoveries": 0,
                "n_bon_calls": 0,
                "n_retract_calls": 0,
                "early_aborted": False,
                "mean_infer_ms": float(data.get("timings_ms_mean", {}).get("vanilla_equiv_ms", 0.0)),
            }
            eps_out.append(rec)
            by_task.setdefault(ep["task_id"], []).append(rec)
            all_steps.append(rec["final_t"])

    per_task = []
    for tid in sorted(by_task.keys()):
        lst = by_task[tid]
        succ = sum(1 for x in lst if x["success"])
        per_task.append(
            {"task_id": tid, "trials": len(lst), "successes": succ, "success_rate": succ / max(1, len(lst))}
        )

    tot = len(eps_out)
    tot_succ = sum(1 for x in eps_out if x["success"])
    van_ms = float(data.get("timings_ms_mean", {}).get("vanilla_equiv_ms", 0.0))

    summary = {
        "tag": args.tag or f"{data['suite']}_ho_vanilla_ep{args.start_ep_idx}n{args.num_trials}",
        "suite": data["suite"],
        "mode": "vanilla",
        "alpha": 0.0,
        "source_collection": args.data_json,
        "total_episodes": tot,
        "total_successes": tot_succ,
        "overall_success_rate": tot_succ / max(1, tot),
        "triggered_episode_rate": 0.0,
        "total_recoveries": 0,
        "total_early_aborts": 0,
        "mean_env_steps": float(np.mean(all_steps)) if all_steps else 0.0,
        "mean_infer_ms": van_ms,
        "p95_infer_ms": van_ms,
        "elapsed_s": 0.0,
        "per_task": per_task,
        "episodes": eps_out,
    }
    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Extracted {tot} vanilla episodes (SR={tot_succ}/{tot}={summary['overall_success_rate']*100:.1f}%, van_ms={van_ms:.1f}) -> {out_p}")


if __name__ == "__main__":
    main(tyro.cli(Args))
