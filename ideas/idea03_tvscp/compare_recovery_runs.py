"""Paired CRN comparison & McNemar significance report for Conformal-Recovery runs."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from typing import Any

import numpy as np
import tyro


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b=saved, c=harmed)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * p_one)


@dataclasses.dataclass
class Args:
    vanilla_json: str
    compare_jsons: list[str]
    out_json: str = ""


def main(args: Args) -> None:
    with open(args.vanilla_json) as f:
        van = json.load(f)

    van_map = {(e["task_id"], e["ep_idx"]): e for e in van["episodes"]}
    van_sr = van["overall_success_rate"]
    van_ms = van["mean_infer_ms"]
    van_steps = van["mean_env_steps"]

    rows: list[dict[str, Any]] = []
    print("=" * 126)
    print(
        f"{'Run / Mode':32s} | {'SR':>11s} | {'dSR':>7s} | {'Saved':>5s} | {'Harm':>4s} | {'Net':>4s} | "
        f"{'p-val':>6s} | {'Trig%':>6s} | {'Steps':>6s} | {'Infer ms (x)':>14s}"
    )
    print("-" * 126)
    print(
        f"{van['tag'][:32]:32s} | {van_sr*100:5.1f}% ({van['total_successes']:2d}/{van['total_episodes']:2d}) | "
        f"{'+0.0%':>7s} | {'-':>5s} | {'-':>4s} | {'-':>4s} | {'-':>6s} | {'0.0%':>6s} | "
        f"{van_steps:6.1f} | {van_ms:6.1f} (1.00x)"
    )

    for cj in args.compare_jsons:
        with open(cj) as f:
            cur = json.load(f)
        cur_map = {(e["task_id"], e["ep_idx"]): e for e in cur["episodes"]}
        common_keys = sorted(set(van_map.keys()) & set(cur_map.keys()))
        saved, harmed, both_s, both_f = 0, 0, 0, 0
        for k in common_keys:
            vs = bool(van_map[k]["success"])
            cs = bool(cur_map[k]["success"])
            if (not vs) and cs:
                saved += 1
            elif vs and (not cs):
                harmed += 1
            elif vs and cs:
                both_s += 1
            else:
                both_f += 1

        n_common = len(common_keys)
        sr = (both_s + saved) / max(1, n_common)
        vsr = (both_s + harmed) / max(1, n_common)
        dsr = sr - vsr
        pval = mcnemar_exact_pvalue(saved, harmed)
        cost_ratio = cur["mean_infer_ms"] / max(1e-6, van_ms)

        row = {
            "tag": cur["tag"],
            "mode": cur["mode"],
            "alpha": cur.get("alpha"),
            "n_common": n_common,
            "vanilla_sr": vsr,
            "sr": sr,
            "delta_sr": dsr,
            "saved": saved,
            "harmed": harmed,
            "net_gain": saved - harmed,
            "both_succ": both_s,
            "both_fail": both_f,
            "mcnemar_p": pval,
            "triggered_ep_rate": cur["triggered_episode_rate"],
            "total_recoveries": cur["total_recoveries"],
            "mean_env_steps": cur["mean_env_steps"],
            "step_saving_pct": (1.0 - cur["mean_env_steps"] / max(1e-6, van_steps)) * 100.0,
            "mean_infer_ms": cur["mean_infer_ms"],
            "infer_cost_ratio": cost_ratio,
        }
        rows.append(row)
        print(
            f"{cur['tag'][:32]:32s} | {sr*100:5.1f}% ({both_s+saved:2d}/{n_common:2d}) | "
            f"{dsr*100:+6.1f}% | {saved:5d} | {harmed:4d} | {saved-harmed:+4d} | "
            f"{pval:6.3f} | {cur['triggered_episode_rate']*100:5.1f}% | {cur['mean_env_steps']:6.1f} | "
            f"{cur['mean_infer_ms']:6.1f} ({cost_ratio:4.2f}x)"
        )
    print("=" * 126)

    if args.out_json:
        out_p = pathlib.Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump({"vanilla": van["tag"], "vanilla_sr": van_sr, "vanilla_infer_ms": van_ms, "comparisons": rows}, f, indent=2)
        print(f"Saved comparison -> {out_p}")


if __name__ == "__main__":
    main(tyro.cli(Args))
