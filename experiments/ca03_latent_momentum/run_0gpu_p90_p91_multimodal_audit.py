#!/usr/bin/env python3
"""
C-A3 (0-GPU Forensic Part A):
Read-only audit of P90 (Pi0.5 MT50) and P91 (Pi0 MT50) quantifying the exact dual-regime phase
boundary between deterministic zero-init (z=0 / Tweedie mean) and stochastic sampling (z ~ N(0,I))
across MetaWorld difficulty tiers — directly establishing where z=0 mode-averaging collapses.
"""
from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "experiments" / "ca03_latent_momentum" / "results" / "ca03_0gpu_dual_regime_audit.json"
P90_JSON = ROOT / "experiments" / "w207_rl_anatomy" / "results" / "p90_mw_rl_anatomy_full.json"
P91_JSON = ROOT / "experiments" / "w207_rl_anatomy" / "results" / "p91_pi0_mw_rl_anatomy.json"


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    report: Dict[str, Any] = {"experiment": "C-A3_0GPU_DUAL_REGIME_PHASE_BOUNDARY", "created_at": "2026-12-13 CST", "backbones": {}}
    for tag, path in [("pi05_mt50_p90", P90_JSON), ("pi0_mt50_p91", P91_JSON)]:
        d = json.loads(path.read_text(encoding="utf-8"))
        res = d["results"]
        sft = res["sft"]
        z0 = res["sft_zero_noise_t0"]
        t03 = res["sft_low_noise_t03"]
        nfe2 = res["sft_nfe2_zero"]

        tier_deltas = {}
        for tr in ["easy", "medium", "hard", "very_hard"]:
            tier_deltas[tr] = {
                "sft_iid_pct": sft["tier_sr_pct"][tr],
                "z0_k5_pct": z0["tier_sr_pct"][tr],
                "z0_k2_pct": nfe2["tier_sr_pct"][tr],
                "delta_z0_minus_iid_pp": round(z0["tier_sr_pct"][tr] - sft["tier_sr_pct"][tr], 2),
                "delta_k2z0_minus_iid_pp": round(nfe2["tier_sr_pct"][tr] - sft["tier_sr_pct"][tr], 2),
            }
        # Exact paired wins/losses of sft_iid vs z0
        s_map = {e["ep_key"]: int(bool(e["success"])) for e in sft["episodes"]}
        z_map = {e["ep_key"]: int(bool(e["success"])) for e in z0["episodes"]}
        iid_only_wins = sorted([k for k in s_map if s_map[k] == 1 and z_map[k] == 0])
        z0_only_wins = sorted([k for k in s_map if s_map[k] == 0 and z_map[k] == 1])
        report["backbones"][tag] = {
            "pooled_sr_pct": {
                "sft_iid": sft["pooled_sr_pct"],
                "low_noise_t03": t03["pooled_sr_pct"],
                "z0_k5": z0["pooled_sr_pct"],
                "z0_k2": nfe2["pooled_sr_pct"],
            },
            "tier_comparison": tier_deltas,
            "paired_iid_beats_z0_count": len(iid_only_wins),
            "paired_z0_beats_iid_count": len(z0_only_wins),
            "iid_beats_z0_episodes": iid_only_wins,
            "z0_beats_iid_episodes": z0_only_wins,
        }
        print(f"=== {tag} ===")
        print("  Pooled:", report["backbones"][tag]["pooled_sr_pct"])
        print("  Hard tier:", tier_deltas["hard"])
        print(f"  Paired flips: IID>z0={len(iid_only_wins)}, z0>IID={len(z0_only_wins)}")

    atomic_write_json(OUT_JSON, report)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
