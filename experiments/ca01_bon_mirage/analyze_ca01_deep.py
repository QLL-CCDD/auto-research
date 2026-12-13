#!/usr/bin/env python3
"""
Deep Tier-Stratified, Cross-Backbone Pooled & Theorem-2 Empirical Verification for C-A1.
Reads ONLY real completed JSONs in experiments/ca01_bon_mirage/results/.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
TAB_DIR = ROOT / "tables"

TIERS = {
    "easy": {"drawer-open-v3", "plate-slide-v3", "door-open-v3", "plate-slide-side-v3"},
    "medium": {"bin-picking-v3", "push-wall-v3", "basketball-v3", "box-close-v3"},
    "hard": {"pick-place-v3", "push-v3", "push-back-v3", "assembly-v3"},
    "very_hard": {"stick-pull-v3", "disassemble-v3", "stick-push-v3", "pick-place-wall-v3"},
}


def exact_mcnemar_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    log2 = math.log(2.0)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2) for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def agg_records(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {}
    van = [int(r["vanilla_n1"]) for r in recs]
    naive = [1 if any(r["naive_oracle_outcomes"]) else 0 for r in recs]
    clone = [1 if any(r["identical_clone_outcomes"]) else 0 for r in recs]
    crn = [1 if any(r["crn_locked_outcomes"]) else 0 for r in recs]
    det = [1 if any(r["det_cont_outcomes"]) else 0 for r in recs]
    inter_q = [1 if (0 < sum(r["identical_clone_outcomes"]) < len(r["identical_clone_outcomes"])) else 0 for r in recs]

    sr_v = 100.0 * sum(van) / n
    sr_n = 100.0 * sum(naive) / n
    sr_cl = 100.0 * sum(clone) / n
    sr_crn = 100.0 * sum(crn) / n
    sr_d = 100.0 * sum(det) / n

    d_obs = sr_n - sr_v
    d_cl = sr_cl - sr_v
    d_crn = sr_crn - sr_v
    d_cni = sr_n - sr_crn
    rho = (d_cni / d_obs) if abs(d_obs) > 1e-9 else 0.0
    gamma = (d_cl / d_obs) if abs(d_obs) > 1e-9 else 0.0

    w_cv = sum(1 for a, b in zip(clone, van) if a == 1 and b == 0)
    l_cv = sum(1 for a, b in zip(clone, van) if a == 0 and b == 1)
    w_nc = sum(1 for a, b in zip(naive, crn) if a == 1 and b == 0)
    l_nc = sum(1 for a, b in zip(naive, crn) if a == 0 and b == 1)
    w_ncl = sum(1 for a, b in zip(naive, clone) if a == 1 and b == 0)
    l_ncl = sum(1 for a, b in zip(naive, clone) if a == 0 and b == 1)

    return {
        "n": n,
        "van": sr_v, "naive": sr_n, "clone": sr_cl, "crn": sr_crn, "det": sr_d,
        "d_obs": d_obs, "d_cl": d_cl, "d_crn": d_crn, "d_cni": d_cni,
        "rho_pct": 100.0 * rho, "gamma_pct": 100.0 * gamma,
        "inter_q_pct": 100.0 * sum(inter_q) / n,
        "cv_wl": f"{w_cv}/{l_cv}", "cv_p": exact_mcnemar_p(w_cv, l_cv),
        "nc_wl": f"{w_nc}/{l_nc}", "nc_p": exact_mcnemar_p(w_nc, l_nc),
        "ncl_wl": f"{w_ncl}/{l_ncl}", "ncl_p": exact_mcnemar_p(w_ncl, l_ncl),
    }


def main() -> None:
    files = {
        "pi05": RES_DIR / "p99_ca01_bon_mirage_pi05.json",
        "pi0": RES_DIR / "p99_ca01_bon_mirage_pi0.json",
    }
    loaded = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in files.items() if p.exists()}

    lines = [
        "# Table 3 (C-A1): Pooled Dual-Backbone & Difficulty-Tier Forensics (MetaWorld-MT50, Strict FP32)",
        "",
        "## 3A. Dual-Backbone Pooled Statistical Summary (Pi0.5 3.6B + Pi0 3.3B)",
        "",
        "| Slice | n | Van N=1 | Naive N=8 | Clone N=8 | CRN N=8 | Det N=8 | d_obs | d_clone | d_CRN | rho_mirage | gamma_clone | Clone vs Van (W/L, p) | Naive vs CRN (W/L, p) | Naive vs Clone (W/L, p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for fk, lbl in [("0", "t*=0 (Initial Approach)"), ("4", "t*=20 (Mid-Contact)")]:
        pooled: List[Dict[str, Any]] = []
        for bb in ("pi05", "pi0"):
            if bb not in loaded:
                continue
            recs = loaded[bb].get("records_by_fork", {}).get(fk, [])
            pooled.extend(recs)
            a = agg_records(recs)
            if a:
                lines.append(
                    f"| {bb.upper()} {lbl} | {a['n']} | {a['van']:.1f}% | {a['naive']:.1f}% | **{a['clone']:.1f}%** | {a['crn']:.1f}% | {a['det']:.1f}% | "
                    f"+{a['d_obs']:.1f} | **+{a['d_cl']:.1f}** | +{a['d_crn']:.1f} | **{a['rho_pct']:.1f}%** | {a['gamma_pct']:.1f}% | "
                    f"{a['cv_wl']} (`{a['cv_p']:.2e}`) | {a['nc_wl']} (`{a['nc_p']:.2e}`) | {a['ncl_wl']} (`{a['ncl_p']:.3f}`) |"
                )
        ap = agg_records(pooled)
        if ap:
            lines.append(
                f"| **POOLED (Pi0.5+Pi0) {lbl}** | **{ap['n']}** | {ap['van']:.1f}% | {ap['naive']:.1f}% | **{ap['clone']:.1f}%** | {ap['crn']:.1f}% | {ap['det']:.1f}% | "
                f"+{ap['d_obs']:.1f} | **+{ap['d_cl']:.1f}** | +{ap['d_crn']:.1f} | **{ap['rho_pct']:.1f}%** | **{ap['gamma_pct']:.1f}%** | "
                f"**{ap['cv_wl']} (`{ap['cv_p']:.2e}`)** | **{ap['nc_wl']} (`{ap['nc_p']:.2e}`)** | {ap['ncl_wl']} (`{ap['ncl_p']:.3f}`) |"
            )

    lines += [
        "",
        "## 3B. Difficulty-Tier Empirical Verification of Theorem 2 Concavity (`t*=0`, Pooled Dual-Backbone `n=64`)",
        "",
        "| Tier | n | Van N=1 | Naive N=8 | Clone N=8 | CRN N=8 | Interm. q(s,a) in (0,1) | d_obs | d_clone | d_CRN | rho_mirage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_f0 = []
    for bb in ("pi05", "pi0"):
        if bb in loaded:
            all_f0.extend(loaded[bb].get("records_by_fork", {}).get("0", []))
    for tname in ["easy", "medium", "hard", "very_hard"]:
        sub = [r for r in all_f0 if r.get("env_name") in TIERS[tname]]
        a = agg_records(sub)
        if a:
            lines.append(
                f"| `{tname}` | {a['n']} | {a['van']:.1f}% | {a['naive']:.1f}% | **{a['clone']:.1f}%** | {a['crn']:.1f}% | "
                f"{a['inter_q_pct']:.1f}% | +{a['d_obs']:.1f} | **+{a['d_cl']:.1f}** | +{a['d_crn']:.1f} | **{a['rho_pct']:.1f}%** |"
            )

    out_md = TAB_DIR / "table3_tier_and_pooled_analysis.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[WROTE] {out_md}")


if __name__ == "__main__":
    main()
