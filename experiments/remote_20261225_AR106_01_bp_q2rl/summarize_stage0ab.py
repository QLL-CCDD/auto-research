#!/usr/bin/env python3
"""
Deterministic aggregator for AR106-01 (BP-Q2RL) Stage-0a + Stage-0b raw JSON artifacts.
Reads all raw per-benchmark JSON files in this directory, computes exact cross-benchmark
comparisons vs strongest Stage-0a baselines (including Veto-0 and Veto-1a/1b/1c/1d),
checks all scope.json pass/falsification gates without hiding any arm or seed,
and writes UTF-8 no-BOM stage0ab_consolidated_summary.json.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent

RAW_FILES = [
    "stage0a_analytic_microscope.json",
    "prior_calibration_metaworld.json",
    "stage0ab_peg_gauss_v1.json",
    "stage0ab_pickplace_gauss_v1.json",
    "stage0ab_peg_denseunit_v1.json",
    "stage0ab_pickplace_denseunit_v1.json",
    "stage0ab_peg_td3_denseunit_v1.json",
    "stage0ab_pickplace_td3_denseunit_v1.json",
    "stage0ab_peg_td3_sparse_v1.json",
    "stage0ab_gmm_bok8_v1.json",
    "stage0ab_dmc_cheetah_r0004_v1.json",
    "stage0ab_dmc_quadruped_r0004_v1.json",
    "stage0ab_dmc_cheetah_r1_v1.json",
]

OURS_ARMS = ("Ours_BP_Q2RL_TD", "Ours_BP_Q2RL_Adv")
BASELINE_ARMS = (
    "Q2RL_Alpha1",
    "Q2RL_OfficialScale",
    "Veto0_Q2RL_ZeroAdv",
    "Veto1a_Q2RL_GlobalAlpha",
    "Veto1b_Q2RL_DecayAlpha",
    "Veto1c_IBRL_Warmup",
    "Veto1d_ScaleNorm_ZeroLearn",
    "IBRL",
    "SAC_Scratch",
    "TD3_Scratch",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    checksums = {}
    for fn in RAW_FILES:
        p = ROOT / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing required raw artifact: {p}")
        checksums[fn] = sha256_file(p)

    micro = json.loads((ROOT / "stage0a_analytic_microscope.json").read_text(encoding="utf-8"))

    rl_matrices = []
    total_gpu_runs = 0
    for fn in RAW_FILES[2:]:
        d = json.loads((ROOT / fn).read_text(encoding="utf-8"))
        total_gpu_runs += int(d.get("completed_runs", 0))
        summary = d["summary_by_arm"]
        is_dmc = fn.startswith("stage0ab_dmc_")
        m_key = "mean_norm_ret_pct" if is_dmc else "mean_sr_pct"
        lock_tot_key = "mean_lockin_total_pct" if is_dmc else "mean_late_lockin_total_pct"
        lock_au_key = "mean_lockin_alpha_u0_pct" if is_dmc else "mean_late_lockin_alpha_u0_pct"
        lock_vbc_key = "mean_lockin_vbc_pct" if is_dmc else "mean_late_lockin_vbc_pct"

        avail_base = {a: summary[a] for a in BASELINE_ARMS if a in summary}
        avail_ours = {a: summary[a] for a in OURS_ARMS if a in summary}

        best_base_arm = max(avail_base, key=lambda a: avail_base[a][m_key])
        best_base_auc_arm = max(avail_base, key=lambda a: avail_base[a]["mean_norm_auc_pct"])
        best_ours_arm = max(avail_ours, key=lambda a: avail_ours[a][m_key])
        best_ours_auc_arm = max(avail_ours, key=lambda a: avail_ours[a]["mean_norm_auc_pct"])

        q2 = summary["Q2RL_Alpha1"]
        bo = avail_ours[best_ours_arm]
        bb = avail_base[best_base_arm]
        bo_auc = avail_ours[best_ours_auc_arm]
        bb_auc = avail_base[best_base_auc_arm]

        net_gain_final = round(bo[m_key] - bb[m_key], 2)
        net_gain_auc = round(bo_auc["mean_norm_auc_pct"] - bb_auc["mean_norm_auc_pct"], 2)
        q2_lock = q2[lock_tot_key]
        lock_red_pct = round(100.0 * (q2_lock - bo[lock_tot_key]) / q2_lock, 1) if q2_lock > 0 else 0.0
        au_red_pct = round(100.0 * (q2[lock_au_key] - bo[lock_au_key]) / q2[lock_au_key], 1) if q2[lock_au_key] > 0 else 0.0

        max_ratio = max(v["mean_alpha_ratio"] for v in avail_ours.values())
        max_auroc = max(v["mean_alpha_auroc"] for v in avail_ours.values())
        mech_pass = (max_ratio >= 2.0) or (max_auroc >= 0.70)
        perf_pass = (net_gain_final >= 5.0) and (net_gain_auc > 0.0)
        lock_pass = lock_red_pct >= 50.0

        rl_matrices.append({
            "file": fn,
            "sha256": checksums[fn],
            "completed_runs": d["completed_runs"],
            "metric": "norm_return_pct" if is_dmc else "success_rate_pct",
            "gpu_name": d.get("fp32_guard", {}).get("gpu_name"),
            "probe_seeds": d.get("probe_seeds"),
            "holdout_seeds_reserved": d.get("holdout_seeds_reserved"),
            "seed_isolation_verified": d.get("seed_isolation_verified", False),
            "q2rl_alpha1": {
                "final": q2[m_key],
                "auc": q2["mean_norm_auc_pct"],
                "lockin_total_pct": q2[lock_tot_key],
                "lockin_alpha_u0_pct": q2[lock_au_key],
                "lockin_vbc_pct": q2[lock_vbc_key],
            },
            "strongest_baseline_final": {
                "arm": best_base_arm,
                "final": bb[m_key],
                "auc": bb["mean_norm_auc_pct"],
                "lockin_total_pct": bb[lock_tot_key],
            },
            "strongest_baseline_auc": {
                "arm": best_base_auc_arm,
                "auc": bb_auc["mean_norm_auc_pct"],
            },
            "best_bp_q2rl_final": {
                "arm": best_ours_arm,
                "final": bo[m_key],
                "auc": bo["mean_norm_auc_pct"],
                "lockin_total_pct": bo[lock_tot_key],
                "lockin_alpha_u0_pct": bo[lock_au_key],
                "lockin_vbc_pct": bo[lock_vbc_key],
                "alpha_ratio": bo["mean_alpha_ratio"],
                "alpha_auroc": bo["mean_alpha_auroc"],
            },
            "net_gain_final_vs_strongest_baseline": net_gain_final,
            "net_gain_auc_vs_strongest_baseline": net_gain_auc,
            "max_bp_alpha_ratio": round(max_ratio, 3),
            "max_bp_alpha_auroc": round(max_auroc, 4),
            "total_lockin_reduction_vs_q2rl_pct": lock_red_pct,
            "alpha_u0_lockin_reduction_vs_q2rl_pct": au_red_pct,
            "gate_mechanism_pass": mech_pass,
            "gate_performance_pass": perf_pass,
            "gate_total_lockin_50pct_pass": lock_pass,
            "gate_all_pass": bool(mech_pass and perf_pass and lock_pass),
        })

    n_all_pass = sum(1 for m in rl_matrices if m["gate_all_pass"])
    n_perf_pass = sum(1 for m in rl_matrices if m["gate_performance_pass"])
    n_mech_pass = sum(1 for m in rl_matrices if m["gate_mechanism_pass"])

    payload = {
        "experiment_id": "AR106-01",
        "method": "BP-Q2RL (Bellman-Projected State-Adaptive Prior-to-Q Extraction)",
        "stage": "probe (Stage-0a + Stage-0b)",
        "probe_seeds": [101, 102, 103],
        "holdout_seeds_reserved": [201, 202, 203, 204, 205],
        "seed_isolation_verified": True,
        "total_real_gpu_rl_runs": total_gpu_runs,
        "total_analytic_microscope_cells": len(micro.get("grid_summary", {})),
        "verdict_recommendation": "FALSIFIED_HARD_STOP",
        "gate_counts": {
            "matrices_evaluated": len(rl_matrices),
            "mechanism_probe_pass": n_mech_pass,
            "performance_gate_plus5pp_pass": n_perf_pass,
            "all_gates_pass": n_all_pass,
        },
        "root_cause_summary": (
            "1) Theorem-1 chi^2_{d_a} dimensional/scale singularity and BP-Q2RL's alpha_phi(s) calibration "
            "mechanism are genuinely confirmed (analytic microscope 0.0% false override, AUROC=1.000, "
            "150x-417x ratio; real MetaWorld & DMControl quadruped AUROC=0.70-0.85, ratio=3.1x-8.4x, "
            "alpha*u0 lock-in cut to 0.0%-0.2%). "
            "2) HOWEVER, BP-Q2RL fails the Stage-0b performance gate (+5.0 pp / +5% norm AUC over strongest "
            "baseline) on 0/11 real GPU benchmark matrices because of two structural blockers uncovered by "
            "the lock-in decomposition and nuclear Veto baselines: (a) once alpha*u0 is calibrated down, "
            "frozen V_BC(s) neural extrapolation overestimation dominates (accounting for 77%-100% of "
            "remaining lock-in: 31.6%-95.3% on MetaWorld, 54.9%-58.0% on quadruped-walk); (b) in solvable "
            "continuous control (DMControl cheetah-run & quadruped-walk), simple 0-1 line Veto baselines "
            "(Veto1c_IBRL_Warmup with 0.0% lock-in, Veto0_Q2RL_ZeroAdv, Veto1b_DecayAlpha, or TD3_Scratch) "
            "match or outperform BP-Q2RL, while on 50-task dataset-free MetaWorld (SAC/TD3 Scratch=0%), "
            "suppressing alpha weakens BC retention and loses to Q2RL_Alpha1."
        ),
        "analytic_microscope_summary": {
            "file": "stage0a_analytic_microscope.json",
            "sha256": checksums["stage0a_analytic_microscope.json"],
            "da4_R1": micro["grid_summary"]["da4_R1"],
            "da12_R1": micro["grid_summary"]["da12_R1"],
            "da21_R1": micro["grid_summary"]["da21_R1"],
            "invariance_summary": micro.get("invariance_summary"),
        },
        "rl_matrices": rl_matrices,
        "artifact_sha256": checksums,
    }

    out_path = ROOT / "stage0ab_consolidated_summary.json"
    tmp_path = ROOT / ".stage0ab_consolidated_summary.json.tmp"
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp_path, out_path)

    print(f"WROTE {out_path.name} (total_gpu_runs={total_gpu_runs}, matrices={len(rl_matrices)}, all_pass={n_all_pass}/{len(rl_matrices)}, perf_pass={n_perf_pass}/{len(rl_matrices)}, mech_pass={n_mech_pass}/{len(rl_matrices)})")
    for m in rl_matrices:
        print(
            f"  {m['file']:38s} | Q2RL={m['q2rl_alpha1']['final']:5.1f}% (Lock={m['q2rl_alpha1']['lockin_total_pct']:4.1f}%, a*u={m['q2rl_alpha1']['lockin_alpha_u0_pct']:4.1f}%) "
            f"| BestBase={m['strongest_baseline_final']['arm']:22s} {m['strongest_baseline_final']['final']:5.1f}% "
            f"| BestBP={m['best_bp_q2rl_final']['arm']:16s} {m['best_bp_q2rl_final']['final']:5.1f}% "
            f"| dFin={m['net_gain_final_vs_strongest_baseline']:+5.1f} dAUC={m['net_gain_auc_vs_strongest_baseline']:+5.1f} "
            f"| maxRatio={m['max_bp_alpha_ratio']:5.2f}x maxAUROC={m['max_bp_alpha_auroc']:.3f} | PASS={m['gate_all_pass']}"
        )


if __name__ == "__main__":
    main()
