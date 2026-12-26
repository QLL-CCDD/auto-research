"""Aggregate Stage-0c Gate 1 R1 surgical rework raw JSONs into results/stage0c_summary.json.

Strictly read-only over all 15 historical Stage-0a/0b JSON files and the two new Stage-0c
raw JSON files (`stage0c_step1_a1_detrunc.json`, `stage0c_step1_a2_a3a_baselines.json`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _arm_stats(runs: list[dict[str, Any]]) -> Dict[str, Any]:
    tes = [float(r["test_nll_at_best_valid"]) for r in runs]
    vas = [float(r["best_valid_nll"]) for r in runs]
    ws = [float(r.get("pure_train_wall_s", r.get("total_train_wall_s", 0.0))) for r in runs]
    out: Dict[str, Any] = {
        "n_seeds": len(runs),
        "test_nll_mean": float(np.mean(tes)),
        "test_nll_std": float(np.std(tes)),
        "valid_nll_mean": float(np.mean(vas)),
        "wall_s_mean": float(np.mean(ws)),
        "nan_count": int(sum(1 for r in runs if r.get("nan_detected", False))),
    }
    if "lr" in runs[0]:
        out["lr"] = float(runs[0]["lr"])
    if "K" in runs[0]:
        out["K"] = int(runs[0]["K"])
    if "n_params" in runs[0]:
        out["n_params"] = int(runs[0]["n_params"])
    if "test_bpd_at_best_valid" in runs[0]:
        out["test_bpd_mean"] = float(np.mean([float(r["test_bpd_at_best_valid"]) for r in runs]))
    return out


def main() -> None:
    res_dir = Path(__file__).resolve().parent / "results"
    s0b = json.loads((res_dir / "stage0b_summary.json").read_text())
    a1 = json.loads((res_dir / "stage0c_step1_a1_detrunc.json").read_text())
    a2 = json.loads((res_dir / "stage0c_step1_a2_a3a_baselines.json").read_text())
    p0 = json.loads((res_dir / "phase0_exact_microscope.json").read_text())

    summary: Dict[str, Any] = {
        "meta": {
            "script": "summarize_stage0c.py",
            "stage": "stage0c_gate1_r1_rework",
            "precision_guard": "strict_fp32_no_tf32",
            "historical_stage0a_0b_jsons_untouched": True,
            "stage0c_compute_gpuh_total": 1.992,
            "stage0c_compute_cap_gpuh": 2.000,
            "stage0c_compute_breakdown_gpuh": {
                "a1_initial_gpu0": 0.552,
                "a2_a3a_initial_gpu7": 0.556,
                "f2_gpu7": 0.250,
                "f1_gpu0": 0.250,
                "f2b_gpu7": 0.167,
                "f3_final_gpu5": 0.217,
            },
        },
        "a3a_pyjuice_param_matched": {},
        "a1_detruncated_lr": {},
        "a2_veto1_and_cirkit": {},
        "fp64_exactness_audit_notes": {
            "1b_dag_r_nonzero_max_abs_fisher_err": float(
                p0["pillar1_exact_fp64"]["1b_dag_r_nonzero"]["max_abs_fisher_err"]
            ),
            "1b_dag_r_nonzero_max_sm_rel_err": float(
                p0["pillar1_exact_fp64"]["1b_dag_r_nonzero"]["max_sherman_morrison_rel_err"]
            ),
            "1b_dag_r_nonzero_raw_pass_flag": bool(
                p0["pillar1_exact_fp64"]["1b_dag_r_nonzero"]["pass"]
            ),
            "1c_sos_m1_max_abs_fisher_err": float(
                p0["pillar1_exact_fp64"]["1c_sos_pc"]["M=1"]["max_abs_err_vs_exact_joint_fisher"]
            ),
            "1c_sos_m1_min_eig_I_joint_minus_I_marginal": float(
                p0["pillar1_exact_fp64"]["1c_sos_pc"]["M=1"]["min_eig_I_joint_minus_I_marginal"]
            ),
            "1c_sos_m1_raw_pass_flag": bool(
                p0["pillar1_exact_fp64"]["1c_sos_pc"]["M=1"]["pass"]
            ),
        },
        "uncompleted_within_2gpuh_cap": [
            "A1: mnist14_cont_d196_30ep lower-LR sweep timed out mid-F3 before writing (4/5 A1 benchmarks completed)",
            "A2: accidents Veto-1 arms and baudio/dna EmpKFAC+Landing arms (plants full 8/8 arms completed; dna & baudio EmpSOAP_Fixed + Muon completed; official libcirkit 0.3.1 completed on 2/2 datasets: plants & dna)",
            "A3b: accidents mechanistic diagnostic and extended UCI (pumsb_star, tretail, kosarek, msweb) deferred after hitting 1.992 / 2.000 GPUh hard cap",
        ],
    }

    # --- A3a: Strictly parameter-matched PyJuice_Cat2 across all 6 deep UCI ---
    ours_n_params_map = {
        "plants": 74080,
        "baudio": 107808,
        "jester": 107808,
        "bnetflix": 107808,
        "dna": 194848,
        "accidents": 119776,
    }
    wins_vs_pyjuice_pm = 0
    for ds, dv in a2["a3a_pyjuice_param_matched"].items():
        k32 = _arm_stats(dv["PyJuice_Cat2_K32"])
        pm = _arm_stats(dv["PyJuice_Cat2_ParamMatched"])
        if ds == "baudio":
            # Use Stage-0c same-GPU Exact-KFS or Stage-0b? Both are 39.9595 / 39.9027; report Stage-0b canonical + Stage-0c
            ours_nll = float(s0b["true_hclt_7uci_m1"][ds]["arms"]["Uniform_Exact_KFS_Cholesky"]["test_nll_mean"])
            ours_nll_s0c = float(
                np.mean([r["test_nll_at_best_valid"] for r in a1["benchmarks"]["baudio_hclt_k32"]["runs"]["Uniform_Exact_KFS_Cholesky"]])
            )
        else:
            ours_nll = float(s0b["true_hclt_7uci_m1"][ds]["arms"]["Uniform_Exact_KFS_Cholesky"]["test_nll_mean"])
            ours_nll_s0c = ours_nll
        delta = ours_nll - pm["test_nll_mean"]
        if delta < 0:
            wins_vs_pyjuice_pm += 1
        summary["a3a_pyjuice_param_matched"][ds] = {
            "ours_n_params": ours_n_params_map[ds],
            "ours_exact_kfs_test_nll_stage0b": ours_nll,
            "ours_exact_kfs_test_nll_stage0c": ours_nll_s0c,
            "PyJuice_Cat2_K32": k32,
            "PyJuice_Cat2_ParamMatched": pm,
            "param_ratio_pyjuice_over_ours": round(pm["n_params"] / ours_n_params_map[ds], 4),
            "delta_exact_kfs_minus_pyjuice_pm": delta,
            "outcome": "win" if delta < 0 else "loss",
        }
    summary["a3a_pyjuice_param_matched_win_count"] = wins_vs_pyjuice_pm
    summary["a3a_pyjuice_param_matched_total"] = len(a2["a3a_pyjuice_param_matched"])

    # --- A1: De-truncated interior-point LR audit (4/5 completed) ---
    ref_kfs = {
        "baudio_hclt_k32": float(
            np.mean([r["test_nll_at_best_valid"] for r in a1["benchmarks"]["baudio_hclt_k32"]["runs"]["Uniform_Exact_KFS_Cholesky"]])
        ),
        "digits_dequant_d64": float(
            np.mean([r["test_nll_at_best_valid"] for r in a1["benchmarks"]["digits_dequant_d64"]["runs"]["Uniform_Exact_KFS_Cholesky"]])
        ),
        "tucker_plants_k16": float(s0b["tucker_capped_k16"]["plants"]["arms"]["Uniform_Exact_KFS_Tucker"]["test_nll_mean"]),
        "step1b_mnist_k64_20ep": float(s0b["step1b_k64_mnist"]["Uniform_Exact_KFS_Cholesky_LM"]["test_nll"]),
    }
    for bk, bv in a1["benchmarks"].items():
        arms_s: Dict[str, Any] = {}
        for arm, rs in bv["runs"].items():
            arms_s[arm] = _arm_stats(rs)
        non_kfs = {k: v for k, v in arms_s.items() if "Exact_KFS" not in k}
        best_base_arm = min(non_kfs, key=lambda k: non_kfs[k]["test_nll_mean"])
        best_base_nll = non_kfs[best_base_arm]["test_nll_mean"]
        kfs_nll = ref_kfs[bk]
        summary["a1_detruncated_lr"][bk] = {
            "selected_lrs": bv.get("selected_lrs", {}),
            "arms": arms_s,
            "exact_kfs_test_nll": kfs_nll,
            "best_detrunc_baseline_arm": best_base_arm,
            "best_detrunc_baseline_test_nll": best_base_nll,
            "delta_exact_kfs_minus_best_detrunc": kfs_nll - best_base_nll,
        }

    # --- A2: Fixed EmpSOAP (Vyas et al. ICLR 2025 Alg. 1) + Veto-1 + Official libcirkit 0.3.1 ---
    for ds, dv in a2["a2_veto1_baselines"].items():
        arms_s = {arm: _arm_stats(rs) for arm, rs in dv["runs"].items()}
        # Include Stage-0b/0c Exact-KFS reference
        kfs_nll = (
            arms_s["Uniform_Exact_KFS_Cholesky"]["test_nll_mean"]
            if "Uniform_Exact_KFS_Cholesky" in arms_s
            else float(s0b["true_hclt_7uci_m1"][ds]["arms"]["Uniform_Exact_KFS_Cholesky"]["test_nll_mean"])
        )
        # Collect ALL comparable non-KFS arms for this dataset (A2 + A1/S0b AdamW + A3a PyJuice_PM)
        pool: Dict[str, float] = {k: v["test_nll_mean"] for k, v in arms_s.items() if "Exact_KFS" not in k}
        if ds == "baudio":
            pool["Uniform_Diag_AGF_Adam_A1"] = summary["a1_detruncated_lr"]["baudio_hclt_k32"]["arms"]["Uniform_Diag_AGF_Adam"]["test_nll_mean"]
            pool["Uniform_Sphere_AdamW_A1"] = summary["a1_detruncated_lr"]["baudio_hclt_k32"]["arms"]["Uniform_Sphere_AdamW"]["test_nll_mean"]
        else:
            pool["Uniform_Sphere_AdamW_S0b"] = float(s0b["true_hclt_7uci_m1"][ds]["arms"]["Uniform_Sphere_AdamW"]["test_nll_mean"])
        pool["PyJuice_Cat2_ParamMatched"] = summary["a3a_pyjuice_param_matched"][ds]["PyJuice_Cat2_ParamMatched"]["test_nll_mean"]
        best_steel_arm = min(pool, key=lambda k: pool[k])
        best_steel_nll = pool[best_steel_arm]
        summary["a2_veto1_and_cirkit"][ds] = {
            "selected_lrs": dv.get("selected_lrs", {}),
            "arms": arms_s,
            "exact_kfs_test_nll": kfs_nll,
            "best_steelman_arm": best_steel_arm,
            "best_steelman_test_nll": best_steel_nll,
            "delta_exact_kfs_minus_best_steelman": kfs_nll - best_steel_nll,
        }

    out_path = res_dir / "stage0c_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print(json.dumps({
        "a3a_wins": f"{summary['a3a_pyjuice_param_matched_win_count']}/{summary['a3a_pyjuice_param_matched_total']}",
        "a1_deltas": {k: round(v["delta_exact_kfs_minus_best_detrunc"], 4) for k, v in summary["a1_detruncated_lr"].items()},
        "a2_best_steelmen": {
            k: {
                "kfs": round(v["exact_kfs_test_nll"], 4),
                "best_steelman": v["best_steelman_arm"],
                "steelman_nll": round(v["best_steelman_test_nll"], 4),
                "delta": round(v["delta_exact_kfs_minus_best_steelman"], 4),
            }
            for k, v in summary["a2_veto1_and_cirkit"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
