"""Stage-0b empirical validation for AR105-02 (SCCA) — v3 Gate 1 Track A focus + full G4 disclosure.

Strictly probe_seeds = [0, 1] (zero holdout touch), strict torch.float32 (allow_tf32=False),
all 25 baselines + SCCA evaluated on identical splits & same physical GPU (G8/G12/G29).

Primary Scientific Axis — Track A (Single-Model Calibration Audit + Blind-Spot Capture + 4-Axis Attribution):
  1. sbibm (Two Moons 2D, Gaussian Linear Uniform 10D, SLCP 5D with zero-leakage rhat<1.02 MCMC):
     - Exact null FPR on Oracle-True (0/6 target)
     - Detection TPR across 15 real trained models (including Val-recalibrated FactGauss_15k_MargCal!)
     - Sample scaling L in {200, 500, 1000} on genuinely miscalibrated SLCP FactGauss_15k & NPE-MAF_1k
  2. Multivariate Probabilistic TS (ETTh1 D=168, Weather D=252, strict G29 non-overlapping stride=H):
     - 3 EXACT Shared-Backbone Marginally-Recalibrated Pairs (PatchTST, DeepAR, DLinear):
       Diag-MargCal (calibrated 1D marginals, zero correlation) vs LR-JointCal (identical RMSE + joint cov!)
     - Direct non-saturated Track A comparison of all 25 baselines on catching Diag-MargCal
       correlation blindness, plus same-backbone SCCA-Spec differential gap (Diag-MargCal - LR-JointCal)
       and 4-axis fault attribution!
  3. Full G4 transparency: ALL 25 baselines and Track B ranking correlations (vs C2ST-Oracle, JointNLL,
     EnergyScore, RMSE) disclosed completely without omission.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

try:
    from experiments.common import tier1_harness as _t1h
except Exception:
    _t1h = None

from baselines import eval_all_baselines
from sbibm_suite import build_sbibm_task_pool
from scca_core import enforce_strict_fp32, get_device, run_scca
from ts_suite import build_ts_benchmark_pool


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _spearman_safe(a: list[float], b: list[float]) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    rho, _ = stats.spearmanr(a, b)
    return 0.0 if not math.isfinite(float(rho)) else float(rho)


def _audit_model_pool(
    x_eval: np.ndarray,
    y_true: np.ndarray,
    pool: dict[str, dict[str, Any]],
    seed: int,
    device: torch.device,
    *,
    time_series: bool = False,
    gap: int = 0,
    ts_block_len: int = 1,
    ts_shape: tuple[int, int] | None = None,
    oracle_key: str = "c2st_oracle",
) -> dict[str, Any]:
    """Run SCCA + ALL 25 baselines on every model in the pool with full disclosure."""
    per_model: dict[str, Any] = {}
    timings_ms: list[float] = []

    for m_idx, (m_name, m_info) in enumerate(pool.items()):
        y_sim = m_info["y_sim"]
        s_seed = 60000 + 1000 * seed + 17 * m_idx

        t0 = time.perf_counter()
        scca_res = run_scca(
            x_eval,
            y_true,
            y_sim,
            seed=s_seed,
            n_perm=1999 if time_series else 499,
            time_series=time_series,
            gap=gap,
            ts_block_len=ts_block_len,
            ts_shape=ts_shape,
            device=device,
        )
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

        base_res = eval_all_baselines(
            x_eval,
            y_true,
            y_sim,
            seed=s_seed + 3,
            time_series=time_series,
            gap=gap,
            ts_block_len=ts_block_len,
            include_classifiers=True,
            device=device,
        )

        entry: dict[str, Any] = {
            "family": m_info["family"],
            oracle_key: m_info[oracle_key],
            "is_oracle_null": bool(m_info.get("is_oracle_null", False)),
            "is_factorized": bool(m_info.get("is_factorized", False)),
            "is_margcal_pair": bool(m_info.get("is_margcal_pair", False)),
            "is_margcal_factorized": bool(m_info.get("is_margcal_factorized", False)),
            "SCCA": {
                "pvalue": round(float(scca_res["pvalue_bonf"]), 6),
                "pvalue_evalue": round(float(scca_res["pvalue_evalue"]), 6),
                "score": round(float(scca_res["score"]), 4),
                "top_axis": scca_res["top_axis"],
                "spec_mode": scca_res["spec_mode"],
                "axis_scores": {k: round(float(v), 4) for k, v in scca_res["axis_scores"].items()},
                "axis_pvals": {k: round(float(v), 6) for k, v in scca_res["axis_pvals"].items()},
            },
        }
        if "traj_rmse" in m_info:
            entry["traj_rmse"] = m_info["traj_rmse"]

        for b_name, b_val in base_res.items():
            entry[b_name] = {
                "pvalue": None if b_val.get("pvalue") is None else round(float(b_val["pvalue"]), 6),
                "score": round(float(b_val["score"]), 5),
            }
        per_model[m_name] = entry

    meta_keys = {
        "family",
        oracle_key,
        "is_oracle_null",
        "is_factorized",
        "is_margcal_pair",
        "is_margcal_factorized",
        "traj_rmse",
        "SCCA",
    }
    all_methods = ["SCCA"] + [k for k in next(iter(per_model.values())).keys() if k not in meta_keys]

    trained_names = [m for m, v in per_model.items() if not v["is_oracle_null"]]
    oracle_vals = [float(per_model[m][oracle_key]) for m in trained_names]
    best_oracle = min(oracle_vals)

    if oracle_key == "c2st_oracle":
        miscal_names = [m for m in trained_names if per_model[m][oracle_key] >= 0.56]
        if not miscal_names:
            miscal_names = trained_names
    else:
        miscal_names = trained_names

    # Non-saturated Track A subset on TS: the 3 marginally-recalibrated factorized models
    margcal_diag_names = [m for m in trained_names if per_model[m]["is_margcal_pair"] and per_model[m]["is_factorized"]]
    margcal_lr_names = [m for m in trained_names if per_model[m]["is_margcal_pair"] and not per_model[m]["is_factorized"]]

    method_summary: dict[str, Any] = {}
    for meth in all_methods:
        scores = [float(per_model[m][meth]["score"]) for m in trained_names]
        rho = _spearman_safe(scores, oracle_vals)
        best_pick_idx = int(np.argmin(scores))
        top1_regret = oracle_vals[best_pick_idx] - best_oracle

        pvals_miscal = [per_model[m][meth]["pvalue"] for m in miscal_names]
        tpr = (
            round(100.0 * sum(1 for p in pvals_miscal if p <= 0.05) / float(len(pvals_miscal)), 1)
            if pvals_miscal and all(p is not None for p in pvals_miscal)
            else None
        )

        oracle_p = per_model["Oracle-True"][meth]["pvalue"] if "Oracle-True" in per_model else None

        fact_names = [m for m in trained_names if per_model[m]["is_factorized"]]
        fact_tpr = (
            round(100.0 * sum(1 for m in fact_names if per_model[m][meth]["pvalue"] <= 0.05) / float(len(fact_names)), 1)
            if fact_names and all(per_model[m][meth]["pvalue"] is not None for m in fact_names)
            else None
        )

        # Track A shared-backbone Diag-MargCal detection & LR-JointCal comparison
        mc_diag_tpr = (
            round(100.0 * sum(1 for m in margcal_diag_names if per_model[m][meth]["pvalue"] <= 0.05) / float(len(margcal_diag_names)), 1)
            if margcal_diag_names and all(per_model[m][meth]["pvalue"] is not None for m in margcal_diag_names)
            else None
        )
        mc_lr_rej = (
            round(100.0 * sum(1 for m in margcal_lr_names if per_model[m][meth]["pvalue"] <= 0.05) / float(len(margcal_lr_names)), 1)
            if margcal_lr_names and all(per_model[m][meth]["pvalue"] is not None for m in margcal_lr_names)
            else None
        )
        # Pairwise separation: fraction of the 3 shared-backbone pairs where method gives lower score to LR-JointCal than Diag-MargCal
        pair_win = None
        if margcal_diag_names and margcal_lr_names:
            wins = 0
            pairs_cnt = 0
            for base_tag in ("PatchTST", "DeepAR", "DLinear"):
                dn, ln = f"{base_tag}-Diag-MargCal", f"{base_tag}-LR-JointCal"
                if dn in per_model and ln in per_model:
                    pairs_cnt += 1
                    if per_model[ln][meth]["score"] < per_model[dn][meth]["score"]:
                        wins += 1
            pair_win = round(100.0 * wins / float(max(1, pairs_cnt)), 1)

        method_summary[meth] = {
            "tpr_pct": tpr,
            "factorized_tpr_pct": fact_tpr,
            "margcal_diag_tpr_pct": mc_diag_tpr,
            "margcal_lr_rej_pct": mc_lr_rej,
            "shared_backbone_lr_beats_diag_pct": pair_win,
            "spearman_rho": round(rho, 4),
            "top1_pick": trained_names[best_pick_idx],
            "top1_oracle_regret": round(top1_regret, 4),
            "oracle_null_pvalue": oracle_p,
        }

    # Same-backbone SCCA-Spec differential gap & attribution on TS
    shared_pair_audit = None
    if time_series:
        pairs_detail = {}
        spec_gaps = []
        spec_attr_hits = 0
        for base_tag in ("PatchTST", "DeepAR", "DLinear"):
            dn, ln = f"{base_tag}-Diag-MargCal", f"{base_tag}-LR-JointCal"
            if dn in per_model and ln in per_model:
                d_sc = per_model[dn]["SCCA"]
                l_sc = per_model[ln]["SCCA"]
                gap_z = d_sc["axis_scores"].get("spec", 0.0) - l_sc["axis_scores"].get("spec", 0.0)
                spec_gaps.append(gap_z)
                if d_sc["top_axis"] == "spec":
                    spec_attr_hits += 1
                pairs_detail[base_tag] = {
                    "shared_rmse": per_model[dn]["traj_rmse"],
                    "diag_nll": per_model[dn]["joint_nll"],
                    "lr_nll": per_model[ln]["joint_nll"],
                    "diag_scca_p": d_sc["pvalue"],
                    "lr_scca_p": l_sc["pvalue"],
                    "diag_spec_z": d_sc["axis_scores"].get("spec"),
                    "lr_spec_z": l_sc["axis_scores"].get("spec"),
                    "delta_spec_z": round(gap_z, 3),
                    "diag_top_axis": d_sc["top_axis"],
                    "diag_coord_pit_p": per_model[dn]["Coord-PIT"]["pvalue"],
                    "diag_mira_p": per_model[dn]["MIRA"]["pvalue"],
                    "diag_tarp_cvm_p": per_model[dn]["TARP-CvM"]["pvalue"],
                    "diag_switch_tarp_p": per_model[dn]["Switch-TARP-CvM"]["pvalue"],
                    "diag_pred_pca_p": per_model[dn]["Predictive-PCA"]["pvalue"],
                    "diag_pqmass_p": per_model[dn]["PQMass"]["pvalue"],
                    "diag_v1_p": per_model[dn]["V1-HotLW-Perm"]["pvalue"],
                    "diag_v3_p": per_model[dn]["V3-Whitened-cMMD-Perm"]["pvalue"],
                }
        shared_pair_audit = {
            "pairs": pairs_detail,
            "mean_delta_spec_z": round(float(np.mean(spec_gaps)), 3) if spec_gaps else None,
            "diag_spec_attribution_pct": round(100.0 * spec_attr_hits / float(max(1, len(pairs_detail))), 1),
        }

    return {
        "n_trained_models": len(trained_names),
        "n_miscal_models": len(miscal_names),
        "mean_scca_ms": round(float(np.mean(timings_ms)), 2),
        "method_summary": method_summary,
        "shared_pair_audit": shared_pair_audit,
        "per_model": per_model,
    }


def run_sample_scaling_check(
    x_eval: np.ndarray,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Compare power/p-value and wall-clock across L in {200, 500, 1000} on genuinely miscalibrated models."""
    from baselines import (
        eval_lc2st,
        eval_mira_and_tarp,
        eval_nn_ck2st,
        eval_pqmass,
        eval_v1_hotelling_lw_perm,
        eval_v3_whitened_cmmd_perm,
    )

    out = {}
    for l_sub in (200, 500, 1000):
        l_use = min(l_sub, len(y_true))
        xs, yt, ys = x_eval[:l_use], y_true[:l_use], y_sim[:l_use]
        row: dict[str, Any] = {"L": l_use}
        for nm, fn in (
            ("SCCA", lambda: run_scca(xs, yt, ys, seed=100 + l_use, n_perm=499, device=device)),
            ("MIRA", lambda: eval_mira_and_tarp(xs, yt, ys, seed=100 + l_use, mira_runs=100, device=device)["MIRA"]),
            ("L-C2ST", lambda: eval_lc2st(xs, yt, ys, seed=100 + l_use)),
            ("NN-CK2ST", lambda: eval_nn_ck2st(xs, yt, ys, seed=100 + l_use, device=device)),
            ("PQMass", lambda: eval_pqmass(yt, ys, seed=100 + l_use)),
            ("V1-HotLW-Perm", lambda: eval_v1_hotelling_lw_perm(yt, ys, seed=100 + l_use, device=device)),
            ("V3-Whitened-cMMD-Perm", lambda: eval_v3_whitened_cmmd_perm(xs, yt, ys, seed=100 + l_use, device=device)),
        ):
            t0 = time.perf_counter()
            res = fn()
            dt = (time.perf_counter() - t0) * 1000.0
            row[nm] = {
                "pvalue": round(float(res["pvalue"]), 6),
                "score": round(float(res["score"]), 4),
                "wall_ms": round(dt, 2),
            }
        out[f"L_{l_sub}"] = row
    return out


def main() -> None:
    enforce_strict_fp32()
    device = get_device()
    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    probe_seeds = [0, 1]
    print(f"=== AR105-02 Stage-0b v3 (Track A + 25 Faithful Baselines) | {gpu_name} | probe_seeds={probe_seeds} ===", flush=True)

    # ------------------------------------------------------------ Suite 1: sbibm
    sbibm_tasks = ["two_moons", "gaussian_linear_uniform", "slcp"]
    sbibm_results: dict[str, Any] = {}
    scaling_result: dict[str, Any] = {}

    for task_name in sbibm_tasks:
        sbibm_results[task_name] = {}
        for seed in probe_seeds:
            t_task = time.time()
            print(f"\n[Suite 1 sbibm] task={task_name} seed={seed} — training 15 real neural models...", flush=True)
            l_ev = 1000 if (task_name == "slcp" and seed == 0) else 600
            built = build_sbibm_task_pool(task_name, seed=seed, device=device, l_eval=l_ev, n_sim=120)
            print(f"  Reference posterior: {built['ref_meta']} | Auditing {len(built['pool'])} models...", flush=True)
            audit = _audit_model_pool(
                built["x_eval"][:600],
                built["y_true"][:600],
                {k: {**v, "y_sim": v["y_sim"][:600]} for k, v in built["pool"].items()},
                seed=seed,
                device=device,
                time_series=False,
                oracle_key="c2st_oracle",
            )
            audit["ref_meta"] = built["ref_meta"]
            audit["elapsed_sec"] = round(time.time() - t_task, 2)
            sbibm_results[task_name][f"seed_{seed}"] = audit

            ms = audit["method_summary"]
            print(
                f"  -> [{task_name} s{seed}] TPR: SCCA={ms['SCCA']['tpr_pct']}% | MIRA={ms['MIRA']['tpr_pct']}% | "
                f"PoolTARP={ms['TARP-CvM']['tpr_pct']}% | SwTARP={ms['Switch-TARP-CvM']['tpr_pct']}% | "
                f"PredPCA={ms['Predictive-PCA']['tpr_pct']}% | Coord={ms['Coord-PIT']['tpr_pct']}% | "
                f"PQMass={ms['PQMass']['tpr_pct']}% | V1={ms['V1-HotLW-Perm']['tpr_pct']}% | "
                f"V3={ms['V3-Whitened-cMMD-Perm']['tpr_pct']}% | L-C2ST={ms['L-C2ST']['tpr_pct']}% | "
                f"kNN-CK2ST={ms['NN-CK2ST']['tpr_pct']}%",
                flush=True,
            )

            # A3 fix: sample scaling on genuinely miscalibrated SLCP models (FactGauss_15k & FactGauss_15k_MargCal & NPE-MAF_1k)
            if task_name == "slcp" and seed == 0:
                for m_sc in ("FactGauss_15k", "FactGauss_15k_MargCal", "NPE-MAF_1k"):
                    scaling_result[f"slcp_{m_sc}"] = run_sample_scaling_check(
                        built["x_eval"], built["y_true"], built["pool"][m_sc]["y_sim"], device=device
                    )

    # ------------------------------------------------------------ Suite 2: ETTh1 & Weather
    ts_datasets = ["ETTh1", "Weather"]
    ts_results: dict[str, Any] = {}

    for ds_name in ts_datasets:
        ts_results[ds_name] = {}
        for seed in probe_seeds:
            t_ds = time.time()
            print(f"\n[Suite 2 TS] dataset={ds_name} seed={seed} — training 14 real models (3 shared-backbone MargCal pairs)...", flush=True)
            built = build_ts_benchmark_pool(ds_name, seed=seed, device=device, n_sim=100)
            print(
                f"  Meta: rows={built['meta']['n_rows']}, C={built['c_dim']}, H={built['horizon']}, "
                f"D={built['d_total']}, non-overlapping audit windows={built['n_audit_windows']}",
                flush=True,
            )
            audit = _audit_model_pool(
                built["x_eval"],
                built["y_true"],
                built["pool"],
                seed=seed + 50,
                device=device,
                time_series=True,
                gap=2,
                ts_block_len=1,
                ts_shape=(built["c_dim"], built["horizon"]),
                oracle_key="joint_nll",
            )
            audit["dataset_meta"] = built["meta"]
            audit["c_dim"] = built["c_dim"]
            audit["horizon"] = built["horizon"]
            audit["d_total"] = built["d_total"]
            audit["n_audit_windows"] = built["n_audit_windows"]
            audit["elapsed_sec"] = round(time.time() - t_ds, 2)
            ts_results[ds_name][f"seed_{seed}"] = audit

            ms = audit["method_summary"]
            sp = audit["shared_pair_audit"]
            print(
                f"  -> [{ds_name} s{seed}] MargCal-Diag TPR: SCCA={ms['SCCA']['margcal_diag_tpr_pct']}% | "
                f"MIRA={ms['MIRA']['margcal_diag_tpr_pct']}% | PoolTARP={ms['TARP-CvM']['margcal_diag_tpr_pct']}% | "
                f"SwTARP={ms['Switch-TARP-CvM']['margcal_diag_tpr_pct']}% | Coord={ms['Coord-PIT']['margcal_diag_tpr_pct']}% | "
                f"PredPCA={ms['Predictive-PCA']['margcal_diag_tpr_pct']}% | PQMass={ms['PQMass']['margcal_diag_tpr_pct']}% | "
                f"V1={ms['V1-HotLW-Perm']['margcal_diag_tpr_pct']}% | V3={ms['V3-Whitened-cMMD-Perm']['margcal_diag_tpr_pct']}%",
                flush=True,
            )
            print(
                f"     Shared-Backbone LR>Diag win%: SCCA={ms['SCCA']['shared_backbone_lr_beats_diag_pct']}% | "
                f"MIRA={ms['MIRA']['shared_backbone_lr_beats_diag_pct']}% | SwTARP={ms['Switch-TARP-CvM']['shared_backbone_lr_beats_diag_pct']}% | "
                f"Coord={ms['Coord-PIT']['shared_backbone_lr_beats_diag_pct']}% | PredPCA={ms['Predictive-PCA']['shared_backbone_lr_beats_diag_pct']}% | "
                f"PQMass={ms['PQMass']['shared_backbone_lr_beats_diag_pct']}% | V1={ms['V1-HotLW-Perm']['shared_backbone_lr_beats_diag_pct']}% | "
                f"V3={ms['V3-Whitened-cMMD-Perm']['shared_backbone_lr_beats_diag_pct']}% | "
                f"MeanSpecGap={sp['mean_delta_spec_z']} | SpecAttr={sp['diag_spec_attribution_pct']}%",
                flush=True,
            )

    def _agg_suite(suite_dict: dict[str, Any]) -> dict[str, Any]:
        runs = [v for t in suite_dict.values() for v in t.values()]
        methods = list(runs[0]["method_summary"].keys())
        agg: dict[str, Any] = {}
        for m in methods:
            tprs = [r["method_summary"][m]["tpr_pct"] for r in runs if r["method_summary"][m]["tpr_pct"] is not None]
            ftprs = [r["method_summary"][m]["factorized_tpr_pct"] for r in runs if r["method_summary"][m]["factorized_tpr_pct"] is not None]
            mc_d = [r["method_summary"][m]["margcal_diag_tpr_pct"] for r in runs if r["method_summary"][m]["margcal_diag_tpr_pct"] is not None]
            mc_l = [r["method_summary"][m]["margcal_lr_rej_pct"] for r in runs if r["method_summary"][m]["margcal_lr_rej_pct"] is not None]
            pw = [r["method_summary"][m]["shared_backbone_lr_beats_diag_pct"] for r in runs if r["method_summary"][m]["shared_backbone_lr_beats_diag_pct"] is not None]
            rhos = [r["method_summary"][m]["spearman_rho"] for r in runs]
            regs = [r["method_summary"][m]["top1_oracle_regret"] for r in runs]
            null_ps = [r["method_summary"][m]["oracle_null_pvalue"] for r in runs if r["method_summary"][m]["oracle_null_pvalue"] is not None]
            agg[m] = {
                "mean_tpr_pct": round(float(np.mean(tprs)), 2) if tprs else None,
                "mean_factorized_tpr_pct": round(float(np.mean(ftprs)), 2) if ftprs else None,
                "mean_margcal_diag_tpr_pct": round(float(np.mean(mc_d)), 2) if mc_d else None,
                "mean_margcal_lr_rej_pct": round(float(np.mean(mc_l)), 2) if mc_l else None,
                "mean_shared_backbone_lr_beats_diag_pct": round(float(np.mean(pw)), 2) if pw else None,
                "mean_spearman_rho": round(float(np.mean(rhos)), 4),
                "mean_top1_regret": round(float(np.mean(regs)), 4),
                "oracle_null_fpr_pct": round(100.0 * sum(1 for p in null_ps if p <= 0.05) / float(len(null_ps)), 1) if null_ps else None,
            }
        return agg

    payload = {
        "experiment_id": "AR105-02",
        "stage": "stage0b",
        "version": "v3_gate1_fix",
        "probe_seeds": probe_seeds,
        "holdout_seeds_disjoint": True,
        "precision": "torch.float32",
        "tf32_disabled": True,
        "gpu_name": gpu_name,
        "sbibm_summary": _agg_suite(sbibm_results),
        "ts_summary": _agg_suite(ts_results),
        "sample_scaling": scaling_result,
        "sbibm_runs": sbibm_results,
        "ts_runs": ts_results,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(__file__).resolve().parent / "results" / "stage0b_results.json"
    atomic_write_json(out_path, payload)
    print(f"\n=== Stage-0b v3 COMPLETE | Elapsed={payload['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
