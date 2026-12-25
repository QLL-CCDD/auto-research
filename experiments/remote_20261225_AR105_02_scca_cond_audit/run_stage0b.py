"""Stage-0b empirical validation for AR105-02 (SCCA) — real ML models on 2 public suites.

Strictly probe_seeds = [0, 1] (zero holdout touch), strict torch.float32 (allow_tf32=False),
all arms evaluated on the same physical GPU and identical splits (G8/G12/G29).

Decoupled Two-Track Evaluation (per external review Patch 3):
  - Track A (Single-Model Absolute Calibration Testing + 4-Axis Attribution):
      * sbibm Oracle-True null FPR check (zero false alarm on exact posterior)
      * Single-model miscalibration detection power (TPR at alpha=0.05) across real model pools
        (sbibm SLCP/Two Moons/Gaussian Linear Uniform + ETTh1/Weather)
      * Same-block TS SCCA-Spec differential gap: Factorized (DeepAR-Diag / PatchTST / DLinear)
        vs Joint Low-Rank (DeepAR-LR / TempTrans-LR) on identical chronological blocks
      * Sample-size scaling L in {200, 500, 1000} & wall-clock latency comparison vs L-C2ST/NN-CK2ST
  - Track B (Model Selection Ranking):
      * sbibm: Spearman rho & Top-1 C2ST-Oracle regret across 14-model pool + within-family pools
      * ETTh1 & Weather: Spearman rho vs Joint Multivariate NLL (full 14-model pool AND
        within-family / sharpness-matched checkpoint selection), reported alongside Energy & Variogram.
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
    """Run SCCA + ALL baselines on every model in the pool with timing and full disclosure."""
    per_model: dict[str, Any] = {}
    timings_ms: dict[str, list[float]] = {}

    for m_idx, (m_name, m_info) in enumerate(pool.items()):
        y_sim = m_info["y_sim"]
        s_seed = 60000 + 1000 * seed + 17 * m_idx

        t0 = time.perf_counter()
        scca_res = run_scca(
            x_eval,
            y_true,
            y_sim,
            seed=s_seed,
            n_perm=499,
            time_series=time_series,
            gap=gap,
            ts_block_len=ts_block_len,
            ts_shape=ts_shape,
            device=device,
        )
        t_scca = (time.perf_counter() - t0) * 1000.0
        timings_ms.setdefault("SCCA", []).append(t_scca)

        # Evaluate all baselines individually timed where relevant
        t_b0 = time.perf_counter()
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
        t_base = (time.perf_counter() - t_b0) * 1000.0
        timings_ms.setdefault("AllBaselinesTotal", []).append(t_base)

        entry: dict[str, Any] = {
            "family": m_info["family"],
            oracle_key: m_info[oracle_key],
            "is_oracle_null": bool(m_info.get("is_oracle_null", False)),
            "is_factorized": bool(m_info.get("is_factorized", False)),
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

    # Summarize Track A (Detection TPR at alpha=0.05) and Track B (Model-Selection Spearman rho & Top-1 Regret)
    all_methods = ["SCCA"] + [
        k for k in next(iter(per_model.values())).keys()
        if k not in ("family", oracle_key, "is_oracle_null", "is_factorized", "traj_rmse", "SCCA")
    ]

    trained_names = [m for m, v in per_model.items() if not v["is_oracle_null"]]
    oracle_vals = [float(per_model[m][oracle_key]) for m in trained_names]
    best_oracle = min(oracle_vals)

    # Miscalibrated models: on sbibm those with C2ST-Oracle >= 0.56 (clearly distinct from 0.50);
    # on TS all trained models (especially factorized models for correlation blindness check).
    if oracle_key == "c2st_oracle":
        miscal_names = [m for m in trained_names if per_model[m][oracle_key] >= 0.56]
        if not miscal_names:
            miscal_names = trained_names
    else:
        miscal_names = trained_names

    method_summary: dict[str, Any] = {}
    for meth in all_methods:
        scores = [float(per_model[m][meth]["score"]) for m in trained_names]
        rho = _spearman_safe(scores, oracle_vals)
        best_pick_idx = int(np.argmin(scores))
        top1_oracle = oracle_vals[best_pick_idx]
        top1_regret = top1_oracle - best_oracle

        pvals_miscal = [per_model[m][meth]["pvalue"] for m in miscal_names]
        if all(p is not None for p in pvals_miscal):
            tpr = 100.0 * sum(1 for p in pvals_miscal if p <= 0.05) / float(max(1, len(pvals_miscal)))
        else:
            tpr = None

        # Null check on Oracle-True if present
        oracle_p = per_model["Oracle-True"][meth]["pvalue"] if "Oracle-True" in per_model else None

        # Factorized subset detection rate (for TS correlation blindness!)
        fact_names = [m for m in trained_names if per_model[m]["is_factorized"]]
        if fact_names and all(per_model[m][meth]["pvalue"] is not None for m in fact_names):
            fact_tpr = 100.0 * sum(1 for m in fact_names if per_model[m][meth]["pvalue"] <= 0.05) / float(len(fact_names))
        else:
            fact_tpr = None

        method_summary[meth] = {
            "tpr_pct": None if tpr is None else round(tpr, 1),
            "factorized_tpr_pct": None if fact_tpr is None else round(fact_tpr, 1),
            "spearman_rho": round(rho, 4),
            "top1_pick": trained_names[best_pick_idx],
            "top1_oracle_regret": round(top1_regret, 4),
            "oracle_null_pvalue": oracle_p,
        }

    # On TS: compute same-block SCCA-Spec differential gap (Factorized vs Joint Low-Rank)
    ts_spec_gap = None
    if time_series:
        fact_spec = [per_model[m]["SCCA"]["axis_scores"].get("spec", 0.0) for m in trained_names if per_model[m]["is_factorized"]]
        lr_spec = [per_model[m]["SCCA"]["axis_scores"].get("spec", 0.0) for m in trained_names if not per_model[m]["is_factorized"]]
        # Also compute within-family checkpoint selection rho (DeepAR family: Diag+LR checkpoints)
        deepar_names = [m for m in trained_names if m.startswith("DeepAR")]
        within_fam_rho = {}
        if len(deepar_names) >= 4:
            ov_da = [float(per_model[m][oracle_key]) for m in deepar_names]
            for meth in all_methods:
                sv_da = [float(per_model[m][meth]["score"]) for m in deepar_names]
                within_fam_rho[meth] = round(_spearman_safe(sv_da, ov_da), 4)
        ts_spec_gap = {
            "factorized_mean_spec_z": round(float(np.mean(fact_spec)), 3) if fact_spec else None,
            "lowrank_mean_spec_z": round(float(np.mean(lr_spec)), 3) if lr_spec else None,
            "delta_spec_z": round(float(np.mean(fact_spec) - np.mean(lr_spec)), 3) if (fact_spec and lr_spec) else None,
            "within_deepar_family_rho": within_fam_rho,
        }

    return {
        "n_trained_models": len(trained_names),
        "n_miscal_models": len(miscal_names),
        "mean_scca_ms": round(float(np.mean(timings_ms["SCCA"])), 2),
        "method_summary": method_summary,
        "ts_spec_gap": ts_spec_gap,
        "per_model": per_model,
    }


def run_sample_scaling_check(
    x_eval: np.ndarray,
    y_true: np.ndarray,
    y_sim: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Compare power/score and wall-clock runtime across L in {200, 500, 1000}."""
    from baselines import eval_lc2st, eval_nn_ck2st, eval_v1_hotelling_lw_perm, eval_v3_whitened_cmmd_perm

    out = {}
    for l_sub in (200, 500, 1000):
        l_use = min(l_sub, len(y_true))
        xs, yt, ys = x_eval[:l_use], y_true[:l_use], y_sim[:l_use]
        row: dict[str, Any] = {"L": l_use}
        for nm, fn in (
            ("SCCA", lambda: run_scca(xs, yt, ys, seed=100 + l_use, n_perm=499, device=device)),
            ("L-C2ST", lambda: eval_lc2st(xs, yt, ys, seed=100 + l_use)),
            ("NN-CK2ST", lambda: eval_nn_ck2st(xs, yt, ys, seed=100 + l_use, device=device)),
            ("V1-HotLW-Perm", lambda: eval_v1_hotelling_lw_perm(xs, yt, ys, seed=100 + l_use, device=device) if False else eval_v1_hotelling_lw_perm(yt, ys, seed=100 + l_use, device=device)),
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
    print(f"=== AR105-02 Stage-0b | Device: {device} ({gpu_name}) | probe_seeds={probe_seeds} ===", flush=True)

    # ------------------------------------------------------------ Suite 1: sbibm
    sbibm_tasks = ["two_moons", "gaussian_linear_uniform", "slcp"]
    sbibm_results: dict[str, Any] = {}
    scaling_result: dict[str, Any] = {}

    for task_name in sbibm_tasks:
        sbibm_results[task_name] = {}
        for seed in probe_seeds:
            t_task = time.time()
            print(f"\n[Suite 1 sbibm] task={task_name} seed={seed} — training 14 real neural models...", flush=True)
            l_ev = 1000 if (task_name == "slcp" and seed == 0) else 600
            built = build_sbibm_task_pool(task_name, seed=seed, device=device, l_eval=l_ev, n_sim=120)
            print(
                f"  Reference posterior ({built['ref_meta']['method']}): {built['ref_meta']} | "
                f"Auditing {len(built['pool'])} models...",
                flush=True,
            )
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
                f"PredPCA={ms['Predictive-PCA']['tpr_pct']}% | V1={ms['V1-HotLW-Perm']['tpr_pct']}% | "
                f"V2V={ms['V2-Vario-Perm']['tpr_pct']}% | V3={ms['V3-Whitened-cMMD-Perm']['tpr_pct']}% | "
                f"L-C2ST={ms['L-C2ST']['tpr_pct']}%",
                flush=True,
            )
            print(
                f"     Rho: SCCA={ms['SCCA']['spearman_rho']:.3f} | MIRA={ms['MIRA']['spearman_rho']:.3f} | "
                f"PoolTARP={ms['TARP-CvM']['spearman_rho']:.3f} | SwTARP={ms['Switch-TARP-CvM']['spearman_rho']:.3f} | "
                f"PredPCA={ms['Predictive-PCA']['spearman_rho']:.3f} | V1={ms['V1-HotLW-Perm']['spearman_rho']:.3f} | "
                f"ES={ms['EnergyScore']['spearman_rho']:.3f} | Vario={ms['VariogramScore']['spearman_rho']:.3f} | "
                f"L-C2ST={ms['L-C2ST']['spearman_rho']:.3f}",
                flush=True,
            )

            # Sample-size scaling L in {200, 500, 1000} on SLCP seed 0 (MDN-Diag_15k)
            if task_name == "slcp" and seed == 0:
                scaling_result["slcp_MDN-Diag_15k"] = run_sample_scaling_check(
                    built["x_eval"], built["y_true"], built["pool"]["MDN-Diag_15k"]["y_sim"], device=device
                )

    # ------------------------------------------------------------ Suite 2: ETTh1 & Weather
    ts_datasets = ["ETTh1", "Weather"]
    ts_results: dict[str, Any] = {}

    for ds_name in ts_datasets:
        ts_results[ds_name] = {}
        for seed in probe_seeds:
            t_ds = time.time()
            print(f"\n[Suite 2 TS] dataset={ds_name} seed={seed} — training 14 real forecasters...", flush=True)
            built = build_ts_benchmark_pool(ds_name, seed=seed, device=device, n_sim=100)
            print(
                f"  Dataset meta: rows={built['meta']['n_rows']}, C={built['c_dim']}, H={built['horizon']}, "
                f"D={built['d_total']}, non-overlapping audit windows={built['n_audit_windows']}",
                flush=True,
            )
            # Strict G29: contiguous 2-fold split with gap=2 non-overlapping windows (>= 2*H steps!)
            # and MDS Wild-Rademacher block_len=1 (exact MDS on non-overlapping horizons) + Kronecker!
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
            gap_info = audit["ts_spec_gap"]
            print(
                f"  -> [{ds_name} s{seed}] Fact-TPR: SCCA={ms['SCCA']['factorized_tpr_pct']}% | "
                f"MIRA={ms['MIRA']['factorized_tpr_pct']}% | PoolTARP={ms['TARP-CvM']['factorized_tpr_pct']}% | "
                f"SwTARP={ms['Switch-TARP-CvM']['factorized_tpr_pct']}% | PredPCA={ms['Predictive-PCA']['factorized_tpr_pct']}% | "
                f"Coord={ms['Coord-PIT']['factorized_tpr_pct']}% | V1={ms['V1-HotLW-Perm']['factorized_tpr_pct']}% | "
                f"L-C2ST={ms['L-C2ST']['factorized_tpr_pct']}%",
                flush=True,
            )
            print(
                f"     JointNLL Rho: SCCA={ms['SCCA']['spearman_rho']:.3f} | MIRA={ms['MIRA']['spearman_rho']:.3f} | "
                f"PoolTARP={ms['TARP-CvM']['spearman_rho']:.3f} | SwTARP={ms['Switch-TARP-CvM']['spearman_rho']:.3f} | "
                f"PredPCA={ms['Predictive-PCA']['spearman_rho']:.3f} | V1={ms['V1-HotLW-Perm']['spearman_rho']:.3f} | "
                f"ES={ms['EnergyScore']['spearman_rho']:.3f} | Vario={ms['VariogramScore']['spearman_rho']:.3f} | "
                f"SpecGap(Fact-LR)={gap_info['delta_spec_z']}",
                flush=True,
            )

    # ------------------------------------------------------------ Aggregate cross-suite summary
    def _agg_suite(suite_dict: dict[str, Any]) -> dict[str, Any]:
        # Average TPR and Spearman rho across all (task, seed) pairs
        runs = [v for t in suite_dict.values() for v in t.values()]
        methods = list(runs[0]["method_summary"].keys())
        agg: dict[str, Any] = {}
        for m in methods:
            tprs = [r["method_summary"][m]["tpr_pct"] for r in runs if r["method_summary"][m]["tpr_pct"] is not None]
            ftprs = [r["method_summary"][m]["factorized_tpr_pct"] for r in runs if r["method_summary"][m]["factorized_tpr_pct"] is not None]
            rhos = [r["method_summary"][m]["spearman_rho"] for r in runs]
            regs = [r["method_summary"][m]["top1_oracle_regret"] for r in runs]
            null_ps = [r["method_summary"][m]["oracle_null_pvalue"] for r in runs if r["method_summary"][m]["oracle_null_pvalue"] is not None]
            agg[m] = {
                "mean_tpr_pct": round(float(np.mean(tprs)), 2) if tprs else None,
                "mean_factorized_tpr_pct": round(float(np.mean(ftprs)), 2) if ftprs else None,
                "mean_spearman_rho": round(float(np.mean(rhos)), 4),
                "mean_top1_regret": round(float(np.mean(regs)), 4),
                "oracle_null_fpr_pct": round(100.0 * sum(1 for p in null_ps if p <= 0.05) / float(len(null_ps)), 1) if null_ps else None,
            }
        return agg

    sbibm_agg = _agg_suite(sbibm_results)
    ts_agg = _agg_suite(ts_results)

    payload = {
        "experiment_id": "AR105-02",
        "stage": "stage0b",
        "probe_seeds": probe_seeds,
        "holdout_seeds_disjoint": True,
        "precision": "torch.float32",
        "tf32_disabled": True,
        "gpu_name": gpu_name,
        "sbibm_summary": sbibm_agg,
        "ts_summary": ts_agg,
        "sample_scaling": scaling_result,
        "sbibm_runs": sbibm_results,
        "ts_runs": ts_results,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(__file__).resolve().parent / "results" / "stage0b_results.json"
    atomic_write_json(out_path, payload)
    print(f"\n=== Stage-0b COMPLETE | Elapsed={payload['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
