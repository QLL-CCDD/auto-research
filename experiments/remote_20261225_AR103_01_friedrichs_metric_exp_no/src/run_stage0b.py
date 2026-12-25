"""Stage-0b Full 12-Arm Fair Matrix Execution Script for AR103-01 (FME-NO).

Strict FP32 (allow_tf32=False), same physical GPU, parameter-matched (+/- 2%), train-only normalization.

Full 12-arm comparison matrix (incorporating all pre-audit baselines):
  1. fno2d            (FNO-2D 1-step residual)
  2. fno2d_pf         (FNO-2D + Pushforward)
  3. fno2d_bptt5      (FNO-2D + 5-step Unrolled BPTT residual)
  4. sgno             (Diagonal SGNO, arXiv:2602.18801)
  5. ssp_normality    (Coupled Matrix-ETD + Euclidean Normality Penalty, arXiv:2605.10154)
  6. unconstrained    (Unconstrained Coupled Matrix-ETD)
  7. veto1a_euclid    (Veto-1A: Z-Scored Euclidean-Clamped Matrix-ETD, P_k = I)
  8. veto1b_gdiag     (Veto-1B: Learned Global-Diagonal Metric-ETD)
  9. veto1c_rot_sgno  (Veto-1C: Basis-Rotated SGNO, zero matrix_exp)
 10. veto1d_gchol     (Veto-1D: Learned Global Full-Cholesky Metric-ETD)
 11. fmeno_static     (FME-NO Static per-k Cholesky Friedrichs Metric-ETD)
 12. fmeno_sc         (FME-NO State-Conditioned per-k Cholesky Friedrichs Metric-ETD)

Benchmarks (probe_seeds=[0,1,2] strictly disjoint from holdout_seeds=[100..104]):
  - Primary 1: 2d_nl_rsw (2D Periodic Nonlinear Rotating Shallow-Water, 64x64, T=200, 12 arms x 3 seeds)
  - Primary 2: The Well turbulent_radiative_layer_2D (192x64 12 arms x 3 seeds + 384x128 full-res check,
               uniform log10(t_cool) conditioning + per-t_cool stratified evaluation)
  - Guardrails: 2d_phy_burgers & 2d_phy_gs (64x64, T=200, 8 arms x 3 seeds)
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from fno_backbone import assert_param_parity
from metrics_utils import write_json_atomic
from pde_benchmarks import (
    generate_apebench_2d_coupled,
    generate_nonlinear_rsw_2d,
    load_the_well_trl2d,
)
from spectral_etd import enforce_strict_fp32
from train_utils import train_and_eval_nonlinear_arm

ALL_12_ARMS = [
    "fno2d",
    "fno2d_pf",
    "fno2d_bptt5",
    "sgno",
    "ssp_normality",
    "unconstrained",
    "veto1a_euclid",
    "veto1b_gdiag",
    "veto1c_rot_sgno",
    "veto1d_gchol",
    "fmeno_static",
    "fmeno_sc",
]

GUARDRAIL_8_ARMS = [
    "fno2d",
    "fno2d_pf",
    "fno2d_bptt5",
    "sgno",
    "ssp_normality",
    "veto1a_euclid",
    "veto1b_gdiag",
    "fmeno_static",
]

FULLRES_8_ARMS = [
    "fno2d",
    "fno2d_bptt5",
    "sgno",
    "veto1a_euclid",
    "veto1b_gdiag",
    "veto1d_gchol",
    "fmeno_static",
    "fmeno_sc",
]


def aggregate_arm_runs(per_seed: Dict[str, Dict[str, Any]], arms: List[str], seeds: List[int]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    scalar_keys = [
        "gmean_nrmse",
        "mean_nrmse",
        "final_nrmse",
        "second_half_slope",
        "vpt_corr_08",
        "fourier_amp_err",
        "weighted_phase_err",
        "high_k_log_spectral_distortion",
        "linear_branch_energy_ratio",
        "linear_delta_energy_ratio",
        "latency_ms_cached",
        "latency_ms_uncached",
    ]
    for arm in arms:
        entry: Dict[str, Any] = {
            "num_params": per_seed[str(seeds[0])]["arms"][arm]["num_params"],
            "any_nan": any(per_seed[str(s)]["arms"][arm]["has_nan"] for s in seeds),
        }
        for k in scalar_keys:
            vals = [per_seed[str(s)]["arms"][arm][k] for s in seeds]
            entry[f"{k}_mean"] = round(float(np.mean(vals)), 6)
            entry[f"{k}_std"] = round(float(np.std(vals)), 6)
        # Spectral diagnostics summary if present
        if "spectral_diagnostics" in per_seed[str(seeds[0])]["arms"][arm]:
            kapps = [per_seed[str(s)]["arms"][arm]["spectral_diagnostics"]["sqrt_kappa_m_mean"] for s in seeds]
            kreiss = [per_seed[str(s)]["arms"][arm]["spectral_diagnostics"]["kreiss_emp_sup_max"] for s in seeds]
            ratios = [per_seed[str(s)]["arms"][arm]["spectral_diagnostics"]["max_kreiss_over_bound"] for s in seeds]
            entry["sqrt_kappa_m_mean"] = round(float(np.mean(kapps)), 4)
            entry["kreiss_emp_sup_max"] = round(float(np.max(kreiss)), 4)
            entry["max_kreiss_over_bound"] = round(float(np.max(ratios)), 4)
            entry["kreiss_bound_ok"] = bool(float(np.max(ratios)) <= 1.0 + 1e-4)
        summary[arm] = entry

    # Compute relative GMean nRMSE gains of FME-NO vs strongest baseline and key vetos
    fmeno_arm = "fmeno_static"
    if fmeno_arm in summary:
        ours = summary[fmeno_arm]["gmean_nrmse_mean"]
        base_arms = [a for a in arms if a not in ("fmeno_static", "fmeno_sc")]
        best_base_arm = min(base_arms, key=lambda a: summary[a]["gmean_nrmse_mean"])
        best_base_val = summary[best_base_arm]["gmean_nrmse_mean"]
        fno_lat = summary["fno2d"]["latency_ms_cached_mean"] if "fno2d" in summary else 1.0
        summary["_comparison"] = {
            "best_baseline_arm": best_base_arm,
            "best_baseline_gmean_nrmse": best_base_val,
            "fmeno_static_gmean_nrmse": ours,
            "rel_reduction_vs_best_baseline_pct": round((best_base_val - ours) / max(best_base_val, 1e-12) * 100.0, 2),
            "fmeno_sc_gmean_nrmse": summary["fmeno_sc"]["gmean_nrmse_mean"] if "fmeno_sc" in summary else None,
            "fmeno_latency_ratio_cached": round(summary[fmeno_arm]["latency_ms_cached_mean"] / max(fno_lat, 1e-9), 4),
            "fmeno_latency_ratio_uncached": round(summary[fmeno_arm]["latency_ms_uncached_mean"] / max(fno_lat, 1e-9), 4),
        }
        for v_arm in ("veto1a_euclid", "veto1b_gdiag", "veto1c_rot_sgno", "veto1d_gchol", "sgno", "fno2d_bptt5"):
            if v_arm in summary:
                vv = summary[v_arm]["gmean_nrmse_mean"]
                summary["_comparison"][f"rel_reduction_vs_{v_arm}_pct"] = round((vv - ours) / max(vv, 1e-12) * 100.0, 2)
    return summary


def run_benchmark_suite(
    name: str,
    ds_fn,
    arms: List[str],
    seeds: List[int],
    fno_width: int,
    modes: int,
    steps: int,
    batch_size: int,
    out_partial: Path,
    payload: Dict[str, Any],
) -> None:
    print(f"\n================ Stage-0b: {name} ({len(arms)} arms x {len(seeds)} seeds) ================")
    per_seed: Dict[str, Any] = {}
    role = ""
    data_source = ""
    raw_axis_info = None
    for seed in seeds:
        ds = ds_fn(seed)
        role = ds.get("role", role)
        data_source = ds.get("data_source", data_source)
        if "raw_axis_info" in ds:
            raw_axis_info = ds["raw_axis_info"]
        s_res: Dict[str, Any] = {
            "shape_train": list(ds["train"].shape),
            "shape_test": list(ds["test"].shape),
            "split_check": ds["split_check"],
            "arms": {},
        }
        p_counts: Dict[str, int] = {}
        for arm in arms:
            m = train_and_eval_nonlinear_arm(
                arm=arm,
                ds=ds,
                seed=seed,
                fno_width=fno_width,
                modes_y=modes,
                modes_x=modes,
                etd_modes_y=modes,
                etd_modes_x=modes,
                steps=steps,
                batch_size=batch_size,
                lr=2e-3,
                rollout_k=4,
            )
            s_res["arms"][arm] = m
            p_counts[arm] = m["num_params"]
            print(
                f"  [{name} s={seed}] {arm:15s} | gmean={m['gmean_nrmse']:.4f} final={m['final_nrmse']:.4f} "
                f"vpt={m['vpt_corr_08']:.1f} hiK={m['high_k_log_spectral_distortion']:.3f} "
                f"ph={m['weighted_phase_err']:.4f} ld_r={m['linear_delta_energy_ratio']:.3f} "
                f"lat={m['latency_ms_cached']:.3f}ms"
            )
        s_res["param_rel_diffs"] = assert_param_parity(p_counts, ref_arm="fno2d", tol=0.025)
        per_seed[str(seed)] = s_res

    summary = aggregate_arm_runs(per_seed, arms, seeds)
    print(f"  >>> {name} SUMMARY COMPARISON: {summary.get('_comparison')}")
    payload["benchmarks"][name] = {
        "role": role,
        "data_source": data_source,
        "raw_axis_info": raw_axis_info,
        "seeds": seeds,
        "arms": arms,
        "summary": summary,
        "per_seed": per_seed,
    }
    write_json_atomic(out_partial, payload)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/stage0b_results.json")
    ap.add_argument("--only", default="rsw,the_well,guardrails", help="Comma-separated subsets: rsw,the_well,guardrails")
    ap.add_argument("--skip-fullres", action="store_true")
    ap.add_argument("--tw-files", type=int, default=3)
    args = ap.parse_args()
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}

    enforce_strict_fp32()
    if not torch.cuda.is_available():
        print("FATAL: CUDA not available!", file=sys.stderr)
        sys.exit(9)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    probe_seeds = [0, 1, 2]

    payload: Dict[str, Any] = {
        "experiment": "AR103-01_stage0b_12arm_matrix",
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float32",
        "allow_tf32": False,
        "probe_seeds": probe_seeds,
        "holdout_seeds_reserved": [100, 101, 102, 103, 104],
        "benchmarks": {},
    }

    # 1. Primary Carrier 1: 2d_nl_rsw (12 arms x 3 seeds, 64x64, T=200)
    if "rsw" in wanted:
        run_benchmark_suite(
            name="2d_nl_rsw",
            ds_fn=lambda s: generate_nonlinear_rsw_2d(seed=s, n_train=48, n_test=12, device="cuda"),
            arms=ALL_12_ARMS,
            seeds=probe_seeds,
            fno_width=36,
            modes=12,
            steps=800,
            batch_size=16,
            out_partial=out_path,
            payload=payload,
        )

    # 2. Primary Carrier 2: The Well turbulent_radiative_layer_2D (192x64 + 384x128 full-res check)
    if "the_well" in wanted:
        try:
            ds_tw_192 = load_the_well_trl2d(
                downsample=2, max_train_files=args.tw_files, max_valid_files=args.tw_files, device="cuda"
            )
            run_benchmark_suite(
                name="the_well_trl2d_192x64",
                ds_fn=lambda s, _d=ds_tw_192: _d,
                arms=ALL_12_ARMS,
                seeds=probe_seeds,
                fno_width=40,
                modes=12,
                steps=700,
                batch_size=8,
                out_partial=out_path,
                payload=payload,
            )
            del ds_tw_192
            torch.cuda.empty_cache()

            if not args.skip_fullres:
                ds_tw_384 = load_the_well_trl2d(
                    downsample=1, max_train_files=args.tw_files, max_valid_files=args.tw_files, device="cuda"
                )
                run_benchmark_suite(
                    name="the_well_trl2d_384x128",
                    ds_fn=lambda s, _d=ds_tw_384: _d,
                    arms=FULLRES_8_ARMS,
                    seeds=[0, 1],
                    fno_width=40,
                    modes=12,
                    steps=500,
                    batch_size=4,
                    out_partial=out_path,
                    payload=payload,
                )
                del ds_tw_384
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"The Well benchmark failed: {exc}")
            traceback.print_exc()
            payload["benchmarks"]["the_well_trl2d_error"] = str(exc)
            write_json_atomic(out_path, payload)

    # 3. Non-Degeneracy Guardrails: 2d_phy_burgers & 2d_phy_gs (8 arms x 3 seeds, T=200)
    if "guardrails" in wanted:
        for task in ("2d_phy_burgers", "2d_phy_gs"):
            run_benchmark_suite(
                name=task,
                ds_fn=lambda s, _t=task: generate_apebench_2d_coupled(task=_t, seed=s, n_train=32, n_test=8, device="cuda"),
                arms=GUARDRAIL_8_ARMS,
                seeds=probe_seeds,
                fno_width=36,
                modes=12,
                steps=600,
                batch_size=16,
                out_partial=out_path,
                payload=payload,
            )

    print("Stage-0b complete!")


if __name__ == "__main__":
    main()
