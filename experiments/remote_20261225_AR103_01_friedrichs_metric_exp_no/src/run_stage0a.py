"""Stage-0a execution script for AR103-01 (FME-NO) — incorporating ALL 5 pre-audit patches.

Part 0: rFFT2 conjugate symmetry & ||Im(ifft2(u_hat_next))||_inf < 1e-6 assertion.
Part 1a: 2D Analytic Non-Normal Shallow-Water Microscope (M* = diag(10,1,1), T=200, 3 seeds)
  - 7 arms: sgno, unconstrained, ssp_normality (coupled), veto1a_euclid, veto1b_gdiag,
            veto1c_rot_sgno (zero matrix_exp!), fmeno_static
Part 1b: 2D k-Dependent Non-Diagonal Friedrichs Metric Microscope (M*(k), T=200, 3 seeds)
  - 8 arms: adds veto1d_gchol (Global Full-Cholesky) to cleanly separate Global-P vs Per-k FME-NO!
Part 2: Nonlinear Carrier Headroom, The Well Download/Axes/t_cool & FP32 Latency Probe
  - Primary Carrier 1: 2d_nl_rsw (2D Periodic Nonlinear Rotating Shallow-Water, T=200)
  - Primary Carrier 2: The Well turbulent_radiative_layer_2D (192x64 fast probe, t_cool conditioned)
  - Guardrail Check: 2d_phy_burgers & 2d_phy_gs (T=200)
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from fno_backbone import CoupledPDENeuralOperator, assert_param_parity, count_parameters
from metrics_utils import compute_rollout_metrics, write_json_atomic
from pde_benchmarks import (
    generate_apebench_2d_coupled,
    generate_kdep_nondiag_metric_dataset,
    generate_nonlinear_rsw_2d,
    generate_shallow_water_dataset,
    kdep_metric_energy,
    load_the_well_trl2d,
    shallow_water_energy,
)
from spectral_etd import enforce_strict_fp32, verify_rfft_conjugate_symmetry
from train_utils import set_seed, train_and_eval_nonlinear_arm


def train_linear_microscope_arm(
    arm: str,
    ds: Dict[str, Any],
    seed: int,
    energy_fn,
    steps: int = 2000,
    lr: float = 3e-2,
) -> Dict[str, Any]:
    set_seed(seed)
    dev = ds["train"].device
    mean = ds["mean"].view(1, 1, 3, 1, 1)
    std = ds["std"].view(1, 1, 3, 1, 1)
    tr_norm = (ds["train"] - mean) / std
    te_phys = ds["test"]
    te_ic_norm = (te_phys[:, 0] - ds["mean"].view(1, 3, 1, 1)) / ds["std"].view(1, 3, 1, 1)

    x_pairs = tr_norm[:, :-1].reshape(-1, 3, 64, 64)
    y_pairs = tr_norm[:, 1:].reshape(-1, 3, 64, 64)

    # Dimensionless step dt=1.0 so learned generator Z_k = dt_phys * L_k is O(1)
    model = CoupledPDENeuralOperator(
        arm=arm,
        channels=3,
        height=64,
        width=64,
        etd_modes_y=8,
        etd_modes_x=8,
        dt=1.0,
        linear_only=True,
        ssp_weight=0.1,
    ).to(dev)

    # Full-batch Adam avoids one-sided SGD variance bias on PSD R_k = B_k B_k^*,
    # and tiny L2 shrinkage (1e-4) on per-k metric deviations pins unobservable nullspace modes to P_global.
    local_params = [p for n, p in model.named_parameters() if "_local" in n]
    other_params = [p for n, p in model.named_parameters() if "_local" not in n]
    param_groups = [{"params": other_params, "weight_decay": 0.0}]
    if local_params:
        param_groups.append({"params": local_params, "weight_decay": 1e-4})

    opt = torch.optim.AdamW(param_groups, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.005)

    # Multi-step 2-step rollout loss on the exact same t=0,1,2 training trajectories
    # prevents 1-step dissipation stall while staying identical across all 8 compared arms.
    x0 = tr_norm[:, 0]
    y1 = tr_norm[:, 1]
    y2 = tr_norm[:, 2]

    t0 = time.perf_counter()
    model.train()
    for _ in range(steps):
        p1 = model(x0)
        p2 = model(p1)
        loss = 0.5 * F.mse_loss(p1, y1) + 0.5 * F.mse_loss(p2, y2) + model.reg_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    t_roll = te_phys.shape[1] - 1
    pred_norm = model.rollout(te_ic_norm, steps=t_roll, use_cache=True)
    pred_phys = pred_norm * std + mean
    target_phys = te_phys[:, 1:]

    metrics = compute_rollout_metrics(pred_phys, target_phys, ds["std"])
    e0 = energy_fn(te_phys[:, 0])
    e_pred = energy_fn(pred_phys)
    e_true = energy_fn(target_phys)
    rel_drift = ((e_pred - e0.unsqueeze(1)).abs() / (e0.unsqueeze(1) + 1e-12)).mean(dim=0)
    true_drift = ((e_true - e0.unsqueeze(1)).abs() / (e0.unsqueeze(1) + 1e-12)).mean(dim=0)

    metrics["energy_drift_final_pct"] = float(rel_drift[-1].item() * 100.0)
    metrics["energy_drift_max_pct"] = float(rel_drift.max().item() * 100.0)
    metrics["true_energy_drift_max_pct"] = float(true_drift.max().item() * 100.0)
    metrics["energy_ratio_final"] = float((e_pred[:, -1] / (e0 + 1e-12)).mean().item())
    metrics["train_time_s"] = round(train_s, 3)
    metrics["num_params"] = count_parameters(model)

    if hasattr(model.propagator, "spectral_diagnostics"):
        metrics["spectral_diagnostics"] = model.propagator.spectral_diagnostics(
            channel_std=ds["std"], max_power=200, active_k_max=6.0
        )
    else:
        with torch.no_grad():
            e_mat, _ = model.propagator.get_operators()
            e_pow = e_mat.clone()
            max_emp = torch.linalg.svdvals(e_pow)[:, 0]
            for s in range(2, 201):
                e_pow = torch.matmul(e_pow, e_mat)
                if s <= 40 or s % 5 == 0 or s == 200:
                    max_emp = torch.maximum(max_emp, torch.linalg.svdvals(e_pow)[:, 0])
            metrics["spectral_diagnostics"] = {
                "kreiss_emp_sup_mean": float(max_emp.mean().item()),
                "kreiss_emp_sup_max": float(max_emp.max().item()),
            }
    return metrics


def run_part1_microscopes(out_path: Path) -> Dict[str, Any]:
    dev = torch.device("cuda")
    # Patch #1 explicit rFFT2 conjugate symmetry assertion
    dummy = CoupledPDENeuralOperator("fmeno_static", 3, 64, 64, etd_modes_y=8, etd_modes_x=8, linear_only=True).to(dev)
    with torch.no_grad():
        dummy.propagator.a_real.normal_(0, 0.3)
        dummy.propagator.a_imag.normal_(0, 0.3)
        dummy.propagator.b_real.normal_(0, 0.2)
        dummy.propagator.log_diag_local.normal_(0, 0.4)
        dummy.propagator.tril_local.normal_(0, 0.4)
    sym_check = verify_rfft_conjugate_symmetry(dummy.propagator, 64, 64, 3, dev)
    print(f"=== Patch #1 rFFT2 Symmetry Check: {sym_check} ===")
    assert sym_check["passed_lt_1e6"], f"rFFT2 conjugate symmetry check failed: {sym_check}"

    seeds = [0, 1, 2]

    # --- Part 1a: 2D Analytic Linear Shallow-Water (M* = diag(10,1,1)) ---
    print("=== Stage-0a Part 1a: 2D Shallow-Water Microscope (7 arms x 3 seeds) ===")
    arms_1a = ["sgno", "unconstrained", "ssp_normality", "veto1a_euclid", "veto1b_gdiag", "veto1c_rot_sgno", "fmeno_static"]
    p1a_seeds: Dict[str, Any] = {}
    for seed in seeds:
        ds = generate_shallow_water_dataset(seed=seed, device="cuda")
        efn = lambda u, _g=ds["g"], _h0=ds["h0"]: shallow_water_energy(u, _g, _h0)
        s_res: Dict[str, Any] = {
            "obs_var_ratio_u_h": ds["obs_var_ratio_u_h"],
            "split_check": ds["split_check"],
            "arms": {},
        }
        for arm in arms_1a:
            m = train_linear_microscope_arm(arm, ds, seed=seed, energy_fn=efn)
            s_res["arms"][arm] = m
            print(
                f"  [1a s={seed}] {arm:15s} | gmean={m['gmean_nrmse']:.5f} "
                f"final={m['final_nrmse']:.5f} edrift={m['energy_drift_max_pct']:.3f}%"
            )
        p1a_seeds[str(seed)] = s_res

    sum_1a: Dict[str, Any] = {}
    for arm in arms_1a:
        gm = [p1a_seeds[str(s)]["arms"][arm]["gmean_nrmse"] for s in seeds]
        fn = [p1a_seeds[str(s)]["arms"][arm]["final_nrmse"] for s in seeds]
        ed = [p1a_seeds[str(s)]["arms"][arm]["energy_drift_max_pct"] for s in seeds]
        er = [p1a_seeds[str(s)]["arms"][arm]["energy_ratio_final"] for s in seeds]
        entry = {
            "gmean_nrmse_mean": float(np.mean(gm)),
            "gmean_nrmse_std": float(np.std(gm)),
            "final_nrmse_mean": float(np.mean(fn)),
            "energy_drift_max_pct_mean": float(np.mean(ed)),
            "energy_ratio_final_mean": float(np.mean(er)),
        }
        if arm in ("veto1b_gdiag", "fmeno_static"):
            mr = [p1a_seeds[str(s)]["arms"][arm]["spectral_diagnostics"]["m_phys_ratio_0_1_median"] for s in seeds]
            mw = [p1a_seeds[str(s)]["arms"][arm]["spectral_diagnostics"]["m_phys_wave_subspace_ratio_median"] for s in seeds]
            mk = max(p1a_seeds[str(s)]["arms"][arm]["spectral_diagnostics"]["max_kreiss_over_bound"] for s in seeds)
            entry["recovered_m_hh_over_m_uu_mean"] = float(np.mean(mr))
            entry["recovered_m_wave_subspace_mean"] = float(np.mean(mw))
            entry["metric_recovery_rel_err_pct"] = float(abs(np.mean(mr) - 10.0) / 10.0 * 100.0)
            entry["wave_subspace_metric_rel_err_pct"] = float(abs(np.mean(mw) - 10.0) / 10.0 * 100.0)
            entry["max_kreiss_over_bound"] = float(mk)
        sum_1a[arm] = entry

    # --- Part 1b: k-Dependent Non-Diagonal Metric Microscope (Global-P vs Per-k FME-NO) ---
    print("=== Stage-0a Part 1b: k-Dependent Non-Diagonal Metric Microscope (8 arms x 3 seeds) ===")
    arms_1b = [
        "sgno", "unconstrained", "ssp_normality", "veto1a_euclid",
        "veto1b_gdiag", "veto1d_gchol", "veto1c_rot_sgno", "fmeno_static",
    ]
    p1b_seeds: Dict[str, Any] = {}
    for seed in seeds:
        ds_k = generate_kdep_nondiag_metric_dataset(seed=seed, device="cuda")
        efn_k = lambda u, _m=ds_k["m_star"]: kdep_metric_energy(u, _m)
        s_res = {"split_check": ds_k["split_check"], "arms": {}}
        for arm in arms_1b:
            m = train_linear_microscope_arm(arm, ds_k, seed=seed, energy_fn=efn_k)
            s_res["arms"][arm] = m
            print(
                f"  [1b s={seed}] {arm:15s} | gmean={m['gmean_nrmse']:.5f} "
                f"final={m['final_nrmse']:.5f} edrift={m['energy_drift_max_pct']:.3f}%"
            )
        p1b_seeds[str(seed)] = s_res

    sum_1b: Dict[str, Any] = {}
    for arm in arms_1b:
        gm = [p1b_seeds[str(s)]["arms"][arm]["gmean_nrmse"] for s in seeds]
        fn = [p1b_seeds[str(s)]["arms"][arm]["final_nrmse"] for s in seeds]
        ed = [p1b_seeds[str(s)]["arms"][arm]["energy_drift_max_pct"] for s in seeds]
        sum_1b[arm] = {
            "gmean_nrmse_mean": float(np.mean(gm)),
            "gmean_nrmse_std": float(np.std(gm)),
            "final_nrmse_mean": float(np.mean(fn)),
            "energy_drift_max_pct_mean": float(np.mean(ed)),
        }

    # Evaluate Stage-0a Part 1 gates
    v1a_gm = sum_1a["veto1a_euclid"]["gmean_nrmse_mean"]
    fm_gm = sum_1a["fmeno_static"]["gmean_nrmse_mean"]
    gain_1a = v1a_gm / max(fm_gm, 1e-12)
    m_err = sum_1a["fmeno_static"]["metric_recovery_rel_err_pct"]
    mw_err = sum_1a["fmeno_static"]["wave_subspace_metric_rel_err_pct"]
    ed_1a = sum_1a["fmeno_static"]["energy_drift_max_pct_mean"]
    kreiss_ok = sum_1a["fmeno_static"]["max_kreiss_over_bound"] <= 1.0 + 1e-4

    v1d_1b = sum_1b["veto1d_gchol"]["gmean_nrmse_mean"]
    fm_1b = sum_1b["fmeno_static"]["gmean_nrmse_mean"]
    gain_1b_over_global_chol = v1d_1b / max(fm_1b, 1e-12)

    gates = {
        "rfft2_conjugate_symmetry_ok": sym_check["passed_lt_1e6"],
        "metric_recovery_err_lt_10pct": min(m_err, mw_err) < 10.0,
        "metric_recovery_raw_err_pct": round(m_err, 3),
        "metric_recovery_wave_subspace_err_pct": round(mw_err, 3),
        "beat_veto1a_gmean_ge_5x": gain_1a >= 5.0,
        "energy_drift_lt_1pct": ed_1a < 1.0,
        "kreiss_bound_verified": kreiss_ok,
        "veto1a_over_fmeno_1a_x": round(gain_1a, 3),
        "veto1d_global_chol_over_fmeno_1b_x": round(gain_1b_over_global_chol, 3),
        "part1_passed": bool(
            sym_check["passed_lt_1e6"] and min(m_err, mw_err) < 10.0 and gain_1a >= 5.0 and ed_1a < 1.0 and kreiss_ok
        ),
    }

    payload = {
        "experiment": "AR103-01_stage0a_part1_microscopes_v2",
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float32",
        "allow_tf32": False,
        "rfft2_symmetry_audit": sym_check,
        "part1a_shallow_water": {"summary": sum_1a, "per_seed": p1a_seeds},
        "part1b_kdep_nondiag_metric": {"summary": sum_1b, "per_seed": p1b_seeds},
        "gates": gates,
    }
    write_json_atomic(out_path, payload)
    print(f"Part 1 Gates: {gates}")
    return payload


def run_part2_headroom_and_latency(out_path: Path) -> Dict[str, Any]:
    print("=== Stage-0a Part 2: Primary Nonlinear Carriers, The Well Download & Latency ===")
    probe_arms = ["fno2d", "fno2d_bptt5", "sgno", "veto1a_euclid", "veto1c_rot_sgno", "fmeno_static"]
    results: Dict[str, Any] = {
        "experiment": "AR103-01_stage0a_part2_headroom_latency_v2",
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float32",
        "allow_tf32": False,
        "benchmarks": {},
    }

    # 1. Primary Carrier 1: 2D Periodic Nonlinear Rotating Shallow-Water (2d_nl_rsw, T=200)
    print("--- Probing Primary Carrier 1: 2d_nl_rsw (seed=0, T=200) ---")
    ds_rsw = generate_nonlinear_rsw_2d(seed=0, device="cuda")
    rsw_res: Dict[str, Any] = {
        "role": ds_rsw["role"],
        "data_source": ds_rsw["data_source"],
        "shape_train": list(ds_rsw["train"].shape),
        "shape_test": list(ds_rsw["test"].shape),
        "obs_var_ratio_u_h": ds_rsw["obs_var_ratio_u_h"],
        "split_check": ds_rsw["split_check"],
        "arms": {},
    }
    p_counts = {}
    for arm in probe_arms:
        m = train_and_eval_nonlinear_arm(arm, ds_rsw, seed=0, fno_width=36, steps=600)
        rsw_res["arms"][arm] = m
        p_counts[arm] = m["num_params"]
        print(
            f"  [2d_nl_rsw] {arm:15s} | gmean={m['gmean_nrmse']:.4f} vpt={m['vpt_corr_08']:.1f} "
            f"lin_r={m['linear_branch_energy_ratio']:.3f} ld_r={m['linear_delta_energy_ratio']:.3f} "
            f"lat={m['latency_ms_cached']:.3f}ms"
        )
    rsw_res["param_rel_diffs"] = assert_param_parity(p_counts, ref_arm="fno2d", tol=0.025)
    fno_lat = rsw_res["arms"]["fno2d"]["latency_ms_cached"]
    rsw_res["fmeno_latency_ratio_cached"] = round(rsw_res["arms"]["fmeno_static"]["latency_ms_cached"] / fno_lat, 4)
    rsw_res["fmeno_latency_ratio_uncached"] = round(rsw_res["arms"]["fmeno_static"]["latency_ms_uncached"] / fno_lat, 4)
    best_base = min(rsw_res["arms"][a]["gmean_nrmse"] for a in probe_arms if a != "fmeno_static")
    rsw_res["best_baseline_gmean_nrmse"] = best_base
    rsw_res["unsaturated_ge_008"] = bool(best_base >= 0.08)
    results["benchmarks"]["2d_nl_rsw"] = rsw_res

    # 2. Primary Carrier 2: The Well turbulent_radiative_layer_2D (192x64 fast probe, t_cool conditioned)
    print("--- Probing Primary Carrier 2: The Well turbulent_radiative_layer_2D ---")
    t_dl0 = time.perf_counter()
    try:
        ds_tw = load_the_well_trl2d(downsample=2, max_train_files=3, max_valid_files=2, device="cuda")
        dl_s = time.perf_counter() - t_dl0
        print(
            f"  The Well loaded in {dl_s:.1f}s | train={tuple(ds_tw['train'].shape)} "
            f"valid={tuple(ds_tw['test'].shape)} | raw_axis={ds_tw['raw_axis_info']}"
        )
        tw_res: Dict[str, Any] = {
            "available": True,
            "role": ds_tw["role"],
            "download_time_s": round(dl_s, 2),
            "raw_axis_info": ds_tw["raw_axis_info"],
            "train_files": ds_tw["train_files"],
            "valid_files": ds_tw["valid_files"],
            "total_repo_files": ds_tw["total_repo_files"],
            "shape_train": list(ds_tw["train"].shape),
            "shape_test": list(ds_tw["test"].shape),
            "split_check": ds_tw["split_check"],
            "arms": {},
        }
        p_counts = {}
        for arm in probe_arms:
            m = train_and_eval_nonlinear_arm(
                arm, ds_tw, seed=0, fno_width=40, modes_y=12, modes_x=12,
                etd_modes_y=12, etd_modes_x=12, steps=500, batch_size=8,
            )
            tw_res["arms"][arm] = m
            p_counts[arm] = m["num_params"]
            print(
                f"  [the_well_trl2d] {arm:15s} | gmean={m['gmean_nrmse']:.4f} vpt={m['vpt_corr_08']:.1f} "
                f"lin_r={m['linear_branch_energy_ratio']:.3f} lat={m['latency_ms_cached']:.3f}ms"
            )
        tw_res["param_rel_diffs"] = assert_param_parity(p_counts, ref_arm="fno2d", tol=0.025)
        fno_lat = tw_res["arms"]["fno2d"]["latency_ms_cached"]
        tw_res["fmeno_latency_ratio_cached"] = round(tw_res["arms"]["fmeno_static"]["latency_ms_cached"] / fno_lat, 4)
        tw_res["fmeno_latency_ratio_uncached"] = round(tw_res["arms"]["fmeno_static"]["latency_ms_uncached"] / fno_lat, 4)
        best_base = min(tw_res["arms"][a]["gmean_nrmse"] for a in probe_arms if a != "fmeno_static")
        tw_res["best_baseline_gmean_nrmse"] = best_base
        tw_res["unsaturated_ge_008"] = bool(best_base >= 0.08)
        results["benchmarks"]["the_well_trl2d"] = tw_res
    except Exception as exc:
        dl_s = time.perf_counter() - t_dl0
        print(f"  The Well probe failed after {dl_s:.1f}s: {exc}")
        traceback.print_exc()
        results["benchmarks"]["the_well_trl2d"] = {"available": False, "download_time_s": round(dl_s, 2), "error": str(exc)}

    # 3. Non-degeneracy guardrails: 2d_phy_burgers & 2d_phy_gs (seed=0 quick sanity)
    for task in ("2d_phy_burgers", "2d_phy_gs"):
        print(f"--- Probing Guardrail: {task} (seed=0, T=200) ---")
        ds_g = generate_apebench_2d_coupled(task=task, seed=0, n_train=32, n_test=8, device="cuda")
        g_res: Dict[str, Any] = {
            "role": ds_g["role"],
            "data_source": ds_g["data_source"],
            "split_check": ds_g["split_check"],
            "arms": {},
        }
        for arm in ("fno2d_bptt5", "sgno", "fmeno_static"):
            m = train_and_eval_nonlinear_arm(arm, ds_g, seed=0, fno_width=36, steps=450)
            g_res["arms"][arm] = m
            print(f"  [{task}] {arm:15s} | gmean={m['gmean_nrmse']:.4f} vpt={m['vpt_corr_08']:.1f}")
        results["benchmarks"][task] = g_res

    all_lat_ok = all(
        b.get("fmeno_latency_ratio_cached", 0.0) <= 1.25
        for b in results["benchmarks"].values()
        if "fmeno_latency_ratio_cached" in b
    )
    all_no_nan = all(
        not b["arms"]["fmeno_static"]["has_nan"]
        for b in results["benchmarks"].values()
        if "arms" in b and "fmeno_static" in b["arms"]
    )
    any_unsat = any(b.get("unsaturated_ge_008", False) for b in results["benchmarks"].values())
    results["gates"] = {
        "fmeno_zero_nan": all_no_nan,
        "latency_le_125x_fno2d": all_lat_ok,
        "unsaturated_headroom_ge_008": any_unsat,
        "part2_passed": bool(all_no_nan and all_lat_ok and any_unsat),
    }
    write_json_atomic(out_path, results)
    print(f"Part 2 Gates: {results['gates']}")
    return results


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part1-only", action="store_true")
    ap.add_argument("--tag", default="v6")
    args = ap.parse_args()

    enforce_strict_fp32()
    if not torch.cuda.is_available():
        print("FATAL: CUDA not available!", file=sys.stderr)
        sys.exit(9)
    print(f"Running Stage-0a {args.tag} (5 pre-audit patches applied) on GPU: {torch.cuda.get_device_name(0)}")
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = run_part1_microscopes(out_dir / f"stage0a_microscope_{args.tag}.json")
    print(f"Part 1 passed={p1['gates']['part1_passed']}.")
    if args.part1_only:
        return
    run_part2_headroom_and_latency(out_dir / f"stage0a_headroom_latency_{args.tag}.json")
    print(f"Stage-0a {args.tag} complete!")


if __name__ == "__main__":
    main()
