"""Stage-0a Part 2: Full 11-Arm Equal-Wall-Clock High-Dim Benchmark (AR103-05).

Benchmarks (all with closed-form 2-layer RealNVP nonlinear coupling, P0-3):
  1. d=20 Warped-NROU (target kappa=1e4, complex conjugate pairs, unknown-pi nu_hot)
  2. d=20 NR-DoubleWell-Bath (eta=2.5 curl, beta=1.5, unknown-pi nu_hot)
  3. d=10 Pe-AdvDiff (Pe=30, periodic RealNVP on T^10, H=4 multi-harmonic embedding)

All 11 Arms (strictly identical MLP backbone, strict JAX FP32, equal GPU wall-clock):
  1.  Schur-Res (Ours: Multi-Shift Complex Resolvent Bank + FP64 Thin-SVD + dtrsen
      Compression & Locking + Full-Bias Analytical Head Warm-Start)
  2.  Steelman_No_OrdSchur (Single real shift + SVD/QR + single final Schur)
  3.  Steelman_RFF_GenEDMD (Non-neural Random Fourier Features Generator-EDMD)
  4.  Veto-1A: Penalty-Schur (best of alpha in {0.01, 0.1, 1.0}, all 3 logged!)
  5.  Veto-1B: EndToEnd-NoStopGrad
  6.  Veto-1C: STNet-Sequential (NeurIPS 2025, 2510.23986)
  7.  Veto-1D: IPMNN / SIPMNN (2209.11134 / 2610.04695)
  8.  Veto-1E-Forward: Adjoint-Free Multi-Eigenpair PINN (2508.20339 fair variant)
  9.  VEGIS / SpIN / NeuralEF (Self-Adjoint Dirichlet Variational Solver)
  10. Static Neural Galerkin (Dai et al. 2410.13358)
  11. DPNets / MC-Burst Subspace-ISOKANN (ICLR 2024 2307.09912 / 2604.05778)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
jax.config.update("jax_default_matmul_precision", "highest")

import numpy as np

from baselines_part2 import (
    run_mc_burst_subspace_isokann,
    run_static_neural_galerkin,
    run_veto1c_stnet_sequential,
    run_veto1d_ipmnn_sipmnn,
)
from pde_benchmarks import (
    make_nr_doublewell_bath,
    make_pe_advdiff,
    make_warped_nrou,
    solve_2d_nr_doublewell_reference,
    solve_2d_pe_advdiff_reference,
)
from schur_res_core import (
    run_no_ordschur,
    run_rff_generator_edmd,
    run_schur_res,
    run_vegis_spin,
    run_veto1a_penalty_schur,
    run_veto1b_end2end_nostopgrad,
    run_veto1e_forward_pinn,
)


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_suite(
    suite_name: str,
    bench,
    k_target: int,
    p_guard: int,
    shifts: list,
    n_outer: int,
    n_inner: int,
    hidden_dims: tuple = (128, 128, 128),
    batch_size: int = 512,
    n_orth: int = 16384,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    no_ordschur_s: float = 2.0,
) -> dict:
    print(f"\n============================================================", flush=True)
    print(f"=== SUITE: {suite_name} ({bench.name}, d={bench.dim}, K={k_target}) ===", flush=True)
    print(f"============================================================", flush=True)

    x_test = bench.sample_nu(jax.random.PRNGKey(80000 + seed), 32768)
    arms = {}

    # 1. Schur-Res (Ours) — establishes the exact GPU wall-clock budget for all arms!
    res_sr = run_schur_res(
        bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
        shifts=shifts, n_outer=n_outer, n_inner=n_inner, batch_size=batch_size,
        n_orth=n_orth, lr=lr, use_head_warm_start=True, n_harmonics=n_harmonics,
        seed=seed, x_test=x_test,
    )
    wall_budget = res_sr["timing"]["total_wall_s"]
    arms["Schur-Res"] = res_sr
    _log_arm("Schur-Res (Ours)", res_sr)

    # 2. Steelman: No-OrdSchur (single real shift, plain SVD, 1 final Schur)
    res_nos = run_no_ordschur(
        bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
        shift_s=no_ordschur_s, n_outer=80, n_inner=n_inner, batch_size=batch_size,
        n_orth=n_orth, lr=lr, n_harmonics=n_harmonics, seed=seed,
        max_wall_s=wall_budget, x_test=x_test,
    )
    arms["Steelman_No_OrdSchur"] = res_nos
    _log_arm("Steelman No-OrdSchur", res_nos)

    # 3. Steelman: RFF-Generator-EDMD (classical non-neural kernel baseline)
    res_rff = run_rff_generator_edmd(
        bench=bench, k_target=k_target, n_rff=512, n_train=n_orth, seed=seed, x_test=x_test
    )
    arms["Steelman_RFF_GenEDMD"] = res_rff
    _log_arm("Steelman RFF-GenEDMD", res_rff)

    # 4. Veto-1A: Penalty-Schur (sweep alpha in {0.01, 0.1, 1.0}, all 3 recorded!)
    for alpha_r in [0.01, 0.1, 1.0]:
        res_v1a = run_veto1a_penalty_schur(
            bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
            alpha_rayleigh=alpha_r, n_steps=200000, batch_size=batch_size, lr=lr,
            n_harmonics=n_harmonics, seed=seed, max_wall_s=wall_budget, x_test=x_test,
        )
        arms[res_v1a["arm"]] = res_v1a
        _log_arm(f"Veto-1A (a={alpha_r})", res_v1a)

    # 5. Veto-1B: EndToEnd-NoStopGrad
    res_v1b = run_veto1b_end2end_nostopgrad(
        bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
        shift_s=no_ordschur_s, n_steps=200000, batch_size=batch_size, lr=lr,
        n_harmonics=n_harmonics, seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    arms["Veto-1B_EndToEnd_NoStopGrad"] = res_v1b
    _log_arm("Veto-1B NoStopGrad", res_v1b)

    # 6. Veto-1C: STNet-Sequential (high caps so it consumes full equal wall_budget)
    res_v1c = run_veto1c_stnet_sequential(
        bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
        shift_s=no_ordschur_s, n_outer_per_mode=20, n_inner_per_mode=400,
        batch_size=batch_size, n_orth=8192, lr=lr, n_harmonics=n_harmonics,
        seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    arms["Veto-1C_STNet_Sequential"] = res_v1c
    _log_arm("Veto-1C STNet-Seq", res_v1c)

    # 7. Veto-1D: IPMNN / SIPMNN (high caps so it consumes full equal wall_budget)
    res_v1d = run_veto1d_ipmnn_sipmnn(
        bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
        n_outer_per_shift=20, n_inner_per_shift=400, batch_size=batch_size,
        n_orth=8192, lr=lr, n_harmonics=n_harmonics, seed=seed,
        max_wall_s=wall_budget, x_test=x_test,
    )
    arms["Veto-1D_IPMNN_SIPMNN"] = res_v1d
    _log_arm("Veto-1D IPMNN/SIPMNN", res_v1d)

    # 8. Veto-1E-Forward: Adjoint-Free Multi-Eigenpair PINN
    res_v1e = run_veto1e_forward_pinn(
        bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
        n_steps=200000, batch_size=batch_size, lr=lr, n_harmonics=n_harmonics,
        seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    arms["Veto-1E_Forward_MultiEigPINN"] = res_v1e
    _log_arm("Veto-1E ForwardPINN", res_v1e)

    # 9. VEGIS / SpIN / NeuralEF
    res_vg = run_vegis_spin(
        bench=bench, k_target=k_target, p_guard=p_guard, hidden_dims=hidden_dims,
        n_steps=200000, batch_size=batch_size, lr=lr, n_harmonics=n_harmonics,
        seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    arms["VEGIS_SpIN"] = res_vg
    _log_arm("VEGIS/SpIN", res_vg)

    # 10. Static Neural Galerkin (high cap so it consumes full equal wall_budget)
    res_sng = run_static_neural_galerkin(
        bench=bench, k_target=k_target, basis_dim=48, hidden_dims=hidden_dims,
        n_train_basis=n_orth, n_pretrain_steps=200000, batch_size=batch_size, lr=lr,
        n_harmonics=n_harmonics, seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    arms["Static_Neural_Galerkin"] = res_sng
    _log_arm("Static NeuralGalerkin", res_sng)

    # 11. DPNets / MC-Burst Subspace-ISOKANN (high cap so it consumes full equal wall_budget)
    res_dp = run_mc_burst_subspace_isokann(
        bench=bench, sde_burst_fn=bench.sde_burst_fn, k_target=k_target, p_guard=p_guard,
        hidden_dims=hidden_dims, tau=0.25, n_substeps=10, n_burst=16,
        n_outer=80, n_inner=400, batch_size=batch_size, n_orth=n_orth, lr=lr,
        n_harmonics=n_harmonics, seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    arms["DPNets_MCBurst_SubspaceISOKANN"] = res_dp
    _log_arm("DPNets/Sub-ISOKANN", res_dp)

    # Summary ratios vs strongest competing baseline
    sr_err = arms["Schur-Res"]["eval_heldout"]["mean_rel_err"]
    sr_eta = arms["Schur-Res"]["eval_heldout"]["eta_inv_k"]
    comp_errs = {
        k: v["eval_heldout"]["mean_rel_err"]
        for k, v in arms.items()
        if k != "Schur-Res" and v["eval_heldout"].get("finite", False)
    }
    comp_etas = {
        k: v["eval_heldout"]["eta_inv_k"]
        for k, v in arms.items()
        if k != "Schur-Res" and v["eval_heldout"].get("finite", False)
    }
    best_comp_err_arm = min(comp_errs, key=comp_errs.get)
    best_comp_eta_arm = min(comp_etas, key=comp_etas.get)
    err_ratio = comp_errs[best_comp_err_arm] / max(sr_err, 1e-12)
    eta_ratio = comp_etas[best_comp_eta_arm] / max(sr_eta, 1e-12)

    print(f"\n>>> SUITE SUMMARY [{suite_name}]:", flush=True)
    print(f"    Schur-Res err={100*sr_err:.3f}% vs Best Comp ({best_comp_err_arm})={100*comp_errs[best_comp_err_arm]:.3f}% -> {err_ratio:.2f}x", flush=True)
    print(f"    Schur-Res eta={sr_eta:.4e} vs Best Comp ({best_comp_eta_arm})={comp_etas[best_comp_eta_arm]:.4e} -> {eta_ratio:.2f}x", flush=True)

    bmeta = {k: v for k, v in (bench.meta or {}).items() if isinstance(v, (int, float, str, list, bool))}
    return {
        "suite": suite_name,
        "bench_name": bench.name,
        "dim": bench.dim,
        "k_target": k_target,
        "wall_budget_s": wall_budget,
        "bench_meta": bmeta,
        "arms": arms,
        "summary": {
            "schur_res_mean_rel_err": sr_err,
            "schur_res_eta_inv_k": sr_eta,
            "schur_res_grassmann_max_rad": arms["Schur-Res"]["eval_heldout"].get("grassmann_max_angle_rad"),
            "strongest_comp_err_arm": best_comp_err_arm,
            "strongest_comp_err": comp_errs[best_comp_err_arm],
            "err_reduction_ratio_vs_strongest": float(err_ratio),
            "strongest_comp_eta_arm": best_comp_eta_arm,
            "strongest_comp_eta": comp_etas[best_comp_eta_arm],
            "eta_reduction_ratio_vs_strongest": float(eta_ratio),
        },
    }


def _log_arm(label: str, res: dict) -> None:
    ev = res["eval_heldout"]
    if not ev.get("finite", False):
        print(f"  {label:<24}: NON-FINITE | wall={res['timing']['total_wall_s']:.1f}s", flush=True)
        return
    g_str = (
        f", grass={ev['grassmann_max_angle_rad']:.4f}rad"
        if "grassmann_max_angle_rad" in ev
        else ""
    )
    print(
        f"  {label:<24}: rel_err={100*ev['mean_rel_err']:6.3f}% (max={100*ev['max_rel_err']:6.3f}%), "
        f"eta_inv={ev['eta_inv_k']:.3e}{g_str}, wall={res['timing']['total_wall_s']:.1f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suites", type=str, default="warped_nrou_d20,nr_dw_d20,pe_advdiff_d10")
    args = ap.parse_args()

    t_all = time.perf_counter()
    selected = [s.strip() for s in args.suites.split(",") if s.strip()]
    report = {
        "experiment": "AR103-05_Stage0a_Part2_Full11Arms_EqualWallClock",
        "seed": args.seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "devices": [str(d) for d in jax.devices()],
        "matmul_precision": str(jax.config.jax_default_matmul_precision),
        "suites": {},
    }

    if "warped_nrou_d20" in selected:
        # Calibrated per Review #42 P0-2: target_kappa=1e3 gives kap_Euc=1000, kap_L2pi=461.2, cond_Cinf=2613.5
        b1 = make_warped_nrou(dim=20, target_kappa=1e3, warp_scale=0.45, sigma_nu_factor=1.15, seed=42)
        report["suites"]["warped_nrou_d20"] = run_suite(
            "warped_nrou_d20", b1, k_target=6, p_guard=4,
            shifts=[(2.0, 0.0)], n_outer=24, n_inner=600,
            hidden_dims=(256, 256, 256), batch_size=512, n_orth=16384,
            lr=1.5e-3, seed=args.seed, no_ordschur_s=2.0,
        )
        atomic_write_json(Path(args.out), report)

    if "nr_dw_d20" in selected:
        ref_dw = solve_2d_nr_doublewell_reference(eta=2.5, beta=1.5, nx=104, ny=84, n_eigs=12)
        b2 = make_nr_doublewell_bath(dim=20, eta=2.5, beta=1.5, warp_scale=0.35, nu_mode="hot", seed=42, ref_eigs_2d=ref_dw)
        report["suites"]["nr_dw_d20"] = run_suite(
            "nr_dw_d20", b2, k_target=5, p_guard=5,
            shifts=[(2.0, 0.0)], n_outer=24, n_inner=600,
            hidden_dims=(256, 256, 256), batch_size=512, n_orth=16384,
            lr=1.5e-3, seed=args.seed, no_ordschur_s=2.0,
        )
        atomic_write_json(Path(args.out), report)

    if "pe_advdiff_d10" in selected:
        ref_pe = solve_2d_pe_advdiff_reference(pe=30.0, shear=0.5, n_modes=12, n_eigs=12)
        b3 = make_pe_advdiff(dim=10, pe=30.0, shear=0.5, warp_scale=0.35, seed=42, ref_eigs_2d=ref_pe)
        report["suites"]["pe_advdiff_d10"] = run_suite(
            "pe_advdiff_d10", b3, k_target=6, p_guard=4,
            shifts=[(2.0, 0.0)], n_outer=24, n_inner=600,
            hidden_dims=(256, 256, 256), batch_size=512, n_orth=16384,
            lr=1.5e-3, n_harmonics=4, seed=args.seed, no_ordschur_s=2.0,
        )
        atomic_write_json(Path(args.out), report)

    report["total_wall_s"] = float(time.perf_counter() - t_all)
    atomic_write_json(Path(args.out), report)
    print(f"\n=== ALL STAGE-0A PART 2 SUITES COMPLETE in {report['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
