"""AR107-09 Stage-0a Full Showdown & Frontier Scaling (Post-Review #54 P0-1..P1-5):
  - Part 1: Updated Kernel Roofline (fixed non-spilling Forward + 4-warp Balanced BQP Gather @ n=200, 300)
  - Part 2: Same-Kernel Veto-1a Steelman Isolation + Veto-1b Dense eigh CDCS-sos ADMM + Veto-1c Baselines
            across ALL 3 Benchmark Families at n = 60, 120 on the SAME physical A100-80GB FP64!
  - Part 3: Frontier Scaling to n = 200, 250, 300 (N <= 45,451, m <= 348.9M) on a SINGLE 80GB A100 FP64!

Strictly native FP64 (torch.float64, allow_tf32=False). probe_seed = 42.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    BQPOperator,
    HomSphereOperator,
    TriSOSDualSolver,
    unfolding_spectral_bound,
)
from phase0_verify_and_roofline import cuda_time_ms
from stage0a_baselines import (
    make_fam1_instance,
    make_fam2_ml_quartic_sphere,
    make_fam3_hard_maxcut_bqp,
    run_veto1a_explicit_y_unweighted,
    run_veto1a_no_zperp,
    solve_dense_eigh_cdcs_admm,
    solve_gw_lasserre1,
)


def run_part1_updated_roofline(device: torch.device) -> dict:
    print("\n=== PART 1: Updated Non-Spilling Forward + 4-Warp Balanced Gather Roofline (n=150, 200, 300) ===")
    out = {"sphere": {}, "bqp": {}}
    for n in [150, 200, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op = HomSphereOperator(n, homogeneous=False, adjoint_mode="gather", device=device)
        y = torch.randn((op.m,), dtype=torch.float64, device=device)
        u = torch.empty((op.m,), dtype=torch.float64, device=device)
        rec = {"n": n, "N": op.N, "m": op.m}
        for r in [4, 8]:
            R = torch.randn((r, op.N), dtype=torch.float64, device=device)
            G = torch.empty_like(R)
            tf = cuda_time_ms(lambda: op.M_star(R, out=u), warmup=3, reps=10)
            tg = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="gather"), warmup=3, reps=10)
            rec[f"r={r}"] = {"fwd_ms": tf, "adj_gather_ms": tg, "pair_ms": tf + tg}
            del R, G
        rec["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        out["sphere"][f"n={n}"] = rec
        print(
            f"  [Sphere n={n:3d} m={op.m/1e6:6.2f}M] r=4: fwd={rec['r=4']['fwd_ms']:5.2f}ms ga={rec['r=4']['adj_gather_ms']:5.2f}ms "
            f"(pair={rec['r=4']['pair_ms']:5.2f}ms) | r=8: fwd={rec['r=8']['fwd_ms']:5.2f}ms ga={rec['r=8']['adj_gather_ms']:5.2f}ms "
            f"(pair={rec['r=8']['pair_ms']:5.2f}ms) | peak={rec['peak_vram_gb']:.2f}GB"
        )
        del op, y, u
        torch.cuda.empty_cache()

    for n in [120, 200, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_b = BQPOperator(n, scaled=True, norm_coords=True, adjoint_mode="gather", device=device)
        y = torch.randn((op_b.m,), dtype=torch.float64, device=device)
        u = torch.empty((op_b.m,), dtype=torch.float64, device=device)
        rec = {"n": n, "N": op_b.N, "m": op_b.m}
        for r in [4, 8]:
            R = torch.randn((r, op_b.N), dtype=torch.float64, device=device)
            G = torch.empty_like(R)
            tf = cuda_time_ms(lambda: op_b.M_star(R, out=u), warmup=3, reps=8)
            tg = cuda_time_ms(lambda: op_b.M_adj(y, R, out=G, mode="gather"), warmup=3, reps=8)
            rec[f"r={r}"] = {"fwd_ms": tf, "adj_gather_ms": tg, "pair_ms": tf + tg}
            del R, G
        rec["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        out["bqp"][f"n={n}"] = rec
        print(
            f"  [BQP    n={n:3d} m={op_b.m/1e6:6.2f}M] r=4: fwd={rec['r=4']['fwd_ms']:5.2f}ms ga={rec['r=4']['adj_gather_ms']:5.2f}ms "
            f"(pair={rec['r=4']['pair_ms']:5.2f}ms) | r=8: pair={rec['r=8']['pair_ms']:5.2f}ms | peak={rec['peak_vram_gb']:.2f}GB"
        )
        del op_b, y, u
        torch.cuda.empty_cache()
    return out


def run_part2_veto1_head_to_head(device: torch.device) -> dict:
    print("\n=== PART 2: Same-Kernel Veto-1a & Veto-1b/1c Head-to-Head (n = 60, 120) ===")
    out = {"fam1_4tensor": {}, "fam2_ml_quartic": {}, "fam3_bqp_maxcut": {}}

    # -------------------------------------------------------------------------
    # FAMILY 1: Symmetric 4-Tensors (MultiSpike, NieWang-Trig, Spiked-SNR1) at n=60, 120
    # -------------------------------------------------------------------------
    for n in [60, 120]:
        torch.cuda.empty_cache()
        op_h = HomSphereOperator(n, homogeneous=True, adjoint_mode="gather", device=device)
        for kind in ["multi_spike", "nie_wang_trig", "spiked_snr1"]:
            p, ub = make_fam1_instance(op_h, kind=kind, seed=42 + n)
            uf = unfolding_spectral_bound(op_h, p)

            # 1. TriSOS-Dual (Ours)
            torch.cuda.reset_peak_memory_stats(device)
            res_ours = TriSOSDualSolver(op_h, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42).solve(
                p, max_outer=28, max_inner=80, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=90.0, verbose=False
            )
            peak_ours = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb_ours = res_ours["cert"]["best_sound_lb"]
            gap_ours = abs(res_ours["primal_moment_obj"] - lb_ours) / max(1.0, abs(res_ours["primal_moment_obj"]))
            uf_closed = (lb_ours - uf["gamma_unfolding"]) / max(1e-9, ub - uf["gamma_unfolding"]) * 100.0

            # 2. Veto-1a-NoZperp (Pure Penalty without Implicit Kernel Multiplier)
            res_noz = run_veto1a_no_zperp(op_h, p, max_outer=25, max_inner=60, time_budget_s=60.0)

            # 3. Veto-1a-NoEscape (Fixed-Rank r_X=2 without Frank-Wolfe escape)
            res_noesc = TriSOSDualSolver(op_h, precond_mode="W_inv", rank_init=2, rank_max=2, rank_adaptive=False, seed=42).solve(
                p, max_outer=25, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=60.0, verbose=False
            )

            # 4. Veto-1a-ExplicitY-Unweighted (only on multi_spike to keep runtime crisp)
            res_expy = None
            if kind == "multi_spike":
                res_expy = run_veto1a_explicit_y_unweighted(op_h, p, max_outer=25, max_inner=60, time_budget_s=60.0)

            # 5. Veto-1b Dense eigh CDCS-sos ADMM (on multi_spike at n=60, 120)
            res_eigh = None
            if kind == "multi_spike":
                res_eigh = solve_dense_eigh_cdcs_admm(op_h, p, max_iters=60 if n == 60 else 15, rho=2.0, time_budget_s=60.0)

            rec = {
                "n": n, "N": op_h.N, "m": op_h.m, "kind": kind,
                "primal_sshopm_ub": ub,
                "unfolding_lb": uf["gamma_unfolding"],
                "unfolding_time_s": uf["time_s"],
                "unfolding_gap_pct": abs(uf["gamma_unfolding"] - ub) / max(1e-9, abs(ub)) * 100.0,
                "trisos_dual": {
                    "moment_obj": res_ours["primal_moment_obj"],
                    "cert_lb": lb_ours,
                    "duality_gap": gap_ours,
                    "unfold_gap_closed_pct": uf_closed,
                    "perp_norm": res_ours["history"][-1]["perp_norm"],
                    "kernel_res_fro": res_ours["cert"]["kernel_residual_fro"],
                    "delta_fp64": res_ours["cert"]["delta_fp64"],
                    "final_rank_X": res_ours["final_rank_X"],
                    "escapes": res_ours["total_escapes"],
                    "time_s": res_ours["total_time_s"],
                    "peak_vram_gb": peak_ours,
                    "sound": bool(lb_ours <= ub + 1e-9),
                },
                "veto1a_no_zperp": res_noz,
                "veto1a_no_escape_r2": {
                    "moment_obj": res_noesc["primal_moment_obj"],
                    "cert_lb": res_noesc["cert"]["best_sound_lb"],
                    "perp_norm": res_noesc["history"][-1]["perp_norm"],
                    "time_s": res_noesc["total_time_s"],
                },
                "veto1a_explicit_y_unweighted": res_expy,
                "veto1b_dense_eigh_cdcs": res_eigh,
            }
            out["fam1_4tensor"][f"{kind}_n{n}"] = rec
            eigh_str = f" | DenseEigh={res_eigh['time_s']:.1f}s ({res_eigh['ms_per_iter']:.0f}ms/it, {res_eigh['peak_vram_gb']:.2f}GB)" if res_eigh else ""
            expy_str = f" | ExplY_Unw lb={res_expy['cert_lb']:+.4f}" if res_expy else ""
            print(
                f"  [Fam1 {kind:13s} n={n:3d}] UB={ub:+.5f} | Unf={uf['gamma_unfolding']:+.5f} ({rec['unfolding_gap_pct']:4.1f}%) | "
                f"Ours lb={lb_ours:+.5f} (gap={gap_ours:.1e}, closed={uf_closed:5.1f}%, rX={res_ours['final_rank_X']}, t={res_ours['total_time_s']:.2f}s) | "
                f"NoZperp lb={res_noz['cert_lb']:+.5f} (t={res_noz['time_s']:.2f}s) | NoEsc lb={res_noesc['cert']['best_sound_lb']:+.5f} (t={res_noesc['total_time_s']:.2f}s){expy_str}{eigh_str}"
            )
        del op_h
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # FAMILY 2: Dense Inhomogeneous ML Quartics on S^{n-1} (QuadNet-2L & CubicNet-Lip) at n=60, 120
    # -------------------------------------------------------------------------
    for n in [60, 120]:
        torch.cuda.empty_cache()
        op_s = HomSphereOperator(n, homogeneous=False, adjoint_mode="gather", device=device)
        for kind in ["quadnet_2l", "cubicnet_lip"]:
            p, ub = make_fam2_ml_quartic_sphere(op_s, kind=kind, seed=142 + n)
            uf = unfolding_spectral_bound(op_s, p)

            # 1. TriSOS-Dual (Ours: W^-1 + H_sph^-1 4-step PCG + Z_perp)
            torch.cuda.reset_peak_memory_stats(device)
            res_ours = TriSOSDualSolver(op_s, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42).solve(
                p, max_outer=28, max_inner=80, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=90.0, verbose=False
            )
            peak_ours = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb_ours = res_ours["cert"]["best_sound_lb"]
            gap_ours = abs(res_ours["primal_moment_obj"] - lb_ours) / max(1.0, abs(res_ours["primal_moment_obj"]))

            # 2. Veto-1a-UnweightedSph (NO H_sph^-1 PCG, unweighted ||S_sph y||_2^2!)
            res_unwsph = TriSOSDualSolver(op_s, precond_mode="unweighted", rank_init=4, rank_max=16, seed=42).solve(
                p, max_outer=28, max_inner=80, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=90.0, verbose=False
            )

            # 3. Veto-1a-NoZperp
            res_noz = run_veto1a_no_zperp(op_s, p, max_outer=25, max_inner=60, time_budget_s=60.0)

            rec = {
                "n": n, "N": op_s.N, "m": op_s.m, "kind": kind,
                "primal_gd_ub": ub,
                "unfolding_lb": uf["gamma_unfolding"],
                "trisos_dual": {
                    "moment_obj": res_ours["primal_moment_obj"],
                    "cert_lb": lb_ours,
                    "duality_gap": gap_ours,
                    "perp_norm": res_ours["history"][-1]["perp_norm"],
                    "sph_res_norm": res_ours["history"][-1]["sph_res_norm"],
                    "kernel_res_fro": res_ours["cert"]["kernel_residual_fro"],
                    "final_rank_X": res_ours["final_rank_X"],
                    "time_s": res_ours["total_time_s"],
                    "peak_vram_gb": peak_ours,
                    "sound": bool(lb_ours <= ub + 1e-8),
                },
                "veto1a_unweighted_sphere": {
                    "moment_obj": res_unwsph["primal_moment_obj"],
                    "cert_lb": res_unwsph["cert"]["best_sound_lb"],
                    "sph_res_norm": res_unwsph["history"][-1]["sph_res_norm"],
                    "time_s": res_unwsph["total_time_s"],
                },
                "veto1a_no_zperp": res_noz,
            }
            out["fam2_ml_quartic"][f"{kind}_n{n}"] = rec
            print(
                f"  [Fam2 {kind:13s} n={n:3d}] UB={ub:+.5f} | Unf={uf['gamma_unfolding']:+.5f} | "
                f"Ours lb={lb_ours:+.5f} (obj={res_ours['primal_moment_obj']:+.5f}, sph={res_ours['history'][-1]['sph_res_norm']:.1e}, t={res_ours['total_time_s']:.2f}s) | "
                f"UnwSph lb={res_unwsph['cert']['best_sound_lb']:+.5f} (t={res_unwsph['total_time_s']:.2f}s) | "
                f"NoZperp lb={res_noz['cert_lb']:+.5f} (t={res_noz['time_s']:.2f}s)"
            )
        del op_s
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # FAMILY 3: Hard Max-Cut & Structured BQP Lasserre-2 on {-1, 1}^n at n=60, 120
    # -------------------------------------------------------------------------
    for n in [60, 120]:
        torch.cuda.empty_cache()
        op_b = BQPOperator(n, scaled=True, norm_coords=True, adjoint_mode="gather", device=device)
        for kind in ["coupled_c5_field_bqp", "mobius_frust_bqp"]:
            p_c, p_raw, Q_mat, c_lin, ub = make_fam3_hard_maxcut_bqp(op_b, kind=kind, seed=242 + n)
            gw = solve_gw_lasserre1(Q_mat, c_lin, device=device)
            uf = unfolding_spectral_bound(op_b, p_c)

            # 1. TriSOS-Dual (Ours)
            torch.cuda.reset_peak_memory_stats(device)
            res_ours = TriSOSDualSolver(op_b, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42).solve(
                p_c, max_outer=30, max_inner=80, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=90.0, verbose=False
            )
            peak_ours = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb_ours = res_ours["cert"]["best_sound_lb"]
            gap_ours = abs(res_ours["primal_moment_obj"] - lb_ours) / max(1.0, abs(res_ours["primal_moment_obj"]))
            beats_gw = bool(lb_ours > gw["gw_lasserre1_lb"] + 1e-4)
            gw_gap_closed = (lb_ours - gw["gw_lasserre1_lb"]) / max(1e-9, ub - gw["gw_lasserre1_lb"]) * 100.0

            # 2. Veto-1a-NoZperp
            res_noz = run_veto1a_no_zperp(op_b, p_c, max_outer=25, max_inner=60, time_budget_s=60.0)

            rec = {
                "n": n, "N": op_b.N, "m": op_b.m, "kind": kind,
                "primal_local_ub": ub,
                "gw_lasserre1_lb": gw["gw_lasserre1_lb"],
                "gw_time_s": gw["time_s"],
                "unfolding_lb": uf["gamma_unfolding"],
                "trisos_dual": {
                    "moment_obj": res_ours["primal_moment_obj"],
                    "cert_lb": lb_ours,
                    "duality_gap": gap_ours,
                    "beats_gw_lasserre1": beats_gw,
                    "gw_to_ub_gap_closed_pct": gw_gap_closed,
                    "perp_norm": res_ours["history"][-1]["perp_norm"],
                    "kernel_res_fro": res_ours["cert"]["kernel_residual_fro"],
                    "final_rank_X": res_ours["final_rank_X"],
                    "time_s": res_ours["total_time_s"],
                    "peak_vram_gb": peak_ours,
                    "sound": bool(lb_ours <= ub + 1e-8),
                },
                "veto1a_no_zperp": res_noz,
            }
            out["fam3_bqp_maxcut"][f"{kind}_n{n}"] = rec
            print(
                f"  [Fam3 {kind:20s} n={n:3d}] UB={ub:+.5f} | GW-L1={gw['gw_lasserre1_lb']:+.5f} ({gw['time_s']:.2f}s) | "
                f"Ours L2 lb={lb_ours:+.5f} (obj={res_ours['primal_moment_obj']:+.5f}, beatsGW={beats_gw}, "
                f"closed={gw_gap_closed:5.1f}%, rX={res_ours['final_rank_X']}, t={res_ours['total_time_s']:.2f}s) | "
                f"NoZperp lb={res_noz['cert_lb']:+.5f} (t={res_noz['time_s']:.2f}s)"
            )
        del op_b
        torch.cuda.empty_cache()

    return out


def run_part3_frontier_scaling(device: torch.device) -> dict:
    print("\n=== PART 3: Frontier Scaling to n = 200, 250, 300 on SINGLE 80GB A100 FP64 ===")
    out = {}

    # 1. Family 1 (MultiSpike-4T & NieWang-Trig-4T) at n = 200, 250, 300!
    for n in [200, 250, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_h = HomSphereOperator(n, homogeneous=True, adjoint_mode="gather", device=device)
        for kind in ["multi_spike", "nie_wang_trig"]:
            p, ub = make_fam1_instance(op_h, kind=kind, seed=42 + n)
            uf = unfolding_spectral_bound(op_h, p)
            torch.cuda.reset_peak_memory_stats(device)
            res = TriSOSDualSolver(op_h, precond_mode="W_inv", rank_init=4, rank_max=10, seed=42).solve(
                p, max_outer=20, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=240.0, verbose=True
            )
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb = res["cert"]["best_sound_lb"]
            gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
            closed = (lb - uf["gamma_unfolding"]) / max(1e-9, ub - uf["gamma_unfolding"]) * 100.0
            out[f"fam1_{kind}_n{n}"] = {
                "n": n, "N": op_h.N, "m": op_h.m, "kind": kind,
                "primal_ub": ub, "unfolding_lb": uf["gamma_unfolding"],
                "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
                "duality_gap": gap, "unfold_gap_closed_pct": closed,
                "perp_norm": res["history"][-1]["perp_norm"],
                "kernel_res_fro": res["cert"]["kernel_residual_fro"],
                "delta_fp64": res["cert"]["delta_fp64"],
                "final_rank_X": res["final_rank_X"],
                "time_s": res["total_time_s"],
                "peak_vram_gb": peak_gb,
                "sound": bool(lb <= ub + 1e-8),
            }
            print(
                f"  >>> [FRONTIER Fam1 {kind:13s} n={n:3d} N={op_h.N:5d} m={op_h.m/1e6:6.1f}M] "
                f"UB={ub:+.5f} | Unf={uf['gamma_unfolding']:+.5f} | Ours lb={lb:+.5f} "
                f"(gap={gap:.1e}, closed={closed:5.1f}%, t={res['total_time_s']:.1f}s, peak={peak_gb:.2f}GB, sound={out[f'fam1_{kind}_n{n}']['sound']})"
            )
        del op_h
        torch.cuda.empty_cache()

    # 2. Family 2 (CubicNet-Lipschitz ML Quartic on S^{n-1}) at n = 200
    for n in [200]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_s = HomSphereOperator(n, homogeneous=False, adjoint_mode="gather", device=device)
        p, ub = make_fam2_ml_quartic_sphere(op_s, kind="cubicnet_lip", seed=142 + n)
        uf = unfolding_spectral_bound(op_s, p)
        res = TriSOSDualSolver(op_s, precond_mode="W_inv", rank_init=4, rank_max=10, seed=42).solve(
            p, max_outer=20, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=180.0, verbose=True
        )
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        lb = res["cert"]["best_sound_lb"]
        gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
        out[f"fam2_cubicnet_lip_n{n}"] = {
            "n": n, "N": op_s.N, "m": op_s.m,
            "primal_ub": ub, "unfolding_lb": uf["gamma_unfolding"],
            "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
            "duality_gap": gap, "perp_norm": res["history"][-1]["perp_norm"],
            "sph_res_norm": res["history"][-1]["sph_res_norm"],
            "kernel_res_fro": res["cert"]["kernel_residual_fro"],
            "final_rank_X": res["final_rank_X"],
            "time_s": res["total_time_s"], "peak_vram_gb": peak_gb,
            "sound": bool(lb <= ub + 1e-8),
        }
        print(
            f"  >>> [FRONTIER Fam2 cubicnet_lip  n={n:3d} N={op_s.N:5d} m={op_s.m/1e6:6.1f}M] "
            f"UB={ub:+.5f} | Unf={uf['gamma_unfolding']:+.5f} | Ours lb={lb:+.5f} "
            f"(gap={gap:.1e}, t={res['total_time_s']:.1f}s, peak={peak_gb:.2f}GB, sound={out[f'fam2_cubicnet_lip_n{n}']['sound']})"
        )
        del op_s
        torch.cuda.empty_cache()

    # 3. Family 3 (Coupled Hard Max-Cut BQP Lasserre-2) at n = 200, 250, 300!
    for n in [200, 250, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_b = BQPOperator(n, scaled=True, norm_coords=True, adjoint_mode="gather", device=device)
        p_c, p_raw, Q_mat, c_lin, ub = make_fam3_hard_maxcut_bqp(op_b, kind="coupled_c5_field_bqp", seed=242 + n)
        gw = solve_gw_lasserre1(Q_mat, c_lin, device=device)
        res = TriSOSDualSolver(op_b, precond_mode="W_inv", rank_init=4, rank_max=10, seed=42).solve(
            p_c, max_outer=24, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=240.0, verbose=True
        )
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        lb = res["cert"]["best_sound_lb"]
        gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
        beats_gw = bool(lb > gw["gw_lasserre1_lb"] + 1e-4)
        gw_closed = (lb - gw["gw_lasserre1_lb"]) / max(1e-9, ub - gw["gw_lasserre1_lb"]) * 100.0
        out[f"fam3_coupled_c5_field_bqp_n{n}"] = {
            "n": n, "N": op_b.N, "m": op_b.m,
            "primal_ub": ub, "gw_lasserre1_lb": gw["gw_lasserre1_lb"],
            "gw_time_s": gw["time_s"],
            "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
            "duality_gap": gap, "beats_gw": beats_gw,
            "gw_to_ub_gap_closed_pct": gw_closed,
            "perp_norm": res["history"][-1]["perp_norm"],
            "kernel_res_fro": res["cert"]["kernel_residual_fro"],
            "final_rank_X": res["final_rank_X"],
            "time_s": res["total_time_s"], "peak_vram_gb": peak_gb,
            "sound": bool(lb <= ub + 1e-8),
        }
        print(
            f"  >>> [FRONTIER Fam3 BQP Lasserre2 n={n:3d} N={op_b.N:5d} m={op_b.m/1e6:6.1f}M] "
            f"UB={ub:+.5f} | GW-L1={gw['gw_lasserre1_lb']:+.5f} | Ours L2 lb={lb:+.5f} "
            f"(beatsGW={beats_gw}, closed={gw_closed:5.1f}%, gap={gap:.1e}, "
            f"t={res['total_time_s']:.1f}s, peak={peak_gb:.2f}GB, sound={out[f'fam3_coupled_c5_field_bqp_n{n}']['sound']})"
        )
        del op_b
        torch.cuda.empty_cache()

    return out


def main():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"AR107-09 TriSOS-Dual Stage-0a Showdown & Frontier on {gpu_name} (FP64, allow_tf32=False)")
    t0 = time.perf_counter()

    part1 = run_part1_updated_roofline(device)
    part2 = run_part2_veto1_head_to_head(device)
    part3 = run_part3_frontier_scaling(device)
    total_s = time.perf_counter() - t0

    report = {
        "meta": {
            "idea_id": "AR107-09",
            "stage": "stage0a_trisos_dual_showdown_and_frontier",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "dtype": "float64",
            "allow_tf32": False,
            "probe_seed": 42,
            "total_wall_time_s": total_s,
            "gpu_hours_used": total_s / 3600.0,
        },
        "part1_updated_roofline": part1,
        "part2_veto1_head_to_head": part2,
        "part3_frontier_scaling": part3,
    }

    out_dir = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0a_trisos_dual_showdown.json"
    with open(out_path.with_suffix(".json.tmp"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(out_path.with_suffix(".json.tmp"), out_path)
    print(f"\nStage-0a complete in {total_s:.1f}s ({total_s/3600.0:.3f} GPUh) -> saved {out_path}")


if __name__ == "__main__":
    main()
