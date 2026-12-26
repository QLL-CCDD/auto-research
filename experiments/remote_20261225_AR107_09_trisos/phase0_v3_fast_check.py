"""Phase 0 v3 Fast Verification (~2-3 min on A100-80GB FP64):
  1. Verify exactness & speed of load-balanced Forward + 2-Read Hybrid (0 SMEM atomics, 0 O(n^4) atomics)
     + Balanced Zero-Atomic Gather at n = 120, 150, 200, 300 (r = 4, 8).
  2. Verify fixed TriSOS-Dual (moderate rho + inner guard + 1D Frank-Wolfe escape) against
     exact Clarabel values from phase0_dual_roofline.json (n=12, 15) AND scale smoke at n=60, 120
     across Fam1 (spiked_low_snr, multi_spike), Fam2 (inhom_sphere), and Fam3 (BQP Lasserre-2).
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
from phase0_verify_and_roofline import (
    cuda_time_ms,
    make_bqp_poly,
    make_dense_inhom_quartic_sphere,
)
from phase0_dual_and_roofline import make_hard_4tensor_poly


def main():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"TriSOS-Dual Phase 0 v3 Fast Check on {gpu_name} (FP64, allow_tf32=False)")
    t0_all = time.perf_counter()

    # Load Clarabel ground truth from phase0_dual_roofline.json
    res_dir = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
    prev_path = res_dir / "phase0_dual_roofline.json"
    clar_ref = {}
    if prev_path.exists():
        prev = json.load(open(prev_path, "r", encoding="utf-8"))
        for k, v in prev.get("part_b_dual_vs_primal_clarabel", {}).items():
            clar_ref[k] = v["clarabel_opt"]

    # -------------------------------------------------------------------------
    # 1. Exactness & Speed of Balanced Kernels (n = 15 exactness; n = 120..300 speed)
    # -------------------------------------------------------------------------
    print("\n=== 1. Balanced Kernel Exactness & Speed (Forward, 2-Read Hybrid, 0-Atomic Gather, 1-Pass) ===")
    kernel_report = {"exactness": {}, "roofline": {}}
    op15 = HomSphereOperator(15, homogeneous=False, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(42)
    R15 = torch.randn((8, op15.N), dtype=torch.float64, device=device, generator=gen)
    y15 = torch.randn((op15.m,), dtype=torch.float64, device=device, generator=gen)
    G_ga = op15.M_adj(y15, R15, mode="gather")
    G_hy = op15.M_adj(y15, R15, mode="hybrid")
    G_1p = op15.M_adj(y15, R15, mode="1pass")
    lhs15 = float(torch.dot(op15.M_star(R15), y15).item())
    kernel_report["exactness"] = {
        "hybrid_vs_gather_rel_diff": float((G_hy - G_ga).abs().max().item() / G_ga.abs().max().item()),
        "1pass_vs_gather_rel_diff": float((G_1p - G_ga).abs().max().item() / G_ga.abs().max().item()),
        "gather_adj_rel_err": abs(lhs15 - float((R15 * G_ga).sum().item())) / (abs(lhs15) + 1.0),
        "hybrid_adj_rel_err": abs(lhs15 - float((R15 * G_hy).sum().item())) / (abs(lhs15) + 1.0),
    }
    print(f"  Exactness n=15: {kernel_report['exactness']}")
    del op15, R15, y15, G_ga, G_hy, G_1p

    for n in [120, 150, 200, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op = HomSphereOperator(n, homogeneous=False, device=device)
        y = torch.randn((op.m,), dtype=torch.float64, device=device)
        u_out = torch.empty((op.m,), dtype=torch.float64, device=device)
        bytes_m = op.m * 8.0
        rec = {"n": n, "N": op.N, "m": op.m}
        for r in [4, 8]:
            R = torch.randn((r, op.N), dtype=torch.float64, device=device)
            G = torch.empty_like(R)
            tf = cuda_time_ms(lambda: op.M_star(R, out=u_out), warmup=3, reps=10)
            thyb = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="hybrid"), warmup=3, reps=10)
            tga = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="gather"), warmup=3, reps=10)
            t1p = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="1pass"), warmup=2, reps=6)
            best_adj = min(thyb, tga, t1p)
            rec[f"r={r}"] = {
                "fwd_ms": tf,
                "adj_hybrid_ms": thyb,
                "adj_gather_ms": tga,
                "adj_1pass_ms": t1p,
                "pair_best_ms": tf + best_adj,
                "best_mode": "hybrid" if best_adj == thyb else ("gather" if best_adj == tga else "1pass"),
                "fwd_tb_s": (bytes_m / (tf * 1e-3)) / 1e12,
                "hybrid_2x_tb_s": (2.0 * bytes_m / (thyb * 1e-3)) / 1e12,
            }
            del R, G
        rec["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        kernel_report["roofline"][f"n={n}"] = rec
        r4, r8 = rec["r=4"], rec["r=8"]
        print(
            f"  [n={n:3d} m={op.m/1e6:6.2f}M] r=4: fwd={r4['fwd_ms']:5.2f}ms hyb={r4['adj_hybrid_ms']:5.2f}ms "
            f"ga={r4['adj_gather_ms']:5.2f}ms 1p={r4['adj_1pass_ms']:5.2f}ms (pair_best={r4['pair_best_ms']:5.2f}ms [{r4['best_mode']}]) | "
            f"r=8: fwd={r8['fwd_ms']:5.2f}ms hyb={r8['adj_hybrid_ms']:5.2f}ms ga={r8['adj_gather_ms']:5.2f}ms "
            f"(pair_best={r8['pair_best_ms']:5.2f}ms [{r8['best_mode']}]) | peak={rec['peak_vram_gb']:.2f}GB"
        )
        del op, y, u_out
        torch.cuda.empty_cache()

    # Pick fastest adjoint mode for solver runs
    best_mode_120 = kernel_report["roofline"]["n=120"]["r=4"]["best_mode"]
    print(f"  Selected fastest adjoint mode for solver tests: {best_mode_120}")

    # -------------------------------------------------------------------------
    # 2. Fixed TriSOS-Dual Convergence vs Exact Clarabel (n = 12, 15)
    # -------------------------------------------------------------------------
    print("\n=== 2. Fixed TriSOS-Dual vs Exact Clarabel (n = 12, 15) ===")
    small_report = {}

    for n in [12, 15]:
        op_h = HomSphereOperator(n, homogeneous=True, adjoint_mode=best_mode_120, device=device)
        for kind in ["spiked_low_snr", "multi_spike"]:
            p, ub = make_hard_4tensor_poly(op_h, kind=kind, seed=42 + n)
            uf = unfolding_spectral_bound(op_h, p)
            solver = TriSOSDualSolver(op_h, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42)
            res = solver.solve(p, max_outer=35, max_inner=80, tol_perp=1e-6, tol_gap=1e-5, verbose=False)
            c_ref = clar_ref.get(f"fam1_{kind}_n{n}", float("nan"))
            lb = res["cert"]["best_sound_lb"]
            err = abs(lb - c_ref) if not np.isnan(c_ref) else float("nan")
            rec = {
                "clarabel_opt": c_ref,
                "unfolding_lb": uf["gamma_unfolding"],
                "moment_obj": res["primal_moment_obj"],
                "cert_lb": lb,
                "abs_err_vs_clarabel": err,
                "perp_norm": res["history"][-1]["perp_norm"],
                "final_rank_X": res["final_rank_X"],
                "escapes": res["total_escapes"],
                "time_s": res["total_time_s"],
                "sound": bool(lb <= c_ref + 1e-7 and lb <= ub + 1e-10) if not np.isnan(c_ref) else True,
            }
            small_report[f"fam1_{kind}_n{n}"] = rec
            print(
                f"  [Fam1 {kind:14s} n={n}] Clarabel={c_ref:+.6f} | Unfold={uf['gamma_unfolding']:+.6f} | "
                f"TriSOS-Dual obj={res['primal_moment_obj']:+.6f} lb={lb:+.6f} (err={err:.2e}, perp={rec['perp_norm']:.2e}, "
                f"rX={rec['final_rank_X']}, esc={rec['escapes']}, t={rec['time_s']:.2f}s, sound={rec['sound']})"
            )

    # Fam2 inhom_sphere n=12
    op_s = HomSphereOperator(12, homogeneous=False, adjoint_mode=best_mode_120, device=device)
    p_s, ub_s = make_dense_inhom_quartic_sphere(op_s, rank_planted=4, seed=142 + 12)
    res_s = TriSOSDualSolver(op_s, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42).solve(
        p_s, max_outer=35, max_inner=80, tol_perp=1e-6, tol_gap=1e-5, verbose=False
    )
    c_s = clar_ref.get("fam2_inhom_sphere_n12", float("nan"))
    lb_s = res_s["cert"]["best_sound_lb"]
    small_report["fam2_inhom_sphere_n12"] = {
        "clarabel_opt": c_s,
        "moment_obj": res_s["primal_moment_obj"],
        "cert_lb": lb_s,
        "abs_err_vs_clarabel": abs(lb_s - c_s),
        "perp_norm": res_s["history"][-1]["perp_norm"],
        "sph_res": res_s["history"][-1]["sph_res_norm"],
        "final_rank_X": res_s["final_rank_X"],
        "escapes": res_s["total_escapes"],
        "time_s": res_s["total_time_s"],
        "sound": bool(lb_s <= c_s + 1e-7 and lb_s <= ub_s + 1e-10),
    }
    print(
        f"  [Fam2 inhom_sphere   n=12] Clarabel={c_s:+.6f} | TriSOS-Dual obj={res_s['primal_moment_obj']:+.6f} "
        f"lb={lb_s:+.6f} (err={abs(lb_s-c_s):.2e}, perp={res_s['history'][-1]['perp_norm']:.2e}, "
        f"sph={res_s['history'][-1]['sph_res_norm']:.2e}, t={res_s['total_time_s']:.2f}s, sound={small_report['fam2_inhom_sphere_n12']['sound']})"
    )

    # Fam3 BQP n=12
    op_b = BQPOperator(12, scaled=True, norm_coords=True, adjoint_mode="1pass", device=device)
    p_raw, ub_b = make_bqp_poly(BQPOperator(12, scaled=True, norm_coords=False, device=device), density=1.0, linear_scale=0.25, seed=242 + 12)
    p_b = op_b.raw_poly_to_coords(p_raw)
    res_b = TriSOSDualSolver(op_b, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42).solve(
        p_b, max_outer=35, max_inner=80, tol_perp=1e-6, tol_gap=1e-5, verbose=False
    )
    c_b = clar_ref.get("fam3_bqp_n12", float("nan"))
    lb_b = res_b["cert"]["best_sound_lb"]
    small_report["fam3_bqp_n12"] = {
        "clarabel_opt": c_b,
        "moment_obj": res_b["primal_moment_obj"],
        "cert_lb": lb_b,
        "abs_err_vs_clarabel": abs(lb_b - c_b),
        "perp_norm": res_b["history"][-1]["perp_norm"],
        "final_rank_X": res_b["final_rank_X"],
        "escapes": res_b["total_escapes"],
        "time_s": res_b["total_time_s"],
        "sound": bool(lb_b <= c_b + 1e-7 and lb_b <= ub_b + 1e-10),
    }
    print(
        f"  [Fam3 BQP Lasserre-2 n=12] Clarabel={c_b:+.6f} | TriSOS-Dual obj={res_b['primal_moment_obj']:+.6f} "
        f"lb={lb_b:+.6f} (err={abs(lb_b-c_b):.2e}, perp={res_b['history'][-1]['perp_norm']:.2e}, "
        f"t={res_b['total_time_s']:.2f}s, sound={small_report['fam3_bqp_n12']['sound']})"
    )

    # -------------------------------------------------------------------------
    # 3. Large-Scale Smoke Probe (n = 60, 120): Fam1 (spiked_low_snr, multi_spike) & Fam3 (BQP)
    # -------------------------------------------------------------------------
    print("\n=== 3. Large-Scale Smoke Probe (n = 60, 120) ===")
    smoke_report = {}
    for n in [60, 120]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_h = HomSphereOperator(n, homogeneous=True, adjoint_mode=best_mode_120, device=device)
        for kind in ["multi_spike", "spiked_low_snr"]:
            p, ub = make_hard_4tensor_poly(op_h, kind=kind, seed=999 + n)
            uf = unfolding_spectral_bound(op_h, p)
            solver = TriSOSDualSolver(op_h, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42)
            res = solver.solve(p, max_outer=25, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=90.0, verbose=True)
            lb = res["cert"]["best_sound_lb"]
            gap_closed_pct = (lb - uf["gamma_unfolding"]) / max(1e-9, ub - uf["gamma_unfolding"]) * 100.0
            rec = {
                "n": n, "kind": kind,
                "primal_ub": ub,
                "unfolding_lb": uf["gamma_unfolding"],
                "moment_obj": res["primal_moment_obj"],
                "cert_lb": lb,
                "tightening_over_unfold": lb - uf["gamma_unfolding"],
                "unfold_to_ub_gap_closed_pct": gap_closed_pct,
                "perp_norm": res["history"][-1]["perp_norm"],
                "final_rank_X": res["final_rank_X"],
                "escapes": res["total_escapes"],
                "time_s": res["total_time_s"],
                "peak_vram_gb": torch.cuda.max_memory_allocated(device) / (1024**3),
                "sound": bool(lb <= ub + 1e-10),
            }
            smoke_report[f"fam1_{kind}_n{n}"] = rec
            print(
                f"  >>> [Smoke Fam1 {kind:14s} n={n}] ub={ub:+.6f} | Unfold={uf['gamma_unfolding']:+.6f} | "
                f"TriSOS-Dual lb={lb:+.6f} (closed {gap_closed_pct:5.1f}% of Unfold->UB gap!, "
                f"obj={res['primal_moment_obj']:+.6f}, perp={rec['perp_norm']:.2e}, t={rec['time_s']:.2f}s, sound={rec['sound']})"
            )
        del op_h
        torch.cuda.empty_cache()

        # Fam3 BQP n=60, 120
        op_b = BQPOperator(n, scaled=True, norm_coords=True, adjoint_mode="1pass" if n <= 120 else "gather", device=device)
        p_raw, ub_b = make_bqp_poly(BQPOperator(n, scaled=True, norm_coords=False, device=device), density=1.0, linear_scale=0.25, seed=888 + n)
        p_b = op_b.raw_poly_to_coords(p_raw)
        uf_b = unfolding_spectral_bound(op_b, p_b)
        res_b = TriSOSDualSolver(op_b, precond_mode="W_inv", rank_init=4, rank_max=12, seed=42).solve(
            p_b, max_outer=25, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=90.0, verbose=True
        )
        lb_b = res_b["cert"]["best_sound_lb"]
        smoke_report[f"fam3_bqp_n{n}"] = {
            "n": n, "primal_ub": ub_b,
            "unfolding_lb": uf_b["gamma_unfolding"],
            "moment_obj": res_b["primal_moment_obj"],
            "cert_lb": lb_b,
            "perp_norm": res_b["history"][-1]["perp_norm"],
            "final_rank_X": res_b["final_rank_X"],
            "time_s": res_b["total_time_s"],
            "sound": bool(lb_b <= ub_b + 1e-10),
        }
        print(
            f"  >>> [Smoke Fam3 BQP n={n}] ub={ub_b:+.6f} | Unfold={uf_b['gamma_unfolding']:+.6f} | "
            f"TriSOS-Dual obj={res_b['primal_moment_obj']:+.6f} lb={lb_b:+.6f} "
            f"(perp={res_b['history'][-1]['perp_norm']:.2e}, t={res_b['total_time_s']:.2f}s, sound={smoke_report[f'fam3_bqp_n{n}']['sound']})"
        )
        del op_b
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - t0_all
    out_data = {
        "meta": {"idea_id": "AR107-09", "stage": "phase0_v3_fast_check", "gpu_name": gpu_name, "total_time_s": total_s},
        "kernel_report": kernel_report,
        "small_clarabel_check": small_report,
        "smoke_n60_n120": smoke_report,
    }
    out_path = res_dir / "phase0_v3_fast_check.json"
    with open(out_path.with_suffix(".json.tmp"), "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    os.replace(out_path.with_suffix(".json.tmp"), out_path)
    print(f"\nPhase 0 v3 Fast Check complete in {total_s:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()
