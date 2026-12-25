"""
Stage-0a Zero-Jitter Timing Verification (min of 7 consecutive timed runs after warmup)
on the same NVIDIA A100-SXM4-80GB GPU to eliminate shared-GPU scheduling spikes and
pin down exact setup+solve wall-clock for:
  - FR-FGW Spectral-Woodbury PCG/PMINRES (r_X=r_Y in {2, 4, 6, 8})
  - Veto-1a Unpreconditioned Fisher-Rao CG/MINRES (r=0)
  - Veto-1b Vectorized Raw-Space GMRES(30)
  - Veto-1e Truncated Last-K Outer GW + Inner Implicit Sinkhorn (K=3, 5)
on real SNARE-seq kNN-geodesic (n=1047) and TUDataset PROTEINS (n=620, m=32).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from fr_fgw_core import (
    FisherRaoProjector,
    solve_backward_fr_spectral_woodbury,
    solve_backward_veto1a_fr_cg,
    solve_backward_veto1b_raw_gmres,
    solve_fgw_forward,
    truncated_outer_implicit_sinkhorn,
)
from stage0a_microscope import (
    atomic_write_json,
    build_knn_geodesic,
    load_snareseq_data,
    load_tudataset_graphs,
    setup_determinism,
)


def bench_min_of_k(fn, k: int = 7):
    # 2 warmup runs
    for _ in range(2):
        fn()
    outs = [fn() for _ in range(k)]
    best = min(outs, key=lambda o: o.total_ms)
    med = sorted(outs, key=lambda o: o.total_ms)[k // 2]
    return best, med


def main() -> None:
    device = setup_determinism(42)
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"

    X_snare, Y_snare, _, _ = load_snareseq_data(data_dir)
    D_X_geo = torch.tensor(build_knn_geodesic(X_snare, k=25), dtype=torch.float64, device=device)
    D_Y_geo = torch.tensor(build_knn_geodesic(Y_snare, k=25), dtype=torch.float64, device=device)
    n = X_snare.shape[0]
    a = torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)
    b = torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)
    rng = torch.Generator(device=device)
    rng.manual_seed(777)
    G_P = torch.randn((n, n), dtype=torch.float64, device=device, generator=rng)

    snare_rows = []
    print("=== Zero-Jitter Min-of-7 Timing: SNARE-seq Geodesic (n=1047) ===")
    for eps_val in [0.05, 0.02, 0.01, 0.005, 0.002]:
        fwd = solve_fgw_forward(
            None, D_X_geo, D_Y_geo, a, b, alpha=1.0, eps=eps_val,
            mode="sinkhorn", max_outer=60, tol_outer=1e-7, sinkhorn_tol=1e-8, sinkhorn_max_iter=300
        )
        P_star = fwd.P
        proj_d = FisherRaoProjector(P_star, eta_s=1e-12, compute_cond=True, use_normalized_laplacian=True)

        v1a_min, v1a_med = bench_min_of_k(lambda: solve_backward_veto1a_fr_cg(
            P_star, G_P, D_X_geo, D_Y_geo, alpha=1.0, eps=eps_val, tol=1e-10, max_iter=300
        ))
        v1b_min, v1b_med = bench_min_of_k(lambda: solve_backward_veto1b_raw_gmres(
            P_star, G_P, D_X_geo, D_Y_geo, alpha=1.0, eps=eps_val, tol=1e-10, restart=30, max_iter=300
        ))
        spec = {}
        for r_s in [2, 4, 6]:
            sp_min, sp_med = bench_min_of_k(lambda: solve_backward_fr_spectral_woodbury(
                P_star, G_P, D_X_geo, D_Y_geo, alpha=1.0, eps=eps_val,
                r_X=r_s, r_Y=r_s, eig_method="rsvd", tol=1e-10, max_iter=300
            ))
            spec[f"r{r_s}x{r_s}"] = {
                "min_ms": sp_min.total_ms,
                "med_ms": sp_med.total_ms,
                "setup_ms": sp_min.setup_ms,
                "solve_ms": sp_min.solve_ms,
                "iters": sp_min.iters,
                "lmin": sp_min.lambda_min_H,
                "vs_v1a_min": v1a_min.total_ms / sp_min.total_ms,
                "vs_v1b_min": v1b_min.total_ms / sp_min.total_ms,
            }
        row = {
            "eps": eps_val,
            "kappa_hat_S_P": proj_d.kappa_S_P,
            "v1a_min_ms": v1a_min.total_ms, "v1a_med_ms": v1a_med.total_ms, "v1a_iters": v1a_min.iters,
            "v1b_min_ms": v1b_min.total_ms, "v1b_med_ms": v1b_med.total_ms, "v1b_iters": v1b_min.iters,
            "v1a_vs_v1b_min_speedup": v1b_min.total_ms / v1a_min.total_ms,
            "spec_wb": spec,
        }
        snare_rows.append(row)
        best_sp = min(spec.items(), key=lambda kv: kv[1]["min_ms"])
        print(f"  eps={eps_val:.3f} kap={proj_d.kappa_S_P:.2e} | "
              f"V1a(FR-CG)={v1a_min.total_ms:5.2f}ms ({v1a_min.iters:2d}it) | "
              f"V1b(GMRES)={v1b_min.total_ms:5.2f}ms ({v1b_min.iters:2d}it, V1a/V1b={row['v1a_vs_v1b_min_speedup']:.2f}x) | "
              f"Best SpecWB({best_sp[0]})={best_sp[1]['min_ms']:5.2f}ms (setup={best_sp[1]['setup_ms']:4.2f}, solve={best_sp[1]['solve_ms']:4.2f}, {best_sp[1]['iters']}it) "
              f"vsV1a={best_sp[1]['vs_v1a_min']:.2f}x vsV1b={best_sp[1]['vs_v1b_min']:.2f}x")

    out = {
        "gpu": torch.cuda.get_device_name(device),
        "protocol": "min_of_7_after_2_warmup_same_gpu_fp64",
        "snare_geodesic_n1047": snare_rows,
    }
    atomic_write_json(base_dir / "stage0a_clean_timing.json", out)
    print("Saved stage0a_clean_timing.json")


if __name__ == "__main__":
    main()
