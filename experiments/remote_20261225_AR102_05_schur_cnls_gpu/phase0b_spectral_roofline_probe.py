"""Phase 0b: High-sigma Spectral Audit, A100 Native FP64 Roofline, and First Same-A100 Probe.

Runs strictly on A100-80GB in pure torch.float64 (allow_tf32=False):
  Part 1: Spectral / PCG iteration & wall-time audit across sigma in {1e1..1e6}
          comparing Veto-1c (Unreduced Block-Jacobi), Schur-NoDefl, and Schur-Defl.
  Part 2: A100 native FP64 roofline microbenchmark at (2k,4), (10k,8), (50k,10):
          Chunked DGEMM pricing vs Triton SRAM-tiled pricing vs Schur SSN setup & matvec.
  Part 3: First same-A100 end-to-end head-to-head probe to certified 10^-6 global KKT:
          SchurCNLS-GPU vs Schur-NoDefl vs Veto-1c (Unreduced SSN-CG) vs Veto-1a (GPU PDHG).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch

from schur_cnls_core import (
    HAS_TRITON,
    SchurCNLSConfig,
    SchurSSNOperator,
    _initial_knn_edges,
    build_orthonormal_affine_basis,
    enforce_fp64_guard,
    price_cuts_dgemm_fp64,
    price_cuts_triton_fp64,
    solve_pcg,
    solve_schur_cnls_gpu,
)
from steelmen_gpu import (
    UnreducedSSNOperator,
    solve_pcg_pair,
    solve_veto1a_pdhcg_gpu,
    solve_veto1a_pdhg_gpu,
    solve_veto1c_unreduced_ssn_gpu,
)


def make_synthetic_cnls(n: int, d: int, seed: int, cone: str = "unconstrained"):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float64)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    if cone == "monotone":
        y_clean = 0.25 * np.sum(np.exp(0.3 * X), axis=1) + 0.15 * np.maximum(0.0, X.sum(axis=1)) ** 2
    else:
        # LQ-MPC / quadratic + piecewise-linear convex value surface
        w = np.linspace(0.5, 1.5, d)
        y_clean = 0.5 * np.sum((X * w) ** 2, axis=1) / d + 0.4 * np.max(X, axis=1)
    y = y_clean + 0.2 * rng.standard_normal(n)
    return torch.from_numpy(X), torch.from_numpy(y)


def try_load_california_housing():
    try:
        from sklearn.datasets import fetch_california_housing

        data = fetch_california_housing(data_home="/home/ma-user/qll/ar-exp/AR102-05/data")
        X = np.asarray(data.data, dtype=np.float64)
        y = np.asarray(data.target, dtype=np.float64)
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
        y = (y - y.mean()) / (y.std() + 1e-12)
        return torch.from_numpy(X), torch.from_numpy(y), "california_housing_real"
    except Exception as e:
        print(f"[INFO] California Housing unavailable ({type(e).__name__}: {e}); using synthetic 20.6k d=8", flush=True)
        X, y = make_synthetic_cnls(20640, 8, seed=2026, cone="unconstrained")
        return X, y, "synthetic_20640_d8_fallback"


def run_spectral_audit(device: torch.device) -> List[Dict]:
    print("\n=== Part 1: High-sigma Spectral & PCG Audit + P0-3 Veto-1e Sparse-S Crossover ===", flush=True)
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    rows = []
    # Include BOTH low-d biharmonic k_j > d (d=2, n=2000) AND high-d k_j ~ d / hub (d=8, n=10000)
    for (n, d, rho, k_nn) in [(2000, 2, 0.0, 6), (2000, 4, 0.0, 8), (10000, 8, 1e-5, 8), (10000, 8, 0.0, 8)]:
        X, y = make_synthetic_cnls(n, d, seed=101)
        X = X.to(device)
        y = y.to(device)
        ei, ej = _initial_knn_edges(X, k=k_nn, block=4096)
        # Measure max incoming degree k_j and 2-hop estimated nnz
        deg_j = torch.bincount(ej, minlength=n)
        max_kj = int(deg_j.max().item())
        est_2hop_nnz = int((deg_j.to(torch.int64) ** 2).sum().item())
        W_aff = build_orthonormal_affine_basis(X)

        torch.manual_seed(777)
        r_th = torch.randn(n, dtype=torch.float64, device=device)
        r_xi = torch.randn((n, d), dtype=torch.float64, device=device)

        for sigma in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]:
            # P0-1/P0-2 sigma-scaled proximal weight with sigma*tau <= 1e9 guard
            inv_tau = max(1e-3 / sigma, 1e-6, sigma / 1e9)
            tau_theta = 1.0 / inv_tau
            tau_xi = 1.0 / inv_tau

            # 1. Schur with BNN Affine Deflation
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            op_def = SchurSSNOperator(
                X, ei, ej, sigma=sigma, rho=rho, tau_theta=tau_theta, tau_xi=tau_xi,
                use_deflation=True, W_aff=W_aff,
            )
            r_schur = r_th - op_def.apply_H_tX(op_def.solve_H_XX(r_xi))
            _, it_def, res_def = solve_pcg(op_def.matvec, op_def.apply_precond, -r_schur, rtol=1e-6, max_iter=1000)
            torch.cuda.synchronize(device)
            ms_def = (time.perf_counter() - t0) * 1e3

            # 2. Schur without Deflation (exact diag Jacobi)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            op_nodef = SchurSSNOperator(
                X, ei, ej, sigma=sigma, rho=rho, tau_theta=tau_theta, tau_xi=tau_xi,
                use_deflation=False,
            )
            r_schur2 = r_th - op_nodef.apply_H_tX(op_nodef.solve_H_XX(r_xi))
            _, it_nodef, res_nodef = solve_pcg(op_nodef.matvec, op_nodef.apply_precond, -r_schur2, rtol=1e-6, max_iter=1000)
            torch.cuda.synchronize(device)
            ms_nodef = (time.perf_counter() - t0) * 1e3

            # 3. Veto-1c: Unreduced Full n(d+1) exact d x d Block-Jacobi CG
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            op_unr = UnreducedSSNOperator(
                X, ei, ej, sigma=sigma, rho=rho, tau_theta=tau_theta, tau_xi=tau_xi,
            )
            _, _, it_unr, res_unr = solve_pcg_pair(op_unr, -r_th, -r_xi, rtol=1e-6, max_iter=1000)
            torch.cuda.synchronize(device)
            ms_unr = (time.perf_counter() - t0) * 1e3

            # 4. [P0-3] Veto-1e: Assembled Sparse S + Direct Sparse Solve (CPU SuperLU on sigma=1e3, 1e6)
            veto1e_ms = None
            veto1e_nnz = None
            if sigma in (1e3, 1e6) and n <= 2000:
                t1e0 = time.perf_counter()
                ei_np = ei.cpu().numpy()
                ej_np = ej.cpu().numpy()
                m_e = ei_np.size
                A_sp = sp.csc_matrix(
                    (np.concatenate([np.ones(m_e), -np.ones(m_e)]),
                     (np.concatenate([np.arange(m_e), np.arange(m_e)]), np.concatenate([ej_np, ei_np]))),
                    shape=(m_e, n),
                )
                H_tt_sp = (1.0 + inv_tau) * sp.eye(n, format="csc") + sigma * (A_sp.T @ A_sp)
                # Build B_sp (m_e x nd) and L^{-1} B_sp^T -> S_sp = H_tt - sigma^2 A^T B M^{-1} B^T A
                d_e_np = (X[ei] - X[ej]).cpu().numpy()
                L_np = op_def.L.cpu().numpy()  # (n, d, d)
                # Assemble C_j = sigma * sum_{e=(i,j)} (e_j - e_i) d_e^T and compute sum_j (C_j L_j^{-T})(L_j^{-1} C_j^T)
                # Vectorized via sparse W_sp = sigma * A^T B L^{-T} (n x nd)
                w_rows, w_cols, w_vals = [], [], []
                # Solve L_j y_e = sigma * d_e for each edge e
                sol_e = torch.linalg.solve_triangular(
                    op_def.L[ej], (sigma * (X[ei] - X[ej])).unsqueeze(2), upper=False
                ).squeeze(2).cpu().numpy()  # (m_e, d)
                # Row j gets +sol_e, row i gets -sol_e in columns [j*d .. (j+1)*d)
                for c in range(d):
                    col_idx = ej_np * d + c
                    w_rows.append(ej_np); w_cols.append(col_idx); w_vals.append(sol_e[:, c])
                    w_rows.append(ei_np); w_cols.append(col_idx); w_vals.append(-sol_e[:, c])
                W_sp = sp.csc_matrix(
                    (np.concatenate(w_vals), (np.concatenate(w_rows), np.concatenate(w_cols))),
                    shape=(n, n * d),
                )
                S_sp = (H_tt_sp - W_sp @ W_sp.T).tocsc()
                lu = spla.splu(S_sp)
                _ = lu.solve((-r_schur).cpu().numpy())
                veto1e_ms = (time.perf_counter() - t1e0) * 1e3
                veto1e_nnz = int(S_sp.nnz)

            rec = {
                "n": n, "d": d, "rho": rho, "m_act": int(ei.numel()), "max_kj": max_kj,
                "est_2hop_nnz": est_2hop_nnz, "sigma": sigma, "tau": tau_theta,
                "schur_defl_iters": it_def, "schur_defl_res": res_def, "schur_defl_ms": ms_def,
                "schur_nodefl_iters": it_nodef, "schur_nodefl_res": res_nodef, "schur_nodefl_ms": ms_nodef,
                "unreduced_bj_iters": it_unr, "unreduced_bj_res": res_unr, "unreduced_bj_ms": ms_unr,
                "veto1e_sparse_s_ms": veto1e_ms, "veto1e_sparse_s_nnz": veto1e_nnz,
                "speedup_vs_unreduced": ms_unr / max(ms_def, 1e-6),
            }
            rows.append(rec)
            v1e_str = f" | Veto-1e(SpS): {veto1e_ms:6.1f}ms (nnz={veto1e_nnz})" if veto1e_ms is not None else ""
            print(
                f"[n={n:5d} d={d} kmax={max_kj:2d} rho={rho:.0e} sig={sigma:6.0e}] "
                f"Schur+Defl: {it_def:4d} it ({ms_def:5.1f}ms, r={res_def:.1e}) | "
                f"NoDefl: {it_nodef:4d} it ({ms_nodef:5.1f}ms) | "
                f"Veto-1c: {it_unr:4d} it ({ms_unr:5.1f}ms) | Spd={ms_unr/max(ms_def,1e-6):.2f}x{v1e_str}",
                flush=True,
            )
    return rows


def run_roofline_microbench(device: torch.device) -> List[Dict]:
    print("\n=== Part 2: A100 Native FP64 Roofline Microbenchmark ===", flush=True)
    rows = []
    for (n, d) in [(2000, 4), (10000, 8), (50000, 10)]:
        torch.manual_seed(42)
        X = torch.randn((n, d), dtype=torch.float64, device=device)
        Xi = torch.randn((n, d), dtype=torch.float64, device=device) * 0.2
        theta = torch.randn(n, dtype=torch.float64, device=device)

        # Warmup + benchmark Chunked FP64 DGEMM pricing (top_k_per_i=3, top_k_per_j=1)
        _ = price_cuts_dgemm_fp64(X, theta, Xi, top_k_per_i=3, top_k_per_j=1, block_i=4096, block_j=4096)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        n_rep = 3 if n <= 10000 else 2
        for _ in range(n_rep):
            mv_dgemm, ci_d, cj_d, _ = price_cuts_dgemm_fp64(X, theta, Xi, top_k_per_i=3, top_k_per_j=1, block_i=4096, block_j=4096)
        torch.cuda.synchronize(device)
        dgemm_3_1_ms = (time.perf_counter() - t0) * 1e3 / n_rep
        dgemm_vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

        # Also top_k_per_i=1, top_k_per_j=0 for apples-to-apples comparison with Triton top-1
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            mv_dgemm1, _, _, _ = price_cuts_dgemm_fp64(X, theta, Xi, top_k_per_i=1, top_k_per_j=0, block_i=4096, block_j=4096)
        torch.cuda.synchronize(device)
        dgemm_1_0_ms = (time.perf_counter() - t0) * 1e3 / n_rep

        # Triton SRAM-tiled FP64 fused pricing (top-2 per i + exact global sum_sq)
        triton_ms = None
        triton_vram_gb = None
        triton_err = None
        if HAS_TRITON:
            try:
                _ = price_cuts_triton_fp64(X, theta, Xi, top_k=2, symmetric_j=False)
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    mv_triton, _, _, _ = price_cuts_triton_fp64(X, theta, Xi, top_k=2, symmetric_j=False)
                torch.cuda.synchronize(device)
                triton_ms = (time.perf_counter() - t0) * 1e3 / n_rep
                triton_vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                triton_err = abs(mv_triton - mv_dgemm1)
            except Exception as e:
                print(f"[WARN] Triton pricing failed at ({n},{d}): {e}", flush=True)

        # SSN setup & matvec microbenchmark with realistic active set |J+| ~ 10*n
        m_act = min(10 * n, n * (n - 1))
        rng = torch.Generator(device=device)
        rng.manual_seed(123)
        act_i = torch.randint(0, n, (m_act,), generator=rng, device=device)
        act_j = (act_i + torch.randint(1, n, (m_act,), generator=rng, device=device)) % n
        W_aff = build_orthonormal_affine_basis(X)
        v = torch.randn(n, dtype=torch.float64, device=device)
        v_xi = torch.randn((n, d), dtype=torch.float64, device=device)

        # Warmup Schur setup + matvec
        op_s = SchurSSNOperator(X, act_i, act_j, sigma=1e3, rho=1e-5, tau_theta=1e4, tau_xi=1e4, use_deflation=True, W_aff=W_aff)
        _ = op_s.matvec(v)
        torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(3):
            op_s = SchurSSNOperator(X, act_i, act_j, sigma=1e3, rho=1e-5, tau_theta=1e4, tau_xi=1e4, use_deflation=True, W_aff=W_aff)
        torch.cuda.synchronize(device)
        schur_setup_ms = (time.perf_counter() - t0) * 1e3 / 3

        t0 = time.perf_counter()
        for _ in range(20):
            _ = op_s.matvec(v)
            _ = op_s.apply_precond(v)
        torch.cuda.synchronize(device)
        schur_mv_pre_ms = (time.perf_counter() - t0) * 1e3 / 20

        op_u = UnreducedSSNOperator(X, act_i, act_j, sigma=1e3, rho=1e-5, tau_theta=1e4, tau_xi=1e4)
        _ = op_u.matvec_pair(v, v_xi)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = op_u.matvec_pair(v, v_xi)
            _ = op_u.precond_pair(v, v_xi)
        torch.cuda.synchronize(device)
        unr_mv_pre_ms = (time.perf_counter() - t0) * 1e3 / 20

        flops_pricing = 2.0 * n * n * d
        rec = {
            "n": n, "d": d, "m_act": m_act,
            "dgemm_top3_1_ms": dgemm_3_1_ms,
            "dgemm_top1_0_ms": dgemm_1_0_ms,
            "dgemm_top1_tflops": (flops_pricing / (dgemm_1_0_ms * 1e-3)) / 1e12,
            "dgemm_peak_vram_gb": dgemm_vram_gb,
            "triton_top1_ms": triton_ms,
            "triton_top1_tflops": ((flops_pricing / (triton_ms * 1e-3)) / 1e12) if triton_ms else None,
            "triton_peak_vram_gb": triton_vram_gb,
            "triton_vs_dgemm_max_viol_err": triton_err,
            "schur_setup_ms": schur_setup_ms,
            "schur_matvec_precond_ms": schur_mv_pre_ms,
            "unreduced_matvec_precond_ms": unr_mv_pre_ms,
        }
        rows.append(rec)
        t_str = f"{triton_ms:.2f}ms ({rec['triton_top1_tflops']:.2f} TF, err={triton_err:.1e})" if triton_ms else "N/A"
        print(
            f"[n={n:5d} d={d:2d}] DGEMM(3,1)={dgemm_3_1_ms:.2f}ms DGEMM(1,0)={dgemm_1_0_ms:.2f}ms ({rec['dgemm_top1_tflops']:.2f} TF) | "
            f"Triton(1,0)={t_str} | SchurSetup={schur_setup_ms:.2f}ms SchurMV={schur_mv_pre_ms:.2f}ms UnrMV={unr_mv_pre_ms:.2f}ms",
            flush=True,
        )
    return rows


def run_first_end2end_probe(device: torch.device) -> List[Dict]:
    print("\n=== Part 3: First Same-A100 End-to-End Head-to-Head Probe (1e-6 Global KKT) ===", flush=True)
    X_cal, y_cal, cal_name = try_load_california_housing()
    problems = [
        ("syn_2k_d4_rho0", *make_synthetic_cnls(2000, 4, seed=101, cone="unconstrained"), 0.0, "unconstrained"),
        ("syn_10k_d8_rho1e5", *make_synthetic_cnls(10000, 8, seed=102, cone="unconstrained"), 1e-5, "unconstrained"),
        ("syn_10k_d6_monotone_rho0", *make_synthetic_cnls(10000, 6, seed=103, cone="monotone"), 0.0, "monotone"),
        (f"{cal_name}_rho1e5", X_cal, y_cal, 1e-5, "unconstrained"),
        (f"{cal_name}_rho0", X_cal, y_cal, 0.0, "unconstrained"),
    ]

    results = []
    for name, X_cpu, y_cpu, rho, cone in problems:
        n, d = X_cpu.shape
        X = X_cpu.to(device)
        y = y_cpu.to(device)
        print(f"\n--- Problem: {name} (n={n}, d={d}, rho={rho}, cone={cone}) ---", flush=True)

        base_cfg = dict(
            rho=rho, cone=cone, tol=1e-6,
            use_sigma_scaled_tau=True,
            sigma_init=10.0, sigma_max=1e5, sigma_growth=2.0,
            use_phase1_warmstart=True, phase1_iters_init=200, phase1_iters_round=80,
            use_pruning=True, prune_eps=5e-2, prune_min_age=3, prune_dual_gate=1e-4,
            top_k_per_i=4, top_k_per_j=2,
            max_cp_rounds=35, max_alm_iters_per_round=30, max_ssn_iters=14,
            pcg_max_iter=500, pricing_block=4096, init_knn=8, verbose=False,
        )

        def _pack(r):
            return {
                "wall_time_s": r["wall_time_s"],
                "t_pricing_s": r["t_pricing_s"],
                "peak_vram_gb": r["peak_vram_gb"],
                "cp_rounds": r["cp_rounds"],
                "final_active_edges": r["final_active_edges"],
                "certified_1e6": r["kkt"]["certified_1e6"],
                "max_viol_global": r["kkt"]["max_viol_global"],
                "kkt_active": r["kkt"]["kkt_active"],
                "kkt_global": r["kkt"]["kkt_global"],
                "p_obj": r["kkt"]["p_obj"],
                "mean_pcg_per_ssn": r.get("mean_pcg_per_ssn"),
                "max_pcg_per_ssn": r.get("max_pcg_per_ssn"),
                "total_ssn_iters": r.get("total_ssn_iters"),
                "total_pdhg_iters": r.get("total_pdhg_iters"),
                "timed_out": r.get("timed_out", False),
            }

        def _print_arm(label, d_arm):
            extra = (
                f"ssn={d_arm['total_ssn_iters']} mean_cg={d_arm['mean_pcg_per_ssn']:.1f} max_cg={d_arm['max_pcg_per_ssn']}"
                if d_arm["mean_pcg_per_ssn"] is not None
                else f"pdhg_it={d_arm['total_pdhg_iters']}"
            )
            to_tag = " [TIMEOUT]" if d_arm["timed_out"] else ""
            print(
                f"  {label}: t={d_arm['wall_time_s']:6.2f}s (price={d_arm['t_pricing_s']:.2f}s) "
                f"cert={str(d_arm['certified_1e6']):5s} kkt={d_arm['kkt_active']:.1e} "
                f"mv_g={d_arm['max_viol_global']:.1e} obj={d_arm['p_obj']:.6f} "
                f"rnd={d_arm['cp_rounds']:2d} |S|={d_arm['final_active_edges']:6d} {extra}{to_tag}",
                flush=True,
            )

        # Arm 1: SchurCNLS-GPU (with affine deflation)
        res_schur = solve_schur_cnls_gpu(X, y, SchurCNLSConfig(**base_cfg, use_deflation=True), time_limit_s=90.0)
        d_schur = _pack(res_schur)
        _print_arm("Schur+Defl  ", d_schur)

        # Arm 2: SchurCNLS-NoDefl (ablation)
        res_nodefl = solve_schur_cnls_gpu(X, y, SchurCNLSConfig(**base_cfg, use_deflation=False), time_limit_s=90.0)
        d_nodefl = _pack(res_nodefl)
        _print_arm("Schur-NoDefl", d_nodefl)

        # Arm 3: Veto-1c (Unreduced full n(d+1) Block-Jacobi SSN-CG)
        res_v1c = solve_veto1c_unreduced_ssn_gpu(X, y, SchurCNLSConfig(**base_cfg, use_deflation=False), time_limit_s=90.0)
        d_v1c = _pack(res_v1c)
        _print_arm("Veto-1c(Unr)", d_v1c)

        # Arm 4: Veto-1a (Tiled DGEMM + GPU Restarted PDHG)
        res_v1a = solve_veto1a_pdhg_gpu(X, y, SchurCNLSConfig(**base_cfg, use_deflation=False), max_pdhg_iters_per_round=15000, time_limit_s=90.0)
        d_v1a = _pack(res_v1a)
        _print_arm("Veto-1a(PDH)", d_v1a)

        # Arm 5: Veto-1a (Official CUDA PDHCG-CQP, P1-4)
        res_pdhcg = solve_veto1a_pdhcg_gpu(X, y, SchurCNLSConfig(**base_cfg, use_deflation=False), time_limit_s=90.0)
        d_pdhcg = _pack(res_pdhcg)
        _print_arm("Veto-1a(CQP)", d_pdhcg)

        row = {
            "problem": name, "n": n, "d": d, "rho": rho, "cone": cone,
            "schur_defl": d_schur,
            "schur_nodefl": d_nodefl,
            "veto1c_unreduced": d_v1c,
            "veto1a_pdhg": d_v1a,
            "veto1a_pdhcg_cqp": d_pdhcg,
            "speedup_vs_veto1c": res_v1c["wall_time_s"] / max(res_schur["wall_time_s"], 1e-6),
            "speedup_vs_veto1a_pdhg": res_v1a["wall_time_s"] / max(res_schur["wall_time_s"], 1e-6),
            "speedup_vs_veto1a_pdhcg": res_pdhcg["wall_time_s"] / max(res_schur["wall_time_s"], 1e-6),
            "speedup_vs_nodefl": res_nodefl["wall_time_s"] / max(res_schur["wall_time_s"], 1e-6),
        }
        results.append(row)
        print(
            f"  >> Speedups: vs PDHG={row['speedup_vs_veto1a_pdhg']:.2f}x | "
            f"vs PDHCG-CQP={row['speedup_vs_veto1a_pdhcg']:.2f}x | "
            f"vs Veto-1c={row['speedup_vs_veto1c']:.2f}x | vs NoDefl={row['speedup_vs_nodefl']:.2f}x",
            flush=True,
        )
    return results


def main():
    enforce_fp64_guard()
    assert torch.cuda.is_available(), "Phase 0b requires CUDA A100 GPU!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== Phase 0b on {gpu_name} (PyTorch {torch.__version__}, Triton={HAS_TRITON}) ===", flush=True)
    t_all0 = time.perf_counter()

    spectral = run_spectral_audit(device)
    roofline = run_roofline_microbench(device)
    probe = run_first_end2end_probe(device)

    total_s = time.perf_counter() - t_all0
    out_path = os.environ.get("PHASE0B_OUT", "phase0b_spectral_roofline_probe.json")
    payload = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "has_triton": HAS_TRITON,
        "total_wall_time_s": total_s,
        "total_gpuh": total_s / 3600.0,
        "spectral_audit": spectral,
        "roofline_microbench": roofline,
        "end2end_probe": probe,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Phase 0b results to {out_path} (total {total_s:.1f}s = {total_s/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
