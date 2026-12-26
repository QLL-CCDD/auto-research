#!/usr/bin/env python3
"""
AR107-10 RankOneSDP — Part 0 Hard-Stop Verification Suite (Checks 1, 2, 3, 4)
Strictly native IEEE-754 FP64 on A100-80GB + Fair Warmed 32-Core CPU C++/OpenMP.
Budget guard: <= 0.35 GPUh total.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from datasets_part0 import (
    load_autompg_p25,
    load_blogfeedback,
    load_communities_p100,
    load_ct_slices,
    load_diabetes_p64,
    load_superconductivity,
    make_synthetic_ar1,
)
from clarabel_sdp2 import (
    self_test_clarabel_psd_order,
    solve_clarabel_cutting_plane,
    solve_clarabel_sdp,
    solve_diagonal_perspective_lb,
    solve_primal_l0_heuristic,
)
from rankonesdp_solver import (
    NativeBackend,
    solve_rankonesdp,
    thin_qr_gram,
    verify_gpu_gradient_fd,
)
from rump_certificate import compute_rump_certificate


def atomic_write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def build_adversarial_3x3_batch(n_total: int = 100002, seed: int = 42) -> Tuple[np.ndarray, List[str]]:
    """
    Generate N=100,002 adversarial symmetric 3x3 FP64 matrices in 6 equal strata (16,667 each):
      0: Near-degenerate / clustered eigenvalues (gap 1e-14..1e-5)
      1: Exact & near rank-1 matrices (u u^T + eps * E)
      2: Extreme ill-conditioned matrices (kappa 1e6..1e12)
      3: Near-identity / triple-repeated eigenvalues (c I + eps * E)
      4: General indefinite with wide dynamic range (1e-8..1e8)
      5: perspective_Tij (Audit #84 P0-5 killer stratum: W - rho*T_ij near-rank-1 perspective cones!)
    """
    rng = np.random.default_rng(seed)
    n_each = n_total // 6
    blocks = []

    def random_orth(m: int) -> np.ndarray:
        G = rng.standard_normal((m, 3, 3))
        Q, _ = np.linalg.qr(G)
        return Q

    def pack6(M: np.ndarray) -> np.ndarray:
        M = 0.5 * (M + np.swapaxes(M, 1, 2))
        out = np.empty((M.shape[0], 6), dtype=np.float64)
        out[:, 0] = M[:, 0, 0]
        out[:, 1] = M[:, 0, 1]
        out[:, 2] = M[:, 0, 2]
        out[:, 3] = M[:, 1, 1]
        out[:, 4] = M[:, 1, 2]
        out[:, 5] = M[:, 2, 2]
        return out

    # Stratum 0: Near-degenerate / clustered eigenvalues
    Q0 = random_orth(n_each)
    base = rng.uniform(-5.0, 5.0, size=n_each)
    gaps = 10.0 ** rng.uniform(-14.0, -5.0, size=n_each)
    third = base + rng.choice([-1.0, 1.0], size=n_each) * rng.uniform(0.1, 5.0, size=n_each)
    L0 = np.stack([base, base + gaps, third], axis=1)
    blocks.append(pack6(np.einsum("nik,nk,njk->nij", Q0, L0, Q0)))

    # Stratum 1: Exact & near rank-1
    u = rng.standard_normal((n_each, 3))
    scale = 10.0 ** rng.uniform(-3.0, 3.0, size=(n_each, 1)) * rng.choice([-1.0, 1.0], size=(n_each, 1))
    M1 = scale[:, :, None] * (u[:, :, None] * u[:, None, :])
    eps1 = np.where(rng.random(n_each) < 0.3, 0.0, 10.0 ** rng.uniform(-15.0, -7.0, size=n_each))
    E1 = rng.standard_normal((n_each, 3, 3))
    E1 = 0.5 * (E1 + np.swapaxes(E1, 1, 2))
    blocks.append(pack6(M1 + (eps1 * np.abs(scale[:, 0]))[:, None, None] * E1))

    # Stratum 2: Extreme ill-conditioned (kappa 1e6..1e12)
    Q2 = random_orth(n_each)
    lmax = 10.0 ** rng.uniform(2.0, 6.0, size=n_each)
    lmid = 10.0 ** rng.uniform(-2.0, 2.0, size=n_each) * rng.choice([-1.0, 1.0], size=n_each)
    lmin = lmax * (10.0 ** rng.uniform(-12.0, -6.0, size=n_each)) * rng.choice([-1.0, 1.0], size=n_each)
    L2 = np.stack([lmin, lmid, lmax], axis=1)
    blocks.append(pack6(np.einsum("nik,nk,njk->nij", Q2, L2, Q2)))

    # Stratum 3: Triple-repeated / near-identity
    c3 = rng.uniform(-10.0, 10.0, size=n_each)
    eps3 = np.where(rng.random(n_each) < 0.2, 0.0, 10.0 ** rng.uniform(-15.0, -6.0, size=n_each))
    E3 = rng.standard_normal((n_each, 3, 3))
    E3 = 0.5 * (E3 + np.swapaxes(E3, 1, 2))
    blocks.append(pack6(c3[:, None, None] * np.eye(3)[None, :, :] + eps3[:, None, None] * E3))

    # Stratum 4: General indefinite wide dynamic range
    Q4 = random_orth(n_each)
    sc4 = 10.0 ** rng.uniform(-8.0, 8.0, size=(n_each, 1))
    L4 = rng.uniform(-2.0, 2.0, size=(n_each, 3)) * sc4
    blocks.append(pack6(np.einsum("nik,nk,njk->nij", Q4, L4, Q4)))

    # Stratum 5 (Audit #84 P0-5): perspective_Tij matrices W - rho * [[z_i+z_j, b_i, b_j], [b_i, B_ii, B_ij], [b_j, B_ij, B_jj]]
    w_ij = 10.0 ** rng.uniform(-6.0, 0.0, size=n_each)
    bi = rng.standard_normal(n_each) * np.sqrt(w_ij)
    bj = rng.standard_normal(n_each) * np.sqrt(w_ij)
    # Near rank-1 perspective + tiny positive residual v_i^T v_j
    vi = rng.standard_normal((n_each, 2)) * (10.0 ** rng.uniform(-6.0, -1.0, size=(n_each, 1)))
    vj = rng.standard_normal((n_each, 2)) * (10.0 ** rng.uniform(-6.0, -1.0, size=(n_each, 1)))
    Bii = (bi * bi) / np.maximum(w_ij, 1e-12) + np.sum(vi * vi, axis=1)
    Bjj = (bj * bj) / np.maximum(w_ij, 1e-12) + np.sum(vj * vj, axis=1)
    Bij = (bi * bj) / np.maximum(w_ij, 1e-12) + np.sum(vi * vj, axis=1)
    rho_s = 10.0 ** rng.uniform(0.0, 4.0, size=n_each)
    M5 = np.zeros((n_each, 3, 3), dtype=np.float64)
    M5[:, 0, 0] = -rho_s * w_ij
    M5[:, 0, 1] = M5[:, 1, 0] = -rho_s * bi
    M5[:, 0, 2] = M5[:, 2, 0] = -rho_s * bj
    M5[:, 1, 1] = -rho_s * Bii
    M5[:, 1, 2] = M5[:, 2, 1] = -rho_s * Bij
    M5[:, 2, 2] = -rho_s * Bjj
    # Add rank-1 dual W perturbation
    u5 = rng.standard_normal((n_each, 3))
    M5 += (10.0 ** rng.uniform(-2.0, 2.0, size=(n_each, 1, 1))) * (u5[:, :, None] * u5[:, None, :])
    blocks.append(pack6(M5))

    strata_names = ["clustered", "rank1", "ill_cond", "near_ident", "wide_indef", "perspective_Tij"]
    return np.ascontiguousarray(np.vstack(blocks), dtype=np.float64), strata_names


def run_check2_evd_benchmark(gpu: NativeBackend, cpu: NativeBackend) -> Dict:
    """Check 2 (P0-5): Branchless Pure 4-Sweep FP64 Cyclic Jacobi on 10^5 adversarial 3x3 (incl. perspective_Tij)."""
    print("\n=== CHECK 2 (P0-5): Branchless 4-Sweep FP64 Cyclic Jacobi EVD (10^5 Adversarial incl. perspective_Tij) ===", flush=True)
    A6, strata_names = build_adversarial_3x3_batch(100002, seed=42)
    N_acc = A6.shape[0]

    # GPU Cardano-Jacobi EVD
    ev_gpu = np.empty((N_acc, 3), dtype=np.float64)
    ec_gpu = np.empty((N_acc, 9), dtype=np.float64)
    psd_gpu = np.empty((N_acc, 6), dtype=np.float64)
    gpu.evd3x3(
        N_acc,
        A6.ctypes.data_as(ct.POINTER(ct.c_double)),
        ev_gpu.ctypes.data_as(ct.POINTER(ct.c_double)),
        ec_gpu.ctypes.data_as(ct.POINTER(ct.c_double)),
        psd_gpu.ctypes.data_as(ct.POINTER(ct.c_double)),
    )

    # Exact LAPACK dsyevd reference
    ev_ref = np.empty((N_acc, 3), dtype=np.float64)
    ec_ref = np.empty((N_acc, 9), dtype=np.float64)
    cpu.evd3x3_lapack(
        N_acc,
        A6.ctypes.data_as(ct.POINTER(ct.c_double)),
        ev_ref.ctypes.data_as(ct.POINTER(ct.c_double)),
        ec_ref.ctypes.data_as(ct.POINTER(ct.c_double)),
    )

    # Compute exact Frobenius norms of A
    normA = np.sqrt(
        A6[:, 0] ** 2 + A6[:, 3] ** 2 + A6[:, 5] ** 2
        + 2.0 * (A6[:, 1] ** 2 + A6[:, 2] ** 2 + A6[:, 4] ** 2)
    )
    denom = np.maximum(normA, 1e-30)

    # 1) Relative eigenvalue error vs LAPACK dsyevd
    eig_rel_err = np.linalg.norm(ev_gpu - ev_ref, axis=1) / denom

    # 2) Reconstruction error ||V diag(lam) V^T - A||_F / ||A||_F
    # V col-major: col k is ec_gpu[:, 3k:3k+3] -> shape (N, 3, 3) with V[:, row, col]
    V_gpu = ec_gpu.reshape(N_acc, 3, 3).transpose(0, 2, 1)  # (N, row, col)
    A_rec = np.einsum("nik,nk,njk->nij", V_gpu, ev_gpu, V_gpu)
    A_full = np.zeros((N_acc, 3, 3), dtype=np.float64)
    A_full[:, 0, 0] = A6[:, 0]; A_full[:, 0, 1] = A_full[:, 1, 0] = A6[:, 1]
    A_full[:, 0, 2] = A_full[:, 2, 0] = A6[:, 2]; A_full[:, 1, 1] = A6[:, 3]
    A_full[:, 1, 2] = A_full[:, 2, 1] = A6[:, 4]; A_full[:, 2, 2] = A6[:, 5]
    rec_rel_err = np.linalg.norm(A_rec - A_full, axis=(1, 2)) / denom

    # 3) Orthogonality error ||V^T V - I||_F
    VtV = np.einsum("nji,njk->nik", V_gpu, V_gpu)
    orth_err = np.linalg.norm(VtV - np.eye(3)[None, :, :], axis=(1, 2))

    # 4) PSD projection error vs LAPACK dsyevd
    V_ref = ec_ref.reshape(N_acc, 3, 3).transpose(0, 2, 1)
    P_ref = np.einsum("nik,nk,njk->nij", V_ref, np.maximum(ev_ref, 0.0), V_ref)
    P_gpu = np.zeros((N_acc, 3, 3), dtype=np.float64)
    P_gpu[:, 0, 0] = psd_gpu[:, 0]; P_gpu[:, 0, 1] = P_gpu[:, 1, 0] = psd_gpu[:, 1]
    P_gpu[:, 0, 2] = P_gpu[:, 2, 0] = psd_gpu[:, 2]; P_gpu[:, 1, 1] = psd_gpu[:, 3]
    P_gpu[:, 1, 2] = P_gpu[:, 2, 1] = psd_gpu[:, 4]; P_gpu[:, 2, 2] = psd_gpu[:, 5]
    psd_rel_err = np.linalg.norm(P_gpu - P_ref, axis=(1, 2)) / denom

    n_each = N_acc // len(strata_names)
    per_stratum = {}
    for s_idx, s_name in enumerate(strata_names):
        sl = slice(s_idx * n_each, (s_idx + 1) * n_each)
        s_max = float(max(np.max(eig_rel_err[sl]), np.max(rec_rel_err[sl]), np.max(orth_err[sl]), np.max(psd_rel_err[sl])))
        n_fail = int(np.sum(np.maximum.reduce([eig_rel_err[sl], rec_rel_err[sl], orth_err[sl], psd_rel_err[sl]]) >= 1e-13))
        per_stratum[s_name] = {
            "max_eig_rel_err": float(np.max(eig_rel_err[sl])),
            "max_rec_rel_err": float(np.max(rec_rel_err[sl])),
            "max_orth_err": float(np.max(orth_err[sl])),
            "max_psd_rel_err": float(np.max(psd_rel_err[sl])),
            "max_overall": s_max,
            "n_fail_1e_13": n_fail,
        }

    # Throughput benchmark vs cusolverDnDsyevjBatched on A100
    throughput = []
    for N_bench in (100000, 500000, 1000000):
        A_b = np.tile(A6, (N_bench // N_acc + 1, 1))
        A_b = np.ascontiguousarray(A_b[:N_bench], dtype=np.float64)
        ms_evd = ct.c_double(0.0)
        ms_proj = ct.c_double(0.0)
        ms_cs = ct.c_double(0.0)
        gpu.bench_evd(
            N_bench,
            A_b.ctypes.data_as(ct.POINTER(ct.c_double)),
            5, 20,
            ct.byref(ms_evd), ct.byref(ms_proj), ct.byref(ms_cs),
        )
        evd_ms = float(ms_evd.value)
        proj_ms = float(ms_proj.value)
        cs_ms = float(ms_cs.value)
        rec = {
            "N": int(N_bench),
            "cardano_jacobi_evd_ms": evd_ms,
            "cardano_jacobi_proj_ms": proj_ms,
            "cusolver_dsyevj_ms": cs_ms,
            "speedup_evd_vs_cusolver": float(cs_ms / max(evd_ms, 1e-9)),
            "speedup_proj_vs_cusolver": float(cs_ms / max(proj_ms, 1e-9)),
            "proj_M_cones_per_s": float((N_bench / 1e6) / (proj_ms / 1e3)),
        }
        throughput.append(rec)
        print(
            f"  [N={N_bench:>7d}] Cardano-Jacobi EVD={evd_ms:.3f}ms, Proj={proj_ms:.3f}ms, "
            f"cuSOLVER={cs_ms:.3f}ms -> speedup EVD={rec['speedup_evd_vs_cusolver']:.2f}x, "
            f"Proj={rec['speedup_proj_vs_cusolver']:.2f}x",
            flush=True,
        )

    max_err_all = float(max(np.max(eig_rel_err), np.max(rec_rel_err), np.max(orth_err), np.max(psd_rel_err)))
    res = {
        "n_adversarial": int(N_acc),
        "max_eig_rel_err": float(np.max(eig_rel_err)),
        "max_rec_rel_err": float(np.max(rec_rel_err)),
        "max_orth_err": float(np.max(orth_err)),
        "max_psd_rel_err": float(np.max(psd_rel_err)),
        "max_overall_err": max_err_all,
        "pass_accuracy_1e_13": bool(max_err_all < 1e-13),
        "per_stratum": per_stratum,
        "throughput": throughput,
        "pass_speedup_3x": bool(all(r["speedup_evd_vs_cusolver"] >= 3.0 for r in throughput)),
    }
    print(f"  Accuracy max_overall_err = {max_err_all:.3e} (PASS < 1e-13: {res['pass_accuracy_1e_13']})", flush=True)
    return res


def run_check1_and_check3(
    data_dir: Path, gpu: NativeBackend, clarabel_cache: Dict | None = None
) -> Tuple[Dict, Dict]:
    """
    Check 1: Exact algebraic equivalence (kink-free w_ij vs original 1901.10334 sdp2) < 1e-8
             + RankOneSDP GPU parity vs Clarabel sdp2.
    Check 3: Stress-test Dual SDD Polishing + Hybrid Radial/Shift Rump FP64 Cholesky
             on real ill-conditioned & lambda=0 instances (including Superconductivity).
    """
    print("\n=== CHECK 1 & CHECK 3: Clarabel sdp2 Exactness & Rump Certificate Stress Test ===", flush=True)
    self_test_clarabel_psd_order()
    clarabel_cache = clarabel_cache or {}

    X_am, y_am, m_am = load_autompg_p25(data_dir)
    X_di, y_di, m_di = load_diabetes_p64()
    X_cm, y_cm, m_cm = load_communities_p100(data_dir)
    X_sc, y_sc, m_sc = load_superconductivity(data_dir, target_p=81)
    X_s50, y_s50, m_s50 = make_synthetic_ar1(p=50, n=100, rho=0.90, k_true=8, snr=5.0, seed=42)
    X_s1, y_s1, m_s1 = make_synthetic_ar1(p=100, n=200, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_s2, y_s2, m_s2 = make_synthetic_ar1(p=100, n=200, rho=0.95, k_true=10, snr=5.0, seed=42)

    instances = [
        ("autompg_p25_lam0", X_am, y_am, m_am, 5, 0.0, True),
        ("syn_ar1_p50_rho0.90_lam0", X_s50, y_s50, m_s50, 8, 0.0, True),
        ("diabetes_p64_lam0", X_di, y_di, m_di, 8, 0.0, True),
        ("diabetes_p64_lam5e-3", X_di, y_di, m_di, 8, 0.005, True),
        ("superconduct_p81_lam0", X_sc, y_sc, m_sc, 10, 0.0, False),
        ("superconduct_p81_lam5e-3", X_sc, y_sc, m_sc, 10, 0.005, False),
        ("communities_p99_lam0", X_cm, y_cm, m_cm, 10, 0.0, True),
        ("communities_p99_lam5e-3", X_cm, y_cm, m_cm, 10, 0.005, False),
        ("syn_ar1_p100_rho0.90_lam0", X_s1, y_s1, m_s1, 10, 0.0, True),
        ("syn_ar1_p100_rho0.95_lam5e-3", X_s2, y_s2, m_s2, 10, 0.005, False),
    ]

    check1_rows = []
    check3_rows = []
    all_sound = True

    for name, X, y, meta, k, lam, do_algebraic_orig in instances:
        p = X.shape[1]
        Q, R_X = thin_qr_gram(X, lam=lam)
        c = np.ascontiguousarray(X.T @ y, dtype=np.float64)
        y0 = float(y @ y)
        eigs = np.linalg.eigvalsh(Q)
        lam_min_Q = float(eigs[0])
        kappa_Q = float(eigs[-1] / max(lam_min_Q, 1e-16)) if lam_min_Q > 0 else float("inf")

        # 1) Load cached Clarabel reference (computed off-GPU by run_clarabel_refs.py) or solve inline if small
        cl_rec = clarabel_cache.get(name)
        if cl_rec is not None:
            opt_sdp2 = cl_rec["clarabel_sdp2_kinkfree"]
            alg_diff = cl_rec["algebraic_diff_orig_vs_kinkfree"]
            cl_orig_val = cl_rec["clarabel_sdp2_orig"]
            cl_sdp1_val = cl_rec["clarabel_sdp1"]
            diag_lb = cl_rec["diag_persp_lb"]
            ub0 = cl_rec["primal_ub0"]
            cl_solve_s = cl_rec["clarabel_solve_s"]
            cl_rump_lb = cl_rec["clarabel_dual_rump_lb"]
            sound_clarabel = bool(cl_rec["clarabel_dual_rump_sound"])
            cl_status = cl_rec.get("clarabel_status", "Solved")
            cl_cp_rec = cl_rec.get("clarabel_cutting_plane")
        else:
            sol_kf = solve_clarabel_sdp(Q, c, y0, k, formulation="sdp2_kinkfree", tol=1e-9, time_limit=120.0)
            opt_sdp2 = sol_kf["obj_val"]
            cl_status = sol_kf["status"]
            cl_solve_s = sol_kf["solve_time_s"]
            if do_algebraic_orig and p <= 64:
                sol_orig = solve_clarabel_sdp(Q, c, y0, k, formulation="sdp2_orig", tol=1e-9, time_limit=120.0)
                cl_orig_val = sol_orig["obj_val"]
                alg_diff = abs(cl_orig_val - opt_sdp2)
            else:
                cl_orig_val = None
                alg_diff = None
            sol_sdp1 = solve_clarabel_sdp(Q, c, y0, k, formulation="sdp1", tol=1e-10)
            cl_sdp1_val = sol_sdp1["obj_val"]
            diag_lb = solve_diagonal_perspective_lb(X, y, lam, k)["lb"]
            ub0 = solve_primal_l0_heuristic(Q, c, y0, k, beta_hint=sol_kf["beta"], z_hint=sol_kf["z"])["ub"]
            cert_cl = compute_rump_certificate(
                Q, c, y0, k, sol_kf["Y"], sol_kf["W"], sol_kf["theta"], sol_kf["nu"],
                sol_kf["pairs"], xi=sol_kf["xi"], lam=lam, mu=0.0, ub0=ub0,
                do_polish=True, polish_steps=10, use_gpu=True,
            )
            cl_rump_lb = cert_cl["lb_cert"]
            sound_clarabel = bool(cert_cl["certified"] and cl_rump_lb <= opt_sdp2 + 1e-8 and cl_rump_lb <= ub0 + 1e-12)
            cl_cp_rec = None

        # 2) Solve with RankOneSDP GPU FP64 (P0-3/4/5)
        ro = solve_rankonesdp(
            Q, c, y0, k, gpu, lam=lam, mu=0.0, R_X=R_X, mode="dynamic",
            r_init=min(20, p), r_max=min(64, p),
            max_outer=70, inner_lbfgs_iters=80,
            rho_init=2.0, rho_max=1e5,
            eps_in=1e-5, eps_out=5e-5, eps_zero=1e-9,
            max_add_per_round=2 * p, max_active_pairs=min(12 * p, p * (p - 1) // 2),
            ub0=ub0, certify=False, seed=42, tol_pfeas=1e-6,
        )

        # 3) Compare Unpolished Radial vs Polished Golden-Section Hybrid Rump Cholesky on RankOneSDP duals
        cert_unpol = compute_rump_certificate(
            Q, c, y0, k, ro["Y_orig"], ro["W_orig"], ro["theta_orig"], ro["nu_orig"],
            ro["pairs"], xi=ro["xi_orig"], lam=lam, mu=0.0, ub0=ub0,
            do_polish=False, use_gpu=True,
        )
        cert_pol = compute_rump_certificate(
            Q, c, y0, k, ro["Y_orig"], ro["W_orig"], ro["theta_orig"], ro["nu_orig"],
            ro["pairs"], xi=ro["xi_orig"], lam=lam, mu=0.0, ub0=ub0,
            do_polish=True, polish_steps=25, use_gpu=True,
        )

        # Soundness check: LB_cert MUST be <= OPT_sdp2 + 1e-7 (if Clarabel Solved) AND <= UB_0
        cl_exact = cl_status in ("Solved", "AlmostSolved")
        sound_ro_unpol = bool(cert_unpol["certified"] and cert_unpol["lb_cert"] <= ub0 + 1e-12 and (not cl_exact or cert_unpol["lb_cert"] <= opt_sdp2 + 1e-7))
        sound_ro_pol = bool(cert_pol["certified"] and cert_pol["lb_cert"] <= ub0 + 1e-12 and (not cl_exact or cert_pol["lb_cert"] <= opt_sdp2 + 1e-7))
        if not sound_ro_pol or (cl_exact and not sound_clarabel):
            all_sound = False

        denom_opt = max(abs(opt_sdp2), 1e-8)
        ro_primal_err = abs(ro["primal_obj"] - opt_sdp2) / denom_opt if cl_exact else None
        cert_pol_rel_gap = (opt_sdp2 - cert_pol["lb_cert"]) / denom_opt if cl_exact else None
        cert_unpol_rel_gap = (opt_sdp2 - cert_unpol["lb_cert"]) / denom_opt if cl_exact else None
        diag_gap = max(ub0 - diag_lb, 1e-12)
        sdp1_gap = max(ub0 - cl_sdp1_val, 1e-12)
        sdp2_gap_closure_vs_diag_pct = 100.0 * (cert_pol["lb_cert"] - diag_lb) / diag_gap
        sdp2_gap_closure_vs_sdp1_pct = 100.0 * (cert_pol["lb_cert"] - cl_sdp1_val) / sdp1_gap

        row1 = {
            "instance": name,
            "n": meta["n"], "p": p, "k": k, "lam": lam,
            "lam_min_Q": lam_min_Q, "kappa_Q": kappa_Q,
            "clarabel_status": cl_status,
            "clarabel_sdp2_orig": cl_orig_val,
            "clarabel_sdp2_kinkfree": opt_sdp2,
            "algebraic_diff_orig_vs_kinkfree": alg_diff,
            "clarabel_sdp1": cl_sdp1_val,
            "clarabel_cutting_plane": cl_cp_rec,
            "diag_persp_lb": diag_lb,
            "primal_ub0": ub0,
            "clarabel_solve_s": cl_solve_s,
            "rankonesdp_primal_obj": ro["primal_obj"],
            "rankonesdp_rel_err_vs_clarabel": ro_primal_err,
            "rankonesdp_lb_cert": cert_pol["lb_cert"],
            "rankonesdp_cert_rel_gap_to_sdp2": cert_pol_rel_gap,
            "rankonesdp_opt_s": ro["opt_time_s"],
            "rankonesdp_active_pair_frac": ro["active_pair_frac"],
            "rankonesdp_final_rank": ro["final_rank"],
            "gap_closure_vs_diag_persp_pct": sdp2_gap_closure_vs_diag_pct,
            "gap_closure_vs_sdp1_pct": sdp2_gap_closure_vs_sdp1_pct,
            "sound": sound_ro_pol,
        }
        check1_rows.append(row1)

        row3 = {
            "instance": name,
            "p": p, "lam": lam, "lam_min_Q": lam_min_Q, "kappa_Q": kappa_Q,
            "clarabel_status": cl_status,
            "opt_sdp2": opt_sdp2, "sdp1": cl_sdp1_val, "diag_persp_lb": diag_lb, "ub0": ub0,
            "clarabel_dual_rump_lb": cl_rump_lb,
            "clarabel_dual_rump_gap": (opt_sdp2 - cl_rump_lb) / denom_opt if cl_exact else None,
            "clarabel_dual_sound": sound_clarabel,
            "unpolished_boundary_naive_lb": cert_unpol["lb_radial_boundary_naive"],
            "unpolished_lb_radial": cert_unpol["lb_radial"],
            "unpolished_lb_cert": cert_unpol["lb_cert"],
            "unpolished_alpha": cert_unpol["alpha"],
            "unpolished_rel_gap_to_sdp2": cert_unpol_rel_gap,
            "unpolished_sound": sound_ro_unpol,
            "polished_boundary_naive_lb": cert_pol["lb_radial_boundary_naive"],
            "polished_lb_radial": cert_pol["lb_radial"],
            "polished_lb_shift": cert_pol["lb_shift"],
            "polished_lb_cert": cert_pol["lb_cert"],
            "polished_route": cert_pol["route_used"],
            "polished_alpha": cert_pol["alpha"],
            "polished_delta_shift": cert_pol["delta_shift"],
            "polished_steps": cert_pol["polish"]["polish_steps"],
            "polished_rel_gap_to_sdp2": cert_pol_rel_gap,
            "polished_cert_time_s": cert_pol["cert_time_s"],
            "polished_sound": sound_ro_pol,
        }
        check3_rows.append(row3)

        alg_str = f"{alg_diff:.2e}" if alg_diff is not None else "n/a"
        gap_str = f"{cert_pol_rel_gap*100:.3f}%" if cert_pol_rel_gap is not None else "n/a"
        print(
            f"  [{name:28s}] kappa={kappa_Q:.1e} cl={cl_status} alg_diff={alg_str} | "
            f"OPT={opt_sdp2:.6f} RO_p={ro['primal_obj']:.6f} | "
            f"LB_bndry={cert_unpol['lb_radial_boundary_naive']} -> "
            f"LB_pol={cert_pol['lb_cert']:.6f}(a={cert_pol['alpha']:.4f},{cert_pol['route_used']},gap={gap_str}) | "
            f"close_diag={sdp2_gap_closure_vs_diag_pct:.1f}% close_sdp1={sdp2_gap_closure_vs_sdp1_pct:.1f}% sound={sound_ro_pol}",
            flush=True,
        )

    alg_diffs = [r["algebraic_diff_orig_vs_kinkfree"] for r in check1_rows if r["algebraic_diff_orig_vs_kinkfree"] is not None]
    max_alg_diff = max(alg_diffs) if alg_diffs else None
    pol_gaps = [r["polished_rel_gap_to_sdp2"] for r in check3_rows if r["polished_rel_gap_to_sdp2"] is not None]
    check1 = {
        "rows": check1_rows,
        "max_algebraic_diff": float(max_alg_diff) if max_alg_diff is not None else None,
        "pass_algebraic_1e_8": bool(max_alg_diff is not None and max_alg_diff < 1e-8),
        "all_sound": all_sound,
    }
    check3 = {
        "rows": check3_rows,
        "all_sound": all_sound,
        "max_polished_rel_gap": float(max(pol_gaps)) if pol_gaps else None,
    }
    return check1, check3


def run_check4_active_pair_and_cpu_duel(
    data_dir: Path, gpu: NativeBackend | None, cpu: NativeBackend | None,
    run_gpu_arms: bool = True, run_cpu_arms: bool = True,
    existing_rows: List[Dict] | None = None,
    save_cb=None,
) -> Dict:
    """
    Check 4: Anti-TreeBary/SchurCNLS Active-Pair & Outer-Shock Hard Stop Gate
    Head-to-head on synthetic p in {200, 500, 1000} (rho=0.90/0.95) and real
    BlogFeedback, CT Slices, Superconductivity-500:
      - Ours (Hysteresis Dynamic Screening + BM-ALM, GPU FP64)
      - Full-Pair 3x3 GPU ALM (no screening)
      - Static Top-K |Corr_ij| GPU ALM
      - Fair Warmed 32-Core CPU C++/OpenMP Steelman (exact same dynamic algorithm!)
      - Diagonal perspective (GPUBnB / L0BnB) & standalone sdp1 reference
    Supports --gpu-only (fast <90s GPU slot!) and --cpu32-only (0-GPUh CPU merge!).
    """
    print(f"\n=== CHECK 4: Active-Pair Screening, Outer-Shock & 32-Core CPU Duel (gpu={run_gpu_arms}, cpu32={run_cpu_arms}) ===", flush=True)

    # Warm up active backend(s) before any wall-clock timing!
    Xw, yw, _ = make_synthetic_ar1(p=120, n=240, rho=0.90, seed=1)
    Qw = np.ascontiguousarray(Xw.T @ Xw + 0.01 * np.eye(120), dtype=np.float64)
    cw = np.ascontiguousarray(Xw.T @ yw, dtype=np.float64)
    if run_gpu_arms and gpu is not None:
        _ = solve_rankonesdp(Qw, cw, float(yw @ yw), 10, gpu, lam=0.01, mode="dynamic", max_outer=6, inner_lbfgs_iters=20, certify=False)
    if run_cpu_arms and cpu is not None:
        _ = solve_rankonesdp(Qw, cw, float(yw @ yw), 10, cpu, lam=0.01, mode="dynamic", max_outer=6, inner_lbfgs_iters=20, n_cpu_threads=32, certify=False)
    print("  [Warmup complete]", flush=True)

    X_bf, y_bf, m_bf = load_blogfeedback(data_dir)
    X_ct, y_ct, m_ct = load_ct_slices(data_dir)
    X_sc5, y_sc5, m_sc5 = load_superconductivity(data_dir, target_p=500)
    X_200, y_200, m_200 = make_synthetic_ar1(p=200, n=400, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_500, y_500, m_500 = make_synthetic_ar1(p=500, n=1000, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_500_r95, y_500_r95, m_500_r95 = make_synthetic_ar1(p=500, n=1000, rho=0.95, k_true=10, snr=5.0, seed=42)
    X_1000, y_1000, m_1000 = make_synthetic_ar1(p=1000, n=2000, rho=0.90, k_true=15, snr=5.0, seed=42)

    benchmarks = [
        ("syn_p200_rho0.90_lam0", X_200, y_200, m_200, 10, 0.0, True, True),
        ("syn_p500_rho0.90_lam0", X_500, y_500, m_500, 10, 0.0, True, True),
        ("syn_p500_rho0.95_lam1e-2", X_500_r95, y_500_r95, m_500_r95, 10, 0.01, True, True),
        ("syn_p1000_rho0.90_lam1e-2", X_1000, y_1000, m_1000, 15, 0.01, False, True),
        ("blogfeedback_lam1e-2", X_bf, y_bf, m_bf, 15, 0.01, True, True),
        ("ct_slices_lam1e-2", X_ct, y_ct, m_ct, 15, 0.01, True, True),
        ("superconduct_p500_lam1e-2", X_sc5, y_sc5, m_sc5, 15, 0.01, True, True),
    ]

    existing_by_name = {r["instance"]: r for r in (existing_rows or [])}
    rows = []
    for name, X, y, meta, k, lam, do_fp, do_cpu in benchmarks:
        p = X.shape[1]
        Q, R_X = thin_qr_gram(X, lam=lam)
        c = np.ascontiguousarray(X.T @ y, dtype=np.float64)
        y0 = float(y @ y)
        eigs = np.linalg.eigvalsh(Q)
        kappa_Q = float(eigs[-1] / max(eigs[0], 1e-16)) if eigs[0] > 0 else float("inf")

        prev = existing_by_name.get(name, {})
        diag_lb = prev.get("diag_persp_lb")
        if diag_lb is None:
            diag_lb = solve_diagonal_perspective_lb(X, y, lam, k)["lb"]
        ub0 = prev.get("ub_best")
        if ub0 is None:
            ub0 = solve_primal_l0_heuristic(Q, c, y0, k)["ub"]

        # P0-3 rate-limited budgets: B <= 2p per round, hard cap |E_act| <= 12p; 48 outer rounds for tight KKT polish
        common_kw = dict(
            lam=lam, mu=0.0, R_X=R_X,
            r_init=16, r_max=64,
            max_outer=48, inner_lbfgs_iters=60,
            rho_init=2.0, rho_max=5e4,
            eps_in=2e-4, eps_out=8e-4, eps_zero=1e-7,
            max_add_per_round=2 * p,
            ub0=ub0, certify=True, cert_polish=True, seed=42, tol_pfeas=3e-5,
        )

        def pack_arm(res: Dict | None, ub_ref: float) -> Dict | None:
            if res is None:
                return None
            lb = res["cert"]["lb_cert"] if res["cert"] else None
            sound = bool(res["cert"]["certified"] and lb <= ub_ref + 1e-10) if lb is not None else False
            return {
                "opt_time_s": res["opt_time_s"],
                "cert_time_s": res["cert"]["cert_time_s"] if res["cert"] else 0.0,
                "total_time_s": res["total_time_s"],
                "screen_time_s": res["screen_time_s"],
                "outer_iters": res["outer_iters"],
                "total_lbfgs_iters": res["total_lbfgs_iters"],
                "final_pfeas": res["final_pfeas"],
                "final_rank": res["final_rank"],
                "max_rank": res["max_rank"],
                "escape_events": res["escape_events"],
                "final_E_act": res["final_E_act"],
                "max_E_act": res["max_E_act"],
                "active_pair_frac": res["active_pair_frac"],
                "max_active_pair_frac": res["max_active_pair_frac"],
                "outer_shocks": res["outer_shocks"],
                "primal_obj": res["primal_obj"],
                "lb_cert": lb,
                "cert_route": res["cert"]["route_used"] if res["cert"] else None,
                "cert_alpha": res["cert"]["alpha"] if res["cert"] else None,
                "sound": sound,
                "certified_gap_pct": float(100.0 * (ub_ref - lb) / max(ub_ref, 1e-12)) if lb is not None else None,
            }

        ub_best = ub0
        if run_gpu_arms and gpu is not None:
            r_sdp1 = solve_rankonesdp(Q, c, y0, k, gpu, mode="sdp1", **common_kw)
            r_dyn = solve_rankonesdp(Q, c, y0, k, gpu, mode="dynamic", **common_kw)
            primal_ro = solve_primal_l0_heuristic(Q, c, y0, k, beta_hint=r_dyn["beta"], z_hint=r_dyn["z"])
            ub_best = min(ub0, primal_ro["ub"])
            k_stat = max(r_dyn["final_E_act"], 2 * p)
            r_stat = solve_rankonesdp(Q, c, y0, k, gpu, mode="static_q", static_k=k_stat, **common_kw)
            r_fp = solve_rankonesdp(Q, c, y0, k, gpu, mode="full_pair", **common_kw) if do_fp else None
            p_sdp1 = pack_arm(r_sdp1, ub_best)
            p_dyn = pack_arm(r_dyn, ub_best)
            p_stat = pack_arm(r_stat, ub_best)
            p_fp = pack_arm(r_fp, ub_best)
        else:
            p_sdp1 = prev.get("sdp1")
            p_dyn = prev.get("ours_dynamic_gpu")
            p_stat = prev.get("static_q_gpu")
            p_fp = prev.get("full_pair_gpu")

        if run_cpu_arms and cpu is not None and do_cpu:
            r_cpu = solve_rankonesdp(Q, c, y0, k, cpu, mode="dynamic", n_cpu_threads=32, **common_kw)
            p_cpu = pack_arm(r_cpu, ub_best)
        else:
            p_cpu = prev.get("cpu32_dynamic")

        sp_vs_fp = float(p_fp["opt_time_s"] / max(p_dyn["opt_time_s"], 1e-9)) if (p_fp and p_dyn) else None
        sp_vs_cpu = float(p_cpu["opt_time_s"] / max(p_dyn["opt_time_s"], 1e-9)) if (p_cpu and p_dyn) else None
        sp_vs_cpu_tot = float(p_cpu["total_time_s"] / max(p_dyn["total_time_s"], 1e-9)) if (p_cpu and p_dyn) else None
        diag_gap = max(ub_best - diag_lb, 1e-12)
        gap_closure_vs_diag_pct = float(100.0 * (p_dyn["lb_cert"] - diag_lb) / diag_gap) if p_dyn else None
        sdp1_gap = max(ub_best - p_sdp1["lb_cert"], 1e-12) if p_sdp1 else 1e-12
        gap_closure_vs_sdp1_pct = float(100.0 * (p_dyn["lb_cert"] - p_sdp1["lb_cert"]) / sdp1_gap) if (p_dyn and p_sdp1) else None

        row = {
            "instance": name,
            "n": meta["n"], "p": p, "k": k, "lam": lam, "kappa_Q": kappa_Q,
            "total_pairs": int(p * (p - 1) // 2),
            "diag_persp_lb": diag_lb,
            "ub_best": ub_best,
            "sdp1": p_sdp1,
            "ours_dynamic_gpu": p_dyn,
            "full_pair_gpu": p_fp,
            "static_q_gpu": p_stat,
            "cpu32_dynamic": p_cpu,
            "speedup_ours_vs_full_pair_opt": sp_vs_fp,
            "speedup_ours_vs_cpu32_opt": sp_vs_cpu,
            "speedup_ours_vs_cpu32_total": sp_vs_cpu_tot,
            "gap_closure_vs_diag_persp_pct": gap_closure_vs_diag_pct,
            "gap_closure_vs_sdp1_pct": gap_closure_vs_sdp1_pct,
        }
        rows.append(row)
        if save_cb is not None:
            save_cb(rows)
        fp_s = f"{p_fp['opt_time_s']:.2f}s ({sp_vs_fp:.2f}x)" if (p_fp and sp_vs_fp) else "timeout(>380s)"
        cpu_s = f"{p_cpu['opt_time_s']:.2f}s ({sp_vs_cpu:.2f}x)" if (p_cpu and sp_vs_cpu) else (f"{p_cpu['opt_time_s']:.2f}s" if p_cpu else "pending")
        if p_dyn:
            print(
                f"  [{name:25s}] p={p:4d} |E_act|={p_dyn['final_E_act']:6d} ({p_dyn['active_pair_frac']*100:5.2f}%, max={p_dyn['max_active_pair_frac']*100:5.2f}%) "
                f"r*={p_dyn['final_rank']:2d} shocks={p_dyn['outer_shocks']} | "
                f"GPU_dyn={p_dyn['opt_time_s']:.2f}s vs FP={fp_s} vs CPU32={cpu_s} | "
                f"LB_dyn={p_dyn['lb_cert']:.5f} LB_fp={p_fp['lb_cert'] if p_fp else 0:.5f} LB_stat={p_stat['lb_cert'] if p_stat else 0:.5f} "
                f"LB_sdp1={p_sdp1['lb_cert'] if p_sdp1 else 0:.5f} LB_diag={diag_lb:.5f} UB={ub_best:.5f}",
                flush=True,
            )
        elif p_cpu:
            print(f"  [{name:25s}] CPU32_dyn={p_cpu['opt_time_s']:.2f}s (tot={p_cpu['total_time_s']:.2f}s) LB_cpu={p_cpu['lb_cert']:.5f}", flush=True)

    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--lib-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--checks", type=str, default="1,2,3,4")
    ap.add_argument("--clarabel-cache", type=str, default="")
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--cpu32-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    data_dir = Path(args.data_dir)
    lib_dir = Path(args.lib_dir)
    out_path = Path(args.out)
    want = set(args.checks.split(","))
    cl_cache = {}
    if args.clarabel_cache and Path(args.clarabel_cache).exists():
        cl_cache = json.loads(Path(args.clarabel_cache).read_text(encoding="utf-8"))

    gpu = None if args.cpu32_only else NativeBackend(lib_dir / "libRankOneSDP_gpu.so", is_gpu=True)
    cpu = NativeBackend(lib_dir / "libRankOneSDP_cpu.so", is_gpu=False)

    report: Dict = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    if gpu is not None:
        grad_fd_err = verify_gpu_gradient_fd(gpu, seed=42)
        print(f"[Pre-flight] GPU analytical vs finite-difference gradient max error = {grad_fd_err:.3e}", flush=True)
        assert grad_fd_err < 1e-7, f"GPU gradient FD verification FAILED: {grad_fd_err}"
        report["gpu_grad_fd_max_err"] = grad_fd_err

    report.update({
        "idea_id": "AR107-10",
        "stage": "part0_hard_stop_gate",
        "probe_seed": 42,
        "precision": "native_IEEE754_FP64",
    })

    if "2" in want and gpu is not None:
        report["check2_evd3x3"] = run_check2_evd_benchmark(gpu, cpu)
        atomic_write_json(out_path, report)

    if ("1" in want or "3" in want) and gpu is not None:
        c1, c3 = run_check1_and_check3(data_dir, gpu, clarabel_cache=cl_cache)
        report["check1_clarabel_exactness"] = c1
        report["check3_rump_certificate"] = c3
        atomic_write_json(out_path, report)

    if "4" in want:
        existing_rows = report.get("check4_active_pair_and_cpu_duel", {}).get("rows", [])

        def _save_c4(cur_rows):
            # Merge with any trailing existing rows not yet reached
            seen = {r["instance"] for r in cur_rows}
            merged = list(cur_rows) + [r for r in existing_rows if r["instance"] not in seen]
            report["check4_active_pair_and_cpu_duel"] = {"rows": merged}
            atomic_write_json(out_path, report)

        report["check4_active_pair_and_cpu_duel"] = run_check4_active_pair_and_cpu_duel(
            data_dir, gpu, cpu,
            run_gpu_arms=not args.cpu32_only,
            run_cpu_arms=not args.gpu_only,
            existing_rows=existing_rows,
            save_cb=_save_c4,
        )
        atomic_write_json(out_path, report)

    report["total_wall_clock_s"] = float(time.perf_counter() - t_all)
    atomic_write_json(out_path, report)
    print(f"\n[DONE] Part 0 probe saved to {out_path} in {report['total_wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
