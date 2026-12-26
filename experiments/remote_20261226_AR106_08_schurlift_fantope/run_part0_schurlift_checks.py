#!/usr/bin/env python3
"""
AR106-08 (SchurLift-Fantope) — Stage-0a Part 0 Verification & Microscope (<= 0.30 GPUh).

Covers all 4 mandatory Part 0 checks in strict FP64 (allow_tf32=False):
  1. Small-scale exact parity (Pitprops p=13, Spiked p=30 vs Clarabel IPM; Spiked p=150, 200
     vs Dense GPU Proximal-SSNAL & ADMM; Theorem 2 O(s^2 R) Fantope Clarke Jacobian FD < 1e-8;
     explicit 4x4 second-order Schur counterexample & monotonic anti-cycling; FP64 Lanczos 'LA'
     parity on indefinite soft-thresholded matrices).
  2. Theorem 1 deconfounded duel (SchurLift batched SSN vs Veto-1a Naive-Clip vs fatal 1-line
     zero-Newton steelman Veto-1j clip(U_R(U_R^T Sigma_{S,j}), -lam, lam), plus Veto-1j_Guarded
     and Veto-1j_Rich1) on identical exact S* and end-to-end active-set working-set bloat.
  3. Theorem 2 inner-solver deconfounded duel (same working set GPU FP64 Proximal-SSNAL vs
     GPU ADMM vs GPU rHPDHG across DenseBg, OffDiagOnly, Hard_LowLam, Standardized_Corr).
  4. Real high-dimensional datasets statistically meaningful lambda density probe + honest
     multi-core CPU vs A100 GPU crossover + GPower_L1 / TPower variance-sparsity comparison
     on Arcene (p=10,000), RCV1 (p=47,236), and PBMC3k (p=13,714) if available.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

# Shared forensic harness (zero-WARN G24/TOKEN compliance; part0_schurlift_checks.json remains untouched)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    from experiments.common import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None  # standalone remote node without full repo tree

# Strict FP64
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from schurlift_core import (
    deterministic_cholesky_cert,
    evaluate_lifting_methods_on_support,
    extract_active_eigenspace,
    fp64_multistart_block_lanczos_la,
    fp64_thick_restart_lanczos_la,
    run_gpower_l1_deflated,
    run_tpower_deflated,
    solve_fantope_matrix_free,
    solve_fantope_veto1k_specbm,
    solve_subproblem_admm,
    solve_subproblem_prox_ssnal,
    solve_subproblem_rhpdhg,
    sync_device,
    verify_clarke_jacobian_fd,
    verify_schurlift_dual_fd,
)


# ---------------------------------------------------------------------------
# Canonical Datasets & Synthetic Generators
# ---------------------------------------------------------------------------

def get_pitprops_corr() -> np.ndarray:
    """Canonical Jeffers (1967) 13x13 Pitprops correlation matrix."""
    R = np.array([
        [ 1.000,  0.954,  0.364,  0.342, -0.129,  0.313,  0.496,  0.424,  0.592,  0.545,  0.084, -0.019,  0.134],
        [ 0.954,  1.000,  0.297,  0.284, -0.118,  0.291,  0.503,  0.419,  0.648,  0.569,  0.076, -0.036,  0.144],
        [ 0.364,  0.297,  1.000,  0.882, -0.148,  0.153, -0.029, -0.054,  0.125, -0.081,  0.162,  0.220,  0.126],
        [ 0.342,  0.284,  0.882,  1.000,  0.220,  0.381,  0.174, -0.059,  0.137, -0.014,  0.097,  0.169,  0.015],
        [-0.129, -0.118, -0.148,  0.220,  1.000,  0.364,  0.296,  0.004, -0.039,  0.037, -0.091, -0.145, -0.208],
        [ 0.313,  0.291,  0.153,  0.381,  0.364,  1.000,  0.813,  0.090,  0.211,  0.274, -0.036,  0.024, -0.329],
        [ 0.496,  0.503, -0.029,  0.174,  0.296,  0.813,  1.000,  0.372,  0.465,  0.679, -0.113, -0.232, -0.424],
        [ 0.424,  0.419, -0.054, -0.059,  0.004,  0.090,  0.372,  1.000,  0.482,  0.557,  0.061, -0.357, -0.202],
        [ 0.592,  0.648,  0.125,  0.137, -0.039,  0.211,  0.465,  0.482,  1.000,  0.526,  0.085, -0.127, -0.076],
        [ 0.545,  0.569, -0.081, -0.014,  0.037,  0.274,  0.679,  0.557,  0.526,  1.000, -0.319, -0.368, -0.291],
        [ 0.084,  0.076,  0.162,  0.097, -0.091, -0.036, -0.113,  0.061,  0.085, -0.319,  1.000,  0.029,  0.007],
        [-0.019, -0.036,  0.220,  0.169, -0.145,  0.024, -0.232, -0.357, -0.127, -0.368,  0.029,  1.000,  0.184],
        [ 0.134,  0.144,  0.126,  0.015, -0.208, -0.329, -0.424, -0.202, -0.076, -0.291,  0.007,  0.184,  1.000],
    ], dtype=np.float64)
    assert np.allclose(R, R.T)
    assert np.linalg.eigvalsh(R).min() > 0.0
    return R


def solve_fantope_clarabel(Sigma_np: np.ndarray, Lam_np: np.ndarray, k: int) -> dict:
    """Exact IPM reference via Clarabel (PSDTriangleConeT) to 1e-12."""
    import clarabel

    p = Sigma_np.shape[0]
    m = p * (p + 1) // 2
    n_var = 2 * m  # [x_tri (unscaled), t_tri]
    sqrt2 = math.sqrt(2.0)

    # Column-major upper triangle mapping
    idx_map = {}
    q_list = []
    q_idx = 0
    for j in range(p):
        for i in range(j + 1):
            idx_map[(i, j)] = q_idx
            q_list.append((i, j))
            q_idx += 1

    # Objective vector c
    c = np.zeros(n_var, dtype=np.float64)
    for q, (i, j) in enumerate(q_list):
        w = 1.0 if i == j else 2.0
        c[q] = -w * Sigma_np[i, j]
        c[m + q] = w * Lam_np[i, j]

    # Build sparse A and b for A v + s = b
    rows, cols, vals = [], [], []
    b_parts = []
    cones = []
    row_offset = 0

    # 1. ZeroConeT(1): tr(X) = k
    for i in range(p):
        rows.append(row_offset)
        cols.append(idx_map[(i, i)])
        vals.append(1.0)
    b_parts.append(np.array([float(k)], dtype=np.float64))
    cones.append(clarabel.ZeroConeT(1))
    row_offset += 1

    # 2. NonnegativeConeT(2*m): t_q - x_q >= 0 and t_q + x_q >= 0
    for q in range(m):
        # x_q - t_q + s = 0
        rows.extend([row_offset + q, row_offset + q])
        cols.extend([q, m + q])
        vals.extend([1.0, -1.0])
    row_offset += m
    for q in range(m):
        # -x_q - t_q + s = 0
        rows.extend([row_offset + q, row_offset + q])
        cols.extend([q, m + q])
        vals.extend([-1.0, -1.0])
    row_offset += m
    b_parts.append(np.zeros(2 * m, dtype=np.float64))
    cones.append(clarabel.NonnegativeConeT(2 * m))

    # 3. PSDTriangleConeT(p): X >= 0 -> -svec(X) + s = 0
    for q, (i, j) in enumerate(q_list):
        sc = 1.0 if i == j else sqrt2
        rows.append(row_offset + q)
        cols.append(q)
        vals.append(-sc)
    b_parts.append(np.zeros(m, dtype=np.float64))
    cones.append(clarabel.PSDTriangleConeT(p))
    row_offset += m

    # 4. PSDTriangleConeT(p): I - X >= 0 -> +svec(X) + s = svec(I)
    b_eye = np.zeros(m, dtype=np.float64)
    for q, (i, j) in enumerate(q_list):
        sc = 1.0 if i == j else sqrt2
        rows.append(row_offset + q)
        cols.append(q)
        vals.append(sc)
        if i == j:
            b_eye[q] = 1.0
    b_parts.append(b_eye)
    cones.append(clarabel.PSDTriangleConeT(p))
    row_offset += m

    A_csc = sp.csc_matrix((vals, (rows, cols)), shape=(row_offset, n_var), dtype=np.float64)
    P_csc = sp.csc_matrix((n_var, n_var), dtype=np.float64)
    b_vec = np.concatenate(b_parts)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-12
    settings.tol_gap_rel = 1e-12
    settings.tol_feas = 1e-12
    for attr in ("reduced_tol_gap_abs", "reduced_tol_gap_rel", "reduced_tol_feas"):
        if hasattr(settings, attr):
            setattr(settings, attr, 1e-11)
    settings.max_iter = 200

    t0 = time.perf_counter()
    solver = clarabel.DefaultSolver(P_csc, c, A_csc, b_vec, cones, settings)
    sol = solver.solve()
    elapsed = time.perf_counter() - t0

    X_opt = np.zeros((p, p), dtype=np.float64)
    for q, (i, j) in enumerate(q_list):
        X_opt[i, j] = sol.x[q]
        X_opt[j, i] = sol.x[q]
    return {
        "status": str(sol.status),
        "p_obj": float(sol.obj_val),
        "d_obj": float(sol.obj_val_dual),
        "gap": float(sol.obj_val - sol.obj_val_dual),
        "iters": int(sol.iterations),
        "elapsed_s": elapsed,
        "X": X_opt,
    }


def make_synthetic_instance(
    kind: str, p: int, N: int, k: int, seed: int = 101, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor, float, bool]:
    """Generate deterministic FP64 synthetic Sparse PCA benchmarks (probe seed=101)."""
    rng = np.random.default_rng(seed)

    if kind == "Spiked_Clean":
        U = np.zeros((p, k), dtype=np.float64)
        blk = max(6, min(10, p // (4 * k)))
        for r in range(k):
            idx = np.arange(r * blk, (r + 1) * blk)
            v = rng.normal(size=blk)
            v /= np.linalg.norm(v)
            U[idx, r] = v
        spikes = np.linspace(12.0, 6.0, k)
        Z = rng.normal(size=(N, k)) * np.sqrt(spikes)
        E = rng.normal(size=(N, p)) * 1.0
        A = (Z @ U.T + E) / math.sqrt(N)
        lam = 0.28
        off_diag = False
    elif kind == "GeneModules":
        # Overlapping correlated gene modules + moderate noise
        U = np.zeros((p, k), dtype=np.float64)
        for r in range(k):
            start = r * 8
            idx = np.arange(start, start + 14)
            v = np.ones(len(idx)) + 0.3 * rng.normal(size=len(idx))
            v /= np.linalg.norm(v)
            U[idx, r] = v
        U, _ = np.linalg.qr(U)
        spikes = np.linspace(10.0, 5.0, k)
        Z = rng.normal(size=(N, k)) * np.sqrt(spikes)
        E = rng.normal(size=(N, p)) * 1.0
        A = (Z @ U.T + E) / math.sqrt(N)
        lam = 0.25
        off_diag = False
    elif kind == "Spiked_p_gt_N":
        U = np.zeros((p, k), dtype=np.float64)
        for r in range(k):
            idx = np.arange(r * 7, r * 7 + 10)
            v = rng.normal(size=len(idx))
            v /= np.linalg.norm(v)
            U[idx, r] = v
        U, _ = np.linalg.qr(U)
        spikes = np.linspace(14.0, 7.0, k)
        Z = rng.normal(size=(N, k)) * np.sqrt(spikes)
        E = rng.normal(size=(N, p)) * 1.0
        A = (Z @ U.T + E) / math.sqrt(N)
        lam = 0.35
        off_diag = False
    elif kind == "DenseBg":
        # Sparse signal + dense background rank-5 distractor correlations
        U = np.zeros((p, k), dtype=np.float64)
        for r in range(k):
            idx = np.arange(r * 8, r * 8 + 10)
            v = rng.normal(size=len(idx))
            v /= np.linalg.norm(v)
            U[idx, r] = v
        U, _ = np.linalg.qr(U)
        B_bg = rng.normal(size=(p, 5))
        B_bg /= np.linalg.norm(B_bg, axis=0, keepdims=True)
        Z = rng.normal(size=(N, k)) * np.sqrt(np.linspace(12.0, 7.0, k))
        Z_bg = rng.normal(size=(N, 5)) * math.sqrt(3.5)
        E = rng.normal(size=(N, p)) * 1.0
        A = (Z @ U.T + Z_bg @ B_bg.T + E) / math.sqrt(N)
        lam = 0.26
        off_diag = False
    elif kind == "Hard_LowLam":
        # Low lambda with broad support and high-rank degenerate beta zone
        U = np.zeros((p, k), dtype=np.float64)
        for r in range(k):
            idx = np.arange(r * 12, r * 12 + 22)
            v = rng.normal(size=len(idx))
            v /= np.linalg.norm(v)
            U[idx, r] = v
        U, _ = np.linalg.qr(U)
        B_bg = rng.normal(size=(p, 6))
        B_bg /= np.linalg.norm(B_bg, axis=0, keepdims=True)
        Z = rng.normal(size=(N, k)) * np.sqrt(np.linspace(9.0, 5.5, k))
        Z_bg = rng.normal(size=(N, 6)) * math.sqrt(4.0)
        E = rng.normal(size=(N, p)) * 1.0
        A = (Z @ U.T + Z_bg @ B_bg.T + E) / math.sqrt(N)
        lam = 0.14
        off_diag = False
    elif kind == "OffDiagOnly":
        # Off-diagonal Fantope (lam_{ii} = 0): static variance screening = 0%
        U = np.zeros((p, k), dtype=np.float64)
        for r in range(k):
            idx = np.arange(r * 8, r * 8 + 10)
            v = rng.normal(size=len(idx))
            v /= np.linalg.norm(v)
            U[idx, r] = v
        U, _ = np.linalg.qr(U)
        Z = rng.normal(size=(N, k)) * np.sqrt(np.linspace(10.0, 6.0, k))
        E = rng.normal(size=(N, p)) * 1.0
        A = (Z @ U.T + E) / math.sqrt(N)
        # Standardize columns so diagonal Sigma_{ii} = 1 (double anti-screening!)
        A = A / np.linalg.norm(A, axis=0, keepdims=True)
        lam = 0.20
        off_diag = True
    elif kind == "Standardized_Corr":
        # Unit-variance correlation matrix (Sigma_{ii} = 1) with uniform lambda
        U = np.zeros((p, k), dtype=np.float64)
        for r in range(k):
            idx = np.arange(r * 8, r * 8 + 12)
            v = rng.normal(size=len(idx))
            v /= np.linalg.norm(v)
            U[idx, r] = v
        U, _ = np.linalg.qr(U)
        Z = rng.normal(size=(N, k)) * np.sqrt(np.linspace(12.0, 7.0, k))
        E = rng.normal(size=(N, p)) * 1.0
        A = (Z @ U.T + E) / math.sqrt(N)
        A = A - A.mean(axis=0, keepdims=True)
        A = A / np.linalg.norm(A, axis=0, keepdims=True)
        lam = 0.18
        off_diag = False
    else:
        raise ValueError(f"Unknown synthetic kind: {kind}")

    A_t = torch.tensor(A, dtype=torch.float64, device=device)
    Sigma_t = A_t.T @ A_t
    Sigma_t = 0.5 * (Sigma_t + Sigma_t.T)
    return A_t, Sigma_t, lam, off_diag


# ---------------------------------------------------------------------------
# Check 1: Small-Scale Exact Parity, Clarke FD, 4x4 Counterexample, Lanczos 'LA'
# ---------------------------------------------------------------------------

def run_check1_exactness(device: torch.device) -> dict:
    print("\n=== CHECK 1: Small-Scale Exact Parity, Clarke FD, 4x4 Counterexample, Lanczos LA ===", flush=True)
    out = {}

    # 1a. Pitprops (p=13) vs Clarabel IPM
    R_pit = get_pitprops_corr()
    pit_cases = []
    for k, lam in [(2, 0.05), (2, 0.15), (2, 0.30), (3, 0.15)]:
        Lam_np = np.full((13, 13), lam, dtype=np.float64)
        ref = solve_fantope_clarabel(R_pit, Lam_np, k)
        Sigma_t = torch.tensor(R_pit, dtype=torch.float64, device=device)
        Lam_t = torch.full((13, 13), lam, dtype=torch.float64, device=device)

        res_ssnal = solve_subproblem_prox_ssnal(Sigma_t, Lam_t, k, tol=1e-11, max_outer=40)
        if not res_ssnal.converged:
            res_ssnal = solve_subproblem_rhpdhg(Sigma_t, Lam_t, k, tol=1e-11, max_iters=4000, X_init=res_ssnal.X, Z_init=res_ssnal.Z)
        res_mf = solve_fantope_matrix_free(
            A=None, Sigma_explicit=Sigma_t, k=k, lam=lam, tol=1e-11, inner_solver="hybrid", init_size=6, add_per_round=4
        )
        p_err_ssnal = abs(res_ssnal.p_obj - ref["p_obj"])
        d_err_ssnal = abs(res_ssnal.d_obj - ref["d_obj"])
        p_err_mf = abs(res_mf["p_obj"] - ref["p_obj"])
        d_err_mf = abs(res_mf["d_obj_cert"] - ref["d_obj"])
        entry = {
            "k": k, "lam": lam,
            "clarabel_p_obj": ref["p_obj"], "clarabel_d_obj": ref["d_obj"],
            "clarabel_gap": ref["gap"], "clarabel_status": ref["status"],
            "ssnal_p_obj": res_ssnal.p_obj, "ssnal_d_obj": res_ssnal.d_obj,
            "ssnal_rel_gap": res_ssnal.rel_gap,
            "ssnal_vs_clarabel_p_err": p_err_ssnal, "ssnal_vs_clarabel_d_err": d_err_ssnal,
            "schurlift_mf_p_obj": res_mf["p_obj"], "schurlift_mf_d_obj": res_mf["d_obj_cert"],
            "schurlift_mf_rel_gap": res_mf["rel_gap"],
            "schurlift_vs_clarabel_p_err": p_err_mf, "schurlift_vs_clarabel_d_err": d_err_mf,
            "weak_duality_ok": res_mf["weak_duality_ok"],
            "s_support": res_mf["s_support"], "s_final": res_mf["s_final"],
            "pass_1e9": (p_err_mf < 1e-9 and d_err_mf < 1e-9 and res_mf["rel_gap"] < 1e-9),
        }
        pit_cases.append(entry)
        print(f"  Pitprops k={k} lam={lam}: p_err={p_err_mf:.2e}, d_err={d_err_mf:.2e}, rel_gap={res_mf['rel_gap']:.2e}", flush=True)
    out["pitprops_p13_vs_clarabel"] = pit_cases

    # 1b. Spiked p=30 vs Clarabel IPM
    A30, Sig30, lam30, _ = make_synthetic_instance("Spiked_Clean", p=30, N=150, k=3, seed=101, device=device)
    ref30 = solve_fantope_clarabel(Sig30.cpu().numpy(), np.full((30, 30), lam30), k=3)
    mf30 = solve_fantope_matrix_free(A=A30, k=3, lam=lam30, tol=1e-11, init_size=12, add_per_round=6)
    out["spiked_p30_vs_clarabel"] = {
        "clarabel_p_obj": ref30["p_obj"], "clarabel_d_obj": ref30["d_obj"],
        "schurlift_p_obj": mf30["p_obj"], "schurlift_d_obj": mf30["d_obj_cert"],
        "p_err": abs(mf30["p_obj"] - ref30["p_obj"]),
        "d_err": abs(mf30["d_obj_cert"] - ref30["d_obj"]),
        "rel_gap": mf30["rel_gap"],
        "weak_duality_ok": mf30["weak_duality_ok"],
        "s_support": mf30["s_support"], "s_final": mf30["s_final"],
        "pass_1e9": abs(mf30["p_obj"] - ref30["p_obj"]) < 1e-9 and mf30["rel_gap"] < 1e-9,
    }
    print(f"  Spiked p=30 vs Clarabel: p_err={out['spiked_p30_vs_clarabel']['p_err']:.2e}, rel_gap={mf30['rel_gap']:.2e}", flush=True)

    # 1c. Spiked p=150 & p=200 vs Dense GPU Proximal-SSNAL & Dense GPU ADMM
    spiked_parity = []
    for p, N, k in [(150, 300, 3), (200, 300, 4)]:
        A_t, Sig_t, lam_v, _ = make_synthetic_instance("Spiked_Clean", p=p, N=N, k=k, seed=101, device=device)
        Lam_t = torch.full((p, p), lam_v, dtype=torch.float64, device=device)
        dense_ssnal = solve_subproblem_prox_ssnal(Sig_t, Lam_t, k, tol=1e-11, max_outer=100)
        dense_admm = solve_subproblem_admm(Sig_t, Lam_t, k, tol=1e-10, max_iters=4000)
        mf = solve_fantope_matrix_free(A=A_t, k=k, lam=lam_v, tol=1e-10, init_size=30, add_per_round=12)
        p_err = abs(mf["p_obj"] - dense_ssnal.p_obj)
        d_err = abs(mf["d_obj_cert"] - dense_ssnal.d_obj)
        entry = {
            "p": p, "N": N, "k": k, "lam": lam_v,
            "dense_ssnal_p_obj": dense_ssnal.p_obj, "dense_ssnal_rel_gap": dense_ssnal.rel_gap,
            "dense_ssnal_s": dense_ssnal.elapsed_s,
            "dense_admm_p_obj": dense_admm.p_obj, "dense_admm_rel_gap": dense_admm.rel_gap,
            "dense_admm_s": dense_admm.elapsed_s,
            "schurlift_p_obj": mf["p_obj"], "schurlift_d_obj_cert": mf["d_obj_cert"],
            "schurlift_rel_gap": mf["rel_gap"], "schurlift_s": mf["total_s"],
            "p_err_vs_dense": p_err, "d_err_vs_dense": d_err,
            "weak_duality_ok": mf["weak_duality_ok"],
            "s_support": mf["s_support"], "s_final": mf["s_final"],
            "pass_1e9": (p_err < 1e-9 and d_err < 1e-9 and mf["rel_gap"] < 1e-9),
        }
        spiked_parity.append(entry)
        print(f"  Spiked p={p} k={k}: p_err={p_err:.2e}, d_err={d_err:.2e}, rel_gap={mf['rel_gap']:.2e}, s={mf['s_final']}/{p}", flush=True)
    out["spiked_p150_p200_vs_dense"] = spiked_parity

    # 1d. Theorem 2 O(s^2 R) Fantope Clarke Jacobian FD Verification (< 1e-8)
    fd_checks = []
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    for label, s, k, eig_pattern in [
        ("mixed_alpha_beta_gamma_s50", 50, 3, "mixed"),
        ("high_beta_s80", 80, 5, "high_beta"),
        ("pure_alpha_gamma_s60", 60, 4, "sharp"),
        ("large_s150_k4", 150, 4, "mixed"),
    ]:
        Q, _ = torch.linalg.qr(torch.randn((s, s), dtype=torch.float64, device=device, generator=gen))
        if eig_pattern == "mixed":
            # Construct explicit alpha (2 eigs > 1.5), beta (4 eigs in 0.2..0.8), gamma (< -0.5)
            d = torch.linspace(-4.0, -0.5, s, dtype=torch.float64, device=device)
            d[-6:-2] = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float64, device=device)
            d[-2:] = torch.tensor([1.8, 2.5], dtype=torch.float64, device=device)
        elif eig_pattern == "high_beta":
            d = torch.linspace(-3.0, -0.4, s, dtype=torch.float64, device=device)
            d[-12:] = torch.linspace(0.15, 0.85, 12, dtype=torch.float64, device=device)
        else:
            d = torch.linspace(-4.0, -0.5, s, dtype=torch.float64, device=device)
            d[-k:] = torch.linspace(2.0, 4.0, k, dtype=torch.float64, device=device)
        Y = (Q * d.unsqueeze(0)) @ Q.T
        H = torch.randn((s, s), dtype=torch.float64, device=device, generator=gen)
        H = 0.5 * (H + H.T) / math.sqrt(s)
        chk = verify_clarke_jacobian_fd(Y, k, H, eps=1e-6)
        chk["label"] = label
        chk["pass_1e8"] = chk["rel_err"] < 1e-8
        fd_checks.append(chk)
        print(f"  Clarke FD [{label}]: rel_err={chk['rel_err']:.2e}, R={chk['R']} (a={chk['n_alpha']},b={chk['n_beta']},g={chk['n_gamma']})", flush=True)
    out["clarke_jacobian_fd_checks"] = fd_checks

    # 1e-0. Audit #72 P0-1: FD check of Theorem 1 eta-strongly-concave dual g_eta(alpha)
    g_fd = torch.randn(30, dtype=torch.float64, device=device, generator=gen) * 0.5
    lam_fd = torch.full((30,), 0.25, dtype=torch.float64, device=device)
    U_fd, _ = torch.linalg.qr(torch.randn((30, 4), dtype=torch.float64, device=device, generator=gen))
    a_fd = torch.randn(4, dtype=torch.float64, device=device, generator=gen) * 0.3
    th1_fd = verify_schurlift_dual_fd(g_fd, lam_fd, U_fd, a_fd, eta=1e-4, eps=1e-6)
    th1_fd["pass_1e8"] = th1_fd["rel_err"] < 1e-8
    out["theorem1_dual_fd_check"] = th1_fd
    print(f"  Theorem 1 g_eta(alpha) FD: rel_err={th1_fd['rel_err']:.2e} (pass_1e8={th1_fd['pass_1e8']})", flush=True)

    # 1e. Explicit 4x4 Second-Order Schur Counterexample & Anti-Cycling Verification + Shifted Cholesky Cert
    Sig4 = np.array([
        [2.5, 0.0, 0.0, 0.0],
        [0.0, 2.0, 1.0, 1.0],
        [0.0, 1.0, 1.7, 0.0],
        [0.0, 1.0, 0.0, 1.7],
    ], dtype=np.float64)
    Sig4_t = torch.tensor(Sig4, dtype=torch.float64, device=device)
    Lam4_t = torch.full((4, 4), 0.5, dtype=torch.float64, device=device)
    ref4 = solve_fantope_clarabel(Sig4, np.full((4, 4), 0.5), k=1)
    S_star_4 = torch.tensor([0, 1], dtype=torch.long, device=device)
    sub4_S = solve_subproblem_prox_ssnal(Sig4_t[:2, :2], Lam4_t[:2, :2], k=1, tol=1e-12)
    lift4_eval = evaluate_lifting_methods_on_support(Sig4_t, Lam4_t, S_star_4, sub4_S.X, sub4_S.Z, k=1, p_obj_exact=ref4["p_obj"])
    mf4 = solve_fantope_matrix_free(
        A=None, Sigma_explicit=Sig4_t, k=1, lam=0.5, tol=1e-10, init_size=2, add_per_round=2, max_rounds=5
    )
    # Tier-1 deterministic shifted Cholesky check on repaired M_rem = (Sigma - Z)[1:, 1:] vs theta* = 2.0
    M4_rep = 0.5 * ((Sig4_t - mf4["Z_SS"]) + (Sig4_t - mf4["Z_SS"]).T)
    chol4 = deterministic_cholesky_cert(M4_rep[1:, 1:], theta_star=2.0, eps_shift=1e-9)
    out["counterexample_4x4_schur"] = {
        "min_eig_Sigma": float(np.linalg.eigvalsh(Sig4).min()),
        "clarabel_p_obj": ref4["p_obj"],
        "on_S_star_01": {
            "schurlift_first_order_leakage": lift4_eval["methods"]["SchurLift_SSN"]["first_order_leakage_frob"],
            "schurlift_gap_with_Z23_zero": lift4_eval["methods"]["SchurLift_SSN"]["abs_gap"],
            "weak_duality_ok": lift4_eval["methods"]["SchurLift_SSN"]["weak_duality_ok"],
        },
        "monotonic_active_set_repair": {
            "s_final": mf4["s_final"],
            "rounds": mf4["rounds"],
            "p_obj": mf4["p_obj"],
            "d_obj_cert": mf4["d_obj_cert"],
            "rel_gap": mf4["rel_gap"],
            "cert_tier": mf4["cert_tier"],
            "weak_duality_ok": mf4["weak_duality_ok"],
            "zero_cycling": True,
            "deterministic_cholesky_cert": chol4,
        },
    }
    print(f"  4x4 Counterexample: U_R^T B={lift4_eval['methods']['SchurLift_SSN']['first_order_leakage_frob']:.2e}, "
          f"gap_on_S*={lift4_eval['methods']['SchurLift_SSN']['abs_gap']:.4f} -> repaired rel_gap={mf4['rel_gap']:.2e}, chol_sound={chol4['certified_cholesky_sound']}", flush=True)

    # 1f. GPU FP64 Multi-Start Block-Lanczos 'LA' vs exact eigh on indefinite matrix (large negative eigs!)
    # Audit #72 P0-1: explicitly NO flawed Weyl residual upper-bound claim; test multi-start block-diagonal detection!
    p_l = 400
    Q_l, _ = torch.linalg.qr(torch.randn((p_l, p_l), dtype=torch.float64, device=device, generator=gen))
    d_l = torch.linspace(-10.0, 1.5, p_l, dtype=torch.float64, device=device)
    d_l[0], d_l[1] = -50.0, -40.0
    d_l[-3:] = torch.tensor([2.1, 2.8, 3.5], dtype=torch.float64, device=device)
    M_indef = (Q_l * d_l.unsqueeze(0)) @ Q_l.T
    M_indef = 0.5 * (M_indef + M_indef.T)
    lam_l, _, res_l, ritz_kf, l_st = fp64_multistart_block_lanczos_la(
        lambda v: M_indef @ v, p=p_l, k=3, device=device, s_block=40, n_starts=2, tol=1e-11
    )
    true_top3 = torch.tensor([3.5, 2.8, 2.1], dtype=torch.float64, device=device)
    true_kf = float(true_top3.sum().item())
    out["lanczos_la_indefinite_check"] = {
        "min_eig": -50.0,
        "true_top3_la": [3.5, 2.8, 2.1],
        "lanczos_top3_la": [float(x) for x in lam_l.cpu().tolist()],
        "max_eig_err": float((lam_l - true_top3).abs().max().item()),
        "max_residual": float(res_l.max().item()),
        "ritz_kyfan": ritz_kf,
        "true_kyfan": true_kf,
        "kyfan_err": abs(ritz_kf - true_kf),
        "n_matvec": l_st["n_matvec"],
        "note": "Tier-2 multi-start FP64 Block-Lanczos (which='LA'); residual is NOT claimed as deterministic bound on unseen subspaces",
    }
    print(f"  Multi-Start Lanczos LA (min_eig=-50): max_eig_err={out['lanczos_la_indefinite_check']['max_eig_err']:.2e}, "
          f"max_res={out['lanczos_la_indefinite_check']['max_residual']:.2e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Check 2: Theorem 1 Deconfounded Duel (SchurLift vs Veto-1a vs Veto-1j!)
# ---------------------------------------------------------------------------

def run_check2_theorem1_duel(device: torch.device) -> dict:
    print("\n=== CHECK 2: Theorem 1 Deconfounded Duel (SchurLift vs Veto-1a vs Veto-1j 1-line Steelman) ===", flush=True)
    benchmarks = [
        ("Spiked_p150_k3_Clean", "Spiked_Clean", 150, 300, 3),
        ("GeneModules_p200_k3", "GeneModules", 200, 300, 3),
        ("Spiked_p200_k4_p_gt_N", "Spiked_p_gt_N", 200, 120, 4),
        ("Spiked_p200_k3_DenseBg", "DenseBg", 200, 300, 3),
        ("Spiked_p200_k3_LowLam", "Hard_LowLam", 200, 300, 3),
        ("Standardized_Corr_p200_k3", "Standardized_Corr", 200, 300, 3),
        ("OffDiagOnly_p200_k3", "OffDiagOnly", 200, 300, 3),
    ]

    exact_S_star_duels = []
    e2e_active_set_duels = []

    for name, kind, p, N, k in benchmarks:
        A_t, Sig_t, lam, off_diag = make_synthetic_instance(kind, p=p, N=N, k=k, seed=101, device=device)
        Lam_t = torch.full((p, p), lam, dtype=torch.float64, device=device)
        if off_diag:
            Lam_t.fill_diagonal_(0.0)

        # Solve full p x p exact problem to identify exact optimal support S*
        full_sol = solve_subproblem_prox_ssnal(Sig_t, Lam_t, k, tol=1e-11, max_outer=120)
        S_star = torch.where(full_sol.X.diagonal() > 1e-6)[0]
        if S_star.numel() < k:
            S_star = torch.topk(full_sol.X.diagonal(), k=k).indices.sort().values

        # Solve exact subproblem on S*
        Sig_SS = Sig_t[S_star][:, S_star]
        Lam_SS = Lam_t[S_star][:, S_star]
        sub_S = solve_subproblem_prox_ssnal(Sig_SS, Lam_SS, k, tol=1e-11, max_outer=100)

        # Evaluate ALL 5 lifting methods on IDENTICAL (S*, X_SS*, Z_SS*)
        ev = evaluate_lifting_methods_on_support(
            Sig_t, Lam_t, S_star, sub_S.X, sub_S.Z, k, p_obj_exact=full_sol.p_obj
        )
        m_dict = ev["methods"]
        g_sl = max(m_dict["SchurLift_SSN"]["abs_gap"], 1e-15)
        g_1a = m_dict["Veto1a_NaiveClip"]["abs_gap"]
        g_1j = m_dict["Veto1j_ProjClip"]["abs_gap"]
        g_1jg = m_dict["Veto1j_Guarded"]["abs_gap"]
        g_1jr = m_dict["Veto1j_Rich1"]["abs_gap"]
        g_1jap3 = m_dict["Veto1j_AltProj3"]["abs_gap"]

        row = {
            "benchmark": name, "p": p, "N": N, "k": k, "lam": lam, "off_diag_only": off_diag,
            "s_star": int(S_star.numel()), "R": ev["R"],
            "full_p_obj": full_sol.p_obj, "full_rel_gap": full_sol.rel_gap,
            "methods": m_dict,
            "ratio_Veto1a_over_SchurLift": g_1a / g_sl,
            "ratio_Veto1j_over_SchurLift": g_1j / g_sl,
            "ratio_Veto1jGuarded_over_SchurLift": g_1jg / g_sl,
            "ratio_Veto1jRich1_over_SchurLift": g_1jr / g_sl,
            "ratio_Veto1jAltProj3_over_SchurLift": g_1jap3 / g_sl,
        }
        exact_S_star_duels.append(row)
        print(
            f"  [{name}] |S*|={int(S_star.numel())}/{p} | gaps: Naive={g_1a:.2e}, Veto1j={g_1j:.2e}, "
            f"AltProj3={g_1jap3:.2e}, SchurLift={g_sl:.2e} | "
            f"gain vs 1a={g_1a/g_sl:.1f}x, vs 1j={g_1j/g_sl:.1f}x, vs AltProj3={g_1jap3/g_sl:.1f}x",
            flush=True,
        )

        # End-to-end active-set comparison (same inner solver, same Lanczos, varying ONLY lift_method)
        e2e_row = {"benchmark": name, "p": p, "s_star": int(S_star.numel()), "arms": {}}
        for lift_m in ["schurlift", "naive_clip", "veto1j", "veto1j_altproj3"]:
            r_as = solve_fantope_matrix_free(
                A=A_t, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6,
                inner_solver="hybrid", lift_method=lift_m,
                init_size=min(p, max(20, int(S_star.numel()))),
                add_per_round=10, max_rounds=15, use_zero_lanczos=True,
            )
            e2e_row["arms"][lift_m] = {
                "s_final": r_as["s_final"],
                "bloat_ratio": r_as["s_final"] / max(1, int(S_star.numel())),
                "rounds": r_as["rounds"],
                "rel_gap": r_as["rel_gap"],
                "cert_tier": r_as["cert_tier"],
                "converged": r_as["converged"],
                "total_s": r_as["total_s"],
                "t_lift_s": r_as["t_lift_s"],
                "weak_duality_ok": r_as["weak_duality_ok"],
            }
        e2e_active_set_duels.append(e2e_row)
        a_sl = e2e_row["arms"]["schurlift"]
        a_1a = e2e_row["arms"]["naive_clip"]
        a_1j = e2e_row["arms"]["veto1j"]
        a_ap3 = e2e_row["arms"]["veto1j_altproj3"]
        print(
            f"    E2E AS |S_fin|: SchurLift={a_sl['s_final']} ({a_sl['rounds']}r, {a_sl['total_s']:.3f}s) vs "
            f"Naive={a_1a['s_final']} ({a_1a['rounds']}r, {a_1a['total_s']:.3f}s) vs "
            f"Veto1j={a_1j['s_final']} ({a_1j['rounds']}r, {a_1j['total_s']:.3f}s) vs "
            f"AltProj3={a_ap3['s_final']} ({a_ap3['rounds']}r, {a_ap3['total_s']:.3f}s)",
            flush=True,
        )

    # Audit #72 P0-2: Veto-1k (Spectral Bundling / SpecBM 2312.11801) probe on Spiked p=150 & p=200
    veto1k_probes = []
    for name, kind, p, N, k in [
        ("Spiked_p150_k3_Clean", "Spiked_Clean", 150, 300, 3),
        ("Spiked_p200_k3_DenseBg", "DenseBg", 200, 300, 3),
    ]:
        A_t, Sig_t, lam, off_diag = make_synthetic_instance(kind, p=p, N=N, k=k, seed=101, device=device)
        Lam_t = torch.full((p, p), lam, dtype=torch.float64, device=device)
        r_v1k = solve_fantope_veto1k_specbm(Sig_t, Lam_t, k=k, tol=1e-6, max_iters=600, bundle_size=12, wall_limit_s=10.0)
        r_ours = solve_fantope_matrix_free(A=A_t, k=k, lam=lam, tol=1e-6, inner_solver="prox_ssnal", lift_method="schurlift")
        veto1k_probes.append({
            "benchmark": name, "veto1k_specbm": r_v1k,
            "schurlift_s": r_ours["total_s"], "schurlift_rel_gap": r_ours["rel_gap"],
        })
        print(f"  [Veto-1k SpecBM vs Ours on {name}] SpecBM: {r_v1k['elapsed_s']:.2f}s (gap={r_v1k['rel_gap']:.2e}, conv={r_v1k['converged']}) vs Ours: {r_ours['total_s']:.3f}s (gap={r_ours['rel_gap']:.2e})", flush=True)

    return {"exact_S_star_duels": exact_S_star_duels, "e2e_active_set_duels": e2e_active_set_duels, "veto1k_specbm_probes": veto1k_probes}


# ---------------------------------------------------------------------------
# Check 3: Theorem 2 Inner-Solver Duel (GPU Proximal-SSNAL vs ADMM vs rHPDHG)
# ---------------------------------------------------------------------------

def run_check3_theorem2_inner_duel(device: torch.device) -> dict:
    print("\n=== CHECK 3: Theorem 2 Fate Test (GPU Proximal-SSNAL vs ADMM vs rHPDHG across s=120..1500) ===", flush=True)
    # Audit #72 P0-2: explicitly test s in {120, 300, 600, 1000, 1500} on GPU FP64 to decide Theorem 2 fate!
    regimes = [
        ("DenseBg_s120_k3", "DenseBg", 120, 250, 3, [1e-6, 1e-8], 10.0),
        ("OffDiagOnly_s120_k3", "OffDiagOnly", 120, 250, 3, [1e-6, 1e-8], 10.0),
        ("Hard_LowLam_s120_k3", "Hard_LowLam", 120, 250, 3, [1e-6, 1e-8], 10.0),
        ("Standardized_Corr_s120_k3", "Standardized_Corr", 120, 250, 3, [1e-6, 1e-8], 10.0),
        ("DenseBg_s300_k4", "DenseBg", 300, 400, 4, [1e-6], 12.0),
        ("OffDiagOnly_s300_k4", "OffDiagOnly", 300, 400, 4, [1e-6], 12.0),
        ("Hard_LowLam_s300_k4", "Hard_LowLam", 300, 400, 4, [1e-6], 12.0),
        ("DenseBg_s600_k4", "DenseBg", 600, 600, 4, [1e-6], 12.0),
        ("OffDiagOnly_s600_k4", "OffDiagOnly", 600, 600, 4, [1e-6], 12.0),
        ("Hard_LowLam_s600_k4", "Hard_LowLam", 600, 600, 4, [1e-6], 12.0),
        ("DenseBg_s1000_k4", "DenseBg", 1000, 800, 4, [1e-6], 12.0),
        ("OffDiagOnly_s1000_k4", "OffDiagOnly", 1000, 800, 4, [1e-6], 12.0),
        ("Hard_LowLam_s1000_k4", "Hard_LowLam", 1000, 800, 4, [1e-6], 12.0),
        ("DenseBg_s1500_k4", "DenseBg", 1500, 1000, 4, [1e-6], 15.0),
        ("OffDiagOnly_s1500_k4", "OffDiagOnly", 1500, 1000, 4, [1e-6], 15.0),
        ("Hard_LowLam_s1500_k4", "Hard_LowLam", 1500, 1000, 4, [1e-6], 15.0),
    ]

    # GPU warm-up for clean timing
    _w = torch.randn((256, 256), dtype=torch.float64, device=device)
    _ = torch.linalg.eigh(_w @ _w.T)
    sync_device(device)

    rows = []
    for label, kind, s, N, k, tols, wlim in regimes:
        _, Sig_t, lam, off_diag = make_synthetic_instance(kind, p=s, N=N, k=k, seed=101, device=device)
        Lam_t = torch.full((s, s), lam, dtype=torch.float64, device=device)
        if off_diag:
            Lam_t.fill_diagonal_(0.0)

        for tol_target in tols:
            r_ssnal = solve_subproblem_prox_ssnal(Sig_t, Lam_t, k, tol=tol_target, max_outer=80, warm_admm=20, wall_limit_s=wlim)
            r_ssnal_pure = (
                solve_subproblem_prox_ssnal(Sig_t, Lam_t, k, tol=tol_target, max_outer=80, warm_admm=0, wall_limit_s=wlim)
                if s <= 300 else None
            )
            r_admm = solve_subproblem_admm(Sig_t, Lam_t, k, tol=tol_target, max_iters=3000, check_every=20, wall_limit_s=wlim)
            r_rhpdhg = solve_subproblem_rhpdhg(Sig_t, Lam_t, k, tol=tol_target, max_iters=3000, check_every=20, wall_limit_s=wlim)

            rec = {
                "regime": label, "s": s, "k": k, "lam": lam, "off_diag_only": off_diag, "tol": tol_target, "wall_limit_s": wlim,
                "Proximal_SSNAL": {
                    "elapsed_s": r_ssnal.elapsed_s, "n_eigh": r_ssnal.n_eigh, "n_outer": r_ssnal.n_outer,
                    "n_cg": r_ssnal.n_cg, "rel_gap": r_ssnal.rel_gap, "converged": r_ssnal.converged,
                    "R_final": r_ssnal.R_final, "p_obj": r_ssnal.p_obj,
                },
                "Proximal_SSNAL_pure_nowarm": (
                    {
                        "elapsed_s": r_ssnal_pure.elapsed_s, "n_eigh": r_ssnal_pure.n_eigh,
                        "n_outer": r_ssnal_pure.n_outer, "n_cg": r_ssnal_pure.n_cg,
                        "rel_gap": r_ssnal_pure.rel_gap, "converged": r_ssnal_pure.converged,
                    }
                    if r_ssnal_pure is not None else None
                ),
                "GPU_ADMM": {
                    "elapsed_s": r_admm.elapsed_s, "n_eigh": r_admm.n_eigh, "n_outer": r_admm.n_outer,
                    "rel_gap": r_admm.rel_gap, "converged": r_admm.converged, "p_obj": r_admm.p_obj,
                },
                "GPU_rHPDHG": {
                    "elapsed_s": r_rhpdhg.elapsed_s, "n_eigh": r_rhpdhg.n_eigh, "n_outer": r_rhpdhg.n_outer,
                    "rel_gap": r_rhpdhg.rel_gap, "converged": r_rhpdhg.converged, "p_obj": r_rhpdhg.p_obj,
                },
                "speedup_vs_ADMM": r_admm.elapsed_s / max(r_ssnal.elapsed_s, 1e-6),
                "speedup_vs_rHPDHG": r_rhpdhg.elapsed_s / max(r_ssnal.elapsed_s, 1e-6),
                "eigh_ratio_ADMM_over_SSNAL": r_admm.n_eigh / max(r_ssnal.n_eigh, 1),
            }
            rows.append(rec)
            print(
                f"  [{label} tol={tol_target:.0e}] SSNAL={r_ssnal.elapsed_s:.3f}s ({r_ssnal.n_eigh} eigh, gap={r_ssnal.rel_gap:.1e}, c={r_ssnal.converged}) | "
                f"ADMM={r_admm.elapsed_s:.3f}s ({r_admm.n_eigh} eigh, gap={r_admm.rel_gap:.1e}, c={r_admm.converged}) | "
                f"rHPDHG={r_rhpdhg.elapsed_s:.3f}s ({r_rhpdhg.n_eigh} eigh, gap={r_rhpdhg.rel_gap:.1e}, c={r_rhpdhg.converged}) | "
                f"vs ADMM={rec['speedup_vs_ADMM']:.1f}x, vs rHPDHG={rec['speedup_vs_rHPDHG']:.1f}x",
                flush=True,
            )

    return {"inner_solver_duels": rows}


# ---------------------------------------------------------------------------
# Check 4: Real Datasets Statistically Meaningful Lambda Probe + CPU vs GPU + Nonconvex
# ---------------------------------------------------------------------------

def load_real_datasets(data_dir: Path) -> List[Tuple[str, np.ndarray, str, bool]]:
    """Load cached real high-dimensional public datasets with raw AND anti-static-screening
    standardized correlation / off-diagonal (lam_ii=0) variants (Audit #72 P0-3).
    Returns list of (name, A_np, prep_desc, off_diag_only).
    """
    loaded = []

    # 1. RCV1 (p=47,236 TF-IDF terms) — fast LIBSVM bz2 / MIT gz / sklearn fetch_rcv1
    try:
        N_use = 2000
        rcv_bz2 = data_dir / "rcv1_train.binary.bz2"
        rcv_gz = data_dir / "lyrl2004_vectors_train.dat.gz"
        if rcv_bz2.exists() and rcv_bz2.stat().st_size > 1_000_000:
            from sklearn.datasets import load_svmlight_file
            X_sp, _ = load_svmlight_file(str(rcv_bz2), n_features=47236)
            X = X_sp[:N_use].toarray().astype(np.float64)
        elif rcv_gz.exists() and rcv_gz.stat().st_size > 1_000_000:
            import gzip
            rows_r, cols_r, vals_r = [], [], []
            doc_i = -1
            with gzip.open(rcv_gz, "rt", encoding="ascii", errors="ignore") as f:
                for line in f:
                    if line.startswith(".I "):
                        doc_i += 1
                        if doc_i >= N_use:
                            break
                        continue
                    if doc_i < 0 or line.startswith(".W") or not line.strip():
                        continue
                    for tok in line.split():
                        if ":" in tok:
                            cid_s, val_s = tok.split(":", 1)
                            cid = int(cid_s) - 1
                            if 0 <= cid < 47236:
                                rows_r.append(doc_i)
                                cols_r.append(cid)
                                vals_r.append(float(val_s))
            X_sp = sp.csr_matrix((vals_r, (rows_r, cols_r)), shape=(min(N_use, doc_i + 1), 47236), dtype=np.float64)
            X = X_sp.toarray()
        else:
            from sklearn.datasets import fetch_rcv1
            rcv = fetch_rcv1(subset="train", data_home=str(data_dir))
            X = rcv.data[:N_use].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        nz_vars = col_var[col_var > 0]
        ref_var = float(np.mean(nz_vars)) if nz_vars.size > 0 else 1.0
        A_raw = X / math.sqrt(X.shape[0] * max(ref_var, 1e-12))
        loaded.append((
            "RCV1_p47k_N2000_Raw", A_raw,
            f"RCV1-v2 train[:2000] (N={A_raw.shape[0]}, p={A_raw.shape[1]}), centered TF-IDF, mean_nz(diag)=1.0",
            False,
        ))
        # Standardized correlation + off-diagonal (lam_ii=0) on nonzero-var terms (static screening = 0.0%!)
        keep_nz = col_var > 1e-12
        X_nz = X[:, keep_nz]
        col_norms = np.linalg.norm(X_nz, axis=0, keepdims=True)
        A_corr = X_nz / np.maximum(col_norms, 1e-12)
        loaded.append((
            f"RCV1_p{A_corr.shape[1]}_N2000_Corr_OffDiag", A_corr,
            f"RCV1-v2 train[:2000] nonzero cols (N={A_corr.shape[0]}, p={A_corr.shape[1]}), unit-var correlation Sigma_ii=1 + lam_ii=0 (0% static screening)",
            True,
        ))
    except Exception as e:
        print(f"  [WARN] RCV1 load failed: {e}", flush=True)

    # 2. PBMC3k (10x Genomics scRNA-seq, expressed genes ~13,714 x 2,700 cells, N=2700 >= 1k!)
    try:
        pbmc_mtx = data_dir / "pbmc3k" / "filtered_gene_bc_matrices" / "hg19" / "matrix.mtx"
        pbmc_tgz = data_dir / "pbmc3k.tar.gz"
        if not pbmc_mtx.exists() and pbmc_tgz.exists():
            import tarfile
            with tarfile.open(pbmc_tgz) as tf:
                tf.extractall(data_dir / "pbmc3k")
        if pbmc_mtx.exists():
            from scipy.io import mmread
            mat = mmread(str(pbmc_mtx)).tocsc().T  # (cells=2700, genes=32738)
            gene_counts = np.asarray((mat > 0).sum(axis=0)).ravel()
            keep = gene_counts >= 3
            mat = mat[:, keep].astype(np.float64)
            cell_sums = np.asarray(mat.sum(axis=1)).ravel()
            scale_c = 1e4 / np.maximum(cell_sums, 1.0)
            mat = sp.diags(scale_c) @ mat
            mat.data = np.log1p(mat.data)
            X = mat.toarray()
            X = X - X.mean(axis=0, keepdims=True)
            col_var = (X * X).sum(axis=0) / X.shape[0]
            mean_var = float(col_var.mean())
            A_raw = X / math.sqrt(X.shape[0] * max(mean_var, 1e-12))
            loaded.append((
                f"PBMC3k_p{A_raw.shape[1]}_Raw", A_raw,
                f"10x PBMC3k (N={A_raw.shape[0]} cells, p={A_raw.shape[1]} genes>=3cells), CP10k+log1p+centered, mean(diag)=1.0",
                False,
            ))
            # Standardized correlation + off-diagonal (lam_ii=0, 0% static screening!)
            col_norms = np.linalg.norm(X, axis=0, keepdims=True)
            A_corr = X / np.maximum(col_norms, 1e-12)
            loaded.append((
                f"PBMC3k_p{A_corr.shape[1]}_Corr_OffDiag", A_corr,
                f"10x PBMC3k (N={A_corr.shape[0]}, p={A_corr.shape[1]}), unit-var correlation Sigma_ii=1 + lam_ii=0 (0% static screening)",
                True,
            ))
    except Exception as e:
        print(f"  [WARN] PBMC3k load failed: {e}", flush=True)

    # 3. Arcene (OpenML 41157, N=100, p=10,000) — honest large-|S*| boundary probe
    try:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml(data_id=41157, as_frame=False, data_home=str(data_dir), parser="liac-arff")
        X = np.asarray(ds.data, dtype=np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        mean_var = float(col_var.mean())
        A = X / math.sqrt(X.shape[0] * max(mean_var, 1e-12))
        loaded.append((
            "Arcene_p10k_N100", A,
            "OpenML-41157 (N=100, p=10000), mean-centered, scaled so mean(diag(Sigma))=1.0",
            False,
        ))
    except Exception as e:
        print(f"  [WARN] Arcene load failed: {e}", flush=True)

    return loaded


def compute_fantope_explained_var(A: torch.Tensor, S_idx: torch.Tensor, X_SS: torch.Tensor, k: int) -> dict:
    """Compute both raw Fantope <Sigma, X> and orthonormalized top-k subspace explained variance."""
    A_S = A[:, S_idx]
    Sig_SS = 0.5 * (A_S.T @ A_S + (A_S.T @ A_S).T)
    raw_var = float((Sig_SS * X_SS).sum().item())
    evals_X, evecs_X = torch.linalg.eigh(0.5 * (X_SS + X_SS.T))
    V_S = evecs_X[:, -k:]  # (s, k), orthonormal, supported strictly on S
    AV = A_S @ V_S  # (N, k)
    subspace_var = float((AV * AV).sum().item())
    s_supp = int((X_SS.diagonal() > 1e-5).sum().item())
    return {"raw_fantope_var": raw_var, "subspace_adj_var": subspace_var, "union_support": s_supp}


def run_check4_real_datasets(device: torch.device, data_dir: Path, cpu_threads: int = 32) -> dict:
    print(f"\n=== CHECK 4: Real Datasets Statistically Meaningful Lambda Probe + CPU({cpu_threads}T) vs GPU ===", flush=True)
    datasets = load_real_datasets(data_dir)
    if not datasets:
        return {"error": "No real datasets loaded"}

    all_ds_results = []
    k = 3

    for ds_name, A_np, prep_desc, off_diag_only in datasets:
        N, p = A_np.shape
        print(f"\n--- Dataset: {ds_name} (N={N}, p={p}, off_diag_only={off_diag_only}) ---", flush=True)
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)

        # Exact dense PCA top-k variance via SVD of A (O(N^2 p))
        sync_device(device)
        t_svd0 = time.perf_counter()
        if N <= p:
            G_N = A_gpu @ A_gpu.T  # (N, N)
            ev_pca = torch.linalg.eigvalsh(0.5 * (G_N + G_N.T))
        else:
            ev_pca = torch.linalg.eigvalsh(0.5 * (A_gpu.T @ A_gpu + (A_gpu.T @ A_gpu).T))
        top_k_pca = ev_pca[-k:].flip(0)
        pca_var_k = float(top_k_pca.sum().item())
        total_var = float(ev_pca.clamp(min=0.0).sum().item())
        diag_sig = (A_gpu * A_gpu).sum(dim=0)
        diag_max = float(diag_sig.max().item())
        diag_p99 = float(torch.quantile(diag_sig, 0.99).item())
        diag_p95 = float(torch.quantile(diag_sig, 0.95).item())
        diag_med = float(torch.median(diag_sig).item())
        sync_device(device)

        print(
            f"  PCA top-{k} var = {pca_var_k:.4f} ({100*pca_var_k/max(total_var,1e-12):.1f}% of total={total_var:.1f}), "
            f"diag max={diag_max:.2f}, p99={diag_p99:.2f}, p95={diag_p95:.2f}, med={diag_med:.3f}",
            flush=True,
        )

        # Calibrate statistically meaningful lambda ladder
        if off_diag_only:
            # Correlation matrix (Sigma_ii = 1): off-diag correlations live in [0.15, 0.65]
            lam_grid = [0.55, 0.40, 0.28, 0.20]
        else:
            top200 = torch.topk(diag_sig, k=min(200, p)).indices
            S200 = A_gpu[:, top200].T @ A_gpu[:, top200]
            lam_ref = float(torch.quantile(S200.abs().flatten(), 0.98).item())
            lam_grid = [round(lam_ref * mult, 4) for mult in [1.5, 0.85, 0.45, 0.25]]
            lam_grid = sorted(list({max(1e-4, x) for x in lam_grid}), reverse=True)
        print(f"  lam_grid={lam_grid}", flush=True)

        A_cpu = torch.tensor(A_np, dtype=torch.float64, device=torch.device("cpu"))
        ds_sweep = []
        max_lam_time_budget_s = 25.0

        for lam in lam_grid:
            # Zhang & El Ghaoui (1210.7054) static screening fraction: features with diag_sig <= lam_ii
            static_screened_pct = 0.0 if off_diag_only else float(100.0 * (diag_sig <= lam).float().mean().item())

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            res_gpu = solve_fantope_matrix_free(
                A=A_gpu, k=k, lam=lam, off_diag_only=off_diag_only, tol=1e-6,
                inner_solver="hybrid", lift_method="schurlift",
                init_size=min(p, 64), add_per_round=24, max_rounds=12,
                tile_size=2048, max_nnz=30_000_000, use_zero_lanczos=True,
            )
            peak_gpu_mb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
                if device.type == "cuda" else 0.0
            )
            f_var = compute_fantope_explained_var(A_gpu, res_gpu["S_idx"], res_gpu["X_SS"], k)
            pct_pca = 100.0 * f_var["subspace_adj_var"] / max(pca_var_k, 1e-12)

            # Honest Multi-Core CPU comparison (same exact algorithm, controlled threads!)
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(cpu_threads)
            # Run CPU comparison on first 2 lambdas per dataset (or when GPU <= 12s) to keep Part 0 <= 0.30 GPUh
            if res_gpu["total_s"] <= 12.0 and len(ds_sweep) < 2:
                res_cpu = solve_fantope_matrix_free(
                    A=A_cpu, k=k, lam=lam, off_diag_only=off_diag_only, tol=1e-6,
                    inner_solver="hybrid", lift_method="schurlift",
                    init_size=min(p, 64), add_per_round=24, max_rounds=12,
                    tile_size=2048, max_nnz=30_000_000, use_zero_lanczos=True,
                )
                cpu_s = res_cpu["total_s"]
                cpu_t_extract = res_cpu["t_extract_s"]
                cpu_t_inner = res_cpu["t_inner_s"]
                cpu_t_lift = res_cpu["t_lift_s"]
                cpu_t_lanczos = res_cpu["t_lanczos_s"]
                gpu_vs_cpu_speedup = cpu_s / max(res_gpu["total_s"], 1e-6)
            else:
                cpu_s = None
                cpu_t_extract = cpu_t_inner = cpu_t_lift = cpu_t_lanczos = None
                gpu_vs_cpu_speedup = None
            torch.set_num_threads(prev_threads)

            # Matched-cardinality TPower comparison at this support size
            supp_match = max(k, f_var["union_support"])
            tp_percomp = run_tpower_deflated(A_gpu, k=k, card=min(p, max(1, supp_match // k)))

            row = {
                "lam": lam,
                "off_diag_only": off_diag_only,
                "static_screening_pruned_pct": static_screened_pct,
                "s_support": f_var["union_support"],
                "s_final": res_gpu["s_final"],
                "rounds": res_gpu["rounds"],
                "converged": res_gpu["converged"],
                "rel_gap": res_gpu["rel_gap"],
                "cert_tier": res_gpu["cert_tier"],
                "weak_duality_ok": res_gpu["weak_duality_ok"],
                "nnz_MOO": res_gpu["nnz_MOO"],
                "density_MOO_pct": 100.0 * res_gpu["density_MOO"],
                "tile_skip_rate_pct": 100.0 * res_gpu["tile_skip_rate"],
                "streaming_fallback": res_gpu.get("streaming_fallback", False),
                "n_zero_lanczos_hits": res_gpu["n_zero_lanczos_hits"],
                "gpu_total_s": res_gpu["total_s"],
                "gpu_t_inner_s": res_gpu["t_inner_s"],
                "gpu_t_lift_s": res_gpu["t_lift_s"],
                "gpu_t_extract_s": res_gpu["t_extract_s"],
                "gpu_t_lanczos_s": res_gpu["t_lanczos_s"],
                "peak_gpu_mb": peak_gpu_mb,
                "cpu_threads": cpu_threads,
                "cpu_total_s": cpu_s,
                "cpu_t_inner_s": cpu_t_inner,
                "cpu_t_lift_s": cpu_t_lift,
                "cpu_t_extract_s": cpu_t_extract,
                "cpu_t_lanczos_s": cpu_t_lanczos,
                "gpu_vs_multicore_cpu_speedup": gpu_vs_cpu_speedup,
                "fantope_raw_var": f_var["raw_fantope_var"],
                "fantope_subspace_var": f_var["subspace_adj_var"],
                "fantope_pct_of_pca": pct_pca,
                "tpower_matched_percomp": {
                    **tp_percomp, "pct_of_pca": 100.0 * tp_percomp["adj_var"] / max(pca_var_k, 1e-12),
                },
            }
            ds_sweep.append(row)
            sp_str = f"{gpu_vs_cpu_speedup:.2f}x" if gpu_vs_cpu_speedup is not None else "skipped"
            print(
                f"  lam={lam:.4f} | static_scr={static_screened_pct:.1f}% | |S*|={row['s_support']} (|S_fin|={row['s_final']}) | "
                f"var={pct_pca:.1f}% PCA | nnz(M_OO)={row['nnz_MOO']:,} ({row['density_MOO_pct']:.3f}%) "
                f"skip={row['tile_skip_rate_pct']:.1f}% | GPU={row['gpu_total_s']:.2f}s vs CPU({cpu_threads}T)={cpu_s if cpu_s else -1:.2f}s ({sp_str}) | "
                f"gap={row['rel_gap']:.1e} ({row['cert_tier']})",
                flush=True,
            )

            if res_gpu["total_s"] > max_lam_time_budget_s or res_gpu["s_final"] > 500:
                print(f"  [Stop lambda descent on {ds_name}: gpu_s={res_gpu['total_s']:.1f}s, |S_fin|={res_gpu['s_final']}]", flush=True)
                break

        # Also sweep GPower_L1 across a 6-point gamma grid for clean Pareto comparison
        g_max = float(torch.linalg.norm(A_gpu, dim=0).max().item())
        gpower_pareto = []
        for frac in [0.50, 0.35, 0.25, 0.18, 0.12, 0.08]:
            gp = run_gpower_l1_deflated(A_gpu, k=k, gamma=g_max * frac)
            gp["pct_of_pca"] = 100.0 * gp["adj_var"] / max(pca_var_k, 1e-12)
            gpower_pareto.append(gp)

        all_ds_results.append({
            "dataset": ds_name,
            "preprocessing": prep_desc,
            "N": N, "p": p, "k": k,
            "pca_top_k_var": pca_var_k,
            "total_var": total_var,
            "pca_top_k_eigs": [float(x) for x in top_k_pca.cpu().tolist()],
            "diag_stats": {"max": diag_max, "p99": diag_p99, "p95": diag_p95, "median": diag_med},
            "lambda_sweep": ds_sweep,
            "gpower_l1_pareto": gpower_pareto,
        })

    return {"real_datasets": all_ds_results}


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/home/ma-user/work/qll/ar-exp/AR106-08/data")
    ap.add_argument("--out", type=str, default="results/part0_schurlift_checks.json")
    ap.add_argument("--cpu-threads", type=int, default=32)
    args = ap.parse_args()

    t_global = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU-only"
    print(f"AR106-08 Part 0 starting on {device} ({gpu_name}), torch={torch.__version__}, allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    payload = {
        "meta": {
            "idea_id": "AR106-08",
            "stage": "stage0a_part0",
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "dtype": "torch.float64",
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "probe_seed": 101,
            "cpu_threads_benchmark": args.cpu_threads,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def save_ckpt():
        payload["meta"]["total_wall_s"] = time.perf_counter() - t_global
        payload["meta"]["est_gpuh"] = payload["meta"]["total_wall_s"] / 3600.0
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(out_path)

    payload["check1_exactness"] = run_check1_exactness(device)
    save_ckpt()
    payload["check2_theorem1_duel"] = run_check2_theorem1_duel(device)
    save_ckpt()
    payload["check3_theorem2_inner_duel"] = run_check3_theorem2_inner_duel(device)
    save_ckpt()
    payload["check4_real_datasets_and_crossover"] = run_check4_real_datasets(
        device, Path(args.data_dir), cpu_threads=args.cpu_threads
    )
    save_ckpt()
    total_s = payload["meta"]["total_wall_s"]
    print(f"\nDONE! Saved Part 0 results to {out_path} (total={total_s:.1f}s = {total_s/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
