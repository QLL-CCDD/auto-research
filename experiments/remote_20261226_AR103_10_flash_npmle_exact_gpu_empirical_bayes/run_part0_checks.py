#!/usr/bin/env python3
"""
AR103-10 (FlashNPMLE) Stage-0a Part 0 Verification & A100 Roofline Suite.

Executes all 4 pre-registered Part 0 checks (<= 0.25 GPUh on single A100 FP64):
  1. FP64 Exactness Parity (< 1e-10) vs Clarabel (Rust IPM) & Dense Mix-SQP
     on medium-scale (N, M <= 5,000) full-covariance 2D/3D Gaussian &
     varying-exposure Poisson instances.
  2. Theorem 1 (IS-Safe Permanent Screening) Zero False Deletions across
     clustered, heavy-tailed/Cauchy, extreme kappa=1000, Poisson, and flat-1D
     stress regimes + direct comparison vs Harman & Pronzato (2007) (gate >= 10x).
  3. Proposition 3 (Scale-Stratified Median-Split KD-Tree Tile Bounds) Zero
     Underestimation (<= 1e-13) on randomly rotated anisotropic full-cov Sigma_i
     (kappa=100) and varying-exposure Poisson (y_i=0 & large y_i) + real pruning
     rates (d=2, 3, 5, KD-tree vs Morton) & GPU tree-build wall time.
  4. A100 Roofline Probe (N=M=50k / 100k / 200k): 1-sweep Brute-Force Flash
     FP64 vs KD-Tree B&B FP64 (pure kernel & incl. build) + 50k end-to-end
     FlashNPMLE vs Veto-1A+WS / Veto-1A mini-duel.

Output: results/part0_flashnpmle_checks.json (atomic UTF-8 JSON, no BOM).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_COMMON_DIR = Path(__file__).resolve().parents[1] / "common"
if _COMMON_DIR.is_dir() and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
try:
    import tier1_harness  # noqa: F401
except ImportError:
    tier1_harness = None  # standalone remote execution without full repo tree

from flash_npmle_core import (
    _sym_pack_matrix,
    build_gaussian_tiled_index,
    build_poisson_tiled_index,
    eval_gaussian_logL_active,
    eval_poisson_logL_active,
    gauss_brute_price_gpu,
    gauss_kdtree_price_gpu,
    harman_pronzato_threshold,
    is_safe_upper_bound,
    poisson_brute_price_gpu,
    poisson_kdtree_price_gpu,
    solve_clarabel_exact_cpu,
    solve_gaussian_npmle,
    solve_mix_sqp_exact_cpu,
    solve_poisson_npmle,
)


# =============================================================================
# Synthetic Scientific Data Generators (Deterministic Seeded FP64)
# =============================================================================

def _random_orthonormal_batch(rng: np.random.Generator, N: int, d: int) -> np.ndarray:
    A = rng.standard_normal((N, d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    signs[signs == 0] = 1.0
    return Q * signs[:, None, :]


def make_gaussian_problem(
    N: int,
    M: int,
    d: int,
    seed: int = 42,
    kappa: float = 100.0,
    sigma_span: float = 10.0,
    snr: float = 30.0,
    mode: str = "gaia_clustered",
    random_rotations: bool = True,
    cluster_spread_mult: float = 0.25,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Generate full-covariance heteroscedastic Gaussian exemplar NPMLE problems:
      - gaia_clustered: multi-cluster + filamentary prior, correlated or randomly
        rotated anisotropic Sigma_i with condition number `kappa` and scale span `sigma_span`.
      - heavy_tail_cauchy: Student-t (nu=1.5) prior with extreme outliers & 100x sigma span.
      - flat_1d_smooth: dense 1D smooth Gaussian prior (honest boundary test).
    """
    rng = np.random.default_rng(seed)

    if mode == "flat_1d_smooth":
        assert d == 1
        mu = rng.normal(0.0, 3.0, size=(N, 1))
        sig = np.ones((N, 1), dtype=np.float64)
        X = mu + rng.normal(0.0, 1.0, size=(N, 1)) * sig
        Sigma = np.ones((N, 1, 1), dtype=np.float64)
        Theta = np.linspace(X.min(), X.max(), M, dtype=np.float64)[:, None]
    else:
        # Base scale distribution spanning `sigma_span`
        base_sig = 1.0
        if sigma_span > 1.0:
            log_s = rng.uniform(0.0, math.log(sigma_span), size=N)
            sig_max = base_sig * np.exp(log_s) / math.sqrt(sigma_span)
        else:
            sig_max = np.full(N, base_sig, dtype=np.float64)

        # Eigenvalues of Sigma_i from sig_max^2 down to sig_max^2 / kappa
        if d == 1:
            eigs = (sig_max[:, None] ** 2)
        else:
            ratios = np.geomspace(1.0, 1.0 / float(kappa), d)
            eigs = (sig_max[:, None] ** 2) * ratios[None, :]

        if random_rotations:
            Q = _random_orthonormal_batch(rng, N, d)
        else:
            # Gaia-like: spatially correlated / partially aligned proper-motion ridges (3 local frames + small jitter)
            n_frames = 3
            Q_base = _random_orthonormal_batch(rng, n_frames, d)
            frame_id = rng.integers(0, n_frames, size=N)
            Q = Q_base[frame_id]
            # Add small angle jitter (~6 degrees)
            jitter = rng.normal(0.0, 0.1, size=(N, d, d))
            skew = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
            # Cayley transform (I - S)^{-1}(I + S) is exact orthogonal
            eye = np.broadcast_to(np.eye(d), (N, d, d))
            Q_jit = np.linalg.solve(eye - skew, eye + skew)
            Q = np.einsum("nij,njk->nik", Q_jit, Q)

        Sigma = np.einsum("nij,nj,nkj->nik", Q, eigs, Q)
        Sigma = 0.5 * (Sigma + np.swapaxes(Sigma, -1, -2))

        # Generate latent means mu_i
        scale_ref = float(np.median(sig_max))
        if mode == "heavy_tail_cauchy":
            # Heavy-tailed Student-t(nu=1.5) + 2% extreme outliers
            g = rng.standard_normal((N, d))
            chi = rng.chisquare(1.5, size=(N, 1))
            mu = g / np.sqrt(chi / 1.5) * (6.0 * scale_ref)
            # Clip extreme infinite-like draws at 120 * scale_ref so problem stays finite
            mu = np.clip(mu, -120.0 * scale_ref, 120.0 * scale_ref)
        else:
            # Clustered Gaia-like mixture with diameter ~ snr * scale_ref
            n_clusters = 6 if d == 2 else (8 if d == 3 else 10)
            centers = rng.uniform(-0.5 * snr * scale_ref, 0.5 * snr * scale_ref, size=(n_clusters, d))
            c_weights = rng.dirichlet(np.ones(n_clusters) * 1.5)
            cid = rng.choice(n_clusters, size=N, p=c_weights)
            # Realistic cluster intrinsic dispersion scaled by cluster_spread_mult * scale_ref
            cluster_spread = cluster_spread_mult * scale_ref
            mu = centers[cid] + rng.normal(0.0, cluster_spread, size=(N, d))

        # Sample X_i ~ N(mu_i, Sigma_i)
        L_chol = np.linalg.cholesky(Sigma)
        eps = rng.standard_normal((N, d))
        X = mu + np.einsum("nij,nj->ni", L_chol, eps)

        # Exemplar candidate atoms Theta (M == N -> exact exemplar; M < N -> random subset)
        if M == N:
            Theta = X.copy()
        elif M < N:
            idx_m = rng.choice(N, size=M, replace=False)
            Theta = X[idx_m].copy()
        else:
            extra = rng.uniform(X.min(axis=0), X.max(axis=0), size=(M - N, d))
            Theta = np.vstack([X, extra])

    X_t = torch.from_numpy(X).to(device=device, dtype=torch.float64)
    Sigma_t = torch.from_numpy(Sigma).to(device=device, dtype=torch.float64)
    P_t = torch.linalg.inv(Sigma_t)
    P_t = 0.5 * (P_t + P_t.transpose(-1, -2))
    sign, logdet = torch.linalg.slogdet(Sigma_t)
    assert (sign > 0).all(), "Sigma not positive definite!"
    log_c_t = -0.5 * (d * math.log(2.0 * math.pi) + logdet)
    Theta_t = torch.from_numpy(Theta).to(device=device, dtype=torch.float64)

    return {"X": X_t, "Sigma": Sigma_t, "P": P_t, "log_c": log_c_t, "Theta": Theta_t}


def make_poisson_problem(
    N: int,
    M: int,
    seed: int = 42,
    exposure_span: float = 100.0,
    heavy_tail: bool = False,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Generate varying-exposure Poisson g-modeling benchmark (10x scRNA-seq style):
      - Exposures s_i log-uniform across `exposure_span` (e.g. 0.1 to 10.0)
      - Multi-modal + zero-rich + large-count (y_i > 200) mixture rates
    """
    rng = np.random.default_rng(seed)
    s = np.exp(rng.uniform(math.log(0.1), math.log(0.1 * exposure_span), size=N))

    if heavy_tail:
        comps = np.array([0.02, 0.3, 2.0, 12.0, 60.0, 140.0])
        probs = np.array([0.25, 0.25, 0.20, 0.15, 0.10, 0.05])
    else:
        comps = np.array([0.05, 0.8, 4.5, 22.0, 75.0])
        probs = np.array([0.28, 0.27, 0.22, 0.15, 0.08])

    cid = rng.choice(len(comps), size=N, p=probs)
    true_rate = comps[cid] * np.exp(rng.normal(0.0, 0.15, size=N))
    lam = s * true_rate
    y = rng.poisson(lam).astype(np.float64)

    # Ensure explicit presence of y_i == 0 and large y_i > 200
    if not np.any(y == 0):
        y[0] = 0.0
    if np.max(y) < 200:
        y[-1] = 250.0
        s[-1] = 2.0

    # Candidate rates Theta > 0 covering empirical rates y/s cleanly
    yhat = y / s
    pos_min = max(1e-4, float(np.min(yhat[yhat > 0])) * 0.5) if np.any(yhat > 0) else 1e-3
    pos_max = max(float(np.max(yhat)) * 1.05, 1.0)
    # Mix of log-spaced grid + exemplar empirical rates
    n_grid = M // 2
    n_ex = M - n_grid
    th_grid = np.geomspace(pos_min, pos_max, n_grid)
    ex_idx = rng.choice(N, size=n_ex, replace=(n_ex > N))
    th_ex = np.clip(yhat[ex_idx], pos_min, pos_max)
    Theta = np.unique(np.concatenate([th_grid, th_ex]))
    # Ensure exact M atoms if unique shrunk it
    if Theta.size < M:
        extra = np.geomspace(pos_min * 0.9, pos_max * 1.02, M - Theta.size + 10)
        Theta = np.concatenate([Theta, extra])[:M]
    else:
        Theta = Theta[:M]
    rng.shuffle(Theta)

    # Exact log_c_i = log K(y_i, yhat_i) = y_i*log(y_i) - y_i - lgamma(y_i+1) for y_i > 0, else 0
    from scipy.special import gammaln
    log_c = np.zeros(N, dtype=np.float64)
    pos = y > 0
    log_c[pos] = y[pos] * np.log(y[pos]) - y[pos] - gammaln(y[pos] + 1.0)

    return {
        "y": torch.from_numpy(y).to(device=device, dtype=torch.float64),
        "s": torch.from_numpy(s).to(device=device, dtype=torch.float64),
        "log_c": torch.from_numpy(log_c).to(device=device, dtype=torch.float64),
        "Theta": torch.from_numpy(Theta).to(device=device, dtype=torch.float64),
        "n_zeros": int(np.sum(y == 0)),
        "max_y": float(np.max(y)),
    }


def _compute_exact_full_gap_gauss(prob: Dict[str, torch.Tensor], active_idx: torch.Tensor, w_act: torch.Tensor) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    L_hat, row_m = eval_gaussian_logL_active(prob["X"], prob["P"], prob["Theta"][active_idx])
    log_g = row_m + torch.log((L_hat @ w_act).clamp_min(1e-300))
    X_T = prob["X"].T.contiguous()
    P_tri_T = _sym_pack_matrix(prob["P"]).T.contiguous()
    Th_T = prob["Theta"].T.contiguous()
    D_ex, Var_ex, R_ex = gauss_brute_price_gpu(X_T, P_tri_T, log_g, Th_T)
    gap_ex = math.log(max(1.0, float(D_ex.max().item())))
    return gap_ex, D_ex, Var_ex, R_ex


def _compute_exact_full_gap_poisson(prob: Dict[str, torch.Tensor], active_idx: torch.Tensor, w_act: torch.Tensor) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    L_hat, row_m = eval_poisson_logL_active(prob["y"], prob["s"], prob["Theta"][active_idx])
    log_g = row_m + torch.log((L_hat @ w_act).clamp_min(1e-300))
    yhat = prob["y"] / prob["s"]
    D_ex, Var_ex, R_ex = poisson_brute_price_gpu(prob["s"], yhat, log_g, prob["Theta"])
    gap_ex = math.log(max(1.0, float(D_ex.max().item())))
    return gap_ex, D_ex, Var_ex, R_ex


# =============================================================================
# PART 0 — CHECK 1: FP64 Exactness Benchmark Parity (< 1e-10)
# =============================================================================

def run_check1_exactness_parity(use_clarabel: bool = True) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[Part 0 / Check 1] FP64 Exactness Benchmark Parity (< 1e-10)")
    print("=" * 72, flush=True)
    if use_clarabel:
        try:
            import clarabel  # noqa: F401
        except ImportError:
            print("  [NOTE] clarabel not installed in this env; using exact Mix-SQP + full KKT dual-gap oracle.", flush=True)
            use_clarabel = False

    cases = [
        ("gauss2d_aniso_500", "gauss", dict(N=500, M=500, d=2, seed=101, kappa=100.0, sigma_span=10.0, random_rotations=True, cluster_spread_mult=1.2), True),
        ("gauss3d_aniso_500", "gauss", dict(N=500, M=500, d=3, seed=102, kappa=100.0, sigma_span=10.0, random_rotations=True, cluster_spread_mult=1.2), True),
        ("poisson_varexp_500", "poisson", dict(N=500, M=500, seed=103, exposure_span=100.0), True),
        ("gauss2d_gaia_2000", "gauss", dict(N=2000, M=2000, d=2, seed=104, kappa=100.0, sigma_span=10.0, random_rotations=False, cluster_spread_mult=0.25), False),
        ("gauss3d_gaia_3000", "gauss", dict(N=3000, M=3000, d=3, seed=105, kappa=100.0, sigma_span=10.0, random_rotations=False, cluster_spread_mult=0.25), False),
        ("gauss2d_aniso_5000", "gauss", dict(N=5000, M=5000, d=2, seed=106, kappa=100.0, sigma_span=10.0, random_rotations=True, cluster_spread_mult=0.25), False),
        ("poisson_varexp_5000", "poisson", dict(N=5000, M=5000, seed=107, exposure_span=100.0, heavy_tail=True), False),
    ]

    results = []
    max_obj_err_all = 0.0
    max_exact_gap_all = 0.0
    all_pass = True

    for name, kind, kwargs, run_clarabel in cases:
        if kind == "gauss":
            prob = make_gaussian_problem(**kwargs)
            L_hat_full, row_m_full = eval_gaussian_logL_active(prob["X"], prob["P"], prob["Theta"], chunk_n=2048)
            row_shift_np = (row_m_full + prob["log_c"]).cpu().numpy()
            L_hat_np = L_hat_full.cpu().numpy()

            res_flash = solve_gaussian_npmle(
                prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"],
                tol=1e-11, use_kdtree=True, use_is_safe=True, use_warmstart=False,
                max_outer=80, max_add_per_round=48,
            )
            exact_gap, _, _, _ = _compute_exact_full_gap_gauss(prob, res_flash.active_idx, res_flash.active_weights)
        else:
            prob = make_poisson_problem(**kwargs)
            L_hat_full, row_m_full = eval_poisson_logL_active(prob["y"], prob["s"], prob["Theta"], chunk_n=2048)
            row_shift_np = (row_m_full + prob["log_c"]).cpu().numpy()
            L_hat_np = L_hat_full.cpu().numpy()

            res_flash = solve_poisson_npmle(
                prob["y"], prob["s"], prob["log_c"], prob["Theta"],
                tol=1e-11, use_kdtree=True, use_is_safe=True, use_warmstart=False,
                max_outer=80, max_add_per_round=32,
            )
            exact_gap, _, _, _ = _compute_exact_full_gap_poisson(prob, res_flash.active_idx, res_flash.active_weights)

        ref_sqp = solve_mix_sqp_exact_cpu(L_hat_np, row_shift_np, tol=1e-12)
        obj_err_sqp = abs(res_flash.objective - ref_sqp["objective"])

        clarabel_info = None
        obj_err_clarabel = None
        if run_clarabel and use_clarabel:
            ref_cl = solve_clarabel_exact_cpu(L_hat_np, row_shift_np, tol=1e-12)
            obj_err_clarabel = abs(res_flash.objective - ref_cl["objective"])
            clarabel_info = {
                "status": ref_cl["status"],
                "objective": ref_cl["objective"],
                "exact_gap": ref_cl["exact_gap"],
                "obj_diff_vs_flash": obj_err_clarabel,
                "wall_time_s": ref_cl["wall_time_s"],
            }

        case_max_err = max(obj_err_sqp, obj_err_clarabel or 0.0)
        max_obj_err_all = max(max_obj_err_all, case_max_err)
        max_exact_gap_all = max(max_exact_gap_all, exact_gap)
        case_pass = (case_max_err < 1e-10) and (exact_gap <= 1e-10)
        all_pass = all_pass and case_pass

        rec = {
            "name": name,
            "kind": kind,
            "N": kwargs["N"],
            "M": kwargs["M"],
            "d": kwargs.get("d", 1),
            "flash_objective": res_flash.objective,
            "flash_certified_gap": res_flash.certified_gap,
            "flash_exact_full_gap": exact_gap,
            "flash_active_k": int(res_flash.active_idx.numel()),
            "flash_screened_frac": res_flash.screened_frac,
            "flash_n_outer": res_flash.n_outer,
            "flash_wall_s": res_flash.wall_time_s,
            "mix_sqp_objective": ref_sqp["objective"],
            "mix_sqp_exact_gap": ref_sqp["exact_gap"],
            "mix_sqp_wall_s": ref_sqp["wall_time_s"],
            "obj_diff_vs_mix_sqp": obj_err_sqp,
            "clarabel": clarabel_info,
            "pass": case_pass,
        }
        results.append(rec)
        cl_str = f" | diff_Clarabel={obj_err_clarabel:.2e}" if obj_err_clarabel is not None else ""
        print(
            f"  {name:22s}: gap_exact={exact_gap:.2e} | diff_MixSQP={obj_err_sqp:.2e}{cl_str}"
            f" | k={res_flash.active_idx.numel():3d} | screened={res_flash.screened_frac*100:5.1f}%"
            f" | PASS={case_pass}",
            flush=True,
        )

    return {
        "pass": all_pass,
        "gate": "obj_diff < 1e-10 AND exact_full_gap <= 1e-10 across all 7 medium-scale instances",
        "max_obj_diff": max_obj_err_all,
        "max_exact_gap": max_exact_gap_all,
        "instances": results,
    }


# =============================================================================
# PART 0 — CHECK 2: Theorem 1 (IS-Safe) Zero False Deletions & vs Harman-Pronzato
# =============================================================================

def run_check2_is_safe_stress() -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[Part 0 / Check 2] Theorem 1 (IS-Safe) Zero False Deletions & vs Harman-Pronzato")
    print("=" * 72, flush=True)

    regimes = [
        ("clustered_2d_gaia", "gauss", dict(N=3000, M=3000, d=2, seed=201, kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=False), True),
        ("clustered_3d_gaia", "gauss", dict(N=3000, M=3000, d=3, seed=202, kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=False), True),
        ("heavy_tail_cauchy_2d", "gauss", dict(N=2000, M=2000, d=2, seed=203, kappa=100.0, sigma_span=100.0, mode="heavy_tail_cauchy", random_rotations=True), False),
        ("extreme_kappa1000_2d", "gauss", dict(N=2000, M=2000, d=2, seed=204, kappa=1000.0, sigma_span=100.0, snr=30.0, mode="gaia_clustered", random_rotations=True), False),
        ("poisson_heavy_tail_3000", "poisson", dict(N=3000, M=3000, seed=205, exposure_span=100.0, heavy_tail=True), False),
        ("flat_1d_smooth_guardrail", "gauss", dict(N=2000, M=2000, d=1, seed=206, mode="flat_1d_smooth"), False),
    ]

    target_deltas = [1e-2, 1e-3, 1e-4, 1e-6, 1e-8]
    total_false_deletions = 0
    total_atoms_deleted_checked = 0
    clustered_ratios_1e4_1e2: List[float] = []
    regime_reports = []

    for name, kind, kwargs, is_clustered_gate in regimes:
        if kind == "gauss":
            prob = make_gaussian_problem(**kwargs)
            # High-precision UNSCREENED reference solve (tol=1e-12)
            ref = solve_gaussian_npmle(
                prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"],
                tol=1e-12, use_kdtree=False, use_is_safe=False, use_warmstart=False,
                max_outer=80, max_add_per_round=48,
            )
            # Full FlashNPMLE solve WITH IS-Safe enabled
            scr = solve_gaussian_npmle(
                prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"],
                tol=1e-11, use_kdtree=True, use_is_safe=True, use_warmstart=False,
                max_outer=80, max_add_per_round=48, record_screen_trace=True,
            )
            exact_gap_scr, _, _, _ = _compute_exact_full_gap_gauss(prob, scr.active_idx, scr.active_weights)
        else:
            prob = make_poisson_problem(**kwargs)
            ref = solve_poisson_npmle(
                prob["y"], prob["s"], prob["log_c"], prob["Theta"],
                tol=1e-12, use_kdtree=False, use_is_safe=False, use_warmstart=False,
                max_outer=80, max_add_per_round=32,
            )
            scr = solve_poisson_npmle(
                prob["y"], prob["s"], prob["log_c"], prob["Theta"],
                tol=1e-11, use_kdtree=True, use_is_safe=True, use_warmstart=False,
                max_outer=80, max_add_per_round=32, record_screen_trace=True,
            )
            exact_gap_scr, _, _, _ = _compute_exact_full_gap_poisson(prob, scr.active_idx, scr.active_weights)

        # Ground-truth active support atoms from unscreened reference (w*_j > 1e-12)
        opt_support = ref.weights_full > 1e-12
        # Check false deletions along entire actual solve trajectory + controlled delta sweeps!
        # (a) Actual solve: compare final objective & exact full gap
        obj_diff = abs(scr.objective - ref.objective)

        # (b) Controlled-delta sweep: perturb w* toward uniform to achieve clean gaps delta in [1e-8, 1e-2]
        #     Evaluate exact (D_j, Var_j, R_j) and verify BOTH:
        #       - 0 false deletions of any atom with w*_j > 1e-12
        #       - IS-Safe vs Harman-Pronzato screening fraction
        N = kwargs["N"]
        M = kwargs["M"]
        device = ref.weights_full.device

        # Compute exact D_star at w* (to also verify D_j(w*) <= U_j(w) for ALL j!)
        if kind == "gauss":
            _, D_star, _, _ = _compute_exact_full_gap_gauss(prob, ref.active_idx, ref.active_weights)
        else:
            _, D_star, _, _ = _compute_exact_full_gap_poisson(prob, ref.active_idx, ref.active_weights)

        # Pick a non-optimal perturbation direction (uniform over all atoms)
        w_star = ref.weights_full
        u_dir = torch.full_like(w_star, 1.0 / float(M))

        delta_sweep = []
        false_del_regime = 0
        max_bound_violation = -1e9

        # Binary search mix parameter alpha in (0, 1) so exact gap(w_alpha) ~= target_delta
        for target_d in target_deltas:
            lo, hi = 1e-12, 0.95
            best_state = None
            for _bs in range(18):
                mid = math.sqrt(lo * hi)
                w_try = (1.0 - mid) * w_star + mid * u_dir
                act_try = torch.nonzero(w_try > 1e-15, as_tuple=False).squeeze(1)
                w_act_try = w_try[act_try]
                w_act_try = w_act_try / w_act_try.sum()
                if kind == "gauss":
                    gap_try, D_try, Var_try, R_try = _compute_exact_full_gap_gauss(prob, act_try, w_act_try)
                else:
                    gap_try, D_try, Var_try, R_try = _compute_exact_full_gap_poisson(prob, act_try, w_act_try)
                best_state = (gap_try, D_try, Var_try, R_try)
                if gap_try < target_d:
                    lo = mid
                else:
                    hi = mid
                if 0.7 * target_d <= gap_try <= 1.4 * target_d:
                    break

            gap_cur, D_cur, Var_cur, R_cur = best_state
            U_cur = is_safe_upper_bound(D_cur, D_cur, Var_cur, R_cur, gap_cur)
            # Check Theorem 1 inequality D_j(w*) <= U_j(w) across ALL M atoms
            viol = float((D_star - U_cur).max().item())
            max_bound_violation = max(max_bound_violation, viol)

            is_del = U_cur < 1.0 - 1e-12
            n_del = int(is_del.sum().item())
            false_del = int((is_del & opt_support).sum().item())
            false_del_regime += false_del
            total_false_deletions += false_del
            total_atoms_deleted_checked += n_del

            D_max_cur = float(D_cur.max().item())
            h_hp = harman_pronzato_threshold(D_max_cur, N)
            hp_del = D_cur < h_hp
            is_frac = n_del / float(M)
            hp_frac = float(hp_del.float().mean().item())
            ratio = (is_frac / hp_frac) if hp_frac > 0.0 else (float("inf") if is_frac > 0.0 else 1.0)

            if is_clustered_gate and (1e-4 <= target_d <= 1e-2):
                clustered_ratios_1e4_1e2.append(ratio)

            delta_sweep.append({
                "target_delta": target_d,
                "actual_delta": gap_cur,
                "is_safe_screened_frac": is_frac,
                "hp_screened_frac": hp_frac,
                "is_over_hp_ratio": ratio if math.isfinite(ratio) else "inf_hp_zero",
                "false_deletions": false_del,
                "max_Dstar_minus_U": viol,
            })

        # Also check that full screened solve did not lose objective quality (< 1e-10)
        regime_pass = (false_del_regime == 0) and (obj_diff < 1e-10) and (exact_gap_scr <= 1e-10) and (max_bound_violation <= 1e-11)
        regime_reports.append({
            "name": name,
            "kind": kind,
            "N": N,
            "M": M,
            "opt_support_k": int(opt_support.sum().item()),
            "solve_final_screened_frac": scr.screened_frac,
            "solve_obj_diff_vs_unscreened": obj_diff,
            "solve_exact_full_gap": exact_gap_scr,
            "false_deletions_total": false_del_regime,
            "max_Dstar_minus_U": max_bound_violation,
            "delta_sweep": delta_sweep,
            "pass": regime_pass,
        })

        s1e3 = [x for x in delta_sweep if x["target_delta"] == 1e-3][0]
        s1e4 = [x for x in delta_sweep if x["target_delta"] == 1e-4][0]
        print(
            f"  {name:24s}: false_del={false_del_regime} | max(D*-U)={max_bound_violation:+.2e}"
            f" | @1e-3 IS={s1e3['is_safe_screened_frac']*100:5.1f}% vs HP={s1e3['hp_screened_frac']*100:5.2f}%"
            f" | @1e-4 IS={s1e4['is_safe_screened_frac']*100:5.1f}% vs HP={s1e4['hp_screened_frac']*100:5.2f}%"
            f" | solve_scr={scr.screened_frac*100:5.1f}% | PASS={regime_pass}",
            flush=True,
        )

    # 2B. Proposition 2 N-scaling separation check (N = 3k, 10k, 50k, 100k on clustered 2D/3D Gaia-like)
    print("\n  [Proposition 2 N-Scaling Separation: IS-Safe vs Harman-Pronzato (delta ~ 1e-3..1e-2)]", flush=True)
    n_scaling_rows = []
    large_ratios_50k_100k = []
    for d_sc in [2, 3]:
        for N_sc in [3000, 10000, 50000, 100000]:
            prob_sc = make_gaussian_problem(
                N=N_sc, M=N_sc, d=d_sc, seed=260 + d_sc * 10 + (N_sc // 1000),
                kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=False,
            )
            # Obtain a genuine full-N iterate at realistic delta (~1e-3..1e-2) using FlashNPMLE (no IS-Safe yet)
            ws = solve_gaussian_npmle(
                prob_sc["X"], prob_sc["Sigma"], prob_sc["P"],
                prob_sc["log_c"], prob_sc["Theta"],
                tol=2e-3, use_kdtree=True, use_is_safe=False, use_warmstart=(N_sc > 4096),
                max_outer=12, max_add_per_round=48,
            )
            L_h, r_m = eval_gaussian_logL_active(prob_sc["X"], prob_sc["P"], prob_sc["Theta"][ws.active_idx])
            log_g_sc = r_m + torch.log((L_h @ ws.active_weights).clamp_min(1e-300))
            # Exact moments on all M=N_sc atoms via brute-force Flash pricer
            X_T = prob_sc["X"].T.contiguous()
            P_tri_T = _sym_pack_matrix(prob_sc["P"]).T.contiguous()
            Th_T = prob_sc["Theta"].T.contiguous()
            D_sc, Var_sc, R_sc = gauss_brute_price_gpu(X_T, P_tri_T, log_g_sc, Th_T)
            D_max_sc = float(D_sc.max().item())
            delta_sc = math.log(max(1.0, D_max_sc))
            # Evaluate at actual iterate delta_sc AND controlled delta_eval in {1e-3, 1e-4}
            for label, d_eval in [("actual_iterate_delta", delta_sc), ("fixed_delta_1e-3", 1e-3), ("fixed_delta_1e-4", 1e-4)]:
                D_max_eff = D_max_sc if label == "actual_iterate_delta" else math.exp(d_eval)
                U_sc = is_safe_upper_bound(D_sc, D_sc, Var_sc, R_sc, d_eval)
                is_f = float((U_sc < 1.0 - 1e-12).float().mean().item())
                h_hp = harman_pronzato_threshold(D_max_eff, N_sc)
                hp_f = float((D_sc < h_hp).float().mean().item())
                ratio = (is_f / hp_f) if hp_f > 0.0 else (float("inf") if is_f > 0.0 else 1.0)
                n_scaling_rows.append({
                    "d": d_sc,
                    "N": N_sc,
                    "eval_mode": label,
                    "delta": d_eval,
                    "is_safe_screened_frac": is_f,
                    "hp_screened_frac": hp_f,
                    "is_over_hp_ratio": ratio if math.isfinite(ratio) else "inf_hp_zero",
                })
                if N_sc >= 50000 and label in ("actual_iterate_delta", "fixed_delta_1e-3", "fixed_delta_1e-4"):
                    large_ratios_50k_100k.append(ratio)
                r_str = f"{ratio:.1f}x" if math.isfinite(ratio) else "inf(HP=0%)"
                print(
                    f"    d={d_sc} N={N_sc//1000:3d}k {label:20s} (d={d_eval:.1e}): IS={is_f*100:5.1f}% vs HP={hp_f*100:6.3f}% | ratio={r_str}",
                    flush=True,
                )
            del prob_sc, X_T, P_tri_T, Th_T, D_sc, Var_sc, R_sc
            torch.cuda.empty_cache()

    min_large_ratio = min(large_ratios_50k_100k) if large_ratios_50k_100k else 0.0
    min_3k_ratio = min(clustered_ratios_1e4_1e2) if clustered_ratios_1e4_1e2 else 0.0
    gate_10x_pass = min_large_ratio >= 10.0
    all_pass = (total_false_deletions == 0) and gate_10x_pass and all(r["pass"] for r in regime_reports)

    return {
        "pass": all_pass,
        "gate": "0 false deletions across all regimes AND >= 10x screening advantage over Harman-Pronzato on clustered 2D/3D at target scale (N=50k..100k, delta in [1e-4, 1e-3])",
        "total_false_deletions": total_false_deletions,
        "total_deleted_atoms_checked": total_atoms_deleted_checked,
        "min_3k_clustered_is_over_hp_ratio": min_3k_ratio if math.isfinite(min_3k_ratio) else "inf_hp_zero",
        "min_50k_100k_clustered_is_over_hp_ratio": min_large_ratio if math.isfinite(min_large_ratio) else "inf_hp_zero",
        "gate_10x_pass": gate_10x_pass,
        "regimes": regime_reports,
        "prop2_n_scaling_separation": n_scaling_rows,
    }


# =============================================================================
# PART 0 — CHECK 3: Proposition 3 Tile Bounds Zero Underestimation & Pruning Rate
# =============================================================================

def _verify_gaussian_tile_bounds_exact(
    prob: Dict[str, torch.Tensor],
    idx,
    log_g: torch.Tensor,
) -> Dict[str, float]:
    """
    Exhaustively check EVERY (I, J) tile pair against exact pointwise
    max_{i in B_I, j in B_J} r_{ij}(w) to verify zero underestimation (<= 1e-13).
    """
    device = log_g.device
    T_I, T_J, d, B = idx.T_I, idx.T_J, idx.d, idx.tile_size

    # Compute tile upper bound log_rbar_IJ via exact same formula as Triton Pass 1
    log_g_tile = log_g[idx.sample_orig_idx]
    inf_val = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    min_lg = torch.where(idx.sample_valid, log_g_tile, inf_val).min(dim=1).values
    log_psi_I = -min_lg  # (T_I,)

    # Compute exact Q_{I,J} in PyTorch FP64 matching kernel
    # Axis isotropic
    d_axis = torch.clamp(
        torch.maximum(idx.x_min[:, None, :] - idx.th_max[None, :, :], idx.th_min[None, :, :] - idx.x_max[:, None, :]),
        min=0.0,
    )  # (T_I, T_J, d)
    Q_iso = idx.lam_min_P[:, None] * (d_axis ** 2).sum(dim=-1)  # (T_I, T_J)

    # Eigenvector projected slabs
    # proj_c[i, j, m] = sum_k th_center[j, k] * V_I[i, k, m]
    proj_c = torch.einsum("jk,ikm->ijm", idx.th_center, idx.V_I)
    proj_h = torch.einsum("jk,ikm->ijm", idx.th_half, idx.V_I.abs())
    rho_j = torch.minimum(proj_h, idx.th_rad[None, :, None])
    gap1 = idx.v_min[:, None, :] - (proj_c + rho_j)
    gap2 = (proj_c - rho_j) - idx.v_max[:, None, :]
    raw_gap = torch.maximum(gap1, gap2)
    slack = 1e-13 * (proj_c.abs() + idx.v_min[:, None, :].abs() + idx.v_max[:, None, :].abs() + 1.0)
    dm = torch.clamp(raw_gap - slack, min=0.0)
    terms = (dm ** 2) / idx.mu_I[:, None, :]  # (T_I, T_J, d)
    Q_eig_max = terms.max(dim=-1).values
    Q_eig_sum = terms.sum(dim=-1) / idx.c_I[:, None]
    Q = torch.maximum(Q_iso, torch.maximum(Q_eig_max, Q_eig_sum))
    log_rbar = log_psi_I[:, None] - 0.5 * Q * (1.0 - 1e-12)
    rbar = torch.exp(torch.clamp(log_rbar, max=700.0))  # (T_I, T_J)

    # Exact pointwise max_{i in B_I, j in B_J} r_{ij}
    max_abs_under = -1e9
    max_rel_under = -1e9
    X_all = prob["X"][idx.sample_orig_idx]       # (T_I, B, d)
    P_all = prob["P"][idx.sample_orig_idx]       # (T_I, B, d, d)
    Th_all = prob["Theta"][idx.atom_orig_idx]    # (T_J, B, d)
    sv = idx.sample_valid                        # (T_I, B)
    av = idx.atom_valid                          # (T_J, B)

    # Loop over sample tiles I (e.g. 64 tiles for N=4096) in vectorized batches over all T_J
    for ti in range(T_I):
        Xi = X_all[ti][sv[ti]]          # (bi, d)
        Pi = P_all[ti][sv[ti]]          # (bi, d, d)
        lgi = log_g_tile[ti][sv[ti]]    # (bi,)
        bi = Xi.shape[0]
        # Compute exact q against all atoms in Th_all (T_J * B, d)
        Th_flat = Th_all.reshape(-1, d)
        # diff: (bi, M_pad, d) -> chunk over T_J to keep memory tiny
        for j0 in range(0, T_J, 16):
            j1 = min(T_J, j0 + 16)
            Th_blk = Th_all[j0:j1].reshape(-1, d)  # (c*B, d)
            diff = Xi[:, None, :] - Th_blk[None, :, :]  # (bi, c*B, d)
            q_ex = torch.einsum("nmd,nde,nme->nm", diff, Pi, diff).clamp_min(0.0)
            r_ex = torch.exp(-0.5 * q_ex - lgi[:, None])
            r_ex = r_ex.reshape(bi, j1 - j0, B)
            # Mask invalid atoms
            av_blk = av[j0:j1][None, :, :]  # (1, c, B)
            r_ex = torch.where(av_blk, r_ex, torch.zeros_like(r_ex))
            exact_tile_max = r_ex.amax(dim=(0, 2))  # (c,)
            rb_blk = rbar[ti, j0:j1]
            diff_u = exact_tile_max - rb_blk
            rel_u = diff_u / torch.clamp(exact_tile_max, min=1.0)
            max_abs_under = max(max_abs_under, float(diff_u.max().item()))
            max_rel_under = max(max_rel_under, float(rel_u.max().item()))

    return {
        "max_abs_underestimation": max_abs_under,
        "max_rel_underestimation": max_rel_under,
    }


def _verify_poisson_tile_bounds_exact(
    prob: Dict[str, torch.Tensor],
    idx,
    log_g: torch.Tensor,
) -> Dict[str, float]:
    device = log_g.device
    T_I, T_J, B = idx.T_I, idx.T_J, idx.tile_size
    log_g_tile = log_g[idx.sample_orig_idx]
    inf_val = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    min_lg = torch.where(idx.sample_valid, log_g_tile, inf_val).min(dim=1).values
    log_psi_I = -min_lg

    def _phi_pt(yh, th):
        safe_y = torch.where(yh > 0.0, yh, torch.ones_like(yh))
        u = th / safe_y
        diff = u - 1.0
        small = safe_y * (0.5 * diff**2 - (1.0 / 3.0) * diff**3 + 0.25 * diff**4)
        std = th - safe_y - safe_y * torch.log(u.clamp_min(1e-300))
        return torch.where(yh > 0.0, torch.where(diff.abs() < 1e-4, small, std), th).clamp_min(0.0)

    a0 = idx.yhat_min[:, None]
    a1 = idx.yhat_max[:, None]
    b0 = idx.theta_min[None, :]
    b1 = idx.theta_max[None, :]
    phi_min = torch.where(
        a1 < b0, _phi_pt(a1, b0),
        torch.where(b1 < a0, _phi_pt(a0, b1), torch.zeros_like(a1 + b0)),
    )
    log_rbar = log_psi_I[:, None] - idx.s_min[:, None] * phi_min * (1.0 - 1e-12)
    rbar = torch.exp(torch.clamp(log_rbar, max=700.0))

    max_abs_under = -1e9
    max_rel_under = -1e9
    for ti in range(T_I):
        si = idx.s_tile[ti][idx.sample_valid[ti]]
        yhi = idx.yhat_tile[ti][idx.sample_valid[ti]]
        lgi = log_g_tile[ti][idx.sample_valid[ti]]
        bi = si.numel()
        th_flat = idx.theta_tile.reshape(-1)
        phi_ex = _phi_pt(yhi[:, None], th_flat[None, :])
        r_ex = torch.exp(-si[:, None] * phi_ex - lgi[:, None]).reshape(bi, T_J, B)
        r_ex = torch.where(idx.atom_valid[None, :, :], r_ex, torch.zeros_like(r_ex))
        exact_tile_max = r_ex.amax(dim=(0, 2))
        diff_u = exact_tile_max - rbar[ti]
        rel_u = diff_u / torch.clamp(exact_tile_max, min=1.0)
        max_abs_under = max(max_abs_under, float(diff_u.max().item()))
        max_rel_under = max(max_rel_under, float(rel_u.max().item()))

    return {
        "max_abs_underestimation": max_abs_under,
        "max_rel_underestimation": max_rel_under,
    }


def run_check3_prop3_tile_bounds() -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[Part 0 / Check 3] Proposition 3 Tile Bound Exactness (<= 1e-13) & Pruning Rate")
    print("=" * 72, flush=True)

    exactness_cases = []
    max_under_all = -1e9
    all_pass = True

    # 3A. Exactness verification on N=M=2048 (1024 tile pairs each -> 4M exact entries checked per case!)
    for d in [2, 3, 5]:
        for rot_name, rand_rot in [("random_rot_k100", True), ("gaia_aligned_k100", False)]:
            prob = make_gaussian_problem(
                N=2048, M=2048, d=d, seed=300 + d * 10 + int(rand_rot),
                kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=rand_rot,
            )
            # Get realistic near-optimal log_g (gap ~ 1e-3)
            res_ws = solve_gaussian_npmle(
                prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"],
                tol=1e-3, use_kdtree=False, use_is_safe=False, use_warmstart=False, max_outer=15,
            )
            L_hat, row_m = eval_gaussian_logL_active(prob["X"], prob["P"], prob["Theta"][res_ws.active_idx])
            log_g = row_m + torch.log((L_hat @ res_ws.active_weights).clamp_min(1e-300))

            idx_kd = build_gaussian_tiled_index(prob["X"], prob["Sigma"], prob["P"], prob["Theta"], tile_size=64, mode="kdtree", scale_stratify=True)
            idx_mo = build_gaussian_tiled_index(prob["X"], prob["Sigma"], prob["P"], prob["Theta"], tile_size=64, mode="morton", scale_stratify=True)

            ver = _verify_gaussian_tile_bounds_exact(prob, idx_kd, log_g)
            _, _, _, _, st_kd = gauss_kdtree_price_gpu(idx_kd, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)
            _, _, _, _, st_mo = gauss_kdtree_price_gpu(idx_mo, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)

            # Also verify kernel D_hi >= exact D_brute across all M atoms!
            X_T = prob["X"].T.contiguous()
            P_tri_T = _sym_pack_matrix(prob["P"]).T.contiguous()
            Th_T = prob["Theta"].T.contiguous()
            D_ex, _, _ = gauss_brute_price_gpu(X_T, P_tri_T, log_g, Th_T)
            D_hi, _, _, _, _ = gauss_kdtree_price_gpu(idx_kd, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False)
            max_D_under = float((D_ex - D_hi).max().item())

            case_under = max(ver["max_abs_underestimation"], max_D_under)
            max_under_all = max(max_under_all, case_under)
            c_pass = (ver["max_abs_underestimation"] <= 1e-13) and (max_D_under <= 1e-13)
            all_pass = all_pass and c_pass

            rec = {
                "name": f"gauss_d{d}_{rot_name}_2048",
                "d": d,
                "random_rotations": rand_rot,
                "kappa": 100.0,
                "N": 2048,
                "M": 2048,
                "max_tile_rbar_underestimation": ver["max_abs_underestimation"],
                "max_tile_rbar_rel_underestimation": ver["max_rel_underestimation"],
                "max_D_hi_underestimation": max_D_under,
                "kdtree_build_ms": idx_kd.build_time_s * 1000.0,
                "kdtree_num_octaves": idx_kd.num_octaves,
                "kdtree_raw_pruned_pct": (1.0 - st_kd["raw_pair_survival_frac"]) * 100.0,
                "kdtree_effective_pruned_pct": (1.0 - st_kd["effective_pair_survival_frac"]) * 100.0,
                "morton_raw_pruned_pct": (1.0 - st_mo["raw_pair_survival_frac"]) * 100.0,
                "morton_effective_pruned_pct": (1.0 - st_mo["effective_pair_survival_frac"]) * 100.0,
                "pass": c_pass,
            }
            exactness_cases.append(rec)
            print(
                f"  {rec['name']:30s}: under_rbar={ver['max_abs_underestimation']:+.2e} | under_D={max_D_under:+.2e}"
                f" | KD_pruned={rec['kdtree_raw_pruned_pct']:5.1f}% (eff {rec['kdtree_effective_pruned_pct']:5.1f}%)"
                f" | Morton={rec['morton_raw_pruned_pct']:5.1f}% | build={rec['kdtree_build_ms']:.2f}ms | PASS={c_pass}",
                flush=True,
            )

    # 3B. Varying-exposure Poisson exactness (including y_i=0 and large y_i > 200)
    prob_p = make_poisson_problem(N=2048, M=2048, seed=399, exposure_span=100.0, heavy_tail=True)
    res_p_ws = solve_poisson_npmle(
        prob_p["y"], prob_p["s"], prob_p["log_c"], prob_p["Theta"],
        tol=1e-3, use_kdtree=False, use_is_safe=False, use_warmstart=False, max_outer=15,
    )
    Lp_hat, row_mp = eval_poisson_logL_active(prob_p["y"], prob_p["s"], prob_p["Theta"][res_p_ws.active_idx])
    log_gp = row_mp + torch.log((Lp_hat @ res_p_ws.active_weights).clamp_min(1e-300))

    idx_p = build_poisson_tiled_index(prob_p["y"], prob_p["s"], prob_p["Theta"], tile_size=64, scale_stratify=True)
    ver_p = _verify_poisson_tile_bounds_exact(prob_p, idx_p, log_gp)
    D_ex_p, _, _ = poisson_brute_price_gpu(prob_p["s"], prob_p["y"] / prob_p["s"], log_gp, prob_p["Theta"])
    D_hi_p, _, _, _, st_p = poisson_kdtree_price_gpu(idx_p, log_gp, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)
    max_D_under_p = float((D_ex_p - D_hi_p).max().item())
    max_under_all = max(max_under_all, ver_p["max_abs_underestimation"], max_D_under_p)
    p_pass = (ver_p["max_abs_underestimation"] <= 1e-13) and (max_D_under_p <= 1e-13)
    all_pass = all_pass and p_pass
    rec_p = {
        "name": "poisson_varexp_heavy_2048",
        "N": 2048,
        "M": 2048,
        "n_zeros": prob_p["n_zeros"],
        "max_y": prob_p["max_y"],
        "max_tile_rbar_underestimation": ver_p["max_abs_underestimation"],
        "max_tile_rbar_rel_underestimation": ver_p["max_rel_underestimation"],
        "max_D_hi_underestimation": max_D_under_p,
        "kdtree_build_ms": idx_p.build_time_s * 1000.0,
        "kdtree_num_octaves": idx_p.num_octaves,
        "kdtree_raw_pruned_pct": (1.0 - st_p["raw_pair_survival_frac"]) * 100.0,
        "kdtree_effective_pruned_pct": (1.0 - st_p["effective_pair_survival_frac"]) * 100.0,
        "pass": p_pass,
    }
    exactness_cases.append(rec_p)
    print(
        f"  {rec_p['name']:30s}: under_rbar={ver_p['max_abs_underestimation']:+.2e} | under_D={max_D_under_p:+.2e}"
        f" | KD_pruned={rec_p['kdtree_raw_pruned_pct']:5.1f}% (eff {rec_p['kdtree_effective_pruned_pct']:5.1f}%)"
        f" | zeros={prob_p['n_zeros']} max_y={prob_p['max_y']:.0f} | PASS={p_pass}",
        flush=True,
    )

    # 3C. Large-scale N=M=50,000 realistic pruning & KD-Tree vs Morton comparison across d=2, 3, 5
    large_pruning = []
    print("\n  [Large-Scale N=M=50k Pruning & Tree-Build Benchmark (d=2, 3, 5, kappa=100)]", flush=True)
    for d in [2, 3, 5]:
        for rot_name, rand_rot in [("random_rot_k100", True), ("gaia_aligned_k100", False)]:
            prob_L = make_gaussian_problem(
                N=50000, M=50000, d=d, seed=350 + d * 10 + int(rand_rot),
                kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=rand_rot,
            )
            # Realistic near-converged full-N iterate (tol=1e-3) for honest mid-solve pruning measurement
            idx_kd = build_gaussian_tiled_index(prob_L["X"], prob_L["Sigma"], prob_L["P"], prob_L["Theta"], tile_size=64, mode="kdtree", scale_stratify=True)
            ws = solve_gaussian_npmle(
                prob_L["X"], prob_L["Sigma"], prob_L["P"], prob_L["log_c"], prob_L["Theta"],
                tol=1e-3, use_kdtree=True, use_is_safe=False, use_warmstart=True, max_outer=10, prebuilt_index=idx_kd,
            )
            L_hat, row_m = eval_gaussian_logL_active(prob_L["X"], prob_L["P"], prob_L["Theta"][ws.active_idx])
            log_g_L = row_m + torch.log((L_hat @ ws.active_weights).clamp_min(1e-300))

            idx_mo = build_gaussian_tiled_index(prob_L["X"], prob_L["Sigma"], prob_L["P"], prob_L["Theta"], tile_size=64, mode="morton", scale_stratify=True)
            # Warmup Triton JIT before timing Pass 1 & Pass 2!
            _ = gauss_kdtree_price_gpu(idx_kd, log_g_L, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False)
            _, _, _, _, st_kd = gauss_kdtree_price_gpu(idx_kd, log_g_L, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)
            _, _, _, _, st_mo = gauss_kdtree_price_gpu(idx_mo, log_g_L, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)

            kd_surv = st_kd["raw_pair_survival_frac"]
            mo_surv = st_mo["raw_pair_survival_frac"]
            rec_L = {
                "name": f"gauss_d{d}_{rot_name}_50k",
                "d": d,
                "random_rotations": rand_rot,
                "N": 50000,
                "M": 50000,
                "kdtree_build_ms": idx_kd.build_time_s * 1000.0,
                "morton_build_ms": idx_mo.build_time_s * 1000.0,
                "kdtree_raw_survival_pct": kd_surv * 100.0,
                "kdtree_raw_pruned_pct": (1.0 - kd_surv) * 100.0,
                "kdtree_effective_survival_pct": st_kd["effective_pair_survival_frac"] * 100.0,
                "morton_raw_survival_pct": mo_surv * 100.0,
                "morton_over_kdtree_kept_ratio": mo_surv / max(1e-9, kd_surv),
                "kdtree_pass1_ms": st_kd["pass1_ms"],
                "kdtree_pass2_ms": st_kd["pass2_ms"],
            }
            large_pruning.append(rec_L)
            print(
                f"  {rec_L['name']:30s}: KD_kept={kd_surv*100:5.2f}% (eff {st_kd['effective_pair_survival_frac']*100:5.2f}%)"
                f" | Morton_kept={mo_surv*100:5.2f}% (Morton/KD={rec_L['morton_over_kdtree_kept_ratio']:.2f}x)"
                f" | build={rec_L['kdtree_build_ms']:.1f}ms | P1={st_kd['pass1_ms']:.1f}ms P2={st_kd['pass2_ms']:.1f}ms",
                flush=True,
            )

    return {
        "pass": all_pass,
        "gate": "Zero tile-bound underestimation (<= 1e-13) across randomly rotated anisotropic kappa=100 (d=2,3,5) and varying-exposure Poisson",
        "max_underestimation": max_under_all,
        "exactness_audit_2048": exactness_cases,
        "large_scale_50k_pruning": large_pruning,
    }


# =============================================================================
# PART 0 — CHECK 4: A100 Roofline Probe (N=M=50k / 100k / 200k) + 50k Mini-Duel
# =============================================================================

def _time_gpu_fn(fn, n_warmup: int = 1, n_rep: int = 3) -> float:
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def run_check4_a100_roofline() -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[Part 0 / Check 4] A100 FP64 Roofline Probe (N=M=50k / 100k / 200k)")
    print("=" * 72, flush=True)

    scales = [50000, 100000, 200000]
    roofline_rows = []

    for suite in ["gauss2d_gaia", "gauss3d_gaia", "poisson_scrna"]:
        for N in scales:
            M = N
            if suite == "gauss2d_gaia":
                prob = make_gaussian_problem(N=N, M=M, d=2, seed=401, kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=False)
                idx = build_gaussian_tiled_index(prob["X"], prob["Sigma"], prob["P"], prob["Theta"], tile_size=64, mode="kdtree", scale_stratify=True)
                build_ms = idx.build_time_s * 1000.0
                # Realistic mid-solve iterate (tol=1e-3)
                ws = solve_gaussian_npmle(
                    prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"],
                    tol=1e-3, use_kdtree=True, use_is_safe=False, use_warmstart=True, max_outer=10, prebuilt_index=idx,
                )
                L_hat, row_m = eval_gaussian_logL_active(prob["X"], prob["P"], prob["Theta"][ws.active_idx])
                log_g = row_m + torch.log((L_hat @ ws.active_weights).clamp_min(1e-300))

                X_T = prob["X"].T.contiguous()
                P_tri_T = _sym_pack_matrix(prob["P"]).T.contiguous()
                Th_T = prob["Theta"].T.contiguous()

                brute_ms = _time_gpu_fn(lambda: gauss_brute_price_gpu(X_T, P_tri_T, log_g, Th_T), n_warmup=1, n_rep=2)
                # Warmup + run KD-tree B&B
                D_hi, D_eval, Var_hi, R_hi, st = gauss_kdtree_price_gpu(idx, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)
                kd_ms = _time_gpu_fn(lambda: gauss_kdtree_price_gpu(idx, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False), n_warmup=1, n_rep=3)

                # Also check 1-sweep after realistic IS-Safe deletion (from this mid-solve gap!)
                gap_ws = math.log(max(1.0, float(D_hi.max().item())))
                U_ws = is_safe_upper_bound(D_hi, D_eval, Var_hi, R_hi, gap_ws)
                alive_after_is = ~(U_ws < 1.0 - 1e-12)
                is_screened_pct = (1.0 - float(alive_after_is.float().mean().item())) * 100.0
                kd_after_is_ms = _time_gpu_fn(
                    lambda: gauss_kdtree_price_gpu(idx, log_g, alive_atom_mask=alive_after_is, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False),
                    n_warmup=1, n_rep=3,
                )

            elif suite == "gauss3d_gaia":
                prob = make_gaussian_problem(N=N, M=M, d=3, seed=402, kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=False)
                idx = build_gaussian_tiled_index(prob["X"], prob["Sigma"], prob["P"], prob["Theta"], tile_size=64, mode="kdtree", scale_stratify=True)
                build_ms = idx.build_time_s * 1000.0
                ws = solve_gaussian_npmle(
                    prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"],
                    tol=1e-3, use_kdtree=True, use_is_safe=False, use_warmstart=True, max_outer=10, prebuilt_index=idx,
                )
                L_hat, row_m = eval_gaussian_logL_active(prob["X"], prob["P"], prob["Theta"][ws.active_idx])
                log_g = row_m + torch.log((L_hat @ ws.active_weights).clamp_min(1e-300))

                X_T = prob["X"].T.contiguous()
                P_tri_T = _sym_pack_matrix(prob["P"]).T.contiguous()
                Th_T = prob["Theta"].T.contiguous()

                brute_ms = _time_gpu_fn(lambda: gauss_brute_price_gpu(X_T, P_tri_T, log_g, Th_T), n_warmup=1, n_rep=2)
                D_hi, D_eval, Var_hi, R_hi, st = gauss_kdtree_price_gpu(idx, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)
                kd_ms = _time_gpu_fn(lambda: gauss_kdtree_price_gpu(idx, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False), n_warmup=1, n_rep=3)

                gap_ws = math.log(max(1.0, float(D_hi.max().item())))
                U_ws = is_safe_upper_bound(D_hi, D_eval, Var_hi, R_hi, gap_ws)
                alive_after_is = ~(U_ws < 1.0 - 1e-12)
                is_screened_pct = (1.0 - float(alive_after_is.float().mean().item())) * 100.0
                kd_after_is_ms = _time_gpu_fn(
                    lambda: gauss_kdtree_price_gpu(idx, log_g, alive_atom_mask=alive_after_is, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False),
                    n_warmup=1, n_rep=3,
                )

            else:  # poisson_scrna
                prob = make_poisson_problem(N=N, M=M, seed=403, exposure_span=100.0, heavy_tail=False)
                idx = build_poisson_tiled_index(prob["y"], prob["s"], prob["Theta"], tile_size=64, scale_stratify=True)
                build_ms = idx.build_time_s * 1000.0
                ws = solve_poisson_npmle(
                    prob["y"], prob["s"], prob["log_c"], prob["Theta"],
                    tol=1e-3, use_kdtree=True, use_is_safe=False, use_warmstart=True, max_outer=10, prebuilt_index=idx,
                )
                L_hat, row_m = eval_poisson_logL_active(prob["y"], prob["s"], prob["Theta"][ws.active_idx])
                log_g = row_m + torch.log((L_hat @ ws.active_weights).clamp_min(1e-300))
                yhat = prob["y"] / prob["s"]

                brute_ms = _time_gpu_fn(lambda: poisson_brute_price_gpu(prob["s"], yhat, log_g, prob["Theta"]), n_warmup=1, n_rep=2)
                D_hi, D_eval, Var_hi, R_hi, st = poisson_kdtree_price_gpu(idx, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=True)
                kd_ms = _time_gpu_fn(lambda: poisson_kdtree_price_gpu(idx, log_g, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False), n_warmup=1, n_rep=3)

                gap_ws = math.log(max(1.0, float(D_hi.max().item())))
                U_ws = is_safe_upper_bound(D_hi, D_eval, Var_hi, R_hi, gap_ws)
                alive_after_is = ~(U_ws < 1.0 - 1e-12)
                is_screened_pct = (1.0 - float(alive_after_is.float().mean().item())) * 100.0
                kd_after_is_ms = _time_gpu_fn(
                    lambda: poisson_kdtree_price_gpu(idx, log_g, alive_atom_mask=alive_after_is, tau_tail_total=1e-14, allow_whole_tile_skip=True, return_stats=False),
                    n_warmup=1, n_rep=3,
                )

            speedup_1sweep_kernel = brute_ms / max(1e-6, kd_ms)
            speedup_1sweep_incl_build = brute_ms / max(1e-6, kd_ms + build_ms)
            # Projected 5-sweep pricing time (1 build + 1 initial KD sweep + 4 post-IS KD sweeps) vs 5 brute sweeps
            proj_5sweep_speedup = (5.0 * brute_ms) / max(1e-6, build_ms + kd_ms + 4.0 * kd_after_is_ms)

            row = {
                "suite": suite,
                "N": N,
                "M": M,
                "NM": N * M,
                "brute_1sweep_ms": brute_ms,
                "kdtree_build_ms": build_ms,
                "kdtree_1sweep_ms": kd_ms,
                "kdtree_pass1_ms": st["pass1_ms"],
                "kdtree_pass2_ms": st["pass2_ms"],
                "kdtree_after_is_1sweep_ms": kd_after_is_ms,
                "ws_gap": gap_ws,
                "ws_is_screened_pct": is_screened_pct,
                "raw_pair_survival_pct": st["raw_pair_survival_frac"] * 100.0,
                "effective_pair_survival_pct": st["effective_pair_survival_frac"] * 100.0,
                "speedup_1sweep_pure_kernel": speedup_1sweep_kernel,
                "speedup_1sweep_incl_build": speedup_1sweep_incl_build,
                "projected_5sweep_speedup_incl_build_and_is": proj_5sweep_speedup,
            }
            roofline_rows.append(row)
            print(
                f"  {suite:14s} N={N//1000:3d}k: brute={brute_ms:7.1f}ms | KD={kd_ms:6.1f}ms (P1={st['pass1_ms']:5.1f} P2={st['pass2_ms']:5.1f})"
                f" | build={build_ms:5.1f}ms | postIS={kd_after_is_ms:5.1f}ms (scr={is_screened_pct:4.1f}%)"
                f" | 1swp={speedup_1sweep_kernel:5.1f}x | 5swp_proj={proj_5sweep_speedup:5.1f}x",
                flush=True,
            )

            del prob, idx, log_g, D_hi, D_eval, Var_hi, R_hi
            torch.cuda.empty_cache()

    # End-to-End 50k Mini-Duel (FlashNPMLE vs Veto-1A+WS vs Veto-1A to certified gap <= 1e-10)
    print("\n  [End-to-End N=M=50k Mini-Duel to Certified Gap <= 1e-10]", flush=True)
    mini_duels = []
    for name, kind in [("gauss2d_gaia_50k", "gauss2d"), ("gauss3d_gaia_50k", "gauss3d"), ("poisson_scrna_50k", "poisson")]:
        if kind == "gauss2d":
            prob = make_gaussian_problem(N=50000, M=50000, d=2, seed=451, kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=False)
            r_flash = solve_gaussian_npmle(prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=True, use_is_safe=True, use_warmstart=True)
            r_v1ws = solve_gaussian_npmle(prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=False, use_is_safe=False, use_warmstart=True)
            r_v1cold = solve_gaussian_npmle(prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=False, use_is_safe=False, use_warmstart=False)
        elif kind == "gauss3d":
            prob = make_gaussian_problem(N=50000, M=50000, d=3, seed=452, kappa=100.0, sigma_span=10.0, snr=30.0, mode="gaia_clustered", random_rotations=False)
            r_flash = solve_gaussian_npmle(prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=True, use_is_safe=True, use_warmstart=True)
            r_v1ws = solve_gaussian_npmle(prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=False, use_is_safe=False, use_warmstart=True)
            r_v1cold = solve_gaussian_npmle(prob["X"], prob["Sigma"], prob["P"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=False, use_is_safe=False, use_warmstart=False)
        else:
            prob = make_poisson_problem(N=50000, M=50000, seed=453, exposure_span=100.0, heavy_tail=False)
            r_flash = solve_poisson_npmle(prob["y"], prob["s"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=True, use_is_safe=True, use_warmstart=True)
            r_v1ws = solve_poisson_npmle(prob["y"], prob["s"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=False, use_is_safe=False, use_warmstart=True)
            r_v1cold = solve_poisson_npmle(prob["y"], prob["s"], prob["log_c"], prob["Theta"], tol=1e-10, use_kdtree=False, use_is_safe=False, use_warmstart=False)

        duel = {
            "name": name,
            "N": 50000,
            "M": 50000,
            "flash_wall_s": r_flash.wall_time_s,
            "flash_build_s": r_flash.build_time_s,
            "flash_ws_s": r_flash.warmstart_time_s,
            "flash_pricing_s": r_flash.pricing_time_s,
            "flash_newton_s": r_flash.newton_time_s,
            "flash_gap": r_flash.certified_gap,
            "flash_outer": r_flash.n_outer,
            "flash_screened_pct": r_flash.screened_frac * 100.0,
            "veto1a_ws_wall_s": r_v1ws.wall_time_s,
            "veto1a_ws_pricing_s": r_v1ws.pricing_time_s,
            "veto1a_ws_gap": r_v1ws.certified_gap,
            "veto1a_ws_outer": r_v1ws.n_outer,
            "veto1a_cold_wall_s": r_v1cold.wall_time_s,
            "veto1a_cold_gap": r_v1cold.certified_gap,
            "veto1a_cold_outer": r_v1cold.n_outer,
            "obj_diff_flash_vs_v1ws": abs(r_flash.objective - r_v1ws.objective),
            "speedup_vs_veto1a_ws": r_v1ws.wall_time_s / max(1e-6, r_flash.wall_time_s),
            "speedup_vs_veto1a_cold": r_v1cold.wall_time_s / max(1e-6, r_flash.wall_time_s),
            "pricing_speedup_vs_veto1a_ws": r_v1ws.pricing_time_s / max(1e-6, r_flash.pricing_time_s),
        }
        mini_duels.append(duel)
        print(
            f"  {name:18s}: Flash={r_flash.wall_time_s:.3f}s (bld={r_flash.build_time_s:.3f} ws={r_flash.warmstart_time_s:.3f}"
            f" pr={r_flash.pricing_time_s:.3f} nt={r_flash.newton_time_s:.3f}) | V1A+WS={r_v1ws.wall_time_s:.3f}s | V1A={r_v1cold.wall_time_s:.3f}s"
            f" | xV1A+WS={duel['speedup_vs_veto1a_ws']:.2f}x | xV1A={duel['speedup_vs_veto1a_cold']:.2f}x | dObj={duel['obj_diff_flash_vs_v1ws']:.2e}",
            flush=True,
        )
        del prob
        torch.cuda.empty_cache()

    return {
        "roofline_1sweep": roofline_rows,
        "mini_duel_50k": mini_duels,
    }


# =============================================================================
# Main Entrypoint
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=str,
        default="results/part0_flashnpmle_checks.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--checks",
        type=str,
        default="1,2,3,4",
        help="Comma-separated check numbers to run (default: 1,2,3,4)",
    )
    args = parser.parse_args()
    enabled = {int(x.strip()) for x in args.checks.split(",") if x.strip()}

    assert torch.cuda.is_available(), "CUDA GPU is required for FlashNPMLE Part 0!"
    gpu_name = torch.cuda.get_device_name(0)
    t_start = time.perf_counter()
    print(f"=== AR103-10 FlashNPMLE Part 0 | GPU: {gpu_name} | PyTorch {torch.__version__} | checks={sorted(enabled)} ===", flush=True)

    c1 = run_check1_exactness_parity() if 1 in enabled else None
    c2 = run_check2_is_safe_stress() if 2 in enabled else None
    c3 = run_check3_prop3_tile_bounds() if 3 in enabled else None
    c4 = run_check4_a100_roofline() if 4 in enabled else None

    total_wall_s = time.perf_counter() - t_start
    all_part0_gates_pass = all(
        c["pass"] for c in [c1, c2, c3] if c is not None
    )

    payload = {
        "experiment_id": "AR103-10",
        "stage": "stage0a_part0",
        "checks_run": sorted(enabled),
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "total_wall_s": total_wall_s,
        "gpu_hours": total_wall_s / 3600.0,
        "all_part0_hard_gates_pass": all_part0_gates_pass,
        "check1_fp64_exactness_parity": c1,
        "check2_is_safe_zero_false_deletions": c2,
        "check3_prop3_tile_bounds_and_pruning": c3,
        "check4_a100_roofline": c4,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, out_path)

    print("\n" + "=" * 72)
    print(f"PART 0 COMPLETE in {total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh)")
    if c1 is not None:
        print(f"  Check 1 (FP64 Exactness Parity <1e-10):       PASS={c1['pass']} (max_err={c1['max_obj_diff']:.2e}, max_gap={c1['max_exact_gap']:.2e})")
    if c2 is not None:
        print(f"  Check 2 (Theorem 1 IS-Safe 0 false del >=10x): PASS={c2['pass']} (false_del={c2['total_false_deletions']}, min_50k_100k_ratio={c2['min_50k_100k_clustered_is_over_hp_ratio']})")
    if c3 is not None:
        print(f"  Check 3 (Prop 3 Tile Bounds <=1e-13):          PASS={c3['pass']} (max_under={c3['max_underestimation']:.2e})")
    print(f"  ALL PART 0 HARD GATES PASS: {all_part0_gates_pass}")
    print(f"  Saved to: {out_path}")
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
