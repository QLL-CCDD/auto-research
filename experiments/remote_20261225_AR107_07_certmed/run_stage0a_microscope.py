"""Stage-0a Exactness & Speed Microscope for AR107-07 (CertMed).

Executes 3 rigorous verification suites on the same physical A100-80GB GPU:
  Part 1 (highs):   Exact <1e-5..1e-6 LP agreement vs explicit SciPy HiGHS across all 4 formulations
                    (l2 k-median, l2sq/cosine k-medoids, z-outlier k-median, UFL) on real MNIST/FMNIST
                    with zero lower-bound violation (g_cert_fp64 <= OPT_LP_HiGHS).
  Part 2 (kernel):  Triton Fused Tensor-Core SRAM sweep throughput & O(n) HBM vs PyKeOps SIMT
                    and Materialized PyTorch (pinning OOM wall) across n=10k..250k, d=128/784.
  Part 3 (duel):    Same-card algorithmic duel on real MNIST n=10k..15k, k=100 (d=784 & PCA-128):
                    CertMed (L-BFGS / FISTA / Full-Sweep) vs Lei-2025 Materialized Adam
                    vs Tiled Unsmoothed Subgradient (Polyak & Adam) vs Deterministic m-Ball-Cover.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from baselines_stage0a import (
    pairwise_cost_matrix_fp64,
    pykeops_savings_sweep,
    run_deterministic_ball_cover_lb,
    run_lei2025_materialized_adam,
    run_tiled_unsmoothed_subgradient,
    solve_exact_lp_highs,
)
from certmed_core import (
    CertMedConfig,
    CertMedSolver,
    certify_lower_bound_fp64,
    eval_primal_ub_fp64,
    gpu_cluster_medoid_polish,
    gpu_kmedoids_pp_init,
    prepare_data_gpu,
    triton_savings_sweep,
)


def load_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Unexpected IDX magic {magic}"
        buf = f.read(num * rows * cols)
        data = np.frombuffer(buf, dtype=np.uint8).reshape(num, rows * cols)
        return data.astype(np.float64) / 255.0


def load_mnist_or_fmnist(data_dir: Path, name: str = "mnist") -> np.ndarray:
    """Load real MNIST or FashionMNIST (70k x 784) from .npy or raw IDX gz files."""
    npy_path = data_dir / f"{name}_70k.npy"
    if npy_path.exists():
        arr = np.load(npy_path)
        arr = arr.astype(np.float64)
        if arr.max() > 1.5:
            arr = arr / 255.0
        return arr
    if name == "mnist":
        raw_dir = data_dir / "MNIST" / "raw"
    elif name == "fmnist":
        raw_dir = data_dir / "FashionMNIST" / "raw"
    else:
        raise ValueError(f"Unknown dataset: {name}")
    tr = load_idx_images(raw_dir / "train-images-idx3-ubyte.gz")
    te = load_idx_images(raw_dir / "t10k-images-idx3-ubyte.gz")
    return np.vstack([tr, te])


def pca_project(X: np.ndarray, d_out: int) -> np.ndarray:
    """Deterministic SVD/PCA projection to d_out dimensions."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc[:min(len(Xc), 20000)], full_matrices=False)
    return (Xc @ Vt[:d_out].T).astype(np.float64)


# =============================================================================
# Part 1: Exact <1e-5..1e-6 LP-Value Match vs Explicit HiGHS (4/4 Formulations)
# =============================================================================

def run_part1_highs(data_dir: Path, device: torch.device, seed: int = 42) -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("PART 1: EXACT LP-VALUE VERIFICATION VS EXPLICIT HiGHS (4/4 FORMULATIONS)")
    print("=" * 72)
    X_mnist = load_mnist_or_fmnist(data_dir, "mnist")
    X_fmnist = load_mnist_or_fmnist(data_dir, "fmnist")
    rng = np.random.default_rng(seed)

    # Create deterministic subsamples: n=300 and n=500 (also n=1000 for l2)
    idx_300 = rng.choice(len(X_mnist), size=300, replace=False)
    idx_500 = rng.choice(len(X_mnist), size=500, replace=False)
    idx_500_fm = rng.choice(len(X_fmnist), size=500, replace=False)

    X300 = X_mnist[idx_300]
    X500 = X_mnist[idx_500]
    X500_fm = X_fmnist[idx_500_fm]

    # Build canonical cases covering all 4 formulations + cosine + FMNIST
    cases = [
        {"name": "mnist_n300_l2_kmedian_k10", "X": X300, "metric": "l2", "problem": "kmedian", "k": 10, "z": 0, "ufl_f_mult": None},
        {"name": "mnist_n500_l2_kmedian_k20", "X": X500, "metric": "l2", "problem": "kmedian", "k": 20, "z": 0, "ufl_f_mult": None},
        {"name": "mnist_n500_l2sq_kmedoids_k20", "X": X500, "metric": "l2sq", "problem": "kmedian", "k": 20, "z": 0, "ufl_f_mult": None},
        {"name": "mnist_n500_cosine_kmedoids_k20", "X": X500, "metric": "cosine", "problem": "kmedian", "k": 20, "z": 0, "ufl_f_mult": None},
        {"name": "mnist_n500_l2_zoutlier_k20_z25", "X": X500, "metric": "l2", "problem": "zoutlier", "k": 20, "z": 25, "ufl_f_mult": None},
        {"name": "fmnist_n500_l2_ufl_hetero", "X": X500_fm, "metric": "l2", "problem": "ufl", "k": None, "z": 0, "ufl_f_mult": 1.0},
    ]

    results = []
    all_pass_1e5 = True
    all_sound = True

    for c in cases:
        X = c["X"]
        N, D = X.shape
        C_fp64 = pairwise_cost_matrix_fp64(X, c["metric"])

        f_np = None
        if c["problem"] == "ufl":
            # Meaningful heterogeneous facility opening costs yielding ~15-30 open facilities
            med_dist = float(np.median(C_fp64[C_fp64 > 0]))
            f_rng = np.random.default_rng(seed + 7)
            f_np = med_dist * (N / 20.0) * (0.25 + 0.50 * f_rng.random(N))

        # 1. Explicit HiGHS exact LP
        highs_res = solve_exact_lp_highs(
            C_fp64, problem=c["problem"], k=c["k"], z=c["z"], f=f_np,
        )
        opt_lp = highs_res["opt_lp"]

        # 2. CertMed in exact LP verification mode (FP64 inner polish to reach <1e-6)
        cfg = CertMedConfig(
            metric=c["metric"],
            problem=c["problem"],
            k=c["k"],
            z=c["z"],
            inner_solver="lbfgs",
            allow_tf32=False,
            use_fp64_inner=True,
            exact_lp_mode=True,
            max_outer_rounds=25,
            inner_iters_per_stage=120,
            lbfgs_history=15,
            tau_init_rel=0.15,
            tau_decay=0.25,
            tau_min_rel=1e-7,
            use_screening=True,
            init_pool_mult=6,
            seed=seed,
            verbose=False,
        )
        cm_res = CertMedSolver(cfg).solve(X, f_np=f_np, device=device)

        g_cert = cm_res["g_cert_fp64"]
        g_raw = cm_res["g_raw_fp64"]
        rel_err_cert = (opt_lp - g_cert) / max(1e-12, abs(opt_lp))
        rel_err_raw = (opt_lp - g_raw) / max(1e-12, abs(opt_lp))
        # Soundness check: g_cert MUST be <= opt_lp (allowing 0 positive violation!)
        sound_vs_lp = bool(g_cert <= opt_lp)
        pass_1e5 = bool(sound_vs_lp and rel_err_cert < 1e-5)

        if not sound_vs_lp:
            all_sound = False
        if not pass_1e5:
            all_pass_1e5 = False

        # Also test Triton FP32 inner (without FP64 inner) + Native FP64 final cert
        cfg_f32 = CertMedConfig(
            metric=c["metric"],
            problem=c["problem"],
            k=c["k"],
            z=c["z"],
            inner_solver="lbfgs",
            allow_tf32=False,
            use_fp64_inner=False,
            exact_lp_mode=True,
            max_outer_rounds=16,
            inner_iters_per_stage=100,
            lbfgs_history=15,
            tau_init_rel=0.15,
            tau_decay=0.30,
            tau_min_rel=1e-5,
            use_screening=True,
            init_pool_mult=6,
            seed=seed,
            verbose=False,
        )
        cm_f32 = CertMedSolver(cfg_f32).solve(X, f_np=f_np, device=device)
        rel_err_f32 = (opt_lp - cm_f32["g_cert_fp64"]) / max(1e-12, abs(opt_lp))
        sound_f32 = bool(cm_f32["g_cert_fp64"] <= opt_lp)
        if not sound_f32:
            all_sound = False

        row = {
            "case": c["name"],
            "n": N,
            "d": D,
            "metric": c["metric"],
            "problem": c["problem"],
            "k": c["k"],
            "z": c["z"],
            "highs_opt_lp": opt_lp,
            "highs_wall_s": highs_res["wall_time_s"],
            "highs_n_vars": highs_res["n_vars"],
            "highs_n_frac_y": highs_res["n_frac_y"],
            "certmed_fp64_g_cert": g_cert,
            "certmed_fp64_g_raw": g_raw,
            "certmed_fp64_rel_err": rel_err_cert,
            "certmed_fp64_raw_rel_err": rel_err_raw,
            "certmed_fp64_rounding_margin": cm_res["fp64_rounding_margin"],
            "certmed_fp64_sound_vs_lp": sound_vs_lp,
            "certmed_fp64_pass_1e5": pass_1e5,
            "certmed_fp64_wall_s": cm_res["total_wall_s"],
            "certmed_fp64_full_sweeps": cm_res["full_sweeps"],
            "certmed_fp64_ub": cm_res["ub_fp64"],
            "certmed_fp64_ip_lp_gap_pct": 100.0 * (cm_res["ub_fp64"] - opt_lp) / max(1e-12, opt_lp),
            "certmed_triton_f32_g_cert": cm_f32["g_cert_fp64"],
            "certmed_triton_f32_rel_err": rel_err_f32,
            "certmed_triton_f32_sound_vs_lp": sound_f32,
            "certmed_triton_f32_wall_s": cm_f32["total_wall_s"],
            "certmed_triton_f32_full_sweeps": cm_f32["full_sweeps"],
        }
        results.append(row)
        print(
            f"  {c['name']:32s} | HiGHS={opt_lp:12.6f} ({highs_res['wall_time_s']:5.2f}s) | "
            f"CM-FP64 err={rel_err_cert:.2e} sound={sound_vs_lp} | "
            f"CM-TritonF32 err={rel_err_f32:.2e} sound={sound_f32} ({cm_f32['total_wall_s']:.2f}s)"
        )

    return {
        "all_sound": all_sound,
        "all_pass_1e5": all_pass_1e5,
        "cases": results,
    }


# =============================================================================
# Part 2: Triton Fused Tensor-Core SRAM Kernel Throughput & HBM vs PyKeOps / Dense
# =============================================================================

def run_part2_kernel(device: torch.device, seed: int = 42) -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("PART 2: TRITON TENSOR-CORE SRAM SWEEP VS PyKeOps SIMT & DENSE MATERIALIZED")
    print("=" * 72)
    rng = np.random.default_rng(seed)

    configs = [
        {"n": 10000, "d": 128, "metric": "l2"},
        {"n": 25000, "d": 128, "metric": "l2"},
        {"n": 50000, "d": 128, "metric": "l2"},
        {"n": 100000, "d": 128, "metric": "l2"},
        {"n": 200000, "d": 128, "metric": "l2"},
        {"n": 50000, "d": 784, "metric": "l2"},
        {"n": 100000, "d": 128, "metric": "cosine"},
    ]

    rows = []
    for cfg in configs:
        N, D, metric = cfg["n"], cfg["d"], cfg["metric"]
        X_np = rng.standard_normal((N, D)).astype(np.float64)
        X_f64, norm2_f64, X_f32, norm2_f32 = prepare_data_gpu(X_np, metric, device)
        alpha_f32 = torch.full((N,), 12.0 if metric == "l2" else 0.5, dtype=torch.float32, device=device)
        tau = 0.5 if metric == "l2" else 0.05

        def bench(fn, warmup=1, reps=3):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(warmup):
                out = fn()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(reps):
                out = fn()
            torch.cuda.synchronize(device)
            dt = (time.perf_counter() - t0) / reps
            peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            return dt, peak_mb, out

        # 1. Triton strict FP32 (allow_tf32=False)
        t_tri_f32, mem_tri_f32, (s_tri_ex, s_tri_sm) = bench(
            lambda: triton_savings_sweep(X_f32, X_f32, norm2_f32, norm2_f32, alpha_f32, metric, tau=tau, allow_tf32=False)
        )
        # 2. Triton Tensor-Core TF32 (allow_tf32=True)
        t_tri_tf32, mem_tri_tf32, _ = bench(
            lambda: triton_savings_sweep(X_f32, X_f32, norm2_f32, norm2_f32, alpha_f32, metric, tau=tau, allow_tf32=True)
        )
        # 3. PyKeOps SIMT (exact same Huber-ReLU savings; skip d>300 register-spill stall)
        pykeops_reps = 2 if N <= 100000 else 1
        if D <= 300:
            try:
                t_keops, mem_keops, (s_k_ex, s_k_sm) = bench(
                    lambda: pykeops_savings_sweep(X_f32, X_f32, alpha_f32, metric, tau=tau),
                    warmup=1, reps=pykeops_reps,
                )
                keops_max_rel_diff = float(
                    (s_tri_ex - s_k_ex).abs().max().item() / max(1e-6, float(s_k_ex.abs().max().item()))
                )
            except Exception as e:
                t_keops, mem_keops, keops_max_rel_diff = None, None, None
                print(f"  [PyKeOps error at n={N}, d={D}]: {e}")
        else:
            t_keops, mem_keops, keops_max_rel_diff = None, None, None

        # 4. Materialized dense PyTorch (pinning OOM wall)
        dense_oom = False
        t_dense = None
        mem_dense = None
        if N <= 60000:
            try:
                def run_dense():
                    dot = torch.mm(X_f32, X_f32.t())
                    if metric == "cosine":
                        C = torch.clamp(1.0 - dot, min=0.0)
                    else:
                        d2 = torch.clamp(norm2_f32[:, None] + norm2_f32[None, :] - 2.0 * dot, min=0.0)
                        C = torch.sqrt(d2)
                    u = torch.relu(alpha_f32[:, None] - C)
                    return u.sum(dim=0)
                t_dense, mem_dense, _ = bench(run_dense, warmup=1, reps=2)
            except torch.cuda.OutOfMemoryError:
                dense_oom = True
                torch.cuda.empty_cache()
        else:
            dense_oom = True  # N^2 * 4 bytes >= 40 GB -> autograd/temp buffers OOM 80GB

        # 5. Native A100 FP64 Certification sweep timing
        t_fp64_cert, mem_fp64_cert, _ = bench(
            lambda: certify_lower_bound_fp64(
                X_f64, norm2_f64, alpha_f32.to(torch.float64), metric=metric, problem="kmedian", k=50
            ),
            warmup=0, reps=1,
        )

        sp_f32 = (t_keops / t_tri_f32) if (t_keops is not None and t_tri_f32 > 0) else None
        sp_tf32 = (t_keops / t_tri_tf32) if (t_keops is not None and t_tri_tf32 > 0) else None

        row = {
            "n": N,
            "d": D,
            "metric": metric,
            "triton_fp32_ms": 1000.0 * t_tri_f32,
            "triton_fp32_hbm_mb": mem_tri_f32,
            "triton_tf32_ms": 1000.0 * t_tri_tf32,
            "triton_tf32_hbm_mb": mem_tri_tf32,
            "pykeops_ms": 1000.0 * t_keops if t_keops is not None else None,
            "pykeops_hbm_mb": mem_keops,
            "speedup_triton_fp32_vs_pykeops": sp_f32,
            "speedup_triton_tf32_vs_pykeops": sp_tf32,
            "triton_vs_pykeops_max_rel_diff": keops_max_rel_diff,
            "dense_oom": dense_oom,
            "dense_ms": 1000.0 * t_dense if t_dense is not None else None,
            "dense_hbm_mb": mem_dense,
            "fp64_cert_ms": 1000.0 * t_fp64_cert,
            "fp64_cert_hbm_mb": mem_fp64_cert,
        }
        rows.append(row)
        print(
            f"  n={N:6d} d={D:3d} {metric:6s} | Tri-FP32={1000*t_tri_f32:7.1f}ms ({mem_tri_f32:5.0f}MB) | "
            f"Tri-TF32={1000*t_tri_tf32:7.1f}ms | PyKeOps={1000*t_keops if t_keops else -1:8.1f}ms "
            f"(x{sp_f32 if sp_f32 else 0:.2f} / x{sp_tf32 if sp_tf32 else 0:.2f}) | "
            f"FP64-Cert={1000*t_fp64_cert:7.1f}ms"
        )
        del X_f64, norm2_f64, X_f32, norm2_f32, alpha_f32
        torch.cuda.empty_cache()

    # Check strict O(n) HBM at n=250,000, d=128
    N250 = 250000
    D250 = 128
    X_np = rng.standard_normal((N250, D250)).astype(np.float32)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    X_f32 = torch.as_tensor(X_np, dtype=torch.float32, device=device)
    n2_f32 = (X_f32 * X_f32).sum(dim=1)
    a_f32 = torch.full((N250,), 12.0, dtype=torch.float32, device=device)
    t0 = time.perf_counter()
    triton_savings_sweep(X_f32, X_f32, n2_f32, n2_f32, a_f32, "l2", tau=0.5, allow_tf32=True)
    torch.cuda.synchronize(device)
    t250 = time.perf_counter() - t0
    hbm250_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    print(f"  n=250000 d=128 l2     | Tri-TF32={1000*t250:7.1f}ms | Peak HBM={hbm250_mb:.1f} MB (< 2048 MB: {hbm250_mb < 2048.0})")
    del X_f32, n2_f32, a_f32
    torch.cuda.empty_cache()

    return {
        "benchmarks": rows,
        "n250k_d128_hbm_check": {
            "n": N250,
            "d": D250,
            "triton_tf32_ms": 1000.0 * t250,
            "peak_hbm_mb": hbm250_mb,
            "under_2gb": bool(hbm250_mb < 2048.0),
        },
    }


# =============================================================================
# Part 3: Algorithmic Duel at n=10k..15k on Real MNIST (d=784 & PCA-128, k=100)
# =============================================================================

def run_part3_duel(data_dir: Path, device: torch.device, seed: int = 42) -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("PART 3: STAGE-0a ALGORITHMIC DUEL ON REAL MNIST (n=10k, 15k; k=100)")
    print("=" * 72)
    X_mnist = load_mnist_or_fmnist(data_dir, "mnist")
    rng = np.random.default_rng(seed)

    idx_10k = rng.choice(len(X_mnist), size=10000, replace=False)
    idx_15k = rng.choice(len(X_mnist), size=15000, replace=False)

    X10k_784 = X_mnist[idx_10k]
    X10k_128 = pca_project(X10k_784, 128)
    X15k_128 = pca_project(X_mnist[idx_15k], 128)

    duels = [
        {"name": "mnist_n10k_d784_k100_l2", "X": X10k_784, "k": 100, "metric": "l2"},
        {"name": "mnist_n15k_d128_k100_l2", "X": X15k_128, "k": 100, "metric": "l2"},
    ]

    out_duels = {}
    for duel in duels:
        name = duel["name"]
        X = duel["X"]
        k = duel["k"]
        metric = duel["metric"]
        print(f"\n--- Duel: {name} (n={X.shape[0]}, d={X.shape[1]}, k={k}) ---")

        # Common primal UB (shared across ALL dual solvers for 100% G12 apples-to-apples fairness!)
        X_f64, norm2_f64, X_f32, norm2_f32 = prepare_data_gpu(X, metric, device)
        S0 = gpu_kmedoids_pp_init(X_f32, norm2_f32, k, metric, seed=seed)
        S_shared = gpu_cluster_medoid_polish(X_f32, norm2_f32, S0, metric, n_iters=6)
        p_shared = eval_primal_ub_fp64(X_f64, norm2_f64, S_shared, metric, "kmedian")
        ub_shared = p_shared["ub_fp64"]
        S_shared_np = S_shared.cpu().numpy()
        print(f"  Shared primal UB (FP64) = {ub_shared:.4f}")
        del X_f64, norm2_f64, X_f32, norm2_f32
        torch.cuda.empty_cache()

        arms: Dict[str, object] = {}

        # Arm 1: CertMed (Double-Moreau L-BFGS + Active-Facility Screening, allow_tf32=False)
        cfg_lbfgs_f32 = CertMedConfig(
            metric=metric, problem="kmedian", k=k,
            inner_solver="lbfgs", allow_tf32=False,
            tol_gap=0.01, max_outer_rounds=15, inner_iters_per_stage=60,
            tau_init_rel=0.20, tau_decay=0.40, tau_min_rel=5e-4,
            use_screening=True, init_pool_mult=6, seed=seed, verbose=True,
        )
        arms["certmed_lbfgs_fp32"] = CertMedSolver(cfg_lbfgs_f32).solve(X, init_facilities=S_shared_np, device=device)

        # Arm 2: CertMed (Double-Moreau L-BFGS + Active-Facility Screening, allow_tf32=True)
        cfg_lbfgs_tf32 = CertMedConfig(
            metric=metric, problem="kmedian", k=k,
            inner_solver="lbfgs", allow_tf32=True,
            tol_gap=0.01, max_outer_rounds=15, inner_iters_per_stage=60,
            tau_init_rel=0.20, tau_decay=0.40, tau_min_rel=5e-4,
            use_screening=True, init_pool_mult=6, seed=seed, verbose=False,
        )
        arms["certmed_lbfgs_tf32"] = CertMedSolver(cfg_lbfgs_tf32).solve(X, init_facilities=S_shared_np, device=device)

        # Arm 3: CertMed (Double-Moreau Adaptive-Restart FISTA + Screening)
        cfg_fista = CertMedConfig(
            metric=metric, problem="kmedian", k=k,
            inner_solver="fista", allow_tf32=False,
            tol_gap=0.01, max_outer_rounds=15, inner_iters_per_stage=60,
            tau_init_rel=0.20, tau_decay=0.40, tau_min_rel=5e-4,
            use_screening=True, init_pool_mult=6, seed=seed, verbose=False,
        )
        arms["certmed_fista_fp32"] = CertMedSolver(cfg_fista).solve(X, init_facilities=S_shared_np, device=device)

        # Arm 4: CertMed Full-Sweep Ablation (use_screening=False)
        cfg_full = CertMedConfig(
            metric=metric, problem="kmedian", k=k,
            inner_solver="lbfgs", allow_tf32=False,
            tol_gap=0.01, max_outer_rounds=10, inner_iters_per_stage=40,
            tau_init_rel=0.20, tau_decay=0.40, tau_min_rel=5e-4,
            use_screening=False, seed=seed, verbose=False,
        )
        arms["certmed_noscreen_fullsweep"] = CertMedSolver(cfg_full).solve(X, init_facilities=S_shared_np, device=device)

        # Arm 5: Lei, Wang, & Lei (ISPRS 2025) Materialized GPU LR + Adam (best of 3 LRs)
        lei_runs = []
        for lr in (0.02, 0.05, 0.15):
            r_lei = run_lei2025_materialized_adam(
                X, metric=metric, problem="kmedian", k=k,
                init_facilities=S_shared_np, lr=lr, max_iters=400, tol_gap=0.01,
                time_limit_s=45.0, device=device,
            )
            lei_runs.append(r_lei)
            if r_lei.get("oom"):
                break
        arms["lei2025_materialized_adam_sweep"] = lei_runs

        # Arm 6: Tiled Matrix-Free Unsmoothed Subgradient Steelman (Polyak & Adam)
        arms["tiled_unsmoothed_polyak"] = run_tiled_unsmoothed_subgradient(
            X, metric=metric, problem="kmedian", k=k,
            init_facilities=S_shared_np, step_rule="polyak", polyak_scale=1.0,
            max_iters=250, tol_gap=0.01, time_limit_s=45.0, allow_tf32=False, device=device,
        )
        arms["tiled_unsmoothed_adam_lr005"] = run_tiled_unsmoothed_subgradient(
            X, metric=metric, problem="kmedian", k=k,
            init_facilities=S_shared_np, step_rule="adam", lr_rel=0.05,
            max_iters=250, tol_gap=0.01, time_limit_s=45.0, allow_tf32=False, device=device,
        )

        # Arm 7: Deterministic m-Ball-Cover Lower Bound Steelman (m=500, 1000, 2000, 4000)
        ball_runs = []
        for m in (500, 1000, 2000, 4000):
            ball_runs.append(run_deterministic_ball_cover_lb(X, k=k, m=m, ub_fp64=ub_shared, seed=seed, device=device))
        arms["deterministic_ball_covers"] = ball_runs

        # Summary printout
        for k_arm, v in arms.items():
            if isinstance(v, dict) and "cert_gap_pct" in v:
                print(
                    f"  {k_arm:28s} | gap={v['cert_gap_pct']:6.3f}% | time={v['total_wall_s']:6.2f}s | "
                    f"HBM={v['peak_hbm_mb']:7.1f}MB | sweeps={v.get('full_sweeps', '-')}"
                )
        for r_lei in lei_runs:
            if r_lei.get("oom"):
                print(f"  lei2025_mat_adam(lr={r_lei.get('lr_rel')}) | OOM!")
            else:
                print(
                    f"  lei2025_mat_adam(lr={r_lei['lr_rel']:4.2f}) | gap={r_lei['cert_gap_pct']:6.3f}% | "
                    f"time={r_lei['total_wall_s']:6.2f}s | HBM={r_lei['peak_hbm_mb']:7.1f}MB | iters={r_lei['iters']}"
                )
        for bc in ball_runs:
            print(
                f"  ball_cover(m={bc['m_requested']:4d})         | sound_gap={bc['gap_sound_pct_of_ub']:6.2f}% | "
                f"opt_gap={bc['gap_optimistic_pct_of_ub']:6.2f}% | sum_r/UB={bc['sum_r_pct_of_ub']:5.1f}% | time={bc['total_wall_s']:.2f}s"
            )

        out_duels[name] = {
            "n": int(X.shape[0]),
            "d": int(X.shape[1]),
            "k": k,
            "metric": metric,
            "shared_ub_fp64": ub_shared,
            "arms": arms,
        }

    return out_duels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/ma-user/qll/ar-exp/AR107-07/data")
    parser.add_argument("--out", type=str, default="/home/ma-user/qll/ar-exp/AR107-07/results/stage0a_microscope.json")
    parser.add_argument("--parts", type=str, default="highs,kernel,duel")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(device)} | CUDA {torch.version.cuda} | PyTorch {torch.__version__}")

    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    data_dir = Path(args.data_dir)
    report: Dict[str, object] = {
        "idea_id": "AR107-07",
        "stage": "stage0a_microscope",
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "seed": args.seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if "highs" in parts:
        report["part1_highs"] = run_part1_highs(data_dir, device, seed=args.seed)
    if "kernel" in parts:
        report["part2_kernel"] = run_part2_kernel(device, seed=args.seed)
    if "duel" in parts:
        report["part3_duel"] = run_part3_duel(data_dir, device, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.json")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\nSaved atomic UTF-8 JSON report to {out_path}")


if __name__ == "__main__":
    main()
