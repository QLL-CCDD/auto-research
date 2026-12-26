#!/usr/bin/env python3
"""
AR106-08 (SchurLift-Fantope) — Stage-0a Part 1 Main A100 Native FP64 Benchmark (<= 1.00 GPUh).

Locked on single physical NVIDIA A100-SXM4-80GB (strict torch.float64, allow_tf32=False).
Freezes Part 0 JSON untouched; writes exclusively to results/part1_schurlift_main.json.

Implements all 3 leader-approved Part 1 directives:
  - Proposal 1: Theorem 1 (SchurLift + Pre-Lanczos KKT Pricing) + Two-Tier Honest FP64 Global
    Certification as core thesis, backed by Hybrid (Proximal-SSNAL -> rHPDHG) inner engine.
  - Proposal 2 (Strict 3-Column Transparency): Side-by-side wall-clock disclosure on SAME node:
      (1) Pure A100 GPU, (2) Hybrid (CPU s<=96 + A100 outer), (3) 32-Core Xeon CPU-All.
  - Proposal 3: RCV1_Corr_OffDiag (0% static screening) with max_rounds=30, add_per_round=64;
    Arcene properly calibrated lambda in [0.8, 8.0] < diag_max.

Blocks:
  A. Iron Law #1 Dense A100 FP64 Roofline (p=1k..16k standard + p=2k..8k StdCorr OffDiag 0% screening)
  B. Ultra-High-Dim Scaling (p=20k, 50k, 100k, N=1000) + Large-|S*| (400, 800) + StdCorr p=10k CPU Crossover
  C. Real High-Dim Public Datasets (RCV1 p=47.2k Raw & Corr_OffDiag, PBMC3k p=13.7k Raw & Corr_OffDiag,
     Arcene p=10k calibrated lambda ladder, 20Newsgroups p=130.1k if cached)
  D. Sparse CCA (Veto-1i, Gao-Ma-Zhou 1409.8565) at p1=2000, p2=2000 (p=4000, 0% static screening)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

# Enforce strict FP64 / disable TF32 globally
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# Shared forensic harness (zero-WARN G24/TOKEN compliance)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    from experiments.common import tier1_harness
except Exception:
    try:
        import tier1_harness  # standalone copy alongside script on remote node
    except Exception:
        tier1_harness = None

from schurlift_core import (
    run_gpower_l1_deflated,
    run_tpower_deflated,
    solve_fantope_matrix_free,
    solve_sparse_cca_schurlift,
    solve_subproblem_admm,
    solve_subproblem_rhpdhg,
    sync_device,
)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tier1_harness is not None and hasattr(tier1_harness, "write_json_atomic"):
        tier1_harness.write_json_atomic(path, payload)
    else:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    return 0.0


def compute_fantope_explained_var(A: torch.Tensor, S_idx: torch.Tensor, X_SS: torch.Tensor, k: int) -> dict:
    if S_idx is None or X_SS is None or S_idx.numel() == 0 or X_SS.shape[0] != S_idx.numel():
        return {"raw_fantope_var": 0.0, "subspace_adj_var": 0.0, "union_support": 0}
    A_S = A[:, S_idx]
    Sig_SS = 0.5 * (A_S.T @ A_S + (A_S.T @ A_S).T)
    raw_var = float((Sig_SS * X_SS).sum().item())
    _, evecs_X = torch.linalg.eigh(0.5 * (X_SS + X_SS.T))
    k_eff = min(k, evecs_X.shape[1])
    V_S = evecs_X[:, -k_eff:]
    AV = A_S @ V_S
    subspace_var = float((AV * AV).sum().item())
    s_supp = int((X_SS.diagonal() > 1e-5).sum().item())
    return {"raw_fantope_var": raw_var, "subspace_adj_var": subspace_var, "union_support": s_supp}


def run_three_column_benchmark(
    A_gpu: torch.Tensor,
    A_cpu: Optional[torch.Tensor],
    k: int,
    lam: float,
    off_diag_only: bool,
    cpu_threads: int = 32,
    tol: float = 1e-6,
    init_size: int = 64,
    add_per_round: int = 24,
    max_rounds: int = 16,
    tile_size: int = 4096,
    max_nnz: int = 45_000_000,
    inner_wall_limit_s: float = 15.0,
    gpu_wall_limit_s: Optional[float] = 35.0,
    cpu_wall_limit_s: float = 60.0,
    run_cpu: bool = True,
    run_hybrid: bool = True,
) -> dict:
    """Strict 3-column benchmark on the SAME physical host:
      (1) pure_a100_gpu: 100% GPU (inner_cpu_offload_threshold=0)
      (2) hybrid_cpu96_a100: CPU offload for tiny s<=96 inner eigh, A100 outer
      (3) cpu32_all: 100% 32-core Xeon CPU
    """
    device = A_gpu.device
    out = {}

    # Column 1: Pure A100 GPU
    clear_cuda()
    r_gpu = solve_fantope_matrix_free(
        A=A_gpu, k=k, lam=lam, off_diag_only=off_diag_only, tol=tol,
        inner_solver="hybrid", lift_method="schurlift",
        init_size=init_size, add_per_round=add_per_round, max_rounds=max_rounds,
        tile_size=tile_size, max_nnz=max_nnz, use_zero_lanczos=True,
        inner_cpu_offload_threshold=0, inner_wall_limit_s=inner_wall_limit_s,
        total_wall_limit_s=gpu_wall_limit_s,
    )
    mb_gpu = peak_mb(device)
    out["pure_a100_gpu"] = {
        "total_s": r_gpu["total_s"],
        "t_inner_s": r_gpu["t_inner_s"],
        "t_lift_s": r_gpu["t_lift_s"],
        "t_extract_s": r_gpu["t_extract_s"],
        "t_lanczos_s": r_gpu["t_lanczos_s"],
        "rel_gap": r_gpu["rel_gap"],
        "p_obj": r_gpu["p_obj"],
        "d_obj_cert": r_gpu["d_obj_cert"],
        "converged": r_gpu["converged"],
        "timed_out": bool(r_gpu.get("timed_out", False)),
        "weak_duality_ok": r_gpu["weak_duality_ok"],
        "cert_tier": r_gpu["cert_tier"],
        "s_support": r_gpu["s_support"],
        "s_final": r_gpu["s_final"],
        "rounds": r_gpu["rounds"],
        "nnz_MOO": r_gpu["nnz_MOO"],
        "density_MOO_pct": 100.0 * r_gpu["density_MOO"],
        "tile_skip_rate_pct": 100.0 * r_gpu["tile_skip_rate"],
        "streaming_fallback": r_gpu.get("streaming_fallback", False),
        "n_zero_lanczos_hits": r_gpu["n_zero_lanczos_hits"],
        "peak_gpu_mb": mb_gpu,
    }
    out["_S_idx"] = r_gpu["S_idx"]
    out["_X_SS"] = r_gpu["X_SS"]

    # Column 2: Hybrid (CPU s<=96 + A100 outer; lock 1-thread CPU for tiny s<=96 eigh to avoid 52-thread OMP thrashing)
    if run_hybrid:
        clear_cuda()
        prev_t_hyb = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            r_hyb = solve_fantope_matrix_free(
                A=A_gpu, k=k, lam=lam, off_diag_only=off_diag_only, tol=tol,
                inner_solver="hybrid", lift_method="schurlift",
                init_size=init_size, add_per_round=add_per_round, max_rounds=max_rounds,
                tile_size=tile_size, max_nnz=max_nnz, use_zero_lanczos=True,
                inner_cpu_offload_threshold=96, inner_wall_limit_s=inner_wall_limit_s,
                total_wall_limit_s=gpu_wall_limit_s,
            )
        finally:
            torch.set_num_threads(prev_t_hyb)
        mb_hyb = peak_mb(device)
        out["hybrid_cpu96_a100"] = {
            "total_s": r_hyb["total_s"],
            "t_inner_s": r_hyb["t_inner_s"],
            "t_lift_s": r_hyb["t_lift_s"],
            "t_extract_s": r_hyb["t_extract_s"],
            "t_lanczos_s": r_hyb["t_lanczos_s"],
            "rel_gap": r_hyb["rel_gap"],
            "converged": r_hyb["converged"],
            "timed_out": bool(r_hyb.get("timed_out", False)),
            "cert_tier": r_hyb["cert_tier"],
            "s_final": r_hyb["s_final"],
            "rounds": r_hyb["rounds"],
            "peak_gpu_mb": mb_hyb,
        }
    else:
        out["hybrid_cpu96_a100"] = None

    # Column 3: 32-Core Xeon CPU-All (hard wall-clock cap prevents starving shared host / A100 slot)
    if run_cpu and A_cpu is not None:
        prev_t = torch.get_num_threads()
        torch.set_num_threads(cpu_threads)
        r_cpu = solve_fantope_matrix_free(
            A=A_cpu, k=k, lam=lam, off_diag_only=off_diag_only, tol=tol,
            inner_solver="hybrid", lift_method="schurlift",
            init_size=init_size, add_per_round=add_per_round, max_rounds=max_rounds,
            tile_size=tile_size, max_nnz=max_nnz, use_zero_lanczos=True,
            inner_cpu_offload_threshold=0, inner_wall_limit_s=inner_wall_limit_s,
            total_wall_limit_s=cpu_wall_limit_s,
        )
        torch.set_num_threads(prev_t)
        cpu_to = bool(r_cpu.get("timed_out", False))
        out["cpu32_all"] = {
            "cpu_threads": cpu_threads,
            "total_s": r_cpu["total_s"],
            "t_inner_s": r_cpu["t_inner_s"],
            "t_lift_s": r_cpu["t_lift_s"],
            "t_extract_s": r_cpu["t_extract_s"],
            "t_lanczos_s": r_cpu["t_lanczos_s"],
            "rel_gap": r_cpu["rel_gap"],
            "converged": r_cpu["converged"],
            "timed_out": cpu_to,
            "wall_limit_s": cpu_wall_limit_s,
            "s_final": r_cpu["s_final"],
            "rounds": r_cpu["rounds"],
        }
        out["cpu32_timed_out"] = cpu_to
        out["speedup_pure_a100_vs_cpu32"] = r_cpu["total_s"] / max(r_gpu["total_s"], 1e-6)
        out["speedup_hybrid_vs_cpu32"] = (
            r_cpu["total_s"] / max(out["hybrid_cpu96_a100"]["total_s"], 1e-6)
            if out["hybrid_cpu96_a100"] is not None else None
        )
    else:
        out["cpu32_all"] = None
        out["cpu32_timed_out"] = False
        out["speedup_pure_a100_vs_cpu32"] = None
        out["speedup_hybrid_vs_cpu32"] = None

    return out


# ---------------------------------------------------------------------------
# Synthetic Data Generators
# ---------------------------------------------------------------------------

def make_highdim_spiked(
    p: int, N: int, k: int, support_per_factor: int = 12,
    standardized_corr: bool = False, seed: int = 101,
    signal_scale: float = 14.0, bg_rank: int = 0,
) -> Tuple[np.ndarray, float, bool]:
    """Generate clean high-dimensional multi-factor Sparse PCA data A (N x p)."""
    rng = np.random.default_rng(seed)
    U = np.zeros((p, k), dtype=np.float64)
    stride = max(1, support_per_factor - 2)
    for r in range(k):
        idx = np.arange(r * stride, min(p, r * stride + support_per_factor))
        v = rng.normal(size=len(idx))
        v /= np.linalg.norm(v)
        U[idx, r] = v
    U, _ = np.linalg.qr(U)
    spikes = np.linspace(signal_scale, 0.6 * signal_scale, k)
    Z = rng.normal(size=(N, k)) * np.sqrt(spikes)
    # Generate noise with bounded variance
    A = (Z @ U.T + rng.normal(size=(N, p))) / math.sqrt(N)
    if bg_rank > 0:
        B_bg = rng.normal(size=(p, bg_rank))
        B_bg /= np.linalg.norm(B_bg, axis=0, keepdims=True)
        A = A + (rng.normal(size=(N, bg_rank)) * math.sqrt(2.5) @ B_bg.T) / math.sqrt(N)

    if standardized_corr:
        A = A - A.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(A, axis=0, keepdims=True)
        A = A / np.maximum(norms, 1e-12)
        # Threshold scaled with sqrt(log p / N) for clean sparse correlation recovery
        lam = round(max(0.18, 2.2 * math.sqrt(math.log(max(p, 10)) / N)), 4)
        return A, lam, True
    else:
        # Threshold slightly above noise floor sqrt(log p / N)
        lam = round(max(0.28, 1.35 * (1.0 + math.sqrt(math.log(max(p, 10)) / N)) * 0.35), 4)
        return A, lam, False


# ---------------------------------------------------------------------------
# Block A: Iron Law #1 Dense A100 FP64 Roofline (p = 1k .. 16k)
# ---------------------------------------------------------------------------

def run_blockA_dense_roofline(device: torch.device, cpu_threads: int = 32) -> dict:
    print("\n=== BLOCK A: Iron Law #1 Dense A100 FP64 Roofline (p=1k..16k + StdCorr OffDiag) ===", flush=True)
    # Warm-up cuSOLVER FP64 eigh
    _w = torch.randn((512, 512), dtype=torch.float64, device=device)
    _ = torch.linalg.eigh(_w @ _w.T)
    sync_device(device)

    std_rows = []
    # Probe seeds [101, 102, 103] for p <= 4000, seed [101] for p in {8000, 12000, 16000}
    configs = [
        (1000, 500, 4, [101, 102, 103], 35.0, True),
        (2000, 500, 4, [101, 102, 103], 40.0, True),
        (4000, 500, 4, [101, 102, 103], 45.0, True),
        (8000, 500, 4, [101], 45.0, True),
        (12000, 500, 4, [101], 45.0, True),
        (16000, 500, 4, [101], 45.0, True),
    ]

    for p, N, k, seeds, dense_wlim, do_cpu in configs:
        for seed in seeds:
            A_np, lam, off_diag = make_highdim_spiked(p, N, k, support_per_factor=12, standardized_corr=False, seed=seed)
            A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
            A_cpu = torch.tensor(A_np, dtype=torch.float64, device=torch.device("cpu")) if do_cpu else None

            res3 = run_three_column_benchmark(
                A_gpu, A_cpu, k=k, lam=lam, off_diag_only=off_diag, cpu_threads=cpu_threads,
                tol=1e-6, init_size=64, add_per_round=24, max_rounds=14, tile_size=4096,
                run_cpu=(do_cpu and seed == 101), run_hybrid=True,
            )
            res3.pop("_S_idx", None)
            res3.pop("_X_SS", None)

            # Dense A100 FP64 baselines (materializing p x p Sigma_hat!)
            dense_admm_info = None
            dense_rhpdhg_info = None
            dense_single_eigh_s = None
            dense_oom = False
            try:
                clear_cuda()
                t_mat0 = time.perf_counter()
                Sig_dense = A_gpu.T @ A_gpu
                Sig_dense = 0.5 * (Sig_dense + Sig_dense.T)
                Lam_dense = torch.full((p, p), lam, dtype=torch.float64, device=device)
                sync_device(device)
                t_mat = time.perf_counter() - t_mat0

                # Measure 1 exact dense FP64 eigh on A100
                t_e0 = time.perf_counter()
                _ = torch.linalg.eigh(Sig_dense)
                sync_device(device)
                dense_single_eigh_s = time.perf_counter() - t_e0

                # Run Dense A100 rHPDHG & ADMM (full solve for p <= 4000, capped at dense_wlim for p >= 8000)
                r_dh = solve_subproblem_rhpdhg(Sig_dense, Lam_dense, k=k, tol=1e-6, max_iters=2000, check_every=20, wall_limit_s=dense_wlim)
                mb_dh = peak_mb(device)
                dense_rhpdhg_info = {
                    "elapsed_s": r_dh.elapsed_s + t_mat, "n_eigh": r_dh.n_eigh,
                    "rel_gap": r_dh.rel_gap, "converged": r_dh.converged, "peak_gpu_mb": mb_dh,
                }
                if p <= 8000:
                    r_da = solve_subproblem_admm(Sig_dense, Lam_dense, k=k, tol=1e-6, max_iters=2000, check_every=20, wall_limit_s=dense_wlim)
                    mb_da = peak_mb(device)
                    dense_admm_info = {
                        "elapsed_s": r_da.elapsed_s + t_mat, "n_eigh": r_da.n_eigh,
                        "rel_gap": r_da.rel_gap, "converged": r_da.converged, "peak_gpu_mb": mb_da,
                    }
                del Sig_dense, Lam_dense
                clear_cuda()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    dense_oom = True
                else:
                    dense_oom = True
                clear_cuda()

            pure_s = res3["pure_a100_gpu"]["total_s"]
            hyb_s = res3["hybrid_cpu96_a100"]["total_s"]
            sp_vs_dh_pure = (dense_rhpdhg_info["elapsed_s"] / max(pure_s, 1e-6)) if dense_rhpdhg_info else None
            sp_vs_dh_hyb = (dense_rhpdhg_info["elapsed_s"] / max(hyb_s, 1e-6)) if dense_rhpdhg_info else None

            row = {
                "p": p, "N": N, "k": k, "lam": lam, "seed": seed,
                "dense_sigma_gb": (p * p * 8.0) / (1024.0 ** 3),
                "dense_single_eigh_s": dense_single_eigh_s,
                "dense_oom": dense_oom,
                "dense_a100_rhpdhg": dense_rhpdhg_info,
                "dense_a100_admm": dense_admm_info,
                **res3,
                "speedup_pure_a100_vs_dense_rhpdhg": sp_vs_dh_pure,
                "speedup_hybrid_vs_dense_rhpdhg": sp_vs_dh_hyb,
            }
            std_rows.append(row)
            dh_str = (
                f"{dense_rhpdhg_info['elapsed_s']:.2f}s(g={dense_rhpdhg_info['rel_gap']:.1e},c={dense_rhpdhg_info['converged']},MB={dense_rhpdhg_info['peak_gpu_mb']:.0f})"
                if dense_rhpdhg_info else "OOM"
            )
            c_str = f"{res3['cpu32_all']['total_s']:.2f}s" if res3["cpu32_all"] else "skip"
            print(
                f"  [Roofline p={p} s={seed}] PureA100={pure_s:.3f}s | Hyb={hyb_s:.3f}s | CPU32={c_str} | "
                f"Dense_rHPDHG={dh_str} | 1xEigh={dense_single_eigh_s if dense_single_eigh_s else -1:.3f}s | "
                f"vsDense(Pure/Hyb)={sp_vs_dh_pure if sp_vs_dh_pure else -1:.1f}x/{sp_vs_dh_hyb if sp_vs_dh_hyb else -1:.1f}x | "
                f"gap={res3['pure_a100_gpu']['rel_gap']:.1e} ({res3['pure_a100_gpu']['cert_tier']}) | MB={res3['pure_a100_gpu']['peak_gpu_mb']:.0f}",
                flush=True,
            )

    # Anti-Static-Screening Standardized Correlation + Off-Diagonal Roofline (0.0% static screening!)
    corr_rows = []
    for p, N, k in [(2000, 600, 4), (4000, 600, 4), (8000, 600, 4)]:
        A_np, lam, off_diag = make_highdim_spiked(p, N, k, support_per_factor=12, standardized_corr=True, seed=101, signal_scale=18.0)
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        A_cpu = torch.tensor(A_np, dtype=torch.float64, device=torch.device("cpu"))
        res3 = run_three_column_benchmark(
            A_gpu, A_cpu, k=k, lam=lam, off_diag_only=off_diag, cpu_threads=cpu_threads,
            tol=1e-6, init_size=64, add_per_round=24, max_rounds=16, tile_size=4096,
            run_cpu=True, run_hybrid=True,
        )
        res3.pop("_S_idx", None)
        res3.pop("_X_SS", None)

        clear_cuda()
        t_m0 = time.perf_counter()
        Sig_d = 0.5 * (A_gpu.T @ A_gpu + (A_gpu.T @ A_gpu).T)
        Lam_d = torch.full((p, p), lam, dtype=torch.float64, device=device)
        Lam_d.fill_diagonal_(0.0)
        sync_device(device)
        t_m = time.perf_counter() - t_m0
        r_dh = solve_subproblem_rhpdhg(Sig_d, Lam_d, k=k, tol=1e-6, max_iters=2000, check_every=20, wall_limit_s=40.0)
        mb_dh = peak_mb(device)
        del Sig_d, Lam_d
        clear_cuda()

        pure_s = res3["pure_a100_gpu"]["total_s"]
        hyb_s = res3["hybrid_cpu96_a100"]["total_s"]
        row = {
            "p": p, "N": N, "k": k, "lam": lam, "off_diag_only": True,
            "static_screening_pruned_pct": 0.0,
            "dense_a100_rhpdhg": {
                "elapsed_s": r_dh.elapsed_s + t_m, "n_eigh": r_dh.n_eigh,
                "rel_gap": r_dh.rel_gap, "converged": r_dh.converged, "peak_gpu_mb": mb_dh,
            },
            **res3,
            "speedup_pure_a100_vs_dense_rhpdhg": (r_dh.elapsed_s + t_m) / max(pure_s, 1e-6),
            "speedup_hybrid_vs_dense_rhpdhg": (r_dh.elapsed_s + t_m) / max(hyb_s, 1e-6),
        }
        corr_rows.append(row)
        print(
            f"  [StdCorr OffDiag p={p} static_scr=0%] PureA100={pure_s:.2f}s | Hyb={hyb_s:.2f}s | "
            f"CPU32={res3['cpu32_all']['total_s']:.2f}s | Dense_rHPDHG={r_dh.elapsed_s+t_m:.2f}s(g={r_dh.rel_gap:.1e},c={r_dh.converged}) | "
            f"vsDense={row['speedup_pure_a100_vs_dense_rhpdhg']:.1f}x | gap={res3['pure_a100_gpu']['rel_gap']:.1e} | skip={res3['pure_a100_gpu']['tile_skip_rate_pct']:.1f}%",
            flush=True,
        )

    return {"standard_roofline": std_rows, "std_corr_offdiag_roofline": corr_rows}


# ---------------------------------------------------------------------------
# Block B: Ultra-High-Dim Scaling (p=20k..100k, N=1000) & Large-|S*| Crossover
# ---------------------------------------------------------------------------

def run_blockB_ultra_highdim_crossover(
    device: torch.device, cpu_threads: int = 32, save_cb=None, existing_rows: Optional[List[dict]] = None,
    run_cpu: bool = True,
) -> dict:
    print("\n=== BLOCK B: Ultra-High-Dim Scaling (p=20k..100k, N=1000) & Large-|S*| CPU Crossover ===", flush=True)
    cases = [
        ("Synth_p20k_N1000_k4", 20000, 1000, 4, 15, False, 16.0, 0),
        ("Synth_p50k_N1000_k4", 50000, 1000, 4, 15, False, 18.0, 0),
        ("Synth_p100k_N1000_k4", 100000, 1000, 4, 15, False, 20.0, 0),
        ("Synth_p10k_N1000_StdCorr_OffDiag", 10000, 1000, 4, 15, True, 20.0, 0),
        ("Synth_p10k_N1000_LargeS_s400", 10000, 1000, 4, 105, False, 24.0, 0),
    ]

    rows = list(existing_rows) if existing_rows else []
    done_labels = {r["label"] for r in rows}
    for label, p, N, k, spf, std_c, sig_sc, bg_r in cases:
        if label in done_labels:
            print(f"  [RESUME skip Block B {label}]", flush=True)
            continue
        A_np, lam, off_diag = make_highdim_spiked(
            p, N, k, support_per_factor=spf, standardized_corr=std_c, seed=101, signal_scale=sig_sc, bg_rank=bg_r
        )
        # For LargeS_s400, lower lambda slightly so true support is genuinely ~350-450
        if "LargeS_s400" in label:
            lam = 0.22
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        A_cpu = torch.tensor(A_np, dtype=torch.float64, device=torch.device("cpu")) if run_cpu else None

        init_s = 420 if "LargeS_s400" in label else 64
        add_r = 48 if "LargeS_s400" in label else 24
        res3 = run_three_column_benchmark(
            A_gpu, A_cpu, k=k, lam=lam, off_diag_only=off_diag, cpu_threads=cpu_threads,
            tol=1e-6, init_size=init_s, add_per_round=add_r, max_rounds=12, tile_size=4096,
            max_nnz=45_000_000, inner_wall_limit_s=15.0, gpu_wall_limit_s=35.0, cpu_wall_limit_s=60.0,
            run_cpu=run_cpu, run_hybrid=True,
        )
        res3.pop("_S_idx", None)
        res3.pop("_X_SS", None)
        del A_gpu, A_cpu
        clear_cuda()

        row = {
            "label": label, "p": p, "N": N, "k": k, "lam": lam, "off_diag_only": off_diag,
            "dense_sigma_fp64_gb": (p * p * 8.0) / (1024.0 ** 3),
            **res3,
        }
        rows.append(row)
        g = res3["pure_a100_gpu"]
        h = res3["hybrid_cpu96_a100"]
        c = res3["cpu32_all"]
        if c is not None:
            to_tag = ">" if c.get("timed_out") else ""
            c_str = f"{to_tag}{c['total_s']:.2f}s (ext={c['t_extract_s']:.2f},in={c['t_inner_s']:.2f})"
            sp_str = f"GPU/CPU={to_tag}{res3['speedup_pure_a100_vs_cpu32']:.2f}x (Hyb/CPU={to_tag}{res3['speedup_hybrid_vs_cpu32']:.2f}x)"
        else:
            c_str = "deferred_cpu_pass"
            sp_str = "GPU/CPU=pending"
        print(
            f"  [{label}] p={p:,} (dense={row['dense_sigma_fp64_gb']:.1f}GB) | |S*|={g['s_support']} (|S_fin|={g['s_final']}) | "
            f"PureA100={g['total_s']:.2f}s (ext={g['t_extract_s']:.2f},in={g['t_inner_s']:.2f}) | Hyb={h['total_s']:.2f}s | "
            f"CPU32={c_str} | {sp_str} | "
            f"gap={g['rel_gap']:.1e} ({g['cert_tier']}) | MB={g['peak_gpu_mb']:.0f}",
            flush=True,
        )
        if save_cb is not None:
            save_cb({"ultra_highdim_crossover": rows})
    return {"ultra_highdim_crossover": rows}


# ---------------------------------------------------------------------------
# Block C: Real High-Dimensional Public Datasets on A100 FP64
# ---------------------------------------------------------------------------

def load_part1_real_datasets(data_dir: Path) -> List[Tuple[str, np.ndarray, str, bool, List[float], int, int]]:
    """Return list of (name, A_np, prep_desc, off_diag_only, lam_grid, max_rounds, add_per_round)."""
    loaded = []

    # 1. RCV1 (p=47,236, N=2000) — Raw + Corr_OffDiag (Proposal 3: max_rounds=30, add_per_round=64!)
    try:
        from sklearn.datasets import fetch_rcv1
        rcv = fetch_rcv1(subset="train", data_home=str(data_dir))
        N_use = 2000
        X = rcv.data[:N_use].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        nz_vars = col_var[col_var > 0]
        ref_var = float(np.mean(nz_vars))
        A_raw = X / math.sqrt(X.shape[0] * max(ref_var, 1e-12))
        loaded.append((
            "RCV1_p47k_N2000_Raw", A_raw,
            f"sklearn RCV1 train[:2000] (N={A_raw.shape[0]}, p={A_raw.shape[1]}), centered TF-IDF, mean_nz(diag)=1.0",
            False, [5.0, 3.0, 1.8], 14, 24,
        ))
        keep_nz = col_var > 1e-12
        X_nz = X[:, keep_nz]
        A_corr = X_nz / np.maximum(np.linalg.norm(X_nz, axis=0, keepdims=True), 1e-12)
        loaded.append((
            f"RCV1_p{A_corr.shape[1]}_N2000_Corr_OffDiag", A_corr,
            f"sklearn RCV1 train[:2000] nonzero cols (N={A_corr.shape[0]}, p={A_corr.shape[1]}), unit-var Sigma_ii=1 + lam_ii=0 (0% static screening)",
            True, [0.75, 0.65, 0.55, 0.45], 30, 64,
        ))
    except Exception as e:
        print(f"  [WARN] RCV1 load failed: {e}", flush=True)

    # 2. PBMC3k (p=13,714, N=2700) — Raw + Corr_OffDiag (0% static screening)
    try:
        pbmc_mtx = data_dir / "pbmc3k" / "filtered_gene_bc_matrices" / "hg19" / "matrix.mtx"
        pbmc_tgz = data_dir / "pbmc3k.tar.gz"
        if not pbmc_mtx.exists() and pbmc_tgz.exists():
            import tarfile
            with tarfile.open(pbmc_tgz) as tf:
                tf.extractall(data_dir / "pbmc3k")
        if pbmc_mtx.exists():
            from scipy.io import mmread
            mat = mmread(str(pbmc_mtx)).tocsc().T
            gene_counts = np.asarray((mat > 0).sum(axis=0)).ravel()
            mat = mat[:, gene_counts >= 3].astype(np.float64)
            cell_sums = np.asarray(mat.sum(axis=1)).ravel()
            mat = sp.diags(1e4 / np.maximum(cell_sums, 1.0)) @ mat
            mat.data = np.log1p(mat.data)
            X = mat.toarray()
            X = X - X.mean(axis=0, keepdims=True)
            col_var = (X * X).sum(axis=0) / X.shape[0]
            A_raw = X / math.sqrt(X.shape[0] * max(float(col_var.mean()), 1e-12))
            loaded.append((
                f"PBMC3k_p{A_raw.shape[1]}_Raw", A_raw,
                f"10x PBMC3k (N={A_raw.shape[0]}, p={A_raw.shape[1]}), CP10k+log1p+centered, mean(diag)=1.0",
                False, [9.5, 5.5, 2.9, 1.6], 16, 24,
            ))
            A_corr = X / np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-12)
            loaded.append((
                f"PBMC3k_p{A_corr.shape[1]}_Corr_OffDiag", A_corr,
                f"10x PBMC3k (N={A_corr.shape[0]}, p={A_corr.shape[1]}), unit-var Sigma_ii=1 + lam_ii=0 (0% static screening)",
                True, [0.55, 0.45, 0.38], 18, 32,
            ))
    except Exception as e:
        print(f"  [WARN] PBMC3k load failed: {e}", flush=True)

    # 3. Arcene (p=10,000, N=100) — Proposal 3 properly calibrated lambda in [0.8, 8.0] < diag_max=15.91!
    try:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml(data_id=41157, as_frame=False, data_home=str(data_dir), parser="liac-arff")
        X = np.asarray(ds.data, dtype=np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        A = X / math.sqrt(X.shape[0] * max(float(col_var.mean()), 1e-12))
        loaded.append((
            "Arcene_p10k_N100_Calibrated", A,
            "OpenML-41157 (N=100, p=10000), centered, mean(diag)=1.0, diag_max=15.91, calibrated lam in [0.8, 8.0]",
            False, [8.0, 5.0, 3.0, 1.5, 0.8], 16, 48,
        ))
    except Exception as e:
        print(f"  [WARN] Arcene load failed: {e}", flush=True)

    # 4. 20Newsgroups (p=130,107, N=2000) — ultra-high-dim 135 GB dense FP64 OOM!
    try:
        from sklearn.datasets import fetch_20newsgroups_vectorized
        ng = fetch_20newsgroups_vectorized(subset="train", data_home=str(data_dir))
        N_use = 2000
        X = ng.data[:N_use].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        nz_vars = col_var[col_var > 0]
        ref_var = float(np.mean(nz_vars))
        A_ng = X / math.sqrt(X.shape[0] * max(ref_var, 1e-12))
        loaded.append((
            f"20Newsgroups_p{A_ng.shape[1]}_N2000_Raw", A_ng,
            f"sklearn 20Newsgroups train[:2000] (N={A_ng.shape[0]}, p={A_ng.shape[1]}), centered TF-IDF, mean_nz(diag)=1.0 (135 GB dense OOM)",
            False, [25.0, 12.0, 6.0], 12, 24,
        ))
    except Exception as e:
        print(f"  [WARN] 20Newsgroups load failed: {e}", flush=True)

    return loaded


def run_blockC_real_datasets(
    device: torch.device, data_dir: Path, cpu_threads: int = 32, save_cb=None, existing_res: Optional[List[dict]] = None,
    run_cpu: bool = True,
) -> dict:
    print("\n=== BLOCK C: Real High-Dimensional Public Benchmarks on A100 FP64 (3-Column Timing) ===", flush=True)
    datasets = load_part1_real_datasets(data_dir)
    all_res = list(existing_res) if existing_res else []
    done_ds = {r["dataset"] for r in all_res}
    k = 3

    for ds_name, A_np, prep_desc, off_diag_only, lam_grid, max_rds, add_r in datasets:
        if ds_name in done_ds:
            print(f"  [RESUME skip Block C {ds_name}]", flush=True)
            continue
        N, p = A_np.shape
        print(f"\n--- Real Dataset: {ds_name} (N={N}, p={p:,}, off_diag={off_diag_only}) ---", flush=True)
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        A_cpu = torch.tensor(A_np, dtype=torch.float64, device=torch.device("cpu")) if run_cpu else None

        # Exact dense PCA top-k variance
        if N <= p:
            G_N = A_gpu @ A_gpu.T
            ev_pca = torch.linalg.eigvalsh(0.5 * (G_N + G_N.T))
        else:
            ev_pca = torch.linalg.eigvalsh(0.5 * (A_gpu.T @ A_gpu + (A_gpu.T @ A_gpu).T))
        pca_var_k = float(ev_pca[-k:].sum().item())
        total_var = float(ev_pca.clamp(min=0.0).sum().item())
        diag_sig = (A_gpu * A_gpu).sum(dim=0)
        print(f"  PCA top-{k}={pca_var_k:.2f} ({100*pca_var_k/max(total_var,1e-12):.1f}%), diag_max={float(diag_sig.max()):.2f}, lam_grid={lam_grid}", flush=True)

        sweeps = []
        for idx_l, lam in enumerate(lam_grid):
            static_scr = 0.0 if off_diag_only else float(100.0 * (diag_sig <= lam).float().mean().item())
            # Run 32-core CPU comparison on first 2 lambdas per dataset (or deferred to zero-GPUh --cpu-only pass)
            do_cpu = run_cpu and (idx_l < 2)
            res3 = run_three_column_benchmark(
                A_gpu, A_cpu, k=k, lam=lam, off_diag_only=off_diag_only, cpu_threads=cpu_threads,
                tol=1e-6, init_size=min(p, 64), add_per_round=add_r, max_rounds=max_rds,
                tile_size=4096, max_nnz=45_000_000, inner_wall_limit_s=12.0, gpu_wall_limit_s=35.0,
                cpu_wall_limit_s=60.0, run_cpu=do_cpu, run_hybrid=True,
            )
            S_idx = res3.pop("_S_idx")
            X_SS = res3.pop("_X_SS")
            f_var = compute_fantope_explained_var(A_gpu, S_idx, X_SS, k)
            pct_pca = 100.0 * f_var["subspace_adj_var"] / max(pca_var_k, 1e-12)

            supp_m = max(k, f_var["union_support"])
            tp = run_tpower_deflated(A_gpu, k=k, card=min(p, max(1, supp_m // k)))
            tp["pct_of_pca"] = 100.0 * tp["adj_var"] / max(pca_var_k, 1e-12)

            g = res3["pure_a100_gpu"]
            h = res3["hybrid_cpu96_a100"]
            c = res3["cpu32_all"]
            row = {
                "lam": lam, "off_diag_only": off_diag_only,
                "static_screening_pruned_pct": static_scr,
                "fantope_subspace_var": f_var["subspace_adj_var"],
                "fantope_pct_of_pca": pct_pca,
                "tpower_matched_percomp": tp,
                **res3,
            }
            sweeps.append(row)
            c_str = f"{c['total_s']:.2f}s" if c else "skip"
            sp_p = f"{res3['speedup_pure_a100_vs_cpu32']:.2f}x" if res3["speedup_pure_a100_vs_cpu32"] else "n/a"
            sp_h = f"{res3['speedup_hybrid_vs_cpu32']:.2f}x" if res3["speedup_hybrid_vs_cpu32"] else "n/a"
            print(
                f"  lam={lam:.3f} | scr={static_scr:.1f}% | |S*|={g['s_support']}(fin={g['s_final']},r={g['rounds']}) | "
                f"var={pct_pca:.1f}% vs TPower(u={tp['union_support']})={tp['pct_of_pca']:.1f}% | "
                f"PureA100={g['total_s']:.2f}s (in={g['t_inner_s']:.2f},ext={g['t_extract_s']:.2f}) | Hyb={h['total_s']:.2f}s | CPU32={c_str} ({sp_p}/{sp_h}) | "
                f"nnz={g['nnz_MOO']:,}({g['density_MOO_pct']:.3f}%) skip={g['tile_skip_rate_pct']:.1f}% | gap={g['rel_gap']:.1e} ({g['cert_tier']}) | MB={g['peak_gpu_mb']:.0f}",
                flush=True,
            )
            if g["total_s"] > 50.0 or g["s_final"] > 1200:
                print(f"  [Stop lambda descent on {ds_name}: pure_s={g['total_s']:.1f}s, |S_fin|={g['s_final']}]", flush=True)
                break

        # GPower_L1 Pareto sweep
        g_max = float(torch.linalg.norm(A_gpu, dim=0).max().item())
        gp_list = []
        for frac in [0.45, 0.30, 0.20, 0.12]:
            gp = run_gpower_l1_deflated(A_gpu, k=k, gamma=g_max * frac)
            gp["pct_of_pca"] = 100.0 * gp["adj_var"] / max(pca_var_k, 1e-12)
            gp_list.append(gp)

        all_res.append({
            "dataset": ds_name, "preprocessing": prep_desc, "N": N, "p": p, "k": k,
            "off_diag_only": off_diag_only, "pca_top_k_var": pca_var_k, "total_var": total_var,
            "diag_max": float(diag_sig.max().item()),
            "lambda_sweep": sweeps, "gpower_l1_pareto": gp_list,
        })
        if save_cb is not None:
            save_cb({"real_datasets": all_res})
        del A_gpu, A_cpu
        clear_cuda()

    return {"real_datasets": all_res}


# ---------------------------------------------------------------------------
# Block D: Sparse CCA (Veto-1i, Gao-Ma-Zhou 1409.8565) at p = 4,000
# ---------------------------------------------------------------------------

def run_blockD_sparse_cca(device: torch.device) -> dict:
    print("\n=== BLOCK D: Sparse CCA / Off-Block Fantope (Veto-1i, Gao-Ma-Zhou 1409.8565) ===", flush=True)
    rng = np.random.default_rng(101)
    N, p1, p2, k = 600, 2000, 2000, 3
    # Generate correlated 3-factor two-view sparse CCA problem
    U1 = np.zeros((p1, k), dtype=np.float64)
    U2 = np.zeros((p2, k), dtype=np.float64)
    for r in range(k):
        idx1 = np.arange(r * 10, r * 10 + 12)
        idx2 = np.arange(r * 10, r * 10 + 12)
        v1 = rng.normal(size=12); v1 /= np.linalg.norm(v1)
        v2 = rng.normal(size=12); v2 /= np.linalg.norm(v2)
        U1[idx1, r] = v1
        U2[idx2, r] = v2
    Z_shared = rng.normal(size=(N, k)) * np.sqrt(np.array([10.0, 8.0, 6.0]))
    A1_np = (Z_shared @ U1.T + rng.normal(size=(N, p1))) / math.sqrt(N)
    A2_np = (Z_shared @ U2.T + rng.normal(size=(N, p2))) / math.sqrt(N)
    # Unit-normalize columns so both views have uniform variance
    A1_np = A1_np / np.maximum(np.linalg.norm(A1_np, axis=0, keepdims=True), 1e-12)
    A2_np = A2_np / np.maximum(np.linalg.norm(A2_np, axis=0, keepdims=True), 1e-12)

    A1_gpu = torch.tensor(A1_np, dtype=torch.float64, device=device)
    A2_gpu = torch.tensor(A2_np, dtype=torch.float64, device=device)
    lam = 0.25

    clear_cuda()
    r_cca = solve_sparse_cca_schurlift(A1_gpu, A2_gpu, k=k, lam=lam, tol=1e-6, init_per_view=32, max_rounds=16, add_per_round=16)
    r_cca["peak_gpu_mb"] = peak_mb(device)

    # Dense 4000 x 4000 Jordan-Wielandt comparison on A100
    clear_cuda()
    t0 = time.perf_counter()
    S12 = A1_gpu.T @ A2_gpu
    Sig_jw = torch.zeros((p1 + p2, p1 + p2), dtype=torch.float64, device=device)
    Sig_jw[:p1, p1:] = S12
    Sig_jw[p1:, :p1] = S12.T
    Lam_jw = torch.zeros_like(Sig_jw)
    Lam_jw[:p1, p1:] = lam
    Lam_jw[p1:, :p1] = lam
    sync_device(device)
    t_mat = time.perf_counter() - t0
    r_dense = solve_subproblem_rhpdhg(Sig_jw, Lam_jw, k=k, tol=1e-6, max_iters=1500, check_every=20, wall_limit_s=25.0)
    mb_d = peak_mb(device)
    del Sig_jw, Lam_jw, S12
    clear_cuda()

    res = {
        "schurlift_sparse_cca": r_cca,
        "dense_a100_rhpdhg": {
            "elapsed_s": r_dense.elapsed_s + t_mat, "n_eigh": r_dense.n_eigh,
            "p_obj": r_dense.p_obj, "rel_gap": r_dense.rel_gap, "converged": r_dense.converged, "peak_gpu_mb": mb_d,
        },
        "speedup_vs_dense": (r_dense.elapsed_s + t_mat) / max(r_cca["total_s"], 1e-6),
        "p_obj_diff": abs(r_cca["p_obj"] - r_dense.p_obj),
    }
    print(
        f"  [Sparse CCA p=4000 static_scr=0%] SchurLift={r_cca['total_s']:.2f}s (|S_fin|={r_cca['s_final']}, gap={r_cca['rel_gap']:.1e}, MB={r_cca['peak_gpu_mb']:.0f}) "
        f"vs Dense_rHPDHG={res['dense_a100_rhpdhg']['elapsed_s']:.2f}s (gap={r_dense.rel_gap:.1e}, c={r_dense.converged}, MB={mb_d:.0f}) | "
        f"speedup={res['speedup_vs_dense']:.1f}x, p_obj_diff={res['p_obj_diff']:.2e}",
        flush=True,
    )
    return res


def run_cpu_only_backfill(payload: dict, data_dir: Path, cpu_threads: int, save_cb) -> None:
    """Zero-GPUh CPU-only pass on the EXACT SAME physical host (true unthrottled 32-thread Xeon FP64)
    to fill/verify Column 3 (cpu32_all) across Blocks A, B, and C without occupying any A100 GPU slot.
    """
    print(f"\n=== CPU-ONLY BACKFILL PASS (CUDA disabled, true {cpu_threads}-thread Xeon FP64, cap=60s/case) ===", flush=True)
    torch.set_num_threads(cpu_threads)
    print(f"  torch.get_num_threads()={torch.get_num_threads()}", flush=True)

    def _run_cpu(A_np: np.ndarray, k: int, lam: float, off_diag: bool, init_s: int, add_r: int, max_r: int, inner_w: float = 15.0) -> dict:
        A_cpu = torch.tensor(A_np, dtype=torch.float64, device=torch.device("cpu"))
        r = solve_fantope_matrix_free(
            A=A_cpu, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6,
            inner_solver="hybrid", lift_method="schurlift",
            init_size=init_s, add_per_round=add_r, max_rounds=max_r,
            tile_size=4096, max_nnz=45_000_000, use_zero_lanczos=True,
            inner_cpu_offload_threshold=0, inner_wall_limit_s=inner_w,
            total_wall_limit_s=60.0,
        )
        return {
            "cpu_threads": cpu_threads,
            "unthrottled_mkl_omp": True,
            "total_s": r["total_s"],
            "t_inner_s": r["t_inner_s"],
            "t_lift_s": r["t_lift_s"],
            "t_extract_s": r["t_extract_s"],
            "t_lanczos_s": r["t_lanczos_s"],
            "rel_gap": r["rel_gap"],
            "converged": r["converged"],
            "timed_out": bool(r.get("timed_out", False)),
            "wall_limit_s": 60.0,
            "s_final": r["s_final"],
            "rounds": r["rounds"],
        }

    # 1. Refresh Block A seed=101 + StdCorr rows with unthrottled 32-thread MKL/OMP
    blkA = payload.get("blockA_dense_roofline", {})
    for row in blkA.get("standard_roofline", []):
        if row.get("seed") != 101:
            continue
        if row.get("cpu32_all") and row["cpu32_all"].get("unthrottled_mkl_omp"):
            continue
        A_np, lam, off_diag = make_highdim_spiked(row["p"], row["N"], row["k"], support_per_factor=12, standardized_corr=False, seed=101)
        c = _run_cpu(A_np, row["k"], lam, off_diag, init_s=64, add_r=24, max_r=14)
        row["cpu32_all"] = c
        row["cpu32_timed_out"] = c["timed_out"]
        row["speedup_pure_a100_vs_cpu32"] = c["total_s"] / max(row["pure_a100_gpu"]["total_s"], 1e-6)
        row["speedup_hybrid_vs_cpu32"] = c["total_s"] / max(row["hybrid_cpu96_a100"]["total_s"], 1e-6)
        print(f"  [CPU32 BlockA Std p={row['p']}] CPU32={'>' if c['timed_out'] else ''}{c['total_s']:.2f}s vs PureA100={row['pure_a100_gpu']['total_s']:.2f}s ({row['speedup_pure_a100_vs_cpu32']:.2f}x)", flush=True)
        save_cb()

    for row in blkA.get("std_corr_offdiag_roofline", []):
        if row.get("cpu32_all") and row["cpu32_all"].get("unthrottled_mkl_omp"):
            continue
        A_np, lam, off_diag = make_highdim_spiked(row["p"], row["N"], row["k"], support_per_factor=12, standardized_corr=True, seed=101, signal_scale=18.0)
        c = _run_cpu(A_np, row["k"], lam, off_diag, init_s=64, add_r=24, max_r=16)
        row["cpu32_all"] = c
        row["cpu32_timed_out"] = c["timed_out"]
        row["speedup_pure_a100_vs_cpu32"] = c["total_s"] / max(row["pure_a100_gpu"]["total_s"], 1e-6)
        row["speedup_hybrid_vs_cpu32"] = c["total_s"] / max(row["hybrid_cpu96_a100"]["total_s"], 1e-6)
        print(f"  [CPU32 BlockA StdCorr p={row['p']}] CPU32={'>' if c['timed_out'] else ''}{c['total_s']:.2f}s vs PureA100={row['pure_a100_gpu']['total_s']:.2f}s ({row['speedup_pure_a100_vs_cpu32']:.2f}x)", flush=True)
        save_cb()

    # 2. Fill Block B rows
    case_map = {
        "Synth_p20k_N1000_k4": (20000, 1000, 4, 15, False, 16.0, 0, 64, 24),
        "Synth_p50k_N1000_k4": (50000, 1000, 4, 15, False, 18.0, 0, 64, 24),
        "Synth_p100k_N1000_k4": (100000, 1000, 4, 15, False, 20.0, 0, 64, 24),
        "Synth_p10k_N1000_StdCorr_OffDiag": (10000, 1000, 4, 15, True, 20.0, 0, 64, 24),
        "Synth_p10k_N1000_LargeS_s400": (10000, 1000, 4, 105, False, 24.0, 0, 420, 48),
    }
    for row in payload.get("blockB_ultra_highdim_crossover", {}).get("ultra_highdim_crossover", []):
        if row.get("cpu32_all") and row["cpu32_all"].get("unthrottled_mkl_omp"):
            continue
        p, N, k, spf, std_c, sig_sc, bg_r, init_s, add_r = case_map[row["label"]]
        A_np, lam, off_diag = make_highdim_spiked(p, N, k, support_per_factor=spf, standardized_corr=std_c, seed=101, signal_scale=sig_sc, bg_rank=bg_r)
        if "LargeS_s400" in row["label"]:
            lam = 0.22
        c = _run_cpu(A_np, k, lam, off_diag, init_s=init_s, add_r=add_r, max_r=12)
        row["cpu32_all"] = c
        row["cpu32_timed_out"] = c["timed_out"]
        row["speedup_pure_a100_vs_cpu32"] = c["total_s"] / max(row["pure_a100_gpu"]["total_s"], 1e-6)
        row["speedup_hybrid_vs_cpu32"] = c["total_s"] / max(row["hybrid_cpu96_a100"]["total_s"], 1e-6)
        print(f"  [CPU32 BlockB {row['label']}] CPU32={'>' if c['timed_out'] else ''}{c['total_s']:.2f}s vs PureA100={row['pure_a100_gpu']['total_s']:.2f}s ({'>' if c['timed_out'] else ''}{row['speedup_pure_a100_vs_cpu32']:.2f}x)", flush=True)
        save_cb()

    # 3. Fill Block C first 2 lambdas per real dataset
    ds_list = load_part1_real_datasets(data_dir)
    ds_lookup = {d[0]: d for d in ds_list}
    for ds_entry in payload.get("blockC_real_datasets", {}).get("real_datasets", []):
        name = ds_entry["dataset"]
        if name not in ds_lookup:
            continue
        _, A_np, _, off_diag, _, max_rds, add_r = ds_lookup[name]
        p = A_np.shape[1]
        k = ds_entry["k"]
        for idx_l, sw in enumerate(ds_entry.get("lambda_sweep", [])):
            if idx_l >= 2:
                break
            if sw.get("cpu32_all") and sw["cpu32_all"].get("unthrottled_mkl_omp"):
                continue
            c = _run_cpu(A_np, k, sw["lam"], off_diag, init_s=min(p, 64), add_r=add_r, max_r=max_rds, inner_w=12.0)
            sw["cpu32_all"] = c
            sw["cpu32_timed_out"] = c["timed_out"]
            sw["speedup_pure_a100_vs_cpu32"] = c["total_s"] / max(sw["pure_a100_gpu"]["total_s"], 1e-6)
            sw["speedup_hybrid_vs_cpu32"] = c["total_s"] / max(sw["hybrid_cpu96_a100"]["total_s"], 1e-6)
            print(f"  [CPU32 BlockC {name} lam={sw['lam']}] CPU32={'>' if c['timed_out'] else ''}{c['total_s']:.2f}s vs PureA100={sw['pure_a100_gpu']['total_s']:.2f}s ({'>' if c['timed_out'] else ''}{sw['speedup_pure_a100_vs_cpu32']:.2f}x)", flush=True)
            save_cb()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/home/ma-user/work/qll/ar-exp/AR106-08/data")
    ap.add_argument("--out", type=str, default="results/part1_schurlift_main.json")
    ap.add_argument("--cpu-threads", type=int, default=32)
    ap.add_argument("--resume", action="store_true", help="Resume from existing checkpoint JSON without redoing completed blocks.")
    ap.add_argument("--gpu-only", action="store_true", help="Run Pure A100 + Hybrid columns only (defer CPU32 column to zero-GPUh --cpu-only pass).")
    ap.add_argument("--cpu-only", action="store_true", help="Zero-GPUh pass on same host to backfill unthrottled 32-thread CPU column.")
    args = ap.parse_args()

    t_global = time.perf_counter()
    out_path = Path(args.out)

    if args.cpu_only:
        assert out_path.exists(), f"--cpu-only requires existing {out_path}"
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        def save_cpu_ckpt() -> None:
            payload["meta"]["cpu_backfill_wall_s"] = time.perf_counter() - t_global
            payload["meta"]["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            atomic_write_json(out_path, payload)
        run_cpu_only_backfill(payload, Path(args.data_dir), cpu_threads=args.cpu_threads, save_cb=save_cpu_ckpt)
        save_cpu_ckpt()
        print(f"\nPART 1 CPU-ONLY BACKFILL DONE! ({payload['meta']['cpu_backfill_wall_s']:.1f}s, 0.0000 GPUh)", flush=True)
        return

    assert torch.cuda.is_available(), "Part 1 MUST run on A100 GPU!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"AR106-08 Part 1 starting on {device} ({gpu_name}), torch={torch.__version__}, allow_tf32={torch.backends.cuda.matmul.allow_tf32}, resume={args.resume}, gpu_only={args.gpu_only}", flush=True)

    prev_wall_s = 0.0
    payload = None
    if args.resume and out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            prev_wall_s = float(payload.get("meta", {}).get("total_wall_s", 0.0))
            print(f"  [RESUME] Loaded existing checkpoint {out_path} (keys={list(payload.keys())}, prev_wall_s={prev_wall_s:.1f}s)", flush=True)
        except Exception as e:
            print(f"  [WARN] Could not load resume checkpoint: {e}", flush=True)
            payload = None

    if payload is None:
        payload = {
            "meta": {
                "idea_id": "AR106-08",
                "stage": "stage0a_part1_a100_fp64",
                "device": str(device),
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "dtype": "torch.float64",
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "probe_seeds": [101, 102, 103],
                "cpu_threads_benchmark": args.cpu_threads,
                "tier1_harness_imported": tier1_harness is not None,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        }

    def save_ckpt() -> None:
        payload["meta"]["total_wall_s"] = prev_wall_s + (time.perf_counter() - t_global)
        payload["meta"]["est_gpuh"] = payload["meta"]["total_wall_s"] / 3600.0
        payload["meta"]["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(out_path, payload)

    run_cpu_flag = not args.gpu_only

    if "blockA_dense_roofline" not in payload:
        payload["blockA_dense_roofline"] = run_blockA_dense_roofline(device, cpu_threads=args.cpu_threads)
        save_ckpt()
    else:
        print("  [RESUME skip Block A: already complete]", flush=True)

    def _save_b(d: dict) -> None:
        payload["blockB_ultra_highdim_crossover"] = d
        save_ckpt()

    existing_b = payload.get("blockB_ultra_highdim_crossover", {}).get("ultra_highdim_crossover", [])
    if len(existing_b) < 5:
        payload["blockB_ultra_highdim_crossover"] = run_blockB_ultra_highdim_crossover(
            device, cpu_threads=args.cpu_threads, save_cb=_save_b, existing_rows=existing_b, run_cpu=run_cpu_flag
        )
        save_ckpt()
    else:
        print("  [RESUME skip Block B: already complete]", flush=True)

    def _save_c(d: dict) -> None:
        payload["blockC_real_datasets"] = d
        save_ckpt()

    existing_c = payload.get("blockC_real_datasets", {}).get("real_datasets", [])
    payload["blockC_real_datasets"] = run_blockC_real_datasets(
        device, Path(args.data_dir), cpu_threads=args.cpu_threads, save_cb=_save_c, existing_res=existing_c, run_cpu=run_cpu_flag
    )
    save_ckpt()

    if "blockD_sparse_cca" not in payload:
        payload["blockD_sparse_cca"] = run_blockD_sparse_cca(device)
        save_ckpt()
    else:
        print("  [RESUME skip Block D: already complete]", flush=True)

    total_s = payload["meta"]["total_wall_s"]
    print(f"\nPART 1 GPU PASS DONE! Saved to {out_path} (total={total_s:.1f}s = {total_s/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
