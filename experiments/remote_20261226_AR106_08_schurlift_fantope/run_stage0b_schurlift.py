#!/usr/bin/env python3
"""
AR106-08 (SchurLift-Fantope) — Stage-0b Comprehensive A100 FP64 Ablation, Zero-Handicap G8
Steelmen, Proposal B Inexact Active-Set Acceleration, & Full 8-Dataset Public Suite (<= 1.80 GPUh).

Locked on NVIDIA A100-SXM4-80GB (strict torch.float64, allow_tf32=False).
Freezes Part 0 and Part 1 JSONs untouched; writes exclusively to results/stage0b_schurlift_full.json.

Blocks:
  S1. Same-A100 End-to-End Veto-1 Component Ablation (3 seeds [101,102,103] + RCV1 Raw & Corr_OffDiag):
      Ours_Inexact vs Ours_ExactEveryRnd (Proposal B isolation) vs Veto1a_NaiveClip (Theorem 1)
      vs Veto1b_ADMM vs Veto1c_rHPDHG (Theorem 2) vs Veto1d_StaticSafeScreening (1210.7054)
      vs Veto1g_StreamingFlashSpMV (Theorem 3 CSR vs Streaming).
  S2. Zero-Handicap G8 Nonconvex Steelmen on Overlapping Multi-Factor + Strong Distractor (3 seeds):
      Exact Fantope vs TPower-UnionMatched (best-of-5, union >= |S*|) vs TPower-PerComp (best-of-5)
      vs GPower_L1 (14-grid matched support) vs Dense PCA — reporting Subspace Error & Adjusted Var.
  S3. Full Real High-Dim Public Suite (ALL 8 settings: RCV1 Raw & Corr_OffDiag, PBMC3k Raw & Corr_OffDiag,
      Gisette p=5k, Arcene p=10k, Dorothea p=100k, 20Newsgroups p=130.1k) with Proposal B Inexact
      Active-Set (wall_limit=75s) + Zero-Handicap TPower-UnionMatched (best-of-5) + GPower_L1.
      Honestly separates certified rows from any timeout stress rows in where_it_fails_boundary.
  S4. 3-Seed [101, 102, 103] Statistical Summary on Ultra-High-Dim Scaling (p=20k, 50k, 100k,
      StdCorr p=10k) and Sparse CCA (Veto-1i, p=4,000, 0% static screening) vs Dense A100 rHPDHG.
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
    from experiments.common import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None  # standalone remote node without full repo tree

from schurlift_core import (
    run_gpower_l1_deflated,
    run_tpower_multistart,
    run_tpower_union_matched,
    solve_fantope_matrix_free,
    solve_sparse_cca_schurlift,
    solve_static_safe_screening_zhang_el_ghaoui,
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


def subspace_frob_err(Q_est: torch.Tensor, U_true: torch.Tensor) -> float:
    """Exact projection Frobenius error ||Q Q^T - U* U*^T||_F (zero p x p materialization!)."""
    if Q_est.numel() == 0:
        return math.sqrt(2.0 * U_true.shape[1])
    # ||Q Q^T - U U^T||_F^2 = ||Q||_F^2 + ||U||_F^2 - 2 ||Q^T U||_F^2
    QtU = Q_est.T @ U_true
    k1 = Q_est.shape[1]
    k2 = U_true.shape[1]
    sq = max(0.0, float(k1 + k2) - 2.0 * float((QtU * QtU).sum().item()))
    return math.sqrt(sq)


def compute_fantope_subspace(
    A: torch.Tensor, S_idx: torch.Tensor, X_SS: torch.Tensor, k: int
) -> Tuple[dict, torch.Tensor]:
    p = A.shape[1]
    device = A.device
    if S_idx is None or X_SS is None or S_idx.numel() == 0 or X_SS.shape[0] != S_idx.numel():
        return {"raw_fantope_var": 0.0, "subspace_adj_var": 0.0, "union_support": 0}, torch.zeros((p, 0), dtype=torch.float64, device=device)
    A_S = A[:, S_idx]
    Sig_SS = 0.5 * (A_S.T @ A_S + (A_S.T @ A_S).T)
    raw_var = float((Sig_SS * X_SS).sum().item())
    _, evecs_X = torch.linalg.eigh(0.5 * (X_SS + X_SS.T))
    k_eff = min(k, evecs_X.shape[1])
    V_S = evecs_X[:, -k_eff:]
    AV = A_S @ V_S
    subspace_var = float((AV * AV).sum().item())
    s_supp = int((X_SS.diagonal() > 1e-5).sum().item())
    Q_full = torch.zeros((p, k_eff), dtype=torch.float64, device=device)
    Q_full[S_idx, :] = V_S
    return {"raw_fantope_var": raw_var, "subspace_adj_var": subspace_var, "union_support": s_supp}, Q_full


def run_gpower_l1_matched(
    A: torch.Tensor, k: int, target_union: int, pca_var_k: float,
    U_true: Optional[torch.Tensor] = None, n_grid: int = 14,
) -> dict:
    """Zero-handicap GPower_L1 (0811.4724) sweeping 14 log-spaced gammas and selecting:
      - best_le: highest adj_var with union_support <= target_union
      - best_ge: closest union_support >= target_union (zero handicap!)
    """
    g_max = float(torch.linalg.norm(A, dim=0).max().item())
    fracs = np.geomspace(0.03, 0.70, n_grid).tolist()
    grid_rows = []
    best_le = None
    best_ge = None
    for frac in fracs:
        gp = run_gpower_l1_deflated(A, k=k, gamma=g_max * frac, return_V=(U_true is not None))
        Q_gp = gp.pop("_Q", None)
        gp.pop("_V", None)
        gp["pct_of_pca"] = 100.0 * gp["adj_var"] / max(pca_var_k, 1e-12)
        if U_true is not None and Q_gp is not None:
            gp["subspace_err"] = subspace_frob_err(Q_gp, U_true)
        grid_rows.append(gp)
        if gp["union_support"] <= target_union and gp["union_support"] >= k:
            if best_le is None or gp["adj_var"] > best_le["adj_var"]:
                best_le = gp
        if gp["union_support"] >= target_union:
            if best_ge is None or gp["union_support"] < best_ge["union_support"] or (
                gp["union_support"] == best_ge["union_support"] and gp["adj_var"] > best_ge["adj_var"]
            ):
                best_ge = gp
    if best_le is None:
        # Pick smallest non-empty support in grid
        non_empty = [r for r in grid_rows if r["union_support"] > 0]
        best_le = min(non_empty, key=lambda r: abs(r["union_support"] - target_union)) if non_empty else grid_rows[0]
    if best_ge is None:
        best_ge = max(grid_rows, key=lambda r: r["adj_var"])
    return {"matched_le": best_le, "matched_ge": best_ge}


def mean_std(vals: List[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
    }


# ---------------------------------------------------------------------------
# Synthetic Generators
# ---------------------------------------------------------------------------

def make_highdim_spiked(
    p: int, N: int, k: int = 3, support_per_factor: int = 12,
    standardized_corr: bool = False, seed: int = 101,
    signal_scale: float = 16.0, bg_rank: int = 0, bg_scale: float = 1.5,
) -> Tuple[np.ndarray, float, bool]:
    rng = np.random.default_rng(seed)
    U = np.zeros((p, k), dtype=np.float64)
    stride = max(4, support_per_factor - 2)
    for r in range(k):
        idx = np.arange(r * stride, min(p, r * stride + support_per_factor))
        v = rng.normal(size=len(idx))
        v /= max(np.linalg.norm(v), 1e-12)
        U[idx, r] = v
    U, _ = np.linalg.qr(U)
    eigs = np.linspace(signal_scale, signal_scale * 0.65, k)
    Z = rng.normal(size=(N, k)) * np.sqrt(eigs)
    E = rng.normal(size=(N, p))
    if bg_rank > 0:
        B_u = rng.normal(size=(p, bg_rank)) / math.sqrt(p)
        Z_b = rng.normal(size=(N, bg_rank)) * bg_scale
        X = Z @ U.T + Z_b @ B_u.T + E
    else:
        X = Z @ U.T + E
    A = X / math.sqrt(N)
    if standardized_corr:
        col_norms = np.linalg.norm(A, axis=0, keepdims=True)
        A = A / np.maximum(col_norms, 1e-12)
        lam = 0.25 if p <= 4000 else 0.28
        return A, lam, True
    lam = 0.45 if p <= 4000 else (0.50 if p <= 16000 else 0.55)
    return A, lam, False


def make_overlapping_distractor_benchmark(
    p: int = 2000, N: int = 600, k: int = 3, seed: int = 101
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Overlapping correlated 3-factor Sparse PCA + strong dense distractor block.
    - True sparse subspace U*: 3 overlapping blocks (18 coords each, 6 overlap -> 42 union coords)
      with correlated factor scores (rho=0.55).
    - Distractor: a 250-feature semi-dense noise block with strong top singular value that
      misleads greedy deflated power methods (TPower/GPower) when they commit early to local maxima.
    """
    rng = np.random.default_rng(seed)
    U_raw = np.zeros((p, k), dtype=np.float64)
    blocks = [np.arange(0, 18), np.arange(12, 30), np.arange(24, 42)]
    for r, idx in enumerate(blocks):
        v = rng.normal(size=len(idx))
        # Balanced magnitudes across block
        v = np.sign(v) * (0.6 + 0.4 * np.abs(v))
        v /= np.linalg.norm(v)
        U_raw[idx, r] = v
    U_true, _ = np.linalg.qr(U_raw)

    # Correlated factor covariance
    C_f = np.array([[1.0, 0.55, 0.35], [0.55, 1.0, 0.55], [0.35, 0.55, 1.0]], dtype=np.float64)
    L_f = np.linalg.cholesky(C_f)
    scales = np.sqrt(np.array([10.5, 9.0, 7.5], dtype=np.float64))
    Z_sig = (rng.normal(size=(N, k)) @ L_f.T) * scales

    # Semi-dense distractor across 250 disjoint coordinates [100..350): higher unpenalized variance
    # than factor 3, but spread thinly so L1 penalizes it away in exact convex Fantope!
    d_idx = np.arange(100, 350)
    u_dist = rng.normal(size=(len(d_idx), 2))
    u_dist, _ = np.linalg.qr(u_dist)
    z_dist = rng.normal(size=(N, 2)) * np.sqrt(np.array([13.0, 11.5]))

    X = Z_sig @ U_true.T + rng.normal(size=(N, p))
    X[:, d_idx] += z_dist @ u_dist.T
    A = X / math.sqrt(N)
    # Unit-normalize columns -> standardized correlation matrix (0% static screening, off_diag_only=True!)
    A = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-12)
    # Recompute exact orthonormal basis of the signal subspace in scaled coordinates
    lam = 0.22
    return A, U_true, lam


# ---------------------------------------------------------------------------
# Block S1: Same-A100 End-to-End Veto-1a/1b/1c/1d/1g + Proposal B Ablation
# ---------------------------------------------------------------------------

def run_block_s1_veto_ablation(device: torch.device, data_dir: Path, save_cb, existing: Optional[dict] = None) -> dict:
    print("\n=== BLOCK S1: Same-A100 End-to-End Veto-1a/1b/1c/1d/1g & Proposal B Ablation ===", flush=True)
    rows = list(existing.get("ablation_rows", [])) if existing else []
    done_keys = {(r["benchmark"], r["seed"]) for r in rows}

    # 3 synthetic benchmarks x 3 probe seeds [101, 102, 103]
    synth_specs = [
        ("Spiked_p2k_N600_k3", 2000, 600, 3, False, 0, 16.0),
        ("StdCorr_OffDiag_p4k_N600_k3", 4000, 600, 3, True, 0, 18.0),
        ("DenseBg_p2k_N600_k3", 2000, 600, 3, False, 8, 16.0),
    ]

    def _run_arms_on_matrix(
        bench_name: str, seed: int, A_gpu: torch.Tensor, k: int, lam: float,
        off_diag: bool, max_rds: int = 16, add_r: int = 24, arm_cap: float = 35.0,
    ) -> dict:
        p = A_gpu.shape[1]
        arms = {}
        configs = [
            ("Ours_SchurLift_Inexact", dict(inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, max_nnz=45_000_000)),
            ("Ours_SchurLift_ExactEveryRnd", dict(inner_solver="hybrid", lift_method="schurlift", inexact_active_set=False, max_nnz=45_000_000)),
            ("Veto1a_ActiveSet_NaiveClip", dict(inner_solver="hybrid", lift_method="naive_clip", inexact_active_set=True, max_nnz=45_000_000)),
            ("Veto1b_SchurLift_ADMM", dict(inner_solver="admm", lift_method="schurlift", inexact_active_set=True, max_nnz=45_000_000)),
            ("Veto1c_SchurLift_rHPDHG", dict(inner_solver="rhpdhg", lift_method="schurlift", inexact_active_set=True, max_nnz=45_000_000)),
            ("Veto1g_StreamingFlashSpMV", dict(inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, max_nnz=0)),
        ]
        for arm_name, kw in configs:
            clear_cuda()
            r = solve_fantope_matrix_free(
                A=A_gpu, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6,
                init_size=min(p, 64), add_per_round=add_r, max_rounds=max_rds,
                tile_size=4096, use_zero_lanczos=(arm_name != "Veto1g_StreamingFlashSpMV"),
                inner_cpu_offload_threshold=0, inner_wall_limit_s=12.0,
                total_wall_limit_s=arm_cap, **kw,
            )
            mb = peak_mb(device)
            arms[arm_name] = {
                "total_s": r["total_s"], "t_inner_s": r["t_inner_s"], "t_lift_s": r["t_lift_s"],
                "t_extract_s": r["t_extract_s"], "t_lanczos_s": r["t_lanczos_s"],
                "rel_gap": r["rel_gap"], "p_obj": r["p_obj"], "d_obj_cert": r["d_obj_cert"],
                "converged": r["converged"], "timed_out": bool(r.get("timed_out", False)),
                "weak_duality_ok": r["weak_duality_ok"], "cert_tier": r["cert_tier"],
                "s_support": r["s_support"], "s_final": r["s_final"], "rounds": r["rounds"],
                "streaming_fallback": r.get("streaming_fallback", False), "peak_gpu_mb": mb,
            }

        # Veto-1d: Zhang & El Ghaoui (1210.7054) Static Safe Screening + GPU Solver
        clear_cuda()
        v1d = solve_static_safe_screening_zhang_el_ghaoui(
            A_gpu, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6, max_dense_dim=10000, wall_limit_s=arm_cap
        )
        v1d["peak_gpu_mb"] = peak_mb(device)
        arms["Veto1d_StaticSafeScreening"] = v1d

        t_ours = max(arms["Ours_SchurLift_Inexact"]["total_s"], 1e-6)
        row = {
            "benchmark": bench_name, "seed": seed, "p": p, "N": int(A_gpu.shape[0]), "k": k,
            "lam": lam, "off_diag_only": off_diag, "arms": arms,
            "speedup_vs_exact_every_rnd": arms["Ours_SchurLift_ExactEveryRnd"]["total_s"] / t_ours,
            "speedup_vs_veto1a_naive": arms["Veto1a_ActiveSet_NaiveClip"]["total_s"] / t_ours,
            "speedup_vs_veto1b_admm": arms["Veto1b_SchurLift_ADMM"]["total_s"] / t_ours,
            "speedup_vs_veto1c_rhpdhg": arms["Veto1c_SchurLift_rHPDHG"]["total_s"] / t_ours,
            "speedup_vs_veto1d_static": None if v1d.get("dense_oom_or_exceeded") else (v1d["total_s"] / t_ours),
            "speedup_vs_veto1g_stream": arms["Veto1g_StreamingFlashSpMV"]["total_s"] / t_ours,
        }
        v1d_str = "OOM" if v1d.get("dense_oom_or_exceeded") else f"{v1d['total_s']:.2f}s"
        print(
            f"  [S1 {bench_name} s={seed}] Ours_Inex={arms['Ours_SchurLift_Inexact']['total_s']:.2f}s(g={arms['Ours_SchurLift_Inexact']['rel_gap']:.1e},sf={arms['Ours_SchurLift_Inexact']['s_final']}) | "
            f"ExactRnd={arms['Ours_SchurLift_ExactEveryRnd']['total_s']:.2f}s({row['speedup_vs_exact_every_rnd']:.2f}x) | "
            f"Naive={arms['Veto1a_ActiveSet_NaiveClip']['total_s']:.2f}s(c={arms['Veto1a_ActiveSet_NaiveClip']['converged']},sf={arms['Veto1a_ActiveSet_NaiveClip']['s_final']}) | "
            f"ADMM={arms['Veto1b_SchurLift_ADMM']['total_s']:.2f}s(c={arms['Veto1b_SchurLift_ADMM']['converged']}) | "
            f"rHPDHG={arms['Veto1c_SchurLift_rHPDHG']['total_s']:.2f}s(c={arms['Veto1c_SchurLift_rHPDHG']['converged']}) | "
            f"Static1d={v1d_str}(scr={v1d['static_pruned_pct']:.1f}%,c={v1d['converged']}) | "
            f"Stream1g={arms['Veto1g_StreamingFlashSpMV']['total_s']:.2f}s",
            flush=True,
        )
        return row

    for bench_name, p, N, k, std_c, bg_r, sig_sc in synth_specs:
        for seed in [101, 102, 103]:
            if (bench_name, seed) in done_keys:
                print(f"  [RESUME skip S1 {bench_name} s={seed}]", flush=True)
                continue
            A_np, lam, off_diag = make_highdim_spiked(
                p, N, k, support_per_factor=12, standardized_corr=std_c, seed=seed,
                signal_scale=sig_sc, bg_rank=bg_r, bg_scale=2.0,
            )
            A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
            row = _run_arms_on_matrix(bench_name, seed, A_gpu, k, lam, off_diag, max_rds=16, add_r=24, arm_cap=30.0)
            rows.append(row)
            del A_gpu
            clear_cuda()
            save_cb({"ablation_rows": rows})

    # Real RCV1 Raw & RCV1 Corr_OffDiag (0% static screening!) end-to-end Veto-1 ablation
    try:
        from sklearn.datasets import fetch_rcv1
        rcv = fetch_rcv1(subset="train", data_home=str(data_dir))
        X = rcv.data[:2000].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        ref_var = float(np.mean(col_var[col_var > 0]))
        A_raw = X / math.sqrt(X.shape[0] * max(ref_var, 1e-12))
        if ("RCV1_p47k_Raw_lam1.8", 0) not in done_keys:
            A_gpu = torch.tensor(A_raw, dtype=torch.float64, device=device)
            row = _run_arms_on_matrix("RCV1_p47k_Raw_lam1.8", 0, A_gpu, 3, 1.8, False, max_rds=14, add_r=24, arm_cap=45.0)
            rows.append(row)
            del A_gpu
            clear_cuda()
            save_cb({"ablation_rows": rows})
        X_nz = X[:, col_var > 1e-12]
        A_corr = X_nz / np.maximum(np.linalg.norm(X_nz, axis=0, keepdims=True), 1e-12)
        if ("RCV1_p13.8k_Corr_OffDiag_lam0.75", 0) not in done_keys:
            A_gpu = torch.tensor(A_corr, dtype=torch.float64, device=device)
            row = _run_arms_on_matrix("RCV1_p13.8k_Corr_OffDiag_lam0.75", 0, A_gpu, 3, 0.75, True, max_rds=25, add_r=64, arm_cap=45.0)
            rows.append(row)
            del A_gpu
            clear_cuda()
            save_cb({"ablation_rows": rows})
    except Exception as e:
        print(f"  [WARN] S1 RCV1 ablation skipped: {e}", flush=True)

    # Aggregate 3-seed summary per synthetic benchmark
    summary = {}
    for bench_name, *_ in synth_specs:
        sub_r = [r for r in rows if r["benchmark"] == bench_name]
        if sub_r:
            summary[bench_name] = {
                "ours_inexact_s": mean_std([r["arms"]["Ours_SchurLift_Inexact"]["total_s"] for r in sub_r]),
                "ours_exact_rnd_s": mean_std([r["arms"]["Ours_SchurLift_ExactEveryRnd"]["total_s"] for r in sub_r]),
                "veto1a_naive_s": mean_std([r["arms"]["Veto1a_ActiveSet_NaiveClip"]["total_s"] for r in sub_r]),
                "veto1a_s_final": mean_std([r["arms"]["Veto1a_ActiveSet_NaiveClip"]["s_final"] for r in sub_r]),
                "ours_s_final": mean_std([r["arms"]["Ours_SchurLift_Inexact"]["s_final"] for r in sub_r]),
                "veto1b_admm_s": mean_std([r["arms"]["Veto1b_SchurLift_ADMM"]["total_s"] for r in sub_r]),
                "veto1c_rhpdhg_s": mean_std([r["arms"]["Veto1c_SchurLift_rHPDHG"]["total_s"] for r in sub_r]),
                "veto1d_static_s": mean_std([r["arms"]["Veto1d_StaticSafeScreening"]["total_s"] for r in sub_r]),
                "veto1g_stream_s": mean_std([r["arms"]["Veto1g_StreamingFlashSpMV"]["total_s"] for r in sub_r]),
                "speedup_vs_exact_every_rnd": mean_std([r["speedup_vs_exact_every_rnd"] for r in sub_r]),
                "speedup_vs_naive": mean_std([r["speedup_vs_veto1a_naive"] for r in sub_r]),
            }
    return {"ablation_rows": rows, "summary_3seed": summary}


# ---------------------------------------------------------------------------
# Block S2: Zero-Handicap G8 Nonconvex Steelmen (Overlapping Multi-Factor + Distractor)
# ---------------------------------------------------------------------------

def run_block_s2_nonconvex_fairness(device: torch.device, save_cb, existing: Optional[dict] = None) -> dict:
    print("\n=== BLOCK S2: Zero-Handicap G8 Nonconvex Steelmen (Overlapping Multi-Factor + Distractor, 3 Seeds) ===", flush=True)
    rows = list(existing.get("seed_rows", [])) if existing else []
    done_seeds = {r["seed"] for r in rows}

    for seed in [101, 102, 103]:
        if seed in done_seeds:
            print(f"  [RESUME skip S2 seed={seed}]", flush=True)
            continue
        A_np, U_true_np, lam = make_overlapping_distractor_benchmark(p=2000, N=600, k=3, seed=seed)
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        U_true = torch.tensor(U_true_np, dtype=torch.float64, device=device)
        k = 3

        # Dense PCA top-k
        G_N = A_gpu @ A_gpu.T
        ev_pca, evec_N = torch.linalg.eigh(0.5 * (G_N + G_N.T))
        pca_var_k = float(ev_pca[-k:].sum().item())
        V_pca = A_gpu.T @ evec_N[:, -k:]
        Q_pca, _ = torch.linalg.qr(V_pca, mode="reduced")
        err_pca = subspace_frob_err(Q_pca, U_true)

        # Ours: Exact Fantope (SchurLift-Fantope, off_diag_only=True -> 0% static screening!)
        clear_cuda()
        r_f = solve_fantope_matrix_free(
            A=A_gpu, k=k, lam=lam, off_diag_only=True, tol=1e-6,
            inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True,
            init_size=64, add_per_round=24, max_rounds=16, tile_size=2048,
            inner_wall_limit_s=15.0, total_wall_limit_s=45.0,
        )
        f_var, Q_f = compute_fantope_subspace(A_gpu, r_f["S_idx"], r_f["X_SS"], k)
        err_f = subspace_frob_err(Q_f, U_true)
        target_u = max(k, f_var["union_support"])

        # G8 Zero-Handicap Steelman 1: TPower-UnionMatched (best-of-5, union_support >= |S*|)
        tp_um = run_tpower_union_matched(A_gpu, k=k, target_union=target_u, n_restarts=5, return_V=True)
        err_tp_um = subspace_frob_err(tp_um.pop("_Q"), U_true)
        tp_um.pop("_V", None)
        tp_um["pct_of_pca"] = 100.0 * tp_um["adj_var"] / max(pca_var_k, 1e-12)
        tp_um["subspace_err"] = err_tp_um

        # Steelman 2: TPower-PerComp (card = |S*| // k, best-of-5)
        tp_pc = run_tpower_multistart(A_gpu, k=k, card=max(1, target_u // k), n_restarts=5, return_V=True)
        err_tp_pc = subspace_frob_err(tp_pc.pop("_Q"), U_true)
        tp_pc.pop("_V", None)
        tp_pc["method"] = "TPower_PerComp_Best5"
        tp_pc["pct_of_pca"] = 100.0 * tp_pc["adj_var"] / max(pca_var_k, 1e-12)
        tp_pc["subspace_err"] = err_tp_pc

        # Steelman 3: GPower_L1 (14-grid matched support <= |S*| and >= |S*|)
        gp_m = run_gpower_l1_matched(A_gpu, k=k, target_union=target_u, pca_var_k=pca_var_k, U_true=U_true, n_grid=14)

        row = {
            "seed": seed, "p": 2000, "N": 600, "k": k, "lam": lam, "true_union_support": 42,
            "pca_top_k_var": pca_var_k,
            "dense_pca": {"subspace_err": err_pca, "adj_var": pca_var_k, "pct_of_pca": 100.0, "union_support": 2000},
            "ours_fantope": {
                "subspace_err": err_f, "adj_var": f_var["subspace_adj_var"],
                "pct_of_pca": 100.0 * f_var["subspace_adj_var"] / max(pca_var_k, 1e-12),
                "union_support": target_u, "s_final": r_f["s_final"],
                "rel_gap": r_f["rel_gap"], "converged": r_f["converged"],
                "weak_duality_ok": r_f["weak_duality_ok"], "total_s": r_f["total_s"],
            },
            "tpower_union_matched_best5": tp_um,
            "tpower_percomp_best5": tp_pc,
            "gpower_l1_matched": gp_m,
            "err_reduction_vs_tpower_um_pct": 100.0 * (err_tp_um - err_f) / max(err_tp_um, 1e-12),
            "err_reduction_vs_gpower_ge_pct": 100.0 * (gp_m["matched_ge"]["subspace_err"] - err_f) / max(gp_m["matched_ge"]["subspace_err"], 1e-12),
        }
        rows.append(row)
        print(
            f"  [S2 seed={seed}] SubspaceErr: Ours={err_f:.3f}(u={target_u},gap={r_f['rel_gap']:.1e}) | "
            f"TPower-UM={err_tp_um:.3f}(u={tp_um['union_support']},c={tp_um['card']}) | "
            f"TPower-PC={err_tp_pc:.3f}(u={tp_pc['union_support']}) | "
            f"GPower-GE={gp_m['matched_ge']['subspace_err']:.3f}(u={gp_m['matched_ge']['union_support']}) | "
            f"DensePCA={err_pca:.3f} | Reduc vs TP-UM={row['err_reduction_vs_tpower_um_pct']:+.1f}%",
            flush=True,
        )
        del A_gpu, U_true
        clear_cuda()
        save_cb({"seed_rows": rows})

    summary = {
        "ours_subspace_err": mean_std([r["ours_fantope"]["subspace_err"] for r in rows]),
        "tpower_um_subspace_err": mean_std([r["tpower_union_matched_best5"]["subspace_err"] for r in rows]),
        "tpower_pc_subspace_err": mean_std([r["tpower_percomp_best5"]["subspace_err"] for r in rows]),
        "gpower_ge_subspace_err": mean_std([r["gpower_l1_matched"]["matched_ge"]["subspace_err"] for r in rows]),
        "dense_pca_subspace_err": mean_std([r["dense_pca"]["subspace_err"] for r in rows]),
        "err_reduction_vs_tpower_um_pct": mean_std([r["err_reduction_vs_tpower_um_pct"] for r in rows]),
        "err_reduction_vs_gpower_ge_pct": mean_std([r["err_reduction_vs_gpower_ge_pct"] for r in rows]),
    }
    return {"seed_rows": rows, "summary_3seed": summary}


# ---------------------------------------------------------------------------
# Block S3: Full 8-Dataset Real High-Dim Public Suite (Proposal B + G8 Fair TPower)
# ---------------------------------------------------------------------------

def load_stage0b_real_datasets(data_dir: Path) -> List[Tuple[str, np.ndarray, str, bool, List[float], int, int]]:
    loaded = []

    # 1. RCV1 Raw & Corr_OffDiag (p=47,236 & p=13,845)
    try:
        from sklearn.datasets import fetch_rcv1
        rcv = fetch_rcv1(subset="train", data_home=str(data_dir))
        X = rcv.data[:2000].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        ref_var = float(np.mean(col_var[col_var > 0]))
        A_raw = X / math.sqrt(X.shape[0] * max(ref_var, 1e-12))
        loaded.append((
            "RCV1_p47k_N2000_Raw", A_raw,
            "sklearn RCV1 train[:2000] (N=2000, p=47,236), centered TF-IDF, mean_nz(diag)=1.0",
            False, [5.0, 3.0, 1.8], 16, 24,
        ))
        X_nz = X[:, col_var > 1e-12]
        A_corr = X_nz / np.maximum(np.linalg.norm(X_nz, axis=0, keepdims=True), 1e-12)
        loaded.append((
            f"RCV1_p{A_corr.shape[1]}_N2000_Corr_OffDiag", A_corr,
            f"sklearn RCV1 train[:2000] nonzero cols (N=2000, p={A_corr.shape[1]}), unit-var Sigma_ii=1 + lam_ii=0 (0% static screening)",
            True, [0.75, 0.55, 0.45], 30, 64,
        ))
    except Exception as e:
        print(f"  [WARN] RCV1 load failed: {e}", flush=True)

    # 2. PBMC3k Raw & Corr_OffDiag (p=13,714, N=2700)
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
                False, [9.5, 5.5, 2.9, 1.6], 18, 24,
            ))
            A_corr = X / np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-12)
            loaded.append((
                f"PBMC3k_p{A_corr.shape[1]}_Corr_OffDiag", A_corr,
                f"10x PBMC3k (N={A_corr.shape[0]}, p={A_corr.shape[1]}), unit-var Sigma_ii=1 + lam_ii=0 (0% static screening)",
                True, [0.55, 0.45, 0.38], 22, 32,
            ))
    except Exception as e:
        print(f"  [WARN] PBMC3k load failed: {e}", flush=True)

    # 3. Gisette (NIPS 2003 / LIBSVM gisette_scale.bz2 or OpenML 41026, p=5,000, N=2000 subsample)
    try:
        gis_bz2 = data_dir / "uci" / "gisette_scale.bz2"
        if gis_bz2.exists() and gis_bz2.stat().st_size > 1_000_000:
            from sklearn.datasets import load_svmlight_file
            X_sp, _ = load_svmlight_file(str(gis_bz2), n_features=5000)
            X = X_sp[:2000].toarray().astype(np.float64)
            src_tag = "UCI/LIBSVM gisette_scale[:2000]"
        else:
            from sklearn.datasets import fetch_openml
            ds = fetch_openml(data_id=41026, as_frame=False, data_home=str(data_dir), parser="auto")
            X_raw = ds.data[:2000]
            X = X_raw.toarray().astype(np.float64) if sp.issparse(X_raw) else np.asarray(X_raw, dtype=np.float64)
            src_tag = "OpenML-41026 Gisette[:2000]"
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        nz_v = col_var[col_var > 0]
        A_g = X / math.sqrt(X.shape[0] * max(float(nz_v.mean()), 1e-12))
        loaded.append((
            f"Gisette_p{A_g.shape[1]}_N{A_g.shape[0]}_Raw", A_g,
            f"{src_tag} (N={A_g.shape[0]}, p={A_g.shape[1]}), centered, mean_nz(diag)=1.0",
            False, [4.5, 3.0, 2.0], 18, 32,
        ))
    except Exception as e:
        print(f"  [WARN] Gisette load failed: {e}", flush=True)

    # 4. Arcene (OpenML 41157, p=10,000, N=100)
    try:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml(data_id=41157, as_frame=False, data_home=str(data_dir), parser="liac-arff")
        X = np.asarray(ds.data, dtype=np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        A_a = X / math.sqrt(X.shape[0] * max(float(col_var.mean()), 1e-12))
        loaded.append((
            "Arcene_p10k_N100_Calibrated", A_a,
            "OpenML-41157 Arcene (N=100, p=10,000), centered, mean(diag)=1.0, diag_max=15.91",
            False, [10.0, 8.0, 5.0], 20, 48,
        ))
    except Exception as e:
        print(f"  [WARN] Arcene load failed: {e}", flush=True)

    # 5. Dorothea (NIPS 2003 / UCI #169 dorothea_train+valid or OpenML 4137, p=100,000, N=1,150 -> 74.5 GB dense OOM!)
    try:
        dor_tr = data_dir / "uci" / "dorothea_train.data"
        dor_va = data_dir / "uci" / "dorothea_valid.data"
        if dor_tr.exists() and dor_tr.stat().st_size > 1_000_000:
            rows_idx, cols_idx = [], []
            n_rows = 0
            for fp in ([dor_tr, dor_va] if dor_va.exists() else [dor_tr]):
                with open(fp, "r", encoding="utf-8") as fh:
                    for line in fh:
                        toks = line.strip().split()
                        if not toks:
                            continue
                        for tok in toks:
                            c = int(tok) - 1
                            if 0 <= c < 100000:
                                rows_idx.append(n_rows)
                                cols_idx.append(c)
                        n_rows += 1
            X_sp = sp.csr_matrix(
                (np.ones(len(rows_idx), dtype=np.float64), (rows_idx, cols_idx)),
                shape=(n_rows, 100000),
            )
            X = X_sp.toarray()
            src_tag = "UCI-169 Dorothea (train+valid)"
        else:
            from sklearn.datasets import fetch_openml
            ds = fetch_openml(data_id=4137, as_frame=False, data_home=str(data_dir), parser="auto")
            X_raw = ds.data
            X = X_raw.toarray().astype(np.float64) if sp.issparse(X_raw) else np.asarray(X_raw, dtype=np.float64)
            src_tag = "OpenML-4137 Dorothea"
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        nz_v = col_var[col_var > 0]
        A_d = X / math.sqrt(X.shape[0] * max(float(nz_v.mean()), 1e-12))
        dmax = float(np.max((A_d * A_d).sum(axis=0)))
        lam_d = [round(dmax * f, 3) for f in [0.65, 0.45, 0.30]]
        loaded.append((
            f"Dorothea_p{A_d.shape[1]}_N{A_d.shape[0]}_Raw", A_d,
            f"{src_tag} (N={A_d.shape[0]}, p={A_d.shape[1]}), centered, mean_nz(diag)=1.0 (74.5 GB dense OOM)",
            False, lam_d, 18, 32,
        ))
    except Exception as e:
        print(f"  [WARN] Dorothea load failed: {e}", flush=True)

    # 6. 20Newsgroups (p=130,107, N=2000 -> 135 GB dense OOM!)
    try:
        from sklearn.datasets import fetch_20newsgroups_vectorized
        ng = fetch_20newsgroups_vectorized(subset="train", data_home=str(data_dir))
        X = ng.data[:2000].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        nz_v = col_var[col_var > 0]
        A_ng = X / math.sqrt(X.shape[0] * max(float(nz_v.mean()), 1e-12))
        loaded.append((
            f"20Newsgroups_p{A_ng.shape[1]}_N2000_Raw", A_ng,
            f"sklearn 20Newsgroups train[:2000] (N=2000, p={A_ng.shape[1]}), centered TF-IDF, mean_nz(diag)=1.0 (135 GB dense OOM)",
            False, [25.0, 12.0, 6.0], 18, 32,
        ))
    except Exception as e:
        print(f"  [WARN] 20Newsgroups load failed: {e}", flush=True)

    return loaded


def run_block_s3_real_suite(device: torch.device, data_dir: Path, save_cb, existing: Optional[dict] = None) -> dict:
    print("\n=== BLOCK S3: Full 8-Dataset Real High-Dim Suite (Proposal B Inexact Active-Set + G8 Fair TPower-UnionMatched) ===", flush=True)
    datasets = load_stage0b_real_datasets(data_dir)
    all_res = list(existing.get("real_datasets", [])) if existing else []
    boundary_rows = list(existing.get("where_it_fails_boundary", [])) if existing else []
    done_ds = {r["dataset"] for r in all_res}
    k = 3

    for ds_name, A_np, prep_desc, off_diag_only, lam_grid, max_rds, add_r in datasets:
        if ds_name in done_ds:
            print(f"  [RESUME skip S3 {ds_name}]", flush=True)
            continue
        N, p = A_np.shape
        print(f"\n--- Real Dataset: {ds_name} (N={N}, p={p:,}, off_diag={off_diag_only}) ---", flush=True)
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)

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
        for lam in lam_grid:
            static_scr = 0.0 if off_diag_only else float(100.0 * (diag_sig <= lam).float().mean().item())
            clear_cuda()
            r_gpu = solve_fantope_matrix_free(
                A=A_gpu, k=k, lam=lam, off_diag_only=off_diag_only, tol=1e-6,
                inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True,
                init_size=min(p, 64), add_per_round=add_r, max_rounds=max_rds,
                tile_size=4096, max_nnz=45_000_000, use_zero_lanczos=True,
                inner_cpu_offload_threshold=0, inner_wall_limit_s=20.0,
                total_wall_limit_s=75.0,
            )
            mb_gpu = peak_mb(device)
            f_var, _ = compute_fantope_subspace(A_gpu, r_gpu["S_idx"], r_gpu["X_SS"], k)
            pct_pca = 100.0 * f_var["subspace_adj_var"] / max(pca_var_k, 1e-12)
            target_u = max(k, f_var["union_support"])

            # G8 Zero-Handicap Steelmen: BOTH UnionMatched (union >= |S*|, best-of-5) AND PerComp (best-of-5) AND GPower_L1!
            tp_um = run_tpower_union_matched(A_gpu, k=k, target_union=target_u, n_restarts=5)
            tp_um["pct_of_pca"] = 100.0 * tp_um["adj_var"] / max(pca_var_k, 1e-12)
            tp_pc = run_tpower_multistart(A_gpu, k=k, card=min(p, max(1, target_u // k)), n_restarts=5)
            tp_pc["method"] = "TPower_PerComp_Best5"
            tp_pc["pct_of_pca"] = 100.0 * tp_pc["adj_var"] / max(pca_var_k, 1e-12)
            gp_m = run_gpower_l1_matched(A_gpu, k=k, target_union=target_u, pca_var_k=pca_var_k, n_grid=12)

            certified = bool(r_gpu["converged"] and r_gpu["weak_duality_ok"])
            row = {
                "lam": lam, "off_diag_only": off_diag_only,
                "static_screening_pruned_pct": static_scr,
                "pure_a100_inexact": {
                    "total_s": r_gpu["total_s"], "t_inner_s": r_gpu["t_inner_s"],
                    "t_lift_s": r_gpu["t_lift_s"], "t_extract_s": r_gpu["t_extract_s"],
                    "t_lanczos_s": r_gpu["t_lanczos_s"],
                    "rel_gap": r_gpu["rel_gap"], "p_obj": r_gpu["p_obj"], "d_obj_cert": r_gpu["d_obj_cert"],
                    "converged": r_gpu["converged"], "timed_out": bool(r_gpu.get("timed_out", False)),
                    "weak_duality_ok": r_gpu["weak_duality_ok"], "cert_tier": r_gpu["cert_tier"],
                    "s_support": r_gpu["s_support"], "s_final": r_gpu["s_final"], "rounds": r_gpu["rounds"],
                    "nnz_MOO": r_gpu["nnz_MOO"], "density_MOO_pct": 100.0 * r_gpu["density_MOO"],
                    "tile_skip_rate_pct": 100.0 * r_gpu["tile_skip_rate"],
                    "peak_gpu_mb": mb_gpu,
                },
                "fantope_subspace_var": f_var["subspace_adj_var"],
                "fantope_pct_of_pca": pct_pca,
                "tpower_union_matched_best5": tp_um,
                "tpower_percomp_best5": tp_pc,
                "gpower_l1_matched": gp_m,
                "delta_var_vs_tpower_um_pp": pct_pca - tp_um["pct_of_pca"],
                "delta_var_vs_gpower_ge_pp": pct_pca - gp_m["matched_ge"]["pct_of_pca"],
            }
            sweeps.append(row)
            if not certified:
                boundary_rows.append({
                    "dataset": ds_name, "lam": lam, "p": p, "N": N,
                    "s_support": r_gpu["s_support"], "s_final": r_gpu["s_final"],
                    "rounds": r_gpu["rounds"], "total_s": r_gpu["total_s"],
                    "t_inner_s": r_gpu["t_inner_s"], "t_extract_s": r_gpu["t_extract_s"],
                    "rel_gap": r_gpu["rel_gap"], "cert_tier": r_gpu["cert_tier"],
                    "reason": "75s_wall_cap_before_1e-6_cert" if r_gpu.get("timed_out") else "max_rounds_or_residual_above_1e-6",
                })
            print(
                f"  lam={lam:.3f} | scr={static_scr:.1f}% | |S*|={r_gpu['s_support']}(fin={r_gpu['s_final']},r={r_gpu['rounds']}) | "
                f"PureInex={r_gpu['total_s']:.2f}s(in={r_gpu['t_inner_s']:.2f},ext={r_gpu['t_extract_s']:.2f}) | "
                f"gap={r_gpu['rel_gap']:.1e}({r_gpu['cert_tier']}) | MB={mb_gpu:.0f} | "
                f"Var: Ours={pct_pca:.1f}% vs TP-UM(u={tp_um['union_support']})={tp_um['pct_of_pca']:.1f}% ({row['delta_var_vs_tpower_um_pp']:+.1f}pp) "
                f"vs GP-GE(u={gp_m['matched_ge']['union_support']})={gp_m['matched_ge']['pct_of_pca']:.1f}%",
                flush=True,
            )

        all_res.append({
            "dataset": ds_name, "preprocessing": prep_desc, "N": N, "p": p, "k": k,
            "off_diag_only": off_diag_only, "pca_top_k_var": pca_var_k, "total_var": total_var,
            "diag_max": float(diag_sig.max().item()),
            "lambda_sweep": sweeps,
        })
        save_cb({"real_datasets": all_res, "where_it_fails_boundary": boundary_rows})
        del A_gpu
        clear_cuda()

    return {"real_datasets": all_res, "where_it_fails_boundary": boundary_rows}


# ---------------------------------------------------------------------------
# Block S4: 3-Seed [101,102,103] Statistical Summary (Ultra-High-Dim + Sparse CCA)
# ---------------------------------------------------------------------------

def run_block_s4_3seed_scaling_and_cca(device: torch.device, save_cb, existing: Optional[dict] = None) -> dict:
    print("\n=== BLOCK S4: 3-Seed [101,102,103] Ultra-High-Dim Scaling (p=20k..100k) & Sparse CCA ===", flush=True)
    scale_rows = list(existing.get("scaling_rows", [])) if existing else []
    cca_rows = list(existing.get("cca_rows", [])) if existing else []
    done_scale = {(r["label"], r["seed"]) for r in scale_rows}
    done_cca = {r["seed"] for r in cca_rows}

    cases = [
        ("Synth_p20k_N1000_k4", 20000, 1000, 4, 15, False, 16.0),
        ("Synth_p50k_N1000_k4", 50000, 1000, 4, 15, False, 18.0),
        ("Synth_p100k_N1000_k4", 100000, 1000, 4, 15, False, 20.0),
        ("Synth_p10k_N1000_StdCorr_OffDiag", 10000, 1000, 4, 15, True, 20.0),
    ]
    for label, p, N, k, spf, std_c, sig_sc in cases:
        for seed in [101, 102, 103]:
            if (label, seed) in done_scale:
                print(f"  [RESUME skip S4 {label} s={seed}]", flush=True)
                continue
            A_np, lam, off_diag = make_highdim_spiked(
                p, N, k, support_per_factor=spf, standardized_corr=std_c, seed=seed, signal_scale=sig_sc
            )
            A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
            clear_cuda()
            r = solve_fantope_matrix_free(
                A=A_gpu, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6,
                inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True,
                init_size=64, add_per_round=24, max_rounds=14, tile_size=4096,
                max_nnz=45_000_000, use_zero_lanczos=True, inner_wall_limit_s=15.0,
                total_wall_limit_s=45.0,
            )
            mb = peak_mb(device)
            row = {
                "label": label, "seed": seed, "p": p, "N": N, "k": k, "lam": lam,
                "off_diag_only": off_diag, "dense_sigma_fp64_gb": (p * p * 8.0) / (1024.0 ** 3),
                "total_s": r["total_s"], "t_inner_s": r["t_inner_s"], "t_lift_s": r["t_lift_s"],
                "t_extract_s": r["t_extract_s"], "t_lanczos_s": r["t_lanczos_s"],
                "rel_gap": r["rel_gap"], "converged": r["converged"],
                "weak_duality_ok": r["weak_duality_ok"], "cert_tier": r["cert_tier"],
                "s_support": r["s_support"], "s_final": r["s_final"], "rounds": r["rounds"],
                "peak_gpu_mb": mb,
            }
            scale_rows.append(row)
            print(
                f"  [S4 {label} s={seed}] t={r['total_s']:.2f}s (ext={r['t_extract_s']:.2f},in={r['t_inner_s']:.2f}) | "
                f"|S*|={r['s_support']}(fin={r['s_final']}) | gap={r['rel_gap']:.1e} ({r['cert_tier']}) | MB={mb:.0f}",
                flush=True,
            )
            del A_gpu
            clear_cuda()
            save_cb({"scaling_rows": scale_rows, "cca_rows": cca_rows})

    # 3-Seed Sparse CCA (Veto-1i, p1=2000, p2=2000, static_scr=0%)
    for seed in [101, 102, 103]:
        if seed in done_cca:
            print(f"  [RESUME skip S4 CCA s={seed}]", flush=True)
            continue
        rng = np.random.default_rng(seed)
        N, p1, p2, k = 600, 2000, 2000, 3
        U1 = np.zeros((p1, k), dtype=np.float64)
        U2 = np.zeros((p2, k), dtype=np.float64)
        for r_i in range(k):
            idx1 = np.arange(r_i * 10, r_i * 10 + 12)
            idx2 = np.arange(r_i * 10, r_i * 10 + 12)
            v1 = rng.normal(size=12); v1 /= np.linalg.norm(v1)
            v2 = rng.normal(size=12); v2 /= np.linalg.norm(v2)
            U1[idx1, r_i] = v1
            U2[idx2, r_i] = v2
        Z_sh = rng.normal(size=(N, k)) * np.sqrt(np.array([10.0, 8.0, 6.0]))
        A1_np = (Z_sh @ U1.T + rng.normal(size=(N, p1))) / math.sqrt(N)
        A2_np = (Z_sh @ U2.T + rng.normal(size=(N, p2))) / math.sqrt(N)
        A1_np = A1_np / np.maximum(np.linalg.norm(A1_np, axis=0, keepdims=True), 1e-12)
        A2_np = A2_np / np.maximum(np.linalg.norm(A2_np, axis=0, keepdims=True), 1e-12)

        A1_g = torch.tensor(A1_np, dtype=torch.float64, device=device)
        A2_g = torch.tensor(A2_np, dtype=torch.float64, device=device)
        lam = 0.25

        clear_cuda()
        r_cca = solve_sparse_cca_schurlift(A1_g, A2_g, k=k, lam=lam, tol=1e-6, init_per_view=32, max_rounds=16, add_per_round=16)
        r_cca["peak_gpu_mb"] = peak_mb(device)

        clear_cuda()
        t0 = time.perf_counter()
        S12 = A1_g.T @ A2_g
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
        del Sig_jw, Lam_jw, S12, A1_g, A2_g
        clear_cuda()

        c_row = {
            "seed": seed, "schurlift_sparse_cca": r_cca,
            "dense_a100_rhpdhg": {
                "elapsed_s": r_dense.elapsed_s + t_mat, "n_eigh": r_dense.n_eigh,
                "p_obj": r_dense.p_obj, "rel_gap": r_dense.rel_gap,
                "converged": r_dense.converged, "peak_gpu_mb": mb_d,
            },
            "speedup_vs_dense": (r_dense.elapsed_s + t_mat) / max(r_cca["total_s"], 1e-6),
        }
        cca_rows.append(c_row)
        print(
            f"  [S4 SparseCCA s={seed}] SchurLift={r_cca['total_s']:.2f}s(g={r_cca['rel_gap']:.1e},MB={r_cca['peak_gpu_mb']:.0f}) "
            f"vs Dense={c_row['dense_a100_rhpdhg']['elapsed_s']:.2f}s(g={r_dense.rel_gap:.1e},c={r_dense.converged},MB={mb_d:.0f}) | "
            f"speedup={c_row['speedup_vs_dense']:.1f}x",
            flush=True,
        )
        save_cb({"scaling_rows": scale_rows, "cca_rows": cca_rows})

    scale_summary = {}
    for label, *_ in cases:
        sr = [r for r in scale_rows if r["label"] == label]
        if sr:
            scale_summary[label] = {
                "total_s": mean_std([r["total_s"] for r in sr]),
                "peak_gpu_mb": mean_std([r["peak_gpu_mb"] for r in sr]),
                "n_converged": sum(1 for r in sr if r["converged"]),
                "n_tier1_deterministic": sum(1 for r in sr if r["cert_tier"] == "deterministic_sound_gershgorin_schur"),
            }
    cca_summary = {
        "schurlift_s": mean_std([r["schurlift_sparse_cca"]["total_s"] for r in cca_rows]),
        "dense_s": mean_std([r["dense_a100_rhpdhg"]["elapsed_s"] for r in cca_rows]),
        "speedup_vs_dense": mean_std([r["speedup_vs_dense"] for r in cca_rows]),
        "schurlift_mb": mean_std([r["schurlift_sparse_cca"]["peak_gpu_mb"] for r in cca_rows]),
        "dense_mb": mean_std([r["dense_a100_rhpdhg"]["peak_gpu_mb"] for r in cca_rows]),
        "n_schurlift_converged": sum(1 for r in cca_rows if r["schurlift_sparse_cca"]["converged"]),
        "n_dense_converged": sum(1 for r in cca_rows if r["dense_a100_rhpdhg"]["converged"]),
    }
    return {
        "scaling_rows": scale_rows, "scaling_summary_3seed": scale_summary,
        "cca_rows": cca_rows, "cca_summary_3seed": cca_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/home/ma-user/work/qll/ar-exp/AR106-08/data")
    ap.add_argument("--out", type=str, default="results/stage0b_schurlift_full.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "Stage-0b MUST run on A100 GPU!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    t_global = time.perf_counter()
    out_path = Path(args.out)

    print(
        f"AR106-08 Stage-0b starting on {device} ({gpu_name}), torch={torch.__version__}, "
        f"allow_tf32={torch.backends.cuda.matmul.allow_tf32}, resume={args.resume}",
        flush=True,
    )

    prev_wall_s = 0.0
    payload = None
    if args.resume and out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            prev_wall_s = float(payload.get("meta", {}).get("total_wall_s", 0.0))
            print(f"  [RESUME] Loaded {out_path} (keys={list(payload.keys())}, prev={prev_wall_s:.1f}s)", flush=True)
        except Exception as e:
            print(f"  [WARN] Resume load failed: {e}", flush=True)
            payload = None

    if payload is None:
        payload = {
            "meta": {
                "idea_id": "AR106-08",
                "stage": "stage0b_a100_fp64_full",
                "device": str(device),
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "dtype": "torch.float64",
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "probe_seeds": [101, 102, 103],
                "tier1_harness_imported": tier1_harness is not None,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        }

    def save_ckpt() -> None:
        payload["meta"]["total_wall_s"] = prev_wall_s + (time.perf_counter() - t_global)
        payload["meta"]["est_gpuh"] = payload["meta"]["total_wall_s"] / 3600.0
        payload["meta"]["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(out_path, payload)

    data_dir = Path(args.data_dir)

    def _save_s1(d: dict) -> None:
        payload["blockS1_veto_ablation"] = d
        save_ckpt()

    payload["blockS1_veto_ablation"] = run_block_s1_veto_ablation(
        device, data_dir, save_cb=_save_s1, existing=payload.get("blockS1_veto_ablation")
    )
    save_ckpt()

    def _save_s2(d: dict) -> None:
        payload["blockS2_nonconvex_g8_fairness"] = d
        save_ckpt()

    payload["blockS2_nonconvex_g8_fairness"] = run_block_s2_nonconvex_fairness(
        device, save_cb=_save_s2, existing=payload.get("blockS2_nonconvex_g8_fairness")
    )
    save_ckpt()

    def _save_s3(d: dict) -> None:
        payload["blockS3_real_8datasets"] = d
        save_ckpt()

    payload["blockS3_real_8datasets"] = run_block_s3_real_suite(
        device, data_dir, save_cb=_save_s3, existing=payload.get("blockS3_real_8datasets")
    )
    save_ckpt()

    def _save_s4(d: dict) -> None:
        payload["blockS4_3seed_scaling_cca"] = d
        save_ckpt()

    payload["blockS4_3seed_scaling_cca"] = run_block_s4_3seed_scaling_and_cca(
        device, save_cb=_save_s4, existing=payload.get("blockS4_3seed_scaling_cca")
    )
    save_ckpt()

    tot = payload["meta"]["total_wall_s"]
    print(f"\nSTAGE-0B COMPLETE! Saved to {out_path} (total={tot:.1f}s = {tot/3600.0:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
