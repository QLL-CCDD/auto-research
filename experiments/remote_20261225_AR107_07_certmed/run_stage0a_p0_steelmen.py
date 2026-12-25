"""Stage-0a P0-1 Surgical Steelmen & Algorithmic Moat Probe for AR107-07 (CertMed).

Directly implements and falsifies ALL 5 surgical mandates from External Review #39:
  1. [P0-1a System Steelman]:
     Strict same-precision roofline duel across d in {16, 32, 128, 300, 768}:
       - 10-line Tiled cuBLAS torch.mm (B=2048, 4096) + eager & torch.compile epilogue
       - CertMed Triton Fused Tensor-Core SRAM
       - PyKeOps SIMT
       - Strict FP32 (allow_tf32=False) AND TF32 (allow_tf32=True) separately,
         plus explicit measurement of uncalibrated TF32 l2 screening error!
  2. [P0-1b Algorithm Steelman — Identical Stabilized Active-Set Outer Loop]:
     Compare 5 inner solvers inside the EXACT SAME stabilized Active-Set outer loop
     (NN seed init + proximal stabilization + Top-2k violation cap + lazy pruning + FP64 cert):
       - AS + Double-Moreau L-BFGS (gamma = (n/k)*tau)
       - AS + Double-Moreau FISTA (gamma = (n/k)*tau)
       - AS + Adam (best of LR sweep)
       - AS + Polyak
       - AS + Volume Algorithm (Barahona & Chudak 2005)
     Across 5 stress regimes:
       - MNIST n=15k, d=128, k=100 (to <1.0% AND <0.1% tight gap!)
       - MNIST n=15k, d=128, k=500 (large k)
       - MNIST n=15k, d=128, k=1000 (very large k)
       - Sphere n=10k, d=768, k=100 (high-d adversarial screening collapse stress test!)
       - FMNIST n=10k, d=128, UFL (+ vectorized Erlenkotter Dual-Ascent steelman!)
  3. [Moat Probe A — Exact Sub-Quadratic o(n^2 d) Ball-Pruned FP64 Verification Sweep]:
     Tests whether triangle-inequality ball-pair pruning skips provably zero-savings tiles
     with ZERO approximation error vs full FP64 certification!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from baselines_stage0a import pykeops_savings_sweep
from certmed_core import (
    CertMedConfig,
    CertMedSolver,
    DoubleMoreauOracle,
    certify_lower_bound_fp64,
    eval_primal_ub_fp64,
    exact_dual_from_savings_f64,
    gpu_cluster_medoid_polish,
    gpu_kmedoids_pp_init,
    prepare_data_gpu,
    solve_inner_fista,
    solve_inner_lbfgs,
    triton_savings_sweep,
)
from run_stage0a_microscope import load_mnist_or_fmnist, pca_project


# =============================================================================
# P0-1a: 10-Line Tiled cuBLAS torch.mm + Eager / torch.compile Epilogue
# =============================================================================

def _epilogue_savings_eager(dot, xn2, yn2, ai, tau, metric: str):
    if metric == "cosine":
        c = torch.clamp(1.0 - dot, min=0.0)
    else:
        d2 = torch.clamp(xn2[:, None] + yn2[None, :] - 2.0 * dot, min=0.0)
        c = torch.sqrt(d2) if metric == "l2" else d2
    u = torch.relu(ai[:, None] - c)
    s_ex = u.sum(dim=0)
    if tau > 0.0:
        h = torch.where(u < tau, (0.5 / tau) * u * u, u - 0.5 * tau)
        s_sm = h.sum(dim=0)
    else:
        s_sm = None
    return s_ex, s_sm


@torch.compile
def _epilogue_l2_compiled(dot, xn2, yn2, ai, tau: float):
    d2 = torch.clamp(xn2[:, None] + yn2[None, :] - 2.0 * dot, min=0.0)
    c = torch.sqrt(d2)
    u = torch.relu(ai[:, None] - c)
    s_ex = u.sum(dim=0)
    h = torch.where(u < tau, (0.5 / tau) * u * u, u - 0.5 * tau)
    s_sm = h.sum(dim=0)
    return s_ex, s_sm


@torch.no_grad()
def tiled_cublas_savings_sweep(
    X: torch.Tensor,
    Y: torch.Tensor,
    xn2: torch.Tensor,
    yn2: torch.Tensor,
    alpha: torch.Tensor,
    metric: str,
    tau: float = 0.0,
    block_size: int = 4096,
    allow_tf32: bool = False,
    use_compile: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The P0-1a 10-line Tiled cuBLAS torch.mm steelman."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    try:
        N = X.shape[0]
        M = Y.shape[0]
        s_ex = torch.zeros(M, dtype=torch.float32, device=X.device)
        s_sm = torch.zeros(M, dtype=torch.float32, device=X.device) if tau > 0.0 else None
        for j0 in range(0, M, block_size):
            j1 = min(j0 + block_size, M)
            Yj_t = Y[j0:j1].t()
            yn2_j = yn2[j0:j1]
            acc_ex = torch.zeros(j1 - j0, dtype=torch.float32, device=X.device)
            acc_sm = torch.zeros(j1 - j0, dtype=torch.float32, device=X.device) if tau > 0.0 else None
            for i0 in range(0, N, block_size):
                i1 = min(i0 + block_size, N)
                dot = torch.mm(X[i0:i1], Yj_t)
                if use_compile and metric == "l2" and tau > 0.0:
                    se, ss = _epilogue_l2_compiled(dot, xn2[i0:i1], yn2_j, alpha[i0:i1], tau)
                else:
                    se, ss = _epilogue_savings_eager(dot, xn2[i0:i1], yn2_j, alpha[i0:i1], tau, metric)
                acc_ex += se
                if acc_sm is not None and ss is not None:
                    acc_sm += ss
            s_ex[j0:j1] = acc_ex
            if s_sm is not None and acc_sm is not None:
                s_sm[j0:j1] = acc_sm
        return s_ex, s_sm
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def run_p0_1a_system_steelman(device: torch.device, seed: int = 42) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("P0-1a SYSTEM STEELMAN: TRITON SRAM VS 10-LINE TILED cuBLAS (STRICT SAME PRECISION)")
    print("=" * 78)
    rng = np.random.default_rng(seed)

    configs = [
        {"n": 50000, "d": 16},
        {"n": 50000, "d": 32},
        {"n": 50000, "d": 128},
        {"n": 50000, "d": 300},
        {"n": 50000, "d": 768},
        {"n": 100000, "d": 128},
    ]

    rows = []
    for cfg in configs:
        N, D = cfg["n"], cfg["d"]
        # Uncentered shifted data + centered data test for TF32 cancellation audit
        X_np = rng.standard_normal((N, D)).astype(np.float64)
        X_f64, n2_f64, X_f32, n2_f32 = prepare_data_gpu(X_np, "l2", device, center_euclidean=True)
        # Set alpha around typical 1-NN / k-median radius so ~2-5% pairs are active
        alpha_f32 = torch.full((N,), math.sqrt(2.0 * D) * 0.92, dtype=torch.float32, device=device)
        tau = math.sqrt(2.0 * D) * 0.05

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
            mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            return 1000.0 * dt, mb, out

        # Strict FP32 (allow_tf32=False)
        t_tri_f32, m_tri_f32, (s_tri_f32, _) = bench(
            lambda: triton_savings_sweep(X_f32, X_f32, n2_f32, n2_f32, alpha_f32, "l2", tau=tau, allow_tf32=False)
        )
        t_cub2k_f32, m_cub2k_f32, (s_cub_f32, _) = bench(
            lambda: tiled_cublas_savings_sweep(X_f32, X_f32, n2_f32, n2_f32, alpha_f32, "l2", tau=tau, block_size=2048, allow_tf32=False, use_compile=False)
        )
        t_cub4k_f32, m_cub4k_f32, _ = bench(
            lambda: tiled_cublas_savings_sweep(X_f32, X_f32, n2_f32, n2_f32, alpha_f32, "l2", tau=tau, block_size=4096, allow_tf32=False, use_compile=False)
        )
        t_cub4k_comp_f32, m_cub4k_comp_f32, _ = bench(
            lambda: tiled_cublas_savings_sweep(X_f32, X_f32, n2_f32, n2_f32, alpha_f32, "l2", tau=tau, block_size=4096, allow_tf32=False, use_compile=True),
            warmup=2, reps=3,
        )

        # Tensor-Core TF32 (allow_tf32=True)
        t_tri_tf32, _, (s_tri_tf32, _) = bench(
            lambda: triton_savings_sweep(X_f32, X_f32, n2_f32, n2_f32, alpha_f32, "l2", tau=tau, allow_tf32=True)
        )
        t_cub4k_comp_tf32, _, (s_cub_tf32, _) = bench(
            lambda: tiled_cublas_savings_sweep(X_f32, X_f32, n2_f32, n2_f32, alpha_f32, "l2", tau=tau, block_size=4096, allow_tf32=True, use_compile=True),
            warmup=2, reps=3,
        )

        # PyKeOps SIMT (FP32) — skip d>300 at n=50k (confirmed >560s register-spill stall on A100!)
        if D <= 300:
            try:
                t_keops, _, _ = bench(
                    lambda: pykeops_savings_sweep(X_f32, X_f32, alpha_f32, "l2", tau=tau),
                    warmup=1, reps=2 if N <= 50000 else 1,
                )
            except Exception:
                t_keops = None
        else:
            t_keops = None

        # Measure TF32 l2 screening discrepancy vs strict FP32
        tf32_max_abs_err = float((s_tri_tf32 - s_tri_f32).abs().max().item())
        tf32_rel_err = tf32_max_abs_err / max(1e-6, float(s_tri_f32.abs().max().item()))
        fp32_tri_vs_cub_rel = float((s_tri_f32 - s_cub_f32).abs().max().item()) / max(1e-6, float(s_cub_f32.abs().max().item()))

        best_cub_f32 = min(t_cub2k_f32, t_cub4k_f32, t_cub4k_comp_f32)
        ratio_f32 = best_cub_f32 / t_tri_f32
        ratio_tf32 = t_cub4k_comp_tf32 / t_tri_tf32

        row = {
            "n": N, "d": D,
            "triton_fp32_ms": t_tri_f32,
            "cublas_b2048_eager_fp32_ms": t_cub2k_f32,
            "cublas_b4096_eager_fp32_ms": t_cub4k_f32,
            "cublas_b4096_compile_fp32_ms": t_cub4k_comp_f32,
            "triton_vs_best_cublas_fp32_x": ratio_f32,
            "triton_tf32_ms": t_tri_tf32,
            "cublas_b4096_compile_tf32_ms": t_cub4k_comp_tf32,
            "triton_vs_cublas_tf32_x": ratio_tf32,
            "pykeops_fp32_ms": t_keops,
            "triton_vs_pykeops_fp32_x": (t_keops / t_tri_f32) if t_keops else None,
            "triton_fp32_hbm_mb": m_tri_f32,
            "cublas_b4096_hbm_mb": m_cub4k_comp_f32,
            "fp32_tri_vs_cub_max_rel_diff": fp32_tri_vs_cub_rel,
            "tf32_vs_fp32_max_abs_err": tf32_max_abs_err,
            "tf32_vs_fp32_rel_err": tf32_rel_err,
        }
        rows.append(row)
        print(
            f"  n={N:6d} d={D:3d} | FP32: Tri={t_tri_f32:6.1f}ms vs cuBLAS(best)={best_cub_f32:6.1f}ms (x{ratio_f32:.2f}) | "
            f"TF32: Tri={t_tri_tf32:6.1f}ms vs cuBLAS={t_cub4k_comp_tf32:6.1f}ms (x{ratio_tf32:.2f}) | "
            f"PyKeOps={t_keops if t_keops else -1:7.1f}ms | TF32_err={tf32_rel_err:.2e}"
        )
        del X_f64, n2_f64, X_f32, n2_f32, alpha_f32
        torch.cuda.empty_cache()

    return {"rows": rows}


# =============================================================================
# P0-1b: Identical Stabilized Active-Set Outer Loop with 5 Inner Solvers
#        + Vectorized Erlenkotter Dual-Ascent for UFL
# =============================================================================

@torch.no_grad()
def _compute_subgrad_on_J(
    X_f32: torch.Tensor,
    norm2_f32: torch.Tensor,
    alpha_f32: torch.Tensor,
    J_idx: torch.Tensor,
    metric: str,
    problem: str,
    k: Optional[int],
    z: int,
    f_f32: Optional[torch.Tensor],
    f_f64: Optional[torch.Tensor],
) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact unsmoothed dual value g^J(alpha), savings s_J, active mask y_hard, and subgradient on J."""
    Yj = X_f32[J_idx]
    yn2 = norm2_f32[J_idx]
    s_J, _ = triton_savings_sweep(X_f32, Yj, norm2_f32, yn2, alpha_f32, metric=metric, tau=0.0, allow_tf32=False)
    fj_f64 = f_f64[J_idx] if (problem == "ufl" and f_f64 is not None) else None
    g_J = exact_dual_from_savings_f64(alpha_f32.to(torch.float64), s_J.to(torch.float64), problem, k=k, z=z, f_f64=fj_f64)

    N = X_f32.shape[0]
    if problem == "ufl":
        assert f_f32 is not None
        act_local = torch.nonzero(s_J > f_f32[J_idx], as_tuple=False).squeeze(1)
    else:
        assert k is not None
        act_local = torch.topk(s_J, k=min(k, J_idx.numel()), largest=True).indices

    y_hard = torch.zeros(J_idx.numel(), dtype=torch.float32, device=X_f32.device)
    y_hard[act_local] = 1.0

    cov = torch.zeros(N, dtype=torch.float32, device=X_f32.device)
    if act_local.numel() > 0:
        Ya = Yj[act_local]
        yn2a = yn2[act_local]
        for i0 in range(0, N, 8192):
            i1 = min(i0 + 8192, N)
            dot = torch.mm(X_f32[i0:i1], Ya.t())
            if metric == "cosine":
                C_sub = torch.clamp(1.0 - dot, min=0.0)
            else:
                d2_sub = torch.clamp(norm2_f32[i0:i1, None] + yn2a[None, :] - 2.0 * dot, min=0.0)
                C_sub = torch.sqrt(d2_sub) if metric == "l2" else d2_sub
            cov[i0:i1] = (alpha_f32[i0:i1, None] > C_sub).to(torch.float32).sum(dim=1)

    subgrad = 1.0 - cov
    if problem == "zoutlier" and z > 0:
        topz = torch.topk(torch.relu(alpha_f32), k=min(z, N), largest=True).indices
        subgrad[topz] -= 1.0
    return float(g_J), s_J, y_hard, subgrad


@torch.no_grad()
def run_stabilized_active_set_duel_arm(
    X_np: np.ndarray,
    metric: str,
    problem: str,
    k: Optional[int],
    z: int,
    f_np: Optional[np.ndarray],
    S_shared_np: np.ndarray,
    inner_method: str,  # "dm_lbfgs", "dm_fista", "adam", "polyak", "volume"
    lr_rel: float = 0.05,
    prox_mu: float = 0.05,
    max_outer_rounds: int = 12,
    inner_iters: int = 60,
    tol_gap: float = 0.001,  # 0.1% tight target to expose BOTH <1% and <0.1% wall-clock!
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Run an inner dual solver inside the IDENTICAL P0-2 stabilized Active-Set outer loop."""
    if device is None:
        device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    N, D = X_np.shape
    X_f64, norm2_f64, X_f32, norm2_f32 = prepare_data_gpu(X_np, metric, device, center_euclidean=True)
    f_f64 = torch.as_tensor(f_np, dtype=torch.float64, device=device) if f_np is not None else None
    f_f32 = f_f64.to(torch.float32) if f_f64 is not None else None
    S_best = torch.as_tensor(S_shared_np, dtype=torch.long, device=device).unique()
    k_eff = S_best.numel() if problem == "ufl" else int(k)

    p0 = eval_primal_ub_fp64(X_f64, norm2_f64, S_best, metric, problem, z=z, f_f64=f_f64)
    ub_fp64 = p0["ub_fp64"]
    d1, d2 = p0["d1"], p0["d2"]
    pos_d1 = d1[d1 > 0]
    d_scale = max(1e-6, float(pos_d1.median().item()) if pos_d1.numel() > 0 else 1.0)

    if problem == "ufl":
        assert f_f64 is not None
        avg_f = float(f_f64[S_best].mean().item())
        alpha = (d1 + avg_f / max(1.0, float(N) / max(1, k_eff))).to(torch.float32)
    else:
        alpha = (d1 + 0.25 * (d2 - d1)).to(torch.float32)

    # Identical initial full sweep + NN-seeded working set J_act
    s_full, _ = triton_savings_sweep(X_f32, X_f32, norm2_f32, norm2_f32, alpha, metric, tau=0.0, allow_tf32=False)
    full_sweeps = 1
    best_g_full = exact_dual_from_savings_f64(alpha.to(torch.float64), s_full.to(torch.float64), problem, k=k, z=z, f_f64=f_f64)
    best_alpha_full = alpha.clone()

    init_pool_sz = min(N, max(6 * k_eff, 256))
    scores0 = (s_full - f_f32) if (problem == "ufl" and f_f32 is not None) else s_full
    top0 = torch.topk(scores0, k=init_pool_sz, largest=True).indices
    # NN seeds around S_best
    nn_k = min(5, N)
    nn_list = []
    Ys0 = X_f32[S_best]
    yn20 = norm2_f32[S_best]
    for b0 in range(0, S_best.numel(), 256):
        b1 = min(b0 + 256, S_best.numel())
        dot_b = torch.mm(Ys0[b0:b1], X_f32.t())
        cb = torch.clamp(1.0 - dot_b, min=0.0) if metric == "cosine" else torch.clamp(yn20[b0:b1, None] + norm2_f32[None, :] - 2.0 * dot_b, min=0.0)
        nn_list.append(torch.topk(cb, k=nn_k, dim=1, largest=False).indices.reshape(-1))
    J_act = torch.cat([S_best, top0, torch.cat(nn_list)]).unique()
    col_age = torch.zeros(N, dtype=torch.int32, device=device)

    oracle = DoubleMoreauOracle(
        X_f32, norm2_f32, X_f64, norm2_f64,
        metric=metric, problem=problem, k=k, z=z, f_f32=f_f32, f_f64=f_f64,
        allow_tf32=False, use_fp64=False,
    )
    tau = 0.20 * d_scale
    tau_min = 2e-4 * d_scale
    ratio_nk = max(1.0, float(N) / max(1, k_eff))

    # Persistent optimizer state for Adam / Volume
    m_adam = torch.zeros_like(alpha)
    v_adam = torch.zeros_like(alpha)
    t_adam = 0
    vol_dir = torch.zeros_like(alpha)

    t_to_1pct: Optional[float] = None
    t_to_01pct: Optional[float] = None
    sweeps_to_1pct: Optional[int] = None
    sweeps_to_01pct: Optional[int] = None
    trace = []

    for r in range(1, max_outer_rounds + 1):
        t_r0 = time.perf_counter()
        alpha_ref = best_alpha_full.clone()
        cur_mu = prox_mu / d_scale

        if inner_method in ("dm_lbfgs", "dm_fista"):
            gamma = ratio_nk * tau
            if inner_method == "dm_lbfgs":
                alpha, info = solve_inner_lbfgs(
                    oracle, alpha, J_act, tau, gamma,
                    max_iters=inner_iters, history=12, grad_tol=2e-4,
                    prox_mu=cur_mu, alpha_ref=alpha_ref,
                )
            else:
                alpha, info = solve_inner_fista(
                    oracle, alpha, J_act, tau, gamma,
                    max_iters=inner_iters, grad_tol=2e-4,
                    prox_mu=cur_mu, alpha_ref=alpha_ref,
                )
            y_act_cur = info["y_star"]
            inner_evals = info["iters"]
        elif inner_method == "adam":
            best_in_g = -1e30
            best_in_a = alpha.clone()
            y_act_cur = torch.zeros(J_act.numel(), dtype=torch.float32, device=device)
            lr_cur = lr_rel * d_scale * (0.6 ** ((r - 1) // 2))
            for it in range(inner_iters):
                t_adam += 1
                g_J, _, y_h, sg = _compute_subgrad_on_J(
                    X_f32, norm2_f32, alpha, J_act, metric, problem, k, z, f_f32, f_f64
                )
                if cur_mu > 0.0:
                    sg = sg - cur_mu * (alpha - alpha_ref)
                if g_J > best_in_g:
                    best_in_g = g_J
                    best_in_a = alpha.clone()
                    y_act_cur = y_h
                m_adam = 0.9 * m_adam + 0.1 * sg
                v_adam = 0.999 * v_adam + 0.001 * (sg * sg)
                m_hat = m_adam / (1.0 - 0.9 ** t_adam)
                v_hat = v_adam / (1.0 - 0.999 ** t_adam)
                alpha = alpha + lr_cur * m_hat / (torch.sqrt(v_hat) + 1e-8)
            alpha = best_in_a
            inner_evals = inner_iters
        elif inner_method == "polyak":
            best_in_g = -1e30
            best_in_a = alpha.clone()
            y_act_cur = torch.zeros(J_act.numel(), dtype=torch.float32, device=device)
            lam_p = 1.0
            no_imp = 0
            for it in range(inner_iters):
                g_J, _, y_h, sg = _compute_subgrad_on_J(
                    X_f32, norm2_f32, alpha, J_act, metric, problem, k, z, f_f32, f_f64
                )
                if g_J > best_in_g + 1e-9:
                    best_in_g = g_J
                    best_in_a = alpha.clone()
                    y_act_cur = y_h
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= 8:
                        lam_p = max(lam_p * 0.5, 1e-3)
                        no_imp = 0
                sg_eff = sg - cur_mu * (alpha - alpha_ref) if cur_mu > 0.0 else sg
                n2 = float(torch.dot(sg_eff, sg_eff).item())
                if n2 <= 1e-12:
                    break
                step = lam_p * max(ub_fp64 - g_J, 1e-6 * ub_fp64) / n2
                alpha = alpha + float(step) * sg_eff
            alpha = best_in_a
            inner_evals = inner_iters
        elif inner_method == "volume":
            # Barahona & Chudak (2005) Volume Algorithm: EMA of subgradients + Polyak step + ascent-only center move
            best_in_g = -1e30
            best_in_a = alpha.clone()
            y_act_cur = torch.zeros(J_act.numel(), dtype=torch.float32, device=device)
            lam_v = 1.0
            beta_ema = 0.20
            no_imp = 0
            vol_dir.zero_()
            for it in range(inner_iters):
                g_J, _, y_h, sg = _compute_subgrad_on_J(
                    X_f32, norm2_f32, alpha, J_act, metric, problem, k, z, f_f32, f_f64
                )
                if it == 0:
                    vol_dir = sg.clone()
                else:
                    vol_dir = (1.0 - beta_ema) * vol_dir + beta_ema * sg
                if g_J > best_in_g + 1e-9:
                    best_in_g = g_J
                    best_in_a = alpha.clone()
                    y_act_cur = y_h
                    no_imp = 0
                    lam_v = min(lam_v * 1.1, 2.0)
                else:
                    no_imp += 1
                    if no_imp >= 6:
                        lam_v = max(lam_v * 0.6, 1e-3)
                        no_imp = 0
                d_eff = vol_dir - cur_mu * (best_in_a - alpha_ref) if cur_mu > 0.0 else vol_dir
                n2 = float(torch.dot(d_eff, d_eff).item())
                if n2 <= 1e-12:
                    break
                step = lam_v * max(ub_fp64 - best_in_g, 1e-6 * ub_fp64) / n2
                alpha = best_in_a + float(step) * d_eff
            alpha = best_in_a
            inner_evals = inner_iters
        else:
            raise ValueError(f"Unknown inner_method: {inner_method}")

        # Full exact verification & screening sweep (strict FP32)
        s_full, _ = triton_savings_sweep(
            X_f32, X_f32, norm2_f32, norm2_f32, alpha.to(torch.float32), metric, tau=0.0, allow_tf32=False
        )
        full_sweeps += 1
        g_full = exact_dual_from_savings_f64(
            alpha.to(torch.float64), s_full.to(torch.float64), problem, k=k, z=z, f_f64=f_f64
        )
        if g_full > best_g_full:
            best_g_full = g_full
            best_alpha_full = alpha.clone()

        # P0-2 Screening: Top-2k violation cap + lazy pruning
        active_in_J = J_act[y_act_cur > 1e-6]
        col_age[J_act] += 1
        col_age[active_in_J] = 0
        col_age[S_best] = 0

        in_J = torch.zeros(N, dtype=torch.bool, device=device)
        in_J[J_act] = True
        outside = ~in_J
        if problem == "ufl":
            assert f_f32 is not None
            v_sc = s_full - f_f32
            v_mask = outside & (v_sc > 1e-6 * d_scale)
        else:
            assert k is not None
            kth_J = float(torch.topk(s_full[J_act], k=min(k, J_act.numel()), largest=True).values[-1].item())
            v_sc = s_full - kth_J
            v_mask = outside & (v_sc > -1e-6 * d_scale)
        viol_idx = torch.nonzero(v_mask, as_tuple=False).squeeze(1)
        n_viol = int(viol_idx.numel())
        add_idx = torch.empty(0, dtype=torch.long, device=device)
        if n_viol > 0:
            cap = max(2 * k_eff, 64)
            if n_viol > cap:
                add_idx = viol_idx[torch.topk(v_sc[viol_idx], k=cap, largest=True).indices]
            else:
                add_idx = viol_idx
            col_age[add_idx] = 0

        if J_act.numel() > max(4 * k_eff, 256):
            keep_mask = col_age[J_act] < 3
            sJ_cur = (s_full[J_act] - f_f32[J_act]) if (problem == "ufl" and f_f32 is not None) else s_full[J_act]
            top_keep = torch.topk(sJ_cur, k=min(max(2 * k_eff, 128), J_act.numel()), largest=True).indices
            keep_mask[top_keep] = True
            J_act = J_act[keep_mask]
        if add_idx.numel() > 0:
            J_act = torch.cat([J_act, add_idx]).unique()

        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t_start
        rel_gap = (ub_fp64 - best_g_full) / max(1e-12, abs(best_g_full))
        if t_to_1pct is None and rel_gap <= 0.01 and best_g_full > 0:
            t_to_1pct = elapsed
            sweeps_to_1pct = full_sweeps
        if t_to_01pct is None and rel_gap <= 0.001 and best_g_full > 0:
            t_to_01pct = elapsed
            sweeps_to_01pct = full_sweeps

        trace.append({
            "round": r,
            "pool_size": int(J_act.numel()),
            "n_viol": n_viol,
            "n_added": int(add_idx.numel()),
            "g_full": float(g_full),
            "best_g_full": float(best_g_full),
            "gap_pct": float(100.0 * rel_gap),
            "full_sweeps": full_sweeps,
            "elapsed_s": float(elapsed),
        })

        if rel_gap <= tol_gap and best_g_full > 0:
            break
        if n_viol == 0 or add_idx.numel() <= max(2, k_eff // 4) or r >= 2:
            tau = max(tau_min, tau * 0.35)

    # Final airtight FP64 certification
    cert = certify_lower_bound_fp64(
        X_f64, norm2_f64, best_alpha_full.to(torch.float64),
        metric=metric, problem=problem, k=k, z=z, f_f64=f_f64,
    )
    torch.cuda.synchronize(device)
    total_s = time.perf_counter() - t_start
    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    cert_gap_pct = 100.0 * (ub_fp64 - cert["g_cert_fp64"]) / max(1e-12, abs(cert["g_cert_fp64"]))
    return {
        "inner_method": inner_method,
        "lr_rel": lr_rel if inner_method == "adam" else None,
        "prox_mu": prox_mu,
        "g_cert_fp64": cert["g_cert_fp64"],
        "ub_fp64": ub_fp64,
        "cert_gap_pct": cert_gap_pct,
        "t_to_1pct_s": t_to_1pct,
        "sweeps_to_1pct": sweeps_to_1pct,
        "t_to_01pct_s": t_to_01pct,
        "sweeps_to_01pct": sweeps_to_01pct,
        "total_wall_s": total_s,
        "fp64_cert_s": cert["wall_time_s"],
        "full_sweeps": full_sweeps,
        "final_pool_size": int(J_act.numel()),
        "peak_hbm_mb": peak_mb,
        "trace": trace,
    }


@torch.no_grad()
def run_vectorized_erlenkotter_ufl(
    X_np: np.ndarray,
    f_np: np.ndarray,
    metric: str,
    ub_fp64: float,
    n_passes: int = 8,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """GPU-vectorized Erlenkotter (1978) Dual-Ascent steelman for UFL (strict O(n^2) tiled/dense)."""
    if device is None:
        device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    X_f64, norm2_f64, X_f32, norm2_f32 = prepare_data_gpu(X_np, metric, device, center_euclidean=True)
    f_f64 = torch.as_tensor(f_np, dtype=torch.float64, device=device)
    N = X_f32.shape[0]
    # For n=10k, materialize C_f32 (400 MB) to run exact Erlenkotter dual ascent rapidly
    dot = torch.mm(X_f32, X_f32.t())
    d2 = torch.clamp(norm2_f32[:, None] + norm2_f32[None, :] - 2.0 * dot, min=0.0)
    C = torch.sqrt(d2) if metric == "l2" else d2
    del dot, d2

    # Sort each row's top-K nearest neighbors on GPU, then run exact cyclic Erlenkotter in NumPy CPU (<0.5s!)
    K_nn = min(256, N)
    c_sorted, j_sorted = torch.topk(C, k=K_nn, dim=1, largest=False)
    del C
    torch.cuda.empty_cache()

    c_np = c_sorted.cpu().numpy().astype(np.float64)
    j_np = j_sorted.cpu().numpy().astype(np.int64)
    alpha_np = c_np[:, 0].copy()
    slack_np = f_f64.cpu().numpy().copy()
    pos_np = np.zeros(N, dtype=np.int64)

    for _ in range(n_passes):
        for i in range(N):
            p = pos_np[i]
            ci = c_np[i]
            ji = j_np[i]
            ai = alpha_np[i]
            while p + 1 < K_nn:
                act_j = ji[: p + 1]
                min_sl = float(slack_np[act_j].min())
                if min_sl <= 1e-9:
                    break
                step = min(min_sl, float(ci[p + 1] - ai))
                if step > 0.0:
                    ai += step
                    slack_np[act_j] -= step
                if float(slack_np[act_j].min()) <= 1e-9:
                    break
                p += 1
            alpha_np[i] = ai
            pos_np[i] = p

    alpha = torch.as_tensor(alpha_np, dtype=torch.float64, device=device)
    cert = certify_lower_bound_fp64(
        X_f64, norm2_f64, alpha, metric=metric, problem="ufl", f_f64=f_f64
    )
    torch.cuda.synchronize(device)
    total_s = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    gap_pct = 100.0 * (ub_fp64 - cert["g_cert_fp64"]) / max(1e-12, abs(cert["g_cert_fp64"]))
    return {
        "method": "erlenkotter_dual_ascent",
        "g_cert_fp64": cert["g_cert_fp64"],
        "ub_fp64": ub_fp64,
        "cert_gap_pct": gap_pct,
        "total_wall_s": total_s,
        "peak_hbm_mb": peak_mb,
    }


def run_p0_1b_algorithm_steelman(data_dir: Path, device: torch.device, seed: int = 42) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("P0-1b ALGORITHM STEELMAN: SAME STABILIZED ACTIVE-SET (DM vs ADAM/POLYAK/VOLUME)")
    print("=" * 78)
    X_mnist = load_mnist_or_fmnist(data_dir, "mnist")
    X_fmnist = load_mnist_or_fmnist(data_dir, "fmnist")
    rng = np.random.default_rng(seed)

    X15k_128 = pca_project(X_mnist[rng.choice(len(X_mnist), 15000, replace=False)], 128)
    X10k_fm_128 = pca_project(X_fmnist[rng.choice(len(X_fmnist), 10000, replace=False)], 128)
    # High-d adversarial unit sphere (External Review #39 screening collapse stress test!)
    X_sph_raw = rng.standard_normal((10000, 768))
    X_sphere_768 = X_sph_raw / np.linalg.norm(X_sph_raw, axis=1, keepdims=True)

    # UFL costs for FMNIST 10k (yielding ~100 open facilities)
    X_f64_fm, n2_f64_fm, X_f32_fm, n2_f32_fm = prepare_data_gpu(X10k_fm_128, "l2", device)
    S_fm_tmp = gpu_kmedoids_pp_init(X_f32_fm, n2_f32_fm, 100, "l2", seed=seed)
    p_fm_tmp = eval_primal_ub_fp64(X_f64_fm, n2_f64_fm, S_fm_tmp, "l2", "kmedian")
    med_d_fm = float(p_fm_tmp["d1"].median().item())
    f_ufl_fm = med_d_fm * (10000.0 / 100.0) * (0.4 + 0.6 * rng.random(10000))
    del X_f64_fm, n2_f64_fm, X_f32_fm, n2_f32_fm
    torch.cuda.empty_cache()

    regimes = [
        {"name": "mnist_15k_d128_k100", "X": X15k_128, "metric": "l2", "problem": "kmedian", "k": 100, "f": None, "max_outer": 12},
        {"name": "mnist_15k_d128_k500", "X": X15k_128, "metric": "l2", "problem": "kmedian", "k": 500, "f": None, "max_outer": 12},
        {"name": "mnist_15k_d128_k1000", "X": X15k_128, "metric": "l2", "problem": "kmedian", "k": 1000, "f": None, "max_outer": 12},
        {"name": "sphere_10k_d768_k100", "X": X_sphere_768, "metric": "l2", "problem": "kmedian", "k": 100, "f": None, "max_outer": 12},
        {"name": "fmnist_10k_d128_ufl", "X": X10k_fm_128, "metric": "l2", "problem": "ufl", "k": None, "f": f_ufl_fm, "max_outer": 12},
    ]

    out = {}
    for reg in regimes:
        name = reg["name"]
        X, metric, problem, k, f_np = reg["X"], reg["metric"], reg["problem"], reg["k"], reg["f"]
        print(f"\n--- Regime: {name} (n={X.shape[0]}, d={X.shape[1]}, k={k}, prob={problem}) ---")

        # Shared primal UB
        X_f64, n2_f64, X_f32, n2_f32 = prepare_data_gpu(X, metric, device)
        f_f64 = torch.as_tensor(f_np, dtype=torch.float64, device=device) if f_np is not None else None
        f_f32 = f_f64.to(torch.float32) if f_f64 is not None else None
        k_init = 100 if problem == "ufl" else int(k)
        S0 = gpu_kmedoids_pp_init(X_f32, n2_f32, k_init, metric, seed=seed)
        S_shared = gpu_cluster_medoid_polish(X_f32, n2_f32, S0, metric, problem=problem, f_f32=f_f32, n_iters=6)
        p_sh = eval_primal_ub_fp64(X_f64, n2_f64, S_shared, metric, problem, f_f64=f_f64)
        ub_sh = p_sh["ub_fp64"]
        S_sh_np = S_shared.cpu().numpy()
        print(f"  Shared primal UB (FP64) = {ub_sh:.4f}")
        del X_f64, n2_f64, X_f32, n2_f32
        torch.cuda.empty_cache()

        arms = {}
        # 1. AS + Double-Moreau L-BFGS (prox_mu=0.05 and prox_mu=0.0)
        arms["as_dm_lbfgs_prox"] = run_stabilized_active_set_duel_arm(
            X, metric, problem, k, 0, f_np, S_sh_np, "dm_lbfgs", prox_mu=0.05,
            max_outer_rounds=reg["max_outer"], inner_iters=60, tol_gap=0.001, seed=seed, device=device,
        )
        arms["as_dm_lbfgs_noprox"] = run_stabilized_active_set_duel_arm(
            X, metric, problem, k, 0, f_np, S_sh_np, "dm_lbfgs", prox_mu=0.0,
            max_outer_rounds=reg["max_outer"], inner_iters=60, tol_gap=0.001, seed=seed, device=device,
        )
        # 2. AS + Double-Moreau FISTA
        arms["as_dm_fista_prox"] = run_stabilized_active_set_duel_arm(
            X, metric, problem, k, 0, f_np, S_sh_np, "dm_fista", prox_mu=0.05,
            max_outer_rounds=reg["max_outer"], inner_iters=60, tol_gap=0.001, seed=seed, device=device,
        )
        # 3. AS + Adam (tuned LR sweep)
        for lr in (0.02, 0.05, 0.15):
            arms[f"as_adam_lr{lr}"] = run_stabilized_active_set_duel_arm(
                X, metric, problem, k, 0, f_np, S_sh_np, "adam", lr_rel=lr, prox_mu=0.05,
                max_outer_rounds=reg["max_outer"], inner_iters=60, tol_gap=0.001, seed=seed, device=device,
            )
        # 4. AS + Polyak
        arms["as_polyak"] = run_stabilized_active_set_duel_arm(
            X, metric, problem, k, 0, f_np, S_sh_np, "polyak", prox_mu=0.05,
            max_outer_rounds=reg["max_outer"], inner_iters=60, tol_gap=0.001, seed=seed, device=device,
        )
        # 5. AS + Volume Algorithm (Barahona & Chudak 2005)
        arms["as_volume"] = run_stabilized_active_set_duel_arm(
            X, metric, problem, k, 0, f_np, S_sh_np, "volume", prox_mu=0.05,
            max_outer_rounds=reg["max_outer"], inner_iters=60, tol_gap=0.001, seed=seed, device=device,
        )
        # 6. Erlenkotter Dual-Ascent for UFL
        if problem == "ufl":
            arms["erlenkotter_dual_ascent"] = run_vectorized_erlenkotter_ufl(
                X, f_np, metric, ub_sh, n_passes=4, device=device
            )

        # Compute reference LP optimum (best certified FP64 LB across all arms) for apples-to-apples dual speed!
        ref_lp = max(float(v["g_cert_fp64"]) for v in arms.values())
        for arm_name, v in arms.items():
            tr = v.get("trace", [])
            t_lp_1 = None
            t_lp_01 = None
            t_lp_005 = None
            for pt in tr:
                dg = (ref_lp - float(pt["best_g_full"])) / max(1e-12, abs(ref_lp))
                if t_lp_1 is None and dg <= 0.01:
                    t_lp_1 = float(pt["elapsed_s"])
                if t_lp_01 is None and dg <= 0.001:
                    t_lp_01 = float(pt["elapsed_s"])
                if t_lp_005 is None and dg <= 0.0005:
                    t_lp_005 = float(pt["elapsed_s"])
            final_lp_err_pct = 100.0 * (ref_lp - float(v["g_cert_fp64"])) / max(1e-12, abs(ref_lp))
            v["dual_err_vs_best_lp_pct"] = final_lp_err_pct
            v["t_to_lp_1pct_s"] = t_lp_1
            v["t_to_lp_01pct_s"] = t_lp_01
            v["t_to_lp_005pct_s"] = t_lp_005
            print(
                f"  {arm_name:24s} | lp_err={final_lp_err_pct:6.3f}% | t@LP1%={str(round(t_lp_1,2)) if t_lp_1 is not None else 'FAIL':>6s}s | "
                f"t@LP0.1%={str(round(t_lp_01,2)) if t_lp_01 is not None else 'FAIL':>6s}s | "
                f"tot={v['total_wall_s']:5.2f}s | swp={v.get('full_sweeps','-')} | |J|={v.get('final_pool_size','-')}"
            )
        out[name] = {
            "n": int(X.shape[0]), "d": int(X.shape[1]), "k": k, "problem": problem,
            "shared_ub": ub_sh, "ref_best_lp_fp64": ref_lp, "arms": arms,
        }
    return out


# =============================================================================
# Moat Probe A: Exact Sub-Quadratic Triangle-Inequality Block-Pruned FP64 Sweep
# =============================================================================

@torch.no_grad()
def run_moat_probe_ball_pruned_fp64(data_dir: Path, device: torch.device, seed: int = 42) -> Dict[str, object]:
    """Probe exact triangle-inequality block-level pruning for sub-quadratic o(n^2 d) FP64 certification.

    For spatial ball partition B_1..B_B with centers c_u, max radii R_u, and max dual a_u = max_{i in B_u} alpha_i:
      If ||c_u - c_v||_2 - R_u - R_v >= a_u, then EVERY pair (i, j) in B_u x B_v has C_ij >= alpha_i,
      hence [alpha_i - C_ij]_+ == 0 IDENTICALLY! The entire (B_u, B_v) block is skipped with ZERO error!
    """
    print("\n" + "=" * 78)
    print("MOAT PROBE A: EXACT TRIANGLE-INEQUALITY BLOCK-PRUNED FP64 CERTIFICATION")
    print("=" * 78)
    X_mnist = load_mnist_or_fmnist(data_dir, "mnist")
    rng = np.random.default_rng(seed)

    datasets = [
        ("mnist_50k_d128_k100", pca_project(X_mnist[:50000], 128), 100),
        ("mnist_50k_d784_k100", X_mnist[:50000], 100),
        ("mnist_50k_d128_k500", pca_project(X_mnist[:50000], 128), 500),
        ("sphere_20k_d768_k100", (lambda z: z / np.linalg.norm(z, axis=1, keepdims=True))(rng.standard_normal((20000, 768))), 100),
    ]

    results = []
    for name, X_np, k in datasets:
        N, D = X_np.shape
        X_f64, n2_f64, X_f32, n2_f32 = prepare_data_gpu(X_np, "l2", device)
        S0 = gpu_kmedoids_pp_init(X_f32, n2_f32, k, "l2", seed=seed)
        S_pol = gpu_cluster_medoid_polish(X_f32, n2_f32, S0, "l2", n_iters=4)
        p0 = eval_primal_ub_fp64(X_f64, n2_f64, S_pol, "l2", "kmedian")
        # Realistic dual vector alpha ~ d1 + 0.15*(d2 - d1)
        alpha_f64 = (p0["d1"] + 0.15 * (p0["d2"] - p0["d1"])).contiguous()

        # Full exact FP64 sweep timing
        full_cert = certify_lower_bound_fp64(X_f64, n2_f64, alpha_f64, "l2", "kmedian", k=k)

        # Build B-ball spatial partition (B = 128 balls via fast GPU k-means++, 3 Lloyd iters)
        t_part0 = time.perf_counter()
        B = 128
        C_init_idx = gpu_kmedoids_pp_init(X_f32, n2_f32, B, "l2", seed=seed + 1)
        centers = X_f64[C_init_idx].clone()
        assign = torch.zeros(N, dtype=torch.long, device=device)
        dists = torch.zeros(N, dtype=torch.float64, device=device)
        for _ in range(3):
            cn2 = (centers * centers).sum(dim=1)
            for i0 in range(0, N, 8192):
                i1 = min(i0 + 8192, N)
                d2 = torch.clamp(n2_f64[i0:i1, None] + cn2[None, :] - 2.0 * torch.mm(X_f64[i0:i1], centers.t()), min=0.0)
                vals, inds = d2.min(dim=1)
                dists[i0:i1] = torch.sqrt(vals)
                assign[i0:i1] = inds
            counts = torch.bincount(assign, minlength=B).to(torch.float64)
            new_c = torch.zeros_like(centers)
            new_c.index_add_(0, assign, X_f64)
            ne = counts > 0
            centers[ne] = new_c[ne] / counts[ne, None]

        # Exact max radius R_u and max alpha a_u per ball
        cn2 = (centers * centers).sum(dim=1)
        for i0 in range(0, N, 8192):
            i1 = min(i0 + 8192, N)
            d2 = torch.clamp(n2_f64[i0:i1, None] + cn2[None, :] - 2.0 * torch.mm(X_f64[i0:i1], centers.t()), min=0.0)
            vals, inds = d2.min(dim=1)
            dists[i0:i1] = torch.sqrt(vals)
            assign[i0:i1] = inds

        order = torch.argsort(assign)
        assign_sorted = assign[order]
        counts = torch.bincount(assign_sorted, minlength=B)
        offsets = torch.zeros(B + 1, dtype=torch.long, device=device)
        offsets[1:] = torch.cumsum(counts, dim=0)

        X_ord = X_f64[order].contiguous()
        n2_ord = n2_f64[order].contiguous()
        a_ord = alpha_f64[order].contiguous()

        R_ball = torch.zeros(B, dtype=torch.float64, device=device)
        a_max_ball = torch.zeros(B, dtype=torch.float64, device=device)
        for u in range(B):
            s0, s1 = int(offsets[u].item()), int(offsets[u + 1].item())
            if s1 > s0:
                R_ball[u] = dists[order[s0:s1]].max()
                a_max_ball[u] = a_ord[s0:s1].max()

        # Ball-center pairwise distance matrix (B x B)
        c_d2 = torch.clamp(cn2[:, None] + cn2[None, :] - 2.0 * torch.mm(centers, centers.t()), min=0.0)
        C_bb = torch.sqrt(c_d2)
        # Conservative lower bound on min_{i in u, j in v} ||x_i - x_j||_2:
        lb_uv = C_bb - R_ball[:, None] - R_ball[None, :] - 1e-10
        active_pairs = lb_uv < a_max_ball[:, None]
        part_s = time.perf_counter() - t_part0

        # Measure pair-wise FLOP fraction & execute pruned FP64 sweep!
        torch.cuda.synchronize(device)
        t_swp0 = time.perf_counter()
        counts_f = counts.to(torch.float64)
        total_pairs = float(N) * float(N)
        kept_pairs = float((active_pairs.to(torch.float64) * (counts_f[:, None] * counts_f[None, :])).sum().item())
        pruned_frac = 1.0 - kept_pairs / total_pairs

        # Execute exact FP64 accumulation ONLY on active (u, v) blocks!
        s_pruned_ord = torch.zeros(N, dtype=torch.float64, device=device)
        active_cpu = active_pairs.cpu().numpy()
        off_cpu = offsets.cpu().numpy()
        for v in range(B):
            j0, j1 = int(off_cpu[v]), int(off_cpu[v + 1])
            if j1 <= j0:
                continue
            # Gather all active u rows for block v to keep large GEMM efficiency!
            us = np.nonzero(active_cpu[:, v])[0]
            if len(us) == 0:
                continue
            Yj = X_ord[j0:j1]
            yn2_j = n2_ord[j0:j1]
            acc_v = torch.zeros(j1 - j0, dtype=torch.float64, device=device)
            for u in us:
                i0, i1 = int(off_cpu[u]), int(off_cpu[u + 1])
                if i1 <= i0:
                    continue
                dot = torch.mm(X_ord[i0:i1], Yj.t())
                d2 = torch.clamp(n2_ord[i0:i1, None] + yn2_j[None, :] - 2.0 * dot, min=0.0)
                c = torch.sqrt(d2)
                acc_v += torch.clamp(a_ord[i0:i1, None] - c, min=0.0).sum(dim=0)
            s_pruned_ord[j0:j1] = acc_v

        s_pruned = torch.empty_like(s_pruned_ord)
        s_pruned[order] = s_pruned_ord
        torch.cuda.synchronize(device)
        pruned_swp_s = time.perf_counter() - t_swp0

        max_rel_diff = float((s_pruned - full_cert["s_raw_fp64"]).abs().max().item()) / max(1e-12, float(full_cert["s_raw_fp64"].abs().max().item()))
        speedup_sweep = full_cert["wall_time_s"] / max(1e-9, pruned_swp_s)

        rec = {
            "dataset": name, "n": N, "d": D, "k": k, "B_balls": B,
            "pairs_pruned_pct": 100.0 * pruned_frac,
            "full_fp64_s": full_cert["wall_time_s"],
            "pruned_fp64_sweep_s": pruned_swp_s,
            "partition_s": part_s,
            "sweep_speedup_x": speedup_sweep,
            "max_rel_diff_vs_full_fp64": max_rel_diff,
        }
        results.append(rec)
        print(
            f"  {name:24s} | pruned={100*pruned_frac:5.1f}% pairs | "
            f"Full-FP64={full_cert['wall_time_s']:.3f}s vs Pruned={pruned_swp_s:.3f}s (x{speedup_sweep:.2f}) | "
            f"part={part_s:.2f}s | max_diff={max_rel_diff:.2e}"
        )
        del X_f64, n2_f64, X_f32, n2_f32
        torch.cuda.empty_cache()

    return {"results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/ma-user/qll/ar-exp/AR107-07/data")
    parser.add_argument("--out", type=str, default="/home/ma-user/qll/ar-exp/AR107-07/results/stage0a_p0_steelmen.json")
    parser.add_argument("--parts", type=str, default="p01a,p01b,moat")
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
        "stage": "stage0a_p0_steelmen_review39",
        "device": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if "p01a" in parts:
        report["p0_1a_system_steelman"] = run_p0_1a_system_steelman(device, seed=args.seed)
    if "p01b" in parts:
        report["p0_1b_algorithm_steelman"] = run_p0_1b_algorithm_steelman(data_dir, device, seed=args.seed)
    if "moat" in parts:
        report["moat_probe_ball_pruned_fp64"] = run_moat_probe_ball_pruned_fp64(data_dir, device, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, out_path)
    print(f"\nSaved atomic UTF-8 JSON report to {out_path}")


if __name__ == "__main__":
    main()
