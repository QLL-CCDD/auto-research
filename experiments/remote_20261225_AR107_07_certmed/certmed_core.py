"""CertMed Core: IO-Aware GPU Solvers for Large-Scale Facility Location & Metric k-Median.

Implements:
1. Exact analytical elimination of O(n^2) assignment variables x_ij into O(n) Lagrangian dual alpha.
2. Double-Moreau C^1 concave smoothing:
   - Inner Huber-ReLU Moreau envelope h_tau(u) (exact zero sparsity for u <= 0)
   - Outer Euclidean capped-simplex Top-k Moreau envelope Phi_{k,gamma}(s) (exact O(k) sparse support)
   - Unified support for: Metric k-Median (l2), Discrete k-Medoids (l2sq, cosine),
     Robust z-Outlier k-Median (l2/l2sq/cosine + Top-z outlier term), and UFL (facility costs f_j).
3. IO-Aware Triton Fused Tensor-Core SRAM kernels (strict O(n) HBM, zero C_ij materialization):
   - Forward fused savings sweep (computes exact s_j and smoothed s_j^tau in one pass)
   - Sparse O(n * m_act * d) gradient pass w.r.t. alpha
4. Active-Facility Dual Screening + Double-Moreau L-BFGS / Adaptive-Restart FISTA homotopy.
5. Mathematically airtight Native A100 FP64 Deterministic Lower-Bound Certification
   with conservative IEEE-754 Higham rounding-error margin subtraction.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import triton
import triton.language as tl


METRIC_TO_CODE = {"l2": 0, "l2sq": 1, "cosine": 2}
IEEE_U64 = 2.0 ** -53  # 1.1102230246251565e-16


def higham_gamma_f64(n: int) -> float:
    """Higham's gamma_n = (n * u) / (1 - n * u) for IEEE-754 FP64."""
    nu = float(n) * IEEE_U64
    if nu >= 0.5:
        raise ValueError(f"n={n} too large for FP64 gamma_n")
    return nu / (1.0 - nu)


# =============================================================================
# 1. IO-Aware Triton Fused Tensor-Core SRAM Kernels (Strict O(n) HBM)
# =============================================================================

@triton.jit
def _fused_savings_sweep_kernel(
    X_ptr,          # (N, D) float32
    Y_ptr,          # (M, D) float32
    X_norm2_ptr,    # (N,) float32
    Y_norm2_ptr,    # (M,) float32
    Alpha_ptr,      # (N,) float32
    Out_exact_ptr,  # (SPLIT_M, M) float32
    Out_smooth_ptr, # (SPLIT_M, M) float32
    N,
    M,
    D,
    stride_xn,
    stride_xd,
    stride_ym,
    stride_yd,
    tau,
    METRIC_CODE: tl.constexpr,   # 0: l2, 1: l2sq, 2: cosine
    COMPUTE_SMOOTH: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    pid_j = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_j = offs_j < M

    if METRIC_CODE != 2:
        y_n2 = tl.load(Y_norm2_ptr + offs_j, mask=mask_j, other=0.0).to(tl.float32)
    else:
        y_n2 = tl.zeros((BLOCK_J,), dtype=tl.float32)

    acc_exact = tl.zeros((BLOCK_J,), dtype=tl.float32)
    acc_smooth = tl.zeros((BLOCK_J,), dtype=tl.float32)

    # Partition N across SPLIT_M blocks in multiples of BLOCK_I
    total_i_blocks = tl.cdiv(N, BLOCK_I)
    blocks_per_split = tl.cdiv(total_i_blocks, SPLIT_M)
    ib_start = pid_s * blocks_per_split
    ib_end = tl.minimum(ib_start + blocks_per_split, total_i_blocks)

    inv_tau = 1.0 / tau if COMPUTE_SMOOTH else 0.0
    half_tau = 0.5 * tau if COMPUTE_SMOOTH else 0.0

    for ib in range(ib_start, ib_end):
        offs_i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < N

        # Compute dot product tile (BLOCK_I, BLOCK_J) in SRAM via Tensor Cores
        dot = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D
            x_tile = tl.load(
                X_ptr + offs_i[:, None] * stride_xn + offs_k[None, :] * stride_xd,
                mask=mask_i[:, None] & mask_k[None, :],
                other=0.0,
            )
            y_tile = tl.load(
                Y_ptr + offs_j[:, None] * stride_ym + offs_k[None, :] * stride_yd,
                mask=mask_j[:, None] & mask_k[None, :],
                other=0.0,
            )
            if ALLOW_TF32:
                dot += tl.dot(x_tile, tl.trans(y_tile), input_precision="tf32")
            else:
                dot += tl.dot(x_tile, tl.trans(y_tile), input_precision="ieee")

        if METRIC_CODE == 0:
            x_n2 = tl.load(X_norm2_ptr + offs_i, mask=mask_i, other=0.0).to(tl.float32)
            d2 = tl.maximum(x_n2[:, None] + y_n2[None, :] - 2.0 * dot, 0.0)
            c_ij = tl.sqrt(d2)
        elif METRIC_CODE == 1:
            x_n2 = tl.load(X_norm2_ptr + offs_i, mask=mask_i, other=0.0).to(tl.float32)
            c_ij = tl.maximum(x_n2[:, None] + y_n2[None, :] - 2.0 * dot, 0.0)
        else:
            c_ij = tl.maximum(1.0 - dot, 0.0)

        alpha_i = tl.load(Alpha_ptr + offs_i, mask=mask_i, other=0.0).to(tl.float32)
        u = alpha_i[:, None] - c_ij
        u_pos = tl.maximum(u, 0.0)
        # Zero out padded rows
        u_pos = tl.where(mask_i[:, None], u_pos, 0.0)

        acc_exact += tl.sum(u_pos, axis=0)

        if COMPUTE_SMOOTH:
            # Huber-ReLU Moreau envelope h_tau(u):
            # 0 for u <= 0; u^2 / (2*tau) for 0 < u < tau; u - tau/2 for u >= tau
            u_quad = 0.5 * u_pos * u_pos * inv_tau
            u_lin = u_pos - half_tau
            h_u = tl.where(u_pos < tau, u_quad, u_lin)
            h_u = tl.where(mask_i[:, None], h_u, 0.0)
            acc_smooth += tl.sum(h_u, axis=0)

    out_offset = pid_s * M + offs_j
    tl.store(Out_exact_ptr + out_offset, acc_exact, mask=mask_j)
    if COMPUTE_SMOOTH:
        tl.store(Out_smooth_ptr + out_offset, acc_smooth, mask=mask_j)


@triton.jit
def _fused_active_grad_kernel(
    X_ptr,          # (N, D) float32
    Y_ptr,          # (M_act, D) float32
    X_norm2_ptr,    # (N,) float32
    Y_norm2_ptr,    # (M_act,) float32
    Alpha_ptr,      # (N,) float32
    W_ptr,          # (M_act,) float32  (y_star > 0 weights)
    Out_cov_ptr,    # (N,) float32  sum_{j} w_j * clip((alpha_i - C_ij)/tau, 0, 1)
    N,
    M_act,
    D,
    stride_xn,
    stride_xd,
    stride_ym,
    stride_yd,
    inv_tau,
    METRIC_CODE: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_i = tl.program_id(0)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < N

    alpha_i = tl.load(Alpha_ptr + offs_i, mask=mask_i, other=0.0).to(tl.float32)
    if METRIC_CODE != 2:
        x_n2 = tl.load(X_norm2_ptr + offs_i, mask=mask_i, other=0.0).to(tl.float32)
    else:
        x_n2 = tl.zeros((BLOCK_I,), dtype=tl.float32)

    acc_cov = tl.zeros((BLOCK_I,), dtype=tl.float32)

    for j0 in range(0, M_act, BLOCK_J):
        offs_j = j0 + tl.arange(0, BLOCK_J)
        mask_j = offs_j < M_act

        dot = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D
            x_tile = tl.load(
                X_ptr + offs_i[:, None] * stride_xn + offs_k[None, :] * stride_xd,
                mask=mask_i[:, None] & mask_k[None, :],
                other=0.0,
            )
            y_tile = tl.load(
                Y_ptr + offs_j[:, None] * stride_ym + offs_k[None, :] * stride_yd,
                mask=mask_j[:, None] & mask_k[None, :],
                other=0.0,
            )
            if ALLOW_TF32:
                dot += tl.dot(x_tile, tl.trans(y_tile), input_precision="tf32")
            else:
                dot += tl.dot(x_tile, tl.trans(y_tile), input_precision="ieee")

        if METRIC_CODE == 0:
            y_n2 = tl.load(Y_norm2_ptr + offs_j, mask=mask_j, other=0.0).to(tl.float32)
            d2 = tl.maximum(x_n2[:, None] + y_n2[None, :] - 2.0 * dot, 0.0)
            c_ij = tl.sqrt(d2)
        elif METRIC_CODE == 1:
            y_n2 = tl.load(Y_norm2_ptr + offs_j, mask=mask_j, other=0.0).to(tl.float32)
            c_ij = tl.maximum(x_n2[:, None] + y_n2[None, :] - 2.0 * dot, 0.0)
        else:
            c_ij = tl.maximum(1.0 - dot, 0.0)

        w_j = tl.load(W_ptr + offs_j, mask=mask_j, other=0.0).to(tl.float32)
        p_ij = tl.minimum(tl.maximum((alpha_i[:, None] - c_ij) * inv_tau, 0.0), 1.0)
        p_ij = tl.where(mask_j[None, :], p_ij, 0.0)
        acc_cov += tl.sum(p_ij * w_j[None, :], axis=1)

    tl.store(Out_cov_ptr + offs_i, acc_cov, mask=mask_i)


def _choose_split_m(n: int, m: int, block_j: int = 64) -> int:
    """Choose deterministic Split-M factor to saturate 108 A100 SMs when M is small."""
    j_blocks = math.ceil(m / block_j)
    if j_blocks >= 216:
        return 1
    target_blocks = 432
    split = max(1, min(64, math.ceil(target_blocks / max(1, j_blocks))))
    max_split = max(1, n // 128)
    return min(split, max_split)


def triton_savings_sweep(
    X: torch.Tensor,
    Y: torch.Tensor,
    x_norm2: torch.Tensor,
    y_norm2: torch.Tensor,
    alpha: torch.Tensor,
    metric: str,
    tau: float = 0.0,
    allow_tf32: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """IO-aware Triton fused Tensor-Core SRAM savings sweep in strict O(n) HBM.

    Returns (s_exact, s_smooth) where s_smooth is None if tau <= 0.
    """
    assert X.is_cuda and Y.is_cuda and alpha.is_cuda
    assert X.dtype == torch.float32 and Y.dtype == torch.float32 and alpha.dtype == torch.float32
    X = X.contiguous()
    Y = Y.contiguous()
    alpha = alpha.contiguous()
    N, D = X.shape
    M = Y.shape[0]
    metric_code = METRIC_TO_CODE[metric]
    compute_smooth = tau > 0.0

    BLOCK_I = 64
    BLOCK_J = 64
    BLOCK_K = 64 if D >= 64 else (32 if D >= 32 else 16)
    SPLIT_M = _choose_split_m(N, M, BLOCK_J)

    out_exact_partial = torch.empty((SPLIT_M, M), device=X.device, dtype=torch.float32)
    if compute_smooth:
        out_smooth_partial = torch.empty((SPLIT_M, M), device=X.device, dtype=torch.float32)
    else:
        out_smooth_partial = out_exact_partial  # unused

    grid = (triton.cdiv(M, BLOCK_J), SPLIT_M)
    _fused_savings_sweep_kernel[grid](
        X, Y, x_norm2, y_norm2, alpha,
        out_exact_partial, out_smooth_partial,
        N, M, D,
        X.stride(0), X.stride(1),
        Y.stride(0), Y.stride(1),
        float(tau if compute_smooth else 1.0),
        METRIC_CODE=metric_code,
        COMPUTE_SMOOTH=compute_smooth,
        ALLOW_TF32=allow_tf32,
        BLOCK_I=BLOCK_I,
        BLOCK_J=BLOCK_J,
        BLOCK_K=BLOCK_K,
        SPLIT_M=SPLIT_M,
        num_warps=4,
        num_stages=3,
    )

    if SPLIT_M == 1:
        s_exact = out_exact_partial[0]
        s_smooth = out_smooth_partial[0] if compute_smooth else None
    else:
        s_exact = out_exact_partial.sum(dim=0, dtype=torch.float64).to(torch.float32)
        s_smooth = out_smooth_partial.sum(dim=0, dtype=torch.float64).to(torch.float32) if compute_smooth else None
    return s_exact, s_smooth


def triton_active_grad(
    X: torch.Tensor,
    Y_act: torch.Tensor,
    x_norm2: torch.Tensor,
    y_act_norm2: torch.Tensor,
    alpha: torch.Tensor,
    w_act: torch.Tensor,
    metric: str,
    tau: float,
    allow_tf32: bool = False,
) -> torch.Tensor:
    """Compute cov_i = sum_{j in act} w_j * clip((alpha_i - C_ij)/tau, 0, 1) in O(n * m_act * d)."""
    N, D = X.shape
    M_act = Y_act.shape[0]
    if M_act == 0:
        return torch.zeros(N, device=X.device, dtype=torch.float32)

    X = X.contiguous()
    Y_act = Y_act.contiguous()
    alpha = alpha.contiguous()
    w_act = w_act.contiguous()
    metric_code = METRIC_TO_CODE[metric]

    BLOCK_I = 64
    BLOCK_J = 64
    BLOCK_K = 64 if D >= 64 else (32 if D >= 32 else 16)
    out_cov = torch.empty(N, device=X.device, dtype=torch.float32)
    grid = (triton.cdiv(N, BLOCK_I),)
    _fused_active_grad_kernel[grid](
        X, Y_act, x_norm2, y_act_norm2, alpha, w_act, out_cov,
        N, M_act, D,
        X.stride(0), X.stride(1),
        Y_act.stride(0), Y_act.stride(1),
        float(1.0 / tau),
        METRIC_CODE=metric_code,
        ALLOW_TF32=allow_tf32,
        BLOCK_I=BLOCK_I,
        BLOCK_J=BLOCK_J,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return out_cov


# =============================================================================
# 2. Exact Capped-Simplex Outer Moreau Envelope (FP64 Machine Precision)
# =============================================================================

def capped_simplex_moreau(
    s: torch.Tensor,
    k: int,
    gamma: float,
) -> Tuple[torch.Tensor, float, float, int, int]:
    """Compute exact Phi_{k,gamma}(s) = max_{y in [0,1]^m, sum y <= k} <y,s> - (gamma/2)||y||^2.

    Runs in FP64 on GPU with exact bisection + linear refinement to ~1e-15 accuracy.
    Returns (y_star_f64, phi_val, nu_star, n_active, n_frac).
    """
    s64 = s.to(torch.float64)
    a = s64 / float(gamma)

    # Check if sum y <= k constraint is inactive (nu* = 0)
    y0 = torch.clamp(a, 0.0, 1.0)
    if float(y0.sum().item()) <= float(k) + 1e-12:
        phi = float((y0 * s64 - 0.5 * gamma * y0 * y0).sum().item())
        n_act = int((y0 > 0.0).sum().item())
        n_frac = int(((y0 > 0.0) & (y0 < 1.0)).sum().item())
        return y0, phi, 0.0, n_act, n_frac

    # Constraint sum y = k is active -> solve F(lam) = sum clip(a - lam, 0, 1) = k, lam > 0
    # Upper bound on lam: max(a) (where F(lam)=0); lower bound: 0 (where F(0) > k)
    lo = 0.0
    hi = float(a.max().item())
    target = float(k)

    # 58 bisection iterations shrink bracket by 2^-58 < 4e-18
    for _ in range(58):
        mid = 0.5 * (lo + hi)
        val = float(torch.clamp(a - mid, 0.0, 1.0).sum().item())
        if val > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, abs(hi)):
            break

    lam = 0.5 * (lo + hi)
    # 2 exact piecewise-linear Newton refinement steps on fractional set
    for _ in range(2):
        u = a - lam
        y = torch.clamp(u, 0.0, 1.0)
        diff = float(y.sum().item()) - target
        if abs(diff) <= 1e-13 * max(1.0, target):
            break
        frac = (u > 0.0) & (u < 1.0)
        cnt = int(frac.sum().item())
        if cnt == 0:
            break
        lam = lam + diff / float(cnt)

    y_star = torch.clamp(a - lam, 0.0, 1.0)
    nu_star = lam * float(gamma)
    phi = float((y_star * s64 - 0.5 * gamma * y_star * y_star).sum().item())
    n_act = int((y_star > 0.0).sum().item())
    n_frac = int(((y_star > 0.0) & (y_star < 1.0)).sum().item())
    return y_star, phi, nu_star, n_act, n_frac


def exact_dual_from_savings_f64(
    alpha_f64: torch.Tensor,
    s_f64: torch.Tensor,
    problem: str,
    k: Optional[int] = None,
    z: int = 0,
    f_f64: Optional[torch.Tensor] = None,
) -> float:
    """Exact unsmoothed Lagrangian dual g(alpha) in FP64 given exact savings s_j."""
    sum_alpha = float(alpha_f64.sum().item())
    if problem == "ufl":
        assert f_f64 is not None
        penalty = float(torch.clamp(s_f64 - f_f64, min=0.0).sum().item())
        return sum_alpha - penalty
    elif problem == "kmedian":
        assert k is not None and k >= 1
        topk_vals = torch.topk(s_f64, k=min(k, s_f64.numel()), largest=True).values
        return sum_alpha - float(topk_vals.sum().item())
    elif problem == "zoutlier":
        assert k is not None and k >= 1
        topk_s = torch.topk(s_f64, k=min(k, s_f64.numel()), largest=True).values
        topz_a = (
            torch.topk(torch.clamp(alpha_f64, min=0.0), k=min(z, alpha_f64.numel()), largest=True).values
            if z > 0
            else torch.zeros(1, device=alpha_f64.device, dtype=torch.float64)
        )
        return sum_alpha - float(topk_s.sum().item()) - float(topz_a.sum().item())
    else:
        raise ValueError(f"Unknown problem: {problem}")


# =============================================================================
# 3. Native A100 FP64 Airtight Deterministic Certification (Strict O(n) HBM)
# =============================================================================

@torch.no_grad()
def prepare_data_gpu(
    X_np: np.ndarray,
    metric: str,
    device: torch.device,
    center_euclidean: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare FP64 (canonical exact) and FP32 (fast inner) data + norm^2 on GPU.

    P0-3 fix: for Euclidean metrics (l2, l2sq), center X <- X - mean(X) in FP64.
    Translation invariance preserves exact ||x_i - x_j|| while minimizing ||x_i||^2
    and preventing catastrophic cancellation in ||x_i||^2 + ||x_j||^2 - 2 x_i^T x_j.
    """
    X_f64 = torch.as_tensor(X_np, dtype=torch.float64, device=device).contiguous()
    if metric == "cosine":
        norms = torch.linalg.norm(X_f64, dim=1, keepdim=True).clamp(min=1e-12)
        X_f64 = (X_f64 / norms).contiguous()
        norm2_f64 = torch.ones(X_f64.shape[0], dtype=torch.float64, device=device)
    else:
        if center_euclidean:
            X_f64 = (X_f64 - X_f64.mean(dim=0, keepdim=True)).contiguous()
        norm2_f64 = (X_f64 * X_f64).sum(dim=1).contiguous()
    X_f32 = X_f64.to(torch.float32).contiguous()
    norm2_f32 = (X_f32 * X_f32).sum(dim=1).contiguous() if metric != "cosine" else torch.ones(X_f32.shape[0], dtype=torch.float32, device=device)
    return X_f64, norm2_f64, X_f32, norm2_f32


@torch.no_grad()
def certify_lower_bound_fp64(
    X_f64: torch.Tensor,
    norm2_f64: torch.Tensor,
    alpha_f64: torch.Tensor,
    metric: str,
    problem: str,
    k: Optional[int] = None,
    z: int = 0,
    f_f64: Optional[torch.Tensor] = None,
    tile_i: int = 4096,
    tile_j: int = 4096,
    Y_f64: Optional[torch.Tensor] = None,
    y_norm2_f64: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Native A100 FP64 tiled certification with conservative IEEE-754 rounding bounds.

    Computes both:
      - g_raw_fp64: raw FP64 exact unsmoothed dual value
      - g_cert_fp64: mathematically airtight deterministic lower bound <= g_exact(alpha) <= OPT_LP <= OPT_IP

    Uses cuBLAS DMMA FP64 GEMM on (tile_i, tile_j) tiles -> strictly O(n) HBM (tile scratch <= 128 MB).
    """
    torch.cuda.synchronize(X_f64.device)
    t0 = time.perf_counter()

    N, D = X_f64.shape
    is_self_sweep = Y_f64 is None
    if Y_f64 is None:
        Y_f64 = X_f64
        y_norm2_f64 = norm2_f64
    M = Y_f64.shape[0]
    assert y_norm2_f64 is not None

    gamma_d = higham_gamma_f64(D)
    gamma_n = higham_gamma_f64(N)
    # Conservative distance-squared error factor:
    # |fl(q_i + q_j - 2*dot) - ||x_i - x_j||^2| <= (2*gamma_d + 6*u) * (q_i + q_j)
    err_sq_coeff = 2.0 * gamma_d + 6.0 * IEEE_U64
    # For cosine: |fl(x_i^T x_j) - x_i^T x_j| <= gamma_d*(1+5u) + 6u
    err_cos_abs = gamma_d * (1.0 + 5.0 * IEEE_U64) + 6.0 * IEEE_U64

    s_raw = torch.zeros(M, dtype=torch.float64, device=X_f64.device)
    s_ub_accum = torch.zeros(M, dtype=torch.float64, device=X_f64.device)

    for j0 in range(0, M, tile_j):
        j1 = min(j0 + tile_j, M)
        Yj = Y_f64[j0:j1]              # (bj, D)
        yn2 = y_norm2_f64[j0:j1]       # (bj,)
        acc_raw_j = torch.zeros(j1 - j0, dtype=torch.float64, device=X_f64.device)
        acc_ub_j = torch.zeros(j1 - j0, dtype=torch.float64, device=X_f64.device)

        for i0 in range(0, N, tile_i):
            i1 = min(i0 + tile_i, N)
            Xi = X_f64[i0:i1]          # (bi, D)
            ai = alpha_f64[i0:i1]      # (bi,)

            # Native A100 FP64 DMMA GEMM (19.5 TFLOPS)
            dot = torch.mm(Xi, Yj.t()) # (bi, bj)

            if metric == "cosine":
                c_raw = torch.clamp(1.0 - dot, min=0.0)
                c_lb = torch.clamp(1.0 - dot - err_cos_abs, min=0.0)
            else:
                xn2 = norm2_f64[i0:i1]
                sum_n2 = xn2[:, None] + yn2[None, :]
                d2_raw = torch.clamp(sum_n2 - 2.0 * dot, min=0.0)
                d2_lb = torch.clamp(sum_n2 - 2.0 * dot - err_sq_coeff * sum_n2, min=0.0)
                if metric == "l2":
                    c_raw = torch.sqrt(d2_raw)
                    c_lb = (1.0 - 2.0 * IEEE_U64) * torch.sqrt(d2_lb)
                else:  # l2sq
                    c_raw = d2_raw
                    c_lb = d2_lb

            # P0-3 fix: explicitly enforce exact diagonal C_{ii} = C_{ii}^{lo} = 0 on self-sweep
            if is_self_sweep and i0 < j1 and j0 < i1:
                ov_start = max(i0, j0)
                ov_end = min(i1, j1)
                diag_r = torch.arange(ov_start - i0, ov_end - i0, device=X_f64.device)
                diag_c = torch.arange(ov_start - j0, ov_end - j0, device=X_f64.device)
                c_raw[diag_r, diag_c] = 0.0
                c_lb[diag_r, diag_c] = 0.0

            acc_raw_j += torch.clamp(ai[:, None] - c_raw, min=0.0).sum(dim=0)
            acc_ub_j += torch.clamp(ai[:, None] - c_lb, min=0.0).sum(dim=0)

        s_raw[j0:j1] = acc_raw_j
        s_ub_accum[j0:j1] = acc_ub_j

    # Account for subtraction & summation rounding in s_j:
    # s_j^exact <= s_ub_accum / ((1 - u) * (1 - gamma_n))
    s_scale = 1.0 / ((1.0 - IEEE_U64) * (1.0 - gamma_n))
    s_ub = s_ub_accum * s_scale

    # Sum of alpha lower bound: sum(alpha) >= fl(sum(alpha)) - gamma_n * sum(|alpha|)
    sum_alpha_fl = float(alpha_f64.sum().item())
    sum_abs_alpha = float(alpha_f64.abs().sum().item())
    sum_alpha_lb = sum_alpha_fl - gamma_n * sum_abs_alpha

    g_raw = exact_dual_from_savings_f64(alpha_f64, s_raw, problem, k=k, z=z, f_f64=f_f64)

    if problem == "ufl":
        assert f_f64 is not None
        gamma_m = higham_gamma_f64(M)
        pen_fl = float(torch.clamp(s_ub - f_f64, min=0.0).sum().item())
        pen_ub = pen_fl / ((1.0 - IEEE_U64) * (1.0 - gamma_m))
        g_cert = sum_alpha_lb - pen_ub - 4.0 * IEEE_U64 * (abs(sum_alpha_lb) + pen_ub)
    elif problem == "kmedian":
        assert k is not None and k >= 1
        kk = min(k, M)
        gamma_k = higham_gamma_f64(kk)
        phi_fl = float(torch.topk(s_ub, k=kk, largest=True).values.sum().item())
        phi_ub = phi_fl / (1.0 - gamma_k)
        g_cert = sum_alpha_lb - phi_ub - 4.0 * IEEE_U64 * (abs(sum_alpha_lb) + phi_ub)
    elif problem == "zoutlier":
        assert k is not None and k >= 1
        kk = min(k, M)
        gamma_k = higham_gamma_f64(kk)
        phi_fl = float(torch.topk(s_ub, k=kk, largest=True).values.sum().item())
        phi_ub = phi_fl / (1.0 - gamma_k)
        if z > 0:
            zz = min(z, N)
            gamma_z = higham_gamma_f64(zz)
            oz_fl = float(torch.topk(torch.clamp(alpha_f64, min=0.0), k=zz, largest=True).values.sum().item())
            oz_ub = oz_fl / (1.0 - gamma_z)
        else:
            oz_ub = 0.0
        g_cert = sum_alpha_lb - phi_ub - oz_ub - 4.0 * IEEE_U64 * (abs(sum_alpha_lb) + phi_ub + oz_ub)
    else:
        raise ValueError(f"Unknown problem: {problem}")

    torch.cuda.synchronize(X_f64.device)
    dt = time.perf_counter() - t0
    return {
        "g_raw_fp64": float(g_raw),
        "g_cert_fp64": float(g_cert),
        "rounding_margin": float(g_raw - g_cert),
        "rel_rounding_margin": float((g_raw - g_cert) / max(1e-12, abs(g_raw))),
        "s_raw_fp64": s_raw,
        "s_ub_fp64": s_ub,
        "wall_time_s": float(dt),
    }


# =============================================================================
# 4. Exact FP64 Primal Evaluation & Fast GPU Primal Heuristics
# =============================================================================

@torch.no_grad()
def eval_primal_ub_fp64(
    X_f64: torch.Tensor,
    norm2_f64: torch.Tensor,
    facility_idx: torch.Tensor,
    metric: str,
    problem: str,
    z: int = 0,
    f_f64: Optional[torch.Tensor] = None,
    tile_i: int = 8192,
) -> Dict[str, object]:
    """Evaluate exact discrete primal objective in FP64 (strict O(n) HBM)."""
    N = X_f64.shape[0]
    S = facility_idx.to(device=X_f64.device, dtype=torch.long).unique()
    M = S.numel()
    Ys = X_f64[S]
    yn2 = norm2_f64[S]

    d1 = torch.empty(N, dtype=torch.float64, device=X_f64.device)
    d2 = torch.empty(N, dtype=torch.float64, device=X_f64.device)
    assign = torch.empty(N, dtype=torch.long, device=X_f64.device)

    for i0 in range(0, N, tile_i):
        i1 = min(i0 + tile_i, N)
        Xi = X_f64[i0:i1]
        dot = torch.mm(Xi, Ys.t())
        if metric == "cosine":
            C = torch.clamp(1.0 - dot, min=0.0)
        else:
            d2_mat = torch.clamp(norm2_f64[i0:i1, None] + yn2[None, :] - 2.0 * dot, min=0.0)
            C = torch.sqrt(d2_mat) if metric == "l2" else d2_mat

        if M >= 2:
            vals, inds = torch.topk(C, k=2, dim=1, largest=False)
            d1[i0:i1] = vals[:, 0]
            d2[i0:i1] = vals[:, 1]
            assign[i0:i1] = inds[:, 0]
        else:
            d1[i0:i1] = C[:, 0]
            d2[i0:i1] = C[:, 0]
            assign[i0:i1] = 0

    if problem == "ufl":
        assert f_f64 is not None
        open_cost = float(f_f64[S].sum().item())
        assign_cost = float(d1.sum().item())
        ub = assign_cost + open_cost
    elif problem == "zoutlier" and z > 0:
        # Drop the z largest d1 values as outliers
        zz = min(z, N)
        topz_vals = torch.topk(d1, k=zz, largest=True).values
        ub = float(d1.sum().item() - topz_vals.sum().item())
    else:
        ub = float(d1.sum().item())

    return {
        "ub_fp64": float(ub),
        "d1": d1,
        "d2": d2,
        "assign": assign,
        "facilities": S,
    }


@torch.no_grad()
def gpu_kmedoids_pp_init(
    X_f32: torch.Tensor,
    norm2_f32: torch.Tensor,
    k: int,
    metric: str,
    seed: int = 42,
) -> torch.Tensor:
    """Fast GPU k-medoids++ (D^2-weighted) initialization in O(n*k*d) with O(n) HBM."""
    N = X_f32.shape[0]
    g = torch.Generator(device=X_f32.device)
    g.manual_seed(seed)

    first = int(torch.randint(0, N, (1,), generator=g, device=X_f32.device).item())
    chosen = [first]
    min_dist = torch.full((N,), float("inf"), device=X_f32.device, dtype=torch.float32)

    for step in range(k):
        c_idx = chosen[-1]
        y = X_f32[c_idx]
        dot = torch.mv(X_f32, y)
        if metric == "cosine":
            dist = torch.clamp(1.0 - dot, min=0.0)
        else:
            d2 = torch.clamp(norm2_f32 + norm2_f32[c_idx] - 2.0 * dot, min=0.0)
            dist = torch.sqrt(d2) if metric == "l2" else d2
        min_dist = torch.minimum(min_dist, dist)
        if step + 1 < k:
            probs = min_dist * min_dist if metric == "l2" else min_dist
            total = float(probs.sum().item())
            if total <= 1e-12:
                # Pick random unchosen
                nxt = int(torch.randint(0, N, (1,), generator=g, device=X_f32.device).item())
            else:
                nxt = int(torch.multinomial(probs / total, 1, generator=g).item())
            chosen.append(nxt)

    return torch.tensor(chosen, dtype=torch.long, device=X_f32.device)


@torch.no_grad()
def gpu_cluster_medoid_polish(
    X_f32: torch.Tensor,
    norm2_f32: torch.Tensor,
    S: torch.Tensor,
    metric: str,
    problem: str = "kmedian",
    z: int = 0,
    f_f32: Optional[torch.Tensor] = None,
    n_iters: int = 5,
    max_cand_per_cluster: int = 256,
) -> torch.Tensor:
    """Fast Alternating-Medoid (Park & Jun style) GPU polish in O(n*k) HBM.

    For each cluster, finds the best medoid among points near the cluster centroid.
    """
    N = X_f32.shape[0]
    S = S.clone()
    K = S.numel()
    tile_i = 8192

    for _ in range(n_iters):
        Ys = X_f32[S]
        yn2 = norm2_f32[S]
        d1 = torch.empty(N, dtype=torch.float32, device=X_f32.device)
        assign = torch.empty(N, dtype=torch.long, device=X_f32.device)

        for i0 in range(0, N, tile_i):
            i1 = min(i0 + tile_i, N)
            dot = torch.mm(X_f32[i0:i1], Ys.t())
            if metric == "cosine":
                C = torch.clamp(1.0 - dot, min=0.0)
            else:
                d2 = torch.clamp(norm2_f32[i0:i1, None] + yn2[None, :] - 2.0 * dot, min=0.0)
                C = torch.sqrt(d2) if metric == "l2" else d2
            vals, inds = C.min(dim=1)
            d1[i0:i1] = vals
            assign[i0:i1] = inds

        # For z-outlier, mask out top-z largest d1 points when updating medoids
        active_mask = torch.ones(N, dtype=torch.bool, device=X_f32.device)
        if problem == "zoutlier" and z > 0:
            topz_idx = torch.topk(d1, k=min(z, N), largest=True).indices
            active_mask[topz_idx] = False

        changed = 0
        for c in range(K):
            members = torch.nonzero((assign == c) & active_mask, as_tuple=False).squeeze(1)
            m_cnt = members.numel()
            if m_cnt <= 1:
                continue
            Xm = X_f32[members]
            mn2 = norm2_f32[members]
            if m_cnt <= max_cand_per_cluster:
                cands = members
                Xc = Xm
                cn2 = mn2
            else:
                # Choose candidates closest to Euclidean mean of cluster
                mean_vec = Xm.mean(dim=0)
                dist_mean = ((Xm - mean_vec) ** 2).sum(dim=1)
                top_loc = torch.topk(dist_mean, k=max_cand_per_cluster, largest=False).indices
                cands = members[top_loc]
                Xc = Xm[top_loc]
                cn2 = mn2[top_loc]

            # Evaluate sum of distances from all cluster members to candidates (tiled if large)
            costs = torch.zeros(cands.numel(), dtype=torch.float32, device=X_f32.device)
            for b0 in range(0, m_cnt, 4096):
                b1 = min(b0 + 4096, m_cnt)
                dot = torch.mm(Xm[b0:b1], Xc.t())
                if metric == "cosine":
                    Cb = torch.clamp(1.0 - dot, min=0.0)
                else:
                    d2b = torch.clamp(mn2[b0:b1, None] + cn2[None, :] - 2.0 * dot, min=0.0)
                    Cb = torch.sqrt(d2b) if metric == "l2" else d2b
                costs += Cb.sum(dim=0)

            if problem == "ufl" and f_f32 is not None:
                costs = costs + f_f32[cands]

            best_loc = int(costs.argmin().item())
            new_med = int(cands[best_loc].item())
            if new_med != int(S[c].item()):
                S[c] = new_med
                changed += 1
        if changed == 0:
            break

    return S.unique()


@torch.no_grad()
def gpu_fast_swap_polish(
    X_f32: torch.Tensor,
    norm2_f32: torch.Tensor,
    S: torch.Tensor,
    cand_pool: torch.Tensor,
    metric: str,
    problem: str = "kmedian",
    z: int = 0,
    f_f32: Optional[torch.Tensor] = None,
    max_swaps: int = 20,
) -> torch.Tensor:
    """FastPAM-style O(n * |cand_pool|) GPU 1-swap primal polish over Lagrangian candidates."""
    S = S.clone().unique()
    K = S.numel()
    N = X_f32.shape[0]
    if problem == "ufl":
        # Greedy add/drop over cand_pool
        return _gpu_ufl_local_search(X_f32, norm2_f32, S, cand_pool, metric, f_f32, max_steps=max_swaps)

    cand_pool = cand_pool.unique()
    tile_i = 8192

    for _ in range(max_swaps):
        Ys = X_f32[S]
        yn2 = norm2_f32[S]
        d1 = torch.empty(N, dtype=torch.float32, device=X_f32.device)
        d2 = torch.empty(N, dtype=torch.float32, device=X_f32.device)
        assign = torch.empty(N, dtype=torch.long, device=X_f32.device)
        for i0 in range(0, N, tile_i):
            i1 = min(i0 + tile_i, N)
            dot = torch.mm(X_f32[i0:i1], Ys.t())
            if metric == "cosine":
                C = torch.clamp(1.0 - dot, min=0.0)
            else:
                d2m = torch.clamp(norm2_f32[i0:i1, None] + yn2[None, :] - 2.0 * dot, min=0.0)
                C = torch.sqrt(d2m) if metric == "l2" else d2m
            vals, inds = torch.topk(C, k=min(2, K), dim=1, largest=False)
            d1[i0:i1] = vals[:, 0]
            d2[i0:i1] = vals[:, 1] if K >= 2 else vals[:, 0]
            assign[i0:i1] = inds[:, 0]

        # Exclude outliers (for z-outlier) with fixed threshold approximation
        if problem == "zoutlier" and z > 0:
            thresh = float(torch.topk(d1, k=min(z + 1, N), largest=True).values[-1].item())
            d1_eff = torch.clamp(d1, max=thresh)
            d2_eff = torch.clamp(d2, max=thresh)
        else:
            d1_eff = d1
            d2_eff = d2

        # FastPAM removal loss per current medoid: loss_m = sum_{assign==m} (d2_eff - d1_eff)
        rem_loss = torch.zeros(K, dtype=torch.float32, device=X_f32.device)
        rem_loss.scatter_add_(0, assign, d2_eff - d1_eff)
        best_rem_idx = int(rem_loss.argmin().item())
        min_rem_loss = float(rem_loss[best_rem_idx].item())

        # Remove candidates already in S
        in_s = torch.isin(cand_pool, S)
        cands = cand_pool[~in_s]
        if cands.numel() == 0:
            break

        # Exact gain of adding each candidate j when swapping out best_rem_idx
        # If assign[i] == best_rem_idx: new dist = min(d2_eff[i], C_ij), old dist = d1_eff[i]
        #   delta = min(d2_eff[i], C_ij) - d1_eff[i] = (d2_eff[i] - d1_eff[i]) - max(d2_eff[i] - C_ij, 0)
        # Else: new dist = min(d1_eff[i], C_ij), delta = -max(d1_eff[i] - C_ij, 0)
        # So total delta(j) = min_rem_loss - sum_i max(ref_i - C_ij, 0) where ref_i = d2_eff if assign==best_rem else d1_eff!
        ref_alpha = torch.where(assign == best_rem_idx, d2_eff, d1_eff)
        Yc = X_f32[cands]
        cn2 = norm2_f32[cands]
        savings, _ = triton_savings_sweep(X_f32, Yc, norm2_f32, cn2, ref_alpha, metric=metric, tau=0.0, allow_tf32=False)
        best_cand_loc = int(savings.argmax().item())
        best_sav = float(savings[best_cand_loc].item())
        if best_sav > min_rem_loss + 1e-6 * max(1.0, float(d1_eff.sum().item()) / N):
            S[best_rem_idx] = cands[best_cand_loc]
        else:
            break
    return S.unique()


@torch.no_grad()
def _gpu_ufl_local_search(
    X_f32: torch.Tensor,
    norm2_f32: torch.Tensor,
    S: torch.Tensor,
    cand_pool: torch.Tensor,
    metric: str,
    f_f32: Optional[torch.Tensor],
    max_steps: int = 30,
) -> torch.Tensor:
    """Fast GPU add/drop local search for UFL over candidate facilities."""
    assert f_f32 is not None
    N = X_f32.shape[0]
    S = S.clone().unique()
    cand_pool = cand_pool.unique()
    tile_i = 8192

    for _ in range(max_steps):
        K = S.numel()
        Ys = X_f32[S]
        yn2 = norm2_f32[S]
        d1 = torch.empty(N, dtype=torch.float32, device=X_f32.device)
        d2 = torch.empty(N, dtype=torch.float32, device=X_f32.device)
        assign = torch.empty(N, dtype=torch.long, device=X_f32.device)
        for i0 in range(0, N, tile_i):
            i1 = min(i0 + tile_i, N)
            dot = torch.mm(X_f32[i0:i1], Ys.t())
            if metric == "cosine":
                C = torch.clamp(1.0 - dot, min=0.0)
            else:
                d2m = torch.clamp(norm2_f32[i0:i1, None] + yn2[None, :] - 2.0 * dot, min=0.0)
                C = torch.sqrt(d2m) if metric == "l2" else d2m
            vals, inds = torch.topk(C, k=min(2, K), dim=1, largest=False)
            d1[i0:i1] = vals[:, 0]
            d2[i0:i1] = vals[:, 1] if K >= 2 else torch.full_like(vals[:, 0], 1e30)
            assign[i0:i1] = inds[:, 0]

        # Best ADD gain: max_{j not in S} (sum_i [d1_i - C_ij]_+ - f_j)
        in_s = torch.isin(cand_pool, S)
        cands = cand_pool[~in_s]
        best_add_gain = 0.0
        best_add_j = -1
        if cands.numel() > 0:
            sav, _ = triton_savings_sweep(X_f32, X_f32[cands], norm2_f32, norm2_f32[cands], d1, metric=metric, tau=0.0, allow_tf32=False)
            net_add = sav - f_f32[cands]
            loc = int(net_add.argmax().item())
            best_add_gain = float(net_add[loc].item())
            best_add_j = int(cands[loc].item())

        # Best DROP gain: max_{m in S} (f_{S_m} - sum_{assign==m} (d2_i - d1_i))
        best_drop_gain = 0.0
        best_drop_loc = -1
        if K > 1:
            rem_loss = torch.zeros(K, dtype=torch.float32, device=X_f32.device)
            rem_loss.scatter_add_(0, assign, d2 - d1)
            net_drop = f_f32[S] - rem_loss
            loc = int(net_drop.argmax().item())
            best_drop_gain = float(net_drop[loc].item())
            best_drop_loc = loc

        if best_add_gain <= 1e-6 and best_drop_gain <= 1e-6:
            break
        if best_add_gain >= best_drop_gain:
            S = torch.cat([S, torch.tensor([best_add_j], dtype=torch.long, device=X_f32.device)]).unique()
        else:
            keep = torch.ones(K, dtype=torch.bool, device=X_f32.device)
            keep[best_drop_loc] = False
            S = S[keep]
    return S


# =============================================================================
# 5. Double-Moreau Smooth Dual Oracle + L-BFGS / FISTA Inner Solvers
# =============================================================================

@dataclass
class CertMedConfig:
    metric: str = "l2"              # "l2", "l2sq", "cosine"
    problem: str = "kmedian"        # "kmedian", "zoutlier", "ufl"
    k: Optional[int] = 50
    z: int = 0
    # Optimization settings
    inner_solver: str = "lbfgs"     # "lbfgs" or "fista"
    allow_tf32: bool = False
    use_fp64_inner: bool = False    # Optional high-precision FP64 inner polish for <1e-6 exact LP
    tol_gap: float = 0.005          # Target relative gap (UB - LB)/LB (0.5%)
    exact_lp_mode: bool = False     # If True, ignore UB gap early stop and drive LP dual to <1e-6
    max_outer_rounds: int = 20
    inner_iters_per_stage: int = 80
    lbfgs_history: int = 12
    # Homotopy schedule (multiples of d_scale)
    tau_init_rel: float = 0.20
    tau_decay: float = 0.35
    tau_min_rel: float = 1e-4
    gamma_scale_factor: float = 1.0 # gamma = gamma_scale_factor * (N / k_eff) * tau
    # Active-facility screening & P0-2 stabilization
    init_pool_mult: int = 8         # initial |J_act| = max(init_pool_mult * k, 256)
    max_add_per_round_mult: int = 2 # P0-2: cap new violating columns at Top-2k per round
    max_pool_size: int = 16384
    use_screening: bool = True      # False = full-sweep ablation
    prox_mu: float = 0.0            # P0-2: proximal dual stabilization -(mu/2)||alpha - alpha_ref||^2
    lazy_prune_rounds: int = 3      # P0-2: drop columns inactive for >= lazy_prune_rounds
    nn_seed_per_medoid: int = 4     # P0-2: nearest-neighbor seeds around initial medoids
    seed: int = 42
    verbose: bool = False


class DoubleMoreauOracle:
    """Computes smooth value g_{tau,gamma}(alpha), exact unsmoothed g(alpha), and sparse gradient."""

    def __init__(
        self,
        X_f32: torch.Tensor,
        norm2_f32: torch.Tensor,
        X_f64: Optional[torch.Tensor],
        norm2_f64: Optional[torch.Tensor],
        metric: str,
        problem: str,
        k: Optional[int],
        z: int,
        f_f32: Optional[torch.Tensor],
        f_f64: Optional[torch.Tensor],
        allow_tf32: bool = False,
        use_fp64: bool = False,
    ):
        self.X_f32 = X_f32
        self.norm2_f32 = norm2_f32
        self.X_f64 = X_f64
        self.norm2_f64 = norm2_f64
        self.metric = metric
        self.problem = problem
        self.k = k
        self.z = z
        self.f_f32 = f_f32
        self.f_f64 = f_f64
        self.allow_tf32 = allow_tf32
        self.use_fp64 = use_fp64
        self.N, self.D = X_f32.shape
        self.eval_calls = 0

    @torch.no_grad()
    def eval_value_and_grad(
        self,
        alpha: torch.Tensor,
        J_idx: torch.Tensor,
        tau: float,
        gamma: float,
        gamma_o: Optional[float] = None,
        prox_mu: float = 0.0,
        alpha_ref: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Evaluate g_{tau,gamma}^J(alpha) - (prox_mu/2)||alpha - alpha_ref||^2 and gradient."""
        self.eval_calls += 1
        if gamma_o is None:
            gamma_o = tau

        if self.use_fp64:
            out = self._eval_fp64(alpha, J_idx, tau, gamma, gamma_o)
        else:
            out = self._eval_f32(alpha, J_idx, tau, gamma, gamma_o)

        if prox_mu > 0.0 and alpha_ref is not None:
            diff = alpha.to(torch.float64) - alpha_ref.to(torch.float64)
            prox_pen = 0.5 * prox_mu * float(torch.dot(diff, diff).item())
            out["g_smooth"] = float(out["g_smooth"]) - prox_pen
            out["grad"] = out["grad"] - (float(prox_mu) * diff).to(alpha.dtype)
        return out

    @torch.no_grad()
    def _eval_f32(
        self,
        alpha: torch.Tensor,
        J_idx: torch.Tensor,
        tau: float,
        gamma: float,
        gamma_o: float,
    ) -> Dict[str, object]:

        alpha_f32 = alpha.to(torch.float32)
        Yj = self.X_f32[J_idx]
        yn2 = self.norm2_f32[J_idx]

        s_exact, s_smooth = triton_savings_sweep(
            self.X_f32, Yj, self.norm2_f32, yn2, alpha_f32,
            metric=self.metric, tau=tau, allow_tf32=self.allow_tf32,
        )
        assert s_smooth is not None

        sum_alpha = float(alpha_f32.to(torch.float64).sum().item())

        # Outer Moreau envelope on s_smooth
        if self.problem == "ufl":
            assert self.f_f32 is not None
            fj = self.f_f32[J_idx].to(torch.float64)
            u_s = s_smooth.to(torch.float64) - fj
            y_star = torch.clamp(u_s / float(gamma), 0.0, 1.0)
            # Huber-ReLU h_gamma(u_s) = max_{y in [0,1]} y*u_s - (gamma/2)y^2
            phi_val = float((y_star * u_s - 0.5 * gamma * y_star * y_star).sum().item())
            n_act = int((y_star > 0.0).sum().item())
            n_frac = int(((y_star > 0.0) & (y_star < 1.0)).sum().item())
            o_star = None
            phi_o = 0.0
        else:
            assert self.k is not None
            y_star, phi_val, _, n_act, n_frac = capped_simplex_moreau(s_smooth, self.k, gamma)
            if self.problem == "zoutlier" and self.z > 0:
                o_star, phi_o, _, _, _ = capped_simplex_moreau(alpha_f32, self.z, gamma_o)
            else:
                o_star = None
                phi_o = 0.0

        g_smooth = sum_alpha - phi_val - phi_o

        # Sparse O(n * m_act * d) gradient pass!
        act_mask = y_star > 1e-12
        act_local = torch.nonzero(act_mask, as_tuple=False).squeeze(1)
        if act_local.numel() > 0:
            Y_act = Yj[act_local]
            yn2_act = yn2[act_local]
            w_act = y_star[act_local].to(torch.float32)
            cov = triton_active_grad(
                self.X_f32, Y_act, self.norm2_f32, yn2_act, alpha_f32, w_act,
                metric=self.metric, tau=tau, allow_tf32=self.allow_tf32,
            )
        else:
            cov = torch.zeros(self.N, device=self.X_f32.device, dtype=torch.float32)

        grad = 1.0 - cov
        if o_star is not None:
            grad = grad - o_star.to(torch.float32)

        # Also exact unsmoothed dual on working set J
        fj_f64 = self.f_f64[J_idx] if (self.problem == "ufl" and self.f_f64 is not None) else None
        g_exact_J = exact_dual_from_savings_f64(
            alpha_f32.to(torch.float64), s_exact.to(torch.float64),
            self.problem, k=self.k, z=self.z, f_f64=fj_f64,
        )

        return {
            "g_smooth": float(g_smooth),
            "g_exact_J": float(g_exact_J),
            "grad": grad.to(alpha.dtype),
            "y_star": y_star,
            "s_exact": s_exact,
            "s_smooth": s_smooth,
            "m_act": int(act_local.numel()),
            "n_frac": n_frac,
        }

    @torch.no_grad()
    def _eval_fp64(
        self,
        alpha: torch.Tensor,
        J_idx: torch.Tensor,
        tau: float,
        gamma: float,
        gamma_o: float,
    ) -> Dict[str, object]:
        """Exact tiled FP64 Double-Moreau evaluation (for <1e-6 HiGHS verification polish)."""
        assert self.X_f64 is not None and self.norm2_f64 is not None
        alpha64 = alpha.to(torch.float64)
        Yj = self.X_f64[J_idx]
        yn2 = self.norm2_f64[J_idx]
        N = self.N
        M = J_idx.numel()
        tile_i = 4096

        s_exact = torch.zeros(M, dtype=torch.float64, device=alpha64.device)
        s_smooth = torch.zeros(M, dtype=torch.float64, device=alpha64.device)
        inv_tau = 1.0 / tau
        half_tau = 0.5 * tau

        for i0 in range(0, N, tile_i):
            i1 = min(i0 + tile_i, N)
            dot = torch.mm(self.X_f64[i0:i1], Yj.t())
            if self.metric == "cosine":
                C = torch.clamp(1.0 - dot, min=0.0)
            else:
                d2 = torch.clamp(self.norm2_f64[i0:i1, None] + yn2[None, :] - 2.0 * dot, min=0.0)
                C = torch.sqrt(d2) if self.metric == "l2" else d2
            u = torch.clamp(alpha64[i0:i1, None] - C, min=0.0)
            s_exact += u.sum(dim=0)
            h_u = torch.where(u < tau, 0.5 * u * u * inv_tau, u - half_tau)
            s_smooth += h_u.sum(dim=0)

        sum_alpha = float(alpha64.sum().item())
        if self.problem == "ufl":
            assert self.f_f64 is not None
            fj = self.f_f64[J_idx]
            u_s = s_smooth - fj
            y_star = torch.clamp(u_s / float(gamma), 0.0, 1.0)
            phi_val = float((y_star * u_s - 0.5 * gamma * y_star * y_star).sum().item())
            n_frac = int(((y_star > 0.0) & (y_star < 1.0)).sum().item())
            o_star = None
            phi_o = 0.0
        else:
            assert self.k is not None
            y_star, phi_val, _, _, n_frac = capped_simplex_moreau(s_smooth, self.k, gamma)
            if self.problem == "zoutlier" and self.z > 0:
                o_star, phi_o, _, _, _ = capped_simplex_moreau(alpha64, self.z, gamma_o)
            else:
                o_star = None
                phi_o = 0.0

        g_smooth = sum_alpha - phi_val - phi_o

        act_local = torch.nonzero(y_star > 1e-14, as_tuple=False).squeeze(1)
        cov = torch.zeros(N, dtype=torch.float64, device=alpha64.device)
        if act_local.numel() > 0:
            Y_act = Yj[act_local]
            yn2_act = yn2[act_local]
            w_act = y_star[act_local]
            for i0 in range(0, N, tile_i):
                i1 = min(i0 + tile_i, N)
                dot = torch.mm(self.X_f64[i0:i1], Y_act.t())
                if self.metric == "cosine":
                    C = torch.clamp(1.0 - dot, min=0.0)
                else:
                    d2 = torch.clamp(self.norm2_f64[i0:i1, None] + yn2_act[None, :] - 2.0 * dot, min=0.0)
                    C = torch.sqrt(d2) if self.metric == "l2" else d2
                p = torch.clamp((alpha64[i0:i1, None] - C) * inv_tau, 0.0, 1.0)
                cov[i0:i1] = torch.mv(p, w_act)

        grad = 1.0 - cov
        if o_star is not None:
            grad = grad - o_star

        fj_f64 = self.f_f64[J_idx] if (self.problem == "ufl" and self.f_f64 is not None) else None
        g_exact_J = exact_dual_from_savings_f64(alpha64, s_exact, self.problem, k=self.k, z=self.z, f_f64=fj_f64)
        return {
            "g_smooth": float(g_smooth),
            "g_exact_J": float(g_exact_J),
            "grad": grad,
            "y_star": y_star,
            "s_exact": s_exact,
            "s_smooth": s_smooth,
            "m_act": int(act_local.numel()),
            "n_frac": n_frac,
        }


@torch.no_grad()
def solve_inner_lbfgs(
    oracle: DoubleMoreauOracle,
    alpha_init: torch.Tensor,
    J_idx: torch.Tensor,
    tau: float,
    gamma: float,
    max_iters: int = 80,
    history: int = 12,
    grad_tol: float = 1e-4,
    gamma_o: Optional[float] = None,
    prox_mu: float = 0.0,
    alpha_ref: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Vectorized GPU Two-Loop L-BFGS maximizing g_{tau,gamma}^J(alpha) - (prox_mu/2)||alpha-alpha_ref||^2."""
    x = alpha_init.clone()
    dtype = x.dtype

    res = oracle.eval_value_and_grad(x, J_idx, tau, gamma, gamma_o=gamma_o, prox_mu=prox_mu, alpha_ref=alpha_ref)
    f = -res["g_smooth"]
    g = -res["grad"]  # gradient of minimization objective f = -g_smooth
    best_exact_x = x.clone()
    best_exact_val = res["g_exact_J"]
    best_res = res

    s_hist: List[torch.Tensor] = []
    y_hist: List[torch.Tensor] = []
    rho_hist: List[float] = []

    c1 = 1e-4
    N = x.numel()
    # Natural initial step scale: tau (since diagonal Hessian ~ 1/tau)
    base_h0 = float(tau)

    iters_done = 0
    for it in range(max_iters):
        iters_done = it + 1
        g_norm = float(torch.linalg.norm(g).item())
        if g_norm <= grad_tol * math.sqrt(float(N)):
            break

        # Two-loop recursion
        q = g.clone()
        m = len(s_hist)
        alphas_l = [0.0] * m
        for i in range(m - 1, -1, -1):
            a_i = rho_hist[i] * float(torch.dot(s_hist[i], q).item())
            alphas_l[i] = a_i
            q.add_(y_hist[i], alpha=-a_i)

        if m > 0:
            yy = float(torch.dot(y_hist[-1], y_hist[-1]).item())
            sy = float(torch.dot(s_hist[-1], y_hist[-1]).item())
            h0 = sy / max(yy, 1e-30)
            h0 = min(max(h0, 1e-6 * base_h0), 1e4 * base_h0)
        else:
            # First step: scale by tau so step is bounded ~ O(tau)
            h0 = min(base_h0, float(tau) / max(float(g.abs().max().item()), 1e-12))

        r = q * h0
        for i in range(m):
            b_i = rho_hist[i] * float(torch.dot(y_hist[i], r).item())
            r.add_(s_hist[i], alpha=(alphas_l[i] - b_i))

        d = -r
        gd = float(torch.dot(g, d).item())
        if gd >= 0.0:
            # Reset history on non-descent
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d = -g * min(base_h0, float(tau) / max(float(g.abs().max().item()), 1e-12))
            gd = float(torch.dot(g, d).item())
            if gd >= 0.0:
                break

        # Backtracking Armijo line search
        step = 1.0
        accepted = False
        new_res = res
        new_f = f
        new_g = g
        x_new = x
        for ls in range(12):
            x_try = x + step * d
            res_try = oracle.eval_value_and_grad(x_try, J_idx, tau, gamma, gamma_o=gamma_o, prox_mu=prox_mu, alpha_ref=alpha_ref)
            f_try = -res_try["g_smooth"]
            if res_try["g_exact_J"] > best_exact_val:
                best_exact_val = res_try["g_exact_J"]
                best_exact_x = x_try.clone()
                best_res = res_try
            if f_try <= f + c1 * step * gd + 1e-12 * max(1.0, abs(f)):
                x_new = x_try
                new_res = res_try
                new_f = f_try
                new_g = -res_try["grad"]
                accepted = True
                break
            step *= 0.5

        if not accepted:
            if m > 0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                continue
            break

        sk = x_new - x
        yk = new_g - g
        sy = float(torch.dot(sk, yk).item())
        if sy > 1e-18 * float(torch.dot(sk, sk).item()) * float(torch.dot(yk, yk).item()) ** 0.5 + 1e-30:
            if len(s_hist) >= history:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(sk)
            y_hist.append(yk)
            rho_hist.append(1.0 / sy)

        rel_impr = (f - new_f) / max(1.0, abs(f))
        x = x_new
        f = new_f
        g = new_g
        res = new_res
        if rel_impr < 1e-10 and it >= 8:
            break

    return x, {
        "g_smooth": res["g_smooth"],
        "g_exact_J": res["g_exact_J"],
        "best_exact_J": best_exact_val,
        "best_exact_x": best_exact_x,
        "y_star": res["y_star"],
        "s_exact": res["s_exact"],
        "m_act": res["m_act"],
        "n_frac": res["n_frac"],
        "iters": iters_done,
        "grad_rms": float(torch.linalg.norm(g).item()) / math.sqrt(float(N)),
    }


@torch.no_grad()
def solve_inner_fista(
    oracle: DoubleMoreauOracle,
    alpha_init: torch.Tensor,
    J_idx: torch.Tensor,
    tau: float,
    gamma: float,
    max_iters: int = 80,
    grad_tol: float = 1e-4,
    gamma_o: Optional[float] = None,
    prox_mu: float = 0.0,
    alpha_ref: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Adaptive-Restart Nesterov FISTA with backtracking Lipschitz estimate on g_{tau,gamma}^J."""
    x = alpha_init.clone()
    y = x.clone()
    t = 1.0
    N = x.numel()
    # Initial Lipschitz estimate L ~ 2 / tau + prox_mu
    L = 2.0 / float(tau) + float(prox_mu)

    res = oracle.eval_value_and_grad(x, J_idx, tau, gamma, gamma_o=gamma_o, prox_mu=prox_mu, alpha_ref=alpha_ref)
    best_exact_x = x.clone()
    best_exact_val = res["g_exact_J"]
    iters_done = 0

    for it in range(max_iters):
        iters_done = it + 1
        res_y = oracle.eval_value_and_grad(y, J_idx, tau, gamma, gamma_o=gamma_o, prox_mu=prox_mu, alpha_ref=alpha_ref)
        gy = res_y["grad"]
        fy = -res_y["g_smooth"]
        if res_y["g_exact_J"] > best_exact_val:
            best_exact_val = res_y["g_exact_J"]
            best_exact_x = y.clone()

        g_norm = float(torch.linalg.norm(gy).item())
        if g_norm <= grad_tol * math.sqrt(float(N)):
            x = y
            res = res_y
            break

        # Backtracking line search for local L
        g_norm2 = g_norm * g_norm
        x_next = y
        res_next = res_y
        for _ in range(10):
            x_try = y + (1.0 / L) * gy
            res_try = oracle.eval_value_and_grad(x_try, J_idx, tau, gamma, gamma_o=gamma_o, prox_mu=prox_mu, alpha_ref=alpha_ref)
            f_try = -res_try["g_smooth"]
            if res_try["g_exact_J"] > best_exact_val:
                best_exact_val = res_try["g_exact_J"]
                best_exact_x = x_try.clone()
            # Quadratic upper bound check: f(x_try) <= f(y) - (1/(2L)) ||gy||^2
            if f_try <= fy - (0.5 / L) * g_norm2 + 1e-12 * max(1.0, abs(fy)):
                x_next = x_try
                res_next = res_try
                break
            L *= 2.0
        else:
            x_next = y + (1.0 / L) * gy
            res_next = oracle.eval_value_and_grad(x_next, J_idx, tau, gamma, gamma_o=gamma_o, prox_mu=prox_mu, alpha_ref=alpha_ref)

        # Gentle L decrease
        L = max(L * 0.85, 0.1 / float(tau))

        # O'Donoghue & Candes gradient adaptive restart: if <y - x_next, x_next - x> > 0
        if float(torch.dot(y - x_next, x_next - x).item()) > 0.0:
            t_next = 1.0
            y = x_next.clone()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * (x_next - x)

        x = x_next
        t = t_next
        res = res_next

    return x, {
        "g_smooth": res["g_smooth"],
        "g_exact_J": res["g_exact_J"],
        "best_exact_J": best_exact_val,
        "best_exact_x": best_exact_x,
        "y_star": res["y_star"],
        "s_exact": res["s_exact"],
        "m_act": res["m_act"],
        "n_frac": res["n_frac"],
        "iters": iters_done,
        "grad_rms": float(torch.linalg.norm(res["grad"]).item()) / math.sqrt(float(N)),
    }


# =============================================================================
# 6. Full CertMed Solver (Active-Facility Screening + Homotopy + FP64 Cert)
# =============================================================================

class CertMedSolver:
    """CertMed end-to-end IO-aware GPU dual certification solver."""

    def __init__(self, config: CertMedConfig):
        self.cfg = config

    @torch.no_grad()
    def solve(
        self,
        X_np: np.ndarray,
        f_np: Optional[np.ndarray] = None,
        init_facilities: Optional[np.ndarray] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, object]:
        cfg = self.cfg
        if device is None:
            device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        N, D = X_np.shape
        X_f64, norm2_f64, X_f32, norm2_f32 = prepare_data_gpu(X_np, cfg.metric, device)
        f_f64 = torch.as_tensor(f_np, dtype=torch.float64, device=device).contiguous() if f_np is not None else None
        f_f32 = f_f64.to(torch.float32).contiguous() if f_f64 is not None else None

        # Effective cluster count for scaling
        if cfg.problem == "ufl":
            k_eff = max(8, min(N // 10, 64))
        else:
            assert cfg.k is not None
            k_eff = cfg.k

        # 1. Fast primal warm start (or user-provided facilities, e.g. BanditPAM++ / FasterPAM)
        t_primal0 = time.perf_counter()
        if init_facilities is not None:
            S_best = torch.as_tensor(init_facilities, dtype=torch.long, device=device).unique()
        else:
            S0 = gpu_kmedoids_pp_init(X_f32, norm2_f32, k_eff, cfg.metric, seed=cfg.seed)
            S_best = gpu_cluster_medoid_polish(
                X_f32, norm2_f32, S0, cfg.metric,
                problem=cfg.problem, z=cfg.z, f_f32=f_f32, n_iters=6,
            )
        primal_info = eval_primal_ub_fp64(
            X_f64, norm2_f64, S_best, cfg.metric, cfg.problem, z=cfg.z, f_f64=f_f64
        )
        ub_best = primal_info["ub_fp64"]
        d1 = primal_info["d1"]
        d2 = primal_info["d2"]
        primal_init_s = time.perf_counter() - t_primal0

        # Distance scale (robust median of positive d1)
        pos_d1 = d1[d1 > 0]
        d_scale = float(pos_d1.median().item()) if pos_d1.numel() > 0 else 1.0
        d_scale = max(d_scale, 1e-6)

        # Dual warm start alpha^(0)
        if cfg.problem == "zoutlier" and cfg.z > 0:
            zz = min(cfg.z, N - 1)
            theta_z = float(torch.topk(d1, k=zz + 1, largest=True).values[-1].item())
            alpha = torch.clamp(d1 + 0.15 * (d2 - d1), max=theta_z).to(torch.float32)
        elif cfg.problem == "ufl":
            assert f_f64 is not None
            avg_f = float(f_f64[S_best].mean().item())
            per_pt_f = avg_f / max(1.0, float(N) / max(1, S_best.numel()))
            alpha = (d1 + per_pt_f).to(torch.float32)
        else:
            alpha = (d1 + 0.25 * (d2 - d1)).to(torch.float32)

        # 2. Initial full sweep & active-facility working set J_act
        full_sweeps = 0
        s_full, _ = triton_savings_sweep(
            X_f32, X_f32, norm2_f32, norm2_f32, alpha,
            metric=cfg.metric, tau=0.0, allow_tf32=cfg.allow_tf32,
        )
        full_sweeps += 1
        g_init = exact_dual_from_savings_f64(
            alpha.to(torch.float64), s_full.to(torch.float64),
            cfg.problem, k=cfg.k, z=cfg.z, f_f64=f_f64,
        )
        best_alpha_full = alpha.clone()
        best_g_full = g_init

        if cfg.use_screening and N > max(cfg.init_pool_mult * k_eff, 256):
            init_pool_sz = min(N, min(cfg.max_pool_size, max(cfg.init_pool_mult * k_eff, 256)))
            if cfg.problem == "ufl":
                assert f_f32 is not None
                scores = s_full - f_f32
            else:
                scores = s_full
            top_init = torch.topk(scores, k=init_pool_sz, largest=True).indices
            # P0-2 fix: include nearest-neighbor seeds around initial medoids S_best
            seed_parts = [S_best, top_init]
            if cfg.nn_seed_per_medoid > 0 and S_best.numel() > 0:
                nn_k = min(cfg.nn_seed_per_medoid + 1, N)
                Ys0 = X_f32[S_best]
                yn20 = norm2_f32[S_best]
                # Find closest points to each medoid in tiles over S_best
                nn_list = []
                for b0 in range(0, S_best.numel(), 256):
                    b1 = min(b0 + 256, S_best.numel())
                    dot_b = torch.mm(Ys0[b0:b1], X_f32.t())
                    if cfg.metric == "cosine":
                        cb = torch.clamp(1.0 - dot_b, min=0.0)
                    else:
                        cb = torch.clamp(yn20[b0:b1, None] + norm2_f32[None, :] - 2.0 * dot_b, min=0.0)
                    nn_list.append(torch.topk(cb, k=nn_k, dim=1, largest=False).indices.reshape(-1))
                seed_parts.append(torch.cat(nn_list))
            J_act = torch.cat(seed_parts).unique()
        else:
            J_act = torch.arange(N, dtype=torch.long, device=device)

        # Track column inactivity age for P0-2 lazy pruning
        col_inactive_age = torch.zeros(N, dtype=torch.int32, device=device)

        # Optionally polish primal once with initial candidate pool
        if init_facilities is None and cfg.problem != "ufl":
            S_pol = gpu_fast_swap_polish(
                X_f32, norm2_f32, S_best, J_act[:min(J_act.numel(), 2048)],
                cfg.metric, problem=cfg.problem, z=cfg.z, f_f32=f_f32, max_swaps=10,
            )
            p_pol = eval_primal_ub_fp64(X_f64, norm2_f64, S_pol, cfg.metric, cfg.problem, z=cfg.z, f_f64=f_f64)
            if p_pol["ub_fp64"] < ub_best:
                ub_best = p_pol["ub_fp64"]
                S_best = S_pol
        elif init_facilities is None and cfg.problem == "ufl":
            S_pol = gpu_fast_swap_polish(
                X_f32, norm2_f32, S_best, J_act[:min(J_act.numel(), 2048)],
                cfg.metric, problem="ufl", f_f32=f_f32, max_swaps=30,
            )
            p_pol = eval_primal_ub_fp64(X_f64, norm2_f64, S_pol, cfg.metric, "ufl", f_f64=f_f64)
            if p_pol["ub_fp64"] < ub_best:
                ub_best = p_pol["ub_fp64"]
                S_best = S_pol

        oracle = DoubleMoreauOracle(
            X_f32, norm2_f32, X_f64, norm2_f64,
            metric=cfg.metric, problem=cfg.problem, k=cfg.k, z=cfg.z,
            f_f32=f_f32, f_f64=f_f64,
            allow_tf32=cfg.allow_tf32, use_fp64=cfg.use_fp64_inner,
        )
        if cfg.use_fp64_inner:
            alpha = alpha.to(torch.float64)
            best_alpha_full = alpha.clone()

        tau = cfg.tau_init_rel * d_scale
        tau_min = cfg.tau_min_rel * d_scale
        ratio_nk = max(1.0, float(N) / max(1, k_eff))

        trace: List[Dict[str, object]] = []
        converged_reason = "max_outer_rounds"

        for r in range(1, cfg.max_outer_rounds + 1):
            t_r0 = time.perf_counter()
            gamma = cfg.gamma_scale_factor * ratio_nk * tau
            gamma_o = tau
            # P0-2: proximal dual stabilization around best full-certified alpha (decays as violations shrink)
            alpha_ref = best_alpha_full.clone() if cfg.prox_mu > 0.0 else None
            cur_prox_mu = cfg.prox_mu / max(1.0, d_scale) if cfg.prox_mu > 0.0 else 0.0

            if cfg.inner_solver == "lbfgs":
                alpha, inner_info = solve_inner_lbfgs(
                    oracle, alpha, J_act, tau, gamma,
                    max_iters=cfg.inner_iters_per_stage,
                    history=cfg.lbfgs_history,
                    grad_tol=1e-5 if cfg.exact_lp_mode else 5e-4,
                    gamma_o=gamma_o,
                    prox_mu=cur_prox_mu,
                    alpha_ref=alpha_ref,
                )
            elif cfg.inner_solver == "fista":
                alpha, inner_info = solve_inner_fista(
                    oracle, alpha, J_act, tau, gamma,
                    max_iters=cfg.inner_iters_per_stage,
                    grad_tol=1e-5 if cfg.exact_lp_mode else 5e-4,
                    gamma_o=gamma_o,
                    prox_mu=cur_prox_mu,
                    alpha_ref=alpha_ref,
                )
            else:
                raise ValueError(f"Unknown inner_solver: {cfg.inner_solver}")

            # Full-n x n verification & active-facility screening sweep
            alpha_eval_f32 = alpha.to(torch.float32)
            if cfg.use_fp64_inner and N <= 4096:
                cert_tmp = certify_lower_bound_fp64(
                    X_f64, norm2_f64, alpha.to(torch.float64),
                    metric=cfg.metric, problem=cfg.problem, k=cfg.k, z=cfg.z, f_f64=f_f64,
                )
                s_full_f64 = cert_tmp["s_raw_fp64"]
                g_full = cert_tmp["g_raw_fp64"]
                s_full_f32 = s_full_f64.to(torch.float32)
                full_sweeps += 1
            else:
                s_full_f32, _ = triton_savings_sweep(
                    X_f32, X_f32, norm2_f32, norm2_f32, alpha_eval_f32,
                    metric=cfg.metric, tau=0.0, allow_tf32=cfg.allow_tf32,
                )
                full_sweeps += 1
                g_full = exact_dual_from_savings_f64(
                    alpha.to(torch.float64), s_full_f32.to(torch.float64),
                    cfg.problem, k=cfg.k, z=cfg.z, f_f64=f_f64,
                )

            if g_full > best_g_full:
                best_g_full = g_full
                best_alpha_full = alpha.clone()

            # Active-facility screening + P0-2 lazy pruning
            n_viol = 0
            n_added = 0
            if cfg.use_screening and J_act.numel() < N:
                # Update inactivity age for current columns in J_act
                y_act_cur = inner_info["y_star"]
                active_in_J = J_act[y_act_cur > 1e-6]
                col_inactive_age[J_act] += 1
                col_inactive_age[active_in_J] = 0
                col_inactive_age[S_best] = 0

                in_J = torch.zeros(N, dtype=torch.bool, device=device)
                in_J[J_act] = True
                outside = ~in_J
                if cfg.problem == "ufl":
                    assert f_f32 is not None
                    margin_out = s_full_f32 - f_f32
                    viol_mask = outside & (margin_out > 1e-6 * d_scale)
                    viol_scores = margin_out
                else:
                    assert cfg.k is not None
                    s_in_J = s_full_f32[J_act]
                    kth_J = float(torch.topk(s_in_J, k=min(cfg.k, s_in_J.numel()), largest=True).values[-1].item())
                    viol_mask = outside & (s_full_f32 > kth_J - 1e-6 * d_scale)
                    viol_scores = s_full_f32 - kth_J

                viol_idx = torch.nonzero(viol_mask, as_tuple=False).squeeze(1)
                n_viol = int(viol_idx.numel())
                add_idx = torch.empty(0, dtype=torch.long, device=device)
                if n_viol > 0:
                    max_add = max(cfg.max_add_per_round_mult * k_eff, 64)
                    if n_viol > max_add:
                        top_loc = torch.topk(viol_scores[viol_idx], k=max_add, largest=True).indices
                        add_idx = viol_idx[top_loc]
                    else:
                        add_idx = viol_idx
                    n_added = int(add_idx.numel())
                    col_inactive_age[add_idx] = 0

                # Lazy pruning of persistently dormant columns (when pool > 4*k_eff)
                if cfg.lazy_prune_rounds > 0 and J_act.numel() > max(4 * k_eff, 256):
                    keep_mask = col_inactive_age[J_act] < cfg.lazy_prune_rounds
                    # Always keep top 2*k_eff savings in J_act
                    s_in_J_cur = (s_full_f32[J_act] - f_f32[J_act]) if (cfg.problem == "ufl" and f_f32 is not None) else s_full_f32[J_act]
                    top_keep = torch.topk(s_in_J_cur, k=min(max(2 * k_eff, 128), J_act.numel()), largest=True).indices
                    keep_mask[top_keep] = True
                    J_act = J_act[keep_mask]

                if n_added > 0:
                    if J_act.numel() + n_added <= cfg.max_pool_size:
                        J_act = torch.cat([J_act, add_idx]).unique()
                    else:
                        combined = torch.cat([J_act, add_idx]).unique()
                        scores_c = (s_full_f32[combined] - f_f32[combined]) if (cfg.problem == "ufl" and f_f32 is not None) else s_full_f32[combined]
                        keep_loc = torch.topk(scores_c, k=min(cfg.max_pool_size, combined.numel()), largest=True).indices
                        J_act = torch.cat([S_best, combined[keep_loc]]).unique()

            # Periodic primal polish from Lagrangian top facilities
            if init_facilities is None and (r in (2, 5, 10) or (n_viol == 0 and r >= 3)):
                if cfg.problem == "ufl":
                    assert f_f32 is not None
                    cand_s = torch.nonzero((s_full_f32 - f_f32) > -0.1 * d_scale, as_tuple=False).squeeze(1)
                    if cand_s.numel() == 0:
                        cand_s = J_act[:min(512, J_act.numel())]
                    S_try = gpu_fast_swap_polish(
                        X_f32, norm2_f32, S_best, cand_s[:min(2048, cand_s.numel())],
                        cfg.metric, problem="ufl", f_f32=f_f32, max_swaps=20,
                    )
                else:
                    assert cfg.k is not None
                    # Candidate swap pool from top savings + active support
                    top_s = torch.topk(s_full_f32, k=min(N, max(4 * cfg.k, 256)), largest=True).indices
                    S_try = gpu_fast_swap_polish(
                        X_f32, norm2_f32, S_best, top_s,
                        cfg.metric, problem=cfg.problem, z=cfg.z, max_swaps=15,
                    )
                    # Also directly evaluate top-k of s_full_f32
                    S_topk = torch.topk(s_full_f32, k=cfg.k, largest=True).indices
                    p_topk = eval_primal_ub_fp64(X_f64, norm2_f64, S_topk, cfg.metric, cfg.problem, z=cfg.z)
                    if p_topk["ub_fp64"] < ub_best:
                        ub_best = p_topk["ub_fp64"]
                        S_best = S_topk
                p_try = eval_primal_ub_fp64(X_f64, norm2_f64, S_try, cfg.metric, cfg.problem, z=cfg.z, f_f64=f_f64)
                if p_try["ub_fp64"] < ub_best:
                    ub_best = p_try["ub_fp64"]
                    S_best = S_try

            rel_gap = (ub_best - best_g_full) / max(1e-12, abs(best_g_full))
            rec = {
                "round": r,
                "tau": float(tau),
                "gamma": float(gamma),
                "pool_size": int(J_act.numel()),
                "m_act": int(inner_info["m_act"]),
                "inner_iters": int(inner_info["iters"]),
                "g_smooth_J": float(inner_info["g_smooth"]),
                "g_exact_J": float(inner_info["g_exact_J"]),
                "g_full": float(g_full),
                "best_g_full": float(best_g_full),
                "ub_best": float(ub_best),
                "rel_gap": float(rel_gap),
                "n_viol": n_viol,
                "n_added": n_added,
                "full_sweeps": full_sweeps,
                "round_s": float(time.perf_counter() - t_r0),
                "elapsed_s": float(time.perf_counter() - t_start),
            }
            trace.append(rec)
            if cfg.verbose:
                print(
                    f"[r={r:02d}] tau={tau:.2e} |J|={J_act.numel():5d} m_act={inner_info['m_act']:4d} "
                    f"viol={n_viol:4d} g_full={g_full:.6f} best_g={best_g_full:.6f} "
                    f"UB={ub_best:.6f} gap={100*rel_gap:.3f}% t={rec['elapsed_s']:.2f}s"
                )

            # Stopping checks
            if not cfg.exact_lp_mode and rel_gap <= cfg.tol_gap and best_g_full > 0:
                converged_reason = "tol_gap_reached"
                break

            if cfg.exact_lp_mode:
                if n_viol == 0 and tau <= tau_min * 1.05 and len(trace) >= 2:
                    prev_g = trace[-2]["best_g_full"]
                    if abs(best_g_full - prev_g) / max(1e-12, abs(best_g_full)) < 1e-7:
                        converged_reason = "exact_lp_converged"
                        break

            # Homotopy schedule: decay tau when screening violations are small or after steady progress
            if n_viol == 0 or n_added <= max(2, k_eff // 4) or r >= 2:
                tau = max(tau_min, tau * cfg.tau_decay)

        # 3. Final Mathematically Airtight Native-FP64 Certification
        cert = certify_lower_bound_fp64(
            X_f64, norm2_f64, best_alpha_full.to(torch.float64),
            metric=cfg.metric, problem=cfg.problem, k=cfg.k, z=cfg.z, f_f64=f_f64,
        )
        final_primal = eval_primal_ub_fp64(
            X_f64, norm2_f64, S_best, cfg.metric, cfg.problem, z=cfg.z, f_f64=f_f64
        )
        ub_fp64 = final_primal["ub_fp64"]
        g_cert_fp64 = cert["g_cert_fp64"]
        g_raw_fp64 = cert["g_raw_fp64"]

        torch.cuda.synchronize(device)
        total_s = time.perf_counter() - t_start
        peak_hbm_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

        cert_gap = (ub_fp64 - g_cert_fp64) / max(1e-12, abs(g_cert_fp64))
        assert g_cert_fp64 <= ub_fp64 + 1e-9 * max(1.0, abs(ub_fp64)), (
            f"SOUNDNESS VIOLATION: g_cert_fp64={g_cert_fp64} > ub_fp64={ub_fp64}"
        )

        return {
            "metric": cfg.metric,
            "problem": cfg.problem,
            "n": N,
            "d": D,
            "k": cfg.k,
            "z": cfg.z,
            "g_cert_fp64": float(g_cert_fp64),
            "g_raw_fp64": float(g_raw_fp64),
            "fp64_rounding_margin": float(cert["rounding_margin"]),
            "fp64_rel_rounding_margin": float(cert["rel_rounding_margin"]),
            "ub_fp64": float(ub_fp64),
            "cert_rel_gap": float(cert_gap),
            "cert_gap_pct": float(100.0 * cert_gap),
            "soundness_ok": bool(g_cert_fp64 <= ub_fp64),
            "total_wall_s": float(total_s),
            "primal_init_s": float(primal_init_s),
            "fp64_cert_s": float(cert["wall_time_s"]),
            "peak_hbm_mb": float(peak_hbm_mb),
            "full_sweeps": int(full_sweeps),
            "oracle_evals": int(oracle.eval_calls),
            "final_pool_size": int(J_act.numel()),
            "converged_reason": converged_reason,
            "n_open_facilities": int(S_best.numel()),
            "trace": trace,
        }
