"""
TropMET Core Library (AR107-06) — v2 (Post-External-Review Surgical Patches Applied)
====================================================================================
Scalable GPU Active-Set Solvers for Metric Nearness (l2 / l1, weighted & incomplete)
and Dense Weighted Correlation Clustering LP Relaxations over O(n^3) Triangle Constraints.

Integrated P0/P1 Upgrades:
  1. Two-Pass Counting-Scatter CSR (ZERO torch.sort/CUB radix sort!) -> 0.54 GB temp VRAM
     at n=16,384 (down from 25.8-51.5 GB OOM), hard cap alpha <= 2.5 at n >= 8192.
  2. Fused Symmetric Triton Min-Plus Tropical GEMM (row-k coalesced outer product, ZERO 3D broadcast)
     with exact FP32 & native A100 FP64 support + optional native CUDA C++ TM=8,TN=8 fallback.
  3. Weight-Aware Theorem 2 Closed-Form Preconditioning:
     - Primal-Dual Mode (l1 / incomplete l2 / CC-LP / weighted l2):
         tau_e = eta * omega / (w_tilde_e * max(deg_A(e), 1)),
         sigma_t = eta / (omega * sum_{e in t} 1/w_tilde_e)
       (exact Pock-Chambolle bound ||Sigma^{1/2} A T^{1/2}||_2 <= eta < 1, zero power iters!)
     - Strongly Convex Dual-FISTA Mode (observed weighted l2, w_e > 0):
         m_t = sum_{e in t} deg_A(e) / w_e^2
       (exact Cauchy-Schwarz bound ||M^{-1/2} A W^{-2} A^T M^{-1/2}||_2 <= 1, zero power iters!)
       with Nesterov momentum + O'Donoghue-Candes adaptive gradient restarts.
     - Outer-round hard reset of ergodic averages & restart anchors on any active-set change.
  4. Theorem 3 Exact Global FP64 Certification + Zero-Big-U Dual Feasibility Damping Cleanup:
     - 10-step O(|A|) multiplicative damping on lam copy ensures z_e <= 0 (missing w_e=0)
       and z_e <= w_e (l1), eliminating big-U dual lower-bound collapse completely!
  5. Same-Oracle, Same-CSR GPU Steelmen (G8):
     - "tropmet_auto": unified dual-mode (Dual-FISTA for observed l2, Weight-Aware PDHG otherwise)
     - "tropmet_pdhg": Weight-Aware Theorem 2 Restarted PDHG
     - "tropmet_dual_fista": Theorem 2 Degree-Preconditioned Dual-FISTA (observed l2)
     - "gpu_paf_pierra": GPU Pierra-Dykstra / GPU-PAF (degree-weighted parallel Dykstra, no momentum)
     - "ruiz_pdhg": 10-Sweep Ruiz Equilibration + Power-Iter Restarted PDHG (cuPDLPx style)
     - "unprecond_pdhg": Uniform scalar step-size PDHG via ||A||_2 power iteration
     - "atomic_pdhg": Same Weight-Aware Theorem 2 PDHG using atomicAdd A^T lam
     - "jacobi_l2": Unpreconditioned GPU Parallel Jacobi/Cimmino (step 1/||A||_2^2)
     - "alm_cg_l2": Primal Edge-Degree-Preconditioned Semismooth-Newton / ALM-CG
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl


def enforce_strict_fp32() -> None:
    """Enforce G12 precision discipline: disable TF32 everywhere."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Zero-Memory-Overhead Edge Indexing & Symmetric Matrix Conversion Kernels
# =============================================================================

@triton.jit
def _vec_to_sym_mat_kernel(
    d_vec_ptr,
    D_ptr,
    N: tl.constexpr,
    stride_row,
    DIAG_VAL,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m > pid_n:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask_n = offs_n < N

    i = offs_m[:, None].to(tl.int64)
    j = offs_n[None, :].to(tl.int64)
    upper = (i < j) & mask_m[:, None] & mask_n[None, :]
    diag = (i == j) & mask_m[:, None] & mask_n[None, :]

    n64 = tl.full([], N, tl.int64)
    e_idx = (i * (2 * n64 - i - 1)) // 2 + (j - i - 1)
    vals = tl.load(d_vec_ptr + e_idx, mask=upper, other=0.0)

    tl.store(D_ptr + i * stride_row + j, vals, mask=upper)
    tl.store(D_ptr + j * stride_row + i, vals, mask=upper)
    if pid_m == pid_n:
        tl.store(D_ptr + i * stride_row + j, DIAG_VAL, mask=diag)


def vec_to_sym_mat(
    d_vec: torch.Tensor,
    n: int,
    diag_val: float = float("inf"),
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty((n, n), device=d_vec.device, dtype=d_vec.dtype)
    BM, BN = 64, 64
    grid = (triton.cdiv(n, BM), triton.cdiv(n, BN))
    _vec_to_sym_mat_kernel[grid](
        d_vec, out, N=n, stride_row=out.stride(0),
        DIAG_VAL=diag_val, BLOCK_M=BM, BLOCK_N=BN, num_warps=4,
    )
    return out


@triton.jit
def _sym_mat_to_vec_kernel(
    D_ptr,
    d_vec_ptr,
    N: tl.constexpr,
    stride_row,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m > pid_n:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask_n = offs_n < N
    i = offs_m[:, None].to(tl.int64)
    j = offs_n[None, :].to(tl.int64)
    upper = (i < j) & mask_m[:, None] & mask_n[None, :]
    n64 = tl.full([], N, tl.int64)
    e_idx = (i * (2 * n64 - i - 1)) // 2 + (j - i - 1)
    vals = tl.load(D_ptr + i * stride_row + j, mask=upper, other=0.0)
    tl.store(d_vec_ptr + e_idx, vals, mask=upper)


def sym_mat_to_vec(D: torch.Tensor) -> torch.Tensor:
    n = D.shape[0]
    if not D.is_cuda:
        iu, ju = torch.triu_indices(n, n, offset=1, device=D.device)
        return D[iu, ju].contiguous()
    E = n * (n - 1) // 2
    d_vec = torch.empty((E,), device=D.device, dtype=D.dtype)
    BM, BN = 64, 64
    grid = (triton.cdiv(n, BM), triton.cdiv(n, BN))
    _sym_mat_to_vec_kernel[grid](
        D, d_vec, N=n, stride_row=D.stride(0), BLOCK_M=BM, BLOCK_N=BN, num_warps=4
    )
    return d_vec


def pair_to_edge_idx(i: torch.Tensor, j: torch.Tensor, n: int) -> torch.Tensor:
    i64 = i.to(torch.int64)
    j64 = j.to(torch.int64)
    u = torch.minimum(i64, j64)
    v = torch.maximum(i64, j64)
    return ((u * (2 * n - u - 1)) // 2 + (v - u - 1)).to(torch.int32)


def edge_idx_to_pair(e: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    e64 = e.to(torch.float64)
    b = 2.0 * n - 1.0
    disc = torch.clamp(b * b - 8.0 * e64, min=0.0)
    i = torch.floor((b - torch.sqrt(disc)) * 0.5).to(torch.int64)
    e_int = e.to(torch.int64)
    row_start = (i * (2 * n - i - 1)) // 2
    i = torch.where(row_start > e_int, i - 1, i)
    row_start = (i * (2 * n - i - 1)) // 2
    row_len = n - 1 - i
    i = torch.where((e_int - row_start) >= row_len, i + 1, i)
    row_start = (i * (2 * n - i - 1)) // 2
    j = i + 1 + (e_int - row_start)
    return i.to(torch.int32), j.to(torch.int32)


# =============================================================================
# 2. Fused Symmetric Triton Min-Plus Tropical GEMM Separation Oracle (Theorem 1)
# =============================================================================

@triton.jit
def _min_plus_sep_kernel(
    D_ptr,
    viol_vec_ptr,
    witness_k_ptr,
    block_max_ptr,
    N: tl.constexpr,
    stride_row,
    grid_n,
    IS_FP64: tl.constexpr,
    WRITE_WITNESS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m > pid_n:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask_n = offs_n < N

    DTYPE = tl.float64 if IS_FP64 else tl.float32
    INF = tl.full([], 1e300, tl.float64) if IS_FP64 else tl.full([], 1e30, tl.float32)

    best_val = tl.full((BLOCK_M, BLOCK_N), INF, dtype=DTYPE)
    if WRITE_WITNESS:
        best_k = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    # Row-k outer product exploiting D = D^T: 100% coalesced 1D loads, ZERO 3D broadcast!
    for k in range(0, N):
        row_ptr = D_ptr + k * stride_row
        a = tl.load(row_ptr + offs_m, mask=mask_m, other=INF)
        b = tl.load(row_ptr + offs_n, mask=mask_n, other=INF)
        cand = a[:, None] + b[None, :]
        if WRITE_WITNESS:
            better = cand < best_val
            best_val = tl.where(better, cand, best_val)
            best_k = tl.where(better, k, best_k)
        else:
            best_val = tl.minimum(best_val, cand)

    i = offs_m[:, None].to(tl.int64)
    j = offs_n[None, :].to(tl.int64)
    upper = (i < j) & mask_m[:, None] & mask_n[None, :]

    d_ij = tl.load(D_ptr + i * stride_row + j, mask=upper, other=0.0)
    viol = tl.where(upper, d_ij - best_val, 0.0)

    bmax = tl.max(viol)
    tl.store(block_max_ptr + pid_m * grid_n + pid_n, bmax)

    if WRITE_WITNESS:
        n64 = tl.full([], N, tl.int64)
        e_idx = (i * (2 * n64 - i - 1)) // 2 + (j - i - 1)
        tl.store(viol_vec_ptr + e_idx, viol, mask=upper)
        tl.store(witness_k_ptr + e_idx, best_k.to(tl.int16), mask=upper)


def triton_min_plus_separation(
    d_vec: torch.Tensor,
    n: int,
    return_witness: bool = True,
    D_buf: Optional[torch.Tensor] = None,
    viol_buf: Optional[torch.Tensor] = None,
    witness_buf: Optional[torch.Tensor] = None,
    block_max_buf: Optional[torch.Tensor] = None,
) -> Tuple[float, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Exact O(n^2)-memory complete triangle separation over all 3*C(n,3) constraints."""
    assert n <= 32767, "int16 witness requires n <= 32767"
    is_fp64 = d_vec.dtype == torch.float64
    inf_val = 1e300 if is_fp64 else 1e30

    D = vec_to_sym_mat(d_vec, n, diag_val=inf_val, out=D_buf)

    BM, BN = 64, 64
    gm = triton.cdiv(n, BM)
    gn = triton.cdiv(n, BN)

    if block_max_buf is None or block_max_buf.numel() < gm * gn or block_max_buf.dtype != d_vec.dtype:
        block_max_buf = torch.zeros((gm * gn,), device=d_vec.device, dtype=d_vec.dtype)
    else:
        block_max_buf.zero_()

    E = n * (n - 1) // 2
    if return_witness:
        if viol_buf is None:
            viol_buf = torch.empty((E,), device=d_vec.device, dtype=d_vec.dtype)
        if witness_buf is None:
            witness_buf = torch.empty((E,), device=d_vec.device, dtype=torch.int16)
        v_ptr, w_ptr = viol_buf, witness_buf
    else:
        v_ptr, w_ptr = block_max_buf, block_max_buf

    _min_plus_sep_kernel[(gm, gn)](
        D, v_ptr, w_ptr, block_max_buf,
        N=n, stride_row=D.stride(0), grid_n=gn,
        IS_FP64=is_fp64, WRITE_WITNESS=return_witness,
        BLOCK_M=BM, BLOCK_N=BN, num_warps=8,
    )
    max_viol = float(block_max_buf.max().item())
    if max_viol < 0.0:
        max_viol = 0.0
    if return_witness:
        return max_viol, viol_buf, witness_buf
    return max_viol, None, None


# =============================================================================
# 3. Two-Pass Counting-Scatter CSR Transpose (Zero Radix Sort OOM!) & SpMV Kernels
# =============================================================================

@triton.jit
def _count_deg_kernel(
    e0_ptr, e1_ptr, e2_ptr, deg_ptr, M, BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    e0 = tl.load(e0_ptr + offs, mask=mask, other=0)
    e1 = tl.load(e1_ptr + offs, mask=mask, other=0)
    e2 = tl.load(e2_ptr + offs, mask=mask, other=0)
    tl.atomic_add(deg_ptr + e0, 1, mask=mask)
    tl.atomic_add(deg_ptr + e1, 1, mask=mask)
    tl.atomic_add(deg_ptr + e2, 1, mask=mask)


@triton.jit
def _scatter_csr_kernel(
    e0_ptr, e1_ptr, e2_ptr, cursor_ptr, csr_val_ptr, M, BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    e0 = tl.load(e0_ptr + offs, mask=mask, other=0)
    e1 = tl.load(e1_ptr + offs, mask=mask, other=0)
    e2 = tl.load(e2_ptr + offs, mask=mask, other=0)

    t32 = offs.to(tl.int32)
    p0 = tl.atomic_add(cursor_ptr + e0, 1, mask=mask)
    p1 = tl.atomic_add(cursor_ptr + e1, 1, mask=mask)
    p2 = tl.atomic_add(cursor_ptr + e2, 1, mask=mask)

    tl.store(csr_val_ptr + p0, (t32 << 1), mask=mask)
    tl.store(csr_val_ptr + p1, (t32 << 1) | 1, mask=mask)
    tl.store(csr_val_ptr + p2, (t32 << 1) | 1, mask=mask)


@triton.jit
def _csr_spmv_normal_kernel(
    normal_edges_ptr,
    csr_ptr,
    csr_val_ptr,
    lam_ptr,
    out_ptr,
    num_normal,
    SIGN_MODE: tl.constexpr,  # 0=signed (A^T lam), 1=abs (|A|^T lam), 2=neg_only (sum_{A_te=-1} lam_t), 3=pos_only (sum_{A_te=+1} lam_t)
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < num_normal
    edges = tl.load(normal_edges_ptr + offs, mask=mask, other=0)
    starts = tl.load(csr_ptr + edges, mask=mask, other=0)
    ends = tl.load(csr_ptr + edges + 1, mask=mask, other=0)

    lens = ends - starts
    max_len = tl.max(lens, axis=0)

    acc = tl.zeros((BLOCK_E,), dtype=lam_ptr.dtype.element_ty)
    for step in range(0, max_len):
        p = starts + step
        active = mask & (p < ends)
        packed = tl.load(csr_val_ptr + p, mask=active, other=0)
        tri_idx = packed >> 1
        is_neg = packed & 1
        val = tl.load(lam_ptr + tri_idx, mask=active, other=0.0)
        if SIGN_MODE == 0:
            term = tl.where(is_neg != 0, -val, val)
        elif SIGN_MODE == 1:
            term = tl.abs(val)
        elif SIGN_MODE == 2:
            term = tl.where(is_neg != 0, val, 0.0)
        else:
            term = tl.where(is_neg == 0, val, 0.0)
        acc += tl.where(active, term, 0.0)

    tl.store(out_ptr + edges, acc, mask=mask)


@triton.jit
def _csr_spmv_hub_kernel(
    hub_edges_ptr,
    csr_ptr,
    csr_val_ptr,
    lam_ptr,
    out_ptr,
    SIGN_MODE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    h_id = tl.program_id(0)
    edge = tl.load(hub_edges_ptr + h_id)
    start = tl.load(csr_ptr + edge)
    end = tl.load(csr_ptr + edge + 1)

    acc = tl.zeros((BLOCK_K,), dtype=lam_ptr.dtype.element_ty)
    offs = tl.arange(0, BLOCK_K)
    for base in range(start, end, BLOCK_K):
        p = base + offs
        active = p < end
        packed = tl.load(csr_val_ptr + p, mask=active, other=0)
        tri_idx = packed >> 1
        is_neg = packed & 1
        val = tl.load(lam_ptr + tri_idx, mask=active, other=0.0)
        if SIGN_MODE == 0:
            term = tl.where(is_neg != 0, -val, val)
        elif SIGN_MODE == 1:
            term = tl.abs(val)
        elif SIGN_MODE == 2:
            term = tl.where(is_neg != 0, val, 0.0)
        else:
            term = tl.where(is_neg == 0, val, 0.0)
        acc += tl.where(active, term, 0.0)

    total = tl.sum(acc, axis=0)
    tl.store(out_ptr + edge, total)


@triton.jit
def _atomic_at_lam_kernel(
    e0_ptr, e1_ptr, e2_ptr, lam_ptr, out_ptr, M, BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    val = tl.load(lam_ptr + offs, mask=mask, other=0.0)
    e0 = tl.load(e0_ptr + offs, mask=mask, other=0)
    e1 = tl.load(e1_ptr + offs, mask=mask, other=0)
    e2 = tl.load(e2_ptr + offs, mask=mask, other=0)
    tl.atomic_add(out_ptr + e0, val, mask=mask)
    tl.atomic_add(out_ptr + e1, -val, mask=mask)
    tl.atomic_add(out_ptr + e2, -val, mask=mask)


@triton.jit
def _apply_A_kernel(
    e0_ptr, e1_ptr, e2_ptr, x_ptr, out_ptr, M, BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    e0 = tl.load(e0_ptr + offs, mask=mask, other=0)
    e1 = tl.load(e1_ptr + offs, mask=mask, other=0)
    e2 = tl.load(e2_ptr + offs, mask=mask, other=0)
    v0 = tl.load(x_ptr + e0, mask=mask, other=0.0)
    v1 = tl.load(x_ptr + e1, mask=mask, other=0.0)
    v2 = tl.load(x_ptr + e2, mask=mask, other=0.0)
    tl.store(out_ptr + offs, v0 - v1 - v2, mask=mask)


@triton.jit
def _tri_sum_edge_vals_kernel(
    e0_ptr, e1_ptr, e2_ptr, x_ptr, out_ptr, M, BLOCK_M: tl.constexpr,
):
    """Compute out[t] = x[e0] + x[e1] + x[e2] for weight-aware sigma_t and Dual-FISTA m_t."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    e0 = tl.load(e0_ptr + offs, mask=mask, other=0)
    e1 = tl.load(e1_ptr + offs, mask=mask, other=0)
    e2 = tl.load(e2_ptr + offs, mask=mask, other=0)
    v0 = tl.load(x_ptr + e0, mask=mask, other=0.0)
    v1 = tl.load(x_ptr + e1, mask=mask, other=0.0)
    v2 = tl.load(x_ptr + e2, mask=mask, other=0.0)
    tl.store(out_ptr + offs, v0 + v1 + v2, mask=mask)


@triton.jit
def _primal_prox_step_kernel(
    d_ptr,
    d_bar_ptr,
    d_avg_ptr,
    at_lam_ptr,
    tau_ptr,
    d0_or_c_ptr,
    w_ptr,
    U_val,
    avg_weight,
    E,
    PROBLEM_TYPE: tl.constexpr,  # 0=l2, 1=l1, 2=cclp
    UNIFORM_TAU: tl.constexpr,
    tau_scalar,
    ACCUM_AVG: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < E

    d_old = tl.load(d_ptr + offs, mask=mask, other=0.0)
    at_l = tl.load(at_lam_ptr + offs, mask=mask, other=0.0)
    if UNIFORM_TAU:
        tau = tau_scalar
    else:
        tau = tl.load(tau_ptr + offs, mask=mask, other=0.0)

    d_tilde = d_old - tau * at_l

    if PROBLEM_TYPE == 0:
        d0 = tl.load(d0_or_c_ptr + offs, mask=mask, other=0.0)
        w2 = tl.load(w_ptr + offs, mask=mask, other=0.0)
        tw2 = tau * w2
        d_new = (tw2 * d0 + d_tilde) / (1.0 + tw2)
    elif PROBLEM_TYPE == 1:
        d0 = tl.load(d0_or_c_ptr + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        diff = d_tilde - d0
        thresh = tau * w
        abs_diff = tl.abs(diff)
        shrunk = tl.maximum(abs_diff - thresh, 0.0)
        sign_d = tl.where(diff >= 0.0, 1.0, -1.0)
        d_new = d0 + sign_d * shrunk
    else:
        c = tl.load(d0_or_c_ptr + offs, mask=mask, other=0.0)
        d_new = d_tilde - tau * c

    d_new = tl.minimum(tl.maximum(d_new, 0.0), U_val)
    d_bar = 2.0 * d_new - d_old

    tl.store(d_ptr + offs, d_new, mask=mask)
    tl.store(d_bar_ptr + offs, d_bar, mask=mask)
    if ACCUM_AVG:
        d_avg = tl.load(d_avg_ptr + offs, mask=mask, other=0.0)
        tl.store(d_avg_ptr + offs, d_avg + avg_weight * d_new, mask=mask)


@triton.jit
def _dual_step_kernel(
    e0_ptr,
    e1_ptr,
    e2_ptr,
    d_bar_ptr,
    lam_ptr,
    lam_avg_ptr,
    sigma_ptr,
    sigma_scalar,
    avg_weight,
    M,
    UNIFORM_SIGMA: tl.constexpr,
    ACCUM_AVG: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M

    e0 = tl.load(e0_ptr + offs, mask=mask, other=0)
    e1 = tl.load(e1_ptr + offs, mask=mask, other=0)
    e2 = tl.load(e2_ptr + offs, mask=mask, other=0)

    v0 = tl.load(d_bar_ptr + e0, mask=mask, other=0.0)
    v1 = tl.load(d_bar_ptr + e1, mask=mask, other=0.0)
    v2 = tl.load(d_bar_ptr + e2, mask=mask, other=0.0)
    res = v0 - v1 - v2

    if UNIFORM_SIGMA:
        sig = sigma_scalar
    else:
        sig = tl.load(sigma_ptr + offs, mask=mask, other=0.0)

    lam_old = tl.load(lam_ptr + offs, mask=mask, other=0.0)
    lam_new = tl.maximum(lam_old + sig * res, 0.0)
    tl.store(lam_ptr + offs, lam_new, mask=mask)

    if ACCUM_AVG:
        lam_avg = tl.load(lam_avg_ptr + offs, mask=mask, other=0.0)
        tl.store(lam_avg_ptr + offs, lam_avg + avg_weight * lam_new, mask=mask)


@dataclass
class ActiveSetCSR:
    """Compact GPU active-set representation built via O(E) Two-Pass Counting-Scatter."""
    n: int
    E: int
    tri_i: torch.Tensor
    tri_j: torch.Tensor
    tri_k: torch.Tensor
    keys: torch.Tensor
    e0: torch.Tensor
    e1: torch.Tensor
    e2: torch.Tensor
    deg: torch.Tensor
    csr_ptr: torch.Tensor
    csr_val: torch.Tensor
    normal_edges: torch.Tensor
    med_edges: torch.Tensor
    hub_edges: torch.Tensor
    hub_thresh: int = 64
    build_time_s: float = 0.0

    @property
    def m(self) -> int:
        return int(self.e0.numel())

    @property
    def max_deg(self) -> int:
        return int(self.deg.max().item()) if self.m > 0 else 0

    def apply_A(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.m,), device=x.device, dtype=x.dtype)
        if self.m == 0:
            return out
        BM = 256
        _apply_A_kernel[(triton.cdiv(self.m, BM),)](
            self.e0, self.e1, self.e2, x, out, self.m, BLOCK_M=BM, num_warps=4
        )
        return out

    def sum_edge_vals_per_tri(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.m,), device=x.device, dtype=x.dtype)
        if self.m == 0:
            return out
        BM = 256
        _tri_sum_edge_vals_kernel[(triton.cdiv(self.m, BM),)](
            self.e0, self.e1, self.e2, x, out, self.m, BLOCK_M=BM, num_warps=4
        )
        return out

    def apply_AT(
        self,
        lam: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        use_atomic: bool = False,
        sign_mode: int = 0,
    ) -> torch.Tensor:
        if out is None:
            out = torch.zeros((self.E,), device=lam.device, dtype=lam.dtype)
        else:
            out.zero_()
        if self.m == 0:
            return out

        if use_atomic and sign_mode == 0:
            BM = 256
            _atomic_at_lam_kernel[(triton.cdiv(self.m, BM),)](
                self.e0, self.e1, self.e2, lam, out, self.m, BLOCK_M=BM, num_warps=4
            )
            return out

        nn = int(self.normal_edges.numel())
        if nn > 0:
            BE = 256
            _csr_spmv_normal_kernel[(triton.cdiv(nn, BE),)](
                self.normal_edges, self.csr_ptr, self.csr_val, lam, out, nn,
                SIGN_MODE=sign_mode, BLOCK_E=BE, num_warps=4,
            )
        nm = int(self.med_edges.numel())
        if nm > 0:
            BE = 128
            _csr_spmv_normal_kernel[(triton.cdiv(nm, BE),)](
                self.med_edges, self.csr_ptr, self.csr_val, lam, out, nm,
                SIGN_MODE=sign_mode, BLOCK_E=BE, num_warps=4,
            )
        nh = int(self.hub_edges.numel())
        if nh > 0:
            _csr_spmv_hub_kernel[(nh,)](
                self.hub_edges, self.csr_ptr, self.csr_val, lam, out,
                SIGN_MODE=sign_mode, BLOCK_K=256, num_warps=8,
            )
        return out


def build_active_set_csr(
    tri_i: torch.Tensor,
    tri_j: torch.Tensor,
    tri_k: torch.Tensor,
    n: int,
    hub_thresh: int = 64,
    keys: Optional[torch.Tensor] = None,
) -> ActiveSetCSR:
    """
    Build hub-aware two-tier CSR transpose using O(E) Two-Pass Counting-Scatter.
    ZERO torch.sort / CUB radix sort! Temp VRAM at n=16,384 is 0.54 GB (vs 25.8-51.5 GB radix sort).
    """
    t0 = time.perf_counter()
    device = tri_i.device
    E = n * (n - 1) // 2
    m = int(tri_i.numel())

    if keys is None:
        keys = (
            (tri_i.to(torch.int64) << 32)
            | (tri_j.to(torch.int64) << 16)
            | tri_k.to(torch.int64)
        )

    if m == 0:
        empty_i32 = torch.empty((0,), device=device, dtype=torch.int32)
        deg = torch.zeros((E,), device=device, dtype=torch.int32)
        csr_ptr = torch.zeros((E + 1,), device=device, dtype=torch.int32)
        return ActiveSetCSR(
            n=n, E=E, tri_i=tri_i, tri_j=tri_j, tri_k=tri_k, keys=keys,
            e0=empty_i32, e1=empty_i32, e2=empty_i32, deg=deg,
            csr_ptr=csr_ptr, csr_val=empty_i32,
            normal_edges=empty_i32, med_edges=empty_i32, hub_edges=empty_i32,
            hub_thresh=hub_thresh, build_time_s=0.0,
        )

    e0 = pair_to_edge_idx(tri_i, tri_j, n)
    e1 = pair_to_edge_idx(tri_i, tri_k, n)
    e2 = pair_to_edge_idx(tri_k, tri_j, n)

    # Pass 1: Count degrees into deg[E] (int32)
    deg = torch.zeros((E,), device=device, dtype=torch.int32)
    BM = 256
    grid = (triton.cdiv(m, BM),)
    _count_deg_kernel[grid](e0, e1, e2, deg, m, BLOCK_M=BM, num_warps=4)

    # Exclusive prefix sum -> csr_ptr[E+1]
    csr_ptr = torch.empty((E + 1,), device=device, dtype=torch.int32)
    csr_ptr[0] = 0
    torch.cumsum(deg, dim=0, out=csr_ptr[1:])

    # Pass 2: Counting-scatter into csr_val[3m] using 0.54 GB write_cursor[E]
    write_cursor = csr_ptr[:-1].clone()
    csr_val = torch.empty((3 * m,), device=device, dtype=torch.int32)
    _scatter_csr_kernel[grid](e0, e1, e2, write_cursor, csr_val, m, BLOCK_M=BM, num_warps=4)
    del write_cursor

    # 3-tier degree bucketing eliminates max_len padding waste inside normal warps!
    normal_edges = torch.nonzero((deg > 0) & (deg <= 8), as_tuple=False).squeeze(1).to(torch.int32)
    med_edges = torch.nonzero((deg > 8) & (deg <= hub_thresh), as_tuple=False).squeeze(1).to(torch.int32)
    hub_edges = torch.nonzero(deg > hub_thresh, as_tuple=False).squeeze(1).to(torch.int32)

    dt = time.perf_counter() - t0
    return ActiveSetCSR(
        n=n, E=E, tri_i=tri_i, tri_j=tri_j, tri_k=tri_k, keys=keys,
        e0=e0, e1=e1, e2=e2, deg=deg,
        csr_ptr=csr_ptr, csr_val=csr_val,
        normal_edges=normal_edges, med_edges=med_edges, hub_edges=hub_edges,
        hub_thresh=hub_thresh, build_time_s=dt,
    )


def estimate_spectral_norm_A(
    act: ActiveSetCSR,
    dr: Optional[torch.Tensor] = None,
    dc: Optional[torch.Tensor] = None,
    n_iters: int = 18,
) -> float:
    """Power iteration for ||D_r A_A D_c||_2 in FP32."""
    if act.m == 0:
        return 1.0
    device = act.e0.device
    v = torch.ones((act.m,), device=device, dtype=torch.float32)
    v /= torch.linalg.norm(v)
    at_v = torch.empty((act.E,), device=device, dtype=torch.float32)
    a_atv = torch.empty((act.m,), device=device, dtype=torch.float32)
    lam_max = 1.0
    for _ in range(n_iters):
        vv = v * dr if dr is not None else v
        act.apply_AT(vv, out=at_v)
        if dc is not None:
            at_v.mul_(dc)
            at_v.mul_(dc)
        nrm_at = float(torch.linalg.norm(at_v).item())
        if nrm_at <= 1e-12:
            return 1.0
        act.apply_A(at_v, out=a_atv)
        if dr is not None:
            a_atv.mul_(dr)
        lam_max = float(torch.dot(v, a_atv).item())
        nrm = float(torch.linalg.norm(a_atv).item())
        if nrm <= 1e-12:
            break
        v = a_atv / nrm
    return math.sqrt(max(lam_max, 1e-6))


def ruiz_equilibrate_A(act: ActiveSetCSR, n_sweeps: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    10-sweep Ruiz L_inf equilibration on A_A (cuPDLP/cuPDLPx standard G8 steelman).
    Returns diagonal scalings (dr[m], dc[E]) such that D_r A D_c is equilibrated.
    """
    device = act.e0.device
    dr = torch.ones((act.m,), device=device, dtype=torch.float32)
    dc = torch.ones((act.E,), device=device, dtype=torch.float32)
    if act.m == 0:
        return dr, dc

    col_max = torch.empty((act.E,), device=device, dtype=torch.float32)
    for _ in range(n_sweeps):
        # Row L_inf norm: max(|A_te| * dr_t * dc_e) = dr_t * max(dc[e0], dc[e1], dc[e2])
        r_inf = dr * torch.maximum(torch.maximum(dc[act.e0], dc[act.e1]), dc[act.e2])
        dr /= torch.sqrt(torch.clamp(r_inf, min=1e-6))
        # Col L_inf norm approximated cleanly via scatter_reduce(amax) on dr
        col_max.zero_()
        col_max.scatter_reduce_(0, act.e0.to(torch.int64), dr, reduce="amax", include_self=True)
        col_max.scatter_reduce_(0, act.e1.to(torch.int64), dr, reduce="amax", include_self=True)
        col_max.scatter_reduce_(0, act.e2.to(torch.int64), dr, reduce="amax", include_self=True)
        c_inf = dc * col_max
        mask = c_inf > 1e-12
        dc = torch.where(mask, dc / torch.sqrt(torch.clamp(c_inf, min=1e-6)), dc)
    return dr, dc


def cupdlpx_equilibrate_A(
    act: ActiveSetCSR,
    variant: str = "ruiz_pc_p1",
    n_sweeps: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Non-trivial cuPDLPx-style equilibration for {-1,0,+1} triangle incidence matrices A_A:
      - "ruiz_pc_p1": 10-sweep L_inf Ruiz followed by Pock-Chambolle alpha=1 (Applegate et al. PDLP /
        cuPDLPx default): dc_e = deg(e)^{-1/2}, dr_t = 3^{-1/2} -> tau_e ~ 1/deg(e), sigma_t ~ 1/3.
      - "ruiz_pc_p05": 10-sweep L_inf Ruiz followed by symmetric p=0.5 column scaling:
        dc_e = deg(e)^{-1/4}, dr_t = 3^{-1/2} -> tau_e ~ 1/sqrt(deg(e)), uniform sigma_t.
      - "l2_ruiz": 10-sweep iterative L_2 Ruiz equilibration (r_2(t) = ||(D_r A D_c)_{t,:}||_2,
        c_2(e) = ||(D_r A D_c)_{:,e}||_2), strictly non-trivial on {-1,0,+1} matrices.
    """
    device = act.e0.device
    if act.m == 0:
        return (
            torch.ones((0,), device=device, dtype=torch.float32),
            torch.ones((act.E,), device=device, dtype=torch.float32),
        )

    if variant == "l2_ruiz":
        dr = torch.ones((act.m,), device=device, dtype=torch.float32)
        dc = torch.ones((act.E,), device=device, dtype=torch.float32)
        col_sq = torch.empty((act.E,), device=device, dtype=torch.float32)
        e0_64 = act.e0.to(torch.int64)
        e1_64 = act.e1.to(torch.int64)
        e2_64 = act.e2.to(torch.int64)
        for _ in range(n_sweeps):
            r2 = dr * torch.sqrt(dc[act.e0] ** 2 + dc[act.e1] ** 2 + dc[act.e2] ** 2)
            dr = dr / torch.sqrt(torch.clamp(r2, min=1e-6))
            col_sq.zero_()
            dr2 = dr * dr
            col_sq.scatter_add_(0, e0_64, dr2)
            col_sq.scatter_add_(0, e1_64, dr2)
            col_sq.scatter_add_(0, e2_64, dr2)
            c2 = dc * torch.sqrt(col_sq)
            mask = c2 > 1e-12
            dc = torch.where(mask, dc / torch.sqrt(torch.clamp(c2, min=1e-6)), dc)
        return dr, dc

    # Standard cuPDLPx: 10-sweep L_inf Ruiz followed by Pock-Chambolle diagonal scaling
    dr, dc = ruiz_equilibrate_A(act, n_sweeps=n_sweeps)
    deg_f = torch.clamp(act.deg.to(torch.float32), min=1.0)
    if variant == "ruiz_pc_p1":
        # Pock-Chambolle alpha=1: dc_e = (sum_t |A_te|)^{-1/2} = deg(e)^{-1/2}, dr_t = 3^{-1/2}
        dc = dc / torch.sqrt(deg_f)
        dr = dr / math.sqrt(3.0)
    elif variant == "ruiz_pc_p05":
        # Symmetric p=0.5 column scaling + uniform row scaling
        dc = dc / torch.pow(deg_f, 0.25)
        dr = dr / math.sqrt(3.0)
    else:
        raise ValueError(f"Unknown cupdlpx_equilibrate_A variant: {variant}")
    return dr, dc


# =============================================================================
# 4. Theorem 3 Exact FP64 Certification + Zero-Big-U Dual Feasibility Cleanup
# =============================================================================

@dataclass
class ProblemData:
    n: int
    problem_type: str  # "l2", "l1", "cclp"
    d0: Optional[torch.Tensor] = None
    w: Optional[torch.Tensor] = None
    c: Optional[torch.Tensor] = None
    c_const: float = 0.0
    U: float = 1.0

    @property
    def E(self) -> int:
        return self.n * (self.n - 1) // 2

    @property
    def type_code(self) -> int:
        return {"l2": 0, "l1": 1, "cclp": 2}[self.problem_type]

    @property
    def has_missing_edges(self) -> bool:
        if self.w is None:
            return False
        return bool((self.w <= 0.0).any().item())


def eval_primal_obj(prob: ProblemData, d: torch.Tensor) -> float:
    d64 = d.to(torch.float64)
    if prob.problem_type == "l2":
        d0 = prob.d0.to(torch.float64)
        w = prob.w.to(torch.float64)
        diff = d64 - d0
        return float((0.5 * (w * w) * (diff * diff)).sum().item())
    elif prob.problem_type == "l1":
        d0 = prob.d0.to(torch.float64)
        w = prob.w.to(torch.float64)
        return float((w * torch.abs(d64 - d0)).sum().item())
    elif prob.problem_type == "cclp":
        c = prob.c.to(torch.float64)
        return float(prob.c_const + (c * d64).sum().item())
    else:
        raise ValueError(f"Unknown problem_type: {prob.problem_type}")


def eval_fenchel_dual_from_at_lam(prob: ProblemData, at_lam: torch.Tensor) -> float:
    """Exact global Fenchel dual lower bound g(lam_A) <= p* in native FP64."""
    z = -at_lam.to(torch.float64)
    U = float(prob.U)
    if prob.problem_type == "l2":
        d0 = prob.d0.to(torch.float64)
        w = prob.w.to(torch.float64)
        w2 = w * w
        pos = w2 > 0.0
        safe_w2 = torch.where(pos, w2, torch.ones_like(w2))
        d_star = torch.clamp(d0 + z / safe_w2, 0.0, U)
        f_star_pos = z * d_star - 0.5 * w2 * (d_star - d0) ** 2
        f_star_zero = U * torch.clamp(z, min=0.0)
        f_star = torch.where(pos, f_star_pos, f_star_zero)
        return float((-f_star).sum().item())
    elif prob.problem_type == "l1":
        d0 = prob.d0.to(torch.float64)
        w = prob.w.to(torch.float64)
        v0 = -w * d0
        v1 = z * d0
        v2 = z * U - w * (U - d0)
        f_star = torch.maximum(torch.maximum(v0, v1), v2)
        return float((-f_star).sum().item())
    elif prob.problem_type == "cclp":
        c = prob.c.to(torch.float64)
        return float(prob.c_const - torch.clamp(z - c, min=0.0).sum().item())
    else:
        raise ValueError(f"Unknown problem_type: {prob.problem_type}")


def dual_feasibility_damping_cleanup(
    prob: ProblemData,
    act: ActiveSetCSR,
    lam: torch.Tensor,
    n_sweeps: int = 10,
) -> torch.Tensor:
    """
    Patch 2 (P0): O(|A|) multiplicative dual feasibility cleanup eliminating big-U dual collapse!
    Ensures z_e = P_e - N_e <= b_e globally without mutating solver's working lam:
      - Missing edges (w_e == 0) in l2/l1: b_e = 0.0  -> f_e*(z_e) = 0 (independent of U!)
      - Observed edges in l1:              b_e = w_e  -> f_e*(z_e) independent of U!
    Since lam_clean >= 0 is always reduced multiplicatively, g(lam_clean) is 100% globally valid.
    """
    if act.m == 0 or prob.problem_type == "cclp":
        return lam.to(torch.float64)
    if prob.problem_type == "l2" and not prob.has_missing_edges:
        return lam.to(torch.float64)

    lam_c = torch.clamp(lam.to(torch.float64), min=0.0).clone()
    w64 = prob.w.to(torch.float64)

    if prob.problem_type == "l2":
        # Only missing edges (w_e == 0) need z_e <= 0
        constrained = w64 <= 0.0
        b_cap = torch.zeros_like(w64)
    else:  # l1: every edge needs z_e <= w_e (which is 0 for missing edges)
        constrained = torch.ones_like(w64, dtype=torch.bool)
        b_cap = w64

    P_e = torch.empty((prob.E,), device=lam_c.device, dtype=torch.float64)
    N_e = torch.empty((prob.E,), device=lam_c.device, dtype=torch.float64)
    e1_64 = act.e1.to(torch.int64)
    e2_64 = act.e2.to(torch.int64)

    for _ in range(n_sweeps):
        # P_e = sum_{A_te = -1} lam_t (sign_mode=2), N_e = sum_{A_te = +1} lam_t (sign_mode=3)
        act.apply_AT(lam_c, out=P_e, sign_mode=2)
        act.apply_AT(lam_c, out=N_e, sign_mode=3)
        excess = P_e - (N_e + b_cap)
        viol = constrained & (excess > 1e-12) & (P_e > 1e-18)
        if not bool(viol.any().item()):
            break
        gamma = torch.where(
            viol,
            torch.clamp((N_e + b_cap) / torch.clamp(P_e, min=1e-18), 0.0, 1.0),
            torch.ones_like(P_e),
        )
        # Scale down every triangle where e1 or e2 is violating
        scale = torch.minimum(gamma[e1_64], gamma[e2_64])
        lam_c.mul_(scale)

    return lam_c


def eval_best_dual_lb_fp64(prob: ProblemData, act: Optional[ActiveSetCSR], lam: Optional[torch.Tensor]) -> float:
    """Evaluate exact global Fenchel dual LB, taking max over raw lam and damped lam_clean."""
    if act is None or lam is None or act.m == 0:
        zero_at = torch.zeros((prob.E,), device=(prob.d0 if prob.d0 is not None else prob.c).device, dtype=torch.float64)
        return eval_fenchel_dual_from_at_lam(prob, zero_at)

    lam64 = torch.clamp(lam.to(torch.float64), min=0.0)
    g_raw = eval_fenchel_dual_from_at_lam(prob, act.apply_AT(lam64, use_atomic=False))
    if prob.problem_type == "l1" or (prob.problem_type == "l2" and prob.has_missing_edges):
        lam_clean = dual_feasibility_damping_cleanup(prob, act, lam64, n_sweeps=10)
        g_clean = eval_fenchel_dual_from_at_lam(prob, act.apply_AT(lam_clean, use_atomic=False))
        return max(g_raw, g_clean)
    return g_raw


def strict_feasibility_lift(prob: ProblemData, d: torch.Tensor, delta: float) -> torch.Tensor:
    d64 = torch.clamp(d.to(torch.float64), 0.0, float(prob.U))
    if delta <= 0.0:
        return d64
    U = float(prob.U)
    if prob.problem_type == "cclp":
        return (d64 + delta) / (1.0 + delta)
    max_d = float(d64.max().item())
    if max_d + delta <= U:
        return d64 + delta
    return U * (d64 + delta) / (U + delta)


def local_apsp_feasibility_lift(prob: ProblemData, d: torch.Tensor, max_passes: int = 8) -> torch.Tensor:
    """
    Patch 2 (P0): Local Tropical-Closure Feasibility Lift for M_n (l1/l2).
    Instead of perturbing all E edges by +delta (which adds O(E * delta) l1 cost when p* is small),
    iteratively clips ONLY violated long edges d_ij <- min(d_ij, min_k(d_ik + d_kj)) via FP64
    Tropical GEMM, leaving 99.9%+ non-violated edges untouched, followed by a residual uniform lift
    only if any floating-point residual remains, guaranteeing delta_lifted_fp64 == 0.0 strictly.
    """
    d_loc = torch.clamp(d.to(torch.float64), 0.0, float(prob.U)).clone()
    for _ in range(max_passes):
        delta_loc, viol_loc, _ = triton_min_plus_separation(d_loc, prob.n, return_witness=True)
        if delta_loc <= 0.0:
            return d_loc
        d_loc = torch.clamp(d_loc - torch.clamp(viol_loc, min=0.0), 0.0, float(prob.U))
    delta_rem, _, _ = triton_min_plus_separation(d_loc, prob.n, return_witness=False)
    if delta_rem > 0.0:
        d_loc = strict_feasibility_lift(prob, d_loc, delta_rem)
    return d_loc


def certify_solution_fp64(
    prob: ProblemData,
    d: torch.Tensor,
    act: Optional[ActiveSetCSR],
    lam: Optional[torch.Tensor],
    verify_lifted: bool = True,
    use_local_lift: bool = True,
) -> Dict[str, float]:
    d64 = torch.clamp(d.to(torch.float64), 0.0, float(prob.U))
    delta_raw, _, _ = triton_min_plus_separation(d64, prob.n, return_witness=False)
    p_raw = eval_primal_obj(prob, d64)

    d_unif = strict_feasibility_lift(prob, d64, delta_raw)
    p_unif = eval_primal_obj(prob, d_unif)
    d_lifted = d_unif
    p_lifted = p_unif

    if use_local_lift and delta_raw > 0.0 and prob.problem_type in ("l1", "l2") and prob.n <= 8192:
        d_loc = local_apsp_feasibility_lift(prob, d64, max_passes=8)
        p_loc = eval_primal_obj(prob, d_loc)
        if p_loc < p_lifted:
            d_lifted = d_loc
            p_lifted = p_loc

    delta_lifted = 0.0
    if verify_lifted and delta_raw > 0.0:
        delta_lifted, _, _ = triton_min_plus_separation(d_lifted, prob.n, return_witness=False)

    dual_lb = eval_best_dual_lb_fp64(prob, act, lam)
    abs_gap = max(0.0, p_lifted - dual_lb)
    denom = max(1.0, abs(dual_lb), abs(p_lifted))
    rel_gap = abs_gap / denom

    return {
        "primal_raw": p_raw,
        "primal_lifted": p_lifted,
        "primal_lifted_uniform": p_unif,
        "dual_lb": dual_lb,
        "abs_gap": abs_gap,
        "rel_gap": rel_gap,
        "delta_raw_fp64": delta_raw,
        "delta_lifted_fp64": delta_lifted,
    }


# =============================================================================
# 5. TropMET Main Solver & Same-Oracle GPU Steelman Engines
# =============================================================================

@dataclass
class TropMETConfig:
    tol_gap: float = 1e-4
    tol_feas: float = 1e-5
    max_outer_rounds: int = 80
    inner_iters_base: int = 200
    inner_iters_max: int = 600
    max_time_s: float = 300.0
    alpha_max: float = 2.5          # Patch 1: strict working-set cap <= 2.5*E for n>=8192
    alpha_forget_trigger: float = 1.2
    max_add_ratio: float = 0.15
    admit_frac: float = 0.05
    forget_slack: float = 1e-5
    eta: float = 0.99
    restart_check_every: int = 25
    hub_thresh: int = 64
    # Unified & steelman modes:
    # "tropmet" (= auto dual-mode: Dual-FISTA on observed l2, Weight-Aware PDHG on l1/missing-l2/cclp)
    # "tropmet_pdhg" (Weight-Aware Theorem 2 Restarted PDHG everywhere)
    # "tropmet_dual_fista" (Theorem 2 Dual-FISTA on observed l2)
    # "gpu_paf_pierra" (Degree-weighted GPU Pierra-Dykstra / GPU-PAF without momentum)
    # "ruiz_pdhg" (10-Sweep Ruiz Equilibration + Power-Iter Restarted PDHG)
    # "unprecond_pdhg" (Uniform scalar step-size PDHG via ||A||_2 power iteration)
    # "atomic_pdhg" (Same Weight-Aware Theorem 2 PDHG with atomicAdd A^T lam)
    # "jacobi_l2" (Unpreconditioned GPU Parallel Jacobi/Cimmino)
    # "alm_cg_l2" (Primal Edge-Degree-Preconditioned Semismooth-Newton / ALM-CG)
    mode: str = "tropmet"
    use_restarts: bool = True
    use_forgetting: bool = True
    fp64_polish: bool = True
    fp64_polish_rounds: int = 12
    fp64_polish_inner: int = 250
    fp64_support_prune: bool = True  # Patch 1: polish only on support {lam>0} + newly violated
    verbose: bool = False


def _initial_omega(prob: ProblemData) -> float:
    if prob.problem_type == "cclp":
        c_scale = float(prob.c.abs().mean().item())
        return 1.0 / max(c_scale, 1e-3)
    elif prob.problem_type == "l2":
        # With weight-aware scaling s_e = w_tilde_e, tau*w^2 = omega*w/deg -> omega ~ 1/median(w)
        w_pos = prob.w[prob.w > 0]
        w_med = float(w_pos.median().item()) if w_pos.numel() > 0 else 1.0
        return 1.0 / max(w_med, 1e-3)
    else:  # l1: with s_e = w_tilde_e, tau*w = omega/deg -> omega ~ median(d0)
        d_scale = float(prob.d0.abs().median().item()) if prob.d0 is not None else 1.0
        return max(d_scale, 1e-2)


def _initial_d(prob: ProblemData, dtype: torch.dtype) -> torch.Tensor:
    if prob.problem_type in ("l2", "l1"):
        d = torch.clamp(prob.d0.to(dtype), 0.0, float(prob.U)).clone()
        if prob.has_missing_edges:
            obs = prob.w > 0.0
            if bool(obs.any().item()):
                # Set missing edges to max(d_obs) so d_miss + d_miss >= d_obs (zero fake 2-hop violations!)
                obs_max = float(d[obs].max().item())
                d = torch.where(obs, d, torch.full_like(d, min(float(prob.U), obs_max)))
        return d
    c = prob.c.to(dtype)
    return torch.where(c > 0, torch.zeros_like(c), torch.where(c < 0, torch.ones_like(c), torch.full_like(c, 0.5)))


def _compute_w_tilde(prob: ProblemData, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Patch 2: w_tilde_e = w_e for w_e > 0, median(w_obs) for missing w_e == 0."""
    if prob.problem_type == "cclp" or prob.w is None:
        return None
    w = prob.w.to(dtype)
    pos = w > 0.0
    if bool(pos.all().item()):
        return w
    med = float(w[pos].median().item()) if bool(pos.any().item()) else 1.0
    return torch.where(pos, w, torch.full_like(w, max(med, 1e-3)))


def _update_active_set(
    act: Optional[ActiveSetCSR],
    lam: Optional[torch.Tensor],
    d: torch.Tensor,
    viol_vec: torch.Tensor,
    witness_k: torch.Tensor,
    max_viol: float,
    prob: ProblemData,
    cfg: TropMETConfig,
    tol_feas_cur: float,
    support_only_prune: bool = False,
    allow_forget: bool = True,
) -> Tuple[ActiveSetCSR, torch.Tensor, int, int]:
    device = d.device
    n = prob.n
    E = prob.E
    cap_total = max(1000, int(cfg.alpha_max * E))
    max_add = max(512, int(cfg.max_add_ratio * E))

    n_forgotten = 0
    if act is not None and act.m > 0:
        if support_only_prune:
            keep = lam > 0.0
            n_forgotten = int((~keep).sum().item())
            if n_forgotten > 0:
                cur_i, cur_j, cur_k = act.tri_i[keep], act.tri_j[keep], act.tri_k[keep]
                cur_keys, cur_lam = act.keys[keep], lam[keep]
            else:
                cur_i, cur_j, cur_k, cur_keys, cur_lam = act.tri_i, act.tri_j, act.tri_k, act.keys, lam
        elif allow_forget and cfg.use_forgetting and (act.m > int(cfg.alpha_forget_trigger * E) or act.m > int(0.8 * cap_total)):
            res = act.apply_A(d)
            # True PAF forgetting (Sonthalia & Gilbert): drop any triangle with lam == 0
            # that is not currently violated! Crucial on CC-LP where 0-0-0=0 triangles are tight.
            keep = (lam > 0.0) | (res > max(1e-5, tol_feas_cur))
            if int(keep.sum().item()) > int(0.88 * cap_total):
                lam_thr = 1e-5 * float(lam.max().item()) if lam.numel() > 0 else 0.0
                keep = (lam > lam_thr) | (res > max(1e-4, tol_feas_cur))
            n_forgotten = int((~keep).sum().item())
            if n_forgotten > 0:
                cur_i, cur_j, cur_k = act.tri_i[keep], act.tri_j[keep], act.tri_k[keep]
                cur_keys, cur_lam = act.keys[keep], lam[keep]
            else:
                cur_i, cur_j, cur_k, cur_keys, cur_lam = act.tri_i, act.tri_j, act.tri_k, act.keys, lam
        else:
            cur_i, cur_j, cur_k, cur_keys, cur_lam = act.tri_i, act.tri_j, act.tri_k, act.keys, lam
    else:
        cur_i = torch.empty((0,), device=device, dtype=torch.int16)
        cur_j = torch.empty((0,), device=device, dtype=torch.int16)
        cur_k = torch.empty((0,), device=device, dtype=torch.int16)
        cur_keys = torch.empty((0,), device=device, dtype=torch.int64)
        cur_lam = torch.empty((0,), device=device, dtype=d.dtype)

    room = max(0, cap_total - int(cur_keys.numel()))
    budget = min(max_add, room)
    n_added = 0

    if budget > 0 and max_viol > tol_feas_cur * 0.25:
        thresh = max(tol_feas_cur * 0.25, cfg.admit_frac * max_viol)
        cand_edges = torch.nonzero(viol_vec > thresh, as_tuple=False).squeeze(1)
        if cand_edges.numel() == 0:
            cand_edges = torch.nonzero(viol_vec > tol_feas_cur * 0.1, as_tuple=False).squeeze(1)

        if cand_edges.numel() > budget:
            cand_viols = viol_vec[cand_edges]
            _, top_idx = torch.topk(cand_viols, k=budget, largest=True, sorted=False)
            cand_edges = cand_edges[top_idx]

        if cand_edges.numel() > 0:
            new_i32, new_j32 = edge_idx_to_pair(cand_edges, n)
            new_k_u16 = witness_k[cand_edges]
            new_i_u16 = new_i32.to(torch.int16)
            new_j_u16 = new_j32.to(torch.int16)
            new_keys = (
                (new_i32.to(torch.int64) << 32)
                | (new_j32.to(torch.int64) << 16)
                | new_k_u16.to(torch.int64)
            )

            if cur_keys.numel() > 0:
                sorted_cur, _ = torch.sort(cur_keys)
                pos = torch.searchsorted(sorted_cur, new_keys)
                pos_clamped = torch.clamp(pos, max=sorted_cur.numel() - 1)
                is_dup = (pos < sorted_cur.numel()) & (sorted_cur[pos_clamped] == new_keys)
                fresh = ~is_dup
                new_i_u16, new_j_u16, new_k_u16, new_keys = (
                    new_i_u16[fresh], new_j_u16[fresh], new_k_u16[fresh], new_keys[fresh]
                )

            n_added = int(new_keys.numel())
            if n_added > 0:
                cur_i = torch.cat([cur_i, new_i_u16], dim=0)
                cur_j = torch.cat([cur_j, new_j_u16], dim=0)
                cur_k = torch.cat([cur_k, new_k_u16], dim=0)
                cur_keys = torch.cat([cur_keys, new_keys], dim=0)
                cur_lam = torch.cat(
                    [cur_lam, torch.zeros((n_added,), device=device, dtype=d.dtype)],
                    dim=0,
                )

    if act is not None and n_added == 0 and n_forgotten == 0:
        return act, cur_lam, 0, 0

    new_act = build_active_set_csr(cur_i, cur_j, cur_k, n, hub_thresh=cfg.hub_thresh, keys=cur_keys)
    return new_act, cur_lam, n_added, n_forgotten


def _run_pdhg_inner(
    prob: ProblemData,
    act: ActiveSetCSR,
    d: torch.Tensor,
    lam: torch.Tensor,
    omega: float,
    n_iters: int,
    cfg: TropMETConfig,
    engine_mode: str,
    d0_or_c: torch.Tensor,
    w_param: torch.Tensor,
    w_tilde: Optional[torch.Tensor],
    tol_act_feas: float,
    tol_act_gap: float,
) -> Tuple[torch.Tensor, torch.Tensor, float, int, int]:
    """
    Inner PDHG engine with hard-reset anchors on every outer call:
      - "tropmet_pdhg": Weight-Aware Theorem 2 closed-form (tau_e, sigma_t) + atomic-free CSR
      - "atomic_pdhg": Same Weight-Aware Theorem 2 with atomicAdd A^T lam
      - "ruiz_pdhg": 10-Sweep Ruiz equilibration + power iteration (cuPDLPx style)
      - "unprecond_pdhg": Uniform scalar step sizes via ||A||_2 power iteration
    """
    device = d.device
    dtype = d.dtype
    E = prob.E
    M = act.m
    if M == 0:
        return d, lam, omega, 0, 0

    use_atomic = engine_mode == "atomic_pdhg"
    unprecond = engine_mode == "unprecond_pdhg"
    use_ruiz = engine_mode == "ruiz_pdhg"
    use_cupdlpx = engine_mode in ("cupdlpx_ruiz_pc_p1", "cupdlpx_ruiz_pc_p05", "cupdlpx_l2_ruiz")
    use_thm2_p1 = engine_mode == "tropmet_pdhg_p1"
    U_val = float(prob.U)
    prob_code = prob.type_code

    # Compute diagonal step-size vectors (tau_base, sigma_base) so tau = omega * tau_base, sigma = sigma_base / omega
    uniform_sigma = True
    sigma_vec = torch.empty((1,), device=device, dtype=dtype)
    tau_vec = torch.empty((1,), device=device, dtype=dtype)
    tau_scalar = 0.0
    sigma_scalar = 0.0

    if unprecond:
        norm_A = estimate_spectral_norm_A(act, n_iters=18)
        tau_base_scalar = cfg.eta / norm_A
        sigma_base_scalar = cfg.eta / norm_A
        tau_scalar = omega * tau_base_scalar
        sigma_scalar = sigma_base_scalar / omega
        dp_weight = None
        dd_weight = None
    elif use_ruiz:
        dr, dc = ruiz_equilibrate_A(act, n_sweeps=10)
        norm_scaled = estimate_spectral_norm_A(act, dr=dr, dc=dc, n_iters=15)
        tau_base = (cfg.eta / norm_scaled) * (dc.to(dtype) ** 2)
        sigma_base = (cfg.eta / norm_scaled) * (dr.to(dtype) ** 2)
        tau_vec = omega * tau_base
        sigma_vec = sigma_base / omega
        uniform_sigma = False
        dp_weight = 1.0 / torch.clamp(tau_base, min=1e-12)
        dd_weight = 1.0 / torch.clamp(sigma_base, min=1e-12)
    elif use_cupdlpx:
        variant = engine_mode[len("cupdlpx_"):]
        dr, dc = cupdlpx_equilibrate_A(act, variant=variant, n_sweeps=10)
        norm_scaled = estimate_spectral_norm_A(act, dr=dr, dc=dc, n_iters=15)
        tau_base = (cfg.eta / norm_scaled) * (dc.to(dtype) ** 2)
        sigma_base = (cfg.eta / norm_scaled) * (dr.to(dtype) ** 2)
        tau_vec = omega * tau_base
        sigma_vec = sigma_base / omega
        uniform_sigma = False
        dp_weight = 1.0 / torch.clamp(tau_base, min=1e-12)
        dd_weight = 1.0 / torch.clamp(sigma_base, min=1e-12)
    else:
        # Weight-Aware Theorem 2 closed-form preconditioning (zero power iterations!)
        deg_f = torch.clamp(act.deg.to(dtype), min=1.0)
        if w_tilde is not None:
            inv_w = 1.0 / torch.clamp(w_tilde, min=1e-6)
            tau_base = cfg.eta * inv_w / deg_f
            sum_inv_w = act.sum_edge_vals_per_tri(inv_w)
            sigma_base = cfg.eta / torch.clamp(sum_inv_w, min=1e-12)
            tau_vec = omega * tau_base
            sigma_vec = sigma_base / omega
            uniform_sigma = False
            dp_weight = deg_f * w_tilde
            dd_weight = sum_inv_w
        else:
            if use_thm2_p1:
                # Theorem 2(a) closed-form p=1 (zero power iterations!):
                # tau_e = eta*omega/max(deg_e, 1), sigma_t = eta/(3*omega) -> ||Sigma^{1/2} A T^{1/2}||_2 <= eta < 1
                tau_base = cfg.eta / deg_f
                sigma_base = torch.full((M,), cfg.eta / 3.0, device=device, dtype=dtype)
                tau_vec = omega * tau_base
                sigma_vec = sigma_base / omega
                uniform_sigma = False
                dp_weight = deg_f
                dd_weight = torch.full((M,), 3.0, device=device, dtype=dtype)
            else:
                # Theorem 2(b) symmetric p=1/2 closed-form (zero power iterations!):
                # tau_e = eta*omega/sqrt(deg_e), sigma_t = eta/(omega * sum_{e in t} sqrt(deg_e))
                sqrt_deg = torch.sqrt(deg_f)
                tau_base = cfg.eta / sqrt_deg
                sum_sqrt_deg = act.sum_edge_vals_per_tri(sqrt_deg)
                sigma_base = cfg.eta / torch.clamp(sum_sqrt_deg, min=1e-12)
                tau_vec = omega * tau_base
                sigma_vec = sigma_base / omega
                uniform_sigma = False
                dp_weight = sqrt_deg
                dd_weight = sum_sqrt_deg

    # Patch 2: Hard-reset anchors at start of every outer round (Reflected Halpern PDHG, cuPDLPx Alg. 1)
    d_bar = d.clone()
    at_lam = torch.zeros((E,), device=device, dtype=dtype)
    d_anchor = d.clone()
    lam_anchor = lam.clone()
    lam_old = lam.clone()
    d_prev_step = d.clone()
    lam_prev_step = lam.clone()
    k_halpern = 0
    restarts = 0
    last_score = float("inf")
    prev_check_score = float("inf")
    check_every = max(60, cfg.restart_check_every)
    reflect_gamma = 1.6  # cuPDLPx reflection parameter in (1, 2)
    omega_init_ref = _initial_omega(prob)
    omega_lo = (0.2 if prob.problem_type == "cclp" else 0.05) * omega_init_ref
    omega_hi = (5.0 if prob.problem_type == "cclp" else 20.0) * omega_init_ref

    BE, BM = 256, 256
    grid_e = (triton.cdiv(E, BE),)
    grid_m = (triton.cdiv(M, BM),)

    iters_done = 0
    for it in range(1, n_iters + 1):
        iters_done = it
        k_halpern += 1
        lam_old.copy_(lam)
        act.apply_AT(lam, out=at_lam, use_atomic=use_atomic)

        _primal_prox_step_kernel[grid_e](
            d, d_bar, d_anchor, at_lam, tau_vec, d0_or_c, w_param,
            U_val, 0.0, E,
            PROBLEM_TYPE=prob_code,
            UNIFORM_TAU=unprecond,
            tau_scalar=tau_scalar,
            ACCUM_AVG=False,
            BLOCK_E=BE,
            num_warps=4,
        )

        _dual_step_kernel[grid_m](
            act.e0, act.e1, act.e2, d_bar, lam, lam_anchor,
            sigma_vec, sigma_scalar, 0.0, M,
            UNIFORM_SIGMA=uniform_sigma,
            ACCUM_AVG=False,
            BLOCK_M=BM,
            num_warps=4,
        )
        # Note: (d, lam) now hold strictly feasible T(z^k) = (d_hat in [0, U], lam_hat >= 0)!

        restarted_this_step = False
        if cfg.use_restarts and (it % check_every == 0 or it == n_iters):
            res_cur = act.apply_A(d)
            v_cur = float(torch.clamp(res_cur, min=0.0).max().item())

            step_p = float(torch.linalg.norm(d - d_prev_step).item()) / max(1.0, float(torch.linalg.norm(d).item()))
            step_d = float(torch.linalg.norm(lam - lam_prev_step).item()) / max(1.0, float(torch.linalg.norm(lam).item()))
            d_prev_step.copy_(d)
            lam_prev_step.copy_(lam)

            at_cur = act.apply_AT(lam, use_atomic=False)
            g_raw = eval_fenchel_dual_from_at_lam(prob, at_cur)
            p_cur = eval_primal_obj(prob, d)
            gap_raw = abs(p_cur - g_raw) / max(1.0, abs(g_raw), abs(p_cur))

            if v_cur <= tol_act_feas and (
                gap_raw <= tol_act_gap
                or (
                    (prob.problem_type == "l1" or prob.has_missing_edges)
                    and step_p <= min(1e-3, tol_act_gap * 0.2)
                    and step_d <= min(1e-3, tol_act_gap * 0.2)
                )
            ):
                if gap_raw <= tol_act_gap:
                    break
                g_exact = eval_best_dual_lb_fp64(prob, act, lam)
                gap_exact = abs(p_cur - g_exact) / max(1.0, abs(g_exact), abs(p_cur))
                if gap_exact <= tol_act_gap:
                    break

            best_score = max(v_cur, min(gap_raw, max(step_p, step_d)))

            do_restart = False
            if last_score == float("inf"):
                last_score = best_score
            else:
                if best_score <= 0.2 * last_score:
                    do_restart = True
                elif best_score <= 0.8 * last_score and best_score > prev_check_score and k_halpern >= 120:
                    do_restart = True
                elif k_halpern >= max(240, int(0.36 * it)):
                    do_restart = True

            prev_check_score = best_score

            if do_restart and it < n_iters:
                restarts += 1
                restarted_this_step = True
                dp_vec = d - d_anchor
                dl_vec = lam - lam_anchor
                if unprecond:
                    dp = float(torch.linalg.norm(dp_vec).item())
                    dl = float(torch.linalg.norm(dl_vec).item())
                else:
                    dp = math.sqrt(max(0.0, float((dp_weight * dp_vec * dp_vec).sum().item())))
                    if dd_weight is not None:
                        dl = math.sqrt(max(0.0, float((dd_weight * dl_vec * dl_vec).sum().item())))
                    else:
                        dl = math.sqrt(max(0.0, float((3.0 * dl_vec * dl_vec).sum().item())))

                if dp > 1e-12 and dl > 1e-12:
                    omega_target = min(max(dp / dl, omega_lo), omega_hi)
                    alpha_w = 0.25 if prob.problem_type == "cclp" else 0.4
                    omega = math.exp((1.0 - alpha_w) * math.log(omega) + alpha_w * math.log(omega_target))
                    omega = min(max(omega, omega_lo), omega_hi)
                    if unprecond:
                        tau_scalar = omega * tau_base_scalar
                        sigma_scalar = sigma_base_scalar / omega
                    elif uniform_sigma:
                        tau_vec = omega * tau_base
                        sigma_scalar = sigma_base_scalar / omega
                    else:
                        tau_vec = omega * tau_base
                        sigma_vec = sigma_base / omega

                d_anchor.copy_(d)
                lam_anchor.copy_(lam)
                k_halpern = 0
                last_score = best_score
                prev_check_score = best_score

        # Reflected Halpern update (cuPDLPx Alg. 1): only on non-terminal, non-restart steps
        if cfg.use_restarts and it < n_iters and not restarted_this_step:
            w_h = k_halpern / (k_halpern + 1.0)
            w_0 = 1.0 / (k_halpern + 1.0)
            # d_ref = (2 - gamma) * d_hat + (gamma - 1) * d_bar
            d.mul_(w_h * (2.0 - reflect_gamma)).add_(d_bar, alpha=w_h * (reflect_gamma - 1.0)).add_(d_anchor, alpha=w_0)
            # lam_ref = gamma * lam_hat + (1 - gamma) * lam_old
            lam.mul_(w_h * reflect_gamma).add_(lam_old, alpha=w_h * (1.0 - reflect_gamma)).add_(lam_anchor, alpha=w_0)

    return d, lam, omega, iters_done, restarts


def _run_dual_fista_or_pierra_l2_inner(
    prob: ProblemData,
    act: ActiveSetCSR,
    d: torch.Tensor,
    lam: torch.Tensor,
    n_iters: int,
    tol_act_feas: float,
    tol_act_gap: float,
    use_momentum: bool = True,
    check_every: int = 40,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    Patch 3 (P0): Theorem 2 Edge-Degree-Preconditioned Dual-FISTA (use_momentum=True)
    and Degree-Weighted GPU Pierra-Dykstra / GPU-PAF (use_momentum=False).

    Exact closed-form preconditioner:
        m_t = sum_{e in t} deg_A(e) / w_e^2
    Guarantees ||M^{-1/2} (A W^{-2} A^T) M^{-1/2}||_2 <= 1 unconditionally with zero power iterations!
    Zero per-iteration host syncs: adaptive O'Donoghue-Candes restart runs 100% on GPU tensors.
    """
    assert prob.problem_type == "l2" and not prob.has_missing_edges
    if act.m == 0:
        return d, lam, 0, 0

    device = d.device
    dtype = d.dtype
    U_val = float(prob.U)
    d0 = prob.d0.to(dtype)
    inv_w2 = 1.0 / (prob.w.to(dtype) ** 2)

    deg_inv_w2 = torch.clamp(act.deg.to(dtype), min=1.0) * inv_w2
    m_t = act.sum_edge_vals_per_tri(deg_inv_w2)
    step_t = 1.0 / torch.clamp(m_t, min=1e-12)

    y = lam.clone()
    lam_prev = lam.clone()
    at_y = torch.zeros((prob.E,), device=device, dtype=dtype)
    res = torch.empty((act.m,), device=device, dtype=dtype)

    t_fista = torch.ones((), device=device, dtype=dtype)
    one_t = torch.ones((), device=device, dtype=dtype)
    zero_t = torch.zeros((), device=device, dtype=dtype)
    restarts_gpu = torch.zeros((), device=device, dtype=torch.int64)
    iters_done = 0

    for it in range(1, n_iters + 1):
        iters_done = it
        act.apply_AT(y, out=at_y, use_atomic=False)
        d = torch.clamp(d0 - at_y * inv_w2, 0.0, U_val)

        act.apply_A(d, out=res)
        lam_new = torch.clamp(y + step_t * res, min=0.0)

        if use_momentum:
            diff_step = lam_new - lam_prev
            grad_dir = y - lam_new
            # Zero-sync GPU-side adaptive gradient restart!
            restart_mask = (m_t * grad_dir * diff_step).sum() > 0.0
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_fista * t_fista))
            beta = torch.where(restart_mask, zero_t, (t_fista - 1.0) / t_next)
            t_fista = torch.where(restart_mask, one_t, t_next)
            restarts_gpu = restarts_gpu + restart_mask.to(torch.int64)
            y = lam_new + beta * diff_step
            lam_prev.copy_(lam_new)
        else:
            y.copy_(lam_new)
            lam_prev.copy_(lam_new)

        if it % check_every == 0 or it == n_iters:
            act.apply_AT(lam_prev, out=at_y, use_atomic=False)
            d = torch.clamp(d0 - at_y * inv_w2, 0.0, U_val)
            act.apply_A(d, out=res)
            v_max = float(torch.clamp(res, min=0.0).max().item())
            if v_max <= tol_act_feas:
                g_val = eval_fenchel_dual_from_at_lam(prob, at_y)
                p_val = eval_primal_obj(prob, d)
                gap_val = abs(p_val - g_val) / max(1.0, abs(g_val), abs(p_val))
                if gap_val <= tol_act_gap:
                    break

    return d, lam_prev, iters_done, int(restarts_gpu.item())


def _run_jacobi_l2_inner(
    prob: ProblemData,
    act: ActiveSetCSR,
    d: torch.Tensor,
    lam: torch.Tensor,
    n_iters: int,
    tol_act_feas: float,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Unpreconditioned GPU Parallel Jacobi / Cimmino (uniform step 1/||A||_2^2)."""
    assert prob.problem_type == "l2"
    if act.m == 0:
        return d, lam, 0
    norm_A = estimate_spectral_norm_A(act, n_iters=15)
    w2 = prob.w.to(d.dtype) ** 2
    U_val = float(prob.U)
    step = 0.99 / max(norm_A * norm_A, 3.0)

    if not prob.has_missing_edges:
        inv_w2 = 1.0 / w2
        w2_min = float(w2.min().item())
        dual_step = 0.99 * w2_min / max(norm_A * norm_A, 3.0)
        d0 = prob.d0.to(d.dtype)
        at_lam = torch.zeros_like(d)
        res = torch.empty((act.m,), device=d.device, dtype=d.dtype)
        for it in range(1, n_iters + 1):
            act.apply_AT(lam, out=at_lam)
            d = torch.clamp(d0 - at_lam * inv_w2, 0.0, U_val)
            act.apply_A(d, out=res)
            lam = torch.clamp(lam + dual_step * res, min=0.0)
            if it % 25 == 0 and float(torch.clamp(res, min=0.0).max().item()) <= tol_act_feas:
                return d, lam, it
        return d, lam, n_iters
    else:
        at_res = torch.zeros_like(d)
        res = torch.empty((act.m,), device=d.device, dtype=d.dtype)
        for it in range(1, n_iters + 1):
            act.apply_A(d, out=res)
            v = torch.clamp(res, min=0.0)
            if it % 25 == 0 and float(v.max().item()) <= tol_act_feas:
                return d, lam, it
            act.apply_AT(v, out=at_res)
            d = torch.clamp(d - step * at_res, 0.0, U_val)
        return d, lam, n_iters


def _run_alm_cg_l2_inner(
    prob: ProblemData,
    act: ActiveSetCSR,
    d: torch.Tensor,
    lam: torch.Tensor,
    rho: float,
    n_alm_steps: int,
    cg_iters: int,
    tol_act_feas: float,
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    """Primal Edge-Degree-Preconditioned Semismooth-Newton / ALM-CG ablation on l2."""
    assert prob.problem_type == "l2"
    if act.m == 0:
        return d, lam, rho, 0
    dtype = d.dtype
    d0 = prob.d0.to(dtype)
    w2 = (prob.w.to(dtype)) ** 2
    U_val = float(prob.U)
    deg_f = act.deg.to(dtype)

    res = torch.empty((act.m,), device=d.device, dtype=dtype)
    at_tmp = torch.empty((prob.E,), device=d.device, dtype=dtype)
    total_cg = 0

    for _ in range(n_alm_steps):
        for _ in range(4):
            act.apply_A(d, out=res)
            u = lam + rho * res
            active_mask = (u > 0.0).to(dtype)
            act.apply_AT(u * active_mask, out=at_tmp)
            grad = w2 * (d - d0) + at_tmp
            free = ~(((d <= 0.0) & (grad > 0.0)) | ((d >= U_val) & (grad < 0.0)))
            grad = torch.where(free, grad, torch.zeros_like(grad))
            g_norm = float(torch.linalg.norm(grad).item())
            if g_norm <= 1e-6 * max(1.0, float(torch.linalg.norm(d0).item())):
                break

            inv_M = 1.0 / (w2 + rho * deg_f + 1e-6)
            inv_M = torch.where(free, inv_M, torch.zeros_like(inv_M))

            p = torch.zeros_like(d)
            r = -grad
            z = inv_M * r
            q = z.clone()
            rz = float(torch.dot(r, z).item())
            if rz <= 1e-24:
                break
            for _ in range(cg_iters):
                total_cg += 1
                act.apply_A(q, out=res)
                act.apply_AT(res * active_mask, out=at_tmp)
                Hq = w2 * q + rho * at_tmp
                Hq = torch.where(free, Hq, torch.zeros_like(Hq))
                qHq = float(torch.dot(q, Hq).item())
                if qHq <= 1e-20:
                    break
                alpha = rz / qHq
                p.add_(q, alpha=alpha)
                r.sub_(Hq, alpha=alpha)
                if float(torch.linalg.norm(r).item()) <= 1e-2 * g_norm:
                    break
                z = inv_M * r
                rz_new = float(torch.dot(r, z).item())
                if rz_new <= 1e-24:
                    break
                q = z + (rz_new / rz) * q
                rz = rz_new

            def _alm_val(d_try: torch.Tensor) -> float:
                r_try = act.apply_A(d_try)
                u_try = torch.clamp(lam + rho * r_try, min=0.0)
                return float(
                    (0.5 * w2 * (d_try - d0) ** 2).sum().item()
                    + (0.5 / rho) * (u_try * u_try).sum().item()
                )

            f0 = _alm_val(d)
            step_ls = 1.0
            for _ in range(8):
                d_try = torch.clamp(d + step_ls * p, 0.0, U_val)
                if _alm_val(d_try) <= f0 + 1e-12:
                    d = d_try
                    break
                step_ls *= 0.5

        act.apply_A(d, out=res)
        lam = torch.clamp(lam + rho * res, min=0.0)
        if float(torch.clamp(res, min=0.0).max().item()) <= tol_act_feas:
            break
        rho = min(rho * 2.0, 1e4)

    return d, lam, rho, total_cg


def _resolve_engine_mode(prob: ProblemData, requested_mode: str, init_viol_frac: float = 1.0) -> str:
    """Data-driven unified dual-mode router for TropMET:
    - Sparse/localized hub regime on observed l2 (init_viol_frac < 0.15): Theorem 2 Dual-FISTA
    - Dense / incomplete / l1 / CC-LP regime: Weight-Aware Theorem 2 Reflected Halpern PDHG.
    """
    if requested_mode == "tropmet":
        if prob.problem_type == "l2" and not prob.has_missing_edges and init_viol_frac < 0.15:
            return "tropmet_dual_fista"
        return "tropmet_pdhg"
    return requested_mode


def solve_tropmet(
    prob: ProblemData,
    cfg: Optional[TropMETConfig] = None,
) -> Dict[str, object]:
    """
    Main TropMET solver entrypoint (also runs all same-oracle GPU steelman modes).
    Enforces strict FP32 (allow_tf32=False) bulk + native A100 FP64 certification & polish.
    """
    enforce_strict_fp32()
    if cfg is None:
        cfg = TropMETConfig()

    engine_mode = _resolve_engine_mode(prob, cfg.mode, init_viol_frac=1.0)
    auto_route = (cfg.mode == "tropmet")
    device = (prob.d0 if prob.d0 is not None else prob.c).device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    n = prob.n
    E = prob.E
    d = _initial_d(prob, torch.float32)
    lam: Optional[torch.Tensor] = None
    act: Optional[ActiveSetCSR] = None

    if prob.problem_type == "l2":
        d0_or_c_32 = prob.d0.to(torch.float32)
        w_param_32 = (prob.w.to(torch.float32)) ** 2
    elif prob.problem_type == "l1":
        d0_or_c_32 = prob.d0.to(torch.float32)
        w_param_32 = prob.w.to(torch.float32)
    else:
        d0_or_c_32 = prob.c.to(torch.float32)
        w_param_32 = torch.empty((1,), device=device, dtype=torch.float32)

    w_tilde_32 = _compute_w_tilde(prob, torch.float32)

    D_buf_32 = torch.empty((n, n), device=device, dtype=torch.float32)
    viol_buf_32 = torch.empty((E,), device=device, dtype=torch.float32)
    witness_buf_u16 = torch.empty((E,), device=device, dtype=torch.int16)

    omega = _initial_omega(prob)
    rho_alm = 1.0

    t_oracle = 0.0
    t_csr = 0.0
    t_inner = 0.0
    total_inner_iters = 0
    total_restarts = 0
    peak_active = 0
    peak_max_deg = 0
    history: List[Dict[str, float]] = []

    converged = False
    rounds_run = 0
    zero_viol_shortcircuit = False

    # --- Phase 1: Strict FP32 Bulk Active-Set Outer Loop ---
    # Never chase <1e-5 precision inside FP32; hand off cleanly to native A100 FP64 polish!
    fp32_feas_target = max(cfg.tol_feas, 1e-4) if cfg.fp64_polish else cfg.tol_feas
    fp32_gap_target = max(cfg.tol_gap, 5e-4) if cfg.fp64_polish else cfg.tol_gap
    best_fp32_gap = float("inf")
    stale_fp32_rounds = 0

    for r in range(cfg.max_outer_rounds):
        rounds_run = r + 1
        if time.perf_counter() - t_start > cfg.max_time_s:
            break

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        max_viol, viol_vec, witness_k = triton_min_plus_separation(
            d, n, return_witness=True,
            D_buf=D_buf_32, viol_buf=viol_buf_32, witness_buf=witness_buf_u16,
        )
        if r == 0 and auto_route:
            viol_frac = float((viol_vec > max(cfg.tol_feas, 1e-4)).float().mean().item())
            engine_mode = _resolve_engine_mode(prob, "tropmet", init_viol_frac=viol_frac)
        torch.cuda.synchronize(device)
        t_oracle += time.perf_counter() - t0

        # A4 fix: If initial observed metric-repair matrix is already metric (zero violations at r=0),
        # preserve exact FP64 prob.d0 directly instead of introducing FP32 truncation noise (8.39e6 * 2e-8).
        if r == 0 and act is None and prob.problem_type in ("l2", "l1") and not prob.has_missing_edges and max_viol <= 1e-5:
            d0_exact = torch.clamp(prob.d0.to(torch.float64), 0.0, float(prob.U))
            mv64_init, _, _ = triton_min_plus_separation(d0_exact, n, return_witness=False)
            if mv64_init <= cfg.tol_feas:
                zero_viol_shortcircuit = True
                converged = True
                break

        d_lifted = strict_feasibility_lift(prob, d, max_viol)
        p_lifted = eval_primal_obj(prob, d_lifted)
        p_raw_32 = eval_primal_obj(prob, d)
        dual_lb = eval_best_dual_lb_fp64(prob, act, lam)
        rel_gap = max(0.0, p_lifted - dual_lb) / max(1.0, abs(dual_lb), abs(p_lifted))
        rel_gap_raw = max(0.0, p_raw_32 - dual_lb) / max(1.0, abs(dual_lb), abs(p_raw_32))

        cur_m = act.m if act is not None else 0
        cur_dmax = act.max_deg if act is not None else 0
        peak_active = max(peak_active, cur_m)
        peak_max_deg = max(peak_max_deg, cur_dmax)

        history.append({
            "round": r,
            "time_s": time.perf_counter() - t_start,
            "max_viol": max_viol,
            "rel_gap": rel_gap,
            "primal_lifted": p_lifted,
            "dual_lb": dual_lb,
            "active_m": cur_m,
            "active_ratio": cur_m / max(1, E),
            "max_deg": cur_dmax,
            "omega": omega,
        })

        if cfg.verbose:
            print(
                f"[{engine_mode} r={r:02d} t={history[-1]['time_s']:6.2f}s] viol={max_viol:.2e} "
                f"gap={rel_gap:.2e} |A|/E={cur_m/E:.3f} dmax={cur_dmax}"
            )

        if max_viol <= cfg.tol_feas and rel_gap <= cfg.tol_gap:
            converged = True
            break

        if cfg.fp64_polish and max_viol <= fp32_feas_target and min(rel_gap, rel_gap_raw) <= fp32_gap_target:
            break

        if rel_gap < 0.95 * best_fp32_gap:
            best_fp32_gap = rel_gap
            stale_fp32_rounds = 0
        else:
            stale_fp32_rounds += 1
            if cfg.fp64_polish and r >= 6 and stale_fp32_rounds >= 3 and max_viol <= 5e-4 and (rel_gap <= 5e-3 or (prob.problem_type != "cclp" and rel_gap_raw <= 5e-3)):
                break

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        act, lam, n_add, _ = _update_active_set(
            act, lam, d, viol_vec, witness_k, max_viol, prob, cfg, cfg.tol_feas
        )
        torch.cuda.synchronize(device)
        t_csr += time.perf_counter() - t0
        peak_active = max(peak_active, act.m)
        peak_max_deg = max(peak_max_deg, act.max_deg)

        if act.m == 0:
            converged = True
            break

        inner_iters = cfg.inner_iters_base
        if n_add < max(64, int(0.01 * max(1, act.m))):
            inner_iters = min(cfg.inner_iters_max, int(cfg.inner_iters_base * 2.5))
        tol_act_feas = max(cfg.tol_feas * 0.5, min(1e-2, 0.02 * max_viol))
        tol_act_gap = max(cfg.tol_gap * 0.5, min(1e-2, 0.05 * rel_gap))

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if engine_mode in (
            "tropmet_pdhg", "tropmet_pdhg_p1", "unprecond_pdhg", "atomic_pdhg", "ruiz_pdhg",
            "cupdlpx_ruiz_pc_p1", "cupdlpx_ruiz_pc_p05", "cupdlpx_l2_ruiz",
        ):
            d, lam, omega, it_done, n_rst = _run_pdhg_inner(
                prob, act, d, lam, omega, inner_iters, cfg, engine_mode,
                d0_or_c_32, w_param_32, w_tilde_32, tol_act_feas, tol_act_gap,
            )
            total_inner_iters += it_done
            total_restarts += n_rst
        elif engine_mode == "tropmet_dual_fista":
            d, lam, it_done, n_rst = _run_dual_fista_or_pierra_l2_inner(
                prob, act, d, lam, inner_iters, tol_act_feas, tol_act_gap, use_momentum=True
            )
            total_inner_iters += it_done
            total_restarts += n_rst
        elif engine_mode == "gpu_paf_pierra":
            d, lam, it_done, n_rst = _run_dual_fista_or_pierra_l2_inner(
                prob, act, d, lam, inner_iters, tol_act_feas, tol_act_gap, use_momentum=False
            )
            total_inner_iters += it_done
            total_restarts += n_rst
        elif engine_mode == "jacobi_l2":
            d, lam, it_done = _run_jacobi_l2_inner(prob, act, d, lam, inner_iters, tol_act_feas)
            total_inner_iters += it_done
        elif engine_mode == "alm_cg_l2":
            d, lam, rho_alm, cg_done = _run_alm_cg_l2_inner(
                prob, act, d, lam, rho_alm, n_alm_steps=4, cg_iters=25, tol_act_feas=tol_act_feas
            )
            total_inner_iters += cg_done
        else:
            raise ValueError(f"Unknown engine_mode: {engine_mode}")
        torch.cuda.synchronize(device)
        t_inner += time.perf_counter() - t0

    del D_buf_32, viol_buf_32

    # --- Phase 2: Native A100 FP64 Polish (support-pruned for memory safety!) ---
    d_final = torch.clamp(prob.d0.to(torch.float64), 0.0, float(prob.U)) if zero_viol_shortcircuit else d.to(torch.float64)
    lam_final = lam.to(torch.float64) if lam is not None else None

    if (not zero_viol_shortcircuit) and cfg.fp64_polish and engine_mode in (
        "tropmet_pdhg", "tropmet_pdhg_p1", "tropmet_dual_fista", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg",
        "cupdlpx_ruiz_pc_p1", "cupdlpx_ruiz_pc_p05", "cupdlpx_l2_ruiz",
    ):
        cert_pre = certify_solution_fp64(prob, d_final, act, lam_final, verify_lifted=False)
        best_d_p2 = d_final.clone()
        best_gap_p2 = cert_pre["rel_gap"]
        if cert_pre["delta_raw_fp64"] > cfg.tol_feas or cert_pre["rel_gap"] > cfg.tol_gap:
            if prob.problem_type == "l2":
                d0_or_c_64 = prob.d0.to(torch.float64)
                w_param_64 = (prob.w.to(torch.float64)) ** 2
            elif prob.problem_type == "l1":
                d0_or_c_64 = prob.d0.to(torch.float64)
                w_param_64 = prob.w.to(torch.float64)
            else:
                d0_or_c_64 = prob.c.to(torch.float64)
                w_param_64 = torch.empty((1,), device=device, dtype=torch.float64)
            w_tilde_64 = _compute_w_tilde(prob, torch.float64)

            D_buf_64 = torch.empty((n, n), device=device, dtype=torch.float64)
            viol_buf_64 = torch.empty((E,), device=device, dtype=torch.float64)

            for pr in range(cfg.fp64_polish_rounds):
                if time.perf_counter() - t_start > cfg.max_time_s:
                    break
                t0 = time.perf_counter()
                max_viol64, viol_vec64, wk = triton_min_plus_separation(
                    d_final, n, return_witness=True,
                    D_buf=D_buf_64, viol_buf=viol_buf_64, witness_buf=witness_buf_u16,
                )
                torch.cuda.synchronize(device)
                t_oracle += time.perf_counter() - t0

                d_lift64 = strict_feasibility_lift(prob, d_final, max_viol64)
                p64 = eval_primal_obj(prob, d_lift64)
                g64 = eval_best_dual_lb_fp64(prob, act, lam_final)
                gap64 = max(0.0, p64 - g64) / max(1.0, abs(g64), abs(p64))
                if max_viol64 <= cfg.tol_feas and gap64 > cfg.tol_gap and prob.problem_type in ("l1", "l2") and prob.n <= 8192:
                    d_loc64 = local_apsp_feasibility_lift(prob, d_final, max_passes=8)
                    p64_loc = eval_primal_obj(prob, d_loc64)
                    gap64 = min(gap64, max(0.0, p64_loc - g64) / max(1.0, abs(g64), abs(p64_loc)))
                if gap64 < best_gap_p2:
                    best_gap_p2 = gap64
                    best_d_p2 = d_final.clone()
                if max_viol64 <= cfg.tol_feas and gap64 <= cfg.tol_gap:
                    converged = True
                    break

                t0 = time.perf_counter()
                act, lam_final, n_add64, _ = _update_active_set(
                    act, lam_final, d_final, viol_vec64, wk, max_viol64, prob, cfg, cfg.tol_feas,
                    support_only_prune=False,
                    allow_forget=False,
                )
                torch.cuda.synchronize(device)
                t_csr += time.perf_counter() - t0
                peak_active = max(peak_active, act.m)
                peak_max_deg = max(peak_max_deg, act.max_deg)
                if act.m == 0:
                    converged = True
                    break

                polish_iters = cfg.fp64_polish_inner if n_add64 > 0 else max(cfg.fp64_polish_inner, 4000)
                t0 = time.perf_counter()
                if engine_mode == "tropmet_dual_fista":
                    d_final, lam_final, it_done, n_rst = _run_dual_fista_or_pierra_l2_inner(
                        prob, act, d_final, lam_final, polish_iters,
                        cfg.tol_feas * 0.5, cfg.tol_gap * 0.5, use_momentum=True
                    )
                elif engine_mode == "gpu_paf_pierra":
                    d_final, lam_final, it_done, n_rst = _run_dual_fista_or_pierra_l2_inner(
                        prob, act, d_final, lam_final, polish_iters,
                        cfg.tol_feas * 0.5, cfg.tol_gap * 0.5, use_momentum=False
                    )
                else:
                    d_final, lam_final, omega, it_done, n_rst = _run_pdhg_inner(
                        prob, act, d_final, lam_final, omega, polish_iters, cfg, engine_mode,
                        d0_or_c_64, w_param_64, w_tilde_64, cfg.tol_feas * 0.5, cfg.tol_gap * 0.5,
                    )
                torch.cuda.synchronize(device)
                t_inner += time.perf_counter() - t0
                total_inner_iters += it_done
                total_restarts += n_rst

            del D_buf_64, viol_buf_64
            cert_post = certify_solution_fp64(prob, d_final, act, lam_final, verify_lifted=False)
            if best_gap_p2 < cert_post["rel_gap"]:
                d_final = best_d_p2
            del best_d_p2

    # --- Phase 3: Final Mandatory Native A100 FP64 Certification ---
    torch.cuda.synchronize(device)
    t_cert0 = time.perf_counter()
    cert = certify_solution_fp64(prob, d_final, act, lam_final, verify_lifted=True)
    torch.cuda.synchronize(device)
    t_cert = time.perf_counter() - t_cert0

    total_time_s = time.perf_counter() - t_start
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

    if cert["delta_raw_fp64"] <= cfg.tol_feas and cert["rel_gap"] <= cfg.tol_gap:
        converged = True

    return {
        "mode": cfg.mode,
        "engine_mode": engine_mode,
        "problem_type": prob.problem_type,
        "n": n,
        "E": E,
        "converged": converged,
        "wall_time_s": total_time_s,
        "t_oracle_s": t_oracle,
        "t_csr_s": t_csr,
        "t_inner_s": t_inner,
        "t_cert_fp64_s": t_cert,
        "outer_rounds": rounds_run,
        "total_inner_iters": total_inner_iters,
        "total_restarts": total_restarts,
        "final_active_m": act.m if act is not None else 0,
        "peak_active_m": peak_active,
        "peak_active_ratio": peak_active / max(1, E),
        "peak_max_deg": peak_max_deg,
        "peak_vram_mib": peak_vram_mib,
        "cert": cert,
        "d_lifted": strict_feasibility_lift(prob, d_final, cert["delta_raw_fp64"]),
        "history": history,
    }
