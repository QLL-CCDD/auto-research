"""
FlashNPMLE Core Solver & Native FP64 GPU Triton Kernels (AR103-10).

Implements:
  1. Theorem 1: Exact Itakura-Saito Gap-Safe Atom Screening (IS-Safe) &
     Harman-Pronzato (2007) D-optimal deletion reference.
  2. Proposition 3: Scale-Stratified Median-Split KD-Tree (GPU vectorized) &
     Morton Z-order ablation + exact joint-factor tile upper bounds for:
       - Full-covariance d x d heteroscedastic Gaussian kernels
       - Factorial-free log-stabilized varying-exposure Poisson kernels
  3. Native FP64 Triton dual-pricing kernels:
       - Brute-force Flash-tiled FP64 pricer (Veto-1A / Veto-1A+WS)
       - Two-pass KD-Tree B&B tile-pruned Flash FP64 pricer (FlashNPMLE)
  4. Tier-1 coarse-to-fine subsampled warm-start & Tier-3 active-support FP64
     projected Newton solver (exact PSD Gauss-Newton Hessian + active-set QP).
  5. Exact CPU reference solvers (Clarabel exponential-cone & dense Mix-SQP)
     for <1e-10 FP64 parity verification.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

# =============================================================================
# 1. Exact Safe Screening Rules (Theorem 1 & Harman-Pronzato 2007)
# =============================================================================

def is_safe_upper_bound(
    D_hi: torch.Tensor,
    D_eval: torch.Tensor,
    Var_hi: torch.Tensor,
    R_hi: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    """
    Theorem 1 (Exact Itakura-Saito Gap-Safe Atom Screening) with skipped-tile
    soundness:
        U_j(w) = D_j^hi + max(0, R_j^hi - D_j^eval) * delta + sqrt(2 * Var_j^hi * delta)
    Strictly upper-bounds D_j(w*) for all delta >= 0.
    """
    d = max(0.0, float(delta))
    if d == 0.0:
        return D_hi.clone()
    span = torch.clamp(R_hi - D_eval, min=0.0)
    var_clamped = torch.clamp(Var_hi, min=0.0)
    return D_hi + span * d + torch.sqrt(2.0 * var_clamped * d)


def harman_pronzato_threshold(D_max: float, N: int) -> float:
    """
    Exact cancellation-free Harman & Pronzato (2007, arXiv:0706.4394) D-optimal
    deletion threshold specialized to NPMLE (m = N):
        eps = N * (D_max - 1)
        h_HP = (1 + eps / N) / (1 + 0.5*eps + 0.5*sqrt(eps * (4 + eps - 4/N)))
    Deletes atom j if D_j(w) < h_HP.
    """
    if D_max <= 1.0:
        return 1.0
    eps = float(N) * (float(D_max) - 1.0)
    rad = eps * (4.0 + eps - 4.0 / float(N))
    rad = max(0.0, rad)
    denom = 1.0 + 0.5 * eps + 0.5 * math.sqrt(rad)
    return (1.0 + eps / float(N)) / denom


# =============================================================================
# 2. GPU Vectorized Scale-Stratified Median-Split KD-Tree & Morton Z-Order
# =============================================================================

def _float32_to_sortable_u32_i64(x_f32: torch.Tensor) -> torch.Tensor:
    """Order-preserving IEEE-754 float32 -> unsigned 32-bit int stored in int64."""
    bits = x_f32.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits >> 31) & 1
    return torch.where(sign == 1, (~bits) & 0xFFFFFFFF, bits ^ 0x80000000)


def build_median_kdtree_perm_gpu(
    coords: torch.Tensor,
    tile_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized GPU balanced median-split KD-tree choosing the widest-spread
    dimension per segment at every level.

    Args:
        coords: (N, d) tensor on GPU (FP64 or FP32).
        tile_size: target max leaf tile size (default 64).

    Returns:
        perm: (N,) int64 permutation ordering points by leaf tile.
        tile_starts: (T,) int64 start offsets in permuted array.
        tile_ends: (T,) int64 end offsets in permuted array.
    """
    N, d = coords.shape
    device = coords.device
    if N <= tile_size:
        return (
            torch.arange(N, device=device, dtype=torch.int64),
            torch.tensor([0], device=device, dtype=torch.int64),
            torch.tensor([N], device=device, dtype=torch.int64),
        )

    levels = int(math.ceil(math.log2(max(1.0, N / float(tile_size)))))
    perm = torch.arange(N, device=device, dtype=torch.int64)
    coords_f32 = coords.to(torch.float32)

    for lvl in range(levels):
        num_segs = 1 << lvl
        seg_idx = torch.arange(num_segs + 1, device=device, dtype=torch.int64)
        bounds = (seg_idx * N) // num_segs
        lengths = bounds[1:] - bounds[:-1]
        seg_id = torch.repeat_interleave(
            torch.arange(num_segs, device=device, dtype=torch.int64), lengths
        )

        cur_c = coords_f32[perm]  # (N, d)
        if d > 1:
            idx_exp = seg_id[:, None].expand(-1, d)
            seg_min = torch.full((num_segs, d), float("inf"), device=device, dtype=torch.float32)
            seg_max = torch.full((num_segs, d), float("-inf"), device=device, dtype=torch.float32)
            seg_min.scatter_reduce_(0, idx_exp, cur_c, reduce="amin", include_self=False)
            seg_max.scatter_reduce_(0, idx_exp, cur_c, reduce="amax", include_self=False)
            split_dim = (seg_max - seg_min).argmax(dim=1)  # (num_segs,)
            val = cur_c[torch.arange(N, device=device), split_dim[seg_id]]
        else:
            val = cur_c[:, 0]

        u32 = _float32_to_sortable_u32_i64(val)
        key = (seg_id << 32) | u32
        order = torch.argsort(key)
        perm = perm[order]

    num_tiles = 1 << levels
    seg_idx = torch.arange(num_tiles + 1, device=device, dtype=torch.int64)
    bounds = (seg_idx * N) // num_tiles
    return perm, bounds[:-1], bounds[1:]


def build_morton_perm_gpu(
    coords: torch.Tensor,
    tile_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized GPU Morton Z-order space-filling curve ordering (for ablation
    comparing KD-tree vs Morton Z-order tile diameters in d = 2..5).
    """
    N, d = coords.shape
    device = coords.device
    if N <= tile_size:
        return (
            torch.arange(N, device=device, dtype=torch.int64),
            torch.tensor([0], device=device, dtype=torch.int64),
            torch.tensor([N], device=device, dtype=torch.int64),
        )

    c_min = coords.min(dim=0).values
    c_span = (coords.max(dim=0).values - c_min).clamp_min(1e-12)
    bits_per_dim = min(10, 62 // max(1, d))
    max_int = (1 << bits_per_dim) - 1
    q = torch.clamp(((coords - c_min) / c_span * max_int).to(torch.int64), 0, max_int)

    code = torch.zeros(N, device=device, dtype=torch.int64)
    for b in range(bits_per_dim):
        for dim_k in range(d):
            bit = (q[:, dim_k] >> b) & 1
            code |= bit << (b * d + dim_k)

    perm = torch.argsort(code)
    num_tiles = (N + tile_size - 1) // tile_size
    starts = torch.arange(num_tiles, device=device, dtype=torch.int64) * tile_size
    ends = torch.clamp(starts + tile_size, max=N)
    return perm, starts, ends


def _pack_tiles_from_ranges(
    perm: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    tile_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pack variable-length leaf tiles (all lengths <= tile_size) into a fixed
    (T, tile_size) index table with validity mask and exact tile counts.
    """
    device = perm.device
    T = int(starts.numel())
    counts = ends - starts  # (T,)
    offsets = torch.arange(tile_size, device=device, dtype=torch.int64)[None, :]  # (1, B)
    valid = offsets < counts[:, None]  # (T, B)
    pos = torch.clamp(starts[:, None] + offsets, max=perm.numel() - 1)
    # For padded entries, repeat the first valid element of the tile (never counted due to valid mask)
    first_pos = starts[:, None].expand(-1, tile_size)
    pos_safe = torch.where(valid, pos, first_pos)
    tile_orig_idx = perm[pos_safe]  # (T, B)
    return tile_orig_idx, valid, counts


def _sym_pack_matrix(P: torch.Tensor) -> torch.Tensor:
    """Pack symmetric (..., d, d) matrix into upper-triangle (..., d*(d+1)//2)."""
    d = P.shape[-1]
    rows, cols = torch.triu_indices(d, d, device=P.device)
    return P[..., rows, cols].contiguous()


def _chunked_eigvalsh(A: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """Chunked torch.linalg.eigvalsh avoiding cuSOLVER syevBatched >32768 batch limit."""
    orig_shape = A.shape[:-2]
    d = A.shape[-1]
    flat = A.reshape(-1, d, d)
    n = flat.shape[0]
    if n <= chunk:
        return torch.linalg.eigvalsh(flat).reshape(*orig_shape, d)
    out = torch.empty((n, d), device=A.device, dtype=A.dtype)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = torch.linalg.eigvalsh(flat[s:e])
    return out.reshape(*orig_shape, d)


@dataclass
class GaussianTiledIndex:
    """Scale-stratified KD-Tree (or Morton) tiled index for full-covariance Gaussian NPMLE."""
    N: int
    M: int
    d: int
    tile_size: int
    T_I: int
    T_J: int
    # Sample tiles (T_I, B)
    sample_orig_idx: torch.Tensor
    sample_valid: torch.Tensor        # (T_I, B) bool
    sample_counts: torch.Tensor       # (T_I,) int64
    X_tile: torch.Tensor              # (T_I, d, B) float64
    P_tri_tile: torch.Tensor          # (T_I, D_sym, B) float64
    # Exact sample tile geometry (Proposition 3)
    x_min: torch.Tensor               # (T_I, d) float64
    x_max: torch.Tensor               # (T_I, d) float64
    lam_min_P: torch.Tensor           # (T_I,) float64
    V_I: torch.Tensor                 # (T_I, d, d) float64 (columns are unit eigenvectors)
    v_min: torch.Tensor               # (T_I, d) float64
    v_max: torch.Tensor               # (T_I, d) float64
    mu_I: torch.Tensor                # (T_I, d) float64 (max directional var * (1+1e-12))
    c_I: torch.Tensor                 # (T_I,) float64 (sum-bound factor * (1+1e-12))
    # Atom tiles (T_J, B)
    atom_orig_idx: torch.Tensor       # (T_J, B) int64
    atom_valid: torch.Tensor          # (T_J, B) bool
    atom_counts: torch.Tensor         # (T_J,) int64
    Theta_tile: torch.Tensor          # (T_J, d, B) float64
    # Exact atom tile geometry
    th_min: torch.Tensor              # (T_J, d) float64
    th_max: torch.Tensor              # (T_J, d) float64
    th_center: torch.Tensor           # (T_J, d) float64
    th_half: torch.Tensor             # (T_J, d) float64
    th_rad: torch.Tensor              # (T_J,) float64
    build_time_s: float = 0.0
    num_octaves: int = 1


def build_gaussian_tiled_index(
    X: torch.Tensor,
    Sigma: torch.Tensor,
    P: torch.Tensor,
    Theta: torch.Tensor,
    tile_size: int = 64,
    mode: str = "kdtree",
    scale_stratify: bool = True,
) -> GaussianTiledIndex:
    """
    Build Scale-Stratified Median-Split KD-Tree (or Morton) tiled index on GPU
    with exact FP64 Proposition 3 tile geometry.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    N, d = X.shape
    M = Theta.shape[0]
    device = X.device

    # 1. Sample stratification by log2(sigma_max_i) = 0.5 * log2(lam_max(Sigma_i))
    eigvals_S = _chunked_eigvalsh(Sigma)  # (N, d) ascending
    lam_max_S = eigvals_S[:, -1].clamp_min(1e-300)  # (N,)

    perm_parts: List[torch.Tensor] = []
    start_parts: List[torch.Tensor] = []
    end_parts: List[torch.Tensor] = []
    offset = 0

    if scale_stratify:
        octaves = torch.floor(0.5 * torch.log2(lam_max_S)).to(torch.int64)
        uniq_octs = torch.unique(octaves, sorted=True)
        # Merge very small octaves (< tile_size) with nearest populated octave
        buckets: List[torch.Tensor] = []
        pending: List[torch.Tensor] = []
        pending_n = 0
        for oct_val in uniq_octs.tolist():
            idx = torch.nonzero(octaves == oct_val, as_tuple=False).squeeze(1)
            pending.append(idx)
            pending_n += int(idx.numel())
            if pending_n >= tile_size:
                buckets.append(torch.cat(pending, dim=0))
                pending = []
                pending_n = 0
        if pending:
            if buckets:
                buckets[-1] = torch.cat([buckets[-1]] + pending, dim=0)
            else:
                buckets.append(torch.cat(pending, dim=0))
    else:
        buckets = [torch.arange(N, device=device, dtype=torch.int64)]

    num_octaves = len(buckets)
    for b_idx in buckets:
        X_b = X[b_idx]
        if mode == "kdtree":
            p_loc, s_loc, e_loc = build_median_kdtree_perm_gpu(X_b, tile_size=tile_size)
        elif mode == "morton":
            p_loc, s_loc, e_loc = build_morton_perm_gpu(X_b, tile_size=tile_size)
        else:
            raise ValueError(f"Unknown tiling mode: {mode}")
        perm_parts.append(b_idx[p_loc])
        start_parts.append(s_loc + offset)
        end_parts.append(e_loc + offset)
        offset += int(b_idx.numel())

    sample_perm = torch.cat(perm_parts, dim=0)
    s_starts = torch.cat(start_parts, dim=0)
    s_ends = torch.cat(end_parts, dim=0)
    sample_orig_idx, sample_valid, sample_counts = _pack_tiles_from_ranges(
        sample_perm, s_starts, s_ends, tile_size=tile_size
    )
    T_I = int(sample_counts.numel())

    # 2. Atom KD-tree / Morton tiling
    if mode == "kdtree":
        a_perm, a_starts, a_ends = build_median_kdtree_perm_gpu(Theta, tile_size=tile_size)
    else:
        a_perm, a_starts, a_ends = build_morton_perm_gpu(Theta, tile_size=tile_size)
    atom_orig_idx, atom_valid, atom_counts = _pack_tiles_from_ranges(
        a_perm, a_starts, a_ends, tile_size=tile_size
    )
    T_J = int(atom_counts.numel())

    # 3. Pack sample tensors in coalesced (T_I, C, B) layout
    X_g = X[sample_orig_idx]                 # (T_I, B, d)
    Sigma_g = Sigma[sample_orig_idx]         # (T_I, B, d, d)
    P_g = P[sample_orig_idx]                 # (T_I, B, d, d)
    lam_max_g = lam_max_S[sample_orig_idx]   # (T_I, B)

    X_tile = X_g.permute(0, 2, 1).contiguous()                     # (T_I, d, B)
    P_tri_tile = _sym_pack_matrix(P_g).permute(0, 2, 1).contiguous()  # (T_I, D_sym, B)

    # 4. Exact Proposition 3 sample tile geometry (masking padded entries!)
    v_mask_f = sample_valid.to(torch.float64)  # (T_I, B)
    inf_val = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    ninf_val = torch.tensor(float("-inf"), device=device, dtype=torch.float64)

    x_min = torch.where(sample_valid[:, :, None], X_g, inf_val).min(dim=1).values
    x_max = torch.where(sample_valid[:, :, None], X_g, ninf_val).max(dim=1).values

    # Isotropic precision lower bound with 1e-12 conservative safety margin
    tile_lam_max_S = torch.where(sample_valid, lam_max_g, torch.zeros_like(lam_max_g)).max(dim=1).values
    lam_min_P = (1.0 / tile_lam_max_S) / (1.0 + 1e-12)

    # Mean covariance eigenvectors per tile (IMPORTANT: eigh returns Fortran-order strides; must call .contiguous() for Triton!)
    Sigma_sum = (Sigma_g * v_mask_f[:, :, None, None]).sum(dim=1)
    Sigma_bar = Sigma_sum / sample_counts.to(torch.float64)[:, None, None]
    Sigma_bar = 0.5 * (Sigma_bar + Sigma_bar.transpose(-1, -2))
    _, V_I = torch.linalg.eigh(Sigma_bar)  # (T_I, d, d), cols are eigenvectors
    V_I = V_I.contiguous()

    # Projected sample slabs along V_I: proj[t, b, m] = sum_k X_g[t, b, k] * V_I[t, k, m]
    proj_I = torch.einsum("tbd,tdm->tbm", X_g, V_I)
    v_min = torch.where(sample_valid[:, :, None], proj_I, inf_val).min(dim=1).values
    v_max = torch.where(sample_valid[:, :, None], proj_I, ninf_val).max(dim=1).values

    # Exact directional variance upper bound mu_I[t, m] = max_{i in B_I} v_m^T Sigma_i v_m
    # Sigma_V[t, b, m, n] = (V_I^T Sigma_i V_I)[m, n]
    VtSV = torch.einsum("tdm,tbde,ten->tbmn", V_I, Sigma_g, V_I)
    diag_VtSV = torch.diagonal(VtSV, dim1=-2, dim2=-1)  # (T_I, B, d)
    mu_I = torch.where(sample_valid[:, :, None], diag_VtSV, torch.zeros_like(diag_VtSV)).max(dim=1).values
    mu_I = mu_I.clamp_min(1e-300) * (1.0 + 1e-12)

    # Exact eigenvector sum-bound factor c_I = max_{i in B_I} lam_max(D_I^{-1/2} V_I^T Sigma_i V_I D_I^{-1/2})
    inv_sqrt_mu = torch.rsqrt(mu_I)  # (T_I, d)
    scaled_M = VtSV * inv_sqrt_mu[:, None, :, None] * inv_sqrt_mu[:, None, None, :]
    scaled_M = 0.5 * (scaled_M + scaled_M.transpose(-1, -2))
    lam_M = _chunked_eigvalsh(scaled_M)[..., -1]  # (T_I, B)
    c_I = torch.where(sample_valid, lam_M, torch.ones_like(lam_M)).max(dim=1).values
    c_I = c_I.clamp_min(1.0) * (1.0 + 1e-12)

    # 5. Pack atom tiles & exact AABB + bounding sphere
    Th_g = Theta[atom_orig_idx]  # (T_J, B, d)
    Theta_tile = Th_g.permute(0, 2, 1).contiguous()  # (T_J, d, B)
    th_min = torch.where(atom_valid[:, :, None], Th_g, inf_val).min(dim=1).values
    th_max = torch.where(atom_valid[:, :, None], Th_g, ninf_val).max(dim=1).values
    th_center = 0.5 * (th_min + th_max)
    th_half = 0.5 * (th_max - th_min) + 1e-13 * (th_center.abs() + 1.0)
    dists_J = torch.linalg.norm(Th_g - th_center[:, None, :], dim=-1)  # (T_J, B)
    th_rad = torch.where(atom_valid, dists_J, torch.zeros_like(dists_J)).max(dim=1).values
    th_rad = th_rad * (1.0 + 1e-12) + 1e-13

    torch.cuda.synchronize()
    build_time_s = time.perf_counter() - t0

    return GaussianTiledIndex(
        N=N, M=M, d=d, tile_size=tile_size, T_I=T_I, T_J=T_J,
        sample_orig_idx=sample_orig_idx.contiguous(), sample_valid=sample_valid.contiguous(), sample_counts=sample_counts.contiguous(),
        X_tile=X_tile.contiguous(), P_tri_tile=P_tri_tile.contiguous(),
        x_min=x_min.contiguous(), x_max=x_max.contiguous(), lam_min_P=lam_min_P.contiguous(),
        V_I=V_I.contiguous(), v_min=v_min.contiguous(), v_max=v_max.contiguous(), mu_I=mu_I.contiguous(), c_I=c_I.contiguous(),
        atom_orig_idx=atom_orig_idx.contiguous(), atom_valid=atom_valid.contiguous(), atom_counts=atom_counts.contiguous(),
        Theta_tile=Theta_tile.contiguous(), th_min=th_min.contiguous(), th_max=th_max.contiguous(),
        th_center=th_center.contiguous(), th_half=th_half.contiguous(), th_rad=th_rad.contiguous(),
        build_time_s=build_time_s, num_octaves=num_octaves,
    )


@dataclass
class PoissonTiledIndex:
    """Scale-stratified (by log2 s_i) y_hat-sorted tiled index for Poisson g-modeling."""
    N: int
    M: int
    tile_size: int
    T_I: int
    T_J: int
    sample_orig_idx: torch.Tensor   # (T_I, B)
    sample_valid: torch.Tensor      # (T_I, B)
    sample_counts: torch.Tensor     # (T_I,)
    s_tile: torch.Tensor            # (T_I, B)
    yhat_tile: torch.Tensor         # (T_I, B)
    s_min: torch.Tensor             # (T_I,)
    yhat_min: torch.Tensor          # (T_I,)
    yhat_max: torch.Tensor          # (T_I,)
    atom_orig_idx: torch.Tensor     # (T_J, B)
    atom_valid: torch.Tensor        # (T_J, B)
    atom_counts: torch.Tensor       # (T_J,)
    theta_tile: torch.Tensor        # (T_J, B)
    theta_min: torch.Tensor         # (T_J,)
    theta_max: torch.Tensor         # (T_J,)
    build_time_s: float = 0.0
    num_octaves: int = 1


def build_poisson_tiled_index(
    y: torch.Tensor,
    s: torch.Tensor,
    Theta: torch.Tensor,
    tile_size: int = 64,
    scale_stratify: bool = True,
) -> PoissonTiledIndex:
    """
    Build exposure-octave stratified, y_hat-sorted tiled index on GPU for
    varying-exposure Poisson NPMLE.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    N = int(y.numel())
    M = int(Theta.numel())
    device = y.device
    yhat = y / s

    perm_parts: List[torch.Tensor] = []
    start_parts: List[torch.Tensor] = []
    end_parts: List[torch.Tensor] = []
    offset = 0

    if scale_stratify:
        octaves = torch.floor(torch.log2(s.clamp_min(1e-300))).to(torch.int64)
        uniq_octs = torch.unique(octaves, sorted=True)
        buckets: List[torch.Tensor] = []
        pending: List[torch.Tensor] = []
        pending_n = 0
        for oct_val in uniq_octs.tolist():
            idx = torch.nonzero(octaves == oct_val, as_tuple=False).squeeze(1)
            pending.append(idx)
            pending_n += int(idx.numel())
            if pending_n >= tile_size:
                buckets.append(torch.cat(pending, dim=0))
                pending = []
                pending_n = 0
        if pending:
            if buckets:
                buckets[-1] = torch.cat([buckets[-1]] + pending, dim=0)
            else:
                buckets.append(torch.cat(pending, dim=0))
    else:
        buckets = [torch.arange(N, device=device, dtype=torch.int64)]

    num_octaves = len(buckets)
    for b_idx in buckets:
        nb = int(b_idx.numel())
        order = torch.argsort(yhat[b_idx])
        p_loc = b_idx[order]
        nt = (nb + tile_size - 1) // tile_size
        s_loc = torch.arange(nt, device=device, dtype=torch.int64) * tile_size
        e_loc = torch.clamp(s_loc + tile_size, max=nb)
        perm_parts.append(p_loc)
        start_parts.append(s_loc + offset)
        end_parts.append(e_loc + offset)
        offset += nb

    sample_perm = torch.cat(perm_parts, dim=0)
    s_starts = torch.cat(start_parts, dim=0)
    s_ends = torch.cat(end_parts, dim=0)
    sample_orig_idx, sample_valid, sample_counts = _pack_tiles_from_ranges(
        sample_perm, s_starts, s_ends, tile_size=tile_size
    )
    T_I = int(sample_counts.numel())

    # Atoms sorted by rate theta_j
    a_perm = torch.argsort(Theta)
    nt_a = (M + tile_size - 1) // tile_size
    a_starts = torch.arange(nt_a, device=device, dtype=torch.int64) * tile_size
    a_ends = torch.clamp(a_starts + tile_size, max=M)
    atom_orig_idx, atom_valid, atom_counts = _pack_tiles_from_ranges(
        a_perm, a_starts, a_ends, tile_size=tile_size
    )
    T_J = int(atom_counts.numel())

    s_tile = s[sample_orig_idx].contiguous()
    yhat_tile = yhat[sample_orig_idx].contiguous()
    theta_tile = Theta[atom_orig_idx].contiguous()

    inf_val = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    ninf_val = torch.tensor(float("-inf"), device=device, dtype=torch.float64)
    s_min = torch.where(sample_valid, s_tile, inf_val).min(dim=1).values
    yhat_min = torch.where(sample_valid, yhat_tile, inf_val).min(dim=1).values
    yhat_max = torch.where(sample_valid, yhat_tile, ninf_val).max(dim=1).values
    theta_min = torch.where(atom_valid, theta_tile, inf_val).min(dim=1).values
    theta_max = torch.where(atom_valid, theta_tile, ninf_val).max(dim=1).values

    torch.cuda.synchronize()
    build_time_s = time.perf_counter() - t0

    return PoissonTiledIndex(
        N=N, M=M, tile_size=tile_size, T_I=T_I, T_J=T_J,
        sample_orig_idx=sample_orig_idx.contiguous(), sample_valid=sample_valid.contiguous(), sample_counts=sample_counts.contiguous(),
        s_tile=s_tile.contiguous(), yhat_tile=yhat_tile.contiguous(), s_min=s_min.contiguous(), yhat_min=yhat_min.contiguous(), yhat_max=yhat_max.contiguous(),
        atom_orig_idx=atom_orig_idx.contiguous(), atom_valid=atom_valid.contiguous(), atom_counts=atom_counts.contiguous(),
        theta_tile=theta_tile.contiguous(), theta_min=theta_min.contiguous(), theta_max=theta_max.contiguous(),
        build_time_s=build_time_s, num_octaves=num_octaves,
    )


# =============================================================================
# 3. Native FP64 Triton Kernels — Gaussian (Brute-Force + 2-Pass KD-Tree B&B)
# =============================================================================

@triton.jit
def _gauss_brute_pricer_kernel(
    X_ptr,         # (d, N) float64
    P_tri_ptr,     # (D_sym, N) float64
    log_g_ptr,     # (N,) float64
    Th_ptr,        # (d, M) float64
    out_D_ptr,     # (M,) float64
    out_Var_ptr,   # (M,) float64
    out_R_ptr,     # (M,) float64
    N: tl.constexpr,
    M,
    DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # Chan-stabilized FP64 online moments per atom
    n_acc = tl.zeros([BLOCK_M], dtype=tl.float64)
    mean_acc = tl.zeros([BLOCK_M], dtype=tl.float64)
    m2_acc = tl.zeros([BLOCK_M], dtype=tl.float64)
    rmax_acc = tl.zeros([BLOCK_M], dtype=tl.float64)

    # Preload atom coordinates into registers (up to d=5)
    th0 = tl.load(Th_ptr + 0 * M + offs_m, mask=mask_m, other=0.0)
    th1 = tl.load(Th_ptr + 1 * M + offs_m, mask=mask_m, other=0.0) if DIM >= 2 else tl.zeros([BLOCK_M], dtype=tl.float64)
    th2 = tl.load(Th_ptr + 2 * M + offs_m, mask=mask_m, other=0.0) if DIM >= 3 else tl.zeros([BLOCK_M], dtype=tl.float64)
    th3 = tl.load(Th_ptr + 3 * M + offs_m, mask=mask_m, other=0.0) if DIM >= 4 else tl.zeros([BLOCK_M], dtype=tl.float64)
    th4 = tl.load(Th_ptr + 4 * M + offs_m, mask=mask_m, other=0.0) if DIM >= 5 else tl.zeros([BLOCK_M], dtype=tl.float64)

    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        b_cnt = tl.sum(mask_n.to(tl.float64))

        lg = tl.load(log_g_ptr + offs_n, mask=mask_n, other=0.0)

        x0 = tl.load(X_ptr + 0 * N + offs_n, mask=mask_n, other=0.0)
        dx0 = x0[:, None] - th0[None, :]

        if DIM == 1:
            p00 = tl.load(P_tri_ptr + 0 * N + offs_n, mask=mask_n, other=0.0)
            q = p00[:, None] * dx0 * dx0
        elif DIM == 2:
            x1 = tl.load(X_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            dx1 = x1[:, None] - th1[None, :]
            p00 = tl.load(P_tri_ptr + 0 * N + offs_n, mask=mask_n, other=0.0)
            p01 = tl.load(P_tri_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            p11 = tl.load(P_tri_ptr + 2 * N + offs_n, mask=mask_n, other=0.0)
            q = p00[:, None] * dx0 * dx0 + 2.0 * p01[:, None] * dx0 * dx1 + p11[:, None] * dx1 * dx1
        elif DIM == 3:
            x1 = tl.load(X_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            x2 = tl.load(X_ptr + 2 * N + offs_n, mask=mask_n, other=0.0)
            dx1 = x1[:, None] - th1[None, :]
            dx2 = x2[:, None] - th2[None, :]
            p00 = tl.load(P_tri_ptr + 0 * N + offs_n, mask=mask_n, other=0.0)
            p01 = tl.load(P_tri_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            p02 = tl.load(P_tri_ptr + 2 * N + offs_n, mask=mask_n, other=0.0)
            p11 = tl.load(P_tri_ptr + 3 * N + offs_n, mask=mask_n, other=0.0)
            p12 = tl.load(P_tri_ptr + 4 * N + offs_n, mask=mask_n, other=0.0)
            p22 = tl.load(P_tri_ptr + 5 * N + offs_n, mask=mask_n, other=0.0)
            q = (
                p00[:, None] * dx0 * dx0
                + p11[:, None] * dx1 * dx1
                + p22[:, None] * dx2 * dx2
                + 2.0 * (p01[:, None] * dx0 * dx1 + p02[:, None] * dx0 * dx2 + p12[:, None] * dx1 * dx2)
            )
        elif DIM == 4:
            x1 = tl.load(X_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            x2 = tl.load(X_ptr + 2 * N + offs_n, mask=mask_n, other=0.0)
            x3 = tl.load(X_ptr + 3 * N + offs_n, mask=mask_n, other=0.0)
            dx1 = x1[:, None] - th1[None, :]
            dx2 = x2[:, None] - th2[None, :]
            dx3 = x3[:, None] - th3[None, :]
            p00 = tl.load(P_tri_ptr + 0 * N + offs_n, mask=mask_n, other=0.0)
            p01 = tl.load(P_tri_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            p02 = tl.load(P_tri_ptr + 2 * N + offs_n, mask=mask_n, other=0.0)
            p03 = tl.load(P_tri_ptr + 3 * N + offs_n, mask=mask_n, other=0.0)
            p11 = tl.load(P_tri_ptr + 4 * N + offs_n, mask=mask_n, other=0.0)
            p12 = tl.load(P_tri_ptr + 5 * N + offs_n, mask=mask_n, other=0.0)
            p13 = tl.load(P_tri_ptr + 6 * N + offs_n, mask=mask_n, other=0.0)
            p22 = tl.load(P_tri_ptr + 7 * N + offs_n, mask=mask_n, other=0.0)
            p23 = tl.load(P_tri_ptr + 8 * N + offs_n, mask=mask_n, other=0.0)
            p33 = tl.load(P_tri_ptr + 9 * N + offs_n, mask=mask_n, other=0.0)
            q = (
                p00[:, None] * dx0 * dx0 + p11[:, None] * dx1 * dx1 + p22[:, None] * dx2 * dx2 + p33[:, None] * dx3 * dx3
                + 2.0 * (
                    p01[:, None] * dx0 * dx1 + p02[:, None] * dx0 * dx2 + p03[:, None] * dx0 * dx3
                    + p12[:, None] * dx1 * dx2 + p13[:, None] * dx1 * dx3 + p23[:, None] * dx2 * dx3
                )
            )
        else:  # DIM == 5
            x1 = tl.load(X_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            x2 = tl.load(X_ptr + 2 * N + offs_n, mask=mask_n, other=0.0)
            x3 = tl.load(X_ptr + 3 * N + offs_n, mask=mask_n, other=0.0)
            x4 = tl.load(X_ptr + 4 * N + offs_n, mask=mask_n, other=0.0)
            dx1 = x1[:, None] - th1[None, :]
            dx2 = x2[:, None] - th2[None, :]
            dx3 = x3[:, None] - th3[None, :]
            dx4 = x4[:, None] - th4[None, :]
            p00 = tl.load(P_tri_ptr + 0 * N + offs_n, mask=mask_n, other=0.0)
            p01 = tl.load(P_tri_ptr + 1 * N + offs_n, mask=mask_n, other=0.0)
            p02 = tl.load(P_tri_ptr + 2 * N + offs_n, mask=mask_n, other=0.0)
            p03 = tl.load(P_tri_ptr + 3 * N + offs_n, mask=mask_n, other=0.0)
            p04 = tl.load(P_tri_ptr + 4 * N + offs_n, mask=mask_n, other=0.0)
            p11 = tl.load(P_tri_ptr + 5 * N + offs_n, mask=mask_n, other=0.0)
            p12 = tl.load(P_tri_ptr + 6 * N + offs_n, mask=mask_n, other=0.0)
            p13 = tl.load(P_tri_ptr + 7 * N + offs_n, mask=mask_n, other=0.0)
            p14 = tl.load(P_tri_ptr + 8 * N + offs_n, mask=mask_n, other=0.0)
            p22 = tl.load(P_tri_ptr + 9 * N + offs_n, mask=mask_n, other=0.0)
            p23 = tl.load(P_tri_ptr + 10 * N + offs_n, mask=mask_n, other=0.0)
            p24 = tl.load(P_tri_ptr + 11 * N + offs_n, mask=mask_n, other=0.0)
            p33 = tl.load(P_tri_ptr + 12 * N + offs_n, mask=mask_n, other=0.0)
            p34 = tl.load(P_tri_ptr + 13 * N + offs_n, mask=mask_n, other=0.0)
            p44 = tl.load(P_tri_ptr + 14 * N + offs_n, mask=mask_n, other=0.0)
            q = (
                p00[:, None] * dx0 * dx0 + p11[:, None] * dx1 * dx1 + p22[:, None] * dx2 * dx2
                + p33[:, None] * dx3 * dx3 + p44[:, None] * dx4 * dx4
                + 2.0 * (
                    p01[:, None] * dx0 * dx1 + p02[:, None] * dx0 * dx2 + p03[:, None] * dx0 * dx3 + p04[:, None] * dx0 * dx4
                    + p12[:, None] * dx1 * dx2 + p13[:, None] * dx1 * dx3 + p14[:, None] * dx1 * dx4
                    + p23[:, None] * dx2 * dx3 + p24[:, None] * dx2 * dx4 + p34[:, None] * dx3 * dx4
                )
            )

        q = tl.maximum(q, 0.0)
        r = tl.exp(tl.minimum(-0.5 * q - lg[:, None], 690.0))
        r = tl.where(mask_n[:, None], r, 0.0)

        t_sum = tl.sum(r, axis=0)
        t_mean = t_sum / b_cnt
        diff = tl.where(mask_n[:, None], r - t_mean[None, :], 0.0)
        diff_c = tl.minimum(tl.maximum(diff, -1e150), 1e150)
        t_m2 = tl.sum(diff_c * diff_c, axis=0)
        t_rmax = tl.max(r, axis=0)

        delta_m = t_mean - mean_acc
        delta_mc = tl.minimum(tl.maximum(delta_m, -1e150), 1e150)
        n_new = n_acc + b_cnt
        mean_acc = mean_acc + delta_m * (b_cnt / n_new)
        m2_acc = m2_acc + t_m2 + delta_mc * delta_mc * (n_acc * b_cnt / n_new)
        n_acc = n_new
        rmax_acc = tl.maximum(rmax_acc, t_rmax)

    tl.store(out_D_ptr + offs_m, mean_acc, mask=mask_m)
    tl.store(out_Var_ptr + offs_m, m2_acc / float(N), mask=mask_m)
    tl.store(out_R_ptr + offs_m, rmax_acc, mask=mask_m)


def gauss_brute_price_gpu(
    X_T: torch.Tensor,         # (d, N)
    P_tri_T: torch.Tensor,     # (D_sym, N)
    log_g: torch.Tensor,       # (N,)
    Theta_T: torch.Tensor,     # (d, M)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Brute-force native FP64 Flash-tiled Gaussian dual pricer (Veto-1A kernel)."""
    d, N = X_T.shape
    M = Theta_T.shape[1]
    device = X_T.device
    out_D = torch.empty(M, device=device, dtype=torch.float64)
    out_Var = torch.empty(M, device=device, dtype=torch.float64)
    out_R = torch.empty(M, device=device, dtype=torch.float64)

    BLOCK_M = 32
    BLOCK_N = 32
    grid = (triton.cdiv(M, BLOCK_M),)
    _gauss_brute_pricer_kernel[grid](
        X_T, P_tri_T, log_g, Theta_T, out_D, out_Var, out_R,
        N=N, M=M, DIM=d, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out_D, out_Var, out_R


@triton.jit
def _gauss_tile_bound_kernel(
    # Sample tile geometry (T_I, ...)
    x_min_ptr, x_max_ptr, lam_min_P_ptr,
    V_I_ptr, v_min_ptr, v_max_ptr, mu_I_ptr, c_I_ptr,
    log_psi_ptr, frac_I_ptr,
    # Atom tile geometry (T_J, ...)
    th_min_ptr, th_max_ptr, th_center_ptr, th_half_ptr, th_rad_ptr,
    # Alive atom tile indices
    alive_J_ptr, num_alive_J,
    # Outputs
    active_mask_ptr,     # (num_alive_J, T_I) uint8
    coarse_D_ptr,        # (num_alive_J,) float64
    coarse_S2_ptr,       # (num_alive_J,) float64
    coarse_R_ptr,        # (num_alive_J,) float64
    skip_eps1_ptr,       # (num_alive_J,) float64
    skip_eps2_ptr,       # (num_alive_J,) float64
    skip_rmax_ptr,       # (num_alive_J,) float64
    T_I,
    tau_tail: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """
    Pass 1 (Proposition 3): Exact FP64 joint-factor tile upper bound for all
    (alive_J, I) tile pairs. Zero underestimation guaranteed via conservative
    FP64 slack margins.
    """
    pid_j = tl.program_id(0)
    offs_aj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_aj = offs_aj < num_alive_J
    j_idx = tl.load(alive_J_ptr + offs_aj, mask=mask_aj, other=0)

    cD = tl.zeros([BLOCK_J], dtype=tl.float64)
    cS2 = tl.zeros([BLOCK_J], dtype=tl.float64)
    cR = tl.zeros([BLOCK_J], dtype=tl.float64)
    sE1 = tl.zeros([BLOCK_J], dtype=tl.float64)
    sE2 = tl.zeros([BLOCK_J], dtype=tl.float64)
    sR = tl.zeros([BLOCK_J], dtype=tl.float64)

    th_rad = tl.load(th_rad_ptr + j_idx, mask=mask_aj, other=0.0)

    # Load atom AABB, center, half-widths (up to d=5)
    tmn0 = tl.load(th_min_ptr + j_idx * DIM + 0, mask=mask_aj, other=0.0)
    tmx0 = tl.load(th_max_ptr + j_idx * DIM + 0, mask=mask_aj, other=0.0)
    tc0 = tl.load(th_center_ptr + j_idx * DIM + 0, mask=mask_aj, other=0.0)
    th0 = tl.load(th_half_ptr + j_idx * DIM + 0, mask=mask_aj, other=0.0)

    tmn1 = tl.load(th_min_ptr + j_idx * DIM + 1, mask=mask_aj, other=0.0) if DIM >= 2 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tmx1 = tl.load(th_max_ptr + j_idx * DIM + 1, mask=mask_aj, other=0.0) if DIM >= 2 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tc1 = tl.load(th_center_ptr + j_idx * DIM + 1, mask=mask_aj, other=0.0) if DIM >= 2 else tl.zeros([BLOCK_J], dtype=tl.float64)
    th1 = tl.load(th_half_ptr + j_idx * DIM + 1, mask=mask_aj, other=0.0) if DIM >= 2 else tl.zeros([BLOCK_J], dtype=tl.float64)

    tmn2 = tl.load(th_min_ptr + j_idx * DIM + 2, mask=mask_aj, other=0.0) if DIM >= 3 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tmx2 = tl.load(th_max_ptr + j_idx * DIM + 2, mask=mask_aj, other=0.0) if DIM >= 3 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tc2 = tl.load(th_center_ptr + j_idx * DIM + 2, mask=mask_aj, other=0.0) if DIM >= 3 else tl.zeros([BLOCK_J], dtype=tl.float64)
    th2 = tl.load(th_half_ptr + j_idx * DIM + 2, mask=mask_aj, other=0.0) if DIM >= 3 else tl.zeros([BLOCK_J], dtype=tl.float64)

    tmn3 = tl.load(th_min_ptr + j_idx * DIM + 3, mask=mask_aj, other=0.0) if DIM >= 4 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tmx3 = tl.load(th_max_ptr + j_idx * DIM + 3, mask=mask_aj, other=0.0) if DIM >= 4 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tc3 = tl.load(th_center_ptr + j_idx * DIM + 3, mask=mask_aj, other=0.0) if DIM >= 4 else tl.zeros([BLOCK_J], dtype=tl.float64)
    th3 = tl.load(th_half_ptr + j_idx * DIM + 3, mask=mask_aj, other=0.0) if DIM >= 4 else tl.zeros([BLOCK_J], dtype=tl.float64)

    tmn4 = tl.load(th_min_ptr + j_idx * DIM + 4, mask=mask_aj, other=0.0) if DIM >= 5 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tmx4 = tl.load(th_max_ptr + j_idx * DIM + 4, mask=mask_aj, other=0.0) if DIM >= 5 else tl.zeros([BLOCK_J], dtype=tl.float64)
    tc4 = tl.load(th_center_ptr + j_idx * DIM + 4, mask=mask_aj, other=0.0) if DIM >= 5 else tl.zeros([BLOCK_J], dtype=tl.float64)
    th4 = tl.load(th_half_ptr + j_idx * DIM + 4, mask=mask_aj, other=0.0) if DIM >= 5 else tl.zeros([BLOCK_J], dtype=tl.float64)

    for start_i in range(0, T_I, BLOCK_I):
        offs_i = start_i + tl.arange(0, BLOCK_I)
        mask_i = offs_i < T_I

        lpsi = tl.load(log_psi_ptr + offs_i, mask=mask_i, other=-1e9)
        frac = tl.load(frac_I_ptr + offs_i, mask=mask_i, other=0.0)
        lminP = tl.load(lam_min_P_ptr + offs_i, mask=mask_i, other=0.0)
        cI = tl.load(c_I_ptr + offs_i, mask=mask_i, other=1.0)

        # (A) Axis-aligned isotropic lower bound: lam_min_P * sum_k Delta_k^2
        xmn0 = tl.load(x_min_ptr + offs_i * DIM + 0, mask=mask_i, other=0.0)
        xmx0 = tl.load(x_max_ptr + offs_i * DIM + 0, mask=mask_i, other=0.0)
        d0 = tl.maximum(0.0, tl.maximum(xmn0[None, :] - tmx0[:, None], tmn0[:, None] - xmx0[None, :]))
        axis_sq = d0 * d0

        if DIM >= 2:
            xmn1 = tl.load(x_min_ptr + offs_i * DIM + 1, mask=mask_i, other=0.0)
            xmx1 = tl.load(x_max_ptr + offs_i * DIM + 1, mask=mask_i, other=0.0)
            d1 = tl.maximum(0.0, tl.maximum(xmn1[None, :] - tmx1[:, None], tmn1[:, None] - xmx1[None, :]))
            axis_sq = axis_sq + d1 * d1
        if DIM >= 3:
            xmn2 = tl.load(x_min_ptr + offs_i * DIM + 2, mask=mask_i, other=0.0)
            xmx2 = tl.load(x_max_ptr + offs_i * DIM + 2, mask=mask_i, other=0.0)
            d2 = tl.maximum(0.0, tl.maximum(xmn2[None, :] - tmx2[:, None], tmn2[:, None] - xmx2[None, :]))
            axis_sq = axis_sq + d2 * d2
        if DIM >= 4:
            xmn3 = tl.load(x_min_ptr + offs_i * DIM + 3, mask=mask_i, other=0.0)
            xmx3 = tl.load(x_max_ptr + offs_i * DIM + 3, mask=mask_i, other=0.0)
            d3 = tl.maximum(0.0, tl.maximum(xmn3[None, :] - tmx3[:, None], tmn3[:, None] - xmx3[None, :]))
            axis_sq = axis_sq + d3 * d3
        if DIM >= 5:
            xmn4 = tl.load(x_min_ptr + offs_i * DIM + 4, mask=mask_i, other=0.0)
            xmx4 = tl.load(x_max_ptr + offs_i * DIM + 4, mask=mask_i, other=0.0)
            d4 = tl.maximum(0.0, tl.maximum(xmn4[None, :] - tmx4[:, None], tmn4[:, None] - xmx4[None, :]))
            axis_sq = axis_sq + d4 * d4

        Q_iso = lminP[None, :] * axis_sq

        # (B) Eigenvector projected slabs (single-direction max AND c_I-scaled sum)
        Q_eig_max = tl.zeros([BLOCK_J, BLOCK_I], dtype=tl.float64)
        Q_eig_sum = tl.zeros([BLOCK_J, BLOCK_I], dtype=tl.float64)

        for m in tl.static_range(DIM):
            # V_I layout is (T_I, DIM, DIM), col m is V_I[i, k, m]
            v0 = tl.load(V_I_ptr + (offs_i * DIM + 0) * DIM + m, mask=mask_i, other=0.0)
            proj_c = tc0[:, None] * v0[None, :]
            proj_h = th0[:, None] * tl.abs(v0[None, :])
            if DIM >= 2:
                v1 = tl.load(V_I_ptr + (offs_i * DIM + 1) * DIM + m, mask=mask_i, other=0.0)
                proj_c = proj_c + tc1[:, None] * v1[None, :]
                proj_h = proj_h + th1[:, None] * tl.abs(v1[None, :])
            if DIM >= 3:
                v2 = tl.load(V_I_ptr + (offs_i * DIM + 2) * DIM + m, mask=mask_i, other=0.0)
                proj_c = proj_c + tc2[:, None] * v2[None, :]
                proj_h = proj_h + th2[:, None] * tl.abs(v2[None, :])
            if DIM >= 4:
                v3 = tl.load(V_I_ptr + (offs_i * DIM + 3) * DIM + m, mask=mask_i, other=0.0)
                proj_c = proj_c + tc3[:, None] * v3[None, :]
                proj_h = proj_h + th3[:, None] * tl.abs(v3[None, :])
            if DIM >= 5:
                v4 = tl.load(V_I_ptr + (offs_i * DIM + 4) * DIM + m, mask=mask_i, other=0.0)
                proj_c = proj_c + tc4[:, None] * v4[None, :]
                proj_h = proj_h + th4[:, None] * tl.abs(v4[None, :])

            rho_j = tl.minimum(proj_h, th_rad[:, None])
            vmn_i = tl.load(v_min_ptr + offs_i * DIM + m, mask=mask_i, other=0.0)
            vmx_i = tl.load(v_max_ptr + offs_i * DIM + m, mask=mask_i, other=0.0)
            mu_im = tl.load(mu_I_ptr + offs_i * DIM + m, mask=mask_i, other=1.0)

            gap1 = vmn_i[None, :] - (proj_c + rho_j)
            gap2 = (proj_c - rho_j) - vmx_i[None, :]
            raw_gap = tl.maximum(gap1, gap2)
            # Tiny FP64 dot-product rounding slack so delta never overestimates
            slack = 1e-13 * (tl.abs(proj_c) + tl.abs(vmn_i[None, :]) + tl.abs(vmx_i[None, :]) + 1.0)
            dm = tl.maximum(0.0, raw_gap - slack)
            term = (dm * dm) / mu_im[None, :]
            Q_eig_max = tl.maximum(Q_eig_max, term)
            Q_eig_sum = Q_eig_sum + term

        Q = tl.maximum(Q_iso, tl.maximum(Q_eig_max, Q_eig_sum / cI[None, :]))
        # Conservative 1e-12 multiplicative slack on Q against exp rounding
        log_rbar = lpsi[None, :] - 0.5 * Q * (1.0 - 1e-12)
        rbar = tl.exp(tl.minimum(log_rbar, 700.0))
        rbar = tl.where(mask_i[None, :], rbar, 0.0)

        contrib1 = frac[None, :] * rbar
        rbar_safe = tl.minimum(rbar, 1e150)
        contrib2 = frac[None, :] * rbar_safe * rbar_safe

        cD = cD + tl.sum(contrib1, axis=1)
        cS2 = cS2 + tl.sum(contrib2, axis=1)
        cR = tl.maximum(cR, tl.max(rbar, axis=1))

        is_active = (contrib1 >= tau_tail) & mask_i[None, :]
        sE1 = sE1 + tl.sum(tl.where(is_active, 0.0, contrib1), axis=1)
        sE2 = sE2 + tl.sum(tl.where(is_active, 0.0, contrib2), axis=1)
        sR = tl.maximum(sR, tl.max(tl.where(is_active, 0.0, rbar), axis=1))

        tl.store(
            active_mask_ptr + offs_aj[:, None] * T_I + offs_i[None, :],
            is_active.to(tl.uint8),
            mask=mask_aj[:, None] & mask_i[None, :],
        )

    tl.store(coarse_D_ptr + offs_aj, cD, mask=mask_aj)
    tl.store(coarse_S2_ptr + offs_aj, cS2, mask=mask_aj)
    tl.store(coarse_R_ptr + offs_aj, cR, mask=mask_aj)
    tl.store(skip_eps1_ptr + offs_aj, sE1, mask=mask_aj)
    tl.store(skip_eps2_ptr + offs_aj, sE2, mask=mask_aj)
    tl.store(skip_rmax_ptr + offs_aj, sR, mask=mask_aj)


@triton.jit
def _gauss_kdtree_pass2_kernel(
    X_tile_ptr,        # (T_I, DIM, TILE_SIZE) float64
    P_tri_tile_ptr,    # (T_I, D_SYM, TILE_SIZE) float64
    log_g_tile_ptr,    # (T_I, TILE_SIZE) float64
    s_valid_ptr,       # (T_I, TILE_SIZE) uint8
    Th_tile_ptr,       # (T_J, DIM, TILE_SIZE) float64
    eval_J_ptr,        # (num_eval_J,) int64 — tile indices J to evaluate
    row_ptr,           # (num_eval_J + 1,) int64
    col_idx,           # (nnz,) int64
    skip_eps1_ptr,     # (num_eval_J,) float64
    skip_eps2_ptr,     # (num_eval_J,) float64
    skip_rmax_ptr,     # (num_eval_J,) float64
    out_D_hi_ptr,      # (num_eval_J, TILE_SIZE) float64
    out_D_eval_ptr,    # (num_eval_J, TILE_SIZE) float64
    out_Var_hi_ptr,    # (num_eval_J, TILE_SIZE) float64
    out_R_hi_ptr,      # (num_eval_J, TILE_SIZE) float64
    N_total: tl.constexpr,
    DIM: tl.constexpr,
    D_SYM: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HALF_M: tl.constexpr,
    SUB_N: tl.constexpr,
):
    """
    Pass 2 (Exact FP64): Evaluates ONLY surviving (J, I) tile pairs from CSR list,
    accumulates exact Chan-stabilized FP64 moments, merges skipped-tile zero block
    and Proposition 3 skipped upper bounds into unconditionally sound
    (D_hi, D_eval, Var_hi, R_hi).
    Each program handles HALF_M (=32) atoms of one eval tile J.
    """
    pid = tl.program_id(0)
    ej = pid // 2
    half_id = pid % 2
    j_tile = tl.load(eval_J_ptr + ej)

    m_offs = half_id * HALF_M + tl.arange(0, HALF_M)  # 0..31 or 32..63

    # Preload atom coordinates for these HALF_M atoms
    th_base = j_tile * DIM * TILE_SIZE
    th0 = tl.load(Th_tile_ptr + th_base + 0 * TILE_SIZE + m_offs)
    th1 = tl.load(Th_tile_ptr + th_base + 1 * TILE_SIZE + m_offs) if DIM >= 2 else tl.zeros([HALF_M], dtype=tl.float64)
    th2 = tl.load(Th_tile_ptr + th_base + 2 * TILE_SIZE + m_offs) if DIM >= 3 else tl.zeros([HALF_M], dtype=tl.float64)
    th3 = tl.load(Th_tile_ptr + th_base + 3 * TILE_SIZE + m_offs) if DIM >= 4 else tl.zeros([HALF_M], dtype=tl.float64)
    th4 = tl.load(Th_tile_ptr + th_base + 4 * TILE_SIZE + m_offs) if DIM >= 5 else tl.zeros([HALF_M], dtype=tl.float64)

    n_acc = tl.zeros([HALF_M], dtype=tl.float64)
    mean_acc = tl.zeros([HALF_M], dtype=tl.float64)
    m2_acc = tl.zeros([HALF_M], dtype=tl.float64)
    rmax_acc = tl.zeros([HALF_M], dtype=tl.float64)

    r_start = tl.load(row_ptr + ej)
    r_end = tl.load(row_ptr + ej + 1)

    for ptr in range(r_start, r_end):
        i_tile = tl.load(col_idx + ptr)
        x_base = i_tile * DIM * TILE_SIZE
        p_base = i_tile * D_SYM * TILE_SIZE
        lg_base = i_tile * TILE_SIZE

        for sub in tl.static_range(2):
            n_offs = sub * SUB_N + tl.arange(0, SUB_N)
            v_u8 = tl.load(s_valid_ptr + lg_base + n_offs)
            mask_n = v_u8 != 0
            b_cnt = tl.sum(mask_n.to(tl.float64))
            safe_b_cnt = tl.where(b_cnt > 0.0, b_cnt, 1.0)
            lg = tl.load(log_g_tile_ptr + lg_base + n_offs)
            x0 = tl.load(X_tile_ptr + x_base + 0 * TILE_SIZE + n_offs)
            dx0 = x0[:, None] - th0[None, :]

            if DIM == 1:
                p00 = tl.load(P_tri_tile_ptr + p_base + 0 * TILE_SIZE + n_offs)
                q = p00[:, None] * dx0 * dx0
            elif DIM == 2:
                x1 = tl.load(X_tile_ptr + x_base + 1 * TILE_SIZE + n_offs)
                dx1 = x1[:, None] - th1[None, :]
                p00 = tl.load(P_tri_tile_ptr + p_base + 0 * TILE_SIZE + n_offs)
                p01 = tl.load(P_tri_tile_ptr + p_base + 1 * TILE_SIZE + n_offs)
                p11 = tl.load(P_tri_tile_ptr + p_base + 2 * TILE_SIZE + n_offs)
                q = p00[:, None] * dx0 * dx0 + 2.0 * p01[:, None] * dx0 * dx1 + p11[:, None] * dx1 * dx1
            elif DIM == 3:
                x1 = tl.load(X_tile_ptr + x_base + 1 * TILE_SIZE + n_offs)
                x2 = tl.load(X_tile_ptr + x_base + 2 * TILE_SIZE + n_offs)
                dx1 = x1[:, None] - th1[None, :]
                dx2 = x2[:, None] - th2[None, :]
                p00 = tl.load(P_tri_tile_ptr + p_base + 0 * TILE_SIZE + n_offs)
                p01 = tl.load(P_tri_tile_ptr + p_base + 1 * TILE_SIZE + n_offs)
                p02 = tl.load(P_tri_tile_ptr + p_base + 2 * TILE_SIZE + n_offs)
                p11 = tl.load(P_tri_tile_ptr + p_base + 3 * TILE_SIZE + n_offs)
                p12 = tl.load(P_tri_tile_ptr + p_base + 4 * TILE_SIZE + n_offs)
                p22 = tl.load(P_tri_tile_ptr + p_base + 5 * TILE_SIZE + n_offs)
                q = (
                    p00[:, None] * dx0 * dx0 + p11[:, None] * dx1 * dx1 + p22[:, None] * dx2 * dx2
                    + 2.0 * (p01[:, None] * dx0 * dx1 + p02[:, None] * dx0 * dx2 + p12[:, None] * dx1 * dx2)
                )
            elif DIM == 4:
                x1 = tl.load(X_tile_ptr + x_base + 1 * TILE_SIZE + n_offs)
                x2 = tl.load(X_tile_ptr + x_base + 2 * TILE_SIZE + n_offs)
                x3 = tl.load(X_tile_ptr + x_base + 3 * TILE_SIZE + n_offs)
                dx1 = x1[:, None] - th1[None, :]
                dx2 = x2[:, None] - th2[None, :]
                dx3 = x3[:, None] - th3[None, :]
                p00 = tl.load(P_tri_tile_ptr + p_base + 0 * TILE_SIZE + n_offs)
                p01 = tl.load(P_tri_tile_ptr + p_base + 1 * TILE_SIZE + n_offs)
                p02 = tl.load(P_tri_tile_ptr + p_base + 2 * TILE_SIZE + n_offs)
                p03 = tl.load(P_tri_tile_ptr + p_base + 3 * TILE_SIZE + n_offs)
                p11 = tl.load(P_tri_tile_ptr + p_base + 4 * TILE_SIZE + n_offs)
                p12 = tl.load(P_tri_tile_ptr + p_base + 5 * TILE_SIZE + n_offs)
                p13 = tl.load(P_tri_tile_ptr + p_base + 6 * TILE_SIZE + n_offs)
                p22 = tl.load(P_tri_tile_ptr + p_base + 7 * TILE_SIZE + n_offs)
                p23 = tl.load(P_tri_tile_ptr + p_base + 8 * TILE_SIZE + n_offs)
                p33 = tl.load(P_tri_tile_ptr + p_base + 9 * TILE_SIZE + n_offs)
                q = (
                    p00[:, None] * dx0 * dx0 + p11[:, None] * dx1 * dx1 + p22[:, None] * dx2 * dx2 + p33[:, None] * dx3 * dx3
                    + 2.0 * (
                        p01[:, None] * dx0 * dx1 + p02[:, None] * dx0 * dx2 + p03[:, None] * dx0 * dx3
                        + p12[:, None] * dx1 * dx2 + p13[:, None] * dx1 * dx3 + p23[:, None] * dx2 * dx3
                    )
                )
            else:  # DIM == 5
                x1 = tl.load(X_tile_ptr + x_base + 1 * TILE_SIZE + n_offs)
                x2 = tl.load(X_tile_ptr + x_base + 2 * TILE_SIZE + n_offs)
                x3 = tl.load(X_tile_ptr + x_base + 3 * TILE_SIZE + n_offs)
                x4 = tl.load(X_tile_ptr + x_base + 4 * TILE_SIZE + n_offs)
                dx1 = x1[:, None] - th1[None, :]
                dx2 = x2[:, None] - th2[None, :]
                dx3 = x3[:, None] - th3[None, :]
                dx4 = x4[:, None] - th4[None, :]
                p00 = tl.load(P_tri_tile_ptr + p_base + 0 * TILE_SIZE + n_offs)
                p01 = tl.load(P_tri_tile_ptr + p_base + 1 * TILE_SIZE + n_offs)
                p02 = tl.load(P_tri_tile_ptr + p_base + 2 * TILE_SIZE + n_offs)
                p03 = tl.load(P_tri_tile_ptr + p_base + 3 * TILE_SIZE + n_offs)
                p04 = tl.load(P_tri_tile_ptr + p_base + 4 * TILE_SIZE + n_offs)
                p11 = tl.load(P_tri_tile_ptr + p_base + 5 * TILE_SIZE + n_offs)
                p12 = tl.load(P_tri_tile_ptr + p_base + 6 * TILE_SIZE + n_offs)
                p13 = tl.load(P_tri_tile_ptr + p_base + 7 * TILE_SIZE + n_offs)
                p14 = tl.load(P_tri_tile_ptr + p_base + 8 * TILE_SIZE + n_offs)
                p22 = tl.load(P_tri_tile_ptr + p_base + 9 * TILE_SIZE + n_offs)
                p23 = tl.load(P_tri_tile_ptr + p_base + 10 * TILE_SIZE + n_offs)
                p24 = tl.load(P_tri_tile_ptr + p_base + 11 * TILE_SIZE + n_offs)
                p33 = tl.load(P_tri_tile_ptr + p_base + 12 * TILE_SIZE + n_offs)
                p34 = tl.load(P_tri_tile_ptr + p_base + 13 * TILE_SIZE + n_offs)
                p44 = tl.load(P_tri_tile_ptr + p_base + 14 * TILE_SIZE + n_offs)
                q = (
                    p00[:, None] * dx0 * dx0 + p11[:, None] * dx1 * dx1 + p22[:, None] * dx2 * dx2
                    + p33[:, None] * dx3 * dx3 + p44[:, None] * dx4 * dx4
                    + 2.0 * (
                        p01[:, None] * dx0 * dx1 + p02[:, None] * dx0 * dx2 + p03[:, None] * dx0 * dx3 + p04[:, None] * dx0 * dx4
                        + p12[:, None] * dx1 * dx2 + p13[:, None] * dx1 * dx3 + p14[:, None] * dx1 * dx4
                        + p23[:, None] * dx2 * dx3 + p24[:, None] * dx2 * dx4 + p34[:, None] * dx3 * dx4
                    )
                )

            q = tl.maximum(q, 0.0)
            r = tl.exp(tl.minimum(-0.5 * q - lg[:, None], 690.0))
            r = tl.where(mask_n[:, None], r, 0.0)

            t_sum = tl.sum(r, axis=0)
            t_mean = t_sum / safe_b_cnt
            diff = tl.where(mask_n[:, None], r - t_mean[None, :], 0.0)
            diff_c = tl.minimum(tl.maximum(diff, -1e150), 1e150)
            t_m2 = tl.sum(diff_c * diff_c, axis=0)
            t_rmax = tl.max(r, axis=0)

            n_new = n_acc + b_cnt
            safe_n_new = tl.where(n_new > 0.0, n_new, 1.0)
            delta_m = t_mean - mean_acc
            delta_mc = tl.minimum(tl.maximum(delta_m, -1e150), 1e150)
            mean_acc = tl.where(b_cnt > 0.0, mean_acc + delta_m * (b_cnt / safe_n_new), mean_acc)
            m2_acc = tl.where(b_cnt > 0.0, m2_acc + t_m2 + delta_mc * delta_mc * (n_acc * b_cnt / safe_n_new), m2_acc)
            n_acc = n_new
            rmax_acc = tl.maximum(rmax_acc, t_rmax)

    # Merge the (N_total - n_acc) skipped samples treated as 0 for exact zero-filled variance
    n_skip = tl.maximum(0.0, float(N_total) - n_acc)
    D_eval = mean_acc * (n_acc / float(N_total))
    m2_full = m2_acc + mean_acc * mean_acc * (n_acc * n_skip / float(N_total))
    Var_eval = m2_full / float(N_total)

    eps1 = tl.load(skip_eps1_ptr + ej)
    eps2 = tl.load(skip_eps2_ptr + ej)
    rmax_s = tl.load(skip_rmax_ptr + ej)

    out_base = ej * TILE_SIZE + m_offs
    tl.store(out_D_hi_ptr + out_base, D_eval + eps1)
    tl.store(out_D_eval_ptr + out_base, D_eval)
    tl.store(out_Var_hi_ptr + out_base, Var_eval + eps2)
    tl.store(out_R_hi_ptr + out_base, tl.maximum(rmax_acc, rmax_s))


def gauss_kdtree_price_gpu(
    idx: GaussianTiledIndex,
    log_g: torch.Tensor,            # (N,) float64
    alive_atom_mask: Optional[torch.Tensor] = None,  # (M,) bool
    tau_tail_total: float = 1e-14,
    allow_whole_tile_skip: bool = True,
    return_stats: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Two-pass Scale-Stratified KD-Tree B&B native FP64 Gaussian dual pricer.
    Returns (D_hi, D_eval, Var_hi, R_hi, stats) in original atom order (M,).
    """
    device = log_g.device
    N, M, d, B = idx.N, idx.M, idx.d, idx.tile_size
    T_I, T_J = idx.T_I, idx.T_J

    t0 = time.perf_counter()

    # Sample tile log_g and log_psi_max_I = -min_{i in B_I} log_g_i
    log_g_tile = log_g[idx.sample_orig_idx].contiguous()  # (T_I, B)
    inf_val = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    min_lg = torch.where(idx.sample_valid, log_g_tile, inf_val).min(dim=1).values
    log_psi_I = (-min_lg).contiguous()
    frac_I = (idx.sample_counts.to(torch.float64) / float(N)).contiguous()

    # Determine alive atom tiles
    if alive_atom_mask is not None:
        tile_has_alive = (alive_atom_mask[idx.atom_orig_idx] & idx.atom_valid).any(dim=1)
        alive_J = torch.nonzero(tile_has_alive, as_tuple=False).squeeze(1).contiguous()
    else:
        alive_J = torch.arange(T_J, device=device, dtype=torch.int64)
    num_alive_J = int(alive_J.numel())

    # Initialize outputs in original atom order
    D_hi = torch.zeros(M, device=device, dtype=torch.float64)
    D_eval = torch.zeros(M, device=device, dtype=torch.float64)
    Var_hi = torch.zeros(M, device=device, dtype=torch.float64)
    R_hi = torch.zeros(M, device=device, dtype=torch.float64)

    if num_alive_J == 0:
        return D_hi, D_eval, Var_hi, R_hi, {"num_alive_J": 0, "pair_survival_frac": 0.0}

    # Pass 1: Exact tile upper bounds
    tau_tail = tau_tail_total / max(1, T_I)
    active_mask = torch.empty((num_alive_J, T_I), device=device, dtype=torch.uint8)
    coarse_D = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    coarse_S2 = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    coarse_R = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    skip_eps1 = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    skip_eps2 = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    skip_rmax = torch.empty(num_alive_J, device=device, dtype=torch.float64)

    BLOCK_J = 16
    BLOCK_I = 64
    _gauss_tile_bound_kernel[(triton.cdiv(num_alive_J, BLOCK_J),)](
        idx.x_min, idx.x_max, idx.lam_min_P,
        idx.V_I, idx.v_min, idx.v_max, idx.mu_I, idx.c_I,
        log_psi_I, frac_I,
        idx.th_min, idx.th_max, idx.th_center, idx.th_half, idx.th_rad,
        alive_J, num_alive_J,
        active_mask, coarse_D, coarse_S2, coarse_R, skip_eps1, skip_eps2, skip_rmax,
        T_I=T_I, tau_tail=tau_tail, DIM=d, BLOCK_J=BLOCK_J, BLOCK_I=BLOCK_I,
        num_warps=4,
    )

    if return_stats:
        torch.cuda.synchronize()
    t_pass1 = time.perf_counter()

    # Whole-tile skip for atom tiles with coarse_D <= 1.0 (cannot violate KKT!)
    if allow_whole_tile_skip:
        need_eval = coarse_D > 1.0
    else:
        need_eval = torch.ones(num_alive_J, device=device, dtype=torch.bool)

    skipped_aj = torch.nonzero(~need_eval, as_tuple=False).squeeze(1)
    if skipped_aj.numel() > 0:
        sk_J = alive_J[skipped_aj]
        sk_valid = idx.atom_valid[sk_J]
        sk_orig = idx.atom_orig_idx[sk_J][sk_valid]
        D_hi[sk_orig] = coarse_D[skipped_aj][:, None].expand(-1, B)[sk_valid]
        D_eval[sk_orig] = 0.0
        Var_hi[sk_orig] = coarse_S2[skipped_aj][:, None].expand(-1, B)[sk_valid]
        R_hi[sk_orig] = coarse_R[skipped_aj][:, None].expand(-1, B)[sk_valid]

    eval_aj = torch.nonzero(need_eval, as_tuple=False).squeeze(1)
    num_eval_J = int(eval_aj.numel())
    nnz_pairs = 0

    if num_eval_J > 0:
        eval_J = alive_J[eval_aj].contiguous()
        eval_mask = active_mask[eval_aj]  # (num_eval_J, T_I)
        counts = eval_mask.sum(dim=1, dtype=torch.int64)
        row_ptr = torch.zeros(num_eval_J + 1, device=device, dtype=torch.int64)
        torch.cumsum(counts, dim=0, out=row_ptr[1:])
        nnz_pairs = int(row_ptr[-1].item())

        if nnz_pairs > 0:
            nz = torch.nonzero(eval_mask, as_tuple=False)
            col_idx = nz[:, 1].contiguous()
        else:
            col_idx = torch.empty(0, device=device, dtype=torch.int64)

        out_D_hi_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)
        out_D_eval_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)
        out_Var_hi_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)
        out_R_hi_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)

        D_sym = d * (d + 1) // 2
        s_valid_u8 = idx.sample_valid.to(torch.uint8).contiguous()
        _gauss_kdtree_pass2_kernel[(2 * num_eval_J,)](
            idx.X_tile, idx.P_tri_tile, log_g_tile, s_valid_u8, idx.Theta_tile,
            eval_J, row_ptr, col_idx,
            skip_eps1[eval_aj].contiguous(),
            skip_eps2[eval_aj].contiguous(),
            skip_rmax[eval_aj].contiguous(),
            out_D_hi_t, out_D_eval_t, out_Var_hi_t, out_R_hi_t,
            N_total=N, DIM=d, D_SYM=D_sym, TILE_SIZE=B, HALF_M=B // 2, SUB_N=B // 2,
            num_warps=4,
        )

        ev_valid = idx.atom_valid[eval_J]
        ev_orig = idx.atom_orig_idx[eval_J][ev_valid]
        D_hi[ev_orig] = out_D_hi_t[ev_valid]
        D_eval[ev_orig] = out_D_eval_t[ev_valid]
        Var_hi[ev_orig] = out_Var_hi_t[ev_valid]
        R_hi[ev_orig] = out_R_hi_t[ev_valid]

    if return_stats:
        torch.cuda.synchronize()
    t_end = time.perf_counter()

    total_tile_pairs = T_I * T_J
    alive_tile_pairs = T_I * num_alive_J
    raw_active_pairs = int(active_mask.sum().item()) if return_stats else nnz_pairs
    stats: Dict[str, Any] = {
        "T_I": T_I,
        "T_J": T_J,
        "num_alive_J": num_alive_J,
        "num_eval_J": num_eval_J,
        "whole_tile_skipped_J": int(skipped_aj.numel()),
        "nnz_eval_pairs": nnz_pairs,
        "raw_active_pairs": raw_active_pairs,
        "total_tile_pairs": total_tile_pairs,
        "effective_pair_survival_frac": nnz_pairs / max(1, total_tile_pairs),
        "raw_pair_survival_frac": raw_active_pairs / max(1, alive_tile_pairs),
        "pass1_ms": (t_pass1 - t0) * 1000.0,
        "pass2_ms": (t_end - t_pass1) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
    }
    return D_hi, D_eval, Var_hi, R_hi, stats


# =============================================================================
# 4. Native FP64 Triton Kernels — Varying-Exposure Poisson
# =============================================================================

@triton.jit
def _poisson_phi_device(yhat, theta):
    """Exact factorial-free KL kernel phi(yhat, theta) = theta - yhat - yhat*log(theta/yhat) >= 0."""
    safe_y = tl.where(yhat > 0.0, yhat, 1.0)
    u = theta / safe_y
    diff = u - 1.0
    # Taylor expansion for |u - 1| < 1e-4 prevents catastrophic cancellation
    small_phi = safe_y * (0.5 * diff * diff - (1.0 / 3.0) * diff * diff * diff + 0.25 * diff * diff * diff * diff)
    std_phi = theta - safe_y - safe_y * tl.log(tl.maximum(u, 1e-300))
    pos_phi = tl.where(tl.abs(diff) < 1e-4, small_phi, std_phi)
    phi = tl.where(yhat > 0.0, pos_phi, theta)
    return tl.maximum(phi, 0.0)


@triton.jit
def _poisson_brute_pricer_kernel(
    s_ptr, yhat_ptr, log_g_ptr, th_ptr,
    out_D_ptr, out_Var_ptr, out_R_ptr,
    N: tl.constexpr,
    M,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    th = tl.load(th_ptr + offs_m, mask=mask_m, other=1.0)

    n_acc = tl.zeros([BLOCK_M], dtype=tl.float64)
    mean_acc = tl.zeros([BLOCK_M], dtype=tl.float64)
    m2_acc = tl.zeros([BLOCK_M], dtype=tl.float64)
    rmax_acc = tl.zeros([BLOCK_M], dtype=tl.float64)

    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        b_cnt = tl.sum(mask_n.to(tl.float64))

        s_i = tl.load(s_ptr + offs_n, mask=mask_n, other=1.0)
        yh_i = tl.load(yhat_ptr + offs_n, mask=mask_n, other=0.0)
        lg_i = tl.load(log_g_ptr + offs_n, mask=mask_n, other=0.0)

        phi = _poisson_phi_device(yh_i[:, None], th[None, :])
        r = tl.exp(tl.minimum(-s_i[:, None] * phi - lg_i[:, None], 690.0))
        r = tl.where(mask_n[:, None], r, 0.0)

        t_sum = tl.sum(r, axis=0)
        t_mean = t_sum / b_cnt
        diff = tl.where(mask_n[:, None], r - t_mean[None, :], 0.0)
        diff_c = tl.minimum(tl.maximum(diff, -1e150), 1e150)
        t_m2 = tl.sum(diff_c * diff_c, axis=0)
        t_rmax = tl.max(r, axis=0)

        delta_m = t_mean - mean_acc
        delta_mc = tl.minimum(tl.maximum(delta_m, -1e150), 1e150)
        n_new = n_acc + b_cnt
        mean_acc = mean_acc + delta_m * (b_cnt / n_new)
        m2_acc = m2_acc + t_m2 + delta_mc * delta_mc * (n_acc * b_cnt / n_new)
        n_acc = n_new
        rmax_acc = tl.maximum(rmax_acc, t_rmax)

    tl.store(out_D_ptr + offs_m, mean_acc, mask=mask_m)
    tl.store(out_Var_ptr + offs_m, m2_acc / float(N), mask=mask_m)
    tl.store(out_R_ptr + offs_m, rmax_acc, mask=mask_m)


def poisson_brute_price_gpu(
    s: torch.Tensor,
    yhat: torch.Tensor,
    log_g: torch.Tensor,
    Theta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = int(s.numel())
    M = int(Theta.numel())
    device = s.device
    out_D = torch.empty(M, device=device, dtype=torch.float64)
    out_Var = torch.empty(M, device=device, dtype=torch.float64)
    out_R = torch.empty(M, device=device, dtype=torch.float64)
    BLOCK_M = 32
    BLOCK_N = 32
    _poisson_brute_pricer_kernel[(triton.cdiv(M, BLOCK_M),)](
        s, yhat, log_g, Theta, out_D, out_Var, out_R,
        N=N, M=M, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out_D, out_Var, out_R


@triton.jit
def _poisson_tile_bound_kernel(
    s_min_ptr, yhat_min_ptr, yhat_max_ptr, log_psi_ptr, frac_I_ptr,
    th_min_ptr, th_max_ptr,
    alive_J_ptr, num_alive_J,
    active_mask_ptr,
    coarse_D_ptr, coarse_S2_ptr, coarse_R_ptr,
    skip_eps1_ptr, skip_eps2_ptr, skip_rmax_ptr,
    T_I,
    tau_tail: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_j = tl.program_id(0)
    offs_aj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_aj = offs_aj < num_alive_J
    j_idx = tl.load(alive_J_ptr + offs_aj, mask=mask_aj, other=0)

    b0 = tl.load(th_min_ptr + j_idx, mask=mask_aj, other=1.0)  # (BLOCK_J,)
    b1 = tl.load(th_max_ptr + j_idx, mask=mask_aj, other=1.0)

    cD = tl.zeros([BLOCK_J], dtype=tl.float64)
    cS2 = tl.zeros([BLOCK_J], dtype=tl.float64)
    cR = tl.zeros([BLOCK_J], dtype=tl.float64)
    sE1 = tl.zeros([BLOCK_J], dtype=tl.float64)
    sE2 = tl.zeros([BLOCK_J], dtype=tl.float64)
    sR = tl.zeros([BLOCK_J], dtype=tl.float64)

    for start_i in range(0, T_I, BLOCK_I):
        offs_i = start_i + tl.arange(0, BLOCK_I)
        mask_i = offs_i < T_I

        smin = tl.load(s_min_ptr + offs_i, mask=mask_i, other=0.0)
        a0 = tl.load(yhat_min_ptr + offs_i, mask=mask_i, other=0.0)
        a1 = tl.load(yhat_max_ptr + offs_i, mask=mask_i, other=0.0)
        lpsi = tl.load(log_psi_ptr + offs_i, mask=mask_i, other=-1e9)
        frac = tl.load(frac_I_ptr + offs_i, mask=mask_i, other=0.0)

        # Interval min of phi([a0, a1], [b0, b1])
        case_low = a1[None, :] < b0[:, None]   # all yhat < theta -> (a1, b0)
        case_high = b1[:, None] < a0[None, :]  # all theta < yhat -> (a0, b1)
        phi_low = _poisson_phi_device(a1[None, :], b0[:, None])
        phi_high = _poisson_phi_device(a0[None, :], b1[:, None])
        phi_min = tl.where(case_low, phi_low, tl.where(case_high, phi_high, 0.0))

        log_rbar = lpsi[None, :] - smin[None, :] * phi_min * (1.0 - 1e-12)
        rbar = tl.exp(tl.minimum(log_rbar, 700.0))
        rbar = tl.where(mask_i[None, :], rbar, 0.0)

        contrib1 = frac[None, :] * rbar
        rbar_safe = tl.minimum(rbar, 1e150)
        contrib2 = frac[None, :] * rbar_safe * rbar_safe

        cD = cD + tl.sum(contrib1, axis=1)
        cS2 = cS2 + tl.sum(contrib2, axis=1)
        cR = tl.maximum(cR, tl.max(rbar, axis=1))

        is_active = (contrib1 >= tau_tail) & mask_i[None, :]
        sE1 = sE1 + tl.sum(tl.where(is_active, 0.0, contrib1), axis=1)
        sE2 = sE2 + tl.sum(tl.where(is_active, 0.0, contrib2), axis=1)
        sR = tl.maximum(sR, tl.max(tl.where(is_active, 0.0, rbar), axis=1))

        tl.store(
            active_mask_ptr + offs_aj[:, None] * T_I + offs_i[None, :],
            is_active.to(tl.uint8),
            mask=mask_aj[:, None] & mask_i[None, :],
        )

    tl.store(coarse_D_ptr + offs_aj, cD, mask=mask_aj)
    tl.store(coarse_S2_ptr + offs_aj, cS2, mask=mask_aj)
    tl.store(coarse_R_ptr + offs_aj, cR, mask=mask_aj)
    tl.store(skip_eps1_ptr + offs_aj, sE1, mask=mask_aj)
    tl.store(skip_eps2_ptr + offs_aj, sE2, mask=mask_aj)
    tl.store(skip_rmax_ptr + offs_aj, sR, mask=mask_aj)


@triton.jit
def _poisson_kdtree_pass2_kernel(
    s_tile_ptr, yhat_tile_ptr, log_g_tile_ptr, s_valid_ptr,
    th_tile_ptr,
    eval_J_ptr, row_ptr, col_idx,
    skip_eps1_ptr, skip_eps2_ptr, skip_rmax_ptr,
    out_D_hi_ptr, out_D_eval_ptr, out_Var_hi_ptr, out_R_hi_ptr,
    N_total: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HALF_M: tl.constexpr,
    SUB_N: tl.constexpr,
):
    pid = tl.program_id(0)
    ej = pid // 2
    half_id = pid % 2
    j_tile = tl.load(eval_J_ptr + ej)
    m_offs = half_id * HALF_M + tl.arange(0, HALF_M)

    th = tl.load(th_tile_ptr + j_tile * TILE_SIZE + m_offs)

    n_acc = tl.zeros([HALF_M], dtype=tl.float64)
    mean_acc = tl.zeros([HALF_M], dtype=tl.float64)
    m2_acc = tl.zeros([HALF_M], dtype=tl.float64)
    rmax_acc = tl.zeros([HALF_M], dtype=tl.float64)

    r_start = tl.load(row_ptr + ej)
    r_end = tl.load(row_ptr + ej + 1)

    for ptr in range(r_start, r_end):
        i_tile = tl.load(col_idx + ptr)
        base = i_tile * TILE_SIZE
        for sub in tl.static_range(2):
            n_offs = sub * SUB_N + tl.arange(0, SUB_N)
            mask_n = tl.load(s_valid_ptr + base + n_offs) != 0
            b_cnt = tl.sum(mask_n.to(tl.float64))
            safe_b_cnt = tl.where(b_cnt > 0.0, b_cnt, 1.0)
            s_i = tl.load(s_tile_ptr + base + n_offs)
            yh_i = tl.load(yhat_tile_ptr + base + n_offs)
            lg_i = tl.load(log_g_tile_ptr + base + n_offs)

            phi = _poisson_phi_device(yh_i[:, None], th[None, :])
            r = tl.exp(tl.minimum(-s_i[:, None] * phi - lg_i[:, None], 690.0))
            r = tl.where(mask_n[:, None], r, 0.0)

            t_sum = tl.sum(r, axis=0)
            t_mean = t_sum / safe_b_cnt
            diff = tl.where(mask_n[:, None], r - t_mean[None, :], 0.0)
            diff_c = tl.minimum(tl.maximum(diff, -1e150), 1e150)
            t_m2 = tl.sum(diff_c * diff_c, axis=0)
            t_rmax = tl.max(r, axis=0)

            n_new = n_acc + b_cnt
            safe_n_new = tl.where(n_new > 0.0, n_new, 1.0)
            delta_m = t_mean - mean_acc
            delta_mc = tl.minimum(tl.maximum(delta_m, -1e150), 1e150)
            mean_acc = tl.where(b_cnt > 0.0, mean_acc + delta_m * (b_cnt / safe_n_new), mean_acc)
            m2_acc = tl.where(b_cnt > 0.0, m2_acc + t_m2 + delta_mc * delta_mc * (n_acc * b_cnt / safe_n_new), m2_acc)
            n_acc = n_new
            rmax_acc = tl.maximum(rmax_acc, t_rmax)

    n_skip = tl.maximum(0.0, float(N_total) - n_acc)
    D_eval = mean_acc * (n_acc / float(N_total))
    m2_full = m2_acc + mean_acc * mean_acc * (n_acc * n_skip / float(N_total))
    Var_eval = m2_full / float(N_total)

    eps1 = tl.load(skip_eps1_ptr + ej)
    eps2 = tl.load(skip_eps2_ptr + ej)
    rmax_s = tl.load(skip_rmax_ptr + ej)

    out_base = ej * TILE_SIZE + m_offs
    tl.store(out_D_hi_ptr + out_base, D_eval + eps1)
    tl.store(out_D_eval_ptr + out_base, D_eval)
    tl.store(out_Var_hi_ptr + out_base, Var_eval + eps2)
    tl.store(out_R_hi_ptr + out_base, tl.maximum(rmax_acc, rmax_s))


def poisson_kdtree_price_gpu(
    idx: PoissonTiledIndex,
    log_g: torch.Tensor,
    alive_atom_mask: Optional[torch.Tensor] = None,
    tau_tail_total: float = 1e-14,
    allow_whole_tile_skip: bool = True,
    return_stats: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    device = log_g.device
    N, M, B = idx.N, idx.M, idx.tile_size
    T_I, T_J = idx.T_I, idx.T_J

    t0 = time.perf_counter()
    log_g_tile = log_g[idx.sample_orig_idx].contiguous()
    inf_val = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    min_lg = torch.where(idx.sample_valid, log_g_tile, inf_val).min(dim=1).values
    log_psi_I = (-min_lg).contiguous()
    frac_I = (idx.sample_counts.to(torch.float64) / float(N)).contiguous()

    if alive_atom_mask is not None:
        tile_has_alive = (alive_atom_mask[idx.atom_orig_idx] & idx.atom_valid).any(dim=1)
        alive_J = torch.nonzero(tile_has_alive, as_tuple=False).squeeze(1).contiguous()
    else:
        alive_J = torch.arange(T_J, device=device, dtype=torch.int64)
    num_alive_J = int(alive_J.numel())

    D_hi = torch.zeros(M, device=device, dtype=torch.float64)
    D_eval = torch.zeros(M, device=device, dtype=torch.float64)
    Var_hi = torch.zeros(M, device=device, dtype=torch.float64)
    R_hi = torch.zeros(M, device=device, dtype=torch.float64)

    if num_alive_J == 0:
        return D_hi, D_eval, Var_hi, R_hi, {"num_alive_J": 0, "effective_pair_survival_frac": 0.0}

    tau_tail = tau_tail_total / max(1, T_I)
    active_mask = torch.empty((num_alive_J, T_I), device=device, dtype=torch.uint8)
    coarse_D = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    coarse_S2 = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    coarse_R = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    skip_eps1 = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    skip_eps2 = torch.empty(num_alive_J, device=device, dtype=torch.float64)
    skip_rmax = torch.empty(num_alive_J, device=device, dtype=torch.float64)

    BLOCK_J = 32
    BLOCK_I = 64
    _poisson_tile_bound_kernel[(triton.cdiv(num_alive_J, BLOCK_J),)](
        idx.s_min, idx.yhat_min, idx.yhat_max, log_psi_I, frac_I,
        idx.theta_min, idx.theta_max,
        alive_J, num_alive_J,
        active_mask, coarse_D, coarse_S2, coarse_R, skip_eps1, skip_eps2, skip_rmax,
        T_I=T_I, tau_tail=tau_tail, BLOCK_J=BLOCK_J, BLOCK_I=BLOCK_I,
        num_warps=4,
    )

    if return_stats:
        torch.cuda.synchronize()
    t_pass1 = time.perf_counter()

    need_eval = (coarse_D > 1.0) if allow_whole_tile_skip else torch.ones(num_alive_J, device=device, dtype=torch.bool)
    skipped_aj = torch.nonzero(~need_eval, as_tuple=False).squeeze(1)
    if skipped_aj.numel() > 0:
        sk_J = alive_J[skipped_aj]
        sk_valid = idx.atom_valid[sk_J]
        sk_orig = idx.atom_orig_idx[sk_J][sk_valid]
        D_hi[sk_orig] = coarse_D[skipped_aj][:, None].expand(-1, B)[sk_valid]
        D_eval[sk_orig] = 0.0
        Var_hi[sk_orig] = coarse_S2[skipped_aj][:, None].expand(-1, B)[sk_valid]
        R_hi[sk_orig] = coarse_R[skipped_aj][:, None].expand(-1, B)[sk_valid]

    eval_aj = torch.nonzero(need_eval, as_tuple=False).squeeze(1)
    num_eval_J = int(eval_aj.numel())
    nnz_pairs = 0

    if num_eval_J > 0:
        eval_J = alive_J[eval_aj].contiguous()
        eval_mask = active_mask[eval_aj]
        counts = eval_mask.sum(dim=1, dtype=torch.int64)
        row_ptr = torch.zeros(num_eval_J + 1, device=device, dtype=torch.int64)
        torch.cumsum(counts, dim=0, out=row_ptr[1:])
        nnz_pairs = int(row_ptr[-1].item())
        col_idx = torch.nonzero(eval_mask, as_tuple=False)[:, 1].contiguous() if nnz_pairs > 0 else torch.empty(0, device=device, dtype=torch.int64)

        out_D_hi_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)
        out_D_eval_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)
        out_Var_hi_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)
        out_R_hi_t = torch.empty((num_eval_J, B), device=device, dtype=torch.float64)

        _poisson_kdtree_pass2_kernel[(2 * num_eval_J,)](
            idx.s_tile, idx.yhat_tile, log_g_tile, idx.sample_valid.to(torch.uint8).contiguous(),
            idx.theta_tile,
            eval_J, row_ptr, col_idx,
            skip_eps1[eval_aj].contiguous(),
            skip_eps2[eval_aj].contiguous(),
            skip_rmax[eval_aj].contiguous(),
            out_D_hi_t, out_D_eval_t, out_Var_hi_t, out_R_hi_t,
            N_total=N, TILE_SIZE=B, HALF_M=B // 2, SUB_N=B // 2,
            num_warps=4,
        )

        ev_valid = idx.atom_valid[eval_J]
        ev_orig = idx.atom_orig_idx[eval_J][ev_valid]
        D_hi[ev_orig] = out_D_hi_t[ev_valid]
        D_eval[ev_orig] = out_D_eval_t[ev_valid]
        Var_hi[ev_orig] = out_Var_hi_t[ev_valid]
        R_hi[ev_orig] = out_R_hi_t[ev_valid]

    if return_stats:
        torch.cuda.synchronize()
    t_end = time.perf_counter()

    total_tile_pairs = T_I * T_J
    alive_tile_pairs = T_I * num_alive_J
    raw_active_pairs = int(active_mask.sum().item()) if return_stats else nnz_pairs
    stats: Dict[str, Any] = {
        "T_I": T_I,
        "T_J": T_J,
        "num_alive_J": num_alive_J,
        "num_eval_J": num_eval_J,
        "whole_tile_skipped_J": int(skipped_aj.numel()),
        "nnz_eval_pairs": nnz_pairs,
        "raw_active_pairs": raw_active_pairs,
        "total_tile_pairs": total_tile_pairs,
        "effective_pair_survival_frac": nnz_pairs / max(1, total_tile_pairs),
        "raw_pair_survival_frac": raw_active_pairs / max(1, alive_tile_pairs),
        "pass1_ms": (t_pass1 - t0) * 1000.0,
        "pass2_ms": (t_end - t_pass1) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
    }
    return D_hi, D_eval, Var_hi, R_hi, stats


# =============================================================================
# 5. Active-Support Matrix Evaluation & Tier-3 FP64 Projected Newton Solver
# =============================================================================

def eval_gaussian_logL_active(
    X: torch.Tensor,         # (N, d)
    P: torch.Tensor,         # (N, d, d)
    Theta_A: torch.Tensor,   # (k, d)
    chunk_n: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute row-shifted exact FP64 likelihood matrix L_hat (N, k) and row shifts
    m (N,) using direct cancellation-free (x - th)^T P (x - th) quadratic forms
    (avoiding catastrophic cancellation in x^T P x - 2 x^T P th + th^T P th when
    ||x|| >> sigma_min).
    """
    N, d = X.shape
    k = Theta_A.shape[0]
    device = X.device
    L_hat = torch.empty((N, k), device=device, dtype=torch.float64)
    row_m = torch.empty(N, device=device, dtype=torch.float64)

    eff_chunk = max(128, min(chunk_n, 2_000_000 // max(1, k * d)))
    for s in range(0, N, eff_chunk):
        e = min(N, s + eff_chunk)
        Xc = X[s:e]                                    # (c, d)
        Pc = P[s:e]                                    # (c, d, d)
        diff = Xc[:, None, :] - Theta_A[None, :, :]    # (c, k, d)
        Pdiff = torch.einsum("nij,nkj->nki", Pc, diff) # (c, k, d)
        q = (diff * Pdiff).sum(dim=-1).clamp_min(0.0)  # (c, k)
        log_tilde = -0.5 * q
        m = log_tilde.max(dim=1).values
        row_m[s:e] = m
        L_hat[s:e] = torch.exp(log_tilde - m[:, None])
    return L_hat, row_m


def eval_poisson_logL_active(
    y: torch.Tensor,         # (N,)
    s: torch.Tensor,         # (N,)
    Theta_A: torch.Tensor,   # (k,)
    chunk_n: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-shifted exact FP64 Poisson likelihood matrix L_hat (N, k) & row shifts."""
    N = int(y.numel())
    k = int(Theta_A.numel())
    device = y.device
    yhat = y / s
    L_hat = torch.empty((N, k), device=device, dtype=torch.float64)
    row_m = torch.empty(N, device=device, dtype=torch.float64)

    for st in range(0, N, chunk_n):
        en = min(N, st + chunk_n)
        sc = s[st:en, None]
        yhc = yhat[st:en, None]
        safe_y = torch.where(yhc > 0.0, yhc, torch.ones_like(yhc))
        u = Theta_A[None, :] / safe_y
        diff = u - 1.0
        small_phi = safe_y * (0.5 * diff**2 - (1.0 / 3.0) * diff**3 + 0.25 * diff**4)
        std_phi = Theta_A[None, :] - safe_y - safe_y * torch.log(u.clamp_min(1e-300))
        pos_phi = torch.where(diff.abs() < 1e-4, small_phi, std_phi)
        phi = torch.where(yhc > 0.0, pos_phi, Theta_A[None, :]).clamp_min(0.0)
        log_tilde = -sc * phi
        m = log_tilde.max(dim=1).values
        row_m[st:en] = m
        L_hat[st:en] = torch.exp(log_tilde - m[:, None])
    return L_hat, row_m


def _solve_simplex_qp_active_set(
    H: torch.Tensor,
    g: torch.Tensor,
    w0: torch.Tensor,
    max_iter: int = 120,
    tol: float = 1e-13,
) -> torch.Tensor:
    """
    Solve strictly convex simplex QP in cancellation-free step coordinates p = v - w0:
        min_{p} 0.5 * p^T H p + g^T p   s.t.  w0 + p >= 0,  1^T p = 0
    via exact active-set Cholesky on GPU/CPU (FP64). Solving directly for p avoids
    forming c = g - H @ w0, eliminating O(kappa(H) * eps_mach) cancellation near
    the optimum.
    """
    k = H.shape[0]
    device = H.device
    if k == 1:
        return torch.ones(1, device=device, dtype=torch.float64)

    w0_clean = torch.clamp(w0, min=0.0)
    w0_clean = w0_clean / w0_clean.sum()
    p = torch.zeros_like(w0_clean)  # current feasible step (v = w0_clean + p)

    free = w0_clean > 1e-15
    if not free.any():
        free[torch.argmin(g)] = True

    diag_scale = float(torch.diagonal(H).mean().item())
    reg = max(1e-15, 1e-14 * diag_scale)

    for _ in range(max_iter):
        idx = torch.nonzero(free, as_tuple=False).squeeze(1)
        nf = int(idx.numel())
        inactive = ~free
        if nf == 1:
            p_trial = -w0_clean.clone()
            p_trial[idx[0]] = 1.0 - w0_clean[idx[0]]
            grad_v = H @ p_trial + g
        else:
            H_ff = H[idx][:, idx]
            # Fixed inactive variables satisfy p_{F^c} = -w0_{F^c}
            if inactive.any():
                in_idx = torch.nonzero(inactive, as_tuple=False).squeeze(1)
                w0_in = w0_clean[in_idx]
                s_fixed = float(w0_in.sum().item())
                rhs_shift = H[idx][:, in_idx] @ w0_in if s_fixed > 0.0 else torch.zeros(nf, device=device, dtype=torch.float64)
            else:
                s_fixed = 0.0
                rhs_shift = torch.zeros(nf, device=device, dtype=torch.float64)

            g_f = g[idx]
            g_mean = g_f.mean()
            r_f = -(g_f - g_mean) + rhs_shift  # O(gap) near optimum!
            ones_f = torch.ones(nf, device=device, dtype=torch.float64)

            cur_reg = reg
            L_chol = None
            for _attempt in range(8):
                H_reg = H_ff + cur_reg * torch.eye(nf, device=device, dtype=torch.float64)
                L_try, info = torch.linalg.cholesky_ex(H_reg)
                if int(info.item()) == 0:
                    L_chol = L_try
                    break
                cur_reg = max(cur_reg * 10.0, 1e-12 * max(1.0, diag_scale))
            if L_chol is None:
                v_fb = torch.clamp(w0_clean + p - (H @ p + g) / max(diag_scale, 1.0), min=0.0)
                if v_fb.sum() > 0:
                    v_fb /= v_fb.sum()
                return v_fb

            rhs = torch.stack([r_f, ones_f], dim=1)
            sol = torch.cholesky_solve(rhs, L_chol)
            u1, u2 = sol[:, 0], sol[:, 1]
            denom = u2.sum()
            if abs(float(denom.item())) < 1e-30:
                break
            d_mu = (u1.sum() - s_fixed) / denom
            p_f = u1 - d_mu * u2
            v_f = w0_clean[idx] + p_f

            if (v_f >= -1e-15).all():
                p_trial = -w0_clean.clone()
                v_clamped = torch.clamp(v_f, min=0.0)
                s_sum = v_clamped.sum()
                if s_sum > 0:
                    v_clamped = v_clamped / s_sum
                p_trial[idx] = v_clamped - w0_clean[idx]
                grad_v = H @ p_trial + g
            else:
                # Move along feasible direction from current v_cur = w0 + p to first blocking constraint
                v_cur_f = w0_clean[idx] + p[idx]
                d_f = v_f - v_cur_f
                neg = v_f < 0.0
                valid_block = neg & (d_f < -1e-18)
                if not valid_block.any():
                    v_clamped = torch.clamp(v_f, min=0.0)
                    v_clamped = v_clamped / v_clamped.sum()
                    p = -w0_clean.clone()
                    p[idx] = v_clamped - w0_clean[idx]
                    free = (w0_clean + p) > 1e-15
                    continue
                alphas = torch.where(valid_block, -v_cur_f / d_f, torch.full_like(v_f, 2.0))
                alpha_min = max(0.0, min(1.0, float(alphas.min().item())))
                block_local = int(torch.argmin(alphas).item())
                v_new = torch.zeros_like(w0_clean)
                v_new[idx] = torch.clamp(v_cur_f + alpha_min * d_f, min=0.0)
                v_new[idx[block_local]] = 0.0
                if v_new.sum() > 0:
                    v_new = v_new / v_new.sum()
                p = v_new - w0_clean
                free[idx[block_local]] = False
                if not free.any():
                    free[torch.argmin(H @ p + g)] = True
                continue

        # Accept feasible trial step & check KKT optimality on inactive set
        p = p_trial
        if not inactive.any():
            break
        mu_est = -grad_v[free].mean()
        red_grad = grad_v + mu_est
        red_grad_inact = torch.where(inactive, red_grad, torch.full_like(red_grad, float("inf")))
        min_rg = float(red_grad_inact.min().item())
        if min_rg >= -tol:
            break
        enter_cands = torch.nonzero(red_grad_inact <= 0.5 * min_rg, as_tuple=False).squeeze(1)
        if enter_cands.numel() > 16:
            vals = red_grad_inact[enter_cands]
            enter_cands = enter_cands[torch.topk(-vals, 16).indices]
        free[enter_cands] = True

    v_out = torch.clamp(w0_clean + p, min=0.0)
    v_sum = v_out.sum()
    if v_sum > 0:
        v_out = v_out / v_sum
    return v_out


def solve_inner_projected_newton(
    L_hat: torch.Tensor,    # (N, k) float64
    w_init: torch.Tensor,   # (k,) float64
    inner_tol: float = 1e-12,
    max_iter: int = 80,
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    """
    Tier-3 Active-Support FP64 Projected Newton solver on exact PSD Gauss-Newton
    Hessian H = (R^T R) / N, with exact Armijo backtracking line search and EM
    polish fallback.

    Returns:
        w: (k,) optimal simplex weights on active support
        g_hat: (N,) mixture values L_hat @ w
        inner_gap: log(max_a D_a(w))
        n_iters: number of Newton iterations
    """
    N, k = L_hat.shape
    device = L_hat.device
    w = torch.clamp(w_init.clone(), min=0.0)
    if w.sum() <= 0:
        w.fill_(1.0 / k)
    else:
        w /= w.sum()

    g_hat = (L_hat @ w).clamp_min(1e-300)
    f_val = -torch.log(g_hat).mean().item()
    # Pre-stabilize if any sample has tiny g_hat (< 1e-100) while a newly added atom has w=0
    if float(g_hat.min().item()) < 1e-80:
        eps_nudge = 1e-3
        w_nudge = (1.0 - eps_nudge) * w + (eps_nudge / float(k))
        g_nudge = (L_hat @ w_nudge).clamp_min(1e-300)
        f_nudge = -torch.log(g_nudge).mean().item()
        if f_nudge <= f_val + 1e-3:
            w, g_hat, f_val = w_nudge, g_nudge, f_nudge
        # 2 exact monotonic EM steps to quickly redistribute weight to covering atoms
        for _ in range(2):
            D_pre = (L_hat / g_hat[:, None]).mean(dim=0)
            w = torch.clamp(w * D_pre, min=0.0)
            w /= w.sum()
            g_hat = (L_hat @ w).clamp_min(1e-300)
            f_val = -torch.log(g_hat).mean().item()

    inner_gap = float("inf")
    it = 0

    for it in range(1, max_iter + 1):
        R = L_hat / g_hat[:, None]       # (N, k)
        D = R.mean(dim=0)                # (k,)
        D_max = float(D.max().item())
        inner_gap = math.log(max(1.0, D_max))
        if inner_gap <= inner_tol:
            break

        # Guard against FP64 overflow in R^T R when R has extreme >1e100 entries
        if float(R.max().item()) > 1e100:
            # Blend tiny weight onto the max-D atom and do exact line search on EM / FW direction
            j_best = int(torch.argmax(D).item())
            e_best = torch.zeros_like(w)
            e_best[j_best] = 1.0
            p_fw = e_best - w
            g_p = L_hat @ p_fw
            alpha = 0.05
            for _ls in range(25):
                g_try = g_hat + alpha * g_p
                if (g_try > 1e-300).all():
                    f_try = -torch.log(g_try).mean().item()
                    if f_try < f_val:
                        w = torch.clamp(w + alpha * p_fw, min=0.0)
                        w /= w.sum()
                        g_hat = (L_hat @ w).clamp_min(1e-300)
                        f_val = f_try
                        break
                alpha *= 0.5
            continue

        # Exact PSD Gauss-Newton Hessian via cuBLAS dsyrk / dgemm
        H = (R.T @ R) / float(N)
        H = 0.5 * (H + H.T)
        if not torch.isfinite(H).all():
            w_em = torch.clamp(w * D, min=0.0)
            w_em /= w_em.sum()
            g_hat = (L_hat @ w_em).clamp_min(1e-300)
            f_val = -torch.log(g_hat).mean().item()
            w = w_em
            continue
        diag_mean = float(torch.diagonal(H).mean().item())
        # Tiny adaptive LM damping that vanishes as inner_gap -> 0
        lm = max(1e-15, min(1e-6, inner_gap * 1e-5) * max(1.0, diag_mean))
        H_damped = H + lm * torch.eye(k, device=device, dtype=torch.float64)

        grad = -D
        qp_tol = 1e-14 if inner_tol <= 1e-11 else 1e-13
        v = _solve_simplex_qp_active_set(H_damped, grad, w, max_iter=150, tol=qp_tol)
        p = v - w
        dir_deriv = float((grad @ p).item())

        if dir_deriv >= -1e-30:
            # Fallback: exact multiplicative EM step (guaranteed monotonic descent)
            w_em = torch.clamp(w * D, min=0.0)
            w_em /= w_em.sum()
            g_em = (L_hat @ w_em).clamp_min(1e-300)
            df_em = -torch.log1p(((g_em - g_hat) / g_hat).clamp_min(-1.0 + 1e-15)).mean().item()
            if df_em < -1e-30:
                w, g_hat = w_em, g_em
                f_val = -torch.log(g_hat).mean().item()
                continue
            break

        # Cancellation-free Armijo backtracking via log1p(alpha * g_p / g_hat)
        # Avoids FP64 catastrophic cancellation when f_try - f_val < 1e-15 near convergence
        g_p = L_hat @ p
        ratio_p = g_p / g_hat
        alpha = 1.0
        accepted = False
        for _ls in range(30):
            step_r = alpha * ratio_p
            if float(step_r.min().item()) > -1.0 + 1e-15:
                df_try = -torch.log1p(step_r).mean().item()
                if df_try <= 1e-4 * alpha * dir_deriv:
                    w = torch.clamp(w + alpha * p, min=0.0)
                    w /= w.sum()
                    g_hat = (L_hat @ w).clamp_min(1e-300)
                    f_val = -torch.log(g_hat).mean().item()
                    accepted = True
                    break
            alpha *= 0.5

        if not accepted:
            # Exact EM safety step
            w_em = torch.clamp(w * D, min=0.0)
            w_em /= w_em.sum()
            g_hat = (L_hat @ w_em).clamp_min(1e-300)
            f_val = -torch.log(g_hat).mean().item()
            w = w_em

    # Final gap
    D = (L_hat / g_hat[:, None]).mean(dim=0)
    inner_gap = math.log(max(1.0, float(D.max().item())))
    return w, g_hat, inner_gap, it


# =============================================================================
# 6. Full FlashNPMLE & Veto-1A / Veto-1A+WS Solvers (Gaussian & Poisson)
# =============================================================================

def _select_initial_support_gaussian(
    X: torch.Tensor,
    Theta: torch.Tensor,
    k_init: int = 32,
) -> torch.Tensor:
    """Fast deterministic stratified + farthest-point initial support atoms."""
    M = Theta.shape[0]
    k_init = min(M, max(4, k_init))
    device = Theta.device
    # Start with strided quantile-like picks + farthest point additions for outlier coverage
    step = max(1, M // k_init)
    init_idx = torch.arange(0, M, step, device=device, dtype=torch.int64)[:k_init]
    return init_idx


def _select_initial_support_poisson(
    Theta: torch.Tensor,
    k_init: int = 32,
) -> torch.Tensor:
    M = int(Theta.numel())
    k_init = min(M, max(4, k_init))
    order = torch.argsort(Theta)
    pos = torch.linspace(0, M - 1, k_init, device=Theta.device).round().to(torch.int64)
    return torch.unique(order[pos])


def _select_topk_violators_nms(
    D_hi: torch.Tensor,
    alive_mask: torch.Tensor,
    active_set: torch.Tensor,
    atom_orig_idx: Optional[torch.Tensor] = None,
    atom_valid: Optional[torch.Tensor] = None,
    max_add: int = 48,
) -> torch.Tensor:
    """
    Select up to `max_add` spatially diverse violating atoms (tile-NMS: at most
    1 atom per tile if tiled index is available, otherwise top-K global violators).
    """
    device = D_hi.device
    M = int(D_hi.numel())
    in_active = torch.zeros(M, device=device, dtype=torch.bool)
    in_active[active_set] = True
    cand_mask = alive_mask & (~in_active)

    D_masked = torch.where(cand_mask, D_hi, torch.full_like(D_hi, -1.0))
    D_max_cand = float(D_masked.max().item())
    if D_max_cand <= 1.0 + 1e-13:
        return torch.empty(0, device=device, dtype=torch.int64)

    # Log-scale threshold so a single outlier with D=1e50 does not suppress 47 other strong violators
    log_dmax = math.log(max(1.0, D_max_cand))
    thresh = math.exp(0.02 * log_dmax) if log_dmax > 0.1 else (1.0 + 1e-13)

    if atom_orig_idx is not None and atom_valid is not None:
        # Tile-NMS: best candidate atom per tile
        D_tile = D_masked[atom_orig_idx]
        D_tile = torch.where(atom_valid, D_tile, torch.full_like(D_tile, -1.0))
        tile_best_val, tile_best_loc = D_tile.max(dim=1)
        good_tiles = torch.nonzero(tile_best_val >= thresh, as_tuple=False).squeeze(1)
        if good_tiles.numel() == 0:
            good_tiles = torch.nonzero(tile_best_val > 1.0 + 1e-13, as_tuple=False).squeeze(1)
        if good_tiles.numel() == 0:
            return torch.argmax(D_masked).unsqueeze(0)
        vals = tile_best_val[good_tiles]
        k = min(max_add, int(vals.numel()))
        top_t = good_tiles[torch.topk(vals, k).indices]
        chosen = atom_orig_idx[top_t, tile_best_loc[top_t]]
        return torch.unique(chosen)
    else:
        good_idx = torch.nonzero(D_masked >= thresh, as_tuple=False).squeeze(1)
        if good_idx.numel() == 0:
            good_idx = torch.nonzero(D_masked > 1.0 + 1e-13, as_tuple=False).squeeze(1)
        k = min(max_add, int(good_idx.numel()))
        if k == 0:
            return torch.argmax(D_masked).unsqueeze(0)
        return good_idx[torch.topk(D_masked[good_idx], k).indices]


@dataclass
class SolveResult:
    weights_full: torch.Tensor       # (M,) float64
    active_idx: torch.Tensor         # (k,) int64
    active_weights: torch.Tensor     # (k,) float64
    objective: float                 # exact f(w) including row log constants
    certified_gap: float             # delta^hi = log max_{alive} D_j^hi
    n_outer: int
    n_inner_total: int
    wall_time_s: float
    build_time_s: float
    warmstart_time_s: float
    pricing_time_s: float
    newton_time_s: float
    n_screened_total: int
    screened_frac: float
    history: List[Dict[str, Any]] = field(default_factory=list)


def solve_gaussian_npmle(
    X: torch.Tensor,
    Sigma: torch.Tensor,
    P: torch.Tensor,
    log_c: torch.Tensor,
    Theta: torch.Tensor,
    tol: float = 1e-10,
    use_kdtree: bool = True,
    kdtree_mode: str = "kdtree",
    scale_stratify: bool = True,
    use_is_safe: bool = True,
    use_warmstart: bool = True,
    max_outer: int = 80,
    max_add_per_round: int = 48,
    tile_size: int = 64,
    prebuilt_index: Optional[GaussianTiledIndex] = None,
    record_screen_trace: bool = False,
) -> SolveResult:
    """
    Unified exact FP64 solver supporting:
      - FlashNPMLE Full (use_kdtree=True, use_is_safe=True, use_warmstart=True)
      - FlashNPMLE-Morton (kdtree_mode='morton')
      - FlashNPMLE-NoIS (use_is_safe=False)
      - Veto-1A (use_kdtree=False, use_is_safe=False, use_warmstart=False)
      - Veto-1A+WS (use_kdtree=False, use_is_safe=False, use_warmstart=True)
    """
    torch.cuda.synchronize()
    t_total_0 = time.perf_counter()

    N, d = X.shape
    M = Theta.shape[0]
    device = X.device
    mean_log_c = float(log_c.mean().item())

    # Build tiled index or brute-force SoA tensors
    build_time_s = 0.0
    tiled_idx: Optional[GaussianTiledIndex] = None
    X_T = P_tri_T = Theta_T = None
    if use_kdtree:
        if prebuilt_index is not None:
            tiled_idx = prebuilt_index
            build_time_s = prebuilt_index.build_time_s
        else:
            tiled_idx = build_gaussian_tiled_index(
                X, Sigma, P, Theta,
                tile_size=tile_size, mode=kdtree_mode, scale_stratify=scale_stratify,
            )
            build_time_s = tiled_idx.build_time_s
    else:
        X_T = X.T.contiguous()
        P_tri_T = _sym_pack_matrix(P).T.contiguous()
        Theta_T = Theta.T.contiguous()

    # Tier-1: Coarse-to-fine subsampled active-support warm-start
    t_ws_0 = time.perf_counter()
    if use_warmstart and N > 4096:
        # Subsample N0 = 4096 (deterministic stride) to discover bulk support fast
        sub_stride = max(1, N // 4096)
        sub_i = torch.arange(0, N, sub_stride, device=device, dtype=torch.int64)[:4096]
        sub_m_stride = max(1, M // 4096)
        sub_j = torch.arange(0, M, sub_m_stride, device=device, dtype=torch.int64)[:4096]
        ws_res = solve_gaussian_npmle(
            X[sub_i], Sigma[sub_i], P[sub_i], log_c[sub_i], Theta[sub_j],
            tol=1e-4, use_kdtree=False, use_is_safe=False, use_warmstart=False,
            max_outer=25, max_add_per_round=32,
        )
        active_idx = sub_j[ws_res.active_idx]
        w_act = ws_res.active_weights.clone()
    else:
        active_idx = _select_initial_support_gaussian(X, Theta, k_init=min(32, M))
        w_act = torch.full((active_idx.numel(),), 1.0 / active_idx.numel(), device=device, dtype=torch.float64)

    # Ensure no sample has extreme underflow (log_g < -120) on initial support (e.g. heavy-tailed / thin-ellipse outliers)
    L_hat, row_m = eval_gaussian_logL_active(X, P, Theta[active_idx])
    log_g = row_m + torch.log((L_hat @ w_act).clamp_min(1e-300))
    for _cov in range(24):
        bad_mask = log_g < -120.0
        n_bad = int(bad_mask.sum().item())
        if n_bad == 0:
            break
        # Pick up to 16 worst-covered samples and add their nearest atoms in one batch
        k_pick = min(16, n_bad)
        worst_is = torch.topk(-log_g, k_pick).indices
        new_list = []
        for wi in worst_is.tolist():
            diff = Theta - X[wi]
            q_w = torch.einsum("md,de,me->m", diff, P[wi], diff)
            best_j = int(torch.argmin(q_w).item())
            new_list.append(best_j)
        new_t = torch.unique(torch.tensor(new_list, device=device, dtype=torch.int64))
        in_act = torch.zeros(M, device=device, dtype=torch.bool)
        in_act[active_idx] = True
        new_t = new_t[~in_act[new_t]]
        if new_t.numel() == 0:
            break
        eps_add = min(0.05, 1e-3 * float(new_t.numel()))
        active_idx = torch.cat([active_idx, new_t], dim=0)
        w_act = torch.cat([w_act * (1.0 - eps_add), torch.full((new_t.numel(),), eps_add / float(new_t.numel()), device=device, dtype=torch.float64)])
        L_hat, row_m = eval_gaussian_logL_active(X, P, Theta[active_idx])
        log_g = row_m + torch.log((L_hat @ w_act).clamp_min(1e-300))
    w_act, g_hat, _, n_in0 = solve_inner_projected_newton(L_hat, w_act, inner_tol=1e-6, max_iter=40)
    log_g = row_m + torch.log(g_hat)
    torch.cuda.synchronize()
    warmstart_time_s = time.perf_counter() - t_ws_0

    alive_mask = torch.ones(M, device=device, dtype=torch.bool)
    pricing_time_s = 0.0
    newton_time_s = 0.0
    n_inner_total = n_in0
    certified_gap = float("inf")
    history: List[Dict[str, Any]] = []

    for outer in range(1, max_outer + 1):
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        if use_kdtree:
            assert tiled_idx is not None
            D_hi, D_eval, Var_hi, R_hi, p_stats = gauss_kdtree_price_gpu(
                tiled_idx, log_g,
                alive_atom_mask=alive_mask,
                tau_tail_total=1e-14,
                allow_whole_tile_skip=(not record_screen_trace),
                return_stats=True,
            )
        else:
            assert X_T is not None and P_tri_T is not None and Theta_T is not None
            if use_is_safe and not alive_mask.all():
                alive_idx = torch.nonzero(alive_mask, as_tuple=False).squeeze(1)
                D_a, Var_a, R_a = gauss_brute_price_gpu(X_T, P_tri_T, log_g, Theta_T[:, alive_idx].contiguous())
                D_hi = torch.zeros(M, device=device, dtype=torch.float64)
                Var_hi = torch.zeros(M, device=device, dtype=torch.float64)
                R_hi = torch.zeros(M, device=device, dtype=torch.float64)
                D_hi[alive_idx] = D_a
                Var_hi[alive_idx] = Var_a
                R_hi[alive_idx] = R_a
                D_eval = D_hi
            else:
                D_hi, Var_hi, R_hi = gauss_brute_price_gpu(X_T, P_tri_T, log_g, Theta_T)
                D_eval = D_hi
            p_stats = {"effective_pair_survival_frac": float(alive_mask.float().mean().item())}

        torch.cuda.synchronize()
        tp1 = time.perf_counter()
        pricing_time_s += (tp1 - tp0)

        D_max_alive = float(D_hi[alive_mask].max().item())
        certified_gap = math.log(max(1.0, D_max_alive))

        # Theorem 1 IS-Safe Permanent Deletion
        n_del_round = 0
        hp_frac = 0.0
        if use_is_safe and certified_gap > 0.0:
            U_hi = is_safe_upper_bound(D_hi, D_eval, Var_hi, R_hi, certified_gap)
            # Never delete atoms currently carrying positive weight
            keep_active = torch.zeros(M, device=device, dtype=torch.bool)
            keep_active[active_idx[w_act > 0]] = True
            del_mask = alive_mask & (~keep_active) & (U_hi < 1.0 - 1e-12)
            n_del_round = int(del_mask.sum().item())
            if n_del_round > 0:
                alive_mask = alive_mask & (~del_mask)
            if record_screen_trace:
                h_hp = harman_pronzato_threshold(D_max_alive, N)
                hp_frac = float((D_hi < h_hp).float().mean().item())

        rec = {
            "outer": outer,
            "certified_gap": certified_gap,
            "D_max": D_max_alive,
            "active_k": int(active_idx.numel()),
            "alive_M": int(alive_mask.sum().item()),
            "screened_frac": 1.0 - float(alive_mask.float().mean().item()),
            "deleted_this_round": n_del_round,
            "hp_screened_frac": hp_frac,
            "pricing_ms": (tp1 - tp0) * 1000.0,
            "pair_survival_frac": p_stats.get("effective_pair_survival_frac", 1.0),
        }
        history.append(rec)

        if certified_gap <= tol:
            break

        # Add spatially diverse violating atoms
        new_atoms = _select_topk_violators_nms(
            D_hi, alive_mask, active_idx,
            atom_orig_idx=tiled_idx.atom_orig_idx if tiled_idx is not None else None,
            atom_valid=tiled_idx.atom_valid if tiled_idx is not None else None,
            max_add=max_add_per_round,
        )
        no_new = (new_atoms.numel() == 0)
        if not no_new:
            active_idx = torch.cat([active_idx, new_atoms], dim=0)
            # Small positive seed on newly added atoms prevents R^T R FP64 overflow on uncovered samples
            eps_seed = 1e-4 if certified_gap > 1e-2 else 0.0
            if eps_seed > 0.0:
                w_act = torch.cat([
                    w_act * (1.0 - eps_seed),
                    torch.full((new_atoms.numel(),), eps_seed / float(new_atoms.numel()), device=device, dtype=torch.float64),
                ], dim=0)
            else:
                w_act = torch.cat([w_act, torch.zeros(new_atoms.numel(), device=device, dtype=torch.float64)], dim=0)

        # Tier-3 Inner Active-Support Projected Newton
        torch.cuda.synchronize()
        tn0 = time.perf_counter()
        L_hat, row_m = eval_gaussian_logL_active(X, P, Theta[active_idx])
        inner_tol = (tol * 0.05) if no_new else min(1e-12, max(1e-14, 0.05 * certified_gap))
        w_act, g_hat, in_gap, n_in = solve_inner_projected_newton(
            L_hat, w_act, inner_tol=inner_tol, max_iter=120 if no_new else 80
        )
        n_inner_total += n_in
        log_g = row_m + torch.log(g_hat)

        # Support pruning: drop zero-weight atoms with D_a < 1 - 1e-11
        D_act = (L_hat / g_hat[:, None]).mean(dim=0)
        keep = (w_act > 1e-15) | (D_act >= 1.0 - 1e-11)
        if keep.any() and not keep.all():
            active_idx = active_idx[keep]
            w_act = w_act[keep]
            w_act /= w_act.sum()
        torch.cuda.synchronize()
        newton_time_s += (time.perf_counter() - tn0)
        if no_new and in_gap <= tol * 0.5:
            # One final outer pricing pass will confirm certified_gap <= tol
            pass
        elif no_new and outer >= 2 and abs(history[-1]["certified_gap"] - history[-2]["certified_gap"]) < 1e-15:
            break

    torch.cuda.synchronize()
    wall_time_s = time.perf_counter() - t_total_0

    # Exact objective f(w) = -mean(log_g + log_c)
    objective = -(float(log_g.mean().item()) + mean_log_c)
    weights_full = torch.zeros(M, device=device, dtype=torch.float64)
    weights_full[active_idx] = w_act
    n_screened = M - int(alive_mask.sum().item())

    return SolveResult(
        weights_full=weights_full,
        active_idx=active_idx,
        active_weights=w_act,
        objective=objective,
        certified_gap=certified_gap,
        n_outer=len(history),
        n_inner_total=n_inner_total,
        wall_time_s=wall_time_s,
        build_time_s=build_time_s,
        warmstart_time_s=warmstart_time_s,
        pricing_time_s=pricing_time_s,
        newton_time_s=newton_time_s,
        n_screened_total=n_screened,
        screened_frac=n_screened / float(M),
        history=history,
    )


def solve_poisson_npmle(
    y: torch.Tensor,
    s: torch.Tensor,
    log_c: torch.Tensor,
    Theta: torch.Tensor,
    tol: float = 1e-10,
    use_kdtree: bool = True,
    scale_stratify: bool = True,
    use_is_safe: bool = True,
    use_warmstart: bool = True,
    max_outer: int = 80,
    max_add_per_round: int = 32,
    tile_size: int = 64,
    prebuilt_index: Optional[PoissonTiledIndex] = None,
    record_screen_trace: bool = False,
) -> SolveResult:
    torch.cuda.synchronize()
    t_total_0 = time.perf_counter()

    N = int(y.numel())
    M = int(Theta.numel())
    device = y.device
    yhat = y / s
    mean_log_c = float(log_c.mean().item())

    build_time_s = 0.0
    tiled_idx: Optional[PoissonTiledIndex] = None
    if use_kdtree:
        if prebuilt_index is not None:
            tiled_idx = prebuilt_index
            build_time_s = prebuilt_index.build_time_s
        else:
            tiled_idx = build_poisson_tiled_index(
                y, s, Theta, tile_size=tile_size, scale_stratify=scale_stratify
            )
            build_time_s = tiled_idx.build_time_s

    t_ws_0 = time.perf_counter()
    if use_warmstart and N > 4096:
        sub_stride = max(1, N // 4096)
        sub_i = torch.arange(0, N, sub_stride, device=device, dtype=torch.int64)[:4096]
        sub_m_stride = max(1, M // 4096)
        sub_j = torch.arange(0, M, sub_m_stride, device=device, dtype=torch.int64)[:4096]
        ws_res = solve_poisson_npmle(
            y[sub_i], s[sub_i], log_c[sub_i], Theta[sub_j],
            tol=1e-4, use_kdtree=False, use_is_safe=False, use_warmstart=False,
            max_outer=25, max_add_per_round=24,
        )
        active_idx = sub_j[ws_res.active_idx]
        w_act = ws_res.active_weights.clone()
    else:
        active_idx = _select_initial_support_poisson(Theta, k_init=min(32, M))
        w_act = torch.full((active_idx.numel(),), 1.0 / active_idx.numel(), device=device, dtype=torch.float64)

    L_hat, row_m = eval_poisson_logL_active(y, s, Theta[active_idx])
    log_g = row_m + torch.log((L_hat @ w_act).clamp_min(1e-300))
    for _cov in range(64):
        worst_val, worst_i = log_g.min(dim=0)
        if float(worst_val.item()) > -250.0:
            break
        yh_w = yhat[worst_i]
        best_j = torch.argmin((Theta - yh_w).abs())
        if not (active_idx == best_j).any():
            active_idx = torch.cat([active_idx, best_j.unsqueeze(0)], dim=0)
            w_act = torch.cat([w_act * (1.0 - 1e-4), torch.tensor([1e-4], device=device, dtype=torch.float64)])
            L_hat, row_m = eval_poisson_logL_active(y, s, Theta[active_idx])
            log_g = row_m + torch.log((L_hat @ w_act).clamp_min(1e-300))
        else:
            break
    w_act, g_hat, _, n_in0 = solve_inner_projected_newton(L_hat, w_act, inner_tol=1e-6, max_iter=30)
    log_g = row_m + torch.log(g_hat)
    torch.cuda.synchronize()
    warmstart_time_s = time.perf_counter() - t_ws_0

    alive_mask = torch.ones(M, device=device, dtype=torch.bool)
    pricing_time_s = 0.0
    newton_time_s = 0.0
    n_inner_total = n_in0
    certified_gap = float("inf")
    history: List[Dict[str, Any]] = []

    for outer in range(1, max_outer + 1):
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        if use_kdtree:
            assert tiled_idx is not None
            D_hi, D_eval, Var_hi, R_hi, p_stats = poisson_kdtree_price_gpu(
                tiled_idx, log_g,
                alive_atom_mask=alive_mask,
                tau_tail_total=1e-14,
                allow_whole_tile_skip=(not record_screen_trace),
                return_stats=True,
            )
        else:
            if use_is_safe and not alive_mask.all():
                alive_idx = torch.nonzero(alive_mask, as_tuple=False).squeeze(1)
                D_a, Var_a, R_a = poisson_brute_price_gpu(s, yhat, log_g, Theta[alive_idx].contiguous())
                D_hi = torch.zeros(M, device=device, dtype=torch.float64)
                Var_hi = torch.zeros(M, device=device, dtype=torch.float64)
                R_hi = torch.zeros(M, device=device, dtype=torch.float64)
                D_hi[alive_idx] = D_a
                Var_hi[alive_idx] = Var_a
                R_hi[alive_idx] = R_a
                D_eval = D_hi
            else:
                D_hi, Var_hi, R_hi = poisson_brute_price_gpu(s, yhat, log_g, Theta)
                D_eval = D_hi
            p_stats = {"effective_pair_survival_frac": float(alive_mask.float().mean().item())}

        torch.cuda.synchronize()
        tp1 = time.perf_counter()
        pricing_time_s += (tp1 - tp0)

        D_max_alive = float(D_hi[alive_mask].max().item())
        certified_gap = math.log(max(1.0, D_max_alive))

        n_del_round = 0
        hp_frac = 0.0
        if use_is_safe and certified_gap > 0.0:
            U_hi = is_safe_upper_bound(D_hi, D_eval, Var_hi, R_hi, certified_gap)
            keep_active = torch.zeros(M, device=device, dtype=torch.bool)
            keep_active[active_idx[w_act > 0]] = True
            del_mask = alive_mask & (~keep_active) & (U_hi < 1.0 - 1e-12)
            n_del_round = int(del_mask.sum().item())
            if n_del_round > 0:
                alive_mask = alive_mask & (~del_mask)
            if record_screen_trace:
                h_hp = harman_pronzato_threshold(D_max_alive, N)
                hp_frac = float((D_hi < h_hp).float().mean().item())

        history.append({
            "outer": outer,
            "certified_gap": certified_gap,
            "D_max": D_max_alive,
            "active_k": int(active_idx.numel()),
            "alive_M": int(alive_mask.sum().item()),
            "screened_frac": 1.0 - float(alive_mask.float().mean().item()),
            "deleted_this_round": n_del_round,
            "hp_screened_frac": hp_frac,
            "pricing_ms": (tp1 - tp0) * 1000.0,
            "pair_survival_frac": p_stats.get("effective_pair_survival_frac", 1.0),
        })

        if certified_gap <= tol:
            break

        new_atoms = _select_topk_violators_nms(
            D_hi, alive_mask, active_idx,
            atom_orig_idx=tiled_idx.atom_orig_idx if tiled_idx is not None else None,
            atom_valid=tiled_idx.atom_valid if tiled_idx is not None else None,
            max_add=max_add_per_round,
        )
        no_new = (new_atoms.numel() == 0)
        if not no_new:
            active_idx = torch.cat([active_idx, new_atoms], dim=0)
            eps_seed = 1e-4 if certified_gap > 1e-2 else 0.0
            if eps_seed > 0.0:
                w_act = torch.cat([
                    w_act * (1.0 - eps_seed),
                    torch.full((new_atoms.numel(),), eps_seed / float(new_atoms.numel()), device=device, dtype=torch.float64),
                ], dim=0)
            else:
                w_act = torch.cat([w_act, torch.zeros(new_atoms.numel(), device=device, dtype=torch.float64)], dim=0)

        torch.cuda.synchronize()
        tn0 = time.perf_counter()
        L_hat, row_m = eval_poisson_logL_active(y, s, Theta[active_idx])
        inner_tol = (tol * 0.05) if no_new else min(1e-12, max(1e-14, 0.05 * certified_gap))
        w_act, g_hat, in_gap, n_in = solve_inner_projected_newton(
            L_hat, w_act, inner_tol=inner_tol, max_iter=120 if no_new else 80
        )
        n_inner_total += n_in
        log_g = row_m + torch.log(g_hat)

        D_act = (L_hat / g_hat[:, None]).mean(dim=0)
        keep = (w_act > 1e-15) | (D_act >= 1.0 - 1e-11)
        if keep.any() and not keep.all():
            active_idx = active_idx[keep]
            w_act = w_act[keep]
            w_act /= w_act.sum()
        torch.cuda.synchronize()
        newton_time_s += (time.perf_counter() - tn0)
        if no_new and outer >= 2 and abs(history[-1]["certified_gap"] - history[-2]["certified_gap"]) < 1e-15:
            break

    torch.cuda.synchronize()
    wall_time_s = time.perf_counter() - t_total_0
    objective = -(float(log_g.mean().item()) + mean_log_c)
    weights_full = torch.zeros(M, device=device, dtype=torch.float64)
    weights_full[active_idx] = w_act
    n_screened = M - int(alive_mask.sum().item())

    return SolveResult(
        weights_full=weights_full,
        active_idx=active_idx,
        active_weights=w_act,
        objective=objective,
        certified_gap=certified_gap,
        n_outer=len(history),
        n_inner_total=n_inner_total,
        wall_time_s=wall_time_s,
        build_time_s=build_time_s,
        warmstart_time_s=warmstart_time_s,
        pricing_time_s=pricing_time_s,
        newton_time_s=newton_time_s,
        n_screened_total=n_screened,
        screened_frac=n_screened / float(M),
        history=history,
    )


# =============================================================================
# 7. Independent Exact CPU Reference Solvers (Clarabel & Dense Mix-SQP)
# =============================================================================

def solve_clarabel_exact_cpu(
    L_hat_np: np.ndarray,
    row_shift_np: np.ndarray,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """
    Independent exact Rust interior-point exponential-cone solver (Clarabel)
    on explicit row-shifted likelihood matrix L_hat (N, M).
    """
    import clarabel
    import scipy.sparse as sp

    t0 = time.perf_counter()
    N, M = L_hat_np.shape
    n_vars = M + N

    P = sp.csc_matrix((n_vars, n_vars), dtype=np.float64)
    q = np.zeros(n_vars, dtype=np.float64)
    q[M:] = -1.0 / float(N)

    # 1. sum(w) = 1
    A_eq = sp.csc_matrix(
        (np.ones(M, dtype=np.float64), (np.zeros(M, dtype=np.int32), np.arange(M, dtype=np.int32))),
        shape=(1, n_vars),
    )
    b_eq = np.array([1.0], dtype=np.float64)

    # 2. w >= 0  <=>  -w + s = 0, s >= 0
    A_nn = sp.hstack([-sp.eye(M, format="csc"), sp.csc_matrix((M, N))], format="csc")
    b_nn = np.zeros(M, dtype=np.float64)

    # 3. For each i: (t_i, 1, (L_hat w)_i) in K_exp
    #    rows 3i+0: -t_i + s0 = 0 -> s0 = t_i
    #    rows 3i+1:  0   + s1 = 1 -> s1 = 1
    #    rows 3i+2: -(L_hat w)_i + s2 = 0 -> s2 = (L_hat w)_i
    # Build efficiently in COO/CSC
    rows_t = np.arange(0, 3 * N, 3, dtype=np.int32)
    cols_t = M + np.arange(N, dtype=np.int32)
    vals_t = -np.ones(N, dtype=np.float64)

    # Filter negligible entries < 1e-18 only? NO — keep exact dense matrix for zero approximation!
    ii, jj = np.meshgrid(np.arange(N, dtype=np.int32), np.arange(M, dtype=np.int32), indexing="ij")
    rows_L = (3 * ii + 2).ravel()
    cols_L = jj.ravel()
    vals_L = (-L_hat_np).ravel()

    A_exp = sp.csc_matrix(
        (np.concatenate([vals_t, vals_L]), (np.concatenate([rows_t, rows_L]), np.concatenate([cols_t, cols_L]))),
        shape=(3 * N, n_vars),
    )
    b_exp = np.zeros(3 * N, dtype=np.float64)
    b_exp[1::3] = 1.0

    A = sp.vstack([A_eq, A_nn, A_exp], format="csc")
    b = np.concatenate([b_eq, b_nn, b_exp])
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(M)] + [clarabel.ExponentialConeT() for _ in range(N)]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.max_iter = 200

    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()
    wall_s = time.perf_counter() - t0

    w = np.clip(np.asarray(sol.x[:M], dtype=np.float64), 0.0, None)
    w /= w.sum()
    g_hat = np.clip(L_hat_np @ w, 1e-300, None)
    obj = -float(np.mean(np.log(g_hat) + row_shift_np))
    D = np.mean(L_hat_np / g_hat[:, None], axis=0)
    gap = math.log(max(1.0, float(np.max(D))))

    return {
        "status": str(sol.status),
        "weights": w,
        "objective": obj,
        "exact_gap": gap,
        "wall_time_s": wall_s,
    }


def solve_mix_sqp_exact_cpu(
    L_hat_np: np.ndarray,
    row_shift_np: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 120,
) -> Dict[str, Any]:
    """
    Exact explicit-matrix Mix-SQP reference (Kim et al. JCGS 2020, arXiv:1806.01412)
    on CPU FP64 using active-set SQP on explicit L_hat (N, M).
    """
    t0 = time.perf_counter()
    N, M = L_hat_np.shape
    # Active-set Mix-SQP: start with small stratified active support (NOT all M=3000..5000 atoms!)
    k0 = min(M, 32)
    active = np.linspace(0, M - 1, k0, dtype=np.int64)
    active = np.unique(active)
    w_act = np.full(active.size, 1.0 / active.size, dtype=np.float64)
    # Cover any sample with tiny likelihood on initial active support
    for _ in range(32):
        g_init = L_hat_np[:, active] @ w_act
        worst_i = int(np.argmin(g_init))
        if g_init[worst_i] > 1e-80:
            break
        best_j = int(np.argmax(L_hat_np[worst_i]))
        if best_j not in active:
            active = np.append(active, best_j)
            w_act = np.append(w_act * (1.0 - 1e-3), 1e-3)
        else:
            break

    # Use GPU/CPU numpy Cholesky active-set QP on active support
    L_t = torch.from_numpy(L_hat_np)  # CPU float64
    gap = float("inf")
    for outer in range(1, max_iter + 1):
        w_t = torch.from_numpy(w_act)
        w_t, g_t, _, _ = solve_inner_projected_newton(L_t[:, active], w_t, inner_tol=min(1e-13, tol * 0.1), max_iter=80)
        w_act = w_t.numpy()
        g_np = g_t.numpy()
        D_full = (L_hat_np.T @ (1.0 / g_np)) / float(N)
        D_max = float(np.max(D_full))
        gap = math.log(max(1.0, D_max))
        if gap <= tol:
            break
        # Add top violators not in active (log-scale threshold + small positive seed to prevent R^T R overflow)
        in_act = np.zeros(M, dtype=bool)
        in_act[active] = True
        D_cand = np.where(~in_act, D_full, -1.0)
        D_max_c = float(np.max(D_cand))
        if D_max_c <= 1.0 + 1e-13:
            # Polish existing active set
            continue
        cands = np.nonzero(D_cand > 1.0 + 1e-13)[0]
        if cands.size > 32:
            cands = cands[np.argsort(D_cand[cands])[-32:]]
        active = np.concatenate([active, cands])
        eps_s = 1e-4 if gap > 1e-2 else 0.0
        if eps_s > 0.0:
            w_act = np.concatenate([w_act * (1.0 - eps_s), np.full(cands.size, eps_s / cands.size, dtype=np.float64)])
        else:
            w_act = np.concatenate([w_act, np.zeros(cands.size, dtype=np.float64)])
        # Prune strictly inactive zero weights
        keep = (w_act > 1e-15) | (D_full[active] >= 1.0 - 1e-11)
        if keep.any() and not keep.all():
            active = active[keep]
            w_act = w_act[keep]
            w_act /= w_act.sum()

    wall_s = time.perf_counter() - t0
    w_full = np.zeros(M, dtype=np.float64)
    w_full[active] = w_act
    g_final = np.clip(L_hat_np @ w_full, 1e-300, None)
    obj = -float(np.mean(np.log(g_final) + row_shift_np))
    D_final = (L_hat_np.T @ (1.0 / g_final)) / float(N)
    gap_final = math.log(max(1.0, float(np.max(D_final))))

    return {
        "weights": w_full,
        "objective": obj,
        "exact_gap": gap_final,
        "wall_time_s": wall_s,
        "active_k": int(np.sum(w_full > 1e-12)),
    }
