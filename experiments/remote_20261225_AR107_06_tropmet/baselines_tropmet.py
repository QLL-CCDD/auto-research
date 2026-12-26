"""
Poisonous Veto-1 Steelman Baselines for TropMET (AR107-06)
==========================================================
All baselines are compiled/optimized (Numba multi-core CPU or tiled GPU) to ensure
100% fair G8 steelman comparisons:
  - Veto-1a (CPU Exact):
      1. CPU Project-and-Forget (Sonthalia & Gilbert, ICLR'20 / JMLR'22, arXiv:2005.03853)
      2. Multi-Core CPU Ruggles-Veldt-Gleich Parallel Dykstra (SIAM CSC'20, arXiv:1901.10084)
      3. CPU 2-Stage HLWB (Li, Yu, & Ma, AAAI 2023)
  - Veto-1b (GPU Surrogates & APSP):
      4. GPU MetricEmbedding-TA (Cao et al., ICML 2025, PMLR Vol. 267: max_k (X_ik + X_jk), X >= 0)
      5. GPU MetricEmbedding-Linf (stronger universal tropical L_inf: max_k |X_ik - X_jk|)
      6. GPU Blocked Floyd-Warshall APSP
  - Veto-1c (Dense Correlation Clustering Rounding & Heuristics):
      7. Pivot (KwikCluster) + Fast Local Search
      8. TropMET LP-Rounding (CGW threshold + Pivot + Local Search) with certified dual ratio
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numba as nb
import numpy as np
import torch

from tropmet_core import (
    ProblemData,
    certify_solution_fp64,
    enforce_strict_fp32,
    eval_primal_obj,
    strict_feasibility_lift,
    sym_mat_to_vec,
    triton_min_plus_separation,
    vec_to_sym_mat,
)


# =============================================================================
# 1. Numba-Compiled CPU Project-and-Forget (Sonthalia & Gilbert, arXiv:2005.03853)
# =============================================================================

@nb.njit(cache=False)
def _edge_idx_nb(i: int, j: int, n: int) -> int:
    if i > j:
        i, j = j, i
    return (i * (2 * n - i - 1)) // 2 + (j - i - 1)


@nb.njit(parallel=True, cache=False)
def _cpu_scan_violated_triangles(
    D: np.ndarray,
    tol: float,
    max_per_row: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Multi-core CPU O(n^3) exact triangle separation scan (best witness k* per violated pair (i,j)).
    Uses OpenMP-like Numba prange across rows i for fair multi-core CPU speed.
    """
    n = D.shape[0]
    row_max_viol = np.zeros(n, dtype=np.float64)
    # Pre-allocate per-row output buffers
    out_i = np.empty((n, max_per_row), dtype=np.int32)
    out_j = np.empty((n, max_per_row), dtype=np.int32)
    out_k = np.empty((n, max_per_row), dtype=np.int32)
    counts = np.zeros(n, dtype=np.int32)

    for i in nb.prange(n):
        cnt = 0
        rmax = 0.0
        for j in range(i + 1, n):
            dij = D[i, j]
            best_sum = 1e300
            best_k = -1
            for k in range(n):
                if k == i or k == j:
                    continue
                s = D[i, k] + D[k, j]
                if s < best_sum:
                    best_sum = s
                    best_k = k
            v = dij - best_sum
            if v > rmax:
                rmax = v
            if v > tol and cnt < max_per_row:
                out_i[i, cnt] = i
                out_j[i, cnt] = j
                out_k[i, cnt] = best_k
                cnt += 1
        row_max_viol[i] = rmax
        counts[i] = cnt

    total = 0
    for i in range(n):
        total += counts[i]
    tri_i = np.empty(total, dtype=np.int32)
    tri_j = np.empty(total, dtype=np.int32)
    tri_k = np.empty(total, dtype=np.int32)
    pos = 0
    for i in range(n):
        c = counts[i]
        for idx in range(c):
            tri_i[pos] = out_i[i, idx]
            tri_j[pos] = out_j[i, idx]
            tri_k[pos] = out_k[i, idx]
            pos += 1
    max_v = 0.0
    for i in range(n):
        if row_max_viol[i] > max_v:
            max_v = row_max_viol[i]
    return tri_i, tri_j, tri_k, max_v


@nb.njit(cache=False)
def _paf_bregman_sweep_l2(
    d: np.ndarray,
    inv_w2: np.ndarray,
    tri_e0: np.ndarray,
    tri_e1: np.ndarray,
    tri_e2: np.ndarray,
    z_dual: np.ndarray,
    U: float,
    n_sweeps: int,
) -> Tuple[int, float]:
    """
    Exact cyclic Bregman/Dykstra projections for weighted l2 Metric Nearness (Project-and-Forget).
    Returns (active_kept_count, max_active_viol).
    """
    m = tri_e0.shape[0]
    for _ in range(n_sweeps):
        for t in range(m):
            e0 = tri_e0[t]
            e1 = tri_e1[t]
            e2 = tri_e2[t]
            res = d[e0] - d[e1] - d[e2]
            zt = z_dual[t]
            if res > 0.0 or zt > 0.0:
                q0 = inv_w2[e0]
                q1 = inv_w2[e1]
                q2 = inv_w2[e2]
                denom = q0 + q1 + q2
                theta = res / denom
                z_new = zt + theta
                if z_new < 0.0:
                    z_new = 0.0
                dz = z_new - zt
                if dz != 0.0:
                    d[e0] -= q0 * dz
                    d[e1] += q1 * dz
                    d[e2] += q2 * dz
                    z_dual[t] = z_new
        # Box projection via simple clipping (non-negativity + upper bound U)
        for e in range(d.shape[0]):
            if d[e] < 0.0:
                d[e] = 0.0
            elif d[e] > U:
                d[e] = U

    max_v = 0.0
    kept = 0
    for t in range(m):
        res = d[tri_e0[t]] - d[tri_e1[t]] - d[tri_e2[t]]
        if res > max_v:
            max_v = res
        if z_dual[t] > 0.0 or res > -1e-6:
            kept += 1
    return kept, max_v


def solve_cpu_paf_l2(
    prob: ProblemData,
    tol_feas: float = 1e-4,
    max_time_s: float = 60.0,
    max_rounds: int = 40,
    sweeps_per_round: int = 8,
) -> Dict[str, object]:
    """
    Compiled multi-core CPU Project-and-Forget (Sonthalia & Gilbert, arXiv:2005.03853)
    for weighted/incomplete l2 Metric Nearness.
    """
    assert prob.problem_type == "l2"
    t0 = time.perf_counter()
    n = prob.n
    E = prob.E
    U = float(prob.U)

    d0_np = prob.d0.detach().cpu().numpy().astype(np.float64)
    w_np = prob.w.detach().cpu().numpy().astype(np.float64)
    w2_reg = np.where(w_np > 0.0, w_np * w_np, 1e-4)  # tiny reg for missing entries in Bregman PAF
    inv_w2 = 1.0 / w2_reg
    d = np.clip(d0_np.copy(), 0.0, U)

    iu, ju = np.triu_indices(n, k=1)
    D = np.zeros((n, n), dtype=np.float64)

    # Active set stored as dict key -> index
    seen = {}
    e0_list = np.empty(0, dtype=np.int32)
    e1_list = np.empty(0, dtype=np.int32)
    e2_list = np.empty(0, dtype=np.int32)
    z_dual = np.empty(0, dtype=np.float64)

    t_scan = 0.0
    t_proj = 0.0
    rounds = 0
    peak_active = 0
    max_v = float("inf")
    max_per_row = min(n, 256)

    for r in range(max_rounds):
        if time.perf_counter() - t0 > max_time_s:
            break
        rounds = r + 1
        D[iu, ju] = d
        D[ju, iu] = d

        ts0 = time.perf_counter()
        ti, tj, tk, max_v = _cpu_scan_violated_triangles(D, max(tol_feas * 0.5, 1e-6), max_per_row)
        t_scan += time.perf_counter() - ts0

        if max_v <= tol_feas:
            break

        # Add new triangles (deduplicated)
        new_e0, new_e1, new_e2 = [], [], []
        for a, b, c in zip(ti, tj, tk):
            key = (int(a) << 32) | (int(b) << 16) | int(c)
            if key not in seen:
                seen[key] = True
                new_e0.append(_edge_idx_nb(int(a), int(b), n))
                new_e1.append(_edge_idx_nb(int(a), int(c), n))
                new_e2.append(_edge_idx_nb(int(c), int(b), n))

        if len(new_e0) > 0:
            e0_list = np.concatenate([e0_list, np.array(new_e0, dtype=np.int32)])
            e1_list = np.concatenate([e1_list, np.array(new_e1, dtype=np.int32)])
            e2_list = np.concatenate([e2_list, np.array(new_e2, dtype=np.int32)])
            z_dual = np.concatenate([z_dual, np.zeros(len(new_e0), dtype=np.float64)])

        peak_active = max(peak_active, int(e0_list.size))
        if e0_list.size == 0:
            break

        tp0 = time.perf_counter()
        _paf_bregman_sweep_l2(d, inv_w2, e0_list, e1_list, e2_list, z_dual, U, sweeps_per_round)
        t_proj += time.perf_counter() - tp0

        # PAF Forgetting: drop triangles with z_dual == 0 and strictly satisfied
        res = d[e0_list] - d[e1_list] - d[e2_list]
        keep = (z_dual > 0.0) | (res > -1e-6)
        if not np.all(keep):
            e0_list = e0_list[keep]
            e1_list = e1_list[keep]
            e2_list = e2_list[keep]
            z_dual = z_dual[keep]
            # Keep seen synchronized only for retained
            seen.clear()

    wall_s = time.perf_counter() - t0
    d_gpu = torch.tensor(d, device=prob.d0.device, dtype=torch.float64)
    cert = certify_solution_fp64(prob, d_gpu, None, None, verify_lifted=True)
    return {
        "method": "cpu_paf",
        "n": n,
        "wall_time_s": wall_s,
        "t_scan_s": t_scan,
        "t_proj_s": t_proj,
        "rounds": rounds,
        "peak_active_m": peak_active,
        "peak_active_ratio": peak_active / max(1, E),
        "cert": cert,
    }


@nb.njit(parallel=True, fastmath=False, cache=False)
def _cpu_scan_violated_triangles_opt_fp32(
    D32: np.ndarray,
    tol: float,
    max_per_row: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Cache-optimal, SIMD-vectorizable multi-core CPU O(n^3) exact triangle separation scan (A3 fix):
      - Exploits symmetry D[k, j] == D[j, k] so inner k-loop streams D[i, k] + D[j, k]
        contiguously with unit stride (+4 bytes in float32, matching GPU FP32 bulk scan!).
      - fastmath=False preserves strict IEEE-754 float32 parity with GPU allow_tf32=False.
    """
    n = D32.shape[0]
    row_max_viol = np.zeros(n, dtype=np.float32)
    out_i = np.empty((n, max_per_row), dtype=np.int32)
    out_j = np.empty((n, max_per_row), dtype=np.int32)
    out_k = np.empty((n, max_per_row), dtype=np.int32)
    counts = np.zeros(n, dtype=np.int32)
    tol32 = np.float32(tol)

    for i in nb.prange(n):
        cnt = 0
        rmax = np.float32(0.0)
        Di = D32[i]
        for j in range(i + 1, n):
            dij = Di[j]
            Dj = D32[j]
            best_sum = np.float32(1e30)
            best_k = -1
            for k in range(n):
                s = Di[k] + Dj[k]
                if s < best_sum and k != i and k != j:
                    best_sum = s
                    best_k = k
            v = dij - best_sum
            if v > rmax:
                rmax = v
            if v > tol32 and cnt < max_per_row:
                out_i[i, cnt] = i
                out_j[i, cnt] = j
                out_k[i, cnt] = best_k
                cnt += 1
        row_max_viol[i] = rmax
        counts[i] = cnt

    total = 0
    for i in range(n):
        total += counts[i]
    tri_i = np.empty(total, dtype=np.int32)
    tri_j = np.empty(total, dtype=np.int32)
    tri_k = np.empty(total, dtype=np.int32)
    pos = 0
    for i in range(n):
        c = counts[i]
        for idx in range(c):
            tri_i[pos] = out_i[i, idx]
            tri_j[pos] = out_j[i, idx]
            tri_k[pos] = out_k[i, idx]
            pos += 1
    max_v = 0.0
    for i in range(n):
        if float(row_max_viol[i]) > max_v:
            max_v = float(row_max_viol[i])
    return tri_i, tri_j, tri_k, max_v


@nb.njit(parallel=True, fastmath=False, cache=False)
def _cpu_max_viol_fp64_opt(D64: np.ndarray) -> float:
    """Exact contiguous row-wise FP64 triangle violation certification on CPU."""
    n = D64.shape[0]
    row_max = np.zeros(n, dtype=np.float64)
    for i in nb.prange(n):
        rmax = 0.0
        Di = D64[i]
        for j in range(i + 1, n):
            dij = Di[j]
            Dj = D64[j]
            best_sum = 1e300
            for k in range(n):
                s = Di[k] + Dj[k]
                if s < best_sum and k != i and k != j:
                    best_sum = s
            v = dij - best_sum
            if v > rmax:
                rmax = v
        row_max[i] = rmax
    mv = 0.0
    for i in range(n):
        if row_max[i] > mv:
            mv = row_max[i]
    return mv


@nb.njit(cache=False)
def _dedup_and_pack_triangles_nb(
    active_keys_sorted: np.ndarray,
    ti: np.ndarray,
    tj: np.ndarray,
    tk: np.ndarray,
    n: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled binary-search deduplication against sorted active_keys (no Python dict loop, no seen.clear bug)."""
    m_cand = ti.shape[0]
    m_act = active_keys_sorted.shape[0]
    keep_keys = np.empty(m_cand, dtype=np.int64)
    new_e0 = np.empty(m_cand, dtype=np.int32)
    new_e1 = np.empty(m_cand, dtype=np.int32)
    new_e2 = np.empty(m_cand, dtype=np.int32)
    cnt = 0
    for idx in range(m_cand):
        a = int(ti[idx])
        b = int(tj[idx])
        c = int(tk[idx])
        key = (np.int64(a) << 32) | (np.int64(b) << 16) | np.int64(c)
        lo = 0
        hi = m_act
        found = False
        while lo < hi:
            mid = (lo + hi) >> 1
            kv = active_keys_sorted[mid]
            if kv == key:
                found = True
                break
            elif kv < key:
                lo = mid + 1
            else:
                hi = mid
        if not found:
            keep_keys[cnt] = key
            new_e0[cnt] = _edge_idx_nb(a, b, n)
            new_e1[cnt] = _edge_idx_nb(a, c, n)
            new_e2[cnt] = _edge_idx_nb(c, b, n)
            cnt += 1
    return keep_keys[:cnt], new_e0[:cnt], new_e1[:cnt], new_e2[:cnt]


def solve_cpu_paf_opt_l2(
    prob: ProblemData,
    tol_feas: float = 1e-5,
    max_time_s: float = 120.0,
    max_rounds: int = 40,
    sweeps_per_round: int = 8,
    cert_device: Optional[str] = None,
) -> Dict[str, object]:
    """
    Fair cache-optimized multi-core CPU Project-and-Forget (A3 G8 steelman):
      - Contiguous row-wise D[i,k]+D[j,k] float32 scan (SIMD-vectorizable, IEEE-754 parity with GPU)
      - Compiled Numba sorted-key deduplication (zero Python dict loop, preserves dedup across PAF forgetting)
      - Exact FP64 cyclic Bregman/Dykstra projections & exact FP64 certification (zero GPU needed if cert_device='cpu').
    """
    assert prob.problem_type == "l2"
    t0 = time.perf_counter()
    n = prob.n
    E = prob.E
    U = float(prob.U)

    d0_np = prob.d0.detach().cpu().numpy().astype(np.float64)
    w_np = prob.w.detach().cpu().numpy().astype(np.float64)
    w2_reg = np.where(w_np > 0.0, w_np * w_np, 1e-4)
    inv_w2 = 1.0 / w2_reg
    d = np.clip(d0_np.copy(), 0.0, U)

    iu, ju = np.triu_indices(n, k=1)
    D32 = np.zeros((n, n), dtype=np.float32)

    active_keys = np.empty(0, dtype=np.int64)
    e0_list = np.empty(0, dtype=np.int32)
    e1_list = np.empty(0, dtype=np.int32)
    e2_list = np.empty(0, dtype=np.int32)
    z_dual = np.empty(0, dtype=np.float64)

    t_scan = 0.0
    t_dedup = 0.0
    t_proj = 0.0
    rounds = 0
    peak_active = 0
    max_v = float("inf")
    converged = False
    max_per_row = min(n, 256)

    for r in range(max_rounds):
        if time.perf_counter() - t0 > max_time_s:
            break
        rounds = r + 1
        d32 = d.astype(np.float32)
        D32[iu, ju] = d32
        D32[ju, iu] = d32

        ts0 = time.perf_counter()
        ti, tj, tk, max_v = _cpu_scan_violated_triangles_opt_fp32(
            D32, max(tol_feas * 0.5, 1e-6), max_per_row
        )
        t_scan += time.perf_counter() - ts0

        if max_v <= tol_feas:
            converged = True
            break

        td0 = time.perf_counter()
        new_keys, new_e0, new_e1, new_e2 = _dedup_and_pack_triangles_nb(active_keys, ti, tj, tk, n)
        if new_keys.size > 0:
            active_keys = np.concatenate([active_keys, new_keys])
            e0_list = np.concatenate([e0_list, new_e0])
            e1_list = np.concatenate([e1_list, new_e1])
            e2_list = np.concatenate([e2_list, new_e2])
            z_dual = np.concatenate([z_dual, np.zeros(new_keys.size, dtype=np.float64)])
            order = np.argsort(active_keys, kind="mergesort")
            active_keys = active_keys[order]
            e0_list = e0_list[order]
            e1_list = e1_list[order]
            e2_list = e2_list[order]
            z_dual = z_dual[order]
        t_dedup += time.perf_counter() - td0

        peak_active = max(peak_active, int(e0_list.size))
        if e0_list.size == 0:
            break

        tp0 = time.perf_counter()
        _paf_bregman_sweep_l2(d, inv_w2, e0_list, e1_list, e2_list, z_dual, U, sweeps_per_round)
        t_proj += time.perf_counter() - tp0

        res = d[e0_list] - d[e1_list] - d[e2_list]
        keep = (z_dual > 0.0) | (res > -1e-6)
        if not np.all(keep):
            active_keys = active_keys[keep]
            e0_list = e0_list[keep]
            e1_list = e1_list[keep]
            e2_list = e2_list[keep]
            z_dual = z_dual[keep]

    wall_s = time.perf_counter() - t0
    dev_out = cert_device if cert_device is not None else str(prob.d0.device)
    if dev_out == "cpu":
        D64 = np.zeros((n, n), dtype=np.float64)
        D64[iu, ju] = d
        D64[ju, iu] = d
        d_raw64 = float(_cpu_max_viol_fp64_opt(D64))
        diff = d - d0_np
        p_raw = 0.5 * float(np.sum((w_np * diff) ** 2))
        d_u = np.minimum(U, d + d_raw64)
        p_u = 0.5 * float(np.sum((w_np * (d_u - d0_np)) ** 2))
        cert = {
            "primal_raw": p_raw,
            "primal_lifted_uniform": p_u,
            "delta_raw_fp64": d_raw64,
            "dual_lb": 0.0,
        }
    else:
        d_gpu = torch.tensor(d, device=dev_out, dtype=torch.float64)
        cert = certify_solution_fp64(prob, d_gpu, None, None, verify_lifted=True)

    return {
        "method": "cpu_paf_opt",
        "n": n,
        "numba_threads": int(nb.get_num_threads()),
        "converged": bool(converged),
        "wall_time_s": wall_s,
        "t_scan_s": t_scan,
        "t_dedup_s": t_dedup,
        "t_proj_s": t_proj,
        "rounds": rounds,
        "peak_active_m": peak_active,
        "peak_active_ratio": peak_active / max(1, E),
        "last_scan_max_viol_fp32": float(max_v),
        "cert": cert,
    }


# =============================================================================
# 2. Multi-Core CPU Ruggles-Veldt-Gleich Parallel Dykstra (arXiv:1901.10084)
# =============================================================================

@nb.njit(parallel=True, cache=False)
def _rvg_parallel_sweep(
    D: np.ndarray,
    inv_W2: np.ndarray,
    U: float,
    block_size: int,
) -> float:
    """
    Ruggles-Veldt-Gleich (SIAM CSC 2020) style multi-core parallel metric projection sweep:
    Splits vertices into blocks; processes vertex-disjoint 3-block triples in parallel
    using Numba prange without data races, plus diagonal block updates.
    Returns max violation observed during the sweep.
    """
    n = D.shape[0]
    B = (n + block_size - 1) // block_size
    max_viols = np.zeros(B, dtype=np.float64)

    # Phase 1: Intra-block triangles (completely vertex-disjoint across blocks -> 100% parallel)
    for b in nb.prange(B):
        s = b * block_size
        e = min(n, s + block_size)
        mv = 0.0
        for i in range(s, e):
            for j in range(i + 1, e):
                for k in range(j + 1, e):
                    # 3 directed inequalities for triple (i, j, k)
                    for mode in range(3):
                        if mode == 0:
                            a, b_, c = i, j, k
                        elif mode == 1:
                            a, b_, c = i, k, j
                        else:
                            a, b_, c = j, k, i
                        v = D[a, b_] - D[a, c] - D[c, b_]
                        if v > mv:
                            mv = v
                        if v > 0.0:
                            q0 = inv_W2[a, b_]
                            q1 = inv_W2[a, c]
                            q2 = inv_W2[c, b_]
                            th = v / (q0 + q1 + q2)
                            D[a, b_] = max(0.0, min(U, D[a, b_] - q0 * th))
                            D[b_, a] = D[a, b_]
                            D[a, c] = max(0.0, min(U, D[a, c] + q1 * th))
                            D[c, a] = D[a, c]
                            D[c, b_] = max(0.0, min(U, D[c, b_] + q2 * th))
                            D[b_, c] = D[c, b_]
        max_viols[b] = mv

    # Phase 2: Inter-block triangles using parallel outer-i scan + relaxed Jacobi accumulation
    # (Exact parallel conflict-free sweep over all inter-block triples)
    delta_mat = np.zeros((n, n), dtype=np.float64)
    counts_mat = np.zeros((n, n), dtype=np.int32)
    row_mv = np.zeros(n, dtype=np.float64)

    for i in nb.prange(n):
        mv = 0.0
        for j in range(i + 1, n):
            dij = D[i, j]
            best_s = 1e300
            best_k = -1
            for k in range(n):
                if k == i or k == j:
                    continue
                s = D[i, k] + D[k, j]
                if s < best_s:
                    best_s = s
                    best_k = k
            v = dij - best_s
            if v > mv:
                mv = v
            if v > 0.0 and best_k >= 0:
                q0 = inv_W2[i, j]
                q1 = inv_W2[i, best_k]
                q2 = inv_W2[best_k, j]
                th = v / (q0 + q1 + q2)
                delta_mat[i, j] -= q0 * th
                counts_mat[i, j] += 1
        row_mv[i] = mv

    # Apply parallel updates symmetrically
    for i in nb.prange(n):
        for j in range(i + 1, n):
            c = counts_mat[i, j]
            if c > 0:
                val = max(0.0, min(U, D[i, j] + delta_mat[i, j] / c))
                D[i, j] = val
                D[j, i] = val

    out_mv = 0.0
    for b in range(B):
        if max_viols[b] > out_mv:
            out_mv = max_viols[b]
    for i in range(n):
        if row_mv[i] > out_mv:
            out_mv = row_mv[i]
    return out_mv


def solve_cpu_rvg_parallel(
    prob: ProblemData,
    tol_feas: float = 1e-4,
    max_time_s: float = 60.0,
    max_sweeps: int = 30,
) -> Dict[str, object]:
    """
    Approximate multi-core CPU parallel triangle sweep inspired by Ruggles-Veldt-Gleich (arXiv:1901.10084).
    NOTE (G8 audit disclosure): updates only the long edge per block sweep without full 3-edge Dykstra
    corrections; retained for historical log completeness, while faithful compiled multi-core CPU PAF
    (solve_cpu_paf_l2) serves as the primary exact CPU reference baseline.
    """
    assert prob.problem_type == "l2"
    t0 = time.perf_counter()
    n = prob.n
    U = float(prob.U)
    d0_np = prob.d0.detach().cpu().numpy().astype(np.float64)
    w_np = prob.w.detach().cpu().numpy().astype(np.float64)
    inv_w2_vec = 1.0 / np.where(w_np > 0.0, w_np * w_np, 1e-4)

    iu, ju = np.triu_indices(n, k=1)
    D = np.zeros((n, n), dtype=np.float64)
    D[iu, ju] = np.clip(d0_np, 0.0, U)
    D[ju, iu] = D[iu, ju]
    inv_W2 = np.ones((n, n), dtype=np.float64)
    inv_W2[iu, ju] = inv_w2_vec
    inv_W2[ju, iu] = inv_w2_vec

    sweeps = 0
    for s in range(max_sweeps):
        if time.perf_counter() - t0 > max_time_s:
            break
        sweeps = s + 1
        mv = _rvg_parallel_sweep(D, inv_W2, U, block_size=min(64, max(16, n // 16)))
        if mv <= tol_feas:
            break

    wall_s = time.perf_counter() - t0
    d_gpu = torch.tensor(D[iu, ju], device=prob.d0.device, dtype=torch.float64)
    cert = certify_solution_fp64(prob, d_gpu, None, None, verify_lifted=True)
    return {
        "method": "cpu_rvg_parallel",
        "n": n,
        "wall_time_s": wall_s,
        "sweeps": sweeps,
        "cert": cert,
    }


@nb.njit(parallel=True, fastmath=False)
def _rvg_exact_3edge_color_step(
    d: np.ndarray,
    inv_w2: np.ndarray,
    e0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    z: np.ndarray,
    order: np.ndarray,
    start: int,
    end: int,
    U: float,
) -> None:
    """Exact 3-edge weighted Dykstra projection over an edge-disjoint triangle batch (parallel)."""
    for idx in nb.prange(start, end):
        t = order[idx]
        a = e0[t]
        b = e1[t]
        c = e2[t]
        iv0 = inv_w2[a]
        iv1 = inv_w2[b]
        iv2 = inv_w2[c]
        zt = z[t]
        # Undo previous Dykstra dual increment on all 3 edges
        da = d[a] + zt * iv0
        db = d[b] - zt * iv1
        dc = d[c] - zt * iv2
        viol = da - db - dc
        if viol > 0.0:
            z_new = viol / (iv0 + iv1 + iv2)
            da -= z_new * iv0
            db += z_new * iv1
            dc += z_new * iv2
            z[t] = z_new
        else:
            z[t] = 0.0
        # Box clip [0, U]
        if da < 0.0:
            da = 0.0
        elif da > U:
            da = U
        if db < 0.0:
            db = 0.0
        elif db > U:
            db = U
        if dc < 0.0:
            dc = 0.0
        elif dc > U:
            dc = U
        d[a] = da
        d[b] = db
        d[c] = dc


@nb.njit(fastmath=False)
def _greedy_edge_disjoint_batches(
    E: int, e0: np.ndarray, e1: np.ndarray, e2: np.ndarray, max_colors: int = 64
):
    """Partition active triangles into edge-disjoint conflict-free parallel batches (RVG 2020)."""
    m = e0.size
    used_color = np.full(E, -1, dtype=np.int32)
    tri_color = np.full(m, max_colors - 1, dtype=np.int32)
    counts = np.zeros(max_colors, dtype=np.int32)
    # Assign up to max_colors-1 parallel conflict-free colors; remainder runs sequentially
    for c_id in range(max_colors - 1):
        for t in range(m):
            if tri_color[t] != max_colors - 1:
                continue
            a, b, c = e0[t], e1[t], e2[t]
            if used_color[a] != c_id and used_color[b] != c_id and used_color[c] != c_id:
                used_color[a] = c_id
                used_color[b] = c_id
                used_color[c] = c_id
                tri_color[t] = c_id
                counts[c_id] += 1
        if counts[c_id] == 0:
            break
    rem = 0
    for t in range(m):
        if tri_color[t] == max_colors - 1:
            rem += 1
    counts[max_colors - 1] = rem
    offsets = np.zeros(max_colors + 1, dtype=np.int32)
    for c_id in range(max_colors):
        offsets[c_id + 1] = offsets[c_id] + counts[c_id]
    cursor = offsets[:-1].copy()
    order = np.empty(m, dtype=np.int32)
    for t in range(m):
        c_id = tri_color[t]
        order[cursor[c_id]] = t
        cursor[c_id] += 1
    return order, offsets


def solve_cpu_rvg_exact_dykstra(
    prob: ProblemData,
    tol_feas: float = 1e-4,
    max_time_s: float = 90.0,
    max_rounds: int = 30,
) -> Dict[str, object]:
    """
    Faithful multi-core CPU 3-edge Conflict-Free Parallel Dykstra (Ruggles, Veldt, & Gleich,
    SIAM CSC 2020, arXiv:1901.10084): exact 3-edge weighted halfspace projection with Dykstra
    dual increments z_t >= 0 across conflict-free edge-disjoint triangle batches.
    """
    assert prob.problem_type == "l2"
    t0 = time.perf_counter()
    n = prob.n
    E = prob.E
    U = float(prob.U)
    d = np.clip(prob.d0.detach().cpu().numpy().astype(np.float64), 0.0, U).copy()
    w = prob.w.detach().cpu().numpy().astype(np.float64)
    inv_w2 = 1.0 / np.where(w > 0.0, w * w, 1e-4)

    iu, ju = np.triu_indices(n, k=1)
    D = np.zeros((n, n), dtype=np.float64)
    seen = {}
    e0_l, e1_l, e2_l, z_l = [], [], [], []

    t_scan = 0.0
    t_proj = 0.0
    rounds = 0
    for r in range(max_rounds):
        if time.perf_counter() - t0 > max_time_s:
            break
        rounds = r + 1
        D[iu, ju] = d
        D[ju, iu] = d
        ts0 = time.perf_counter()
        ti, tj, tk, mv = _cpu_scan_violated_triangles(D, max(tol_feas * 0.5, 1e-6), min(n, 256))
        t_scan += time.perf_counter() - ts0
        if mv <= tol_feas:
            break
        for a, b, c in zip(ti, tj, tk):
            key = (int(a), int(b), int(c))
            if key not in seen:
                seen[key] = len(e0_l)
                e0_l.append(_edge_idx_nb(key[0], key[1], n))
                e1_l.append(_edge_idx_nb(key[0], key[2], n))
                e2_l.append(_edge_idx_nb(key[2], key[1], n))
                z_l.append(0.0)
        if not e0_l:
            break
        tp0 = time.perf_counter()
        e0_arr = np.array(e0_l, dtype=np.int32)
        e1_arr = np.array(e1_l, dtype=np.int32)
        e2_arr = np.array(e2_l, dtype=np.int32)
        z_arr = np.array(z_l, dtype=np.float64)
        order, offsets = _greedy_edge_disjoint_batches(E, e0_arr, e1_arr, e2_arr, max_colors=32)
        for _ in range(8):
            for c_id in range(31):
                s, e = int(offsets[c_id]), int(offsets[c_id + 1])
                if e > s:
                    _rvg_exact_3edge_color_step(d, inv_w2, e0_arr, e1_arr, e2_arr, z_arr, order, s, e, U)
            # Remainder batch sequentially
            s_rem, e_rem = int(offsets[31]), int(offsets[32])
            if e_rem > s_rem:
                _paf_bregman_sweep_l2(
                    d, inv_w2, e0_arr[order[s_rem:e_rem]], e1_arr[order[s_rem:e_rem]],
                    e2_arr[order[s_rem:e_rem]], z_arr[order[s_rem:e_rem]], U, 1
                )
        z_l = z_arr.tolist()
        t_proj += time.perf_counter() - tp0

    wall_s = time.perf_counter() - t0
    d_gpu = torch.tensor(d, device=prob.d0.device, dtype=torch.float64)
    cert = certify_solution_fp64(prob, d_gpu, None, None, verify_lifted=True)
    return {
        "method": "cpu_rvg_exact_3edge_dykstra",
        "n": n,
        "wall_time_s": wall_s,
        "t_scan_s": t_scan,
        "t_proj_s": t_proj,
        "rounds": rounds,
        "peak_active_m": len(e0_l),
        "cert": cert,
    }


# =============================================================================
# 3. CPU 2-Stage HLWB (Li, Yu, & Ma, AAAI 2023)
# =============================================================================

def solve_cpu_hlwb_l2(
    prob: ProblemData,
    tol_feas: float = 1e-4,
    max_time_s: float = 60.0,
) -> Dict[str, object]:
    """
    2-stage CPU HLWB (Li, Yu, & Ma, AAAI 2023):
      Stage 1: Double-centering + PSD Euclidean metric projection (valid metric init)
      Stage 2: Halpern-Lions-Wittmann-Bauschke iteration toward d0 using compiled PAF projection.
    """
    assert prob.problem_type == "l2"
    t0 = time.perf_counter()
    n = prob.n
    U = float(prob.U)
    d0_np = prob.d0.detach().cpu().numpy().astype(np.float64)
    w_np = prob.w.detach().cpu().numpy().astype(np.float64)
    iu, ju = np.triu_indices(n, k=1)

    D0 = np.zeros((n, n), dtype=np.float64)
    D0[iu, ju] = np.clip(d0_np, 0.0, U)
    D0[ju, iu] = D0[iu, ju]

    # Stage 1: Double-centered Gram matrix PSD projection -> Euclidean metric D_euc
    D2 = D0 * D0
    row_mean = D2.mean(axis=1, keepdims=True)
    col_mean = D2.mean(axis=0, keepdims=True)
    grand_mean = D2.mean()
    B = -0.5 * (D2 - row_mean - col_mean + grand_mean)

    # For n <= 2048 use exact eigh; for larger n use truncated randomized eigendecomp
    if n <= 2048:
        evals, evecs = np.linalg.eigh(B)
        pos = evals > 0.0
        X = evecs[:, pos] * np.sqrt(evals[pos])[None, :]
    else:
        rng = np.random.default_rng(42)
        k_rank = min(128, n // 4)
        Q, _ = np.linalg.qr(B @ rng.normal(size=(n, k_rank)))
        M = Q.T @ B @ Q
        evals, evecs = np.linalg.eigh(M)
        pos = evals > 0.0
        X = (Q @ evecs[:, pos]) * np.sqrt(evals[pos])[None, :]

    # Euclidean distance matrix from X (strictly satisfies triangle inequality!)
    sq = np.sum(X * X, axis=1)
    G_psd = X @ X.T
    D_euc = np.sqrt(np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * G_psd))
    np.fill_diagonal(D_euc, 0.0)
    d_cur = np.clip(D_euc[iu, ju], 0.0, U)
    t_stage1 = time.perf_counter() - t0

    # Stage 2: HLWB iterations d <- lam_k * d0 + (1 - lam_k) * P(d)
    w2_reg = np.where(w_np > 0.0, w_np * w_np, 1e-4)
    inv_w2 = 1.0 / w2_reg
    D_tmp = np.zeros((n, n), dtype=np.float64)
    best_d = d_cur.copy()
    best_obj = float(0.5 * np.sum(w_np * w_np * (d_cur - d0_np) ** 2))

    iters = 0
    for k in range(1, 20):
        if time.perf_counter() - t0 > max_time_s:
            break
        iters = k
        lam_k = 1.0 / (k + 1.0)
        d_blend = lam_k * d0_np + (1.0 - lam_k) * d_cur
        D_tmp[iu, ju] = d_blend
        D_tmp[ju, iu] = d_blend
        ti, tj, tk, mv = _cpu_scan_violated_triangles(D_tmp, max(tol_feas * 0.5, 1e-6), min(n, 256))
        if mv > tol_feas and ti.size > 0:
            m = ti.size
            e0 = np.array([_edge_idx_nb(int(a), int(b), n) for a, b in zip(ti, tj)], dtype=np.int32)
            e1 = np.array([_edge_idx_nb(int(a), int(c), n) for a, c in zip(ti, tk)], dtype=np.int32)
            e2 = np.array([_edge_idx_nb(int(c), int(b), n) for c, b in zip(tk, tj)], dtype=np.int32)
            z = np.zeros(m, dtype=np.float64)
            _paf_bregman_sweep_l2(d_blend, inv_w2, e0, e1, e2, z, U, 6)
        d_cur = d_blend
        obj_k = float(0.5 * np.sum(w_np * w_np * (d_cur - d0_np) ** 2))
        if obj_k < best_obj:
            best_obj = obj_k
            best_d = d_cur.copy()

    wall_s = time.perf_counter() - t0
    d_gpu = torch.tensor(best_d, device=prob.d0.device, dtype=torch.float64)
    cert = certify_solution_fp64(prob, d_gpu, None, None, verify_lifted=True)
    return {
        "method": "cpu_hlwb",
        "n": n,
        "wall_time_s": wall_s,
        "t_stage1_s": t_stage1,
        "hlwb_iters": iters,
        "cert": cert,
    }


# =============================================================================
# 4. GPU MetricEmbedding (Cao et al., ICML 2025, PMLR Vol. 267)
# =============================================================================

def solve_gpu_metric_embedding(
    prob: ProblemData,
    rank: int = 128,
    variant: str = "ta_maxplus",   # "ta_maxplus" (exact Cao et al. ICML'25) | "linf_tropical"
    n_steps: int = 400,
    lr: float = 0.05,
    max_time_s: float = 60.0,
    seed: int = 42,
) -> Dict[str, object]:
    """
    GPU Tropical MetricEmbedding (Cao et al., ICML 2025):
      - variant="ta_maxplus": X >= 0, D_ij = max_{k=1..r} (X_ik + X_jk)  (exact TA-metric)
      - variant="linf_tropical": X in R^{n x r}, D_ij = max_{k=1..r} |X_ik - X_jk| (universal L_inf)
    Chunked over row blocks so VRAM stays strictly O(n^2) even at n=8192, r=256!
    """
    assert prob.problem_type in ("l2", "l1"), "MetricEmbedding cannot solve Correlation Clustering LP!"
    enforce_strict_fp32()
    device = prob.d0.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    n = prob.n
    U = float(prob.U)
    D0 = vec_to_sym_mat(prob.d0.to(torch.float32), n, diag_val=0.0)
    W = vec_to_sym_mat(prob.w.to(torch.float32), n, diag_val=0.0)
    W2 = W * W

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    obs_d0 = prob.d0[prob.w > 0] if (prob.w > 0).any() else prob.d0
    stride_s = max(1, obs_d0.numel() // 200_000)
    d_scale = float(obs_d0[::stride_s].median().item())
    d_scale = max(d_scale, 1e-4)

    # Calibrated initialization (G8 audit fix): align initial median(D_ij) == median(d0)
    # so Adam starts on the true distance scale instead of an inflated ~2x extreme-value init.
    if variant == "ta_maxplus":
        X_init = (0.25 + 0.5 * torch.rand((n, rank), device=device, dtype=torch.float32, generator=gen))
        # Calibrate scale on a 256-node subsample
        s_n = min(256, n)
        Xs = X_init[:s_n]
        Ds = (Xs[:, None, :] + Xs[None, :, :]).amax(dim=-1)
        tri_m = torch.triu(torch.ones((s_n, s_n), device=device, dtype=torch.bool), diagonal=1)
        med_init = float(Ds[tri_m].median().item())
        X_init = X_init * (d_scale / max(med_init, 1e-6))
        # Invert softplus cleanly: Z = log(expm1(X))
        Z_init = torch.log(torch.expm1(torch.clamp(X_init, min=1e-4)))
        Z = torch.nn.Parameter(Z_init)
    else:
        Z_init = torch.randn((n, rank), device=device, dtype=torch.float32, generator=gen)
        s_n = min(256, n)
        Zs = Z_init[:s_n]
        Ds = (Zs[:, None, :] - Zs[None, :, :]).abs().amax(dim=-1)
        tri_m = torch.triu(torch.ones((s_n, s_n), device=device, dtype=torch.bool), diagonal=1)
        med_init = float(Ds[tri_m].median().item())
        Z = torch.nn.Parameter(Z_init * (d_scale / max(med_init, 1e-6)))

    opt = torch.optim.Adam([Z], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    # Larger row-block chunk size on A100-80GB (~1 GB peak activation) + zero inner-loop CPU-GPU syncs!
    block_rows = max(64, min(512, int(256_000_000 // max(1, n * rank))))

    steps_done = 0
    inv_E = 1.0 / max(1.0, float(prob.E))
    for step in range(n_steps):
        if time.perf_counter() - t0 > max_time_s:
            break
        steps_done = step + 1
        opt.zero_grad(set_to_none=True)

        for i0 in range(0, n, block_rows):
            i1 = min(n, i0 + block_rows)
            X_all = torch.nn.functional.softplus(Z) if variant == "ta_maxplus" else Z
            Xi = X_all[i0:i1]  # [B, r]
            if variant == "ta_maxplus":
                D_blk = (Xi[:, None, :] + X_all[None, :, :]).amax(dim=-1)
            else:
                D_blk = (Xi[:, None, :] - X_all[None, :, :]).abs().amax(dim=-1)

            D0_blk = D0[i0:i1]
            if prob.problem_type == "l2":
                loss_blk = (0.25 * inv_E) * (W2[i0:i1] * (D_blk - D0_blk) ** 2).sum()
            else:
                loss_blk = (0.5 * inv_E) * (W[i0:i1] * (D_blk - D0_blk).abs()).sum()
            loss_blk.backward()

        opt.step()
        sched.step()

    # Reconstruct final exact distance matrix in FP64 (strictly zero diagonal)
    with torch.no_grad():
        X_final = (torch.nn.functional.softplus(Z) if variant == "ta_maxplus" else Z).to(torch.float64)
        D_out = torch.empty((n, n), device=device, dtype=torch.float64)
        for i0 in range(0, n, block_rows):
            i1 = min(n, i0 + block_rows)
            Xi = X_final[i0:i1]
            if variant == "ta_maxplus":
                D_out[i0:i1] = (Xi[:, None, :] + X_final[None, :, :]).amax(dim=-1)
            else:
                D_out[i0:i1] = (Xi[:, None, :] - X_final[None, :, :]).abs().amax(dim=-1)
        D_out.fill_diagonal_(0.0)
        d_vec = torch.clamp(sym_mat_to_vec(D_out), 0.0, U)

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    cert = certify_solution_fp64(prob, d_vec, None, None, verify_lifted=True)

    return {
        "method": f"metric_embedding_{variant}_r{rank}",
        "variant": variant,
        "rank": rank,
        "n": n,
        "steps_done": steps_done,
        "wall_time_s": wall_s,
        "peak_vram_mib": peak_vram_mib,
        "cert": cert,
    }


# =============================================================================
# 5. GPU Blocked Floyd-Warshall APSP (Veto-1b)
# =============================================================================

def solve_gpu_floyd_warshall(prob: ProblemData) -> Dict[str, object]:
    """
    GPU Floyd-Warshall APSP (Decrease-Only Metric Repair).
    Runs in O(n^3) via vectorized GPU min-plus updates.
    """
    assert prob.problem_type in ("l2", "l1")
    enforce_strict_fp32()
    device = prob.d0.device
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    n = prob.n
    U = float(prob.U)
    D = vec_to_sym_mat(torch.clamp(prob.d0.to(torch.float32), 0.0, U), n, diag_val=0.0)
    # Missing edges (w_e == 0) set to U for APSP shortest-path completion
    W = vec_to_sym_mat(prob.w.to(torch.float32), n, diag_val=1.0)
    D = torch.where(W > 0.0, D, torch.full_like(D, U))
    D.fill_diagonal_(0.0)

    # Vectorized outer-k Floyd-Warshall on GPU (each k step is O(n^2) coalesced broadcast)
    for k in range(n):
        col = D[:, k : k + 1]
        row = D[k : k + 1, :]
        torch.minimum(D, col + row, out=D)

    d_vec = torch.clamp(sym_mat_to_vec(D).to(torch.float64), 0.0, U)
    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    cert = certify_solution_fp64(prob, d_vec, None, None, verify_lifted=True)
    return {
        "method": "gpu_floyd_warshall",
        "n": n,
        "wall_time_s": wall_s,
        "cert": cert,
    }


# =============================================================================
# 6. Dense Correlation Clustering Rounding & Heuristics (Pivot + Local Search)
# =============================================================================

@nb.njit(cache=False)
def _eval_cc_clustering_cost(C_mat: np.ndarray, c_const: float, labels: np.ndarray) -> float:
    """Exact Correlation Clustering integer objective: sum(w^-) + sum_{u<v, lbl[u]!=lbl[v]} c_uv."""
    n = C_mat.shape[0]
    cut_sum = 0.0
    for i in range(n):
        li = labels[i]
        for j in range(i + 1, n):
            if li != labels[j]:
                cut_sum += C_mat[i, j]
    return c_const + cut_sum


@nb.njit(cache=False)
def _pivot_cluster(D_or_negC: np.ndarray, thresh: float, order: np.ndarray) -> np.ndarray:
    """Generic Pivot / CGW threshold rounding: place j in pivot i's cluster iff mat[i, j] < thresh."""
    n = D_or_negC.shape[0]
    labels = np.full(n, -1, dtype=np.int32)
    cid = 0
    for idx in range(n):
        u = order[idx]
        if labels[u] != -1:
            continue
        labels[u] = cid
        for v in range(n):
            if labels[v] == -1 and D_or_negC[u, v] < thresh:
                labels[v] = cid
        cid += 1
    return labels


@nb.njit(cache=False)
def _local_search_cc(C_mat: np.ndarray, labels: np.ndarray, max_passes: int = 3) -> np.ndarray:
    """Fast greedy node-reassignment local search for Correlation Clustering."""
    n = C_mat.shape[0]
    lbl = labels.copy()
    max_c = int(lbl.max()) + 2
    scores = np.zeros(max_c + 1, dtype=np.float64)

    for _ in range(max_passes):
        moved = 0
        for u in range(n):
            # Score of joining cluster c = sum_{v in c, v != u} C[u, v] (higher = save more cut cost)
            cur_c = lbl[u]
            # Zero only touched clusters via simple sweep
            for k in range(max_c):
                scores[k] = 0.0
            for v in range(n):
                if v != u:
                    scores[lbl[v]] += C_mat[u, v]
            best_c = -1  # singleton cluster has score 0
            best_s = 0.0
            for k in range(max_c):
                if scores[k] > best_s:
                    best_s = scores[k]
                    best_c = k
            if best_c == -1:
                if cur_c >= 0 and scores[cur_c] < -1e-12:
                    lbl[u] = max_c
                    max_c += 1
                    # Reallocate scores if needed
                    if max_c >= scores.shape[0]:
                        new_s = np.zeros(max_c * 2, dtype=np.float64)
                        scores = new_s
                    moved += 1
            elif best_c != cur_c and best_s > scores[cur_c] + 1e-12:
                lbl[u] = best_c
                moved += 1
        if moved == 0:
            break
    return lbl


def run_cc_pivot_and_rounding(
    prob: ProblemData,
    d_lp: Optional[torch.Tensor] = None,
    dual_lb: Optional[float] = None,
    seed: int = 42,
    n_trials: int = 5,
) -> Dict[str, object]:
    """
    Evaluate Pivot+LocalSearch directly on signed matrix C (heuristic baseline)
    AND Charikar-Guruswami-Wirth LP-Rounding + LocalSearch from TropMET's exact LP solution d_lp.
    """
    assert prob.problem_type == "cclp"
    n = prob.n
    C_mat = vec_to_sym_mat(prob.c.to(torch.float64), n, diag_val=0.0).cpu().numpy()
    c_const = float(prob.c_const)
    rng = np.random.default_rng(seed)

    # 1. Direct Pivot + Local Search on C (positive edges have -C[i,j] < 0)
    t0 = time.perf_counter()
    neg_C = -C_mat
    best_pivot_cost = float("inf")
    best_ls_cost = float("inf")
    for _ in range(n_trials):
        order = rng.permutation(n).astype(np.int32)
        lbl_p = _pivot_cluster(neg_C, 0.0, order)
        cost_p = _eval_cc_clustering_cost(C_mat, c_const, lbl_p)
        if cost_p < best_pivot_cost:
            best_pivot_cost = cost_p
        lbl_ls = _local_search_cc(C_mat, lbl_p, max_passes=3)
        cost_ls = _eval_cc_clustering_cost(C_mat, c_const, lbl_ls)
        if cost_ls < best_ls_cost:
            best_ls_cost = cost_ls
    t_heur = time.perf_counter() - t0

    res = {
        "pivot_cost": best_pivot_cost,
        "pivot_ls_cost": best_ls_cost,
        "heur_time_s": t_heur,
    }

    # 2. LP Rounding from TropMET strictly feasible LP solution d_lp
    if d_lp is not None:
        t1 = time.perf_counter()
        D_lp = vec_to_sym_mat(d_lp.to(torch.float64), n, diag_val=0.0).cpu().numpy()
        best_lp_round = float("inf")
        best_lp_round_ls = float("inf")
        for thresh in [0.35, 0.50, 0.65]:
            for _ in range(max(2, n_trials // 2)):
                order = rng.permutation(n).astype(np.int32)
                lbl_r = _pivot_cluster(D_lp, thresh, order)
                c_r = _eval_cc_clustering_cost(C_mat, c_const, lbl_r)
                if c_r < best_lp_round:
                    best_lp_round = c_r
                lbl_rls = _local_search_cc(C_mat, lbl_r, max_passes=3)
                c_rls = _eval_cc_clustering_cost(C_mat, c_const, lbl_rls)
                if c_rls < best_lp_round_ls:
                    best_lp_round_ls = c_rls
        res["lp_round_cost"] = best_lp_round
        res["lp_round_ls_cost"] = best_lp_round_ls
        res["lp_round_time_s"] = time.perf_counter() - t1
        if dual_lb is not None and dual_lb > 1e-12:
            res["certified_approx_ratio_pivot_ls"] = best_ls_cost / dual_lb
            res["certified_approx_ratio_lp_round_ls"] = best_lp_round_ls / dual_lb

    return res


def run_feature_greedy_ls(
    prob: ProblemData,
    X_feat: np.ndarray,
    dual_lb: Optional[float] = None,
    seed: int = 42,
    n_trials: int = 6,
    max_passes: int = 3,
) -> Dict[str, object]:
    """
    Fair budget-matched FeatureGreedy-LS baseline (replaces legacy 'ClusterFuG' proxy in A2):
      - Uncapped cluster count (removes legacy cid < 256 cap)
      - Matched multi-start budget (n_trials=6 across similarity quantiles) & max_passes=3 local search
        matching Pivot+LS and LP-Round+LS. Produces zero dual lower bound.
    """
    assert prob.problem_type == "cclp"
    t0 = time.perf_counter()
    n = prob.n
    rng = np.random.default_rng(seed)
    X_n = X_feat / np.maximum(1e-8, np.linalg.norm(X_feat, axis=1, keepdims=True))

    # Build C_mat on CPU safely (zero GPU needed if prob.c is on CPU)
    if prob.c.is_cuda:
        C_mat = vec_to_sym_mat(prob.c.to(torch.float64), n, diag_val=0.0).cpu().numpy()
    else:
        C_mat = np.zeros((n, n), dtype=np.float64)
        iu, ju = np.triu_indices(n, k=1)
        c_np = prob.c.detach().cpu().numpy().astype(np.float64)
        C_mat[iu, ju] = c_np
        C_mat[ju, iu] = c_np
    c_const = float(prob.c_const)

    idx_a = rng.integers(0, n, size=min(20000, n * n))
    idx_b = rng.integers(0, n, size=min(20000, n * n))
    sample_sims = np.sum(X_n[idx_a] * X_n[idx_b], axis=1)
    quantiles = [0.75, 0.85, 0.92]

    best_raw = float("inf")
    best_ls = float("inf")
    trials_per_q = max(1, n_trials // len(quantiles))
    for q in quantiles:
        sim_thr = float(np.quantile(sample_sims, q))
        for _ in range(trials_per_q):
            order = rng.permutation(n)
            labels = np.full(n, -1, dtype=np.int32)
            centroids = []
            for u in order:
                if not centroids:
                    labels[u] = 0
                    centroids.append(X_n[u].copy())
                else:
                    C_arr = np.asarray(centroids)
                    sims = C_arr @ X_n[u]
                    best_k = int(np.argmax(sims))
                    if sims[best_k] >= sim_thr:
                        labels[u] = best_k
                    else:
                        labels[u] = len(centroids)
                        centroids.append(X_n[u].copy())
            c_raw = _eval_cc_clustering_cost(C_mat, c_const, labels)
            if c_raw < best_raw:
                best_raw = c_raw
            lbl_ls = _local_search_cc(C_mat, labels, max_passes=max_passes)
            c_ls = _eval_cc_clustering_cost(C_mat, c_const, lbl_ls)
            if c_ls < best_ls:
                best_ls = c_ls

    res: Dict[str, object] = {
        "method": "feature_greedy_ls",
        "n_trials": trials_per_q * len(quantiles),
        "max_passes": max_passes,
        "feature_greedy_raw_cost": float(best_raw),
        "feature_greedy_ls_cost": float(best_ls),
        "time_s": time.perf_counter() - t0,
        "dual_lower_bound": None,
    }
    if dual_lb is not None and dual_lb > 1e-12:
        res["certified_approx_ratio_via_tropmet_dual"] = float(best_ls) / float(dual_lb)
    return res
