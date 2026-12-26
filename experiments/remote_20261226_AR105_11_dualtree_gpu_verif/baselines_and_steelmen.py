"""
baselines_and_steelmen.py — Official External CPU Baselines (dtai-veritas C++ single &
16-process parallel, Multi-Threaded HiGHS) and GPU Steelman Veto-1a (Single & Batched
Block-Diagonal GPU-PDHG / cuPDLP-style Sparse LP) for AR105-11 (DualTree-GPU).
"""
from __future__ import annotations

import concurrent.futures
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from dualtree_core import CompiledQuery, EnsembleData

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Official C++ Veritas (dtai-veritas) Exact & 16-Process Parallel Solver
# =============================================================================

def build_veritas_addtree(ens: EnsembleData, sign: float = 1.0):
    """
    Build an exact veritas.AddTree from our verified EnsembleData (avoiding
    dtai-veritas's XGBoost 3.5 JSON base_weights bug, guaranteeing 0.0 diff vs XGBoost f64
    and <=1e-12 diff vs LightGBM raw_score).
    Note: Veritas splits are strictly '<' in float64; for LightGBM ('<='), we use
    nextafter(thr, +inf) in float64 so x <= thr <=> x < nextafter(thr, +inf)!
    """
    import veritas

    at = veritas.AddTree(1, veritas.AddTreeType.REGR)
    at.set_base_score(0, 0.0)
    is_le = (ens.split_op == "<=")
    for tr in ens.trees:
        vt = at.add_tree()
        stack = [(0, vt.root())]
        while stack:
            u, vu = stack.pop()
            if tr.is_leaf[u]:
                vt.set_leaf_value(vu, 0, float(sign * tr.leaf_value[u]))
            else:
                thr = float(tr.split_thresh[u])
                if is_le:
                    thr = float(np.nextafter(np.float64(thr), np.float64(np.inf)))
                vt.split(vu, int(tr.split_feat[u]), thr)
                stack.append((int(tr.left_child[u]), vt.left(vu)))
                stack.append((int(tr.right_child[u]), vt.right(vu)))
    return at


def solve_veritas_query(
    at,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    time_limit: float = 30.0,
    focal_eps: Optional[float] = None,
    max_memory_bytes: int = 8 * 1024 * 1024 * 1024,
    is_f32: bool = True,
) -> Dict:
    """Run official C++ Veritas (laudv/veritas via dtai-veritas) on query box [x_lo, x_hi]."""
    import veritas

    t0 = time.perf_counter()
    box = []
    for j in range(len(x_lo)):
        if is_f32:
            lo_j = float(np.float32(x_lo[j]))
            hi_j = float(np.nextafter(np.float32(x_hi[j]), np.float32(np.inf)))
        else:
            lo_j = float(np.float64(x_lo[j]))
            hi_j = float(np.nextafter(np.float64(x_hi[j]), np.float64(np.inf)))
        box.append(veritas.Interval(lo_j, hi_j))

    at_pruned = at.prune(box)
    cfg = veritas.Config(veritas.HeuristicType.MAX_OUTPUT)
    cfg.stop_when_optimal = True
    cfg.max_memory = int(max_memory_bytes)
    if focal_eps is not None:
        cfg.focal_eps = float(focal_eps)

    s = cfg.get_search(at_pruned)
    t_setup = time.perf_counter() - t0

    t_solve0 = time.perf_counter()
    while not s.is_optimal():
        rem = time_limit - (time.perf_counter() - t_solve0)
        if rem <= 0.0:
            break
        stop_reason = s.step_for(min(rem, 1.0), 10000)
        if stop_reason == veritas.StopReason.OPTIMAL or stop_reason == veritas.StopReason.OUT_OF_MEMORY:
            break
        if s.num_open() == 0:
            break
    t_solve = time.perf_counter() - t_solve0
    t_total = time.perf_counter() - t0

    bounds = s.current_bounds()
    lb = float(bounds.atleast)
    if s.num_solutions() > 0:
        sol_best = s.get_solution(0)
        lb = max(lb, float(sol_best.output))
    is_opt = bool(s.is_optimal())
    ub = float(bounds.best) if is_opt else max(float(bounds.top_of_open), lb)

    stats = s.stats
    return {
        "optimal": is_opt,
        "ub": ub,
        "lb": lb,
        "gap": float(max(0.0, ub - lb)) if (math.isfinite(ub) and math.isfinite(lb)) else float("inf"),
        "setup_s": float(t_setup),
        "solve_s": float(t_solve),
        "total_s": float(t_total),
        "steps": int(stats.num_steps),
        "open_remaining": int(s.num_open()),
        "used_mem_mib": float(s.get_used_memory()) / (1024.0 * 1024.0),
    }


_WORKER_AT_POS = None
_WORKER_AT_NEG = None
_WORKER_IS_F32 = True


def _veritas_worker_init(ens: EnsembleData):
    global _WORKER_AT_POS, _WORKER_AT_NEG, _WORKER_IS_F32
    _WORKER_AT_POS = build_veritas_addtree(ens, sign=1.0)
    _WORKER_AT_NEG = build_veritas_addtree(ens, sign=-1.0)
    _WORKER_IS_F32 = (ens.thresh_dtype == "float32")


def _veritas_worker_run(task: Tuple[np.ndarray, np.ndarray, float, float]) -> Dict:
    x_lo, x_hi, sign, tl = task
    at = _WORKER_AT_POS if sign > 0 else _WORKER_AT_NEG
    return solve_veritas_query(
        at, x_lo, x_hi, time_limit=tl,
        max_memory_bytes=2 * 1024 * 1024 * 1024,
        is_f32=_WORKER_IS_F32,
    )


def solve_veritas_batch_parallel(
    ens: EnsembleData,
    boxes: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    time_limit_per_query: float = 5.0,
    n_workers: int = 16,
) -> Dict:
    """
    P0-5 Fair Multi-Core CPU Steelman for N=100 Batch Throughput:
    Runs official C++ Veritas across n_workers=16 parallel OS processes.
    """
    tasks = [(x_lo, x_hi, sign, time_limit_per_query) for (x_lo, x_hi, sign) in boxes]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=int(n_workers),
        initializer=_veritas_worker_init,
        initargs=(ens,),
    ) as pool:
        # Warm up workers before timing (short 0.05s cap)
        warm_tasks = [(x_lo, x_hi, sign, 0.05) for (x_lo, x_hi, sign) in boxes[:min(n_workers, len(tasks))]]
        _ = list(pool.map(_veritas_worker_run, warm_tasks))
        t0 = time.perf_counter()
        results = list(pool.map(_veritas_worker_run, tasks))
        wall_s = time.perf_counter() - t0

    opt_cnt = sum(1 for r in results if r["optimal"])
    med_gap = float(np.median([r["gap"] for r in results]))
    return {
        "n_queries": len(boxes),
        "n_workers": int(n_workers),
        "wall_s": float(wall_s),
        "e2e_s": float(wall_s),
        "ms_per_query": float(1000.0 * wall_s / max(len(boxes), 1)),
        "opt_count": int(opt_cnt),
        "opt_rate": float(opt_cnt / max(len(boxes), 1)),
        "median_gap": med_gap,
    }


# =============================================================================
# 1b. Gate-1 Anti-HOLD #2: 16-Process Parallel HiGHS (16 x 1-thread) Full Q=100
# =============================================================================

_HIGHS_WORKER_ENS = None


def _highs_worker_init(ens: EnsembleData):
    global _HIGHS_WORKER_ENS
    _HIGHS_WORKER_ENS = ens


def _highs_worker_run(task: Tuple[np.ndarray, np.ndarray, float, float, float]) -> Dict:
    from dualtree_core import compile_query, solve_kantchelian_highs
    x_lo, x_hi, sign, tl, abs_gap = task
    t0 = time.perf_counter()
    cq = compile_query(_HIGHS_WORKER_ENS, x_lo, x_hi, sign=sign)
    t_comp = time.perf_counter() - t0
    res = solve_kantchelian_highs(cq, mip=True, threads=1, time_limit=tl, abs_gap=abs_gap, rel_gap=1e-9)
    return {
        "optimal": bool(res["optimal"]),
        "ub": float(res["ub"]),
        "lb": float(res["lb"]),
        "gap": float(res["gap"]),
        "compile_s": float(t_comp),
        "build_s": float(res["build_s"]),
        "solve_s": float(res["solve_s"]),
        "total_s": float(t_comp + res["total_s"]),
    }


def solve_highs_batch_parallel(
    ens: EnsembleData,
    boxes: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    time_limit_per_query: float = 10.0,
    n_workers: int = 16,
    abs_gap: float = 1e-6,
) -> Dict:
    """
    Gate-1 Anti-HOLD #2 Fair CPU Batch Steelman:
    Runs 16 parallel OS processes, each executing HiGHS MILP(threads=1, mip_abs_gap=abs_gap)
    on ALL Q=100 queries (avoiding HiGHS single-query multi-thread overhead!).
    """
    tasks = [(x_lo, x_hi, sign, time_limit_per_query, abs_gap) for (x_lo, x_hi, sign) in boxes]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=int(n_workers),
        initializer=_highs_worker_init,
        initargs=(ens,),
    ) as pool:
        warm = [(x_lo, x_hi, sign, 0.05, abs_gap) for (x_lo, x_hi, sign) in boxes[:min(n_workers, len(tasks))]]
        _ = list(pool.map(_highs_worker_run, warm))
        t0 = time.perf_counter()
        results = list(pool.map(_highs_worker_run, tasks))
        wall_s = time.perf_counter() - t0

    opt_cnt = sum(1 for r in results if r["optimal"])
    med_gap = float(np.median([r["gap"] for r in results]))
    sum_solve = float(sum(r["solve_s"] for r in results))
    sum_build = float(sum(r["build_s"] + r["compile_s"] for r in results))
    per_q_lbs = [float(r["lb"]) for r in results]
    per_q_opts = [bool(r["optimal"]) for r in results]
    return {
        "n_queries": len(boxes),
        "n_workers": int(n_workers),
        "wall_s": float(wall_s),
        "e2e_s": float(wall_s),
        "solve_only_est_s": float(sum_solve / max(n_workers, 1)),
        "build_only_est_s": float(sum_build / max(n_workers, 1)),
        "ms_per_query": float(1000.0 * wall_s / max(len(boxes), 1)),
        "opt_count": int(opt_cnt),
        "opt_rate": float(opt_cnt / max(len(boxes), 1)),
        "median_gap": med_gap,
        "per_q_lb": per_q_lbs,
        "per_q_opt": per_q_opts,
    }


# =============================================================================
# 2. Veto-1a GPU Steelman: Single & Batched Block-Diagonal GPU-PDHG Sparse LP
# =============================================================================

def build_kantchelian_lp_matrices(cq: CompiledQuery) -> Dict:
    """Construct exact sparse matrices for canonical Misic/Kantchelian base LP."""
    y_offset = np.zeros(cq.T + 1, dtype=np.int32)
    for t in range(cq.T):
        y_offset[t + 1] = y_offset[t] + cq.tree_n_leaves[t]
    n_y = int(y_offset[cq.T])

    s_offset = np.zeros(cq.D + 1, dtype=np.int32)
    for j in range(cq.D):
        s_offset[j + 1] = s_offset[j] + max(0, int(cq.K[j]) - 1)
    n_s = int(s_offset[cq.D])
    n_vars = n_y + n_s

    c = np.zeros(n_vars, dtype=np.float64)
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        c[y_offset[t]:y_offset[t] + nt] = cq.leaf_weights[t, :nt]

    eq_rows: List[int] = []
    eq_cols: List[int] = []
    eq_vals: List[float] = []
    b_eq = np.ones(cq.T, dtype=np.float64)
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        off = int(y_offset[t])
        eq_rows.extend([t] * nt)
        eq_cols.extend(range(off, off + nt))
        eq_vals.extend([1.0] * nt)

    ub_rows: List[int] = []
    ub_cols: List[int] = []
    ub_vals: List[float] = []
    b_ub: List[float] = []
    r_idx = 0

    for j in range(cq.D):
        ns_j = int(cq.K[j]) - 1
        base = n_y + int(s_offset[j])
        for p in range(ns_j - 1):
            ub_rows.extend([r_idx, r_idx])
            ub_cols.extend([base + p, base + p + 1])
            ub_vals.extend([1.0, -1.0])
            b_ub.append(0.0)
            r_idx += 1

    for e in range(cq.n_edges):
        t = int(cq.edge_tree[e])
        j = int(cq.edge_feat[e])
        Kj = int(cq.K[j])
        nt = int(cq.tree_n_leaves[t])
        off_y = int(y_offset[t])
        base_s = n_y + int(s_offset[j])

        used_p_left = set()
        used_p_right = set()
        for l in range(nt):
            a, b = cq.leaf_intervals[t][l].get(j, (0, Kj - 1))
            if b < Kj - 1:
                used_p_left.add(b)
            if a > 0:
                used_p_right.add(a - 1)

        for p in sorted(used_p_left):
            lhs = [off_y + l for l in range(nt) if cq.leaf_intervals[t][l].get(j, (0, Kj - 1))[1] <= p]
            if lhs:
                ub_rows.extend([r_idx] * (len(lhs) + 1))
                ub_cols.extend(lhs + [base_s + p])
                ub_vals.extend([1.0] * len(lhs) + [-1.0])
                b_ub.append(0.0)
                r_idx += 1

        for p in sorted(used_p_right):
            lhs = [off_y + l for l in range(nt) if cq.leaf_intervals[t][l].get(j, (0, Kj - 1))[0] >= p + 1]
            if lhs:
                ub_rows.extend([r_idx] * (len(lhs) + 1))
                ub_cols.extend(lhs + [base_s + p])
                ub_vals.extend([1.0] * len(lhs) + [1.0])
                b_ub.append(1.0)
                r_idx += 1

    m_eq = cq.T
    m_ub = r_idx
    m_tot = m_eq + m_ub
    all_rows = np.asarray(eq_rows + [r + m_eq for r in ub_rows], dtype=np.int64)
    all_cols = np.asarray(eq_cols + ub_cols, dtype=np.int64)
    all_vals = np.asarray(eq_vals + ub_vals, dtype=np.float64)
    b_all = np.concatenate([b_eq, np.asarray(b_ub, dtype=np.float64)])

    return {
        "n_vars": n_vars, "m_eq": m_eq, "m_ub": m_ub, "m_tot": m_tot,
        "rows": all_rows, "cols": all_cols, "vals": all_vals, "b": b_all, "c": c,
    }


def _run_gpu_pdhg_on_mats(
    n: int, m_eq: int, m_tot: int,
    rows: np.ndarray, cols: np.ndarray, vals: np.ndarray,
    b_np: np.ndarray, c_np: np.ndarray,
    t_build: float,
    max_iters: int = 2000, tol: float = 1e-4, dtype: torch.dtype = torch.float64,
    check_every: int = 100, ruiz_iters: int = 8, time_limit: float = 10.0,
) -> Dict:
    dev = torch.device("cuda")
    rows_t = torch.as_tensor(rows, dtype=torch.int64, device=dev)
    cols_t = torch.as_tensor(cols, dtype=torch.int64, device=dev)
    vals_t = torch.as_tensor(vals, dtype=dtype, device=dev)
    b_orig = torch.as_tensor(b_np, dtype=dtype, device=dev)
    c_orig = torch.as_tensor(c_np, dtype=dtype, device=dev)

    # Exact FP64 originals for sound KKT / dual UB evaluation even when iterating in FP32
    vals_f64 = torch.as_tensor(vals, dtype=torch.float64, device=dev)
    b_f64 = torch.as_tensor(b_np, dtype=torch.float64, device=dev)
    c_f64 = torch.as_tensor(c_np, dtype=torch.float64, device=dev)

    # Ruiz l_inf equilibration on GPU
    d_row = torch.ones(m_tot, dtype=dtype, device=dev)
    d_col = torch.ones(n, dtype=dtype, device=dev)
    vals_s = vals_t.clone()
    for _ in range(ruiz_iters):
        abs_v = vals_s.abs()
        r_max = torch.zeros(m_tot, dtype=dtype, device=dev)
        r_max.scatter_reduce_(0, rows_t, abs_v, reduce="amax", include_self=False)
        r_max = torch.where(r_max > 1e-12, r_max, torch.ones_like(r_max))
        c_max = torch.zeros(n, dtype=dtype, device=dev)
        c_max.scatter_reduce_(0, cols_t, abs_v, reduce="amax", include_self=False)
        c_max = torch.where(c_max > 1e-12, c_max, torch.ones_like(c_max))
        r_sc = torch.rsqrt(r_max)
        c_sc = torch.rsqrt(c_max)
        d_row *= r_sc
        d_col *= c_sc
        vals_s = vals_s * r_sc[rows_t] * c_sc[cols_t]

    indices = torch.stack([rows_t, cols_t], dim=0)
    A_csr = torch.sparse_coo_tensor(indices, vals_s, size=(m_tot, n), dtype=dtype, device=dev).coalesce().to_sparse_csr()
    AT_csr = torch.sparse_coo_tensor(torch.stack([cols_t, rows_t], dim=0), vals_s, size=(n, m_tot), dtype=dtype, device=dev).coalesce().to_sparse_csr()
    AT_f64_csr = torch.sparse_coo_tensor(torch.stack([cols_t, rows_t], dim=0), vals_f64, size=(n, m_tot), dtype=torch.float64, device=dev).coalesce().to_sparse_csr()
    A_f64_csr = torch.sparse_coo_tensor(indices, vals_f64, size=(m_tot, n), dtype=torch.float64, device=dev).coalesce().to_sparse_csr()

    x_hi_s = 1.0 / d_col
    x_lo_s = torch.zeros_like(x_hi_s)
    c_s = c_orig * d_col
    b_s = b_orig * d_row

    v = torch.ones(n, dtype=dtype, device=dev)
    v = v / torch.linalg.norm(v)
    norm_est = 1.0
    for _ in range(15):
        u = torch.mv(A_csr, v)
        un = float(torch.linalg.norm(u).item())
        if un <= 1e-12:
            norm_est = 1.0
            break
        u = u / un
        v = torch.mv(AT_csr, u)
        vn = float(torch.linalg.norm(v).item())
        norm_est = vn
        if vn <= 1e-12:
            break
        v = v / vn

    omega = max(1e-2, min(1e2, float(torch.linalg.norm(c_s).item() / (torch.linalg.norm(b_s).item() + 1e-12))))
    eta = 0.95 / max(norm_est, 1e-6)
    tau_step = eta / omega
    sigma_step = eta * omega

    x = torch.zeros(n, dtype=dtype, device=dev)
    y = torch.zeros(m_tot, dtype=dtype, device=dev)
    x_avg = torch.zeros_like(x)
    y_avg = torch.zeros_like(y)
    avg_w = 0

    best_dual_ub = float("inf")
    final_primal_obj = float("-inf")
    final_primal_feas = float("inf")
    iters_done = 0
    stop_reason = "max_iters"

    torch.cuda.synchronize()
    t_solve0 = time.perf_counter()

    for it in range(1, max_iters + 1):
        iters_done = it
        grad_x = c_s - torch.mv(AT_csr, y)
        x_next = torch.clamp(x + tau_step * grad_x, min=x_lo_s, max=x_hi_s)
        x_bar = 2.0 * x_next - x
        res_y = torch.mv(A_csr, x_bar) - b_s
        y_next = y + sigma_step * res_y
        y_next[m_eq:].clamp_(min=0.0)
        x, y = x_next, y_next
        x_avg += x
        y_avg += y
        avg_w += 1

        if it % check_every == 0 or it == max_iters:
            x_u = ((x_avg / float(avg_w)) * d_col).to(torch.float64)
            y_u = ((y_avg / float(avg_w)) * d_row).to(torch.float64)
            y_u[m_eq:].clamp_(min=0.0)
            rc = c_f64 - torch.mv(AT_f64_csr, y_u)
            dual_ub = float((torch.dot(y_u, b_f64) + torch.clamp(rc, min=0.0).sum()).item())
            if dual_ub < best_dual_ub:
                best_dual_ub = dual_ub
            p_obj = float(torch.dot(c_f64, x_u).item())
            ax_b = torch.mv(A_f64_csr, x_u) - b_f64
            eq_err = float(ax_b[:m_eq].abs().max().item()) if m_eq > 0 else 0.0
            ub_err = float(torch.clamp(ax_b[m_eq:], min=0.0).max().item()) if m_tot > m_eq else 0.0
            p_feas = max(eq_err, ub_err)
            final_primal_obj = p_obj
            final_primal_feas = p_feas
            if p_feas <= tol and (dual_ub - p_obj) <= tol * (1.0 + abs(p_obj)):
                stop_reason = "converged"
                break
            if time_limit > 0.0 and (time.perf_counter() - t_solve0) >= time_limit:
                stop_reason = "time_limit"
                break
            if it % 500 == 0:
                x = x_avg / float(avg_w)
                y = y_avg / float(avg_w)
                x_avg.zero_()
                y_avg.zero_()
                avg_w = 0

    torch.cuda.synchronize()
    t_solve = time.perf_counter() - t_solve0
    peak_vram_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)

    return {
        "dtype": str(dtype),
        "converged": bool(final_primal_feas <= tol and (best_dual_ub - final_primal_obj) <= tol * (1.0 + abs(final_primal_obj))),
        "stop_reason": stop_reason,
        "dual_ub": float(best_dual_ub),
        "primal_obj": float(final_primal_obj),
        "primal_feas": float(final_primal_feas),
        "duality_gap": float(best_dual_ub - final_primal_obj),
        "iters": int(iters_done),
        "build_s": float(t_build),
        "solve_s": float(t_solve),
        "total_s": float(t_build + t_solve),
        "n_vars": int(n),
        "n_rows": int(m_tot),
        "n_nnz": int(len(vals)),
        "peak_vram_mib": float(peak_vram_mib),
    }


def solve_gpu_pdhg_kantchelian(
    cq: CompiledQuery,
    max_iters: int = 2000,
    tol: float = 1e-4,
    dtype: torch.dtype = torch.float64,
    time_limit: float = 10.0,
) -> Dict:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    mat = build_kantchelian_lp_matrices(cq)
    t_build = time.perf_counter() - t0
    return _run_gpu_pdhg_on_mats(
        mat["n_vars"], mat["m_eq"], mat["m_tot"],
        mat["rows"], mat["cols"], mat["vals"], mat["b"], mat["c"],
        t_build=t_build, max_iters=max_iters, tol=tol, dtype=dtype, time_limit=time_limit,
    )


def solve_gpu_pdhg_batched_block_diag(
    queries: Sequence[CompiledQuery],
    max_iters: int = 20000,
    tol: float = 1e-4,
    dtype: torch.dtype = torch.float64,
    time_limit: float = 10.0,
) -> Dict:
    """
    P0-5 / Gate-1 Rework A2 Anti-Strawman Veto-1a: Stacks Q queries into ONE giant
    block-diagonal sparse LP on GPU so GPU-PDHG saturates GPU SpMV bandwidth, supporting
    both FP64 and FP32 inner iterates (with exact FP64 KKT/dual_ub certification) up to
    max_iters=20000 or time_limit=10.0s, splitting build_s vs solve_s cleanly.
    """
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    mats = [build_kantchelian_lp_matrices(cq) for cq in queries]
    tot_n = sum(m["n_vars"] for m in mats)
    tot_eq = sum(m["m_eq"] for m in mats)
    tot_ub = sum(m["m_ub"] for m in mats)
    tot_m = tot_eq + tot_ub

    rows_all, cols_all, vals_all = [], [], []
    b_eq_all, b_ub_all, c_all = [], [], []
    col_off = 0
    eq_off = 0
    ub_off = tot_eq

    for m in mats:
        r = m["rows"]
        is_eq = r < m["m_eq"]
        r_mapped = np.where(is_eq, r + eq_off, (r - m["m_eq"]) + ub_off)
        rows_all.append(r_mapped)
        cols_all.append(m["cols"] + col_off)
        vals_all.append(m["vals"])
        b_eq_all.append(m["b"][:m["m_eq"]])
        b_ub_all.append(m["b"][m["m_eq"]:])
        c_all.append(m["c"])
        col_off += m["n_vars"]
        eq_off += m["m_eq"]
        ub_off += m["m_ub"]

    t_build = time.perf_counter() - t0
    res = _run_gpu_pdhg_on_mats(
        tot_n, tot_eq, tot_m,
        np.concatenate(rows_all), np.concatenate(cols_all), np.concatenate(vals_all),
        np.concatenate(b_eq_all + b_ub_all), np.concatenate(c_all),
        t_build=t_build, max_iters=max_iters, tol=tol, dtype=dtype, time_limit=time_limit,
    )
    Q = len(queries)
    res["Q"] = Q
    res["mean_dual_ub_per_q"] = float(res["dual_ub"] / max(Q, 1))
    res["mean_primal_obj_per_q"] = float(res["primal_obj"] / max(Q, 1))
    res["mean_duality_gap_per_q"] = float(res["duality_gap"] / max(Q, 1))
    res["ms_per_query_solve"] = float(1000.0 * res["solve_s"] / max(Q, 1))
    res["ms_per_query_total"] = float(1000.0 * res["total_s"] / max(Q, 1))
    return res
