"""
AR103-09 (BasePoly-GPU) — Tier-2 / Confirm Suite on Exclusive 48 GiB RTX 4090 (sm_89):
Closes Gate 1 B-column requirements on 4090 without touching any of the 7 frozen historical JSONs:
  - B3: Fair Pre-Warmed 32-Thread Compiled Numba CPU Parallel Inc-rHPDHG (lock-free CSR prange(N)
        transpose + prange(R) single-sort PAVA/Newton-PAVA, JIT warmup & cert eval 100% excluded,
        plus 1T vs 32T CPU scaling check) alongside single-core CPU Seq-RCDM to rel_gap <= 1e-6 or 60s.
  - B1 (4090 half): Pure-FP64 vs FP32-WarmStart -> Native-FP64 Exact Polish Certification on
        1:64 FP64 ALU RTX 4090 across 4 large real hypergraphs (incl. full 73.1M-nnz amazon-reviews).
  - B2: Full 7 Unclipped Real Hypergraphs (adding official Cornell ARB coauth-MAG-Geology-full)
        + Guardrail G1 across 5 Holdout Seeds [101, 202, 303, 404, 505], equal fused CUDA kernels.
  - B4: Extended 11-Point Symmetric Lambda-Grid [1e-4 .. 1024.0] Local Hypergraph Clustering
        with dual phi_aon & phi_sub sweeps, paired Wilcoxon p-values, and 10k bootstrap 95% CIs.

Writes raw JSON atomically to results/tier2_4090_confirm.json.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numba as nb
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.isdir(os.path.join(_REPO_ROOT, "experiments", "common")):
    sys.path.insert(0, os.path.join(_REPO_ROOT, "experiments", "common"))
try:
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from basepoly_gpu import (
    CUT_SQRT_SYM,
    CUT_UNIT,
    CSRHypergraph,
    _cut_delta_cpu,
    cpu_pava_desc_numba,
)
from basepoly_p2 import (
    _cpu_newton_pava_1d,
    certificate_p1_tv,
    certificate_p2_qdsfm,
    solve_dual_bb_spg,
    solve_dual_fista_unified,
    solve_fp32_warmstart_fp64_polish,
    solve_overrelaxed_admm,
    solve_pdhg_unified,
)
from run_part1 import _atomic_json_dump, load_congress_bills_full
from run_stage0b_gate1_rework import (
    _paired_stats,
    dual_conductance_sweep_numba,
    run_fair_cpu_rcdm_to_tol,
    warmup_cpu_numba_jit,
)
from run_stage0b_step1 import _summarize_rel, load_arb_dir, load_arb_simplices_full, load_xgi_csr
from run_stage0b_step2 import solve_clique_expansion_ppr_gpu


MAG_GEOLOGY_META = {
    "dataset": "coauth-MAG-Geology",
    "official_page": "https://www.cs.cornell.edu/~arb/data/coauth-MAG-Geology/",
    "download_url": "https://gitlab.com/complexgroupinteractions/xgi-data-coauth-mag-geology/-/raw/main/coauth-MAG-Geology.json?inline=false",
    "archive_sha256": "c55f6f3556d75db83f429bcd749ca60823eb076037eed498487446487dbc848b",
}


# ============================================================================
# B3: Lock-Free Multi-Threaded Compiled Numba CPU Parallel Inc-rHPDHG (32T)
# ============================================================================

@nb.njit(parallel=True, nogil=True, cache=True)
def cpu_par_kt_mul(
    node_ptr: np.ndarray,
    elem_idx_by_node: np.ndarray,
    y: np.ndarray,
    out: np.ndarray,
) -> None:
    """Lock-free, contiguous node-centric K^T y transpose across all CPU threads (zero atomics)."""
    N = len(node_ptr) - 1
    for i in nb.prange(N):
        s = node_ptr[i]
        e = node_ptr[i + 1]
        acc = 0.0
        for p in range(s, e):
            acc += y[elem_idx_by_node[p]]
        out[i] = acc


@nb.njit(parallel=True, nogil=True, cache=True)
def cpu_par_primal_step(
    x: np.ndarray,
    Wa: np.ndarray,
    kty: np.ndarray,
    tau_vec: np.ndarray,
    W_node: np.ndarray,
    x_next: np.ndarray,
    x_bar: np.ndarray,
) -> None:
    N = len(x)
    for i in nb.prange(N):
        xn = (x[i] + tau_vec[i] * (Wa[i] - kty[i])) / (1.0 + tau_vec[i] * W_node[i])
        x_next[i] = xn
        x_bar[i] = 2.0 * xn - x[i]


@nb.njit(parallel=True, nogil=True, cache=True)
def cpu_par_dual_proj_p2(
    ptr: np.ndarray,
    node_idx: np.ndarray,
    y: np.ndarray,
    x_bar: np.ndarray,
    sigma0: float,
    w_edge: np.ndarray,
    cut_type: int,
    y_next: np.ndarray,
    t_r: np.ndarray,
) -> None:
    """Lock-free parallel over R hyperedges: exact single-sort Newton-PAVA per hyperedge."""
    R = len(ptr) - 1
    inv_sig = 1.0 / sigma0
    for r in nb.prange(R):
        s = ptr[r]
        e = ptr[r + 1]
        k = e - s
        v = np.empty(k, dtype=np.float64)
        for j in range(k):
            v[j] = y[s + j] + sigma0 * x_bar[node_idx[s + j]]
        ny, nt = _cpu_newton_pava_1d(v, w_edge[r] * inv_sig, cut_type)
        t_r[r] = nt
        for j in range(k):
            y_next[s + j] = ny[j]


@nb.njit(parallel=True, nogil=True, cache=True)
def cpu_par_dual_proj_p1(
    ptr: np.ndarray,
    node_idx: np.ndarray,
    y: np.ndarray,
    x_bar: np.ndarray,
    sigma0: float,
    w_edge: np.ndarray,
    cut_type: int,
    y_next: np.ndarray,
) -> None:
    """Lock-free parallel over R hyperedges: exact single-sort PAVA per hyperedge."""
    R = len(ptr) - 1
    for r in nb.prange(R):
        s = ptr[r]
        e = ptr[r + 1]
        k = e - s
        wr = w_edge[r]
        v = np.empty(k, dtype=np.float64)
        for j in range(k):
            v[j] = y[s + j] + sigma0 * x_bar[node_idx[s + j]]
        order = np.argsort(-v)
        u_sort = v[order]
        w_arr = np.empty(k, dtype=np.float64)
        for j in range(k):
            w_arr[j] = u_sort[j] - _cut_delta_cpu(k, j + 1, cut_type, wr)
        x_pava = cpu_pava_desc_numba(w_arr)
        for j in range(k):
            y_next[s + order[j]] = u_sort[j] - x_pava[j]


@nb.njit(parallel=True, nogil=True, cache=True)
def cpu_par_halpern(
    v: np.ndarray,
    v_next: np.ndarray,
    v_anch: np.ndarray,
    c_v: float,
    c_vn: float,
    c_va: float,
) -> None:
    n = len(v)
    for i in nb.prange(n):
        v[i] = c_v * v[i] + c_vn * v_next[i] + c_va * v_anch[i]


@nb.njit(parallel=True, nogil=True, cache=True)
def cpu_par_fp_norm_sq(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    n = len(a)
    acc = 0.0
    for i in nb.prange(n):
        d = a[i] - b[i]
        acc += d * d * w[i]
    return acc


@nb.njit(parallel=True, nogil=True, cache=True)
def cpu_par_diff_sq_sum(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    acc = 0.0
    for i in nb.prange(n):
        d = a[i] - b[i]
        acc += d * d
    return acc


def warmup_parallel_cpu_numba(n_threads: int = 32) -> float:
    nb.set_num_threads(n_threads)
    t0 = time.perf_counter()
    ptr = np.array([0, 3, 6], dtype=np.int64)
    idx = np.array([0, 1, 2, 2, 3, 4], dtype=np.int32)
    node_ptr = np.array([0, 1, 2, 4, 5, 6, 6], dtype=np.int64)
    elem_by_node = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    w = np.ones(2, dtype=np.float64)
    W = np.ones(6, dtype=np.float64)
    x = np.ones(6, dtype=np.float64)
    xn = np.zeros(6, dtype=np.float64)
    xb = np.zeros(6, dtype=np.float64)
    kty = np.zeros(6, dtype=np.float64)
    y = np.zeros(6, dtype=np.float64)
    yn = np.zeros(6, dtype=np.float64)
    t_r = np.zeros(2, dtype=np.float64)
    cpu_par_kt_mul(node_ptr, elem_by_node, y, kty)
    cpu_par_primal_step(x, x, kty, W, W, xn, xb)
    cpu_par_dual_proj_p2(ptr, idx, y, xb, 1.0, w, CUT_SQRT_SYM, yn, t_r)
    cpu_par_dual_proj_p1(ptr, idx, y, xb, 1.0, w, CUT_SQRT_SYM, yn)
    cpu_par_halpern(x, xn, x, -0.4, 0.9, 0.5)
    _ = cpu_par_fp_norm_sq(x, xn, W)
    _ = cpu_par_diff_sq_sum(y, yn)
    return time.perf_counter() - t0


def run_fair_parallel_cpu_inc_pdhg(
    hg: CSRHypergraph,
    p: int,
    a_np: np.ndarray,
    W_np: np.ndarray,
    a_g: torch.Tensor,
    W_g: torch.Tensor,
    w_edge_g: torch.Tensor,
    n_threads: int = 32,
    tol_rel: float = 1e-6,
    time_limit_s: float = 60.0,
    check_every: int = 25,
    max_iters: int = 3000,
) -> Dict:
    """Fair multi-core compiled Numba CPU implementation of the EXACT SAME Inc_rHPDHG_a0.0
    algorithm (contiguous CSR arrays, lock-free prange(N) K^T y and prange(R) PAVA/Newton-PAVA).
    Certificate evaluation is performed on GPU and strictly EXCLUDED from cpu_solve_s!
    """
    nb.set_num_threads(n_threads)
    N, R, nnz = hg.N, hg.R, hg.nnz
    ptr_np = np.ascontiguousarray(hg.ptr_np, dtype=np.int64)
    idx_np = np.ascontiguousarray(hg.node_idx_np, dtype=np.int32)
    node_ptr_np = np.ascontiguousarray(hg.node_ptr.cpu().numpy(), dtype=np.int64)
    elem_by_node_np = np.ascontiguousarray(hg.elem_idx_by_node.cpu().numpy(), dtype=np.int32)
    w_edge_np = np.ascontiguousarray(hg.weights_np, dtype=np.float64)
    d_x = np.maximum(hg.deg_np.astype(np.float64), 1e-12)
    Wa = W_np * a_np

    d_med = float(np.median(d_x))
    W_med = float(np.median(W_np))
    w_med = float(np.median(w_edge_np))
    if p == 2:
        sigma0 = max(1e-4, min(1e4, math.sqrt(W_med * w_med / max(1.0, d_med))))
    else:
        sigma0 = 1.0 / max(1.0, math.sqrt(d_med))
    eta = 0.99
    tau_vec = eta / (sigma0 * d_x)
    inv_tau = 1.0 / tau_vec

    x = a_np.copy() if p == 2 else np.zeros(N, dtype=np.float64)
    y = np.zeros(nnz, dtype=np.float64)
    t_r = np.zeros(R, dtype=np.float64)
    x_anch = x.copy()
    y_anch = y.copy()
    x_next = np.empty(N, dtype=np.float64)
    x_bar = np.empty(N, dtype=np.float64)
    y_next = np.empty(nnz, dtype=np.float64)
    kty = np.empty(N, dtype=np.float64)

    inner_t = 0
    r_anchor = float("inf")
    r_prev = float("inf")
    cpu_solve_s = 0.0
    best_rel_gap = float("inf")
    converged = False
    iters_done = 0
    reflection_rho = 1.8

    for it in range(1, max_iters + 1):
        iters_done = it
        t0 = time.perf_counter()

        cpu_par_kt_mul(node_ptr_np, elem_by_node_np, y, kty)
        cpu_par_primal_step(x, Wa, kty, tau_vec, W_np, x_next, x_bar)
        if p == 2:
            cpu_par_dual_proj_p2(ptr_np, idx_np, y, x_bar, sigma0, w_edge_np, hg.cut_type, y_next, t_r)
        else:
            cpu_par_dual_proj_p1(ptr_np, idx_np, y, x_bar, sigma0, w_edge_np, hg.cut_type, y_next)

        is_check = (it % check_every == 0 or it == max_iters)
        fp_res = 0.0
        if is_check:
            fp_x = cpu_par_fp_norm_sq(x_next, x, inv_tau)
            fp_y = cpu_par_diff_sq_sum(y_next, y) / sigma0
            fp_res = math.sqrt(max(fp_x + fp_y, 0.0))

        inner_t += 1
        wt_anch = 1.0 / (inner_t + 1.0)
        wt_ref = 1.0 - wt_anch
        c_v = wt_ref * (1.0 - reflection_rho)
        c_vn = wt_ref * reflection_rho
        cpu_par_halpern(x, x_next, x_anch, c_v, c_vn, wt_anch)
        cpu_par_halpern(y, y_next, y_anch, c_v, c_vn, wt_anch)

        if is_check:
            if r_anchor == float("inf"):
                r_anchor = fp_res
            need_restart = (
                (fp_res <= 0.2 * r_anchor)
                or (fp_res <= 0.8 * r_anchor and fp_res > r_prev)
                or (inner_t >= max(50, int(0.36 * it)))
            )
            r_prev = fp_res
            if need_restart and inner_t >= check_every:
                nx = math.sqrt(max(cpu_par_fp_norm_sq(x_next, x_anch, d_x), 0.0))
                ny = math.sqrt(max(cpu_par_diff_sq_sum(y_next, y_anch), 0.0))
                if nx > 1e-14 and ny > 1e-14:
                    sig_star = ny / nx
                    sigma0 = min(max(math.exp(0.5 * math.log(sigma0) + 0.5 * math.log(sig_star)), 1e-5), 1e5)
                    tau_vec = eta / (sigma0 * d_x)
                    inv_tau = 1.0 / tau_vec
                np.copyto(x_anch, x_next)
                np.copyto(y_anch, y_next)
                np.copyto(x, x_next)
                np.copyto(y, y_next)
                inner_t = 0
                r_anchor = float("inf")
                r_prev = float("inf")

        cpu_solve_s += (time.perf_counter() - t0)

        if is_check:
            # Exact FP64 certificate evaluated outside CPU solver timer!
            x_g = torch.from_numpy(x_next).cuda()
            y_g = torch.from_numpy(y_next).cuda()
            if p == 2:
                t_g = torch.from_numpy(t_r).cuda()
                cert = certificate_p2_qdsfm(hg, x_g, y_g, t_g, a_g, W_g, w_edge_g)
            else:
                cert = certificate_p1_tv(hg, x_g, y_g, -a_g)
            rel_g = float(cert["rel_gap"])
            if rel_g < best_rel_gap:
                best_rel_gap = rel_g
            if rel_g <= tol_rel:
                converged = True
                break
            if cpu_solve_s >= time_limit_s:
                break

    return {
        "n_threads": n_threads,
        "converged": converged,
        "iters": iters_done,
        "cpu_solve_s": cpu_solve_s,
        "ms_per_iter": 1000.0 * cpu_solve_s / max(1, iters_done),
        "best_rel_gap": best_rel_gap,
        "t_1e-6": cpu_solve_s if converged else None,
    }


def run_section_b3_multicore_cpu(data_dir: str) -> Dict:
    print("\n=== [Section B3] Fair Pre-Warmed 32-Thread Numba Parallel Inc-rHPDHG vs 1T Seq-RCDM & GPU ===", flush=True)
    jit_par_s = warmup_parallel_cpu_numba(32)
    jit_seq_s = warmup_cpu_numba_jit()
    print(f"  [Numba Pre-Warmup Complete] par32={jit_par_s:.2f}s, seq={jit_seq_s:.2f}s (both 100% excluded)", flush=True)

    out = {
        "cpu_model": "Intel Xeon Platinum 8470Q (208 logical threads)",
        "par_threads": 32,
        "jit_par_warmup_s": jit_par_s,
        "jit_seq_warmup_s": jit_seq_s,
        "scaling_1t_vs_32t_check": {},
        "datasets": {},
    }

    datasets = [
        ("walmart-trips", lambda: load_arb_dir(data_dir, "walmart-trips")[:3]),
        ("trivago-clicks", lambda: load_arb_dir(data_dir, "trivago-clicks")[:3]),
        ("tags-ask-ubuntu", lambda: load_xgi_csr(os.path.join(data_dir, "tags-ask-ubuntu.json"))),
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full"))),
        ("coauth-DBLP-full", lambda: load_arb_simplices_full(os.path.join(data_dir, "arb/coauth-DBLP-full"), "coauth-DBLP-full")),
        ("coauth-MAG-Geology", lambda: load_xgi_csr(os.path.join(data_dir, "coauth-MAG-Geology.json"))),
    ]

    for dname, loader in datasets:
        N, ptr, idx = loader()
        hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        rng = np.random.default_rng(101)
        a_np = rng.standard_normal(hg.N) * 2.0
        W_np = np.ones(hg.N, dtype=np.float64)
        a_g = torch.from_numpy(a_np).cuda()
        W_g = torch.from_numpy(W_np).cuda()
        w_edge_g = torch.ones(hg.R, dtype=torch.float64, device="cuda")

        # On congress-bills-full (medium-heavy), verify genuine 1T -> 32T multi-core scaling!
        if dname == "congress-bills-full":
            r_1t = run_fair_parallel_cpu_inc_pdhg(hg, 2, a_np, W_np, a_g, W_g, w_edge_g, n_threads=1, time_limit_s=15.0, max_iters=100)
            r_32t = run_fair_parallel_cpu_inc_pdhg(hg, 2, a_np, W_np, a_g, W_g, w_edge_g, n_threads=32, time_limit_s=15.0, max_iters=100)
            sc = r_1t["ms_per_iter"] / max(1e-9, r_32t["ms_per_iter"])
            out["scaling_1t_vs_32t_check"] = {
                "dataset": dname,
                "ms_per_iter_1t": r_1t["ms_per_iter"],
                "ms_per_iter_32t": r_32t["ms_per_iter"],
                "multicore_scaling_x": sc,
            }
            print(f"  [B3 1T->32T Scaling Proof on {dname}] 1T={r_1t['ms_per_iter']:.2f}ms/it -> 32T={r_32t['ms_per_iter']:.2f}ms/it ({sc:.2f}x true multicore scaling!)", flush=True)

        d_out = {"N": hg.N, "R": hg.R, "nnz": hg.nnz, "problems": {}}
        for pname, p_exp in [("TrueQDSFM_p2_Unweighted", 2), ("Proximal_DSFM_p1_TV", 1)]:
            # 1) 32-thread Parallel CPU Inc-rHPDHG
            c_par = run_fair_parallel_cpu_inc_pdhg(hg, p_exp, a_np, W_np, a_g, W_g, w_edge_g, n_threads=32, tol_rel=1e-6, time_limit_s=60.0)
            # 2) Single-core CPU Seq-RCDM (run on MAG-Geology too; skip redundant 60s on DBLP p1/p2 already in gate1_rework except MAG!)
            if dname in ("walmart-trips", "trivago-clicks", "tags-ask-ubuntu", "congress-bills-full", "coauth-MAG-Geology"):
                c_seq = run_fair_cpu_rcdm_to_tol(hg, p_exp, a_np, W_np, a_g, W_g, w_edge_g, tol_rel=1e-6, time_limit_s=60.0, chunk_sweeps=1 if hg.nnz > 5_000_000 else 2)
            else:
                c_seq = None
            # 3) Exclusive 4090 GPU Inc0 & FusedADMM
            g_inc = _summarize_rel(solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge_g, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=3000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=20.0))
            g_admm = _summarize_rel(solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_edge_g, omega=1.5, max_iters=3000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=20.0))
            best_gpu = min(
                g_inc["t_1e-6"] if g_inc["t_1e-6"] is not None else float("inf"),
                g_admm["t_1e-6"] if g_admm["t_1e-6"] is not None else float("inf"),
            )
            sp_vs_par32_inc = (c_par["cpu_solve_s"] / g_inc["t_1e-6"]) if g_inc["t_1e-6"] else None
            sp_vs_par32_best = (c_par["cpu_solve_s"] / best_gpu) if math.isfinite(best_gpu) else None
            sp_vs_seq_best = (c_seq["cpu_solve_s"] / best_gpu) if (c_seq is not None and math.isfinite(best_gpu)) else None

            d_out["problems"][pname] = {
                "cpu_par32_inc_pdhg": c_par,
                "cpu_seq_rcdm_1t": c_seq,
                "gpu_inc_rhpdhg_a0": g_inc,
                "gpu_admm_1.5_fused": g_admm,
                "speedup_gpu_inc_vs_cpu_par32": sp_vs_par32_inc,
                "speedup_gpu_best_vs_cpu_par32": sp_vs_par32_best,
                "speedup_gpu_best_vs_cpu_seq1t": sp_vs_seq_best,
            }
            seq_str = f"{c_seq['cpu_solve_s']:5.2f}s" if c_seq else "  skip"
            sp32_str = f"{sp_vs_par32_best:.1f}x" if sp_vs_par32_best else "N/A"
            sp1_str = f"{sp_vs_seq_best:.1f}x" if sp_vs_seq_best else "N/A"
            print(
                f"  [B3 {dname:23s} | {pname:23s}] CPU-32T={c_par['cpu_solve_s']:5.2f}s({c_par['iters']:4d}it,conv={c_par['converged']}) "
                f"| CPU-1T={seq_str} | GPU Best={best_gpu:.3f}s => vs32T={sp32_str} | vs1T={sp1_str}",
                flush=True,
            )
        out["datasets"][dname] = d_out
        del hg, a_g, W_g, w_edge_g
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ============================================================================
# B1 (4090 Half): Pure FP64 vs FP32-WarmStart -> Native FP64 Exact Polish
# ============================================================================

def run_section_b1_4090_fp32_warmstart(data_dir: str) -> Dict:
    print("\n=== [Section B1-4090] Pure FP64 vs FP32-WarmStart -> Native FP64 Exact Polish (RTX 4090 1:64 ALU) ===", flush=True)
    out = {"gpu": torch.cuda.get_device_name(0), "fp64_to_fp32_ratio": "1:64", "datasets": {}}

    big_graphs = [
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full")), 25.0),
        ("coauth-DBLP-full", lambda: load_arb_simplices_full(os.path.join(data_dir, "arb/coauth-DBLP-full"), "coauth-DBLP-full"), 25.0),
        ("coauth-MAG-Geology", lambda: load_xgi_csr(os.path.join(data_dir, "coauth-MAG-Geology.json")), 30.0),
        ("amazon-reviews-full", lambda: load_arb_dir(data_dir, "amazon-reviews")[:3], 90.0),
    ]

    for dname, loader, tlim in big_graphs:
        N, ptr, idx = loader()
        hg64 = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        hg32 = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float32, t3_max=512)
        deg = hg64.deg_np.astype(np.float64)

        rng = np.random.default_rng(101)
        a_u = torch.from_numpy(rng.standard_normal(hg64.N) * 2.0).cuda()
        n_s = min(50, max(5, hg64.N // 20000))
        sn = rng.choice(np.where(deg > 0)[0], size=n_s, replace=False)
        a_p_np = np.zeros(hg64.N, dtype=np.float64); a_p_np[sn] = 100.0 / n_s
        a_p = torch.from_numpy(a_p_np).cuda()

        W_u = torch.ones(hg64.N, dtype=torch.float64, device="cuda")
        W_d = torch.from_numpy(np.maximum(1.0, deg)).cuda()
        w_e = torch.ones(hg64.R, dtype=torch.float64, device="cuda")

        # Also time pure kernel FP64 vs FP32 Newton-PAVA & PAVA on 4090!
        v64 = torch.randn(hg64.nnz, dtype=torch.float64, device="cuda")
        v32 = v64.to(torch.float32)
        y64 = torch.empty_like(v64); y32 = torch.empty_like(v32)
        t64 = torch.empty(hg64.R, dtype=torch.float64, device="cuda")
        t32 = torch.empty(hg64.R, dtype=torch.float32, device="cuda")
        al64 = torch.ones(hg64.R, dtype=torch.float64, device="cuda")
        al32 = torch.ones(hg64.R, dtype=torch.float32, device="cuda")
        from basepoly_p2 import newton_pava_prox_gpu
        for _ in range(3):
            hg64.project(v64, y_out=y64); hg32.project(v32, y_out=y32)
            newton_pava_prox_gpu(hg64, v64, al64, y_out=y64, t_out=t64)
            newton_pava_prox_gpu(hg32, v32, al32, y_out=y32, t_out=t32)
        torch.cuda.synchronize()

        def _time_ms(fn, reps=10):
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            torch.cuda.synchronize()
            return 1000.0 * (time.perf_counter() - t0) / reps

        reps = 5 if hg64.nnz > 20_000_000 else 15
        k_p1_64 = _time_ms(lambda: hg64.project(v64, y_out=y64), reps)
        k_p1_32 = _time_ms(lambda: hg32.project(v32, y_out=y32), reps)
        k_p2_64 = _time_ms(lambda: newton_pava_prox_gpu(hg64, v64, al64, y_out=y64, t_out=t64), reps)
        k_p2_32 = _time_ms(lambda: newton_pava_prox_gpu(hg32, v32, al32, y_out=y32, t_out=t32), reps)
        del v64, v32, y64, y32, t64, t32, al64, al32
        torch.cuda.empty_cache()

        d_res = {
            "N": hg64.N, "R": hg64.R, "nnz": hg64.nnz, "k_max": int(hg64.sizes_np.max()),
            "kernel_ms": {
                "p1_f64_ms": k_p1_64, "p1_f32_ms": k_p1_32, "p1_f32_speedup": k_p1_64 / k_p1_32,
                "p2_newton_f64_ms": k_p2_64, "p2_newton_f32_ms": k_p2_32, "p2_newton_f32_speedup": k_p2_64 / k_p2_32,
            },
            "workloads": {},
        }
        print(
            f"  [B1-4090 Kernel {dname:23s}] p1: f64={k_p1_64:.2f}ms vs f32={k_p1_32:.2f}ms ({k_p1_64/k_p1_32:.2f}x) | "
            f"p2-Newton: f64={k_p2_64:.2f}ms vs f32={k_p2_32:.2f}ms ({k_p2_64/k_p2_32:.2f}x)",
            flush=True,
        )

        for pname, p_exp, a_g, W_g, sol_name in [
            ("TrueQDSFM_p2_Unweighted", 2, a_u, W_u, "inc_rhpdhg"),
            ("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_p, W_d, "inc_rhpdhg"),
            ("Proximal_DSFM_p1_TV", 1, a_u, W_u, "admm"),
        ]:
            if sol_name == "inc_rhpdhg":
                r64 = solve_pdhg_unified(hg64, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)
            else:
                r64 = solve_overrelaxed_admm(hg64, p_exp, a_g, W_g, w_e, omega=1.5, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)
            r_ws = solve_fp32_warmstart_fp64_polish(
                hg32, hg64, p_exp, a_g, W_g, w_e, solver=sol_name,
                ws_rel_res_tol=5e-3 if p_exp == 2 else 1e-2,
                ws_max_iters=600, polish_max_iters=2000,
                tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim,
            )
            sp = r64["time_s"] / max(1e-9, r_ws["total_time_s"])
            d_res["workloads"][pname] = {
                "solver": sol_name,
                "pure_f64": {
                    "converged": r64["converged"], "time_s": r64["time_s"], "iters": r64["iters"],
                    "best_rel_gap": r64["best_rel_gap"],
                },
                "fp32_ws_fp64_polish": {
                    "converged": r_ws["converged"], "total_time_s": r_ws["total_time_s"],
                    "ws_time_s": r_ws["ws_time_s"], "ws_iters": r_ws["ws_iters"],
                    "polish_time_s": r_ws["polish_time_s"], "polish_iters": r_ws["polish_iters"],
                    "best_rel_gap": r_ws["best_rel_gap"],
                },
                "warmstart_speedup_x": sp,
            }
            print(
                f"    [{pname:33s} | {sol_name:10s}] PureFP64={r64['time_s']:6.2f}s({r64['iters']:4d}it,gap={r64['best_rel_gap']:.2e}) "
                f"vs WS32->FP64={r_ws['total_time_s']:6.2f}s(ws={r_ws['ws_time_s']:.2f}s/{r_ws['ws_iters']}it + pol={r_ws['polish_time_s']:.2f}s/{r_ws['polish_iters']}it, gap={r_ws['best_rel_gap']:.2e}) => {sp:.2f}x",
                flush=True,
            )
            del r64, r_ws
            torch.cuda.empty_cache()

        out["datasets"][dname] = d_res
        del hg64, hg32, a_u, a_p, W_u, W_d, w_e
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ============================================================================
# B2: Full 7 Unclipped Real Hypergraphs + G1 x 5 Holdout Seeds [101..505]
# ============================================================================

def run_section_b2_7graphs_5seeds(data_dir: str) -> Dict:
    print("\n=== [Section B2] 7 Unclipped Real Hypergraphs + Guardrail G1 x 5 Holdout Seeds [101,202,303,404,505] ===", flush=True)
    seeds = [101, 202, 303, 404, 505]
    out = {"seeds": seeds, "new_7th_dataset_meta": MAG_GEOLOGY_META, "datasets": {}}

    def _load_g1():
        rng_g1 = np.random.default_rng(777)
        N_g1, R_g1 = 20_000, 40_000
        sz = rng_g1.integers(4, 13, size=R_g1, dtype=np.int64)
        ptr = np.zeros(R_g1 + 1, dtype=np.int64); np.cumsum(sz, out=ptr[1:])
        idx = rng_g1.integers(0, N_g1, size=int(ptr[-1]), dtype=np.int32)
        return N_g1, ptr, idx

    # 6 full-arm datasets + G1 (all 7 fused-kernel GPU arms x 5 seeds)
    specs = [
        ("walmart-trips", lambda: load_arb_dir(data_dir, "walmart-trips")[:3], 8.0, True),
        ("trivago-clicks", lambda: load_arb_dir(data_dir, "trivago-clicks")[:3], 8.0, True),
        ("tags-ask-ubuntu", lambda: load_xgi_csr(os.path.join(data_dir, "tags-ask-ubuntu.json")), 8.0, True),
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full")), 12.0, True),
        ("coauth-DBLP-full", lambda: load_arb_simplices_full(os.path.join(data_dir, "arb/coauth-DBLP-full"), "coauth-DBLP-full"), 15.0, True),
        ("coauth-MAG-Geology", lambda: load_xgi_csr(os.path.join(data_dir, "coauth-MAG-Geology.json")), 18.0, True),
        ("Guardrail_G1_NearRegular", _load_g1, 8.0, True),
        ("amazon-reviews-full", lambda: load_arb_dir(data_dir, "amazon-reviews")[:3], 90.0, False),
    ]

    for dname, loader, tlim, all_7_arms in specs:
        N, ptr, idx = loader()
        hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        deg = hg.deg_np.astype(np.float64)
        nz_deg = deg[deg > 0]
        stats = {
            "N": hg.N, "R": hg.R, "nnz": hg.nnz,
            "k_max": int(hg.sizes_np.max()), "k_med": float(np.median(hg.sizes_np)),
            "d_max": int(hg.d_max), "d_mean": float(np.mean(nz_deg)),
            "d_max_over_d_mean": float(hg.d_max / max(1e-12, float(np.mean(nz_deg)))),
        }
        print(f"  >> [B2 {dname}] N={stats['N']:,} R={stats['R']:,} nnz={stats['nnz']:,} k_max={stats['k_max']} skew={stats['d_max_over_d_mean']:.1f}", flush=True)

        W_u = torch.ones(hg.N, dtype=torch.float64, device="cuda")
        W_d = torch.from_numpy(np.maximum(1.0, deg)).cuda()
        w_e = torch.ones(hg.R, dtype=torch.float64, device="cuda")

        probs = ["TrueQDSFM_p2_Unweighted", "TrueQDSFM_p2_DegWeighted_PageRank", "Proximal_DSFM_p1_TV"]
        per_prob: Dict[str, Dict[str, List[Dict]]] = {pr: {} for pr in probs}

        for seed in seeds:
            rng_s = np.random.default_rng(seed)
            a_u = torch.from_numpy(rng_s.standard_normal(hg.N) * 2.0).cuda()
            n_s = min(50, max(5, hg.N // 20000))
            sn = rng_s.choice(np.where(deg > 0)[0], size=n_s, replace=False)
            a_p_np = np.zeros(hg.N, dtype=np.float64); a_p_np[sn] = 100.0 / n_s
            a_p = torch.from_numpy(a_p_np).cuda()

            for pname, p_exp, a_g, W_g in [
                ("TrueQDSFM_p2_Unweighted", 2, a_u, W_u),
                ("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_p, W_d),
                ("Proximal_DSFM_p1_TV", 1, a_u, W_u),
            ]:
                if all_7_arms:
                    arm_fns = [
                        ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)),
                        ("OverRelaxed_ADMM_1.5_Fused", lambda: solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_e, omega=1.5, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)),
                        ("PC11_PlainPDHG_sig1", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, sigma0_init=1.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)),
                        ("PC11_PlainPDHG_sig10", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, sigma0_init=10.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)),
                        ("Veto1A_Unprecond_rHPDHG", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="unprecond", use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)),
                        ("Dual_BT_FISTA_OC", lambda: solve_dual_fista_unified(hg, p_exp, a_g, W_g, w_e, backtrack=True, restart=True, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)),
                        ("Dual_BB_SPG_GLL", lambda: solve_dual_bb_spg(hg, p_exp, a_g, W_g, w_e, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)),
                    ]
                else:
                    # amazon-reviews-full 5-seed core contenders (all 8 arms already verified on seed 101 in gate1_rework!)
                    if pname == "TrueQDSFM_p2_Unweighted":
                        arm_fns = [
                            ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                            ("OverRelaxed_ADMM_1.5_Fused", lambda: solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_e, omega=1.5, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                            ("PC11_PlainPDHG_sig10", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, sigma0_init=10.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                        ]
                    elif pname == "TrueQDSFM_p2_DegWeighted_PageRank":
                        arm_fns = [
                            ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                            ("OverRelaxed_ADMM_1.5_Fused", lambda: solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_e, omega=1.5, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                            ("Dual_BT_FISTA_OC", lambda: solve_dual_fista_unified(hg, p_exp, a_g, W_g, w_e, backtrack=True, restart=True, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                        ]
                    else:
                        arm_fns = [
                            ("OverRelaxed_ADMM_1.5_Fused", lambda: solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_e, omega=1.5, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                            ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                            ("PC11_PlainPDHG_sig1", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, sigma0_init=1.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
                        ]

                for aname, fn in arm_fns:
                    r = fn()
                    s = _summarize_rel(r)
                    s["seed"] = seed
                    s["ms_per_iter"] = 1000.0 * s["time_s"] / max(1, s["iters"])
                    per_prob[pname].setdefault(aname, []).append(s)
                    del r
                    torch.cuda.empty_cache()

        agg = {}
        for pname, adict in per_prob.items():
            agg[pname] = {}
            for aname, slist in adict.items():
                t6s = [x["t_1e-6"] for x in slist if x["t_1e-6"] is not None]
                agg[pname][aname] = {
                    "conv": f"{len(t6s)}/5",
                    "n_conv": len(t6s),
                    "t_1e6_mean": float(np.mean(t6s)) if len(t6s) == 5 else None,
                    "t_1e6_std": float(np.std(t6s)) if len(t6s) == 5 else None,
                    "wall_mean": float(np.mean([x["time_s"] for x in slist])),
                    "wall_std": float(np.std([x["time_s"] for x in slist])),
                    "ms_per_iter_mean": float(np.mean([x["ms_per_iter"] for x in slist])),
                    "rel_gap_mean": float(np.mean([x["best_rel_gap"] for x in slist])),
                    "per_seed": slist,
                }
            # Clean one-line summary for main arms
            i0 = agg[pname].get("Inc_rHPDHG_a0.0")
            ad = agg[pname].get("OverRelaxed_ADMM_1.5_Fused")
            if i0 and ad:
                print(
                    f"    [B2 5-seed {dname:24s} | {pname:33s}] "
                    f"Inc0={i0['wall_mean']:.3f}±{i0['wall_std']:.3f}s({i0['conv']},gap={i0['rel_gap_mean']:.2e}) | "
                    f"FusedADMM={ad['wall_mean']:.3f}±{ad['wall_std']:.3f}s({ad['conv']},gap={ad['rel_gap_mean']:.2e})",
                    flush=True,
                )

        out["datasets"][dname] = {"stats": stats, "aggregate_5seed": agg}
        del hg, W_u, W_d, w_e
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ============================================================================
# B4: Extended 11-Point Symmetric Lambda-Grid Local Clustering (No Boundary Hit)
# ============================================================================

def run_section_b4_extended_lambda_clustering(data_dir: str) -> Dict:
    print("\n=== [Section B4] Extended 11-Point Symmetric Lambda-Grid Local Clustering [1e-4 .. 1024.0] ===", flush=True)
    lam_grid = [1e-4, 1e-3, 1e-2, 0.05, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0]
    seeds = [101, 202, 303]
    out = {"lam_grid": lam_grid, "seeds": seeds, "datasets": {}}

    for dname, loader_type in [
        ("trivago-clicks", "arb_labeled"),
        ("walmart-trips", "arb_labeled"),
        ("coauth-DBLP-full", "arb_unlabeled"),
    ]:
        if loader_type == "arb_labeled":
            N, ptr, idx, labels = load_arb_dir(data_dir, dname)
        else:
            N, ptr, idx = load_arb_simplices_full(os.path.join(data_dir, f"arb/{dname}"), dname)
            labels = None

        hg_sqrt = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        deg_np = hg_sqrt.deg_np.astype(np.float64)
        W_deg = torch.from_numpy(np.maximum(1.0, deg_np)).cuda()
        w_edge = torch.ones(hg_sqrt.R, dtype=torch.float64, device="cuda")
        node_ptr_np = hg_sqrt.node_ptr.cpu().numpy()
        elem_by_node_np = hg_sqrt.elem_idx_by_node.cpu().numpy()

        queries = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            if labels is not None:
                valid_cls = []
                for c in np.unique(labels):
                    if c < 0:
                        continue
                    members = np.where((labels == c) & (deg_np > 0))[0]
                    if 50 <= len(members) <= int(0.30 * N):
                        valid_cls.append((int(c), members))
                rng.shuffle(valid_cls)
                for cid, members in valid_cls[:12]:
                    s_nodes = rng.choice(members, size=min(5, len(members)), replace=False)
                    queries.append((seed, cid, set(members.tolist()), s_nodes))
            else:
                cands = np.where((deg_np >= 5) & (deg_np <= 50))[0]
                chosen = rng.choice(cands, size=6, replace=False)
                for qid, sn in enumerate(chosen):
                    queries.append((seed, qid, None, np.array([sn], dtype=np.int64)))

        n_q = len(queries)
        max_sw = min(20_000, N - 1) if N > 500_000 else min(50_000, N - 1)
        methods = ["BasePoly_p2_sqrt_sym", "CliqueExpansion_CG"]
        grid_raw: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            m: {str(lam): {"phi_aon": [], "phi_sub": [], "f1_at_aon": [], "f1_at_sub": [], "gap": []} for lam in lam_grid}
            for m in methods
        }

        for seed, cid, member_set, s_nodes in queries:
            a_np = np.zeros(N, dtype=np.float64)
            a_np[s_nodes] = 100.0 / len(s_nodes)
            a_g = torch.from_numpy(a_np).cuda()

            for lam in lam_grid:
                ls = str(lam)
                r_sq = solve_pdhg_unified(
                    hg_sqrt, 2, a_g, W_deg, w_edge * lam,
                    precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True,
                    max_iters=450, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=6.0,
                )
                ord_sq = np.argsort(-r_sq["x"].cpu().numpy()).astype(np.int32)
                ba, sa, ma, bs, as_, ms = dual_conductance_sweep_numba(
                    ord_sq, deg_np, node_ptr_np, elem_by_node_np,
                    hg_sqrt.edge_of_elem_np, hg_sqrt.sizes_np, CUT_SQRT_SYM, 0.5, max_sw,
                )
                d = grid_raw["BasePoly_p2_sqrt_sym"][ls]
                d["phi_aon"].append(float(ba)); d["phi_sub"].append(float(bs)); d["gap"].append(float(r_sq["best_rel_gap"]))
                if member_set is not None:
                    ia = sum(1 for u in ord_sq[:ma] if int(u) in member_set)
                    is_ = sum(1 for u in ord_sq[:ms] if int(u) in member_set)
                    d["f1_at_aon"].append(2.0 * ia / (ma + len(member_set)))
                    d["f1_at_sub"].append(2.0 * is_ / (ms + len(member_set)))

                x_ce_g, _, _ = solve_clique_expansion_ppr_gpu(hg_sqrt, a_g, W_deg, lam=lam)
                ord_ce = np.argsort(-x_ce_g.cpu().numpy()).astype(np.int32)
                ba, sa, ma, bs, as_, ms = dual_conductance_sweep_numba(
                    ord_ce, deg_np, node_ptr_np, elem_by_node_np,
                    hg_sqrt.edge_of_elem_np, hg_sqrt.sizes_np, CUT_SQRT_SYM, 0.5, max_sw,
                )
                d = grid_raw["CliqueExpansion_CG"][ls]
                d["phi_aon"].append(float(ba)); d["phi_sub"].append(float(bs)); d["gap"].append(0.0)
                if member_set is not None:
                    ia = sum(1 for u in ord_ce[:ma] if int(u) in member_set)
                    is_ = sum(1 for u in ord_ce[:ms] if int(u) in member_set)
                    d["f1_at_aon"].append(2.0 * ia / (ma + len(member_set)))
                    d["f1_at_sub"].append(2.0 * is_ / (ms + len(member_set)))

        grid_summary = {}
        best_lam = {}
        for m in methods:
            grid_summary[m] = {}
            for lam in lam_grid:
                ls = str(lam)
                d = grid_raw[m][ls]
                grid_summary[m][ls] = {
                    "mean_phi_aon": float(np.mean(d["phi_aon"])),
                    "mean_phi_sub": float(np.mean(d["phi_sub"])),
                    "mean_f1_at_aon": float(np.mean(d["f1_at_aon"])) if d["f1_at_aon"] else None,
                    "mean_f1_at_sub": float(np.mean(d["f1_at_sub"])) if d["f1_at_sub"] else None,
                    "max_gap": float(np.max(d["gap"])),
                }
            best_lam[m] = {
                "phi_aon": min(lam_grid, key=lambda l: grid_summary[m][str(l)]["mean_phi_aon"]),
                "phi_sub": min(lam_grid, key=lambda l: grid_summary[m][str(l)]["mean_phi_sub"]),
                "f1_at_aon": max(lam_grid, key=lambda l: grid_summary[m][str(l)]["mean_f1_at_aon"]) if labels is not None else None,
                "f1_at_sub": max(lam_grid, key=lambda l: grid_summary[m][str(l)]["mean_f1_at_sub"]) if labels is not None else None,
            }

        bm = "BasePoly_p2_sqrt_sym"
        paired = {
            "phi_aon_at_best_lam": {
                "lam_method": best_lam[bm]["phi_aon"], "lam_ce": best_lam["CliqueExpansion_CG"]["phi_aon"],
                **_paired_stats(
                    np.array(grid_raw[bm][str(best_lam[bm]["phi_aon"])]["phi_aon"]),
                    np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["phi_aon"])]["phi_aon"]),
                    higher_is_better=False,
                ),
            },
            "phi_sub_at_best_lam": {
                "lam_method": best_lam[bm]["phi_sub"], "lam_ce": best_lam["CliqueExpansion_CG"]["phi_sub"],
                **_paired_stats(
                    np.array(grid_raw[bm][str(best_lam[bm]["phi_sub"])]["phi_sub"]),
                    np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["phi_sub"])]["phi_sub"]),
                    higher_is_better=False,
                ),
            },
        }
        if labels is not None:
            paired["f1_at_aon_best_lam"] = {
                "lam_method": best_lam[bm]["f1_at_aon"], "lam_ce": best_lam["CliqueExpansion_CG"]["f1_at_aon"],
                **_paired_stats(
                    np.array(grid_raw[bm][str(best_lam[bm]["f1_at_aon"])]["f1_at_aon"]),
                    np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["f1_at_aon"])]["f1_at_aon"]),
                    higher_is_better=True,
                ),
            }
            paired["f1_at_sub_best_lam"] = {
                "lam_method": best_lam[bm]["f1_at_sub"], "lam_ce": best_lam["CliqueExpansion_CG"]["f1_at_sub"],
                **_paired_stats(
                    np.array(grid_raw[bm][str(best_lam[bm]["f1_at_sub"])]["f1_at_sub"]),
                    np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["f1_at_sub"])]["f1_at_sub"]),
                    higher_is_better=True,
                ),
            }

        pa = paired["phi_aon_at_best_lam"]
        print(
            f"  [B4 {dname:16s} n={n_q}] phi_AON: sqrt={pa['mean_a']:.4f}(l={pa['lam_method']}) vs CE={pa['mean_b']:.4f}(l={pa['lam_ce']}) "
            f"p={pa['wilcoxon_p_two_sided']:.3e} W/T/L={pa['wins_ties_losses_a_vs_b']}",
            flush=True,
        )
        if labels is not None:
            fa = paired["f1_at_aon_best_lam"]
            print(
                f"     F1@AON: sqrt={fa['mean_a']:.4f}(l={fa['lam_method']}) vs CE={fa['mean_b']:.4f}(l={fa['lam_ce']}) p={fa['wilcoxon_p_two_sided']:.3e}",
                flush=True,
            )

        out["datasets"][dname] = {"n_queries": n_q, "grid_summary": grid_summary, "best_lam": best_lam, "paired_stats": paired}
        del hg_sqrt, W_deg, w_edge
        gc.collect()
        torch.cuda.empty_cache()

    return out


def main():
    t_start = time.perf_counter()
    data_dir = "/root/qll/ar-exp/AR103-09/data"
    out_path = "/root/qll/ar-exp/AR103-09/results/tier2_4090_confirm.json"

    results: Dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "exclusive_train_slot": True,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tier2_scope": "B3 (32T parallel CPU Inc-rHPDHG + 1T Seq-RCDM), B1-4090 (FP32 warm-start -> FP64 exact polish), B2 (7 unclipped real hypergraphs + G1 x 5 holdout seeds), B4 (extended 11-point symmetric lambda-grid clustering)",
        }
    }

    # 1s self-check of pure-FP32 Newton-PAVA + FP32->FP64 exact polish
    rng_c = np.random.default_rng(42)
    N_c, R_c = 200, 300
    sz_c = rng_c.integers(3, 15, size=R_c, dtype=np.int64)
    ptr_c = np.zeros(R_c + 1, dtype=np.int64); np.cumsum(sz_c, out=ptr_c[1:])
    idx_c = rng_c.integers(0, N_c, size=int(ptr_c[-1]), dtype=np.int32)
    hg64_c = CSRHypergraph.from_csr_arrays(N_c, ptr_c, idx_c, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    hg32_c = CSRHypergraph.from_csr_arrays(N_c, ptr_c, idx_c, cut_type=CUT_SQRT_SYM, dtype=torch.float32)
    a_c = torch.from_numpy(rng_c.standard_normal(N_c) * 2.0).cuda()
    W_c = torch.ones(N_c, dtype=torch.float64, device="cuda")
    w_c = torch.ones(R_c, dtype=torch.float64, device="cuda")
    r_ws2 = solve_fp32_warmstart_fp64_polish(hg32_c, hg64_c, 2, a_c, W_c, w_c, solver="inc_rhpdhg", tol_rel_gap=1e-9, time_limit_s=5.0)
    r_ws1 = solve_fp32_warmstart_fp64_polish(hg32_c, hg64_c, 1, a_c, W_c, w_c, solver="admm", tol_rel_gap=1e-9, time_limit_s=5.0)
    print(f"  [FP32-WS->FP64 Self-Check] p=2 gap={r_ws2['best_rel_gap']:.2e} (ws={r_ws2['ws_iters']},pol={r_ws2['polish_iters']}) | p=1 gap={r_ws1['best_rel_gap']:.2e} (ws={r_ws1['ws_iters']},pol={r_ws1['polish_iters']})", flush=True)
    assert r_ws2["best_rel_gap"] < 1e-8 and r_ws1["best_rel_gap"] < 1e-8
    results["meta"]["fp32_ws_self_check"] = {"p2_rel_gap": r_ws2["best_rel_gap"], "p1_rel_gap": r_ws1["best_rel_gap"]}
    del hg64_c, hg32_c, a_c, W_c, w_c, r_ws2, r_ws1

    results["section_b1_4090_fp32_warmstart"] = run_section_b1_4090_fp32_warmstart(data_dir)
    _atomic_json_dump(out_path, results)

    results["section_b3_multicore_cpu"] = run_section_b3_multicore_cpu(data_dir)
    _atomic_json_dump(out_path, results)

    results["section_b2_7graphs_5seeds"] = run_section_b2_7graphs_5seeds(data_dir)
    _atomic_json_dump(out_path, results)

    results["section_b4_extended_lambda_clustering"] = run_section_b4_extended_lambda_clustering(data_dir)
    total_s = time.perf_counter() - t_start
    results["meta"]["total_wall_s"] = total_s
    results["meta"]["gpuh"] = total_s / 3600.0
    _atomic_json_dump(out_path, results)
    print(f"\n=== Tier-2 RTX 4090 Confirm Suite COMPLETE in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh) ===", flush=True)


if __name__ == "__main__":
    main()
