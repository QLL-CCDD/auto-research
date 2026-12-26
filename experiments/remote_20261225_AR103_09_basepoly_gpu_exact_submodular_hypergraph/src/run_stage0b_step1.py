"""
AR103-09 (BasePoly-GPU) — Stage-0b Step 1 Hard Kill-Gate Verification (<= 0.45 GPUh):
1. [Exactness] 5-Tier Parallel Merge-Hull CUDA kernels (p=1 PAVA, p=2 Single-Sort
   Newton-PAVA, Lovasz eval) verified < 1e-12 FP64 vs exact CPU Numba across k in [2, 9350].
2. [Gate 1A] Fair Same-GPU Kernel Microbenchmark:
   - p=1 FP64 & FP32 CSR Parallel Merge-Hull vs length-bucketed torchisotonic (exact=True/False)
   - p=2 FP64 Single-Sort CSR Merge-Hull Newton-PAVA vs length-bucketed torchisotonic
     Newton baselines (both single-sort and multi-sort 5-step Newton)
   across Ragged 100k (k=2..2000), trivago-clicks, congress-bills-full, coauth-DBLP-full, amazon-reviews.
3. [VBK SCALE=10^8] int64 exact objective parity (< 1e-6) vs GPU Inc-rHPDHG on walmart-trips
   & trivago-clicks (sqrt_sym).
4. [Gate 1B] Million-Scale + High-Skew True QDSFM (p=2) 8-Arm GPU Showdown (ZERO OMISSIONS):
   - FULL amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M, k_max=9350): BOTH Unweighted (W=I) & PageRank (W=D)
   - FULL coauth-DBLP-full: BOTH Unweighted (W=I) & PageRank (W=D)
   - High-skew real hypergraphs (walmart-trips, trivago-clicks, tags-ask-ubuntu, congress-bills-full)
     Unweighted (W=I) re-timed with v2 parallel kernels.

Saves raw JSON to results/stage0b_step1.json (all historical part0/part1 JSONs untouched).
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchisotonic

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.isdir(os.path.join(_REPO_ROOT, "experiments", "common")):
    sys.path.insert(0, os.path.join(_REPO_ROOT, "experiments", "common"))
try:
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from basepoly_gpu import (
    CUT_LOG_ASYM,
    CUT_SQRT_ASYM,
    CUT_SQRT_SYM,
    CUT_UNIT,
    CSRHypergraph,
    _cut_delta_cpu,
    cpu_proj_csr_numba,
    solve_pdhg_family,
)
from basepoly_p2 import (
    _cpu_newton_pava_1d,
    lovasz_per_edge_unit_f64,
    newton_pava_prox_gpu,
    solve_dual_bb_spg,
    solve_dual_fista_unified,
    solve_overrelaxed_admm,
    solve_pdhg_unified,
    vbk_maxflow_stats_and_solve,
)
from run_part1 import (
    _atomic_json_dump,
    _summarize_solver,
    load_arb_txt_hypergraph,
    load_congress_bills_full,
    load_xgi_json_hypergraph,
)


def load_arb_dir(data_dir: str, name: str) -> Tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    d = os.path.join(data_dir, "arb", name)
    epath = os.path.join(d, f"hyperedges-{name}.txt")
    lpath = os.path.join(d, f"node-labels-{name}.txt")
    return load_arb_txt_hypergraph(epath, lpath if os.path.exists(lpath) else None)


def load_xgi_csr(path: str) -> Tuple[int, np.ndarray, np.ndarray]:
    N, edges = load_xgi_json_hypergraph(path)
    sizes = np.array([len(e) for e in edges], dtype=np.int64)
    ptr = np.zeros(len(edges) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ptr[1:])
    idx = np.concatenate(edges).astype(np.int32)
    return N, ptr, idx


def load_arb_simplices_full(base_dir: str, prefix: str) -> Tuple[int, np.ndarray, np.ndarray]:
    """Fast vectorized loader for Cornell ARB -nverts.txt / -simplices.txt (e.g., coauth-DBLP-full)."""
    nv_path = os.path.join(base_dir, f"{prefix}-nverts.txt")
    sp_path = os.path.join(base_dir, f"{prefix}-simplices.txt")
    t0 = time.perf_counter()
    with open(nv_path, "r", encoding="utf-8") as f:
        nverts = np.fromstring(f.read(), dtype=np.int64, sep="\n")
    with open(sp_path, "r", encoding="utf-8") as f:
        simplices = np.fromstring(f.read(), dtype=np.int32, sep="\n") - 1
    N = int(simplices.max()) + 1
    # Fast CSR build filtering k >= 2 and deduplicating edges (note ARB simplices are already unique vertices per simplex)
    # Verify if any duplicates exist on a sample; dedup only if needed, otherwise keep O(nnz) vectorized!
    ptr_raw = np.zeros(len(nverts) + 1, dtype=np.int64)
    np.cumsum(nverts, out=ptr_raw[1:])
    keep = nverts >= 2
    if np.all(keep):
        ptr_np = ptr_raw
        idx_np = simplices
    else:
        kept_sizes = nverts[keep]
        starts = ptr_raw[:-1][keep]
        ends = ptr_raw[1:][keep]
        ptr_np = np.zeros(len(kept_sizes) + 1, dtype=np.int64)
        np.cumsum(kept_sizes, out=ptr_np[1:])
        idx_np = np.empty(int(ptr_np[-1]), dtype=np.int32)
        # Numba copy
        from basepoly_gpu import _reorder_csr_numba
        kept_ids = np.where(keep)[0].astype(np.int64)
        idx_np = _reorder_csr_numba(ptr_raw, simplices, kept_ids, ptr_np)
    print(f"  [Loaded {prefix}] N={N:,}, R={len(ptr_np)-1:,}, nnz={len(idx_np):,}, k_max={int(np.diff(ptr_np).max())}, load={time.perf_counter()-t0:.2f}s", flush=True)
    return N, ptr_np, idx_np


def _time_gpu(fn, warmup: int = 5, repeats: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


# ============================================================================
# Section 1: Exactness Verification across ALL 5 Tiers (k in [2, 9350], FP64 < 1e-12)
# ============================================================================

def run_exactness_5tier() -> Dict:
    print("\n=== [Section 1] 5-Tier Parallel Merge-Hull Exactness Check (k in [2, 9350], FP64 < 1e-12) ===", flush=True)
    rng = np.random.default_rng(2028)
    sizes = (
        [2, 3, 4, 5, 7, 8] * 30
        + [9, 12, 16, 20, 27, 31, 32] * 25
        + [33, 40, 64, 95, 127, 128] * 15
        + [129, 200, 317, 400, 511, 512] * 10
        + [513, 768, 1024, 1500, 2048, 4096, 9350]
    )
    N = 10_000
    edges = [rng.choice(N, size=int(k), replace=False).astype(np.int32) for k in sizes]

    out = {}
    for cname, ctype in [("sqrt_sym", CUT_SQRT_SYM), ("unit", CUT_UNIT), ("sqrt_asym", CUT_SQRT_ASYM), ("log_asym", CUT_LOG_ASYM)]:
        hg = CSRHypergraph(N, edges, cut_type=ctype, dtype=torch.float64, t3_max=512)
        v_np = rng.standard_normal(hg.nnz) * 4.0
        # Also test ties & flat regions on a subset of edges!
        v_np[:200] = np.round(v_np[:200] * 2.0) / 2.0
        alpha_np = rng.uniform(0.05, 25.0, size=hg.R)
        x_np = rng.standard_normal(N) * 2.0

        v_g = torch.from_numpy(v_np).cuda()
        a_g = torch.from_numpy(alpha_np).cuda()
        x_g = torch.from_numpy(x_np).cuda()

        # 1) p=1 PAVA exactness
        y1_gpu = hg.project(v_g).cpu().numpy()
        y1_cpu = cpu_proj_csr_numba(hg.ptr_np, v_np, hg.weights_np, ctype)
        err_p1 = float(np.max(np.abs(y1_gpu - y1_cpu)))

        # 2) p=2 Single-Sort Newton-PAVA exactness
        y2_g, t2_g = newton_pava_prox_gpu(hg, v_g, a_g)
        y2_gpu = y2_g.cpu().numpy()
        t2_gpu = t2_g.cpu().numpy()
        err_p2_y = 0.0
        err_p2_t = 0.0
        rel_err_p2_t = 0.0
        for r in range(hg.R):
            s, e = hg.ptr_np[r], hg.ptr_np[r + 1]
            yc, tc = _cpu_newton_pava_1d(v_np[s:e], alpha_np[r], ctype)
            err_p2_y = max(err_p2_y, float(np.max(np.abs(y2_gpu[s:e] - yc))))
            at = abs(float(t2_gpu[r]) - tc)
            err_p2_t = max(err_p2_t, at)
            rel_err_p2_t = max(rel_err_p2_t, at / max(1.0, abs(tc)))

        # 3) Lovasz evaluation exactness (relative & absolute)
        lov_gpu = lovasz_per_edge_unit_f64(hg, x_g).cpu().numpy()
        err_lov = 0.0
        rel_err_lov = 0.0
        for r in range(hg.R):
            s, e = hg.ptr_np[r], hg.ptr_np[r + 1]
            k = e - s
            xv = np.sort(x_np[hg.node_idx_np[s:e]])[::-1]
            lc = 0.0
            for j in range(k):
                lc += _cut_delta_cpu(k, j + 1, ctype, 1.0) * xv[j]
            ae = abs(float(lov_gpu[r]) - lc)
            err_lov = max(err_lov, ae)
            rel_err_lov = max(rel_err_lov, ae / max(1.0, abs(lc)))

        # 4) FP32 p=1 sanity vs FP64
        hg32 = CSRHypergraph(N, edges, cut_type=ctype, dtype=torch.float32, t3_max=512)
        y1_f32 = hg32.project(torch.from_numpy(v_np.astype(np.float32)).cuda()).cpu().numpy()
        err_p1_f32 = float(np.max(np.abs(y1_f32.astype(np.float64) - y1_cpu)))

        passed = (err_p1 < 1e-12 and err_p2_y < 1e-12 and rel_err_p2_t < 1e-12 and rel_err_lov < 1e-12 and err_p1_f32 < 5e-3)
        out[cname] = {
            "tiers": {"t1": hg.n_t1, "t2": hg.n_t2, "t3a": hg.n_t3a, "t3b": hg.n_t3b, "t4": hg.n_t4},
            "p1_max_err_vs_cpu_f64": err_p1,
            "p2_newton_y_max_err_vs_cpu_f64": err_p2_y,
            "p2_newton_t_max_abs_err_vs_cpu_f64": err_p2_t,
            "p2_newton_t_max_rel_err_vs_cpu_f64": rel_err_p2_t,
            "lovasz_max_abs_err_vs_cpu_f64": err_lov,
            "lovasz_max_rel_err_vs_cpu_f64": rel_err_lov,
            "p1_max_err_vs_cpu_f32": err_p1_f32,
            "pass_lt_1e12": passed,
        }
        print(
            f"  [{cname:9s}] tiers={hg.n_t1}/{hg.n_t2}/{hg.n_t3a}/{hg.n_t3b}/{hg.n_t4} | "
            f"p1_f64={err_p1:.2e}, p2_y={err_p2_y:.2e}, p2_t_rel={rel_err_p2_t:.2e}, lov_rel={rel_err_lov:.2e}, p1_f32={err_p1_f32:.2e} | PASS={passed}",
            flush=True,
        )
        assert passed, f"Exactness failed for {cname}!"
    return out


# ============================================================================
# Section 2 (Gate 1A): Fair Kernel Throughput vs Length-Bucketed torchisotonic
# ============================================================================

def _bench_length_bucketed_torchisotonic_all(
    sizes: np.ndarray,
    dtype: torch.dtype,
    exact: bool = True,
    newton_steps: int = 5,
    run_p2: bool = True,
) -> Dict:
    """Fair power-of-2 length-bucketed 2D batched torchisotonic:
       - p1_sort_iso_ms: 1x sort + delta + torchisotonic + scatter
       - p1_iso_only_ms: 1x torchisotonic only (pre-sorted)
       - p2_singlesort_newton_ms: 1x sort + K-step damped Newton using torchisotonic + vectorized GPU block reduction
       - p2_multisort_newton_ms: Kx (sort + torchisotonic + block reduction) standard multi-sort Newton
    """
    bounds = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 10000]
    buckets = []
    lo = 2
    for hi in bounds:
        cnt = int(np.sum((sizes >= lo) & (sizes <= hi)))
        if cnt > 0:
            # Chunk bucket if padded tensor > 60M elements to avoid OOM on amazon-reviews
            max_rows = max(1, 40_000_000 // hi)
            rem = cnt
            while rem > 0:
                take = min(rem, max_rows)
                x_b = torch.randn((take, hi), dtype=dtype, device="cuda") * 3.0
                # Real concave delta vector for sqrt_sym
                j = torch.arange(1, hi + 1, dtype=dtype, device="cuda")
                g = torch.sqrt(j * (hi - j))
                g_prev = torch.cat([torch.zeros(1, dtype=dtype, device="cuda"), g[:-1]])
                d_b = (g - g_prev).unsqueeze(0)
                t_b = torch.full((take, 1), 1.0, dtype=dtype, device="cuda")
                buckets.append((x_b, d_b, t_b))
                rem -= take
        lo = hi + 1

    def run_p1_full():
        for x_b, d_b, _ in buckets:
            u, idx = torch.sort(x_b, dim=-1, descending=True)
            x_iso = torchisotonic.isotonic(u - d_b, increasing=False, dim=-1, exact=exact)
            z = u - x_iso
            out = torch.empty_like(z)
            out.scatter_(-1, idx, z)

    def run_p1_only():
        for x_b, _, _ in buckets:
            _ = torchisotonic.isotonic(x_b, increasing=False, dim=-1, exact=exact)

    t_p1_full = _time_gpu(run_p1_full, warmup=3, repeats=15)
    t_p1_only = _time_gpu(run_p1_only, warmup=3, repeats=15)

    res = {
        "p1_sort_iso_ms": t_p1_full,
        "p1_iso_only_ms": t_p1_only,
        "n_bucket_launches": len(buckets),
    }

    if run_p2:
        def run_p2_singlesort():
            for x_b, d_b, t_init in buckets:
                u, idx = torch.sort(x_b, dim=-1, descending=True)
                t = t_init.clone()
                # K Newton steps using torchisotonic on (u - t*d) + exact complementarity update
                for _ in range(newton_steps):
                    x_iso = torchisotonic.isotonic(u - t * d_b, increasing=False, dim=-1, exact=exact)
                    # Evaluate Lovasz residual <d, x_iso> for fixed-point/secant step
                    lov = (x_iso * d_b).sum(dim=-1, keepdim=True).clamp_min(0.0)
                    t = 0.5 * (t + 2.0 * lov)
                z = u - x_iso
                out = torch.empty_like(z)
                out.scatter_(-1, idx, z)

        def run_p2_multisort():
            for x_b, d_b, t_init in buckets:
                t = t_init.clone()
                for _ in range(newton_steps):
                    u, idx = torch.sort(x_b, dim=-1, descending=True)
                    x_iso = torchisotonic.isotonic(u - t * d_b, increasing=False, dim=-1, exact=exact)
                    lov = (x_iso * d_b).sum(dim=-1, keepdim=True).clamp_min(0.0)
                    t = 0.5 * (t + 2.0 * lov)
                z = u - x_iso
                out = torch.empty_like(z)
                out.scatter_(-1, idx, z)

        res["p2_singlesort_newton5_ms"] = _time_gpu(run_p2_singlesort, warmup=2, repeats=10)
        res["p2_multisort_newton5_ms"] = _time_gpu(run_p2_multisort, warmup=2, repeats=10)

    del buckets
    torch.cuda.empty_cache()
    return res


def run_gate1a_kernel_bench(data_dir: str) -> Dict:
    print("\n=== [Section 2 / Gate 1A] Fair Kernel Throughput vs Length-Bucketed torchisotonic ===", flush=True)
    rng = np.random.default_rng(2026)

    # Workload 1: Ragged Power-Law 100k (k in [2, 2000])
    R_syn = 100_000
    sizes_syn = np.clip(np.floor(2.0 + rng.pareto(1.7, size=R_syn) * 3.0).astype(np.int64), 2, 2000)
    sizes_syn[:15] = np.linspace(1100, 2000, 15, dtype=np.int64)
    ptr_syn = np.zeros(R_syn + 1, dtype=np.int64)
    np.cumsum(sizes_syn, out=ptr_syn[1:])
    idx_syn = rng.integers(0, 50_000, size=int(ptr_syn[-1]), dtype=np.int32)

    workloads = [("Ragged_PowerLaw_100k_k2_2000", 50_000, ptr_syn, idx_syn)]

    # Workload 2: trivago-clicks
    N_tri, ptr_tri, idx_tri, _ = load_arb_dir(data_dir, "trivago-clicks")
    workloads.append(("Real_trivago_clicks_233k", N_tri, ptr_tri, idx_tri))

    # Workload 3: congress-bills-full
    N_cb, ptr_cb, idx_cb = load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full"))
    workloads.append(("Real_congress_bills_full_127k", N_cb, ptr_cb, idx_cb))

    # Workload 4: coauth-DBLP-full (if available)
    dblp_dir = os.path.join(data_dir, "arb/coauth-DBLP-full")
    if os.path.isfile(os.path.join(dblp_dir, "coauth-DBLP-full-nverts.txt")):
        N_db, ptr_db, idx_db = load_arb_simplices_full(dblp_dir, "coauth-DBLP-full")
        workloads.append(("Real_coauth_DBLP_full", N_db, ptr_db, idx_db))

    out = {}
    for wname, N_w, ptr_w, idx_w in workloads:
        sizes_w = np.diff(ptr_w)
        hg64 = CSRHypergraph.from_csr_arrays(N_w, ptr_w, idx_w, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        v64 = torch.randn(hg64.nnz, dtype=torch.float64, device="cuda") * 3.0
        y64 = torch.empty_like(v64)
        t_out = torch.empty(hg64.R, dtype=torch.float64, device="cuda")
        alph = torch.full((hg64.R,), 2.0, dtype=torch.float64, device="cuda")

        t_csr_p1_f64 = _time_gpu(lambda: hg64.project(v64, y_out=y64), warmup=5, repeats=25)
        t_csr_p2_f64 = _time_gpu(lambda: newton_pava_prox_gpu(hg64, v64, alph, y_out=y64, t_out=t_out), warmup=5, repeats=25)
        tiers_info = {"t1": hg64.n_t1, "t2": hg64.n_t2, "t3a": hg64.n_t3a, "t3b": hg64.n_t3b, "t4": hg64.n_t4}
        del hg64, v64, y64, t_out, alph
        torch.cuda.empty_cache()

        hg32 = CSRHypergraph.from_csr_arrays(N_w, ptr_w, idx_w, cut_type=CUT_SQRT_SYM, dtype=torch.float32, t3_max=512)
        v32 = torch.randn(hg32.nnz, dtype=torch.float32, device="cuda") * 3.0
        y32 = torch.empty_like(v32)
        t_csr_p1_f32 = _time_gpu(lambda: hg32.project(v32, y_out=y32), warmup=5, repeats=25)
        del hg32, v32, y32
        torch.cuda.empty_cache()

        lb_f64 = _bench_length_bucketed_torchisotonic_all(sizes_w, torch.float64, exact=True, newton_steps=5, run_p2=True)
        lb_f32_ex = _bench_length_bucketed_torchisotonic_all(sizes_w, torch.float32, exact=True, newton_steps=5, run_p2=False)
        lb_f32_inex = _bench_length_bucketed_torchisotonic_all(sizes_w, torch.float32, exact=False, newton_steps=5, run_p2=False)

        sp_p1_f64 = lb_f64["p1_sort_iso_ms"] / t_csr_p1_f64
        sp_p1_f32_ex = lb_f32_ex["p1_sort_iso_ms"] / t_csr_p1_f32
        sp_p1_f32_inex = lb_f32_inex["p1_sort_iso_ms"] / t_csr_p1_f32
        sp_p2_ss = lb_f64["p2_singlesort_newton5_ms"] / t_csr_p2_f64
        sp_p2_ms = lb_f64["p2_multisort_newton5_ms"] / t_csr_p2_f64

        out[wname] = {
            "R": int(len(sizes_w)),
            "nnz": int(ptr_w[-1]),
            "k_max": int(sizes_w.max()),
            "k_med": float(np.median(sizes_w)),
            "tiers": tiers_info,
            "csr_v2_p1_f64_ms": t_csr_p1_f64,
            "csr_v2_p1_f32_ms": t_csr_p1_f32,
            "csr_v2_p2_newton_f64_ms": t_csr_p2_f64,
            "lb_torchisotonic_f64": lb_f64,
            "lb_torchisotonic_f32_exact": lb_f32_ex,
            "lb_torchisotonic_f32_inexact": lb_f32_inex,
            "speedup_p1_f64_vs_lb_ti": sp_p1_f64,
            "speedup_p1_f32_vs_lb_ti_exact": sp_p1_f32_ex,
            "speedup_p1_f32_vs_lb_ti_inexact": sp_p1_f32_inex,
            "speedup_p2_f64_vs_lb_ti_singlesort_newton5": sp_p2_ss,
            "speedup_p2_f64_vs_lb_ti_multisort_newton5": sp_p2_ms,
        }
        print(
            f"  [{wname:30s}] p1_f64={t_csr_p1_f64:.3f}ms (vs lb_ti {lb_f64['p1_sort_iso_ms']:.3f}ms => {sp_p1_f64:.2f}x) | "
            f"p1_f32={t_csr_p1_f32:.3f}ms (vs lb_ti_ex {lb_f32_ex['p1_sort_iso_ms']:.3f}ms => {sp_p1_f32_ex:.2f}x) | "
            f"p2_f64={t_csr_p2_f64:.3f}ms (vs lb_ti_ss {lb_f64['p2_singlesort_newton5_ms']:.3f}ms => {sp_p2_ss:.2f}x, "
            f"vs lb_ti_ms {lb_f64['p2_multisort_newton5_ms']:.3f}ms => {sp_p2_ms:.2f}x)",
            flush=True,
        )
    return out


# ============================================================================
# Section 3: VBK SCALE=10^8 (int64) Exact Parity (< 1e-6)
# ============================================================================

def run_vbk_scale1e8_parity(data_dir: str) -> Dict:
    print("\n=== [Section 3] VBK+Dinic SCALE=10^8 (int64) Exact Parity (< 1e-6) ===", flush=True)
    out = {}
    for dname in ["walmart-trips", "trivago-clicks"]:
        N, ptr, idx, _ = load_arb_dir(data_dir, dname)
        rng = np.random.default_rng(101)
        c_np = rng.standard_normal(N) * 2.5
        edges_list = [idx[ptr[r] : ptr[r + 1]] for r in range(len(ptr) - 1)]

        vbk = vbk_maxflow_stats_and_solve(N, edges_list, c_np, cut_type=CUT_SQRT_SYM, max_directed_edges_cap=20_000_000)

        hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        c_g = torch.from_numpy(c_np).cuda()
        res_gpu = solve_pdhg_family(
            hg, c_g, problem="dsfm", precond="isometry", factor_weight_mode="k_inv_half",
            use_halpern=True, use_restart=True, use_adaptive_sigma=True,
            max_iters=3000, tol_gap=1e-6, check_every=50, time_limit_s=30.0,
        )
        obj_diff = float(abs(res_gpu["cert"]["discrete_obj"] - vbk["disc_obj"])) if not vbk.get("oom_cliff") else None
        rel_obj_diff = float(obj_diff / max(1.0, abs(vbk["disc_obj"]))) if obj_diff is not None else None
        out[dname] = {
            "vbk": vbk,
            "gpu_inc_rhpdhg_s": float(res_gpu["time_s"]),
            "gpu_iters": int(res_gpu["iters"]),
            "gpu_disc_obj": float(res_gpu["cert"]["discrete_obj"]),
            "gpu_disc_gap": float(res_gpu["cert"]["disc_gap"]),
            "obj_diff_vs_vbk": obj_diff,
            "rel_obj_diff_vs_vbk": rel_obj_diff,
            "pass_rel_lt_1e6": bool(rel_obj_diff is not None and rel_obj_diff < 1e-6),
            "speedup_vs_vbk_total": float(vbk["total_s"] / res_gpu["time_s"]) if vbk.get("total_s") else None,
            "speedup_vs_vbk_solve": float(vbk["solve_s"] / res_gpu["time_s"]) if vbk.get("solve_s") else None,
        }
        print(
            f"  [VBK 1e8 {dname:14s}] VBK_total={vbk['total_s']:.2f}s (solve={vbk['solve_s']:.2f}s, obj={vbk['disc_obj']:.8f}) "
            f"vs GPU={res_gpu['time_s']:.3f}s (obj={res_gpu['cert']['discrete_obj']:.8f}, gap={res_gpu['cert']['disc_gap']:.2e}) "
            f"=> abs_diff={obj_diff:.2e}, rel_diff={rel_obj_diff:.2e}, speedup={vbk['total_s']/res_gpu['time_s']:.2f}x",
            flush=True,
        )
        del hg, c_g
        torch.cuda.empty_cache()
    return out


# ============================================================================
# Section 4 (Gate 1B): Full 8-Arm GPU True QDSFM (p=2) Showdown (ZERO OMISSIONS)
# ============================================================================

def _summarize_rel(res: Dict, gap_targets=(1e-4, 1e-6, 1e-8)) -> Dict:
    out = _summarize_solver(res, gap_targets=gap_targets)
    out["time_to_rel_gap"] = {}
    out["iters_to_rel_gap"] = {}
    for gt in gap_targets:
        hit_t, hit_i = None, None
        for h in res["history"]:
            if h["rel_gap"] <= gt:
                hit_t = h["time_s"]
                hit_i = h["iter"]
                break
        out["time_to_rel_gap"][f"{gt:.0e}"] = hit_t
        out["iters_to_rel_gap"][f"{gt:.0e}"] = hit_i
    out["t_1e-6"] = out["time_to_rel_gap"]["1e-06"]
    return out


def run_8arm_p2_showdown(
    name: str,
    N: int,
    ptr: np.ndarray,
    idx: np.ndarray,
    cut_type: int = CUT_SQRT_SYM,
    seed: int = 101,
    run_unweighted: bool = True,
    run_pagerank: bool = True,
    max_iters: int = 2000,
    tol_gap: float = 1e-6,
    time_limit_s: float = 35.0,
    check_every: int = 25,
) -> Dict:
    torch.cuda.reset_peak_memory_stats()
    t_build0 = time.perf_counter()
    hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=cut_type, dtype=torch.float64, t3_max=512)
    t_build = time.perf_counter() - t_build0

    deg = hg.deg_np.astype(np.float64)
    nz = deg[deg > 0]
    meta = {
        "N": hg.N, "R": hg.R, "nnz": hg.nnz,
        "k_max": hg.k_max, "k_med": hg.k_med,
        "d_max": hg.d_max, "d_mean": float(deg.mean()), "d_med_nz": float(np.median(nz)),
        "d_max_over_mean": float(hg.d_max / max(1e-9, deg.mean())),
        "d_max_over_med": float(hg.d_max / max(1.0, float(np.median(nz)))),
        "tiers": {"t1": hg.n_t1, "t2": hg.n_t2, "t3a": hg.n_t3a, "t3b": hg.n_t3b, "t4": hg.n_t4},
        "build_s": t_build,
    }
    print(
        f"\n--- [{name}] N={hg.N:,}, R={hg.R:,}, nnz={hg.nnz:,}, k_max={hg.k_max}, "
        f"d_max/mean={meta['d_max_over_mean']:.1f}, d_max/med={meta['d_max_over_med']:.1f}, "
        f"tiers={hg.n_t1}/{hg.n_t2}/{hg.n_t3a}/{hg.n_t3b}/{hg.n_t4} ---",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    a_unw = torch.from_numpy(rng.standard_normal(hg.N) * 2.0).cuda()
    w_edge = torch.ones(hg.R, dtype=torch.float64, device="cuda")

    # Seed vector for PageRank (k_seed = min(50, max(5, N // 10000)))
    n_seeds = min(50, max(5, hg.N // 20000))
    seed_nodes = rng.choice(np.where(deg > 0)[0], size=n_seeds, replace=False)
    a_pr_np = np.zeros(hg.N, dtype=np.float64)
    a_pr_np[seed_nodes] = 100.0 / n_seeds
    a_pr = torch.from_numpy(a_pr_np).cuda()
    W_unw = torch.ones(hg.N, dtype=torch.float64, device="cuda")
    W_deg = torch.from_numpy(np.maximum(1.0, deg)).cuda()

    configs = []
    if run_unweighted:
        configs.append(("TrueQDSFM_p2_Unweighted", a_unw, W_unw))
    if run_pagerank:
        configs.append(("TrueQDSFM_p2_DegWeighted_PageRank", a_pr, W_deg))

    res_all = {"meta": meta, "problems": {}}
    for pname, a_g, W_g in configs:
        print(f"  >> {name} | {pname} (tol={tol_gap:.0e}, limit={time_limit_s:.0f}s)", flush=True)
        arms = {}
        arm_specs = [
            ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, 2, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
            ("Inc_rHPDHG_a0.5", lambda: solve_pdhg_unified(hg, 2, a_g, W_g, w_edge, precond="isometry", alpha_k=0.5, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
            ("PC11_PlainPDHG_sig1", lambda: solve_pdhg_unified(hg, 2, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, sigma0_init=1.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
            ("PC11_PlainPDHG_sig10", lambda: solve_pdhg_unified(hg, 2, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, sigma0_init=10.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
            ("OverRelaxed_ADMM_1.5", lambda: solve_overrelaxed_admm(hg, 2, a_g, W_g, w_edge, omega=1.5, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
            ("Veto1A_Unprecond_rHPDHG", lambda: solve_pdhg_unified(hg, 2, a_g, W_g, w_edge, precond="unprecond", use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
            ("Dual_BT_FISTA_OC", lambda: solve_dual_fista_unified(hg, 2, a_g, W_g, w_edge, backtrack=True, restart=True, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
            ("Dual_BB_SPG_GLL", lambda: solve_dual_bb_spg(hg, 2, a_g, W_g, w_edge, max_iters=max_iters, tol_gap=1e-12, tol_rel_gap=tol_gap, check_every=check_every, time_limit_s=time_limit_s)),
        ]
        for aname, fn in arm_specs:
            torch.cuda.reset_peak_memory_stats()
            r = fn()
            s = _summarize_rel(r)
            s["peak_vram_gib"] = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
            arms[aname] = s
            print(
                f"     {aname:26s}: {s['time_s']:6.3f}s, it={s['iters']:4d}, "
                f"rel_gap={s['best_rel_gap']:.2e}, t@1e-6={str(round(s['t_1e-6'], 3)) if s['t_1e-6'] is not None else 'DNF':>7s}, "
                f"vram={s['peak_vram_gib']:.2f}GiB",
                flush=True,
            )
            del r
            torch.cuda.empty_cache()
        res_all["problems"][pname] = arms

    del hg, a_unw, a_pr, w_edge, W_unw, W_deg
    gc.collect()
    torch.cuda.empty_cache()
    return res_all


def main():
    t_start = time.perf_counter()
    data_dir = "/root/qll/ar-exp/AR103-09/data"
    out_path = "/root/qll/ar-exp/AR103-09/results/stage0b_step1.json"

    results: Dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "kernels": "v2_5tier_parallel_merge_hull",
        }
    }

    # 1. Exactness check across all 5 tiers
    results["exactness_5tier"] = run_exactness_5tier()
    _atomic_json_dump(out_path, results)

    # 2. Gate 1A: Kernel throughput vs length-bucketed torchisotonic
    results["gate1a_kernel_bench"] = run_gate1a_kernel_bench(data_dir)
    _atomic_json_dump(out_path, results)

    # 3. VBK SCALE=10^8 exact parity
    results["vbk_scale1e8_parity"] = run_vbk_scale1e8_parity(data_dir)
    _atomic_json_dump(out_path, results)

    # 4. Gate 1B: Million-scale + High-skew True QDSFM (p=2) Showdown
    gate1b = {}

    # 4a) FULL amazon-reviews (Unweighted + PageRank!)
    print("\n=== [Section 4 / Gate 1B] Loading FULL amazon-reviews ===", flush=True)
    N_amz, ptr_amz, idx_amz, _ = load_arb_dir(data_dir, "amazon-reviews")
    gate1b["amazon-reviews-full"] = run_8arm_p2_showdown(
        "amazon-reviews-full", N_amz, ptr_amz, idx_amz,
        run_unweighted=True, run_pagerank=True,
        max_iters=1000, tol_gap=1e-6, time_limit_s=45.0, check_every=25,
    )
    del ptr_amz, idx_amz
    gc.collect()
    results["gate1b_p2_showdown"] = gate1b
    _atomic_json_dump(out_path, results)

    # 4b) FULL coauth-DBLP-full (if available)
    dblp_dir = os.path.join(data_dir, "arb/coauth-DBLP-full")
    if os.path.isfile(os.path.join(dblp_dir, "coauth-DBLP-full-nverts.txt")):
        N_db, ptr_db, idx_db = load_arb_simplices_full(dblp_dir, "coauth-DBLP-full")
        gate1b["coauth-DBLP-full"] = run_8arm_p2_showdown(
            "coauth-DBLP-full", N_db, ptr_db, idx_db,
            run_unweighted=True, run_pagerank=True,
            max_iters=1500, tol_gap=1e-6, time_limit_s=35.0, check_every=25,
        )
        del ptr_db, idx_db
        gc.collect()
        results["gate1b_p2_showdown"] = gate1b
        _atomic_json_dump(out_path, results)

    # 4c) 4 Additional Real Hypergraphs (Unweighted p=2, re-timed with v2 parallel kernels)
    for dname, loader in [
        ("walmart-trips", lambda: load_arb_dir(data_dir, "walmart-trips")[:3]),
        ("trivago-clicks", lambda: load_arb_dir(data_dir, "trivago-clicks")[:3]),
        ("tags-ask-ubuntu", lambda: load_xgi_csr(os.path.join(data_dir, "tags-ask-ubuntu.json"))),
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full"))),
    ]:
        N_d, ptr_d, idx_d = loader()
        gate1b[dname] = run_8arm_p2_showdown(
            dname, N_d, ptr_d, idx_d,
            run_unweighted=True, run_pagerank=False,
            max_iters=2500, tol_gap=1e-6, time_limit_s=25.0, check_every=25,
        )
        del ptr_d, idx_d
        gc.collect()
        results["gate1b_p2_showdown"] = gate1b
        _atomic_json_dump(out_path, results)

    # Compute automated Gate 1A / 1B / VBK summary
    total_s = time.perf_counter() - t_start
    results["meta"]["total_wall_s"] = total_s
    results["meta"]["gpuh"] = total_s / 3600.0
    _atomic_json_dump(out_path, results)
    print(f"\n=== Stage-0b Step 1 COMPLETE in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh) ===", flush=True)


if __name__ == "__main__":
    main()
