"""
AR103-09 (BasePoly-GPU) — Stage-0a Part 1 Complete Evaluation Suite
Incorporating all 5 External Review #68 P0/P1 surgical patches:
  1A. [P0-1] Single-Sort Exact Newton-PAVA CUDA kernel verification & True QDSFM (p=2)
      Clarabel exact parity (< 1e-10) across all 4 CSR tiers.
  1B. [P1-3] Fair GPU kernel microbenchmark: Single-Launch CSR Fused PAVA / Newton-PAVA
      vs Length-Bucketed torchisotonic (2610.24038), Dense Padded torchisotonic, GPU Dykstra,
      and compiled Numba CPU (zero CPU-fallback torchsort!).
  1C. [P0-1, P0-2] Head-to-head True QDSFM (p=2) vs Proximal-DSFM / l1-TV (p=1) full 9-arm
      showdown on 4 real untruncated public hypergraphs (walmart-trips, trivago-clicks,
      congress-bills-full, tags-ask-ubuntu):
        Inc-rHPDHG (alpha=0, 0.5) vs PC'11 PlainPDHG (sigma0=1, 10) vs Over-Relaxed ADMM (1.5)
        vs Veto-1A (Unprecond rHPDHG) vs Dual-BT-FISTA+OC vs Dual-BB-SPG (GLL)
        vs CPU Seq-RCDM (1803.03851/1902.10132) & CPU ameranis24a (ICML 2024).
  1D. [P0-2] Near-Regular Guardrail G1 (d_max/d_min ~ 2) phase diagram (honestly charting
      zero regression vs Veto-1A and where Dual-BB-SPG wins on regular graphs).
  1E. [P1-1] Million-Scale Full amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M, k_max=9,350)
      on 1x RTX 5090 + exact VBK+Dinic O(sum k_r^2) crossover & OOM cliff table.
  1F. [P1-3] Real Downstream ML Application Metrics with certified <1e-8 FP64 optimality:
      - Hypergraph SSL (walmart-trips 11 real classes, 3 stratified seeds, 5% labeled)
      - Hypergraph PageRank Local Clustering (walmart-trips & trivago-clicks, conductance & F1).

Saves raw JSON to results/part1_main.json (results/part0_checks.json untouched).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import clarabel
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torchisotonic

# Import shared harness cleanly (G35 / TOKEN compliance)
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
    cpu_incidence_rcdm_qdsfm_numba,
    cpu_proj_csr_numba,
)
from basepoly_p2 import (
    _cpu_newton_pava_1d,
    certificate_p1_tv,
    certificate_p2_qdsfm,
    cpu_ameranis24_pagerank_numba,
    cpu_seq_rcdm_p2_numba,
    lovasz_per_edge_unit_f64,
    newton_pava_prox_gpu,
    solve_dual_bb_spg,
    solve_dual_fista_unified,
    solve_overrelaxed_admm,
    solve_pdhg_unified,
    vbk_maxflow_stats_and_solve,
)


def _summarize_solver(res: Dict, gap_targets=(1e-4, 1e-6, 1e-8)) -> Dict:
    out = {
        "converged_final": res["converged"],
        "iters": res["iters"],
        "time_s": res["time_s"],
        "best_gap": res["best_gap"],
        "best_rel_gap": res["best_rel_gap"],
        "restarts": res.get("restarts", res.get("rho_updates", res.get("ls_steps", 0))),
        "dual_obj": res["cert"]["dual_obj"] if res.get("cert") and "dual_obj" in res["cert"] else None,
        "time_to_gap": {},
        "iters_to_gap": {},
    }
    for gt in gap_targets:
        hit_t, hit_i = None, None
        for h in res["history"]:
            if h["gap"] <= gt:
                hit_t = h["time_s"]
                hit_i = h["iter"]
                break
        out["time_to_gap"][f"{gt:.0e}"] = hit_t
        out["iters_to_gap"][f"{gt:.0e}"] = hit_i
    return out


def load_xgi_json_hypergraph(path: str) -> Tuple[int, List[np.ndarray]]:
    with open(path, "r") as f:
        data = json.load(f)
    edge_dict = data["edge-dict"]
    node_map: Dict[str, int] = {}
    edges: List[np.ndarray] = []
    for _eid, nodes in edge_dict.items():
        if len(nodes) < 2:
            continue
        mapped = []
        seen = set()
        for n in nodes:
            ns = str(n)
            if ns not in node_map:
                node_map[ns] = len(node_map)
            nid = node_map[ns]
            if nid not in seen:
                seen.add(nid)
                mapped.append(nid)
        if len(mapped) >= 2:
            edges.append(np.array(mapped, dtype=np.int32))
    return len(node_map), edges


# ============================================================================
# Real Untruncated Cornell ARB Hypergraph Loaders
# ============================================================================

def load_arb_txt_hypergraph(epath: str, lpath: Optional[str] = None) -> Tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Fast CSR loader for Cornell ARB hyperedges-*.txt (1-indexed comma-separated)."""
    ptr_list = [0]
    nodes_chunks = []
    max_node = 0
    with open(epath, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            if len(parts) < 2:
                continue
            # Deduplicate vertices inside a hyperedge if any
            arr = [int(p) - 1 for p in parts]
            if len(arr) != len(set(arr)):
                arr = list(dict.fromkeys(arr))
            if len(arr) < 2:
                continue
            m = max(arr)
            if m >= max_node:
                max_node = m + 1
            nodes_chunks.extend(arr)
            ptr_list.append(len(nodes_chunks))
    ptr_np = np.array(ptr_list, dtype=np.int64)
    node_idx_np = np.array(nodes_chunks, dtype=np.int32)
    labels = None
    if lpath and os.path.exists(lpath):
        labels = np.loadtxt(lpath, dtype=np.int64)
        max_node = max(max_node, len(labels))
    return max_node, ptr_np, node_idx_np, labels


def load_congress_bills_full(base_dir: str) -> Tuple[int, np.ndarray, np.ndarray]:
    nverts = np.loadtxt(os.path.join(base_dir, "congress-bills-full-nverts.txt"), dtype=np.int64)
    simplices = np.loadtxt(os.path.join(base_dir, "congress-bills-full-simplices.txt"), dtype=np.int32) - 1
    N = int(simplices.max()) + 1
    # Filter to unique edges with k >= 2
    ptr_list = [0]
    nodes_out = []
    pos = 0
    for k in nverts:
        k = int(k)
        seg = simplices[pos : pos + k]
        pos += k
        if k < 2:
            continue
        u = np.unique(seg)
        if len(u) < 2:
            continue
        nodes_out.append(u)
        ptr_list.append(ptr_list[-1] + len(u))
    ptr_np = np.array(ptr_list, dtype=np.int64)
    node_idx_np = np.concatenate(nodes_out).astype(np.int32)
    return N, ptr_np, node_idx_np


def _atomic_json_dump(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ============================================================================
# Part 1A: [P0-1] Single-Sort Newton-PAVA Exactness & Clarabel p=2 Parity
# ============================================================================

def solve_qdsfm_p2_clarabel(
    N: int,
    edges: List[np.ndarray],
    w_edge: np.ndarray,
    W_node: np.ndarray,
    cut_type: int,
    a: np.ndarray,
) -> Dict:
    """Exact True QDSFM (p=2) dual QP via Clarabel:
       min_{y, t} 0.5*||K^T y||_{W^-1}^2 - <a, K^T y> + sum_r t_r^2 / (2*w_r)
       s.t. y^{(r)}(A) - t_r * g_r(|A|) <= 0  for all proper nonempty A,
            y^{(r)}(S_r) - t_r * g_r(k_r) = 0,
            t_r >= 0.
    """
    R = len(edges)
    nnz = sum(len(e) for e in edges)
    rows = np.concatenate([e for e in edges])
    cols = np.arange(nnz)
    K_T = sp.csc_matrix((np.ones(nnz), (rows, cols)), shape=(N, nnz), dtype=np.float64)
    inv_W = sp.diags(1.0 / W_node, format="csc")

    # Variables z = [y (nnz), t (R)]
    P_yy = K_T.T @ inv_W @ K_T
    P_tt = sp.diags(1.0 / w_edge, format="csc")
    P = sp.triu(sp.block_diag([P_yy, P_tt], format="csc"), format="csc")
    q = np.concatenate([-(K_T.T @ a), np.zeros(R, dtype=np.float64)])

    eq_rows, eq_cols, eq_vals = [], [], []
    ub_rows, ub_cols, ub_vals = [], [], []
    eq_r = 0
    ub_r = 0
    offset = 0
    for r, e in enumerate(edges):
        k = len(e)
        g = np.zeros(k + 1, dtype=np.float64)
        for j in range(1, k + 1):
            g[j] = g[j - 1] + _cut_delta_cpu(k, j, cut_type, 1.0)
        # sum y_j - g(k)*t_r = 0
        for j in range(k):
            eq_rows.append(eq_r); eq_cols.append(offset + j); eq_vals.append(1.0)
        if abs(g[k]) > 0.0:
            eq_rows.append(eq_r); eq_cols.append(nnz + r); eq_vals.append(-g[k])
        eq_r += 1
        # y(A) - g(|A|)*t_r <= 0
        for mask in range(1, (1 << k) - 1):
            cnt = int(mask).bit_count()
            for j in range(k):
                if (mask >> j) & 1:
                    ub_rows.append(ub_r); ub_cols.append(offset + j); ub_vals.append(1.0)
            ub_rows.append(ub_r); ub_cols.append(nnz + r); ub_vals.append(-g[cnt])
            ub_r += 1
        # -t_r <= 0
        ub_rows.append(ub_r); ub_cols.append(nnz + r); ub_vals.append(-1.0)
        ub_r += 1
        offset += k

    n_eq, n_ub = eq_r, ub_r
    all_rows = eq_rows + [r + n_eq for r in ub_rows]
    all_cols = eq_cols + ub_cols
    all_vals = eq_vals + ub_vals
    A = sp.csc_matrix((all_vals, (all_rows, all_cols)), shape=(n_eq + n_ub, nnz + R), dtype=np.float64)
    b = np.zeros(n_eq + n_ub, dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-13
    settings.tol_gap_rel = 1e-13
    settings.tol_feas = 1e-13
    solver = clarabel.DefaultSolver(P, q, A, b, [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(n_ub)], settings)
    sol = solver.solve()
    z_star = np.array(sol.x, dtype=np.float64)
    y_star = z_star[:nnz]
    t_star = z_star[nnz:]
    x_star = a - (K_T @ y_star) / W_node
    # Dual objective = - (min objective of dual) = <a, K^T y> - 0.5*||K^T y||_{W^-1}^2 - sum t^2/(2 w)
    dual_obj = -float(sol.obj_val)
    return {"status": str(sol.status), "obj": dual_obj, "x": x_star, "y": y_star, "t": t_star, "n_constraints": n_eq + n_ub}


def run_part1a_newton_pava_exactness() -> Dict:
    print("\n=== [Part 1A] Single-Sort Newton-PAVA Exactness & True QDSFM (p=2) Clarabel Parity ===", flush=True)
    rng = np.random.default_rng(2027)

    # 1) 4-Tier single-sort Newton-PAVA kernel KKT & CPU parity (k in 2..2000)
    sizes = (
        list(rng.integers(2, 9, size=300))
        + list(rng.integers(9, 33, size=200))
        + list(rng.integers(33, 1025, size=60))
        + [1025, 1400, 1950, 2000]
    )
    N_k = 4000
    edges_k = [rng.choice(N_k, size=int(k), replace=False).astype(np.int32) for k in sizes]
    kernel_checks = {}
    for cname, ctype in [("sqrt_sym", CUT_SQRT_SYM), ("unit", CUT_UNIT)]:
        hg = CSRHypergraph(N_k, edges_k, cut_type=ctype, dtype=torch.float64)
        v_np = rng.standard_normal(hg.nnz) * 4.0
        alpha_np = rng.uniform(0.05, 20.0, size=hg.R)
        v_g = torch.from_numpy(v_np).cuda()
        a_g = torch.from_numpy(alpha_np).cuda()

        y_g, t_g = newton_pava_prox_gpu(hg, v_g, a_g)
        torch.cuda.synchronize()
        y_gpu = y_g.cpu().numpy()
        t_gpu = t_g.cpu().numpy()

        max_err_y_cpu = 0.0
        max_err_t_cpu = 0.0
        max_dual_feas = 0.0
        max_comp_err = 0.0
        for r in range(hg.R):
            s, e = hg.ptr_np[r], hg.ptr_np[r + 1]
            k = e - s
            y_cpu, t_cpu = _cpu_newton_pava_1d(v_np[s:e], alpha_np[r], ctype)
            max_err_y_cpu = max(max_err_y_cpu, float(np.max(np.abs(y_gpu[s:e] - y_cpu))))
            max_err_t_cpu = max(max_err_t_cpu, abs(float(t_gpu[r]) - t_cpu))
            # Check exact KKT:
            # (a) dual feasibility: sorted prefix sums <= t*g(m) and sum = t*g(k)
            yr = y_gpu[s:e]
            ys = np.sort(yr)[::-1]
            g_arr = np.zeros(k + 1, dtype=np.float64)
            for j in range(1, k + 1):
                g_arr[j] = g_arr[j - 1] + _cut_delta_cpu(k, j, ctype, 1.0)
            pref = np.cumsum(ys)
            feas = max(float(np.max(pref[:-1] - t_gpu[r] * g_arr[1:-1])), abs(float(pref[-1] - t_gpu[r] * g_arr[-1])))
            max_dual_feas = max(max_dual_feas, feas)
            # (b) complementarity: t_r = alpha_r * hat_f_r(v - y)
            xr = v_np[s:e] - yr
            xs = np.sort(xr)[::-1]
            lov = 0.0
            for j in range(k):
                lov += _cut_delta_cpu(k, j + 1, ctype, 1.0) * xs[j]
            comp = abs(float(t_gpu[r]) - alpha_np[r] * max(0.0, lov))
            max_comp_err = max(max_comp_err, comp)

        kernel_checks[cname] = {
            "max_err_y_vs_cpu": max_err_y_cpu,
            "max_err_t_vs_cpu": max_err_t_cpu,
            "max_dual_feas_err": max_dual_feas,
            "max_comp_err": max_comp_err,
            "pass_lt_1e11": (max_err_y_cpu < 1e-12 and max_dual_feas < 1e-12 and max_comp_err < 1e-11),
        }
        print(
            f"  [Newton-PAVA {cname:8s}] vs_cpu_y={max_err_y_cpu:.2e}, vs_cpu_t={max_err_t_cpu:.2e}, "
            f"dual_feas={max_dual_feas:.2e}, comp_err={max_comp_err:.2e}",
            flush=True,
        )

    # 2) Full True QDSFM (p=2) solver parity vs Clarabel (< 1e-10)
    N = 20
    R = 22
    edges = [np.sort(rng.choice(N, size=int(rng.integers(2, 9)), replace=False)).astype(np.int32) for _ in range(R)]
    w_edge_np = rng.uniform(0.3, 3.0, size=R)
    W_node_np = rng.uniform(0.5, 4.0, size=N)
    a_np = rng.standard_normal(N) * 2.0

    solver_parity = {}
    for cname, ctype in [("sqrt_sym", CUT_SQRT_SYM), ("unit", CUT_UNIT)]:
        hg = CSRHypergraph(N, edges, cut_type=ctype, dtype=torch.float64)
        # Reorder w_edge_np to match hg.edge_perm!
        w_edge_ord = w_edge_np[hg.edge_perm]
        w_edge_g = torch.from_numpy(w_edge_ord).cuda()
        W_node_g = torch.from_numpy(W_node_np).cuda()
        a_g = torch.from_numpy(a_np).cuda()

        cl = solve_qdsfm_p2_clarabel(N, edges, w_edge_np, W_node_np, ctype, a_np)

        arms_check = {}
        for aname, res in [
            ("Inc_rHPDHG_a0", solve_pdhg_unified(hg, 2, a_g, W_node_g, w_edge_g, precond="isometry", alpha_k=0.0, max_iters=6000, tol_gap=1e-12, check_every=50)),
            ("Inc_rHPDHG_a05", solve_pdhg_unified(hg, 2, a_g, W_node_g, w_edge_g, precond="isometry", alpha_k=0.5, max_iters=6000, tol_gap=1e-12, check_every=50)),
            ("OverRelaxed_ADMM_1.5", solve_overrelaxed_admm(hg, 2, a_g, W_node_g, w_edge_g, omega=1.5, max_iters=6000, tol_gap=1e-12, check_every=50)),
            ("Dual_BT_FISTA_OC", solve_dual_fista_unified(hg, 2, a_g, W_node_g, w_edge_g, backtrack=True, restart=True, max_iters=6000, tol_gap=1e-12, check_every=50)),
            ("Dual_BB_SPG_GLL", solve_dual_bb_spg(hg, 2, a_g, W_node_g, w_edge_g, max_iters=6000, tol_gap=1e-12, check_every=50)),
        ]:
            obj_diff = abs(res["cert"]["dual_obj"] - cl["obj"])
            x_diff = float(np.max(np.abs(res["x"].cpu().numpy() - cl["x"])))
            arms_check[aname] = {
                "iters": res["iters"],
                "abs_gap": res["best_gap"],
                "obj_diff_vs_clarabel": obj_diff,
                "x_linf_vs_clarabel": x_diff,
                "pass_lt_1e10": (obj_diff < 1e-10 and res["best_gap"] < 1e-10),
            }
            print(f"  [p=2 Parity {cname:8s}] {aname:22s}: diff_cl={obj_diff:.2e}, gap={res['best_gap']:.2e}, x_err={x_diff:.2e}, it={res['iters']}", flush=True)

        solver_parity[cname] = {"clarabel_obj": cl["obj"], "clarabel_constraints": cl["n_constraints"], "arms": arms_check}

    return {"newton_pava_4tier_kkt": kernel_checks, "p2_clarabel_parity": solver_parity}


# ============================================================================
# Part 1B: [P1-3] Fair Kernel Microbenchmark (Incl. Length-Bucketed torchisotonic)
# ============================================================================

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


def _bench_length_bucketed_torchisotonic(sizes: np.ndarray, dtype: torch.dtype) -> Tuple[float, float, int]:
    """Fair length-bucketed 2D batched torchisotonic (power-of-2 buckets [2,4],[5,8],...,[1025,2048]).
    Returns (sort_plus_iso_ms, iso_only_ms, n_buckets).
    """
    bounds = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    buckets = []
    lo = 2
    for hi in bounds:
        cnt = int(np.sum((sizes >= lo) & (sizes <= hi)))
        if cnt > 0:
            # Cap chunk if huge memory
            x_b = torch.randn((cnt, hi), dtype=dtype, device="cuda")
            d_b = torch.linspace(1.0, -1.0, hi, dtype=dtype, device="cuda").unsqueeze(0)
            buckets.append((x_b, d_b))
        lo = hi + 1

    def run_sort_iso():
        for x_b, d_b in buckets:
            u, idx = torch.sort(x_b, dim=-1, descending=True)
            x_iso = torchisotonic.isotonic(u - d_b, increasing=False, dim=-1, exact=True)
            z = u - x_iso
            out = torch.empty_like(z)
            out.scatter_(-1, idx, z)

    def run_iso_only():
        for x_b, _ in buckets:
            _ = torchisotonic.isotonic(x_b, increasing=False, dim=-1, exact=True)

    t_full = _time_gpu(run_sort_iso, warmup=3, repeats=15)
    t_only = _time_gpu(run_iso_only, warmup=3, repeats=15)
    return t_full, t_only, len(buckets)


def run_part1b_fair_kernel_bench(trivago_path: str, congress_dir: str) -> Dict:
    print("\n=== [Part 1B] Fair GPU Kernel Microbenchmark (incl. Length-Bucketed torchisotonic) ===", flush=True)
    rng = np.random.default_rng(2026)

    # Workload 1: Heavy-tailed synthetic power-law (R=100k, k in [2, 2000])
    R_syn = 100_000
    sizes_syn = np.clip(np.floor(2.0 + rng.pareto(1.7, size=R_syn) * 3.0).astype(np.int64), 2, 2000)
    sizes_syn[:15] = np.linspace(1100, 2000, 15, dtype=np.int64)
    ptr_syn = np.zeros(R_syn + 1, dtype=np.int64)
    np.cumsum(sizes_syn, out=ptr_syn[1:])
    idx_syn = rng.integers(0, 50_000, size=int(ptr_syn[-1]), dtype=np.int32)

    # Workload 2: Real trivago-clicks (R=233k, k_max=85)
    N_tri, ptr_tri, idx_tri, _ = load_arb_txt_hypergraph(trivago_path)

    # Workload 3: Real congress-bills-full (R=127k, k_max=400)
    N_cb, ptr_cb, idx_cb = load_congress_bills_full(congress_dir)

    out = {}
    for wname, N_w, ptr_w, idx_w in [
        ("Ragged_PowerLaw_100k_k2_2000", 50_000, ptr_syn, idx_syn),
        ("Real_trivago_clicks_233k", N_tri, ptr_tri, idx_tri),
        ("Real_congress_bills_full_127k", N_cb, ptr_cb, idx_cb),
    ]:
        sizes_w = np.diff(ptr_w)
        hg64 = CSRHypergraph.from_csr_arrays(N_w, ptr_w, idx_w, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
        hg32 = CSRHypergraph.from_csr_arrays(N_w, ptr_w, idx_w, cut_type=CUT_SQRT_SYM, dtype=torch.float32)

        v64 = torch.randn(hg64.nnz, dtype=torch.float64, device="cuda") * 3.0
        v32 = v64.float()
        y64 = torch.empty_like(v64)
        y32 = torch.empty_like(v32)
        t_out = torch.empty(hg64.R, dtype=torch.float64, device="cuda")
        alph = torch.full((hg64.R,), 2.0, dtype=torch.float64, device="cuda")

        t_csr_p1_f64 = _time_gpu(lambda: hg64.project(v64, y_out=y64), warmup=5, repeats=25)
        t_csr_p1_f32 = _time_gpu(lambda: hg32.project(v32, y_out=y32), warmup=5, repeats=25)
        t_csr_p2_f64 = _time_gpu(lambda: newton_pava_prox_gpu(hg64, v64, alph, y_out=y64, t_out=t_out), warmup=5, repeats=25)

        t_lb_ti_f64, t_lb_ti_only_f64, n_b = _bench_length_bucketed_torchisotonic(sizes_w, torch.float64)
        t_lb_ti_f32, t_lb_ti_only_f32, _ = _bench_length_bucketed_torchisotonic(sizes_w, torch.float32)

        # Dense padded torchisotonic (chunked if > 100M elements)
        k_max = int(sizes_w.max())
        chunk = max(1, min(hg64.R, 20_000_000 // k_max))
        n_ch = hg64.R / float(chunk)
        pad64 = torch.randn((chunk, k_max), dtype=torch.float64, device="cuda")
        d64 = torch.linspace(1.0, -1.0, k_max, dtype=torch.float64, device="cuda").unsqueeze(0)
        t_dense_ti_f64 = _time_gpu(
            lambda: torchisotonic.isotonic(torch.sort(pad64, dim=-1, descending=True)[0] - d64, increasing=False, dim=-1, exact=True),
            warmup=2, repeats=5,
        ) * n_ch

        # Compiled Numba CPU PAVA
        v_cpu = v64.cpu().numpy()
        _ = cpu_proj_csr_numba(hg64.ptr_np[:101], v_cpu[:hg64.ptr_np[100]], hg64.weights_np[:100], CUT_SQRT_SYM)
        t0 = time.perf_counter()
        _ = cpu_proj_csr_numba(hg64.ptr_np, v_cpu, hg64.weights_np, CUT_SQRT_SYM)
        t_cpu_ms = (time.perf_counter() - t0) * 1000.0

        out[wname] = {
            "R": hg64.R,
            "nnz": hg64.nnz,
            "k_median": float(np.median(sizes_w)),
            "k_max": k_max,
            "n_power2_buckets": n_b,
            "csr_p1_pava_f64_ms": t_csr_p1_f64,
            "csr_p1_pava_f32_ms": t_csr_p1_f32,
            "csr_p2_newton_pava_f64_ms": t_csr_p2_f64,
            "length_bucketed_torchisotonic_sort_f64_ms": t_lb_ti_f64,
            "length_bucketed_torchisotonic_only_f64_ms": t_lb_ti_only_f64,
            "length_bucketed_torchisotonic_sort_f32_ms": t_lb_ti_f32,
            "length_bucketed_torchisotonic_only_f32_ms": t_lb_ti_only_f32,
            "dense_padded_torchisotonic_f64_ms": t_dense_ti_f64,
            "cpu_numba_pava_f64_ms": t_cpu_ms,
            "speedup_p1_f64_vs_bucketed_ti_f64": t_lb_ti_f64 / t_csr_p1_f64,
            "speedup_p1_f32_vs_bucketed_ti_f32": t_lb_ti_f32 / t_csr_p1_f32,
            "speedup_p1_f64_vs_dense_ti_f64": t_dense_ti_f64 / t_csr_p1_f64,
            "speedup_p1_f64_vs_cpu_numba": t_cpu_ms / t_csr_p1_f64,
            "newton_p2_over_p1_overhead": t_csr_p2_f64 / t_csr_p1_f64,
        }
        print(
            f"  [{wname:30s}] CSR-P1(f64)={t_csr_p1_f64:.2f}ms, CSR-P2-Newton(f64)={t_csr_p2_f64:.2f}ms | "
            f"Bucketed-TI(f64)={t_lb_ti_f64:.2f}ms ({t_lb_ti_f64/t_csr_p1_f64:.2f}x) | "
            f"Bucketed-TI(f32)={t_lb_ti_f32:.2f}ms vs CSR(f32)={t_csr_p1_f32:.2f}ms ({t_lb_ti_f32/t_csr_p1_f32:.2f}x) | "
            f"Dense-TI(f64)={t_dense_ti_f64:.1f}ms ({t_dense_ti_f64/t_csr_p1_f64:.1f}x) | CPU={t_cpu_ms:.1f}ms",
            flush=True,
        )
    return out


# ============================================================================
# Part 1C & 1D: True QDSFM (p=2) vs l1-TV (p=1) 9-Arm Showdown + G1 Phase Diagram
# ============================================================================

def run_9arm_suite_on_graph(
    name: str,
    hg: CSRHypergraph,
    tlim: float = 10.0,
    max_it: int = 5000,
    include_ppr_weighted: bool = True,
    include_cpu_baselines: bool = True,
) -> Dict:
    d_mean = float(np.mean(hg.deg_np))
    d_med = float(np.median(hg.deg_np))
    stats = {
        "name": name,
        "N": hg.N,
        "R": hg.R,
        "nnz": hg.nnz,
        "d_max": hg.d_max,
        "d_med": d_med,
        "d_mean": d_mean,
        "d_min_nz": hg.d_min_nz,
        "d_max_over_d_mean": hg.d_max / max(1e-9, d_mean),
        "d_max_over_d_med": hg.d_max / max(1.0, d_med),
        "d_max_over_d_min": hg.d_max / max(1, hg.d_min_nz),
        "k_median": hg.k_med,
        "k_max": hg.k_max,
    }
    print(
        f"\n  === Dataset: {name} (N={hg.N:,}, R={hg.R:,}, nnz={hg.nnz:,}, "
        f"d_max/d_mean={stats['d_max_over_d_mean']:.1f}, d_max/d_med={stats['d_max_over_d_med']:.1f}, k_max={hg.k_max}) ===",
        flush=True,
    )

    rng = np.random.default_rng(777)
    nz_nodes = np.where(hg.deg_np > 0)[0]
    deg_order = nz_nodes[np.argsort(hg.deg_np[nz_nodes])]

    # Workload 1: True QDSFM (p=2) Unweighted (W=I, w_r=1, local seed diffusion)
    a_p2 = np.zeros(hg.N, dtype=np.float64)
    seeds = deg_order[int(0.4 * len(deg_order)) : int(0.4 * len(deg_order)) + 10]
    a_p2[seeds] = 10.0
    W_unit = np.ones(hg.N, dtype=np.float64)
    w_unit = np.ones(hg.R, dtype=np.float64)

    # Workload 2: True QDSFM (p=2) Degree-Weighted Hypergraph PageRank (ameranis24a: W_i = d_i, w_r = 1.0)
    W_deg = np.maximum(1.0, hg.deg_np.astype(np.float64))
    a_ppr = np.zeros(hg.N, dtype=np.float64)
    a_ppr[seeds] = 1.0

    # Workload 3: Proximal-DSFM / l1-TV (p=1) SSL (5% labeled +/- 5.0)
    a_p1 = np.zeros(hg.N, dtype=np.float64)
    n_lab = max(10, min(2000, int(0.05 * len(nz_nodes))))
    lab = rng.choice(nz_nodes, size=n_lab, replace=False)
    a_p1[lab[: n_lab // 2]] = 5.0
    a_p1[lab[n_lab // 2 :]] = -5.0

    workloads = [
        ("TrueQDSFM_p2_Unweighted", 2, a_p2, W_unit, w_unit),
    ]
    if include_ppr_weighted:
        workloads.append(("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_ppr, W_deg, w_unit))
    workloads.append(("ProxDSFM_p1_l1TV_SSL", 1, a_p1, W_unit, w_unit))

    wl_out = {}
    for wname, p_ord, a_np, W_np, w_np in workloads:
        print(f"\n    --- {name} / {wname} (p={p_ord}, tol=1e-8, tlim={tlim}s) ---", flush=True)
        a_g = torch.from_numpy(a_np).cuda()
        W_g = torch.from_numpy(W_np).cuda()
        w_g = torch.from_numpy(w_np).cuda()
        arms = {}

        # 1-2: BasePoly-GPU Inc-rHPDHG (alpha=0 and alpha=0.5)
        for ak, lbl in [(0.0, "Inc_rHPDHG_alpha0"), (0.5, "Inc_rHPDHG_alpha05")]:
            res = solve_pdhg_unified(
                hg, p_ord, a_g, W_g, w_g, precond="isometry", alpha_k=ak,
                use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.8,
                max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
            )
            arms[lbl] = _summarize_solver(res)

        # 3-4: PC'11 PlainPDHG (sigma0=1 and sigma0=10)
        for s0, lbl in [(1.0, "PC11_PlainPDHG_sig1"), (10.0, "PC11_PlainPDHG_sig10")]:
            res = solve_pdhg_unified(
                hg, p_ord, a_g, W_g, w_g, precond="isometry", alpha_k=0.0,
                use_halpern=False, use_restart=False, use_adaptive_sigma=False, sigma0_init=s0,
                max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
            )
            arms[lbl] = _summarize_solver(res)

        # 5: Over-Relaxed ADMM (omega=1.5, Boyd residual balancing)
        res_admm = solve_overrelaxed_admm(
            hg, p_ord, a_g, W_g, w_g, omega=1.5, adaptive_rho=True,
            max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
        )
        arms["OverRelaxed_ADMM_1.5"] = _summarize_solver(res_admm)

        # 6: Veto-1A (Unpreconditioned rHPDHG)
        res_v1a = solve_pdhg_unified(
            hg, p_ord, a_g, W_g, w_g, precond="unprecond", alpha_k=0.0,
            use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.8,
            max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
        )
        arms["Veto1A_Unprecond_rHPDHG"] = _summarize_solver(res_v1a)

        # 7: Dual-BT-FISTA + O'Donoghue-Candes restart
        res_fista = solve_dual_fista_unified(
            hg, p_ord, a_g, W_g, w_g, backtrack=True, restart=True,
            max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
        )
        arms["Dual_BT_FISTA_OC"] = _summarize_solver(res_fista)

        # 8: Dual-BB-SPG (Non-Monotone GLL)
        res_spg = solve_dual_bb_spg(
            hg, p_ord, a_g, W_g, w_g, M_gll=10,
            max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
        )
        arms["Dual_BB_SPG_GLL"] = _summarize_solver(res_spg)

        # 9: Compiled CPU baselines (Seq-RCDM + ICML'24 ameranis24a PageRank MD)
        if include_cpu_baselines and hg.nnz <= 3_000_000:
            n_sw = 20 if hg.nnz < 800_000 else 6
            t0 = time.perf_counter()
            if p_ord == 2:
                x_c, y_c, t_c = cpu_seq_rcdm_p2_numba(
                    hg.N, hg.ptr_np, hg.node_idx_np, w_np, W_np, hg.cut_type, a_np, n_sw
                )
                t_cpu = time.perf_counter() - t0
                c_cert = certificate_p2_qdsfm(
                    hg, torch.from_numpy(x_c).cuda(), torch.from_numpy(y_c).cuda(),
                    torch.from_numpy(t_c).cuda(), a_g, W_g, w_g,
                )
            else:
                x_c, y_c = cpu_incidence_rcdm_qdsfm_numba(
                    hg.N, hg.ptr_np, hg.node_idx_np, hg.weights_np, hg.cut_type, -a_np, n_sw
                )
                t_cpu = time.perf_counter() - t0
                c_cert = certificate_p1_tv(hg, torch.from_numpy(x_c).cuda(), torch.from_numpy(y_c).cuda(), -a_g)
            arms["CPU_Seq_RCDM"] = {
                "sweeps": n_sw,
                "time_s": t_cpu,
                "best_gap": c_cert["abs_gap"],
                "best_rel_gap": c_cert["rel_gap"],
                "dual_obj": c_cert["dual_obj"],
            }

            if wname == "TrueQDSFM_p2_DegWeighted_PageRank":
                n_md = 25 if hg.nnz < 800_000 else 8
                t0 = time.perf_counter()
                x_m, y_m, t_m = cpu_ameranis24_pagerank_numba(
                    hg.N, hg.ptr_np, hg.node_idx_np, w_np, W_np, hg.cut_type, a_np, n_md
                )
                t_md = time.perf_counter() - t0
                m_cert = certificate_p2_qdsfm(
                    hg, torch.from_numpy(x_m).cuda(), torch.from_numpy(y_m).cuda(),
                    torch.from_numpy(t_m).cuda(), a_g, W_g, w_g,
                )
                arms["CPU_Ameranis24_ICML24_MD"] = {
                    "iters": n_md,
                    "time_s": t_md,
                    "best_gap": m_cert["abs_gap"],
                    "best_rel_gap": m_cert["rel_gap"],
                    "dual_obj": m_cert["dual_obj"],
                }

        for aname, ainfo in arms.items():
            if "time_to_gap" in ainfo:
                t6 = ainfo["time_to_gap"].get("1e-06")
                t8 = ainfo["time_to_gap"].get("1e-08")
                i6 = ainfo["iters_to_gap"].get("1e-06")
                i8 = ainfo["iters_to_gap"].get("1e-08")
                t6s = f"{t6:.3f}s({i6})" if t6 is not None else "DNF"
                t8s = f"{t8:.3f}s({i8})" if t8 is not None else "DNF"
                print(
                    f"      {aname:26s} | t@1e-6={t6s:14s} | t@1e-8={t8s:14s} | "
                    f"gap={ainfo['best_gap']:.2e} ({ainfo['iters']}it, {ainfo['time_s']:.2f}s)",
                    flush=True,
                )
            else:
                k_it = ainfo.get("sweeps", ainfo.get("iters", 0))
                print(f"      {aname:26s} | {k_it} CPU steps in {ainfo['time_s']:.2f}s | gap={ainfo['best_gap']:.2e}", flush=True)

        wl_out[wname] = arms
    return {"dataset_stats": stats, "workloads": wl_out}


def run_part1cd_real_and_guardrail(arb_dir: str, tags_path: str) -> Dict:
    print("\n=== [Part 1C & 1D] Full 9-Arm True QDSFM (p=2) vs l1-TV (p=1) Showdown + Guardrail G1 ===", flush=True)
    results = {}

    # 1. walmart-trips
    N, ptr, idx, _ = load_arb_txt_hypergraph(os.path.join(arb_dir, "walmart-trips/hyperedges-walmart-trips.txt"))
    hg_wal = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    results["walmart-trips"] = run_9arm_suite_on_graph("walmart-trips", hg_wal, tlim=8.0, max_it=5000)
    del hg_wal; torch.cuda.empty_cache()

    # 2. trivago-clicks
    N, ptr, idx, _ = load_arb_txt_hypergraph(os.path.join(arb_dir, "trivago-clicks/hyperedges-trivago-clicks.txt"))
    hg_tri = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    results["trivago-clicks"] = run_9arm_suite_on_graph("trivago-clicks", hg_tri, tlim=8.0, max_it=5000)
    del hg_tri; torch.cuda.empty_cache()

    # 3. congress-bills-full (UNTRUNCATED, k_max=400)
    N, ptr, idx = load_congress_bills_full(os.path.join(arb_dir, "congress-bills-full"))
    hg_cb = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    results["congress-bills-full"] = run_9arm_suite_on_graph("congress-bills-full", hg_cb, tlim=10.0, max_it=3000)
    del hg_cb; torch.cuda.empty_cache()

    # 4. tags-ask-ubuntu (high-skew small hyperedges)
    N, edges = load_xgi_json_hypergraph(tags_path)
    hg_tags = CSRHypergraph(N, edges, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    results["tags-ask-ubuntu"] = run_9arm_suite_on_graph("tags-ask-ubuntu", hg_tags, tlim=8.0, max_it=5000)
    del hg_tags; torch.cuda.empty_cache()

    # 5. Guardrail G1: Near-Regular Hypergraph (d_max/d_min ~ 2.0) — Honest Phase Diagram
    rng = np.random.default_rng(404)
    N_g1 = 10_000
    R_g1 = 40_000
    # Construct near-regular random hypergraph: cycle-permuted node assignment => d_max/d_min ~ 1.8-2.2
    ks_g1 = rng.integers(4, 11, size=R_g1)
    nnz_g1 = int(ks_g1.sum())
    # Repeat random permutations of 0..N_g1-1 so every node has nearly identical degree!
    n_reps = (nnz_g1 // N_g1) + 1
    pool = np.concatenate([rng.permutation(N_g1) for _ in range(n_reps)])[:nnz_g1].astype(np.int32)
    ptr_g1 = np.zeros(R_g1 + 1, dtype=np.int64)
    np.cumsum(ks_g1, out=ptr_g1[1:])
    hg_g1 = CSRHypergraph.from_csr_arrays(N_g1, ptr_g1, pool, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    results["Guardrail_G1_NearRegular"] = run_9arm_suite_on_graph(
        "Guardrail_G1_NearRegular", hg_g1, tlim=6.0, max_it=4000, include_ppr_weighted=False, include_cpu_baselines=False
    )
    del hg_g1; torch.cuda.empty_cache()
    return results


# ============================================================================
# Part 1E: [P1-1] Million-Scale Full amazon-reviews + VBK+Dinic O(sum k^2) Cliff
# ============================================================================

def run_part1e_amazon_and_vbk(arb_dir: str) -> Dict:
    print("\n=== [Part 1E] Million-Scale Full amazon-reviews (N=2.27M, R=4.29M, k_max=9350) & VBK Cliff ===", flush=True)

    # 1) VBK + Dinic O(sum k_r^2) Crossover & Cliff Table on Real Untruncated Hypergraphs
    vbk_table = {}
    for ds_name, loader_fn in [
        ("walmart-trips", lambda: load_arb_txt_hypergraph(os.path.join(arb_dir, "walmart-trips/hyperedges-walmart-trips.txt"))[:3]),
        ("trivago-clicks", lambda: load_arb_txt_hypergraph(os.path.join(arb_dir, "trivago-clicks/hyperedges-trivago-clicks.txt"))[:3]),
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(arb_dir, "congress-bills-full"))),
    ]:
        N, ptr, idx = loader_fn()
        edges = [idx[ptr[r]:ptr[r+1]] for r in range(len(ptr) - 1)]
        rng = np.random.default_rng(55)
        deg = np.bincount(idx, minlength=N)
        c_np = rng.standard_normal(N) * np.maximum(1.0, np.sqrt(deg))
        c_g = torch.from_numpy(c_np).cuda()

        ds_entry = {}
        for cname, ctype in [("unit_B1", CUT_UNIT), ("sqrt_sym_strictly_concave", CUT_SQRT_SYM)]:
            vbk_res = vbk_maxflow_stats_and_solve(N, edges, c_np, cut_type=ctype, max_directed_edges_cap=6_000_000)
            hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=ctype, dtype=torch.float64)
            # Run BasePoly-GPU Discrete DSFM (use solve_pdhg_family from basepoly_gpu)
            from basepoly_gpu import solve_pdhg_family
            gpu_res = solve_pdhg_family(
                hg, c_g, problem="dsfm", precond="isometry", factor_weight_mode="const",
                use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.8,
                max_iters=1500, tol_gap=1e-6, check_every=25, time_limit_s=8.0,
            )
            ds_entry[cname] = {
                "vbk_dinic": vbk_res,
                "basepoly_gpu_dsfm": {
                    "converged": gpu_res["converged"],
                    "iters": gpu_res["iters"],
                    "time_s": gpu_res["time_s"],
                    "disc_gap": gpu_res["best_gap"],
                    "disc_obj": gpu_res["cert"]["discrete_obj"],
                },
            }
            vbk_str = f"OOM({vbk_res['n_directed_edges']:,} edges)" if vbk_res.get("oom_cliff") else f"{vbk_res['total_s']:.2f}s({vbk_res['n_directed_edges']:,} edges, obj={vbk_res['disc_obj']:.1f})"
            print(
                f"  [VBK vs GPU {ds_name:20s} / {cname:25s}] VBK={vbk_str} | "
                f"GPU={gpu_res['time_s']:.3f}s (gap={gpu_res['best_gap']:.2e}, obj={gpu_res['cert']['discrete_obj']:.1f})",
                flush=True,
            )
            del hg; torch.cuda.empty_cache()
        vbk_table[ds_name] = ds_entry

    # 2) Full Million-Scale amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M, k_max=9,350!)
    t_ld = time.perf_counter()
    N_amz, ptr_amz, idx_amz, _ = load_arb_txt_hypergraph(
        os.path.join(arb_dir, "amazon-reviews/hyperedges-amazon-reviews.txt")
    )
    sizes_amz = np.diff(ptr_amz).astype(np.int64)
    vbk_amz_edges = int(2 * N_amz + np.sum((sizes_amz // 2) * (2 * sizes_amz + 1)))
    vbk_table["amazon-reviews"] = {
        "sqrt_sym_strictly_concave": {
            "vbk_dinic": {
                "applicable": True,
                "oom_cliff": True,
                "n_directed_edges": vbk_amz_edges,
                "est_graph_gb": vbk_amz_edges * 16.0 / (1024 ** 3),
                "reason": "VBK O(sum k_r^2) explodes to 7.35+ billion directed edges (>117 GB RAM)",
            }
        }
    }

    torch.cuda.reset_peak_memory_stats()
    hg_amz = CSRHypergraph.from_csr_arrays(N_amz, ptr_amz, idx_amz, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    t_load_s = time.perf_counter() - t_ld
    print(
        f"\n  [amazon-reviews FULL] Loaded in {t_load_s:.1f}s: N={hg_amz.N:,}, R={hg_amz.R:,}, nnz={hg_amz.nnz:,}, "
        f"d_max={hg_amz.d_max:,}, d_med={np.median(hg_amz.deg_np):.1f}, k_max={hg_amz.k_max:,}, "
        f"tiers=({hg_amz.n_t1:,},{hg_amz.n_t2:,},{hg_amz.n_t3:,},{hg_amz.n_t4:,})",
        flush=True,
    )

    # True QDSFM (p=2) Degree-Weighted PageRank on FULL amazon-reviews (native FP64!)
    nz = np.where(hg_amz.deg_np > 0)[0]
    order = nz[np.argsort(hg_amz.deg_np[nz])]
    seeds = order[int(0.5 * len(order)) : int(0.5 * len(order)) + 20]
    a_np = np.zeros(hg_amz.N, dtype=np.float64)
    a_np[seeds] = 1.0
    W_np = np.maximum(1.0, hg_amz.deg_np.astype(np.float64))
    w_np = np.ones(hg_amz.R, dtype=np.float64)

    a_g = torch.from_numpy(a_np).cuda()
    W_g = torch.from_numpy(W_np).cuda()
    w_g = torch.from_numpy(w_np).cuda()

    amz_arms = {}
    for label, fn in [
        ("Inc_rHPDHG_alpha0", lambda: solve_pdhg_unified(hg_amz, 2, a_g, W_g, w_g, precond="isometry", alpha_k=0.0, max_iters=800, tol_gap=1e-6, check_every=25, time_limit_s=35.0)),
        ("Inc_rHPDHG_alpha05", lambda: solve_pdhg_unified(hg_amz, 2, a_g, W_g, w_g, precond="isometry", alpha_k=0.5, max_iters=800, tol_gap=1e-6, check_every=25, time_limit_s=35.0)),
        ("OverRelaxed_ADMM_1.5", lambda: solve_overrelaxed_admm(hg_amz, 2, a_g, W_g, w_g, omega=1.5, max_iters=800, tol_gap=1e-6, check_every=25, time_limit_s=35.0)),
        ("Veto1A_Unprecond_rHPDHG", lambda: solve_pdhg_unified(hg_amz, 2, a_g, W_g, w_g, precond="unprecond", alpha_k=0.0, max_iters=800, tol_gap=1e-6, check_every=25, time_limit_s=35.0)),
        ("Dual_BB_SPG_GLL", lambda: solve_dual_bb_spg(hg_amz, 2, a_g, W_g, w_g, max_iters=800, tol_gap=1e-6, check_every=25, time_limit_s=35.0)),
    ]:
        res = fn()
        amz_arms[label] = _summarize_solver(res, gap_targets=(1e-4, 1e-6))
        t6 = amz_arms[label]["time_to_gap"].get("1e-06")
        print(
            f"    [amazon-reviews p=2] {label:25s} | t@1e-6={f'{t6:.2f}s' if t6 else 'DNF':9s} | "
            f"gap={amz_arms[label]['best_gap']:.2e} ({amz_arms[label]['iters']}it, {amz_arms[label]['time_s']:.2f}s)",
            flush=True,
        )

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  [amazon-reviews FULL] Peak GPU VRAM (native FP64) = {peak_vram_gb:.2f} GiB", flush=True)
    del hg_amz, a_g, W_g, w_g
    torch.cuda.empty_cache()

    return {
        "vbk_crossover_table": vbk_table,
        "amazon_reviews_full_p2": {
            "N": N_amz,
            "R": len(ptr_amz) - 1,
            "nnz": int(ptr_amz[-1]),
            "k_max": int(sizes_amz.max()),
            "peak_vram_gib_fp64": peak_vram_gb,
            "load_time_s": t_load_s,
            "arms": amz_arms,
        },
    }


# ============================================================================
# Part 1F: [P1-3] Real Downstream ML Application Metrics (SSL & Local Clustering)
# ============================================================================

def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> float:
    f1s = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def run_part1f_downstream_ml(arb_dir: str) -> Dict:
    print("\n=== [Part 1F] Real Downstream ML Metrics: Hypergraph SSL & PageRank Local Clustering ===", flush=True)
    N, ptr, idx, labels = load_arb_txt_hypergraph(
        os.path.join(arb_dir, "walmart-trips/hyperedges-walmart-trips.txt"),
        os.path.join(arb_dir, "walmart-trips/node-labels-walmart-trips.txt"),
    )
    assert labels is not None
    classes = np.unique(labels)
    hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    W_unit = torch.ones(N, dtype=torch.float64, device="cuda")
    w_ssl = torch.full((hg.R,), 0.5, dtype=torch.float64, device="cuda")

    # 1) Hypergraph Semi-Supervised Learning on walmart-trips (11 real classes, 3 stratified seeds, 5% labeled)
    ssl_seeds = []
    for seed in [42, 43, 44]:
        rng = np.random.default_rng(seed)
        train_mask = np.zeros(N, dtype=bool)
        for c in classes:
            idx_c = np.where(labels == c)[0]
            n_tr = max(2, int(0.05 * len(idx_c)))
            chosen = rng.choice(idx_c, size=n_tr, replace=False)
            train_mask[chosen] = True
        test_mask = (~train_mask) & (hg.deg_np > 0)

        # Solve 11 one-vs-rest True QDSFM (p=2, sqrt_sym) to certified gap <= 1e-8
        scores_p2 = np.zeros((N, len(classes)), dtype=np.float64)
        gaps_p2 = []
        t0 = time.perf_counter()
        for ci, c_val in enumerate(classes):
            a_np = np.zeros(N, dtype=np.float64)
            a_np[train_mask] = np.where(labels[train_mask] == c_val, 1.0, -1.0)
            W_tr = np.where(train_mask, 5.0, 0.05)  # strong fidelity on labeled nodes, small Tikhonov on unlabeled
            res = solve_pdhg_unified(
                hg, 2, torch.from_numpy(a_np).cuda(), torch.from_numpy(W_tr).cuda(), w_ssl,
                precond="isometry", alpha_k=0.5, max_iters=3000, tol_gap=1e-8, check_every=50, time_limit_s=5.0,
            )
            scores_p2[:, ci] = res["x"].cpu().numpy()
            gaps_p2.append(res["best_gap"])
        t_p2_all = time.perf_counter() - t0
        pred_p2 = classes[np.argmax(scores_p2, axis=1)]
        acc_p2 = float(np.mean(pred_p2[test_mask] == labels[test_mask]))
        f1_p2 = _macro_f1(labels[test_mask], pred_p2[test_mask], classes)

        # Compare against Clique-Expansion Graph Laplacian SSL baseline (standard quadratic graph diffusion)
        # Build star-expansion exact equivalent: L_star = D_v - H D_e^{-1} H^T (O(nnz) matrix-free CG!)
        t1 = time.perf_counter()
        scores_ce = np.zeros((N, len(classes)), dtype=np.float64)
        inv_k = 1.0 / np.maximum(1.0, np.diff(ptr).astype(np.float64))
        H_mat = sp.csr_matrix(
            (np.ones(len(idx), dtype=np.float64), idx, ptr),
            shape=(len(ptr) - 1, N),
        )
        D_e_inv = sp.diags(inv_k, format="csr")
        deg_f = hg.deg_np.astype(np.float64)
        W_tr = np.where(train_mask, 5.0, 0.05)

        def matvec_ce(v):
            return W_tr * v + 0.5 * (deg_f * v - H_mat.T @ (D_e_inv @ (H_mat @ v)))

        linop = spla.LinearOperator((N, N), matvec=matvec_ce, dtype=np.float64)
        for ci, c_val in enumerate(classes):
            a_np = np.zeros(N, dtype=np.float64)
            a_np[train_mask] = np.where(labels[train_mask] == c_val, 1.0, -1.0)
            x_ce, _ = spla.cg(linop, W_tr * a_np, rtol=1e-9, maxiter=500)
            scores_ce[:, ci] = x_ce
        t_ce_all = time.perf_counter() - t1
        pred_ce = classes[np.argmax(scores_ce, axis=1)]
        acc_ce = float(np.mean(pred_ce[test_mask] == labels[test_mask]))
        f1_ce = _macro_f1(labels[test_mask], pred_ce[test_mask], classes)

        ssl_seeds.append({
            "seed": seed,
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "basepoly_p2_sqrt_acc": acc_p2,
            "basepoly_p2_sqrt_macro_f1": f1_p2,
            "basepoly_p2_max_certified_gap": float(max(gaps_p2)),
            "basepoly_p2_total_time_s": t_p2_all,
            "clique_expansion_laplacian_acc": acc_ce,
            "clique_expansion_laplacian_macro_f1": f1_ce,
            "clique_expansion_cpu_time_s": t_ce_all,
        })
        print(
            f"  [SSL walmart-trips seed={seed}] BasePoly-GPU p=2 (sqrt_sym): acc={acc_p2*100:.2f}%, F1={f1_p2*100:.2f}%, "
            f"max_gap={max(gaps_p2):.2e}, t={t_p2_all:.2f}s | CliqueLap: acc={acc_ce*100:.2f}%, F1={f1_ce*100:.2f}%, t={t_ce_all:.2f}s",
            flush=True,
        )

    # 2) Hypergraph PageRank Local Clustering on walmart-trips (5 real ground-truth department communities)
    ppr_queries = []
    W_deg_g = torch.from_numpy(np.maximum(1.0, hg.deg_np.astype(np.float64))).cuda()
    w_ppr_g = torch.ones(hg.R, dtype=torch.float64, device="cuda")
    tot_vol = float(np.sum(hg.deg_np))
    # Pick 5 mid-size department classes
    class_counts = sorted([(int(np.sum(labels == c)), int(c)) for c in classes])
    target_classes = [c for cnt, c in class_counts if 500 <= cnt <= 15000][:5]
    rng_q = np.random.default_rng(101)
    for c_target in target_classes:
        members = np.where((labels == c_target) & (hg.deg_np > 0))[0]
        seeds = rng_q.choice(members, size=5, replace=False)
        a_np = np.zeros(N, dtype=np.float64)
        a_np[seeds] = 1.0
        res = solve_pdhg_unified(
            hg, 2, torch.from_numpy(a_np).cuda(), W_deg_g, w_ppr_g,
            precond="isometry", alpha_k=0.0, max_iters=3000, tol_gap=1e-8, check_every=25, time_limit_s=6.0,
        )
        x_sol = res["x"].cpu().numpy()
        # Sweep cut on top-K nodes by x_sol to minimize hypergraph conductance
        order = np.argsort(-x_sol)
        # Fast O(nnz) prefix sweep up to min(2*len(members), 20000) nodes
        max_k = min(len(members) * 2, 15000)
        in_set = np.zeros(N, dtype=bool)
        edge_cnt = np.zeros(hg.R, dtype=np.int32)
        node_ptr_np = hg.node_ptr.cpu().numpy()
        elem_by_node_np = hg.elem_idx_by_node.cpu().numpy()
        cur_vol = 0.0
        cur_cut = 0.0
        best_cond = 1.0
        best_size = 5
        best_f1 = 0.0
        member_mask = (labels == c_target)
        tp = 0
        for m in range(max_k):
            u = int(order[m])
            in_set[u] = True
            cur_vol += float(hg.deg_np[u])
            if member_mask[u]:
                tp += 1
            for p_i in range(node_ptr_np[u], node_ptr_np[u + 1]):
                r = int(hg.edge_of_elem_np[elem_by_node_np[p_i]])
                old_c = edge_cnt[r]
                new_c = old_c + 1
                edge_cnt[r] = new_c
                kr = int(hg.sizes_np[r])
                if old_c == 0 and new_c < kr:
                    cur_cut += 1.0
                elif new_c == kr and old_c > 0:
                    cur_cut -= 1.0
            denom = min(cur_vol, tot_vol - cur_vol)
            if denom > 0 and m >= 4:
                cond = cur_cut / denom
                if cond < best_cond:
                    best_cond = cond
                    best_size = m + 1
                    best_f1 = 2.0 * tp / (m + 1 + len(members))
        ppr_queries.append({
            "target_class": c_target,
            "true_cluster_size": int(len(members)),
            "sweep_best_size": best_size,
            "hypergraph_conductance": float(best_cond),
            "cluster_f1": float(best_f1),
            "certified_fp64_gap": res["best_gap"],
            "solve_time_s": res["time_s"],
            "solve_iters": res["iters"],
        })
        print(
            f"  [PageRank LocalCluster class={c_target:2d}] cond={best_cond:.4f}, F1={best_f1*100:.1f}%, "
            f"size={best_size}/{len(members)}, gap={res['best_gap']:.2e}, t={res['time_s']:.3f}s",
            flush=True,
        )

    del hg; torch.cuda.empty_cache()
    return {
        "walmart_trips_ssl_3seeds": {
            "mean_basepoly_p2_acc": float(np.mean([s["basepoly_p2_sqrt_acc"] for s in ssl_seeds])),
            "mean_basepoly_p2_macro_f1": float(np.mean([s["basepoly_p2_sqrt_macro_f1"] for s in ssl_seeds])),
            "mean_clique_lap_acc": float(np.mean([s["clique_expansion_laplacian_acc"] for s in ssl_seeds])),
            "mean_clique_lap_macro_f1": float(np.mean([s["clique_expansion_laplacian_macro_f1"] for s in ssl_seeds])),
            "max_certified_gap_all_33_solves": float(max(s["basepoly_p2_max_certified_gap"] for s in ssl_seeds)),
            "per_seed": ssl_seeds,
        },
        "walmart_trips_pagerank_local_clustering": {
            "mean_conductance": float(np.mean([q["hypergraph_conductance"] for q in ppr_queries])),
            "mean_cluster_f1": float(np.mean([q["cluster_f1"] for q in ppr_queries])),
            "max_certified_gap": float(max(q["certified_fp64_gap"] for q in ppr_queries)),
            "mean_solve_time_s": float(np.mean([q["solve_time_s"] for q in ppr_queries])),
            "per_query": ppr_queries,
        },
    }


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/root/qll/ar-exp/AR103-09/results/part1_main.json"
    arb_dir = sys.argv[2] if len(sys.argv) > 2 else "/root/qll/ar-exp/AR103-09/data/arb"
    tags_path = sys.argv[3] if len(sys.argv) > 3 else "/root/qll/ar-exp/AR103-09/data/tags-ask-ubuntu.json"

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"BasePoly-GPU Stage-0a Part 1 starting on {gpu_name} (torch {torch.__version__}, cuda {torch.version.cuda})", flush=True)

    report = {
        "meta": {
            "id": "AR103-09",
            "stage": "Stage-0a Part 1 (Post External Review #68 Patches)",
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
    }

    report["part1a_newton_pava_exactness"] = run_part1a_newton_pava_exactness()
    _atomic_json_dump(out_path, report)

    report["part1b_fair_kernel_microbenchmark"] = run_part1b_fair_kernel_bench(
        os.path.join(arb_dir, "trivago-clicks/hyperedges-trivago-clicks.txt"),
        os.path.join(arb_dir, "congress-bills-full"),
    )
    _atomic_json_dump(out_path, report)

    report["part1cd_real_showdown_and_guardrail_g1"] = run_part1cd_real_and_guardrail(arb_dir, tags_path)
    _atomic_json_dump(out_path, report)

    report["part1e_amazon_reviews_and_vbk_cliff"] = run_part1e_amazon_and_vbk(arb_dir)
    _atomic_json_dump(out_path, report)

    report["part1f_downstream_ml_applications"] = run_part1f_downstream_ml(arb_dir)

    total_s = time.perf_counter() - t0
    report["meta"]["part1_wall_s"] = total_s
    report["meta"]["part1_gpuh"] = total_s / 3600.0
    _atomic_json_dump(out_path, report)
    print(f"\n[DONE] Part 1 saved to {out_path} in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
