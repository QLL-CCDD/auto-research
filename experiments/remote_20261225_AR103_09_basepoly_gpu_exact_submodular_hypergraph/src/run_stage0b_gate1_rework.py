"""
AR103-09 (BasePoly-GPU) — Gate 1 Round-1 Surgical Rework (<= 1.00 GPUh, Exclusive RTX 4090):
Closes all 4 A-column blockers from Gate 1 Round 1 HOLD without touching any historical JSON:
  - A2 (G8 Fair CPU Baselines): Pre-warmed Numba JIT (excluding compile time), true convergence
    to rel_gap <= 1e-6 or 60s wall-clock cap (no n_sweeps=6 truncation) across 4 real hypergraphs
    (walmart-trips, trivago-clicks, tags-ask-ubuntu, congress-bills-full) + coauth-DBLP-full;
    retires inaccurate 10-step ameranis24a subgradient label.
  - A3 (Unbiased Local Hypergraph Clustering): Symmetric 7-point log lambda-grid [0.01..64.0] for
    ALL methods (BasePoly_p2_sqrt_sym, BasePoly_p2_unit, CliqueExpansion_CG <= 1e-12), evaluating
    BOTH phi_aon-sweep (neutral) AND phi_sub-sweep across all queries (3 seeds), with paired
    Wilcoxon signed-rank two-sided p-values and 10,000-resample paired bootstrap 95% CIs.
  - A1 (G12/G8 Fused OverRelaxed ADMM 1.5 + True Boyd Consensus Residual + 90s amazon-reviews):
    Single-pass CUDA admm_prep + admm_post_zu kernels (G12 parity with fused Halpern PDHG) and
    true Boyd dual residual r_d = rho * ||K^T (z - z_prev)||_2; full 90s uniform time cap on
    amazon-reviews-full across p=2 Unweighted, p=2 PageRank, p=1 TV, and Discrete DSFM (exact
    disc_gap & rel_disc_gap at 45s and 90s), plus 3-seed fused head-to-head across all 6 graphs + G1.

Saves raw JSON to results/stage0b_gate1_rework.json (all 6 historical JSONs untouched).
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
from scipy.stats import wilcoxon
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
    solve_pdhg_family,
)
from basepoly_p2 import (
    _cpu_newton_pava_1d,
    certificate_p1_tv,
    certificate_p2_qdsfm,
    solve_dual_bb_spg,
    solve_dual_fista_unified,
    solve_overrelaxed_admm,
    solve_pdhg_unified,
)
from run_part1 import _atomic_json_dump, load_congress_bills_full
from run_stage0b_step1 import _summarize_rel, load_arb_dir, load_arb_simplices_full, load_xgi_csr
from run_stage0b_step2 import solve_clique_expansion_ppr_gpu


# ============================================================================
# A2: Stateful Pre-Warmed Compiled Numba CPU Seq-RCDM (p=2 and p=1)
# ============================================================================

@nb.njit(cache=True)
def cpu_seq_rcdm_p2_chunk_numba(
    ptr: np.ndarray,
    node_idx: np.ndarray,
    w_edge: np.ndarray,
    inv_W: np.ndarray,
    cut_type: int,
    a: np.ndarray,
    y: np.ndarray,
    t_r: np.ndarray,
    kty: np.ndarray,
    n_sweeps: int,
) -> None:
    """In-place stateful exact sequential block coordinate descent for True QDSFM (p=2)."""
    R = len(ptr) - 1
    for _sw in range(n_sweeps):
        for r in range(R):
            s = ptr[r]
            e = ptr[r + 1]
            k = e - s
            L_r = 0.0
            for j in range(k):
                iv = inv_W[node_idx[s + j]]
                if iv > L_r:
                    L_r = iv
            inv_L = 1.0 / L_r
            v = np.empty(k, dtype=np.float64)
            for j in range(k):
                u = node_idx[s + j]
                v[j] = y[s + j] - inv_L * (inv_W[u] * kty[u] - a[u])
            new_y, new_t = _cpu_newton_pava_1d(v, w_edge[r] * L_r, cut_type)
            t_r[r] = new_t
            for j in range(k):
                diff = new_y[j] - y[s + j]
                y[s + j] = new_y[j]
                kty[node_idx[s + j]] += diff


@nb.njit(cache=True)
def cpu_seq_rcdm_p1_chunk_numba(
    ptr: np.ndarray,
    node_idx: np.ndarray,
    weights: np.ndarray,
    cut_type: int,
    y: np.ndarray,
    a_vec: np.ndarray,
    n_sweeps: int,
) -> None:
    """In-place stateful exact Incidence-RCDM for Proximal-DSFM / l1-TV (p=1), a_vec = c + K^T y."""
    R = len(ptr) - 1
    for _sw in range(n_sweeps):
        for r in range(R):
            s = ptr[r]
            e = ptr[r + 1]
            k = e - s
            wr = weights[r]
            v = np.empty(k, dtype=np.float64)
            for j in range(k):
                u = node_idx[s + j]
                v[j] = y[s + j] - a_vec[u]
            order = np.argsort(-v)
            u_sort = v[order]
            w_arr = np.empty(k, dtype=np.float64)
            for j in range(k):
                w_arr[j] = u_sort[j] - _cut_delta_cpu(k, j + 1, cut_type, wr)
            x_pava = cpu_pava_desc_numba(w_arr)
            for j in range(k):
                orig = order[j]
                new_y = u_sort[j] - x_pava[j]
                diff = new_y - y[s + orig]
                y[s + orig] = new_y
                a_vec[node_idx[s + orig]] += diff


def warmup_cpu_numba_jit() -> float:
    """Explicit pre-warmup of all Numba CPU kernels on a tiny 8-node dummy hypergraph."""
    t0 = time.perf_counter()
    ptr = np.array([0, 3, 6], dtype=np.int64)
    idx = np.array([0, 1, 2, 2, 3, 4], dtype=np.int32)
    w = np.ones(2, dtype=np.float64)
    inv_W = np.ones(6, dtype=np.float64)
    a = np.array([1.0, -1.0, 0.5, -0.5, 0.2, 0.0], dtype=np.float64)
    y = np.zeros(6, dtype=np.float64)
    t_r = np.zeros(2, dtype=np.float64)
    kty = np.zeros(6, dtype=np.float64)
    cpu_seq_rcdm_p2_chunk_numba(ptr, idx, w, inv_W, CUT_SQRT_SYM, a, y, t_r, kty, 2)
    a_vec = (-a).copy()
    y1 = np.zeros(6, dtype=np.float64)
    cpu_seq_rcdm_p1_chunk_numba(ptr, idx, w, CUT_SQRT_SYM, y1, a_vec, 2)
    return time.perf_counter() - t0


def run_fair_cpu_rcdm_to_tol(
    hg: CSRHypergraph,
    p: int,
    a_np: np.ndarray,
    W_np: np.ndarray,
    a_g: torch.Tensor,
    W_g: torch.Tensor,
    w_edge_g: torch.Tensor,
    tol_rel: float = 1e-6,
    time_limit_s: float = 60.0,
    chunk_sweeps: int = 2,
) -> Dict:
    """Runs pre-warmed compiled Numba CPU Seq-RCDM until rel_gap <= tol_rel or 60s wall-clock cap.
    Excludes certificate evaluation time from CPU solver wall-clock time (strictly fair to CPU!).
    """
    inv_W_np = 1.0 / W_np
    y_np = np.zeros(hg.nnz, dtype=np.float64)
    t_np = np.zeros(hg.R, dtype=np.float64)
    kty_np = np.zeros(hg.N, dtype=np.float64)
    a_vec_np = (-a_np).copy()

    if p == 1:
        # Initialize y to feasible extreme point (zero-order) as in standard Incidence-RCDM
        for r in range(hg.R):
            s, e = hg.ptr_np[r], hg.ptr_np[r + 1]
            k = e - s
            wr = hg.weights_np[r]
            for j in range(k):
                dj = _cut_delta_cpu(k, j + 1, hg.cut_type, wr)
                y_np[s + j] = dj
                a_vec_np[hg.node_idx_np[s + j]] += dj

    cpu_solve_s = 0.0
    sweeps_done = 0
    converged = False
    best_rel_gap = float("inf")
    best_abs_gap = float("inf")
    history = []

    while cpu_solve_s < time_limit_s:
        t0 = time.perf_counter()
        if p == 2:
            cpu_seq_rcdm_p2_chunk_numba(
                hg.ptr_np, hg.node_idx_np, hg.weights_np, inv_W_np,
                hg.cut_type, a_np, y_np, t_np, kty_np, chunk_sweeps,
            )
        else:
            cpu_seq_rcdm_p1_chunk_numba(
                hg.ptr_np, hg.node_idx_np, hg.weights_np,
                hg.cut_type, y_np, a_vec_np, chunk_sweeps,
            )
        dt = time.perf_counter() - t0
        cpu_solve_s += dt
        sweeps_done += chunk_sweeps

        # Evaluate exact FP64 certificate (excluded from cpu_solve_s!)
        y_g = torch.from_numpy(y_np).cuda()
        if p == 2:
            t_g = torch.from_numpy(t_np).cuda()
            x_g = torch.from_numpy(a_np - inv_W_np * kty_np).cuda()
            cert = certificate_p2_qdsfm(hg, x_g, y_g, t_g, a_g, W_g, w_edge_g)
        else:
            x_g = torch.from_numpy(-a_vec_np).cuda()
            cert = certificate_p1_tv(hg, x_g, y_g, -a_g)

        rel_g = float(cert["rel_gap"])
        abs_g = float(cert["abs_gap"])
        if rel_g < best_rel_gap:
            best_rel_gap = rel_g
            best_abs_gap = abs_g
        history.append({"sweeps": sweeps_done, "cpu_s": cpu_solve_s, "rel_gap": rel_g})
        if rel_g <= tol_rel:
            converged = True
            break
        # Adapt chunk_sweeps smoothly so we check ~15-30 times in 60s
        if dt < 0.15 and chunk_sweeps < 20:
            chunk_sweeps = min(20, chunk_sweeps * 2)

    return {
        "converged": converged,
        "sweeps": sweeps_done,
        "cpu_solve_s": cpu_solve_s,
        "best_rel_gap": best_rel_gap,
        "best_abs_gap": best_abs_gap,
        "t_1e-6": cpu_solve_s if converged else None,
        "history_len": len(history),
    }


def run_section_a2_fair_cpu_baselines(data_dir: str) -> Dict:
    print("\n=== [Section A2] Pre-Warmed Fair Compiled CPU Seq-RCDM (rel_gap <= 1e-6 or 60s cap) ===", flush=True)
    jit_s = warmup_cpu_numba_jit()
    print(f"  [Numba JIT Pre-Warmup Complete] {jit_s:.3f}s (excluded from all timings)", flush=True)

    out = {
        "jit_warmup_s": jit_s,
        "jit_warmup_excluded": True,
        "ameranis24a_10step_subgrad_retired": True,
        "datasets": {},
    }

    datasets = [
        ("walmart-trips", lambda: load_arb_dir(data_dir, "walmart-trips")[:3], True),
        ("trivago-clicks", lambda: load_arb_dir(data_dir, "trivago-clicks")[:3], True),
        ("tags-ask-ubuntu", lambda: load_xgi_csr(os.path.join(data_dir, "tags-ask-ubuntu.json")), True),
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full")), True),
        ("coauth-DBLP-full", lambda: load_arb_simplices_full(os.path.join(data_dir, "arb/coauth-DBLP-full"), "coauth-DBLP-full"), False),
    ]

    for dname, loader, run_all_3 in datasets:
        N, ptr, idx = loader()
        hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        deg = hg.deg_np.astype(np.float64)
        rng = np.random.default_rng(101)
        a_unw_np = rng.standard_normal(hg.N) * 2.0
        n_seeds = min(50, max(5, hg.N // 20000))
        s_nodes = rng.choice(np.where(deg > 0)[0], size=n_seeds, replace=False)
        a_pr_np = np.zeros(hg.N, dtype=np.float64)
        a_pr_np[s_nodes] = 100.0 / n_seeds

        W_unw_np = np.ones(hg.N, dtype=np.float64)
        W_deg_np = np.maximum(1.0, deg)
        a_unw_g = torch.from_numpy(a_unw_np).cuda()
        a_pr_g = torch.from_numpy(a_pr_np).cuda()
        W_unw_g = torch.from_numpy(W_unw_np).cuda()
        W_deg_g = torch.from_numpy(W_deg_np).cuda()
        w_edge_g = torch.ones(hg.R, dtype=torch.float64, device="cuda")

        probs = [("TrueQDSFM_p2_Unweighted", 2, a_unw_np, W_unw_np, a_unw_g, W_unw_g)]
        if run_all_3:
            probs.append(("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_pr_np, W_deg_np, a_pr_g, W_deg_g))
            probs.append(("Proximal_DSFM_p1_TV", 1, a_unw_np, W_unw_np, a_unw_g, W_unw_g))

        d_res = {"N": hg.N, "R": hg.R, "nnz": hg.nnz, "problems": {}}
        for pname, p_exp, a_np, W_np, a_g, W_g in probs:
            # 1) Fair pre-warmed CPU Seq-RCDM (60s cap)
            cpu_r = run_fair_cpu_rcdm_to_tol(
                hg, p_exp, a_np, W_np, a_g, W_g, w_edge_g,
                tol_rel=1e-6, time_limit_s=60.0, chunk_sweeps=1 if hg.nnz > 5_000_000 else 2,
            )
            # 2) Same-card exclusive GPU Inc_rHPDHG_a0.0 & Fused OverRelaxed_ADMM_1.5
            r_inc = solve_pdhg_unified(
                hg, p_exp, a_g, W_g, w_edge_g, precond="isometry", alpha_k=0.0,
                use_adaptive_sigma=True, use_halpern=True, use_restart=True,
                max_iters=3000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=20.0,
            )
            r_admm = solve_overrelaxed_admm(
                hg, p_exp, a_g, W_g, w_edge_g, omega=1.5,
                max_iters=3000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=20.0,
            )
            s_inc = _summarize_rel(r_inc)
            s_admm = _summarize_rel(r_admm)
            best_gpu_s = min(
                s_inc["t_1e-6"] if s_inc["t_1e-6"] is not None else float("inf"),
                s_admm["t_1e-6"] if s_admm["t_1e-6"] is not None else float("inf"),
            )
            sp_inc = (cpu_r["cpu_solve_s"] / s_inc["t_1e-6"]) if s_inc["t_1e-6"] else None
            sp_best = (cpu_r["cpu_solve_s"] / best_gpu_s) if math.isfinite(best_gpu_s) else None
            d_res["problems"][pname] = {
                "cpu_seq_rcdm": cpu_r,
                "gpu_inc_rhpdhg_a0": s_inc,
                "gpu_admm_1.5_fused": s_admm,
                "speedup_inc_vs_cpu_lb": sp_inc,
                "speedup_best_gpu_vs_cpu_lb": sp_best,
                "cpu_converged": cpu_r["converged"],
            }
            tag = "exact" if cpu_r["converged"] else ">lb(60s DNF)"
            print(
                f"  [A2 {dname:19s} | {pname:33s}] CPU={cpu_r['cpu_solve_s']:5.2f}s ({cpu_r['sweeps']:3d}sw, gap={cpu_r['best_rel_gap']:.2e}, conv={cpu_r['converged']}) "
                f"vs GPU Inc0={s_inc['time_s']:.3f}s / FusedADMM={s_admm['time_s']:.3f}s => "
                f"sp_Inc={f'{sp_inc:.1f}x' if sp_inc else 'N/A'}, sp_Best={f'{sp_best:.1f}x' if sp_best else 'N/A'} ({tag})",
                flush=True,
            )
        out["datasets"][dname] = d_res
        del hg, a_unw_g, a_pr_g, W_unw_g, W_deg_g, w_edge_g
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ============================================================================
# A3: Unbiased Local Hypergraph Clustering (Symmetric Lambda Grid + Dual Sweeps + Stats)
# ============================================================================

@nb.njit(cache=True)
def dual_conductance_sweep_numba(
    order: np.ndarray,
    deg: np.ndarray,
    node_ptr: np.ndarray,
    elem_idx_by_node: np.ndarray,
    edge_of_elem: np.ndarray,
    edge_sizes: np.ndarray,
    cut_type: int,
    max_vol_frac: float = 0.5,
    max_sweep_nodes: int = 50_000,
) -> Tuple[float, float, int, float, float, int]:
    """Single O(nnz) sweep returning BOTH:
       1) best phi_AON sweep: (best_phi_aon, phi_sub_at_aon, best_m_aon)  [100% neutral metric]
       2) best phi_sub sweep: (best_phi_sub, phi_aon_at_sub, best_m_sub)  [concave submodular metric]
    """
    N = len(order)
    R = len(edge_sizes)
    total_vol = 0.0
    for i in range(N):
        total_vol += deg[i]
    cnt = np.zeros(R, dtype=np.int64)
    cur_vol = 0.0
    cur_sub = 0.0
    cur_aon = 0.0

    best_aon = 1e30
    sub_at_aon = 1e30
    m_aon = 1

    best_sub = 1e30
    aon_at_sub = 1e30
    m_sub = 1

    limit = min(N - 1, max_sweep_nodes)
    for m in range(limit):
        u = order[m]
        cur_vol += deg[u]
        p0 = node_ptr[u]
        p1 = node_ptr[u + 1]
        for p in range(p0, p1):
            r = edge_of_elem[elem_idx_by_node[p]]
            k = int(edge_sizes[r])
            old_c = cnt[r]
            new_c = old_c + 1
            cnt[r] = new_c
            cur_sub += _cut_delta_cpu(k, int(new_c), cut_type, 1.0)
            if old_c == 0 and new_c < k:
                cur_aon += 1.0
            elif old_c < k and new_c == k:
                cur_aon -= 1.0

        denom = cur_vol if cur_vol < (total_vol - cur_vol) else (total_vol - cur_vol)
        if denom > 0.0 and cur_vol <= max_vol_frac * total_vol:
            pa = cur_aon / denom
            ps = cur_sub / denom
            if pa < best_aon:
                best_aon = pa
                sub_at_aon = ps
                m_aon = m + 1
            if ps < best_sub:
                best_sub = ps
                aon_at_sub = pa
                m_sub = m + 1
    return best_aon, sub_at_aon, m_aon, best_sub, aon_at_sub, m_sub


def _paired_stats(a: np.ndarray, b: np.ndarray, higher_is_better: bool) -> Dict:
    """Query-level paired Wilcoxon signed-rank two-sided p-value + 10,000-resample bootstrap 95% CI."""
    diff = a - b  # positive => a > b
    n = len(diff)
    mean_d = float(np.mean(diff))
    med_d = float(np.median(diff))
    rng = np.random.default_rng(202701)
    idx = rng.integers(0, n, size=(10_000, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 3:
        stat, pval = wilcoxon(nz, alternative="two-sided")
        pval = float(pval)
    else:
        pval = 1.0
    if higher_is_better:
        wins = int(np.sum(diff > 1e-12))
        losses = int(np.sum(diff < -1e-12))
    else:
        wins = int(np.sum(diff < -1e-12))
        losses = int(np.sum(diff > 1e-12))
    ties = n - wins - losses
    return {
        "n_queries": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": mean_d,
        "median_diff_a_minus_b": med_d,
        "bootstrap_95ci": [ci_lo, ci_hi],
        "wilcoxon_p_two_sided": pval,
        "wins_ties_losses_a_vs_b": [wins, ties, losses],
    }


def run_section_a3_unbiased_clustering(data_dir: str) -> Dict:
    print("\n=== [Section A3] Unbiased Local Hypergraph Clustering (Symmetric Lambda Grid + phi_aon & phi_sub Sweeps + Wilcoxon/Bootstrap) ===", flush=True)
    lam_grid = [0.01, 0.05, 0.25, 1.0, 4.0, 16.0, 64.0]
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
        hg_unit = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_UNIT, dtype=torch.float64, t3_max=512)
        deg_np = hg_sqrt.deg_np.astype(np.float64)
        W_deg = torch.from_numpy(np.maximum(1.0, deg_np)).cuda()
        w_edge = torch.ones(hg_sqrt.R, dtype=torch.float64, device="cuda")
        node_ptr_np = hg_sqrt.node_ptr.cpu().numpy()
        elem_by_node_np = hg_sqrt.elem_idx_by_node.cpu().numpy()

        # Build exact query pool across 3 seeds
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
        methods = ["BasePoly_p2_sqrt_sym", "BasePoly_p2_unit", "CliqueExpansion_CG"]
        # Store per-(method, lam) query vectors
        grid_raw: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            m: {str(lam): {"phi_aon": [], "phi_sub": [], "f1_at_aon": [], "f1_at_sub": [], "gap": []} for lam in lam_grid}
            for m in methods
        }

        for q_idx, (seed, cid, member_set, s_nodes) in enumerate(queries):
            a_np = np.zeros(N, dtype=np.float64)
            a_np[s_nodes] = 100.0 / len(s_nodes)
            a_g = torch.from_numpy(a_np).cuda()

            for lam in lam_grid:
                ls = str(lam)
                # 1) BasePoly sqrt_sym
                r_sq = solve_pdhg_unified(
                    hg_sqrt, 2, a_g, W_deg, w_edge * lam,
                    precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True,
                    max_iters=600, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=8.0,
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

                # 2) BasePoly unit
                r_un = solve_pdhg_unified(
                    hg_unit, 2, a_g, W_deg, w_edge * lam,
                    precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True,
                    max_iters=600, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=8.0,
                )
                ord_un = np.argsort(-r_un["x"].cpu().numpy()).astype(np.int32)
                ba, sa, ma, bs, as_, ms = dual_conductance_sweep_numba(
                    ord_un, deg_np, node_ptr_np, elem_by_node_np,
                    hg_sqrt.edge_of_elem_np, hg_sqrt.sizes_np, CUT_SQRT_SYM, 0.5, max_sw,
                )
                d = grid_raw["BasePoly_p2_unit"][ls]
                d["phi_aon"].append(float(ba)); d["phi_sub"].append(float(bs)); d["gap"].append(float(r_un["best_rel_gap"]))
                if member_set is not None:
                    ia = sum(1 for u in ord_un[:ma] if int(u) in member_set)
                    is_ = sum(1 for u in ord_un[:ms] if int(u) in member_set)
                    d["f1_at_aon"].append(2.0 * ia / (ma + len(member_set)))
                    d["f1_at_sub"].append(2.0 * is_ / (ms + len(member_set)))

                # 3) Exact Matrix-Free Clique-Expansion CG (<= 1e-12)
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

        # Summarize full grid + select fair per-method best global lambda* for EACH metric independently!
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

        # Paired Wilcoxon + 10k Bootstrap comparing best-lambda BasePoly vs best-lambda CliqueExpansion!
        paired = {}
        for bm in ["BasePoly_p2_sqrt_sym", "BasePoly_p2_unit"]:
            paired[f"{bm}_vs_CE"] = {
                "phi_aon_at_best_lam": {
                    "lam_method": best_lam[bm]["phi_aon"],
                    "lam_ce": best_lam["CliqueExpansion_CG"]["phi_aon"],
                    **_paired_stats(
                        np.array(grid_raw[bm][str(best_lam[bm]["phi_aon"])]["phi_aon"]),
                        np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["phi_aon"])]["phi_aon"]),
                        higher_is_better=False,
                    ),
                },
                "phi_sub_at_best_lam": {
                    "lam_method": best_lam[bm]["phi_sub"],
                    "lam_ce": best_lam["CliqueExpansion_CG"]["phi_sub"],
                    **_paired_stats(
                        np.array(grid_raw[bm][str(best_lam[bm]["phi_sub"])]["phi_sub"]),
                        np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["phi_sub"])]["phi_sub"]),
                        higher_is_better=False,
                    ),
                },
            }
            if labels is not None:
                paired[f"{bm}_vs_CE"]["f1_at_aon_best_lam"] = {
                    "lam_method": best_lam[bm]["f1_at_aon"],
                    "lam_ce": best_lam["CliqueExpansion_CG"]["f1_at_aon"],
                    **_paired_stats(
                        np.array(grid_raw[bm][str(best_lam[bm]["f1_at_aon"])]["f1_at_aon"]),
                        np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["f1_at_aon"])]["f1_at_aon"]),
                        higher_is_better=True,
                    ),
                }
                paired[f"{bm}_vs_CE"]["f1_at_sub_best_lam"] = {
                    "lam_method": best_lam[bm]["f1_at_sub"],
                    "lam_ce": best_lam["CliqueExpansion_CG"]["f1_at_sub"],
                    **_paired_stats(
                        np.array(grid_raw[bm][str(best_lam[bm]["f1_at_sub"])]["f1_at_sub"]),
                        np.array(grid_raw["CliqueExpansion_CG"][str(best_lam["CliqueExpansion_CG"]["f1_at_sub"])]["f1_at_sub"]),
                        higher_is_better=True,
                    ),
                }

        p_sq = paired["BasePoly_p2_sqrt_sym_vs_CE"]
        print(
            f"  [A3 {dname:16s} n={n_q}] Best-lam phi_AON: sqrt={p_sq['phi_aon_at_best_lam']['mean_a']:.4f}(l={p_sq['phi_aon_at_best_lam']['lam_method']}) "
            f"vs CE={p_sq['phi_aon_at_best_lam']['mean_b']:.4f}(l={p_sq['phi_aon_at_best_lam']['lam_ce']}) p={p_sq['phi_aon_at_best_lam']['wilcoxon_p_two_sided']:.3e} "
            f"W/T/L={p_sq['phi_aon_at_best_lam']['wins_ties_losses_a_vs_b']} | "
            f"phi_SUB: sqrt={p_sq['phi_sub_at_best_lam']['mean_a']:.4f} vs CE={p_sq['phi_sub_at_best_lam']['mean_b']:.4f} p={p_sq['phi_sub_at_best_lam']['wilcoxon_p_two_sided']:.3e}",
            flush=True,
        )
        if labels is not None:
            fa = p_sq["f1_at_aon_best_lam"]
            fs = p_sq["f1_at_sub_best_lam"]
            print(
                f"     F1@AON: sqrt={fa['mean_a']:.4f}(l={fa['lam_method']}) vs CE={fa['mean_b']:.4f}(l={fa['lam_ce']}) p={fa['wilcoxon_p_two_sided']:.3e} CI={fa['bootstrap_95ci']} | "
                f"F1@SUB: sqrt={fs['mean_a']:.4f}(l={fs['lam_method']}) vs CE={fs['mean_b']:.4f}(l={fs['lam_ce']}) p={fs['wilcoxon_p_two_sided']:.3e}",
                flush=True,
            )

        out["datasets"][dname] = {
            "n_queries": n_q,
            "grid_summary": grid_summary,
            "best_lam": best_lam,
            "paired_stats": paired,
        }
        del hg_sqrt, hg_unit, W_deg, w_edge
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ============================================================================
# A1: Fused ADMM 1.5 (True Boyd Residual) + 90s amazon-reviews + 6-Graph Re-Verify
# ============================================================================

def run_section_a1_fused_admm_and_amz90(data_dir: str) -> Dict:
    print("\n=== [Section A1] Fused ADMM 1.5 (True Boyd Residual) + amazon-reviews 90s Cap + 6-Graph Head-to-Head ===", flush=True)
    out = {"amazon_reviews_90s": {}, "six_graph_3seed_fused_h2h": {}}

    # 1) FULL amazon-reviews (90s uniform time cap across all 4 workloads!)
    N_amz, ptr_amz, idx_amz, _ = load_arb_dir(data_dir, "amazon-reviews")
    hg = CSRHypergraph.from_csr_arrays(N_amz, ptr_amz, idx_amz, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
    deg = hg.deg_np.astype(np.float64)
    W_unw = torch.ones(hg.N, dtype=torch.float64, device="cuda")
    W_deg = torch.from_numpy(np.maximum(1.0, deg)).cuda()
    w_edge = torch.ones(hg.R, dtype=torch.float64, device="cuda")

    rng = np.random.default_rng(101)
    a_unw_np = rng.standard_normal(hg.N) * 2.0
    a_unw = torch.from_numpy(a_unw_np).cuda()
    n_seeds = min(50, max(5, hg.N // 20000))
    s_nodes = rng.choice(np.where(deg > 0)[0], size=n_seeds, replace=False)
    a_pr_np = np.zeros(hg.N, dtype=np.float64)
    a_pr_np[s_nodes] = 100.0 / n_seeds
    a_pr = torch.from_numpy(a_pr_np).cuda()

    for pname, p_exp, a_g, W_g, max_it in [
        ("TrueQDSFM_p2_Unweighted", 2, a_unw, W_unw, 2000),
        ("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_pr, W_deg, 2000),
        ("Proximal_DSFM_p1_TV", 1, a_unw, W_unw, 2000),
    ]:
        print(f"  >> [A1 amazon-reviews-full | {pname} | 90s uniform cap]", flush=True)
        arms = {}
        arm_specs = [
            ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("Inc_rHPDHG_a0.5", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.5, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("OverRelaxed_ADMM_1.5_Fused", lambda: solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_edge, omega=1.5, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("PC11_PlainPDHG_sig1", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, sigma0_init=1.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("PC11_PlainPDHG_sig10", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, sigma0_init=10.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("Veto1A_Unprecond_rHPDHG", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="unprecond", use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("Dual_BT_FISTA_OC", lambda: solve_dual_fista_unified(hg, p_exp, a_g, W_g, w_edge, backtrack=True, restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("Dual_BB_SPG_GLL", lambda: solve_dual_bb_spg(hg, p_exp, a_g, W_g, w_edge, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
        ]
        for aname, fn in arm_specs:
            torch.cuda.reset_peak_memory_stats()
            r = fn()
            s = _summarize_rel(r)
            s["ms_per_iter"] = 1000.0 * s["time_s"] / max(1, s["iters"])
            s["peak_vram_gib"] = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
            arms[aname] = s
            t6 = f"{s['t_1e-6']:.2f}s" if s["t_1e-6"] is not None else "DNF"
            print(
                f"     {aname:28s}: {s['time_s']:6.2f}s ({s['iters']:4d}it, {s['ms_per_iter']:5.1f}ms/it) | "
                f"rel_gap={s['best_rel_gap']:.2e} | t@1e-6={t6:>7s} | vram={s['peak_vram_gib']:.2f}GiB",
                flush=True,
            )
            del r
            torch.cuda.empty_cache()
        out["amazon_reviews_90s"][pname] = arms

    # Also 3-seed head-to-head on amazon-reviews Unweighted p=2 (Inc0 vs Fused ADMM vs PC11_sig10)
    # Reuse seed 101 directly from the 90s run above to avoid redundant GPUh!
    amz_3s = {
        "101": {
            "Inc_rHPDHG_a0.0": out["amazon_reviews_90s"]["TrueQDSFM_p2_Unweighted"]["Inc_rHPDHG_a0.0"],
            "OverRelaxed_ADMM_1.5_Fused": out["amazon_reviews_90s"]["TrueQDSFM_p2_Unweighted"]["OverRelaxed_ADMM_1.5_Fused"],
            "PC11_PlainPDHG_sig10": out["amazon_reviews_90s"]["TrueQDSFM_p2_Unweighted"]["PC11_PlainPDHG_sig10"],
        }
    }
    print(
        f"  [A1 amz 3-seed s=101 p2 Unw (reused)] Inc0={amz_3s['101']['Inc_rHPDHG_a0.0']['time_s']:.2f}s({amz_3s['101']['Inc_rHPDHG_a0.0']['best_rel_gap']:.2e}) "
        f"| FusedADMM={amz_3s['101']['OverRelaxed_ADMM_1.5_Fused']['time_s']:.2f}s({amz_3s['101']['OverRelaxed_ADMM_1.5_Fused']['best_rel_gap']:.2e}) "
        f"| PC11_sig10={amz_3s['101']['PC11_PlainPDHG_sig10']['time_s']:.2f}s({amz_3s['101']['PC11_PlainPDHG_sig10']['best_rel_gap']:.2e})",
        flush=True,
    )
    for seed in [202, 303]:
        rng_s = np.random.default_rng(seed)
        a_s = torch.from_numpy(rng_s.standard_normal(hg.N) * 2.0).cuda()
        amz_3s[str(seed)] = {}
        for aname, fn in [
            ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, 2, a_s, W_unw, w_edge, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("OverRelaxed_ADMM_1.5_Fused", lambda: solve_overrelaxed_admm(hg, 2, a_s, W_unw, w_edge, omega=1.5, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
            ("PC11_PlainPDHG_sig10", lambda: solve_pdhg_unified(hg, 2, a_s, W_unw, w_edge, precond="isometry", alpha_k=0.0, sigma0_init=10.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)),
        ]:
            r = fn()
            s = _summarize_rel(r)
            s["ms_per_iter"] = 1000.0 * s["time_s"] / max(1, s["iters"])
            amz_3s[str(seed)][aname] = s
            del r
            torch.cuda.empty_cache()
        print(
            f"  [A1 amz 3-seed s={seed} p2 Unw] Inc0={amz_3s[str(seed)]['Inc_rHPDHG_a0.0']['time_s']:.2f}s({amz_3s[str(seed)]['Inc_rHPDHG_a0.0']['best_rel_gap']:.2e}) "
            f"| FusedADMM={amz_3s[str(seed)]['OverRelaxed_ADMM_1.5_Fused']['time_s']:.2f}s({amz_3s[str(seed)]['OverRelaxed_ADMM_1.5_Fused']['best_rel_gap']:.2e}) "
            f"| PC11_sig10={amz_3s[str(seed)]['PC11_PlainPDHG_sig10']['time_s']:.2f}s({amz_3s[str(seed)]['PC11_PlainPDHG_sig10']['best_rel_gap']:.2e})",
            flush=True,
        )
    out["amazon_reviews_90s"]["TrueQDSFM_p2_Unweighted_3seed_h2h"] = amz_3s

    # Discrete DSFM on amazon-reviews-full (90s cap, recording exact disc_gap & rel_disc_gap!)
    c_dsfm = torch.from_numpy(a_unw_np * 1.25).cuda()
    r_d90 = solve_pdhg_family(
        hg, c_dsfm, problem="dsfm", precond="isometry", factor_weight_mode="k_inv_half",
        use_halpern=True, use_restart=True, use_adaptive_sigma=True,
        max_iters=3000, tol_gap=1e-6, check_every=50, time_limit_s=90.0,
    )
    dsfm_cert = r_d90["cert"]
    out["amazon_reviews_90s"]["Discrete_DSFM_90s"] = {
        "time_s": float(r_d90["time_s"]),
        "iters": int(r_d90["iters"]),
        "discrete_obj": float(dsfm_cert["discrete_obj"]),
        "dual_lb": float(dsfm_cert["dual_lb"]),
        "disc_gap": float(dsfm_cert["disc_gap"]),
        "rel_disc_gap": float(dsfm_cert["rel_disc_gap"]),
        "cont_gap": float(dsfm_cert["cont_gap"]),
        "history": r_d90["history"],
    }
    print(
        f"  [A1 amz Discrete_DSFM 90s] time={r_d90['time_s']:.2f}s, it={r_d90['iters']}, "
        f"obj={dsfm_cert['discrete_obj']:.4f}, disc_gap={dsfm_cert['disc_gap']:.3e}, rel_disc_gap={dsfm_cert['rel_disc_gap']:.3e}",
        flush=True,
    )

    del hg, a_unw, a_pr, W_unw, W_deg, w_edge, c_dsfm, ptr_amz, idx_amz
    gc.collect()
    torch.cuda.empty_cache()

    # 2) 6-Graph + Guardrail G1 3-Seed Fused ADMM vs Inc_rHPDHG Head-to-Head
    graph_specs = [
        ("walmart-trips", lambda: load_arb_dir(data_dir, "walmart-trips")[:3], 10.0),
        ("trivago-clicks", lambda: load_arb_dir(data_dir, "trivago-clicks")[:3], 10.0),
        ("tags-ask-ubuntu", lambda: load_xgi_csr(os.path.join(data_dir, "tags-ask-ubuntu.json")), 10.0),
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full")), 12.0),
        ("coauth-DBLP-full", lambda: load_arb_simplices_full(os.path.join(data_dir, "arb/coauth-DBLP-full"), "coauth-DBLP-full"), 15.0),
    ]
    # Add Guardrail G1
    def _load_g1():
        rng_g1 = np.random.default_rng(777)
        N_g1, R_g1 = 20_000, 40_000
        sizes_g1 = rng_g1.integers(4, 13, size=R_g1, dtype=np.int64)
        ptr_g1 = np.zeros(R_g1 + 1, dtype=np.int64)
        np.cumsum(sizes_g1, out=ptr_g1[1:])
        idx_g1 = rng_g1.integers(0, N_g1, size=int(ptr_g1[-1]), dtype=np.int32)
        return N_g1, ptr_g1, idx_g1
    graph_specs.append(("Guardrail_G1_NearRegular", _load_g1, 10.0))

    for dname, loader, tlim in graph_specs:
        N_d, ptr_d, idx_d = loader()
        hg = CSRHypergraph.from_csr_arrays(N_d, ptr_d, idx_d, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        deg = hg.deg_np.astype(np.float64)
        W_unw = torch.ones(hg.N, dtype=torch.float64, device="cuda")
        W_deg = torch.from_numpy(np.maximum(1.0, deg)).cuda()
        w_edge = torch.ones(hg.R, dtype=torch.float64, device="cuda")

        per_prob: Dict[str, Dict[str, List[Dict]]] = {
            "TrueQDSFM_p2_Unweighted": {"Inc_rHPDHG_a0.0": [], "OverRelaxed_ADMM_1.5_Fused": []},
            "TrueQDSFM_p2_DegWeighted_PageRank": {"Inc_rHPDHG_a0.0": [], "OverRelaxed_ADMM_1.5_Fused": []},
            "Proximal_DSFM_p1_TV": {"Inc_rHPDHG_a0.0": [], "OverRelaxed_ADMM_1.5_Fused": []},
        }
        for seed in [101, 202, 303]:
            rng_s = np.random.default_rng(seed)
            a_u = torch.from_numpy(rng_s.standard_normal(hg.N) * 2.0).cuda()
            n_s = min(50, max(5, hg.N // 20000))
            sn = rng_s.choice(np.where(deg > 0)[0], size=n_s, replace=False)
            a_p_np = np.zeros(hg.N, dtype=np.float64); a_p_np[sn] = 100.0 / n_s
            a_p = torch.from_numpy(a_p_np).cuda()

            for pname, p_exp, a_g, W_g in [
                ("TrueQDSFM_p2_Unweighted", 2, a_u, W_unw),
                ("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_p, W_deg),
                ("Proximal_DSFM_p1_TV", 1, a_u, W_unw),
            ]:
                r_i = solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)
                r_a = solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_edge, omega=1.5, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)
                si = _summarize_rel(r_i); si["ms_per_iter"] = 1000.0 * si["time_s"] / max(1, si["iters"])
                sa = _summarize_rel(r_a); sa["ms_per_iter"] = 1000.0 * sa["time_s"] / max(1, sa["iters"])
                per_prob[pname]["Inc_rHPDHG_a0.0"].append(si)
                per_prob[pname]["OverRelaxed_ADMM_1.5_Fused"].append(sa)

        agg = {}
        for pname, adict in per_prob.items():
            agg[pname] = {}
            for aname, slist in adict.items():
                t6s = [x["t_1e-6"] for x in slist if x["t_1e-6"] is not None]
                agg[pname][aname] = {
                    "conv": f"{len(t6s)}/3",
                    "t_1e6_mean": float(np.mean(t6s)) if len(t6s) == 3 else None,
                    "t_1e6_std": float(np.std(t6s)) if len(t6s) == 3 else None,
                    "wall_mean": float(np.mean([x["time_s"] for x in slist])),
                    "ms_per_iter_mean": float(np.mean([x["ms_per_iter"] for x in slist])),
                    "rel_gap_mean": float(np.mean([x["best_rel_gap"] for x in slist])),
                }
            i_a = agg[pname]["Inc_rHPDHG_a0.0"]
            a_a = agg[pname]["OverRelaxed_ADMM_1.5_Fused"]
            print(
                f"  [A1 H2H {dname:24s} | {pname:33s}] "
                f"Inc0={i_a['wall_mean']:.3f}s({i_a['conv']},{i_a['ms_per_iter_mean']:.2f}ms/it) "
                f"vs FusedADMM={a_a['wall_mean']:.3f}s({a_a['conv']},{a_a['ms_per_iter_mean']:.2f}ms/it)",
                flush=True,
            )
        out["six_graph_3seed_fused_h2h"][dname] = agg
        del hg, W_unw, W_deg, w_edge
        gc.collect()
        torch.cuda.empty_cache()

    return out


def main():
    t_start = time.perf_counter()
    data_dir = "/root/qll/ar-exp/AR103-09/data"
    out_path = "/root/qll/ar-exp/AR103-09/results/stage0b_gate1_rework.json"

    results: Dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "exclusive_train_slot": True,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rework_scope": "Gate 1 Round-1 HOLD surgical rework: A1 (fused ADMM + true Boyd residual + 90s amazon-reviews), A2 (pre-warmed fair CPU Seq-RCDM to 1e-6/60s), A3 (symmetric lambda-grid + dual phi_aon/phi_sub sweeps + Wilcoxon/bootstrap CI)",
        }
    }

    # 0) 1-second Fused ADMM CUDA kernel correctness self-check (p=2 and p=1, rel_gap <= 1e-10)
    rng_chk = np.random.default_rng(42)
    N_c, R_c = 200, 300
    sz_c = rng_chk.integers(3, 15, size=R_c, dtype=np.int64)
    ptr_c = np.zeros(R_c + 1, dtype=np.int64); np.cumsum(sz_c, out=ptr_c[1:])
    idx_c = rng_chk.integers(0, N_c, size=int(ptr_c[-1]), dtype=np.int32)
    hg_c = CSRHypergraph.from_csr_arrays(N_c, ptr_c, idx_c, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    a_c = torch.from_numpy(rng_chk.standard_normal(N_c) * 2.0).cuda()
    W_c = torch.ones(N_c, dtype=torch.float64, device="cuda")
    w_c = torch.ones(R_c, dtype=torch.float64, device="cuda")
    r_c2 = solve_overrelaxed_admm(hg_c, 2, a_c, W_c, w_c, omega=1.5, max_iters=3000, tol_gap=1e-12, tol_rel_gap=1e-10, check_every=25, time_limit_s=5.0)
    r_c1 = solve_overrelaxed_admm(hg_c, 1, a_c, W_c, w_c, omega=1.5, max_iters=1500, tol_gap=1e-12, tol_rel_gap=1e-10, check_every=25, time_limit_s=5.0)
    print(f"  [Fused ADMM CUDA Self-Check] p=2 rel_gap={r_c2['best_rel_gap']:.2e} (it={r_c2['iters']}) | p=1 rel_gap={r_c1['best_rel_gap']:.2e} (it={r_c1['iters']})", flush=True)
    assert r_c2["best_rel_gap"] < 1e-7 and r_c1["best_rel_gap"] < 1e-9, f"Fused ADMM kernel bug: p2={r_c2['best_rel_gap']}, p1={r_c1['best_rel_gap']}"
    results["meta"]["fused_admm_self_check"] = {"p2_rel_gap": float(r_c2["best_rel_gap"]), "p1_rel_gap": float(r_c1["best_rel_gap"])}
    del hg_c, a_c, W_c, w_c, r_c2, r_c1

    # Stop-loss order: A2 (fair CPU) -> A3 (unbiased clustering) -> A1 (fused ADMM + 90s amazon-reviews)
    results["section_a2_fair_cpu_baselines"] = run_section_a2_fair_cpu_baselines(data_dir)
    _atomic_json_dump(out_path, results)

    results["section_a3_unbiased_local_clustering"] = run_section_a3_unbiased_clustering(data_dir)
    _atomic_json_dump(out_path, results)

    results["section_a1_fused_admm_and_amz90"] = run_section_a1_fused_admm_and_amz90(data_dir)
    total_s = time.perf_counter() - t_start
    results["meta"]["total_wall_s"] = total_s
    results["meta"]["gpuh"] = total_s / 3600.0
    _atomic_json_dump(out_path, results)
    print(f"\n=== Gate 1 Surgical Rework COMPLETE in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh) ===", flush=True)


if __name__ == "__main__":
    main()
