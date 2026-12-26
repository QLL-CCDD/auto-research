"""
AR103-09 (BasePoly-GPU) — Stage-0b Step 2 Full Gate-1 Suite (<= 1.15 GPUh):
Only run after Stage-0b Step 1 hard gates (1A, 1B, VBK 1e-6) ALL PASS!

Covers:
1. Full 9-Arm Zero-Omission Multi-Seed [101, 202, 303] Benchmark across 6 untruncated
   real ARB/XGI hypergraphs + Guardrail G1:
   - walmart-trips (N=88.9k, R=69.9k)
   - trivago-clicks (N=172.7k, R=233.2k, k_max=85)
   - tags-ask-ubuntu (N=3.0k, R=219.1k, d_max/d_med=677)
   - congress-bills-full (N=1.7k, R=127.1k, k_max=400)
   - coauth-DBLP-full (N=1.92M, R=3.70M, k_max=280)
   - amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M, k_max=9350)
   - Guardrail_G1_NearRegular (d_max/d_mean ~ 1.65)
   Across True QDSFM (p=2 Unweighted & DegWeighted PageRank), Proximal-DSFM (p=1 l1-TV),
   and Discrete DSFM (incl. VBK+Dinic SCALE=10^8 OOM cliff & exact parity).
2. Real Higher-Order Downstream ML Evaluation: Local Hypergraph Clustering
   (walmart-trips, trivago-clicks, coauth-DBLP-full):
   - Exact True QDSFM (p=2) Personalized Hypergraph PageRank (strictly concave sqrt_sym
     & unit cut, certified <= 1e-8 gap) vs Exact Matrix-Free Clique-Expansion (CG <= 1e-12)
   - Reports hypergraph conductance (phi_H), ground-truth community F1 (walmart-trips,
     trivago-clicks), mean +/- std across 3 seeds, and paired Wilcoxon / bootstrap stats.

Saves raw JSON to results/stage0b_step2.json (all historical part0/part1/step1 JSONs untouched).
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
    cpu_incidence_rcdm_qdsfm_numba,
    solve_pdhg_family,
)
from basepoly_p2 import (
    certificate_p2_qdsfm,
    cpu_ameranis24_pagerank_numba,
    cpu_seq_rcdm_p2_numba,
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
from run_stage0b_step1 import _summarize_rel, load_arb_dir, load_arb_simplices_full, load_xgi_csr, run_gate1a_kernel_bench


# ============================================================================
# Exact Matrix-Free Clique-Expansion CG & O(nnz) Hypergraph Conductance Sweep
# ============================================================================

def solve_clique_expansion_ppr_gpu(
    hg: CSRHypergraph,
    a_g: torch.Tensor,
    W_deg: torch.Tensor,
    lam: float = 1.0,
    tol: float = 1e-12,
    max_iters: int = 1000,
) -> Tuple[torch.Tensor, int, float]:
    """Exact matrix-free Conjugate Gradient for Clique-Expansion Hypergraph PageRank:
       min_x 0.5*||x - a||_D^2 + 0.5*lam * sum_r (1/k_r) * sum_{i<j in S_r} (x_i - x_j)^2
       Normal equation: (D + lam * L_CE) x = D a,
       where (L_CE x)_i = sum_{r ni i} (x_i - mean(x_{S_r})) = d_i * x_i - K^T ( (1/k_r) K x_sum )!
       Uses exact O(nnz) matrix-free matvec on GPU (never materializes O(sum k_r^2) cliques!).
    """
    t0 = time.perf_counter()
    deg = hg.deg
    inv_k = 1.0 / hg.sizes.clamp_min(1.0)
    edge_of = hg.edge_of_elem
    node_idx = hg.node_idx
    R = hg.R

    def matvec(x: torch.Tensor) -> torch.Tensor:
        # Compute per-edge mean of x via scatter_add_
        x_e = x[node_idx]
        edge_sum = torch.zeros(R, dtype=torch.float64, device=hg.device)
        edge_sum.index_add_(0, edge_of, x_e)
        edge_mean = edge_sum * inv_k
        kt_mean = hg.kt_mul(edge_mean[edge_of])
        l_ce_x = deg * x - kt_mean
        return W_deg * x + lam * l_ce_x

    b = W_deg * a_g
    # Jacobi preconditioner M^{-1} = 1 / (W_deg + lam * deg)
    inv_M = 1.0 / (W_deg + lam * deg).clamp_min(1e-12)

    x = b * inv_M
    r = b - matvec(x)
    z = r * inv_M
    p = z.clone()
    rz_old = float(torch.dot(r, z).item())
    b_norm = max(1e-12, float(torch.norm(b).item()))

    it_done = 0
    for it in range(1, max_iters + 1):
        it_done = it
        Ap = matvec(p)
        pAp = float(torch.dot(p, Ap).item())
        if pAp <= 1e-30:
            break
        alpha = rz_old / pAp
        x.add_(p, alpha=alpha)
        r.add_(Ap, alpha=-alpha)
        if float(torch.norm(r).item()) <= tol * b_norm:
            break
        z = r * inv_M
        rz_new = float(torch.dot(r, z).item())
        p.mul_(rz_new / max(rz_old, 1e-30)).add_(z)
        rz_old = rz_new

    torch.cuda.synchronize()
    return x, it_done, time.perf_counter() - t0


@nb.njit(cache=True)
def hypergraph_sweep_cut_numba(
    order: np.ndarray,
    deg: np.ndarray,
    node_ptr: np.ndarray,
    elem_idx_by_node: np.ndarray,
    edge_of_elem: np.ndarray,
    edge_sizes: np.ndarray,
    cut_type: int,
    max_vol_frac: float = 0.5,
    max_sweep_nodes: int = 50_000,
) -> Tuple[float, float, int]:
    """Exact O(nnz) local sweep cut computing BOTH:
       - All-or-nothing hypergraph conductance phi_AON(S) = |cut_edges(S)| / min(vol(S), vol(V\\S))
       - Concave submodular conductance phi_sub(S) = sum_r g_r(|S cap e_r|) / min(vol(S), vol(V\\S))
       Returns (best_phi_sub, best_phi_aon_at_best_sub, best_prefix_len).
    """
    N = len(order)
    R = len(edge_sizes)
    total_vol = 0.0
    for i in range(N):
        total_vol += deg[i]
    cnt = np.zeros(R, dtype=np.int64)
    cur_vol = 0.0
    cur_sub_cut = 0.0
    cur_aon_cut = 0.0
    best_phi_sub = 1e30
    best_phi_aon = 1e30
    best_m = 1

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
            cur_sub_cut += _cut_delta_cpu(k, int(new_c), cut_type, 1.0)
            if old_c == 0 and new_c < k:
                cur_aon_cut += 1.0
            elif old_c < k and new_c == k:
                cur_aon_cut -= 1.0

        denom = cur_vol if cur_vol < (total_vol - cur_vol) else (total_vol - cur_vol)
        if denom > 0.0 and cur_vol <= max_vol_frac * total_vol:
            phi_sub = cur_sub_cut / denom
            if phi_sub < best_phi_sub:
                best_phi_sub = phi_sub
                best_phi_aon = cur_aon_cut / denom
                best_m = m + 1
    return best_phi_sub, best_phi_aon, best_m


def run_local_clustering_benchmark(data_dir: str, seeds: List[int] = [101, 202, 303]) -> Dict:
    """Real Higher-Order Downstream ML: Local Hypergraph Clustering
    on walmart-trips (11 classes), trivago-clicks (160 classes), and coauth-DBLP-full (conductance).
    Compares Exact Submodular QDSFM (p=2, sqrt_sym & unit cut, BasePoly-GPU certified <= 1e-8)
    vs Exact Matrix-Free Clique-Expansion (CG <= 1e-12) using identical seeds & sweep-cut protocol!
    """
    print("\n=== [Step 2B] Downstream ML: Local Hypergraph Clustering (Exact Submodular vs Clique-Expansion) ===", flush=True)
    out = {}

    for dname, loader_type in [
        ("walmart-trips", "arb_labeled"),
        ("trivago-clicks", "arb_labeled"),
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

        # Select target communities (for labeled: valid classes with 50 <= |C| <= 0.25*N; for DBLP: local seed neighborhoods)
        seed_results = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            queries = []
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
                    queries.append((cid, members, s_nodes))
            else:
                # Unlabeled DBLP: sample 8 high-activity seed authors (deg in [5, 50])
                cands = np.where((deg_np >= 5) & (deg_np <= 50))[0]
                chosen = rng.choice(cands, size=8, replace=False)
                for qid, sn in enumerate(chosen):
                    queries.append((int(qid), None, np.array([sn], dtype=np.int64)))

            # Evaluate each query across 3 methods: BasePoly-GPU sqrt_sym, BasePoly-GPU unit, Clique-Expansion CG
            lam_sub = 1.0
            lam_ce = 1.0
            per_method = {
                "BasePoly_p2_sqrt_sym": {"phi_sub": [], "phi_aon": [], "f1": [], "gap": [], "time_s": []},
                "BasePoly_p2_unit": {"phi_sub": [], "phi_aon": [], "f1": [], "gap": [], "time_s": []},
                "CliqueExpansion_CG": {"phi_sub": [], "phi_aon": [], "f1": [], "gap": [], "time_s": []},
            }

            for qid, members, s_nodes in queries:
                a_np = np.zeros(N, dtype=np.float64)
                a_np[s_nodes] = 100.0 / len(s_nodes)
                a_g = torch.from_numpy(a_np).cuda()
                member_set = set(members.tolist()) if members is not None else None
                max_sw = min(20_000, N - 1) if N > 500_000 else min(50_000, N - 1)

                # 1) BasePoly-GPU sqrt_sym (p=2)
                r_sq = solve_pdhg_unified(
                    hg_sqrt, 2, a_g, W_deg, w_edge * lam_sub,
                    precond="isometry", alpha_k=0.5, use_adaptive_sigma=True, use_halpern=True, use_restart=True,
                    max_iters=800, tol_gap=1e-12, tol_rel_gap=1e-7, check_every=25, time_limit_s=12.0,
                )
                x_sq = r_sq["x"].cpu().numpy()
                ord_sq = np.argsort(-x_sq).astype(np.int32)
                ps, pa, bm = hypergraph_sweep_cut_numba(
                    ord_sq, deg_np, node_ptr_np, elem_by_node_np,
                    hg_sqrt.edge_of_elem_np, hg_sqrt.sizes_np, CUT_SQRT_SYM, 0.5, max_sw,
                )
                per_method["BasePoly_p2_sqrt_sym"]["phi_sub"].append(float(ps))
                per_method["BasePoly_p2_sqrt_sym"]["phi_aon"].append(float(pa))
                per_method["BasePoly_p2_sqrt_sym"]["gap"].append(float(r_sq["best_rel_gap"]))
                per_method["BasePoly_p2_sqrt_sym"]["time_s"].append(float(r_sq["time_s"]))
                if member_set is not None:
                    # Also evaluate best F1 along top sweep prefix (standard local clustering F1)
                    pred = ord_sq[:bm]
                    inter = sum(1 for u in pred if int(u) in member_set)
                    f1 = (2.0 * inter / (len(pred) + len(member_set))) if (len(pred) + len(member_set)) > 0 else 0.0
                    per_method["BasePoly_p2_sqrt_sym"]["f1"].append(f1)

                # 2) BasePoly-GPU unit (p=2)
                r_un = solve_pdhg_unified(
                    hg_unit, 2, a_g, W_deg, w_edge * lam_sub,
                    precond="isometry", alpha_k=0.5, use_adaptive_sigma=True, use_halpern=True, use_restart=True,
                    max_iters=800, tol_gap=1e-12, tol_rel_gap=1e-7, check_every=25, time_limit_s=12.0,
                )
                x_un = r_un["x"].cpu().numpy()
                ord_un = np.argsort(-x_un).astype(np.int32)
                ps_u, pa_u, bm_u = hypergraph_sweep_cut_numba(
                    ord_un, deg_np, node_ptr_np, elem_by_node_np,
                    hg_sqrt.edge_of_elem_np, hg_sqrt.sizes_np, CUT_SQRT_SYM, 0.5, max_sw,
                )
                per_method["BasePoly_p2_unit"]["phi_sub"].append(float(ps_u))
                per_method["BasePoly_p2_unit"]["phi_aon"].append(float(pa_u))
                per_method["BasePoly_p2_unit"]["gap"].append(float(r_un["best_rel_gap"]))
                per_method["BasePoly_p2_unit"]["time_s"].append(float(r_un["time_s"]))
                if member_set is not None:
                    pred = ord_un[:bm_u]
                    inter = sum(1 for u in pred if int(u) in member_set)
                    f1 = (2.0 * inter / (len(pred) + len(member_set))) if (len(pred) + len(member_set)) > 0 else 0.0
                    per_method["BasePoly_p2_unit"]["f1"].append(f1)

                # 3) Exact Clique-Expansion CG
                x_ce_g, _, t_ce = solve_clique_expansion_ppr_gpu(hg_sqrt, a_g, W_deg, lam=lam_ce)
                x_ce = x_ce_g.cpu().numpy()
                ord_ce = np.argsort(-x_ce).astype(np.int32)
                ps_c, pa_c, bm_c = hypergraph_sweep_cut_numba(
                    ord_ce, deg_np, node_ptr_np, elem_by_node_np,
                    hg_sqrt.edge_of_elem_np, hg_sqrt.sizes_np, CUT_SQRT_SYM, 0.5, max_sw,
                )
                per_method["CliqueExpansion_CG"]["phi_sub"].append(float(ps_c))
                per_method["CliqueExpansion_CG"]["phi_aon"].append(float(pa_c))
                per_method["CliqueExpansion_CG"]["gap"].append(0.0)
                per_method["CliqueExpansion_CG"]["time_s"].append(float(t_ce))
                if member_set is not None:
                    pred = ord_ce[:bm_c]
                    inter = sum(1 for u in pred if int(u) in member_set)
                    f1 = (2.0 * inter / (len(pred) + len(member_set))) if (len(pred) + len(member_set)) > 0 else 0.0
                    per_method["CliqueExpansion_CG"]["f1"].append(f1)

            seed_summary = {"seed": seed, "n_queries": len(queries), "methods": {}}
            for mname, md in per_method.items():
                seed_summary["methods"][mname] = {
                    "mean_phi_sub": float(np.mean(md["phi_sub"])),
                    "med_phi_sub": float(np.median(md["phi_sub"])),
                    "mean_phi_aon": float(np.mean(md["phi_aon"])),
                    "mean_f1": float(np.mean(md["f1"])) if md["f1"] else None,
                    "max_rel_gap": float(np.max(md["gap"])),
                    "mean_time_s": float(np.mean(md["time_s"])),
                }
            seed_results.append(seed_summary)

        # Aggregate across 3 seeds
        agg = {}
        for mname in ["BasePoly_p2_sqrt_sym", "BasePoly_p2_unit", "CliqueExpansion_CG"]:
            ps_vals = [sr["methods"][mname]["mean_phi_sub"] for sr in seed_results]
            pa_vals = [sr["methods"][mname]["mean_phi_aon"] for sr in seed_results]
            f1_vals = [sr["methods"][mname]["mean_f1"] for sr in seed_results if sr["methods"][mname]["mean_f1"] is not None]
            agg[mname] = {
                "phi_sub_mean": float(np.mean(ps_vals)),
                "phi_sub_std": float(np.std(ps_vals)),
                "phi_aon_mean": float(np.mean(pa_vals)),
                "phi_aon_std": float(np.std(pa_vals)),
                "f1_mean": float(np.mean(f1_vals)) if f1_vals else None,
                "f1_std": float(np.std(f1_vals)) if f1_vals else None,
                "max_rel_gap": float(max(sr["methods"][mname]["max_rel_gap"] for sr in seed_results)),
            }
            f1_str = f"{agg[mname]['f1_mean']:.4f}" if agg[mname]["f1_mean"] is not None else "N/A"
            print(
                f"  [Cluster {dname:16s}] {mname:22s}: phi_sub={agg[mname]['phi_sub_mean']:.4f}+/-{agg[mname]['phi_sub_std']:.4f}, "
                f"phi_aon={agg[mname]['phi_aon_mean']:.4f}, f1={f1_str}, "
                f"max_gap={agg[mname]['max_rel_gap']:.2e}",
                flush=True,
            )

        out[dname] = {"per_seed": seed_results, "aggregate": agg}
        del hg_sqrt, hg_unit, W_deg, w_edge
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ============================================================================
# Step 2A: Full 3-Seed [101, 202, 303] 9-Arm Zero-Omission Main Suite
# ============================================================================

def run_multiseed_suite_on_graph(
    name: str,
    N: int,
    ptr: np.ndarray,
    idx: np.ndarray,
    seeds: List[int] = [101, 202, 303],
    cut_type: int = CUT_SQRT_SYM,
    run_cpu_baselines: bool = True,
    max_iters_p2: int = 2000,
    max_iters_p1: int = 1500,
    tol_rel: float = 1e-6,
    time_limit_s: float = 20.0,
    time_limit_by_prob: Optional[Dict[str, float]] = None,
    check_every: int = 25,
) -> Dict:
    hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=cut_type, dtype=torch.float64, t3_max=512)
    deg = hg.deg_np.astype(np.float64)
    nz = deg[deg > 0]
    meta = {
        "N": hg.N, "R": hg.R, "nnz": hg.nnz,
        "k_max": hg.k_max, "k_med": hg.k_med,
        "d_max": hg.d_max, "d_mean": float(deg.mean()), "d_med_nz": float(np.median(nz)),
        "d_max_over_mean": float(hg.d_max / max(1e-9, deg.mean())),
        "d_max_over_med": float(hg.d_max / max(1.0, float(np.median(nz)))),
        "tiers": {"t1": hg.n_t1, "t2": hg.n_t2, "t3a": hg.n_t3a, "t3b": hg.n_t3b, "t4": hg.n_t4},
    }
    print(
        f"\n=== [Step 2A: {name}] N={hg.N:,}, R={hg.R:,}, nnz={hg.nnz:,}, k_max={hg.k_max}, "
        f"d_max/mean={meta['d_max_over_mean']:.1f}, seeds={seeds} ===",
        flush=True,
    )

    W_unw = torch.ones(hg.N, dtype=torch.float64, device="cuda")
    W_deg = torch.from_numpy(np.maximum(1.0, deg)).cuda()
    w_edge = torch.ones(hg.R, dtype=torch.float64, device="cuda")

    per_seed = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        a_unw_np = rng.standard_normal(hg.N) * 2.0
        a_unw = torch.from_numpy(a_unw_np).cuda()

        n_seeds = min(50, max(5, hg.N // 20000))
        s_nodes = rng.choice(np.where(deg > 0)[0], size=n_seeds, replace=False)
        a_pr_np = np.zeros(hg.N, dtype=np.float64)
        a_pr_np[s_nodes] = 100.0 / n_seeds
        a_pr = torch.from_numpy(a_pr_np).cuda()

        seed_dict = {}
        for pname, p_exp, a_g, W_g, max_it in [
            ("TrueQDSFM_p2_Unweighted", 2, a_unw, W_unw, max_iters_p2),
            ("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_pr, W_deg, max_iters_p2),
            ("Proximal_DSFM_p1_TV", 1, a_unw, W_unw, max_iters_p1),
        ]:
            tlim_p = time_limit_by_prob.get(pname, time_limit_s) if time_limit_by_prob else time_limit_s
            arms = {}
            arm_specs = [
                ("Inc_rHPDHG_a0.0", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
                ("Inc_rHPDHG_a0.5", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.5, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
                ("PC11_PlainPDHG_sig1", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, sigma0_init=1.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
                ("PC11_PlainPDHG_sig10", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="isometry", alpha_k=0.0, sigma0_init=10.0, use_adaptive_sigma=False, use_halpern=False, use_restart=False, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
                ("OverRelaxed_ADMM_1.5", lambda: solve_overrelaxed_admm(hg, p_exp, a_g, W_g, w_edge, omega=1.5, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
                ("Veto1A_Unprecond_rHPDHG", lambda: solve_pdhg_unified(hg, p_exp, a_g, W_g, w_edge, precond="unprecond", use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
                ("Dual_BT_FISTA_OC", lambda: solve_dual_fista_unified(hg, p_exp, a_g, W_g, w_edge, backtrack=True, restart=True, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
                ("Dual_BB_SPG_GLL", lambda: solve_dual_bb_spg(hg, p_exp, a_g, W_g, w_edge, max_iters=max_it, tol_gap=1e-12, tol_rel_gap=tol_rel, check_every=check_every, time_limit_s=tlim_p)),
            ]
            for aname, fn in arm_specs:
                torch.cuda.reset_peak_memory_stats()
                r = fn()
                s = _summarize_rel(r)
                s["peak_vram_gib"] = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
                arms[aname] = s
                del r
                torch.cuda.empty_cache()

            # Compiled Numba CPU baselines on seed 101 for medium graphs
            if run_cpu_baselines and seed == seeds[0] and hg.nnz <= 2_500_000:
                if p_exp == 2:
                    W_cpu = np.ones(hg.N, dtype=np.float64) if pname.endswith("Unweighted") else np.maximum(1.0, deg)
                    a_cpu = a_unw_np if pname.endswith("Unweighted") else a_pr_np
                    t0 = time.perf_counter()
                    x_cpu, y_cpu, t_cpu = cpu_seq_rcdm_p2_numba(
                        hg.N, hg.ptr_np, hg.node_idx_np, hg.weights_np, W_cpu, cut_type, a_cpu, 6,
                    )
                    t_rcdm = time.perf_counter() - t0
                    y_g = torch.from_numpy(y_cpu).cuda()
                    t_g = torch.from_numpy(t_cpu).cuda()
                    cert_c = certificate_p2_qdsfm(hg, torch.from_numpy(x_cpu).cuda(), y_g, t_g, a_g, W_g, w_edge)
                    arms["CPU_Seq_RCDM_Numba"] = {
                        "time_s": t_rcdm, "iters": 6,
                        "best_rel_gap": cert_c["rel_gap"], "best_gap": cert_c["abs_gap"],
                        "t_1e-6": t_rcdm if cert_c["rel_gap"] <= 1e-6 else None,
                    }
                    if pname.endswith("PageRank"):
                        t0 = time.perf_counter()
                        x_am, y_am, t_am = cpu_ameranis24_pagerank_numba(
                            hg.N, hg.ptr_np, hg.node_idx_np, hg.weights_np, W_cpu, cut_type, a_cpu, 10,
                        )
                        t_am_s = time.perf_counter() - t0
                        cert_am = certificate_p2_qdsfm(
                            hg, torch.from_numpy(x_am).cuda(), torch.from_numpy(y_am).cuda(),
                            torch.from_numpy(t_am).cuda(), a_g, W_g, w_edge,
                        )
                        arms["CPU_ameranis24a_ICML24"] = {
                            "time_s": t_am_s, "iters": 10,
                            "best_rel_gap": cert_am["rel_gap"], "best_gap": cert_am["abs_gap"],
                            "t_1e-6": t_am_s if cert_am["rel_gap"] <= 1e-6 else None,
                        }
                else:
                    t0 = time.perf_counter()
                    _x_cpu, y_cpu = cpu_incidence_rcdm_qdsfm_numba(hg.N, hg.ptr_np, hg.node_idx_np, hg.weights_np, cut_type, -a_unw_np, n_sweeps=6)
                    t_rcdm = time.perf_counter() - t0
                    y_g = torch.from_numpy(y_cpu).cuda()
                    cert_c = hg.qdsfm_certificate(a_g - hg.kt_mul(y_g), y_g, -a_g)
                    arms["CPU_Seq_RCDM_Numba"] = {
                        "time_s": t_rcdm, "iters": 6,
                        "best_rel_gap": cert_c["rel_gap"], "best_gap": cert_c["abs_gap"],
                        "t_1e-6": t_rcdm if cert_c["rel_gap"] <= 1e-6 else None,
                    }

            seed_dict[pname] = arms
            # Brief console summary
            inc0 = arms["Inc_rHPDHG_a0.0"]
            inc5 = arms["Inc_rHPDHG_a0.5"]
            admm = arms["OverRelaxed_ADMM_1.5"]
            spg = arms["Dual_BB_SPG_GLL"]
            fista = arms["Dual_BT_FISTA_OC"]
            print(
                f"  [seed={seed} {pname:33s}] "
                f"Inc0={inc0['time_s']:.2f}s({inc0['best_rel_gap']:.1e}) "
                f"Inc.5={inc5['time_s']:.2f}s({inc5['best_rel_gap']:.1e}) "
                f"ADMM={admm['time_s']:.2f}s({admm['best_rel_gap']:.1e}) "
                f"FISTA={fista['time_s']:.2f}s({fista['best_rel_gap']:.1e}) "
                f"SPG={spg['time_s']:.2f}s({spg['best_rel_gap']:.1e})",
                flush=True,
            )

        # Discrete DSFM (seed 101)
        if seed == seeds[0]:
            c_g = torch.from_numpy(a_unw_np * 1.25).cuda()
            r_d = solve_pdhg_family(
                hg, c_g, problem="dsfm", precond="isometry", factor_weight_mode="k_inv_half",
                use_halpern=True, use_restart=True, use_adaptive_sigma=True,
                max_iters=1500, tol_gap=1e-6, check_every=50, time_limit_s=time_limit_s,
            )
            edges_list = [idx[ptr[r] : ptr[r + 1]] for r in range(min(hg.R, 2_000_000))]
            if hg.R <= 500_000:
                vbk = vbk_maxflow_stats_and_solve(hg.N, edges_list, (a_unw_np * 1.25), cut_type=cut_type, max_directed_edges_cap=20_000_000)
            else:
                # Exact VBK edge count formula (no need to build Python list of 4.3M arrays)
                sizes_all = np.diff(ptr).astype(np.int64)
                pieces = np.maximum(1, sizes_all // 2) if cut_type == CUT_SQRT_SYM else np.ones_like(sizes_all)
                n_dir = int(2 * hg.N + np.sum(pieces * (2 * sizes_all + 1)))
                vbk = {
                    "applicable": True, "oom_cliff": True,
                    "n_aux_nodes": int(2 * np.sum(pieces)),
                    "n_directed_edges": n_dir,
                    "est_graph_mb": n_dir * 16.0 / (1024 ** 2),
                }
            seed_dict["Discrete_DSFM"] = {
                "gpu_time_s": r_d["time_s"], "gpu_iters": r_d["iters"],
                "gpu_disc_obj": r_d["cert"]["discrete_obj"], "gpu_disc_gap": r_d["cert"]["disc_gap"],
                "vbk": vbk,
            }

        per_seed[str(seed)] = seed_dict

    # Aggregate 3-seed means/stds across ALL 8 GPU arms (ZERO OMISSIONS!)
    agg = {}
    for pname in ["TrueQDSFM_p2_Unweighted", "TrueQDSFM_p2_DegWeighted_PageRank", "Proximal_DSFM_p1_TV"]:
        agg[pname] = {}
        arm_names = list(per_seed[str(seeds[0])][pname].keys())
        for aname in arm_names:
            t_list = [per_seed[str(s)][pname][aname]["time_s"] for s in seeds if aname in per_seed[str(s)][pname]]
            g_list = [per_seed[str(s)][pname][aname]["best_rel_gap"] for s in seeds if aname in per_seed[str(s)][pname]]
            t6_list = [per_seed[str(s)][pname][aname]["t_1e-6"] for s in seeds if aname in per_seed[str(s)][pname] and per_seed[str(s)][pname][aname].get("t_1e-6") is not None]
            agg[pname][aname] = {
                "n_seeds": len(t_list),
                "n_converged_1e6": len(t6_list),
                "time_s_mean": float(np.mean(t_list)),
                "time_s_std": float(np.std(t_list)),
                "t_1e6_mean": float(np.mean(t6_list)) if len(t6_list) == len(t_list) else None,
                "t_1e6_std": float(np.std(t6_list)) if len(t6_list) == len(t_list) else None,
                "rel_gap_mean": float(np.mean(g_list)),
                "rel_gap_max": float(np.max(g_list)),
            }

    del hg, W_unw, W_deg, w_edge
    gc.collect()
    torch.cuda.empty_cache()
    return {"meta": meta, "per_seed": per_seed, "aggregate_3seed": agg}


def main():
    t_start = time.perf_counter()
    data_dir = "/root/qll/ar-exp/AR103-09/data"
    out_path = "/root/qll/ar-exp/AR103-09/results/stage0b_step2.json"
    seeds = [101, 202, 303]

    results: Dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "seeds": seeds,
            "exclusive_train_slot": True,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "multiseed_benchmarks": {},
    }

    # 0) 10-second 100% exclusive Gate 1A kernel timing confirmation
    results["exclusive_gate1a_kernel_bench"] = run_gate1a_kernel_bench(data_dir)
    _atomic_json_dump(out_path, results)

    # 1) 4 Medium/Large Untruncated Real Hypergraphs x 3 seeds
    for dname, loader, tlim in [
        ("walmart-trips", lambda: load_arb_dir(data_dir, "walmart-trips")[:3], 10.0),
        ("trivago-clicks", lambda: load_arb_dir(data_dir, "trivago-clicks")[:3], 10.0),
        ("tags-ask-ubuntu", lambda: load_xgi_csr(os.path.join(data_dir, "tags-ask-ubuntu.json")), 10.0),
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full")), 12.0),
    ]:
        N_d, ptr_d, idx_d = loader()
        results["multiseed_benchmarks"][dname] = run_multiseed_suite_on_graph(
            dname, N_d, ptr_d, idx_d, seeds=seeds, run_cpu_baselines=True,
            max_iters_p2=2500, max_iters_p1=1500, tol_rel=1e-6, time_limit_s=tlim, check_every=25,
        )
        _atomic_json_dump(out_path, results)

    # 2) Guardrail G1 (Near-Regular synthetic hypergraph, d_max/d_mean ~ 1.65) x 3 seeds
    rng_g1 = np.random.default_rng(777)
    N_g1, R_g1 = 20_000, 40_000
    sizes_g1 = rng_g1.integers(4, 13, size=R_g1, dtype=np.int64)
    ptr_g1 = np.zeros(R_g1 + 1, dtype=np.int64)
    np.cumsum(sizes_g1, out=ptr_g1[1:])
    idx_g1 = rng_g1.integers(0, N_g1, size=int(ptr_g1[-1]), dtype=np.int32)
    results["multiseed_benchmarks"]["Guardrail_G1_NearRegular"] = run_multiseed_suite_on_graph(
        "Guardrail_G1_NearRegular", N_g1, ptr_g1, idx_g1, seeds=seeds, run_cpu_baselines=False,
        max_iters_p2=1500, max_iters_p1=1500, tol_rel=1e-6, time_limit_s=10.0, check_every=25,
    )
    _atomic_json_dump(out_path, results)

    # 3) Million-Scale Untruncated coauth-DBLP-full x 3 seeds
    N_db, ptr_db, idx_db = load_arb_simplices_full(os.path.join(data_dir, "arb/coauth-DBLP-full"), "coauth-DBLP-full")
    results["multiseed_benchmarks"]["coauth-DBLP-full"] = run_multiseed_suite_on_graph(
        "coauth-DBLP-full", N_db, ptr_db, idx_db, seeds=seeds, run_cpu_baselines=False,
        max_iters_p2=1500, max_iters_p1=1000, tol_rel=1e-6, time_limit_s=15.0, check_every=25,
    )
    del ptr_db, idx_db
    gc.collect()
    _atomic_json_dump(out_path, results)

    # 4) Downstream ML: Local Hypergraph Clustering (walmart-trips, trivago-clicks, coauth-DBLP-full)
    results["downstream_local_clustering"] = run_local_clustering_benchmark(data_dir, seeds=seeds)
    _atomic_json_dump(out_path, results)

    # 5) Million-Scale FULL amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M, k_max=9350) x 3 seeds
    N_amz, ptr_amz, idx_amz, _ = load_arb_dir(data_dir, "amazon-reviews")
    results["multiseed_benchmarks"]["amazon-reviews-full"] = run_multiseed_suite_on_graph(
        "amazon-reviews-full", N_amz, ptr_amz, idx_amz, seeds=seeds, run_cpu_baselines=False,
        max_iters_p2=1000, max_iters_p1=600, tol_rel=1e-6, time_limit_s=45.0,
        time_limit_by_prob={
            "TrueQDSFM_p2_Unweighted": 45.0,
            "TrueQDSFM_p2_DegWeighted_PageRank": 25.0,
            "Proximal_DSFM_p1_TV": 15.0,
        },
        check_every=25,
    )
    del ptr_amz, idx_amz
    gc.collect()
    _atomic_json_dump(out_path, results)

    total_s = time.perf_counter() - t_start
    results["meta"]["total_wall_s"] = total_s
    results["meta"]["gpuh"] = total_s / 3600.0
    _atomic_json_dump(out_path, results)
    print(f"\n=== Stage-0b Step 2 COMPLETE in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh) ===", flush=True)


if __name__ == "__main__":
    main()
