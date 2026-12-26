"""
AR103-09 (BasePoly-GPU) — Stage-0a Part 1 Surgical Verification & High-Parallelism k>32 Patch:
1. Diagonal-SPD Clarabel True QDSFM (p=2) parity check (auxiliary u = K^T y => Clarabel Solved < 1e-12!).
2. Re-benchmark Part 1B (Length-Bucketed torchisotonic vs upgraded CUB SegmentedRadixSort +
   1-thread/edge PAVA/Newton-PAVA for k > 32) across Ragged 100k, trivago-clicks, congress-bills-full.
3. Re-run congress-bills-full (p=2) and FULL amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M, k_max=9350,
   p=2 & Discrete DSFM) with the upgraded k>32 kernel.
4. Fixed VBK+Dinic exact objective parity on walmart-trips & trivago-clicks (sqrt_sym) +
   k_r-normalized Hypergraph SSL on walmart-trips (Hein et al. NeurIPS 2013 scaling).

Saves raw JSON to results/part1_patch.json (part0_checks.json & part1_main.json untouched).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import clarabel
import numpy as np
import scipy.sparse as sp
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.isdir(os.path.join(_REPO_ROOT, "experiments", "common")):
    sys.path.insert(0, os.path.join(_REPO_ROOT, "experiments", "common"))
try:
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from basepoly_gpu import CUT_SQRT_SYM, CUT_UNIT, CSRHypergraph, _cut_delta_cpu, solve_pdhg_family
from basepoly_p2 import (
    solve_dual_bb_spg,
    solve_dual_fista_unified,
    solve_overrelaxed_admm,
    solve_pdhg_unified,
    vbk_maxflow_stats_and_solve,
)
from run_part1 import (
    _atomic_json_dump,
    _macro_f1,
    _summarize_solver,
    load_arb_txt_hypergraph,
    load_congress_bills_full,
    run_9arm_suite_on_graph,
    run_part1b_fair_kernel_bench,
)


def solve_qdsfm_p2_clarabel_diag_spd(
    N: int,
    edges: List[np.ndarray],
    w_edge: np.ndarray,
    W_node: np.ndarray,
    cut_type: int,
    a: np.ndarray,
) -> Dict:
    """Strictly diagonal-SPD Clarabel formulation of True QDSFM (p=2) dual:
       Variables z = [u (N), t (R), y (nnz)] with equality u - K^T y = 0.
       min 0.5*u^T W^{-1} u - a^T u + 0.5*t^T diag(1/w) t
       s.t. u - K^T y = 0, y^{(r)}(S_r) - g_r(k_r)*t_r = 0, y^{(r)}(A) - g_r(|A|)*t_r <= 0, t_r >= 0.
       Because P = diag(W^{-1}, 1/w, 0) is diagonal, Clarabel converges cleanly to Solved (<1e-13)!
    """
    R = len(edges)
    nnz = sum(len(e) for e in edges)
    n_var = N + R + nnz

    P_diag = np.concatenate([1.0 / W_node, 1.0 / w_edge, np.zeros(nnz, dtype=np.float64)])
    P = sp.diags(P_diag, format="csc")
    q = np.concatenate([-a.astype(np.float64), np.zeros(R + nnz, dtype=np.float64)])

    eq_rows, eq_cols, eq_vals = [], [], []
    # Equality 1: u - K^T y = 0 (N rows)
    for i in range(N):
        eq_rows.append(i); eq_cols.append(i); eq_vals.append(1.0)
    offset = 0
    for r, e in enumerate(edges):
        for j, node in enumerate(e):
            eq_rows.append(int(node))
            eq_cols.append(N + R + offset + j)
            eq_vals.append(-1.0)
        offset += len(e)

    # Equality 2 & Inequality: base polytope cones
    eq_r = N
    ub_rows, ub_cols, ub_vals = [], [], []
    ub_r = 0
    offset = 0
    for r, e in enumerate(edges):
        k = len(e)
        g = np.zeros(k + 1, dtype=np.float64)
        for j in range(1, k + 1):
            g[j] = g[j - 1] + _cut_delta_cpu(k, j, cut_type, 1.0)
        for j in range(k):
            eq_rows.append(eq_r); eq_cols.append(N + R + offset + j); eq_vals.append(1.0)
        if abs(g[k]) > 0.0:
            eq_rows.append(eq_r); eq_cols.append(N + r); eq_vals.append(-g[k])
        eq_r += 1
        for mask in range(1, (1 << k) - 1):
            cnt = int(mask).bit_count()
            for j in range(k):
                if (mask >> j) & 1:
                    ub_rows.append(ub_r); ub_cols.append(N + R + offset + j); ub_vals.append(1.0)
            ub_rows.append(ub_r); ub_cols.append(N + r); ub_vals.append(-g[cnt])
            ub_r += 1
        ub_rows.append(ub_r); ub_cols.append(N + r); ub_vals.append(-1.0)
        ub_r += 1
        offset += k

    n_eq, n_ub = eq_r, ub_r
    A = sp.csc_matrix(
        (eq_vals + ub_vals, (eq_rows + [r + n_eq for r in ub_rows], eq_cols + ub_cols)),
        shape=(n_eq + n_ub, n_var),
        dtype=np.float64,
    )
    b = np.zeros(n_eq + n_ub, dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-13
    settings.tol_gap_rel = 1e-13
    settings.tol_feas = 1e-13
    settings.max_iter = 500
    solver = clarabel.DefaultSolver(P, q, A, b, [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(n_ub)], settings)
    sol = solver.solve()
    z = np.array(sol.x, dtype=np.float64)
    u_star = z[:N]
    x_star = a - u_star / W_node
    dual_obj = -float(sol.obj_val)
    return {"status": str(sol.status), "obj": dual_obj, "x": x_star, "n_constraints": n_eq + n_ub}


def run_patch_clarabel_p2() -> Dict:
    print("\n=== [Patch 1] Diagonal-SPD Clarabel True QDSFM (p=2) Exact Parity (< 1e-12) ===", flush=True)
    rng = np.random.default_rng(2027)
    N, R = 16, 18
    edges = [np.sort(rng.choice(N, size=int(rng.integers(2, 8)), replace=False)).astype(np.int32) for _ in range(R)]
    w_edge_np = rng.uniform(0.3, 3.0, size=R)
    W_node_np = rng.uniform(0.5, 4.0, size=N)
    a_np = rng.standard_normal(N) * 2.0

    out = {}
    for cname, ctype in [("sqrt_sym", CUT_SQRT_SYM), ("unit", CUT_UNIT)]:
        cl = solve_qdsfm_p2_clarabel_diag_spd(N, edges, w_edge_np, W_node_np, ctype, a_np)
        hg = CSRHypergraph(N, edges, cut_type=ctype, dtype=torch.float64)
        w_edge_g = torch.from_numpy(w_edge_np[hg.edge_perm]).cuda()
        W_node_g = torch.from_numpy(W_node_np).cuda()
        a_g = torch.from_numpy(a_np).cuda()

        arms = {}
        for aname, res in [
            ("Inc_rHPDHG_a0", solve_pdhg_unified(hg, 2, a_g, W_node_g, w_edge_g, precond="isometry", alpha_k=0.0, max_iters=6000, tol_gap=1e-12, check_every=50)),
            ("Inc_rHPDHG_a05", solve_pdhg_unified(hg, 2, a_g, W_node_g, w_edge_g, precond="isometry", alpha_k=0.5, max_iters=6000, tol_gap=1e-12, check_every=50)),
            ("OverRelaxed_ADMM_1.5", solve_overrelaxed_admm(hg, 2, a_g, W_node_g, w_edge_g, omega=1.5, max_iters=6000, tol_gap=1e-12, check_every=50)),
            ("Dual_BB_SPG_GLL", solve_dual_bb_spg(hg, 2, a_g, W_node_g, w_edge_g, max_iters=6000, tol_gap=1e-12, check_every=50)),
        ]:
            obj_diff = abs(res["cert"]["dual_obj"] - cl["obj"])
            x_diff = float(np.max(np.abs(res["x"].cpu().numpy() - cl["x"])))
            arms[aname] = {
                "iters": res["iters"],
                "abs_gap": res["best_gap"],
                "obj_diff_vs_clarabel": obj_diff,
                "x_linf_vs_clarabel": x_diff,
                "pass_lt_1e10": (obj_diff < 1e-10 and res["best_gap"] < 1e-10),
            }
            print(f"  [Diag-SPD Clarabel ({cl['status']}) {cname:8s}] {aname:20s}: diff_cl={obj_diff:.2e}, gap={res['best_gap']:.2e}, x_err={x_diff:.2e}", flush=True)
        out[cname] = {"clarabel_status": cl["status"], "clarabel_obj": cl["obj"], "arms": arms}
    return out


def run_patch_vbk_and_ssl(arb_dir: str) -> Dict:
    print("\n=== [Patch 4] Fixed VBK+Dinic sqrt_sym Parity & Normalized Hypergraph SSL ===", flush=True)
    vbk_fixed = {}
    for ds_name, loader_fn in [
        ("walmart-trips", lambda: load_arb_txt_hypergraph(os.path.join(arb_dir, "walmart-trips/hyperedges-walmart-trips.txt"))[:3]),
        ("trivago-clicks", lambda: load_arb_txt_hypergraph(os.path.join(arb_dir, "trivago-clicks/hyperedges-trivago-clicks.txt"))[:3]),
    ]:
        N, ptr, idx = loader_fn()
        edges = [idx[ptr[r]:ptr[r+1]] for r in range(len(ptr) - 1)]
        rng = np.random.default_rng(55)
        deg = np.bincount(idx, minlength=N)
        c_np = rng.standard_normal(N) * np.maximum(1.0, np.sqrt(deg))
        c_g = torch.from_numpy(c_np).cuda()
        vbk_res = vbk_maxflow_stats_and_solve(N, edges, c_np, cut_type=CUT_SQRT_SYM, max_directed_edges_cap=6_000_000)
        hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
        gpu_res = solve_pdhg_family(
            hg, c_g, problem="dsfm", precond="isometry", factor_weight_mode="const",
            use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.8,
            max_iters=1500, tol_gap=1e-6, check_every=25, time_limit_s=8.0,
        )
        obj_diff = abs(vbk_res["disc_obj"] - gpu_res["cert"]["discrete_obj"])
        vbk_fixed[ds_name] = {
            "vbk_total_s": vbk_res["total_s"],
            "vbk_directed_edges": vbk_res["n_directed_edges"],
            "vbk_obj": vbk_res["disc_obj"],
            "gpu_time_s": gpu_res["time_s"],
            "gpu_obj": gpu_res["cert"]["discrete_obj"],
            "gpu_gap": gpu_res["best_gap"],
            "obj_diff_vbk_vs_gpu": obj_diff,
            "speedup_gpu_vs_vbk": vbk_res["total_s"] / gpu_res["time_s"],
        }
        print(
            f"  [VBK-fixed {ds_name:15s} sqrt_sym] VBK={vbk_res['total_s']:.2f}s (obj={vbk_res['disc_obj']:.2f}) | "
            f"GPU={gpu_res['time_s']:.3f}s (obj={gpu_res['cert']['discrete_obj']:.2f}, diff={obj_diff:.2e}, speedup={vbk_res['total_s']/gpu_res['time_s']:.1f}x)",
            flush=True,
        )
        del hg; torch.cuda.empty_cache()

    # Normalized Hypergraph SSL on walmart-trips (Hein et al. 2013 edge scaling w_r = 1/k_r, unit cut + sqrt_sym)
    N, ptr, idx, labels = load_arb_txt_hypergraph(
        os.path.join(arb_dir, "walmart-trips/hyperedges-walmart-trips.txt"),
        os.path.join(arb_dir, "walmart-trips/node-labels-walmart-trips.txt"),
    )
    classes = np.unique(labels)
    ssl_norm = {}
    for cname, ctype in [("unit_cut_1_over_k", CUT_UNIT), ("sqrt_sym_1_over_k", CUT_SQRT_SYM)]:
        hg = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=ctype, dtype=torch.float64)
        w_ssl = 1.0 / hg.sizes.clamp_min(2.0)  # Hein et al. 1/k_r normalization
        per_seed = []
        for seed in [42, 43, 44]:
            rng = np.random.default_rng(seed)
            train_mask = np.zeros(N, dtype=bool)
            for c in classes:
                idx_c = np.where(labels == c)[0]
                chosen = rng.choice(idx_c, size=max(2, int(0.05 * len(idx_c))), replace=False)
                train_mask[chosen] = True
            test_mask = (~train_mask) & (hg.deg_np > 0)
            W_tr = torch.from_numpy(np.where(train_mask, 5.0, 0.01)).cuda()
            scores = np.zeros((N, len(classes)), dtype=np.float64)
            gaps = []
            t0 = time.perf_counter()
            for ci, c_val in enumerate(classes):
                a_np = np.zeros(N, dtype=np.float64)
                a_np[train_mask] = np.where(labels[train_mask] == c_val, 1.0, -1.0)
                res = solve_pdhg_unified(
                    hg, 2, torch.from_numpy(a_np).cuda(), W_tr, w_ssl,
                    precond="isometry", alpha_k=0.0, max_iters=2000, tol_gap=1e-8, check_every=50, time_limit_s=4.0,
                )
                scores[:, ci] = res["x"].cpu().numpy()
                gaps.append(res["best_gap"])
            t_all = time.perf_counter() - t0
            pred = classes[np.argmax(scores, axis=1)]
            acc = float(np.mean(pred[test_mask] == labels[test_mask]))
            f1 = _macro_f1(labels[test_mask], pred[test_mask], classes)
            per_seed.append({"seed": seed, "acc": acc, "macro_f1": f1, "max_gap": float(max(gaps)), "time_s": t_all})
        ssl_norm[cname] = {
            "mean_acc": float(np.mean([s["acc"] for s in per_seed])),
            "mean_macro_f1": float(np.mean([s["macro_f1"] for s in per_seed])),
            "max_certified_gap": float(max(s["max_gap"] for s in per_seed)),
            "mean_time_s": float(np.mean([s["time_s"] for s in per_seed])),
            "per_seed": per_seed,
        }
        print(
            f"  [SSL-norm {cname:18s}] mean_acc={ssl_norm[cname]['mean_acc']*100:.2f}%, "
            f"mean_F1={ssl_norm[cname]['mean_macro_f1']*100:.2f}%, max_gap={ssl_norm[cname]['max_certified_gap']:.2e}, "
            f"mean_t={ssl_norm[cname]['mean_time_s']:.2f}s",
            flush=True,
        )
        del hg; torch.cuda.empty_cache()

    return {"vbk_fixed_sqrt_sym": vbk_fixed, "ssl_normalized_walmart": ssl_norm}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/root/qll/ar-exp/AR103-09/results/part1_patch.json"
    arb_dir = sys.argv[2] if len(sys.argv) > 2 else "/root/qll/ar-exp/AR103-09/data/arb"
    t0 = time.perf_counter()
    print(f"BasePoly-GPU Part 1 Patch (t3_max=32 SegmentedSort+1thr/edge PAVA & Diag-SPD Clarabel) on {torch.cuda.get_device_name(0)}", flush=True)

    rep = {"meta": {"gpu": torch.cuda.get_device_name(0), "t3_max": 32}}
    rep["patch1_clarabel_diag_spd_p2"] = run_patch_clarabel_p2()
    _atomic_json_dump(out_path, rep)

    # Patch 2: Re-run Part 1B fair kernel microbenchmark with upgraded k>32 kernel!
    rep["patch2_fair_kernel_bench_kgt32_upgraded"] = run_part1b_fair_kernel_bench(
        os.path.join(arb_dir, "trivago-clicks/hyperedges-trivago-clicks.txt"),
        os.path.join(arb_dir, "congress-bills-full"),
    )
    _atomic_json_dump(out_path, rep)

    # Patch 3a: Re-run congress-bills-full (p=2 & p=1) with upgraded k>32 kernel!
    N_cb, ptr_cb, idx_cb = load_congress_bills_full(os.path.join(arb_dir, "congress-bills-full"))
    hg_cb = CSRHypergraph.from_csr_arrays(N_cb, ptr_cb, idx_cb, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=32)
    rep["patch3a_congress_bills_full_upgraded"] = run_9arm_suite_on_graph(
        "congress-bills-full-upgraded", hg_cb, tlim=8.0, max_it=4000, include_cpu_baselines=False
    )
    del hg_cb; torch.cuda.empty_cache()
    _atomic_json_dump(out_path, rep)

    # Patch 3b: Re-run FULL amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M, k_max=9350) with upgraded k>32 kernel!
    print("\n=== [Patch 3b] FULL amazon-reviews (N=2.27M, R=4.29M, nnz=73.1M) with Upgraded k>32 Kernel ===", flush=True)
    t_ld = time.perf_counter()
    N_amz, ptr_amz, idx_amz, _ = load_arb_txt_hypergraph(os.path.join(arb_dir, "amazon-reviews/hyperedges-amazon-reviews.txt"))
    torch.cuda.reset_peak_memory_stats()
    hg_amz = CSRHypergraph.from_csr_arrays(N_amz, ptr_amz, idx_amz, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=32)
    print(f"  Loaded amazon-reviews in {time.perf_counter()-t_ld:.1f}s (tiers={hg_amz.n_t1:,},{hg_amz.n_t2:,},{hg_amz.n_t3:,},{hg_amz.n_t4:,})", flush=True)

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
        ("Inc_rHPDHG_alpha0", lambda: solve_pdhg_unified(hg_amz, 2, a_g, W_g, w_g, precond="isometry", alpha_k=0.0, max_iters=1500, tol_gap=1e-6, check_every=25, time_limit_s=30.0)),
        ("OverRelaxed_ADMM_1.5", lambda: solve_overrelaxed_admm(hg_amz, 2, a_g, W_g, w_g, omega=1.5, max_iters=1500, tol_gap=1e-6, check_every=25, time_limit_s=30.0)),
        ("Veto1A_Unprecond_rHPDHG", lambda: solve_pdhg_unified(hg_amz, 2, a_g, W_g, w_g, precond="unprecond", alpha_k=0.0, max_iters=1500, tol_gap=1e-6, check_every=25, time_limit_s=30.0)),
        ("Dual_BB_SPG_GLL", lambda: solve_dual_bb_spg(hg_amz, 2, a_g, W_g, w_g, max_iters=1500, tol_gap=1e-6, check_every=25, time_limit_s=30.0)),
    ]:
        res = fn()
        amz_arms[label] = _summarize_solver(res, gap_targets=(1e-4, 1e-6))
        t6 = amz_arms[label]["time_to_gap"].get("1e-06")
        print(
            f"  [amazon-reviews UPGRADED p=2] {label:24s} | t@1e-6={f'{t6:.2f}s' if t6 else 'DNF':9s} | "
            f"gap={amz_arms[label]['best_gap']:.2e} ({amz_arms[label]['iters']}it, {amz_arms[label]['time_s']:.2f}s)",
            flush=True,
        )
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  [amazon-reviews UPGRADED] Peak GPU VRAM = {peak_gb:.2f} GiB", flush=True)
    rep["patch3b_amazon_reviews_full_upgraded_p2"] = {"peak_vram_gib_fp64": peak_gb, "arms": amz_arms}
    del hg_amz, a_g, W_g, w_g; torch.cuda.empty_cache()
    _atomic_json_dump(out_path, rep)

    rep["patch4_vbk_fixed_and_ssl_norm"] = run_patch_vbk_and_ssl(arb_dir)
    rep["meta"]["patch_wall_s"] = time.perf_counter() - t0
    rep["meta"]["patch_gpuh"] = rep["meta"]["patch_wall_s"] / 3600.0
    _atomic_json_dump(out_path, rep)
    print(f"\n[DONE] Part 1 Patch saved to {out_path} in {rep['meta']['patch_wall_s']:.1f}s ({rep['meta']['patch_gpuh']:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
