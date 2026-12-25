"""
Stage-0b Real-World Non-Synthetic Benchmark Suite (AR107-06 TropMET)
====================================================================
Runs all comparative arms strictly on the SAME physical A100-80GB GPU (G12),
strict FP32 (allow_tf32=False) bulk + native A100 FP64 certification & gap audit:
  Suite 1 — Dense Weighted Correlation Clustering LP Relaxations (MET_n^CC):
    - Cora-Dense-CC (n=2,708, real Planetoid citations + TF-IDF)
    - 20Newsgroups-Dense-CC (n=4,096 & n=8,192, real TF-IDF + mutual-kNN)
    - CIFAR10-Deep-CC (n=4,096 & n=8,192, real pretrained visual features + mutual-kNN)
    + Pivot+LocalSearch, ClusterFuG-style feature greedy, and TropMET LP-Rounding with certified dual ratio
  Suite 2 — Real Non-Euclidean Metric Repair (M_n, l2 & l1, up to n=16,384 / 2.20e12 triangles):
    - 20Newsgroups Unsquared Jensen-Shannon Divergence l2 (n=4,096 & n=8,192)
    - 20Newsgroups Bray-Curtis Dissimilarity l1 (n=4,096)
    - CIFAR-10 Squared-Cosine Dissimilarity l2 (n=4,096, n=8,192, and n=16,384!)
    + Same-oracle GPU steelmen (Dual-FISTA, Weight-Aware PDHG, GPU-PAF-Pierra, Ruiz-PDHG, Unprecond-PDHG)
    + MetricEmbedding (ICML 2025) & GPU Floyd-Warshall & Multi-Core CPU PAF/RVG/HLWB
    + Downstream Exact BallTree k-NN Pruning & Zero-False-Miss Verification
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

import numpy as np
import torch
from sklearn.neighbors import BallTree

from baselines_tropmet import (
    _eval_cc_clustering_cost,
    _local_search_cc,
    run_cc_pivot_and_rounding,
    solve_cpu_hlwb_l2,
    solve_cpu_paf_l2,
    solve_cpu_rvg_parallel,
    solve_gpu_floyd_warshall,
    solve_gpu_metric_embedding,
)
from data_loaders_tropmet import (
    load_20newsgroups_features,
    load_cifar10_visual_features,
    load_cora_cc_instance,
    load_real_cclp_from_features,
    load_real_nonmetric_repair,
)
from tropmet_core import (
    ProblemData,
    TropMETConfig,
    enforce_strict_fp32,
    solve_tropmet,
    vec_to_sym_mat,
)


def _compact(res: Dict[str, object]) -> Dict[str, object]:
    return {k: v for k, v in res.items() if k not in ("d_lifted", "history")}


def run_clusterfug_feature_greedy(
    prob: ProblemData, X_feat: np.ndarray, seed: int = 42
) -> Dict[str, float]:
    """
    ClusterFuG-style (arXiv:2301.12159) factorized inner-product greedy clustering baseline:
    Uses node feature similarities (cosine kNN seeding + greedy centroid merge + local search)
    without solving the dense O(n^3) LP or producing any dual lower bound.
    """
    t0 = time.perf_counter()
    n = prob.n
    rng = np.random.default_rng(seed)
    X_n = X_feat / np.maximum(1e-8, np.linalg.norm(X_feat, axis=1, keepdims=True))
    # Fast greedy feature-based clustering (seed clusters by cosine threshold on factorized features)
    order = rng.permutation(n)
    labels = np.full(n, -1, dtype=np.int32)
    centroids = []
    cid = 0
    # Estimate similarity threshold from random pairs
    idx_a = rng.integers(0, n, size=20000)
    idx_b = rng.integers(0, n, size=20000)
    sim_thr = float(np.quantile(np.sum(X_n[idx_a] * X_n[idx_b], axis=1), 0.85))
    for u in order:
        if len(centroids) == 0:
            labels[u] = 0
            centroids.append(X_n[u].copy())
            cid = 1
        else:
            C_arr = np.asarray(centroids)  # [K, d]
            sims = C_arr @ X_n[u]
            best_k = int(np.argmax(sims))
            if sims[best_k] >= sim_thr:
                labels[u] = best_k
            else:
                if cid < 256:
                    labels[u] = cid
                    centroids.append(X_n[u].copy())
                    cid += 1
                else:
                    labels[u] = best_k

    C_mat = vec_to_sym_mat(prob.c.to(torch.float64), n, diag_val=0.0).cpu().numpy()
    cost_raw = _eval_cc_clustering_cost(C_mat, float(prob.c_const), labels)
    lbl_ls = _local_search_cc(C_mat, labels, max_passes=2)
    cost_ls = _eval_cc_clustering_cost(C_mat, float(prob.c_const), lbl_ls)
    return {
        "clusterfug_greedy_raw_cost": float(cost_raw),
        "clusterfug_greedy_ls_cost": float(cost_ls),
        "time_s": time.perf_counter() - t0,
        "dual_lower_bound": None,  # Heuristic provides zero dual certificate
    }


def verify_balltree_knn_pruning(
    D_raw: np.ndarray, D_repaired: np.ndarray, k: int = 10, n_queries: int = 200, seed: int = 42
) -> Dict[str, float]:
    """
    Downstream exact metric-tree verification:
    Compare BallTree (precomputed metric) on raw non-metric D_raw vs TropMET-repaired D_repaired.
    Measures false misses vs brute-force exact k-NN and pruning ratio!
    """
    n = D_raw.shape[0]
    rng = np.random.default_rng(seed)
    q_idx = rng.choice(n, size=min(n_queries, n), replace=False)

    # Custom distance callback counting distance evaluations!
    def _eval_tree(D_mat: np.ndarray) -> Dict[str, float]:
        # Ground truth exact k-NN under D_mat
        gt_nbrs = np.argsort(D_mat[q_idx], axis=1)[:, :k]

        # Build BallTree using integer indices and metric lookup
        counter = {"calls": 0}
        def _dist_fn(a, b):
            counter["calls"] += 1
            return float(D_mat[int(a[0]), int(b[0])])

        pts = np.arange(n, dtype=np.float64)[:, None]
        tree = BallTree(pts, leaf_size=20, metric="pyfunc", func=_dist_fn)
        counter["calls"] = 0
        _, ind = tree.query(pts[q_idx], k=k)
        evals_per_q = counter["calls"] / len(q_idx)

        # Check exact top-k recall vs brute-force under D_mat
        hits = 0
        for row_i in range(len(q_idx)):
            hits += len(set(ind[row_i].tolist()) & set(gt_nbrs[row_i].tolist()))
        recall = hits / (len(q_idx) * k)
        return {
            "exact_knn_recall": float(recall),
            "false_miss_rate": float(1.0 - recall),
            "avg_dist_evals_per_query": float(evals_per_q),
            "pruning_fraction": float(1.0 - evals_per_q / n),
        }

    raw_stats = _eval_tree(D_raw)
    rep_stats = _eval_tree(D_repaired)
    return {"raw_nonmetric": raw_stats, "tropmet_repaired": rep_stats}


def run_suite1_real_cclp(seed: int = 42) -> Dict[str, object]:
    print("\n================ SUITE 1: REAL DENSE WEIGHTED CORRELATION CLUSTERING LP ================")
    results = {}

    # 1. Cora-Dense-CC (n=2,708)
    print("\n--- [1/5] Cora-Dense-CC (n=2,708, real Planetoid citations + TF-IDF) ---")
    prob_cora, meta_cora = load_cora_cc_instance()
    results["cora_cc_2708"] = _run_cc_instance(prob_cora, meta_cora, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"], max_time_s=60.0, seed=seed)
    del prob_cora
    torch.cuda.empty_cache()

    # 2. 20Newsgroups-Dense-CC (n=4,096 & n=8,192)
    for n, t_cap, modes in [
        (4096, 120.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]),
        (8192, 180.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]),
    ]:
        print(f"\n--- 20Newsgroups-Dense-CC (n={n}, real TF-IDF + mutual-kNN) ---")
        X_ng, _, _ = load_20newsgroups_features(n, n_features=256, seed=seed)
        prob_ng, meta_ng = load_real_cclp_from_features(f"20Newsgroups-CC-{n}", X_ng, pos_quantile=0.88, knn_boost=2.0)
        results[f"newsgroups20_cc_{n}"] = _run_cc_instance(prob_ng, meta_ng, modes, max_time_s=t_cap, seed=seed)
        del prob_ng
        torch.cuda.empty_cache()

    # 3. CIFAR10-Deep-CC (n=4,096 & n=8,192)
    for n, t_cap, modes in [
        (4096, 120.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]),
        (8192, 180.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]),
    ]:
        print(f"\n--- CIFAR10-Deep-CC (n={n}, real visual features + mutual-kNN) ---")
        X_cf, _ = load_cifar10_visual_features(n, seed=seed)
        prob_cf, meta_cf = load_real_cclp_from_features(f"CIFAR10-CC-{n}", X_cf, pos_quantile=0.88, knn_boost=2.0)
        results[f"cifar10_cc_{n}"] = _run_cc_instance(prob_cf, meta_cf, modes, max_time_s=t_cap, seed=seed)
        del prob_cf
        torch.cuda.empty_cache()

    return results


def _run_cc_instance(
    prob: ProblemData, meta: Dict[str, object], modes: List[str], max_time_s: float, seed: int
) -> Dict[str, object]:
    inst_res = {"meta": {k: v for k, v in meta.items() if k != "X_feat"}}
    d_lp_best = None
    dual_lb_best = None

    for mode in modes:
        cfg = TropMETConfig(
            mode=mode,
            tol_gap=1e-3,
            tol_feas=1e-5,
            max_outer_rounds=220,
            inner_iters_base=300,
            inner_iters_max=700,
            max_time_s=max_time_s,
            alpha_max=2.5,
            fp64_polish=True,
            fp64_polish_rounds=10,
            fp64_polish_inner=300,
        )
        res = solve_tropmet(prob, cfg)
        c = res["cert"]
        print(
            f"  {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
            f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} "
            f"p={c['primal_lifted']:.1f} g={c['dual_lb']:.1f} |A|/E={res['peak_active_ratio']:.2f} "
            f"dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB"
        )
        if mode == "tropmet_pdhg":
            d_lp_best = res["d_lifted"]
            dual_lb_best = c["dual_lb"]
        inst_res[mode] = _compact(res)
        torch.cuda.empty_cache()

    # Rounding + Pivot+LS + ClusterFuG-style feature greedy (up to n=4096 for fast CPU eval; for n=8192 run 2 trials)
    n_trials = 4 if prob.n <= 4096 else 2
    cc_round = run_cc_pivot_and_rounding(prob, d_lp=d_lp_best, dual_lb=dual_lb_best, seed=seed, n_trials=n_trials)
    cfug = run_clusterfug_feature_greedy(prob, meta["X_feat"], seed=seed)
    if dual_lb_best and dual_lb_best > 1e-12:
        cfug["certified_approx_ratio_via_tropmet_dual"] = cfug["clusterfug_greedy_ls_cost"] / dual_lb_best
    print(
        f"  [Rounding & Heuristics] dual_LB={dual_lb_best:.1f} | pivot_ls={cc_round['pivot_ls_cost']:.1f} "
        f"| clusterfug_ls={cfug['clusterfug_greedy_ls_cost']:.1f} | lp_round_ls={cc_round['lp_round_ls_cost']:.1f} "
        f"| cert_ratio(LP-round)={cc_round.get('certified_approx_ratio_lp_round_ls', -1):.4f}"
    )
    inst_res["cc_rounding"] = cc_round
    inst_res["clusterfug_baseline"] = cfug
    return inst_res


def run_suite2_real_metric_repair(seed: int = 42) -> Dict[str, object]:
    print("\n================ SUITE 2: REAL NON-EUCLIDEAN METRIC REPAIR (UP TO n=16,384) ================")
    results = {}

    # Warmup Numba JIT before CPU timing
    p_warm, _ = load_real_nonmetric_repair("20newsgroups", 64, dissim="js", problem_type="l2", n_hubs=2, seed=seed)
    solve_cpu_paf_l2(p_warm, tol_feas=1e-3, max_time_s=5.0, max_rounds=2)
    solve_cpu_rvg_parallel(p_warm, tol_feas=1e-3, max_time_s=5.0, max_sweeps=2)
    solve_cpu_hlwb_l2(p_warm, tol_feas=1e-3, max_time_s=5.0)
    del p_warm

    # 1. 20Newsgroups Real Unsquared Jensen-Shannon Divergence l2 (n=4,096 & n=8,192)
    for n, t_cap, run_cpu, run_me in [(4096, 90.0, True, True), (8192, 180.0, False, False)]:
        print(f"\n--- 20Newsgroups-JS-l2 (n={n}, naturally non-metric unsquared JS + 12 hubs) ---")
        prob, meta = load_real_nonmetric_repair("20newsgroups", n, dissim="js", problem_type="l2", n_hubs=12, seed=seed)
        modes = ["tropmet", "tropmet_pdhg", "tropmet_dual_fista", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"]
        inst_res = {"meta": {k: v for k, v in meta.items() if k != "labels"}}
        d_repaired_best = None
        g_star = None
        trop_time = None

        for mode in modes:
            cfg = TropMETConfig(
                mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=100,
                inner_iters_base=250, inner_iters_max=600, max_time_s=t_cap,
                alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=8, fp64_polish_inner=250,
            )
            res = solve_tropmet(prob, cfg)
            c = res["cert"]
            print(
                f"  {mode:18s} ({res['engine_mode']:18s}) | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
                f"| gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.1f} g={c['dual_lb']:.1f} "
                f"|A|/E={res['peak_active_ratio']:.2f} dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB"
            )
            if mode == "tropmet":
                d_repaired_best = res["d_lifted"]
                g_star = c["dual_lb"]
                trop_time = res["wall_time_s"]
            inst_res[mode] = _compact(res)
            torch.cuda.empty_cache()

        # MetricEmbedding (ICML'25) & Floyd-Warshall on real non-Euclidean JS (n=4096)
        if run_me:
            fw = solve_gpu_floyd_warshall(prob)
            fw_sub = (fw["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
            print(f"  GPU Floyd-Warshall | t={fw['wall_time_s']:6.2f}s | p={fw['cert']['primal_lifted']:.1f} | rel_subopt={fw_sub*100:.2f}%")
            inst_res["gpu_floyd_warshall"] = {**fw, "rel_subopt_vs_dual_lb": fw_sub}
            for var, r in [("ta_maxplus", 128), ("ta_maxplus", 256), ("linf_tropical", 256)]:
                me = solve_gpu_metric_embedding(prob, rank=r, variant=var, n_steps=250, lr=0.05, max_time_s=45.0, seed=seed)
                sub = (me["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
                print(f"  ME-{var:13s} r={r:3d} | t={me['wall_time_s']:6.2f}s | p={me['cert']['primal_lifted']:.1f} | rel_subopt={sub*100:.2f}%")
                inst_res[me["method"]] = {**me, "rel_subopt_vs_dual_lb": sub}
                torch.cuda.empty_cache()

        # Multi-core CPU PAF / RVG / HLWB on real n=4096
        if run_cpu:
            paf = solve_cpu_paf_l2(prob, tol_feas=1e-4, max_time_s=75.0, max_rounds=25)
            rvg = solve_cpu_rvg_parallel(prob, tol_feas=1e-4, max_time_s=75.0, max_sweeps=15)
            hlwb = solve_cpu_hlwb_l2(prob, tol_feas=1e-4, max_time_s=75.0)
            for lbl, cr in [("CPU PAF", paf), ("CPU RVG", rvg), ("CPU HLWB", hlwb)]:
                sub = (cr["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
                print(f"  {lbl:18s} | t={cr['wall_time_s']:6.2f}s | p_lift={cr['cert']['primal_lifted']:.1f} | subopt={sub*100:.1f}% | d_raw={cr['cert']['delta_raw_fp64']:.2e}")
            inst_res["cpu_paf"] = paf
            inst_res["cpu_rvg"] = rvg
            inst_res["cpu_hlwb"] = hlwb

            # Downstream Exact BallTree k-NN verification on a 2048-node submatrix for fast exact counting
            D_raw_np = vec_to_sym_mat(prob.d0.to(torch.float64), n, diag_val=0.0).cpu().numpy()[:1500, :1500]
            D_rep_np = vec_to_sym_mat(d_repaired_best.to(torch.float64), n, diag_val=0.0).cpu().numpy()[:1500, :1500]
            bt = verify_balltree_knn_pruning(D_raw_np, D_rep_np, k=10, n_queries=150, seed=seed)
            print(
                f"  [BallTree k-NN n=1500] raw_false_miss={bt['raw_nonmetric']['false_miss_rate']*100:.2f}% "
                f"| tropmet_false_miss={bt['tropmet_repaired']['false_miss_rate']*100:.2f}% "
                f"| pruning={bt['tropmet_repaired']['pruning_fraction']*100:.1f}%"
            )
            inst_res["balltree_knn"] = bt

        results[f"newsgroups20_js_l2_{n}"] = inst_res
        del prob
        torch.cuda.empty_cache()

    # 2. 20Newsgroups Real Bray-Curtis Dissimilarity l1 (n=4,096)
    print("\n--- 20Newsgroups-BrayCurtis-l1 (n=4,096, naturally non-metric BC + 12 hubs) ---")
    prob_bc, meta_bc = load_real_nonmetric_repair("20newsgroups", 4096, dissim="bray_curtis", problem_type="l1", n_hubs=12, seed=seed)
    bc_res = {"meta": {k: v for k, v in meta_bc.items() if k != "labels"}}
    g_bc = None
    for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]:
        cfg = TropMETConfig(mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=100, inner_iters_base=250, inner_iters_max=600, max_time_s=90.0, alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=8, fp64_polish_inner=250)
        res = solve_tropmet(prob_bc, cfg)
        c = res["cert"]
        print(f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s | gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.1f} g={c['dual_lb']:.1f} |A|/E={res['peak_active_ratio']:.2f} dmax={res['peak_max_deg']}")
        if mode == "tropmet_pdhg":
            g_bc = c["dual_lb"]
        bc_res[mode] = _compact(res)
        torch.cuda.empty_cache()
    me_bc = solve_gpu_metric_embedding(prob_bc, rank=256, variant="ta_maxplus", n_steps=250, lr=0.05, max_time_s=45.0, seed=seed)
    bc_sub = (me_bc["cert"]["primal_lifted"] - g_bc) / max(1.0, abs(g_bc))
    print(f"  ME-ta_maxplus r=256| t={me_bc['wall_time_s']:6.2f}s | p={me_bc['cert']['primal_lifted']:.1f} | rel_subopt={bc_sub*100:.2f}%")
    bc_res["me_ta_r256"] = {**me_bc, "rel_subopt_vs_dual_lb": bc_sub}
    results["newsgroups20_bc_l1_4096"] = bc_res
    del prob_bc
    torch.cuda.empty_cache()

    # 3. CIFAR-10 Real Squared-Cosine Non-Euclidean Repair (n=4,096, n=8,192, AND n=16,384 / 2.20e12 triangles!)
    for n, t_cap, modes in [
        (4096, 90.0, ["tropmet", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"]),
        (8192, 180.0, ["tropmet_pdhg", "gpu_paf_pierra", "unprecond_pdhg"]),
        (16384, 360.0, ["tropmet_pdhg"]),  # 134M edges, 2.20 TRILLION implicit triangle constraints!
    ]:
        print(f"\n--- CIFAR10-SqCos-l2 (n={n}, E={n*(n-1)//2}, 3*C(n,3)={n*(n-1)*(n-2)//2:.2e}) ---")
        prob_cf, meta_cf = load_real_nonmetric_repair("cifar10", n, dissim="sq_cosine", problem_type="l2", n_hubs=16 if n <= 8192 else 24, seed=seed)
        cf_res = {"meta": {k: v for k, v in meta_cf.items() if k != "labels"}}
        for mode in modes:
            cfg = TropMETConfig(
                mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=90 if n < 16384 else 50,
                inner_iters_base=250, inner_iters_max=500, max_time_s=t_cap,
                alpha_max=2.5 if n <= 8192 else 2.0,
                fp64_polish=True, fp64_polish_rounds=6 if n < 16384 else 3, fp64_polish_inner=200,
                verbose=(n == 16384),
            )
            res = solve_tropmet(prob_cf, cfg)
            c = res["cert"]
            print(
                f"  {mode:18s} ({res['engine_mode']:18s}) | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
                f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f} cert={res['t_cert_fp64_s']:.2f}) | "
                f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} d_lift={c['delta_lifted_fp64']:.2e} "
                f"|A|/E={res['peak_active_ratio']:.2f} dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB"
            )
            cf_res[mode] = _compact(res)
            torch.cuda.empty_cache()
        results[f"cifar10_sqcos_l2_{n}"] = cf_res
        del prob_cf
        torch.cuda.empty_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="/home/ma-user/qll/ar-exp/AR107-06/results/stage0b_results.json")
    args = parser.parse_args()

    enforce_strict_fp32()
    t0 = time.perf_counter()
    print(f"Stage-0b AR107-06 TropMET Real-World Suite | Device={torch.cuda.get_device_name(0)} | allow_tf32={torch.backends.cuda.matmul.allow_tf32}")

    # Warmup Triton JIT kernels on tiny n=64 before timing any real arm (G12 fair timing!)
    pw, _ = load_real_nonmetric_repair("20newsgroups", 64, dissim="js", problem_type="l2", n_hubs=2, seed=args.seed)
    solve_tropmet(pw, TropMETConfig(mode="tropmet_pdhg", max_outer_rounds=2, inner_iters_base=20, fp64_polish=True, fp64_polish_rounds=1, fp64_polish_inner=20))
    solve_tropmet(pw, TropMETConfig(mode="tropmet_dual_fista", max_outer_rounds=2, inner_iters_base=20, fp64_polish=False))
    del pw
    torch.cuda.empty_cache()

    out = {
        "idea_id": "AR107-06",
        "stage": "stage0b",
        "probe_seed": args.seed,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "suite2_real_metric_repair": run_suite2_real_metric_repair(seed=args.seed),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Checkpoint] Suite 2 saved to {args.out}")

    out["suite1_real_cclp"] = run_suite1_real_cclp(seed=args.seed)
    out["total_wall_s"] = time.perf_counter() - t0

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== Stage-0b finished in {out['total_wall_s']:.1f}s -> {args.out} ===")


if __name__ == "__main__":
    main()
