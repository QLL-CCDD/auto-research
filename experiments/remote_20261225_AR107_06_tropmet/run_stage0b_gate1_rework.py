"""
AR107-06 (TropMET) Gate-1 Surgical Rework Suite (<= 0.60 GPUh total with unit_verify.json):
  - A4: Calibrated & vectorized MetricEmbedding (ICML 2025) steelman rerun on 20NG-JS-l2 4k (hubs=12),
        20NG-BC-l1 4k (hubs=12), and pure-organic CIFAR10-SqCos-l2 4k (hubs=0).
  - A3a: Pure-organic (n_hubs=0) real non-Euclidean benchmarks: 20NG-JS-l2 4k (and 8k if non-trivial),
        CIFAR10-SqCos-l2 4k natural [0, 0.50] scale (symmetric 60s cap).
  - A3b: High-dmax atomic_pdhg vs 3-tier Counting-Scatter CSR on n=8,192 (20NG-JS-l2 8k dmax=4764
        and 20NG-CC 8k dmax=4423).
  - A2: Bug-fixed symmetric-budget reruns of 20NG-CC 4k (90s), CIFAR10-CC 4k (90s), and 20NG-CC 8k
        (260s across ALL 4 arms: tropmet_pdhg, ruiz_pdhg, unprecond_pdhg, atomic_pdhg).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch

from tropmet_core import (
    TropMETConfig,
    enforce_strict_fp32,
    solve_tropmet,
    triton_min_plus_separation,
)
from baselines_tropmet import solve_gpu_metric_embedding
from data_loaders_tropmet import (
    load_20newsgroups_features,
    load_cifar10_visual_features,
    load_real_cclp_from_features,
    load_real_nonmetric_repair,
)


def _slim(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("d_lifted", "history")}


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    enforce_strict_fp32()
    device = "cuda"
    t0_all = time.perf_counter()

    out = {
        "idea_id": "AR107-06",
        "stage": "stage0b_gate1_rework",
        "probe_seed": args.seed,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": False,
        "a3_pure_organic_metric_repair": {},
        "a3_n8192_atomic_vs_csr": {},
        "a4_metric_embedding_calibrated": {},
        "a2_symmetric_cclp_reruns": {},
    }
    print(f"Gate-1 Rework Suite | Device={out['device']} | allow_tf32=False", flush=True)

    # =========================================================================
    # A3a: Pure-Organic (n_hubs=0) Real Non-Euclidean Benchmarks
    # =========================================================================
    print("\n================ A3a: PURE ORGANIC REAL METRIC REPAIR (n_hubs=0) ================", flush=True)
    prob_ng0, meta_ng0 = load_real_nonmetric_repair(
        "20newsgroups", 4096, dissim="js", problem_type="l2",
        missing_rate=0.0, n_hubs=0, seed=args.seed, device=device, normalize_mode="median",
    )
    init_delta, init_v, _ = triton_min_plus_separation(prob_ng0.d0.to(torch.float64), 4096, return_witness=True)
    n_viol_edges = int((init_v > 1e-6).sum().item())
    print(
        f"--- 20NG-JS-l2 ORGANIC (n=4096, n_hubs=0): init_max_viol={init_delta:.4e}, viol_edges={n_viol_edges}/{prob_ng0.E} ({100.0*n_viol_edges/prob_ng0.E:.4f}%) ---",
        flush=True,
    )
    entry_ng0 = {
        "meta": {k: v for k, v in meta_ng0.items() if k != "labels"},
        "init_max_viol_fp64": float(init_delta),
        "init_viol_edges_gt_1e6": n_viol_edges,
        "init_viol_edge_frac": float(n_viol_edges / prob_ng0.E),
    }
    if init_delta > 1e-5:
        for mode in ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"]:
            cfg = TropMETConfig(
                mode=mode, tol_gap=1e-4, tol_feas=1e-5, max_outer_rounds=40,
                inner_iters_base=200, inner_iters_max=500, max_time_s=30.0,
                alpha_max=1.5, fp64_polish=True, fp64_polish_rounds=5, fp64_polish_inner=600,
            )
            res = solve_tropmet(prob_ng0, cfg)
            entry_ng0[mode] = _slim(res)
            c = res["cert"]
            print(
                f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:5.2f}s | "
                f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.4f} "
                f"g={c['dual_lb']:.4f} |A|/E={res['peak_active_ratio']:.4f} dmax={res['peak_max_deg']}",
                flush=True,
            )
    out["a3_pure_organic_metric_repair"]["newsgroups20_js_l2_4096_organic"] = entry_ng0
    _save(out, args.out)
    del prob_ng0, init_v
    torch.cuda.empty_cache()

    # Pure organic CIFAR10-SqCos-l2 (n=4096, n_hubs=0, natural [0,0.50] scale)
    prob_cf0, meta_cf0 = load_real_nonmetric_repair(
        "cifar10", 4096, dissim="sq_cosine", problem_type="l2",
        missing_rate=0.0, n_hubs=0, seed=args.seed, device=device, normalize_mode="natural",
    )
    init_d_cf, init_v_cf, _ = triton_min_plus_separation(prob_cf0.d0.to(torch.float64), 4096, return_witness=True)
    n_viol_cf = int((init_v_cf > 1e-6).sum().item())
    print(
        f"\n--- CIFAR10-SqCos-l2 ORGANIC (n=4096, n_hubs=0, natural scale): init_max_viol={init_d_cf:.4e}, viol_edges={n_viol_cf}/{prob_cf0.E} ({100.0*n_viol_cf/prob_cf0.E:.2f}%) ---",
        flush=True,
    )
    entry_cf0 = {
        "meta": {k: v for k, v in meta_cf0.items() if k != "labels"},
        "init_max_viol_fp64": float(init_d_cf),
        "init_viol_edges_gt_1e6": n_viol_cf,
        "init_viol_edge_frac": float(n_viol_cf / prob_cf0.E),
    }
    dual_lb_cf0 = 0.0
    for mode in ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"]:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=90,
            inner_iters_base=200, inner_iters_max=500, max_time_s=50.0,
            alpha_max=1.35, fp64_polish=True, fp64_polish_rounds=3, fp64_polish_inner=600,
        )
        res = solve_tropmet(prob_cf0, cfg)
        entry_cf0[mode] = _slim(res)
        c = res["cert"]
        dual_lb_cf0 = max(dual_lb_cf0, c["dual_lb"])
        print(
            f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:5.2f}s | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.4f} "
            f"g={c['dual_lb']:.4f} |A|/E={res['peak_active_ratio']:.2f} dmax={res['peak_max_deg']}",
            flush=True,
        )
    out["a3_pure_organic_metric_repair"]["cifar10_sqcos_l2_4096_organic"] = entry_cf0

    # A4 part 1: Calibrated MetricEmbedding on organic CIFAR10-SqCos-l2 4k
    print("\n================ A4: CALIBRATED METRICEMBEDDING (ICML 2025) ================", flush=True)
    me_cf0 = solve_gpu_metric_embedding(prob_cf0, rank=256, variant="ta_maxplus", n_steps=800, lr=0.03, max_time_s=45.0, seed=args.seed)
    me_cf0["rel_subopt_vs_dual_lb"] = (me_cf0["cert"]["primal_lifted"] - dual_lb_cf0) / max(1e-12, dual_lb_cf0)
    print(
        f"  CIFAR10-SqCos-4k (organic) ME-ta r=256 | steps={me_cf0['steps_done']} t={me_cf0['wall_time_s']:.2f}s | "
        f"p={me_cf0['cert']['primal_lifted']:.4f} vs dual_LB={dual_lb_cf0:.4f} (rel_subopt={100.0*me_cf0['rel_subopt_vs_dual_lb']:.2f}%)",
        flush=True,
    )
    out["a4_metric_embedding_calibrated"]["cifar10_sqcos_4k_organic_ta_r256"] = me_cf0
    _save(out, args.out)
    del prob_cf0, init_v_cf
    torch.cuda.empty_cache()

    # A4 part 2: Calibrated MetricEmbedding on 20NG-JS-l2 4k (hubs=12) & 20NG-BC-l1 4k (hubs=12)
    prob_js12, _ = load_real_nonmetric_repair("20newsgroups", 4096, dissim="js", problem_type="l2", n_hubs=12, seed=args.seed, device=device)
    dual_lb_js12 = 9.076505679
    for var in ["ta_maxplus", "linf_tropical"]:
        me_r = solve_gpu_metric_embedding(prob_js12, rank=256, variant=var, n_steps=800, lr=0.03, max_time_s=45.0, seed=args.seed)
        me_r["rel_subopt_vs_dual_lb"] = (me_r["cert"]["primal_lifted"] - dual_lb_js12) / max(1e-12, dual_lb_js12)
        print(
            f"  20NG-JS-l2-4k (hubs=12)    ME-{var:13s} r=256 | steps={me_r['steps_done']} t={me_r['wall_time_s']:.2f}s | "
            f"p={me_r['cert']['primal_lifted']:.2f} vs dual_LB={dual_lb_js12:.2f} (rel_subopt={100.0*me_r['rel_subopt_vs_dual_lb']:.1f}%)",
            flush=True,
        )
        out["a4_metric_embedding_calibrated"][f"20ng_js_l2_4k_hubs12_{var}_r256"] = me_r
    del prob_js12
    torch.cuda.empty_cache()

    prob_bc12, _ = load_real_nonmetric_repair("20newsgroups", 4096, dissim="bray_curtis", problem_type="l1", n_hubs=12, seed=args.seed, device=device)
    dual_lb_bc12 = 82.3182095
    me_bc = solve_gpu_metric_embedding(prob_bc12, rank=256, variant="ta_maxplus", n_steps=800, lr=0.03, max_time_s=45.0, seed=args.seed)
    me_bc["rel_subopt_vs_dual_lb"] = (me_bc["cert"]["primal_lifted"] - dual_lb_bc12) / max(1e-12, dual_lb_bc12)
    print(
        f"  20NG-BC-l1-4k (hubs=12)    ME-ta_maxplus    r=256 | steps={me_bc['steps_done']} t={me_bc['wall_time_s']:.2f}s | "
        f"p={me_bc['cert']['primal_lifted']:.2f} vs dual_LB={dual_lb_bc12:.2f} (rel_subopt={100.0*me_bc['rel_subopt_vs_dual_lb']:.1f}%)",
        flush=True,
    )
    out["a4_metric_embedding_calibrated"]["20ng_bc_l1_4k_hubs12_ta_r256"] = me_bc
    _save(out, args.out)
    del prob_bc12
    torch.cuda.empty_cache()

    # =========================================================================
    # A3b part 1: High-dmax atomic_pdhg vs 3-tier CSR at n=8,192 (20NG-JS-l2 8k, dmax=4764)
    # =========================================================================
    print("\n================ A3b: n=8,192 ATOMIC vs 3-TIER CSR (20NG-JS-l2 8k, dmax=4764) ================", flush=True)
    prob_js8, meta_js8 = load_real_nonmetric_repair("20newsgroups", 8192, dissim="js", problem_type="l2", n_hubs=12, seed=args.seed, device=device)
    entry_a3 = {"meta": {k: v for k, v in meta_js8.items() if k != "labels"}}
    for mode in ["tropmet_pdhg", "atomic_pdhg", "tropmet_dual_fista"]:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-4, tol_feas=1e-5, max_outer_rounds=40,
            inner_iters_base=200, inner_iters_max=500, max_time_s=60.0,
            alpha_max=1.5, fp64_polish=True, fp64_polish_rounds=5, fp64_polish_inner=600,
        )
        res = solve_tropmet(prob_js8, cfg)
        entry_a3[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:5.2f}s "
            f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} dmax={res['peak_max_deg']} iters={res['total_inner_iters']}",
            flush=True,
        )
    out["a3_n8192_atomic_vs_csr"]["newsgroups20_js_l2_8192_hubs12"] = entry_a3
    _save(out, args.out)
    del prob_js8
    torch.cuda.empty_cache()

    # =========================================================================
    # A2 (+ A3b part 2): Bug-Fixed Symmetric-Budget CC-LP Reruns (4k & 8k)
    # =========================================================================
    print("\n================ A2: SYMMETRIC BUG-FIXED CC-LP RERUNS (20NG-4k, CIFAR10-4k, 20NG-8k) ================", flush=True)
    # 1) 20NG-CC 4k (symmetric 90s cap across 4 arms)
    X_ng4, _, _ = load_20newsgroups_features(4096, n_features=256, seed=args.seed)
    prob_ng4, meta_ng4 = load_real_cclp_from_features("20Newsgroups-CC-4096", X_ng4, pos_quantile=0.88, knn_boost=2.0, device=device)
    print("\n--- 20NG-CC 4k (Symmetric 90s Cap, Fixed Phase-2 Polish) ---", flush=True)
    e_ng4 = {"meta": {k: v for k, v in meta_ng4.items() if k != "X_feat"}}
    for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"]:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=180,
            inner_iters_base=300, inner_iters_max=700, max_time_s=90.0,
            alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=10, fp64_polish_inner=400,
        )
        res = solve_tropmet(prob_ng4, cfg)
        e_ng4[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
            f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.1f} g={c['dual_lb']:.1f} dmax={res['peak_max_deg']}",
            flush=True,
        )
    out["a2_symmetric_cclp_reruns"]["newsgroups20_cc_4096_sym90s"] = e_ng4
    _save(out, args.out)
    del prob_ng4
    torch.cuda.empty_cache()

    # 2) CIFAR10-CC 4k (symmetric 90s cap across 3 arms)
    X_cf4, _ = load_cifar10_visual_features(4096, seed=args.seed)
    prob_cf4, meta_cf4 = load_real_cclp_from_features("CIFAR10-CC-4096", X_cf4, pos_quantile=0.88, knn_boost=2.0, device=device)
    print("\n--- CIFAR10-CC 4k (Symmetric 90s Cap, Fixed Phase-2 Polish) ---", flush=True)
    e_cf4 = {"meta": {k: v for k, v in meta_cf4.items() if k != "X_feat"}}
    for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=180,
            inner_iters_base=300, inner_iters_max=700, max_time_s=90.0,
            alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=10, fp64_polish_inner=400,
        )
        res = solve_tropmet(prob_cf4, cfg)
        e_cf4[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
            f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.1f} g={c['dual_lb']:.1f} dmax={res['peak_max_deg']}",
            flush=True,
        )
    out["a2_symmetric_cclp_reruns"]["cifar10_cc_4096_sym90s"] = e_cf4
    _save(out, args.out)
    del prob_cf4
    torch.cuda.empty_cache()

    # 3) 20NG-CC 8k (symmetric 260s cap across ALL 4 arms including atomic_pdhg for A3b!)
    X_ng8, _, _ = load_20newsgroups_features(8192, n_features=256, seed=args.seed)
    prob_ng8, meta_ng8 = load_real_cclp_from_features("20Newsgroups-CC-8192", X_ng8, pos_quantile=0.88, knn_boost=2.0, device=device)
    print("\n--- 20NG-CC 8k (Symmetric 260s Cap, Fixed Phase-2 Polish + atomic_pdhg A3b) ---", flush=True)
    e_ng8 = {"meta": {k: v for k, v in meta_ng8.items() if k != "X_feat"}}
    for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"]:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=260,
            inner_iters_base=300, inner_iters_max=700, max_time_s=260.0,
            alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=10, fp64_polish_inner=400,
        )
        res = solve_tropmet(prob_ng8, cfg)
        e_ng8[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
            f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.1f} g={c['dual_lb']:.1f} "
            f"|A|/E={res['peak_active_ratio']:.2f} dmax={res['peak_max_deg']} iters={res['total_inner_iters']}",
            flush=True,
        )
        del res
        torch.cuda.empty_cache()
    out["a2_symmetric_cclp_reruns"]["newsgroups20_cc_8192_sym260s"] = e_ng8
    out["a3_n8192_atomic_vs_csr"]["newsgroups20_cc_8192_sym260s_summary"] = {
        "tropmet_pdhg": e_ng8["tropmet_pdhg"],
        "atomic_pdhg": e_ng8["atomic_pdhg"],
    }
    out["total_wall_s"] = time.perf_counter() - t0_all
    _save(out, args.out)
    print(f"\n=== Gate-1 Rework finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
