"""
AR107-06 (TropMET) Tier-2 Confirm Block 3 (~0.85 GPUh on a100-gpu0):
  1. Cross-Domain Pure-Organic (n_hubs=0) Real Public Benchmarks (3 seeds / 3 images):
     - DBLP-Scholar Entity Resolution CC-LP (n=4,096, seeds=[101, 202, 303], sym 90s)
     - Amazon-Google Entity Resolution CC-LP (full n=4,589 + 3-seed n=4,096, sym 90s)
     - BSDS500 Image Segmentation Superpixel CC-LP (3 real images img_0, img_1, img_2, sym 90s)
     - 10x PBMC-5k Single-Cell Non-Euclidean Metric Repair (n=4,096, seeds=[101, 202, 303],
       Bray-Curtis l2 & l1 + JS l2, plus compiled CPU PAF & calibrated MetricEmbedding on seed 101)
  2. Table B Adversarial Hub-Corruption (n_hubs=12) 3-Seed Confirm (seeds=[101, 202, 303]):
     - 20NG-JS-l2 4k & 8k (n_hubs=12)
     - 20NG-BC-l1 4k (n_hubs=12, Local Tropical-Closure Lift)
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch

from tropmet_core import TropMETConfig, enforce_strict_fp32, solve_tropmet, triton_min_plus_separation
from baselines_tropmet import (
    run_cc_pivot_and_rounding,
    solve_cpu_paf_l2,
    solve_gpu_metric_embedding,
)
from data_loaders_tropmet import load_real_nonmetric_repair
from data_loaders_tier2 import (
    load_bsds500_superpixel_cclp,
    load_er_cclp_instance,
    load_pbmc5k_metric_repair,
)
from run_stage0b import run_clusterfug_feature_greedy

SEEDS = [101, 202, 303]


def _slim(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("d_lifted", "history")}


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _run_cclp(prob, meta: dict, t_cap: float, seed: int) -> dict:
    e = {"seed": seed, "meta": {k: v for k, v in meta.items() if k != "X_feat"}}
    best_d = None
    best_lb = 0.0
    for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=180,
            inner_iters_base=300, inner_iters_max=700, max_time_s=t_cap,
            alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=12, fp64_polish_inner=400,
        )
        res = solve_tropmet(prob, cfg)
        e[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  [{meta['dataset']} s={seed}] {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:5.2f}s | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} g={c['dual_lb']:.1f} dmax={res['peak_max_deg']}",
            flush=True,
        )
        if mode == "tropmet_pdhg":
            best_d = res["d_lifted"]
            best_lb = c["dual_lb"]
        del res
        torch.cuda.empty_cache()

    cc_rnd = run_cc_pivot_and_rounding(prob, d_lp=best_d, dual_lb=best_lb, seed=seed, n_trials=4)
    cf = run_clusterfug_feature_greedy(prob, meta["X_feat"], seed=seed)
    if best_lb > 1e-12:
        cf["certified_approx_ratio_via_tropmet_dual"] = cf["clusterfug_greedy_ls_cost"] / best_lb
    e["cc_rounding"] = cc_rnd
    e["clusterfug_baseline"] = cf
    print(
        f"    -> dual_LB={best_lb:.1f} | pivot={cc_rnd['pivot_ls_cost']:.1f} | cfug={cf['clusterfug_greedy_ls_cost']:.1f} | "
        f"lp_rnd={cc_rnd['lp_round_ls_cost']:.1f} (ratio={cc_rnd['certified_approx_ratio_lp_round_ls']:.4f})",
        flush=True,
    )
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    enforce_strict_fp32()
    device = "cuda"
    t0_all = time.perf_counter()
    out = {
        "idea_id": "AR107-06",
        "stage": "tier2_block3_crossdomain_hubs",
        "seeds": SEEDS,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": False,
        "crossdomain_dblp_scholar_er": {},
        "crossdomain_amazon_google_er": {},
        "crossdomain_bsds500_superpixel": {},
        "crossdomain_pbmc5k_sc_organic": {},
        "table_b_20ng_js_l2_4096_hubs12": {},
        "table_b_20ng_js_l2_8192_hubs12": {},
        "table_b_20ng_bc_l1_4096_hubs12": {},
    }
    print(f"Tier-2 Block 3 (Cross-Domain + Table B 3-Seed) | Device={out['device']} | allow_tf32=False", flush=True)

    # Warmup Numba PAF
    p_w, _ = load_pbmc5k_metric_repair(n=64, dissim="bray_curtis", problem_type="l2", seed=101, device=device)
    solve_cpu_paf_l2(p_w, tol_feas=1e-3, max_time_s=5.0, max_rounds=2)
    del p_w

    # 1. DBLP-Scholar Entity Resolution CC-LP (n=4,096, 3 seeds)
    print("\n================ 1. DBLP-SCHOLAR ENTITY RESOLUTION CC-LP (n=4096, 3 seeds) ================", flush=True)
    for s in SEEDS:
        prob, meta = load_er_cclp_instance("dblp_scholar", n=4096, seed=s, device=device)
        out["crossdomain_dblp_scholar_er"][str(s)] = _run_cclp(prob, meta, 90.0, s)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 2. Amazon-Google Entity Resolution CC-LP (full n=4,589 + 3-seed n=4,096)
    print("\n================ 2. AMAZON-GOOGLE ENTITY RESOLUTION CC-LP (full 4589 + 3-seed 4096) ================", flush=True)
    prob_f, meta_f = load_er_cclp_instance("amazon_google", n=5000, seed=101, device=device)
    out["crossdomain_amazon_google_er"]["full_4589"] = _run_cclp(prob_f, meta_f, 90.0, 101)
    _save(out, args.out)
    del prob_f
    torch.cuda.empty_cache()
    for s in SEEDS:
        prob, meta = load_er_cclp_instance("amazon_google", n=4096, seed=s, device=device)
        out["crossdomain_amazon_google_er"][str(s)] = _run_cclp(prob, meta, 90.0, s)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 3. BSDS500 Real Image Segmentation Superpixel CC-LP (3 real images)
    print("\n================ 3. BSDS500 SUPERPIXEL IMAGE SEGMENTATION CC-LP (3 images) ================", flush=True)
    for idx_i, s in zip([0, 1, 2], SEEDS):
        prob, meta = load_bsds500_superpixel_cclp(img_idx=idx_i, n_segments=2800, device=device)
        out["crossdomain_bsds500_superpixel"][f"img_{idx_i}"] = _run_cclp(prob, meta, 90.0, s)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 4. 10x PBMC-5k Single-Cell Non-Euclidean Metric Repair (n=4,096, pure organic n_hubs=0)
    print("\n================ 4. 10x PBMC-5k SINGLE-CELL NON-EUCLIDEAN REPAIR (n=4096, n_hubs=0) ================", flush=True)
    for dissim, ptype, tag in [
        ("bray_curtis", "l2", "bc_l2"),
        ("js", "l2", "js_l2"),
        ("bray_curtis", "l1", "bc_l1"),
    ]:
        out["crossdomain_pbmc5k_sc_organic"][tag] = {}
        for s in SEEDS:
            prob, meta = load_pbmc5k_metric_repair(n=4096, dissim=dissim, problem_type=ptype, n_hubs=0, seed=s, device=device)
            init_d, init_v, _ = triton_min_plus_separation(prob.d0.to(torch.float64), 4096, return_witness=True)
            n_ve = int((init_v > 1e-6).sum().item())
            e = {
                "seed": s, "meta": meta,
                "init_max_viol_fp64": float(init_d), "init_viol_edges_gt_1e6": n_ve,
                "init_viol_edge_frac": float(n_ve / prob.E),
            }
            arms = ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"] if ptype == "l2" else ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]
            best_lb = 0.0
            for mode in arms:
                cfg = TropMETConfig(
                    mode=mode, tol_gap=1e-4, tol_feas=1e-5, max_outer_rounds=60,
                    inner_iters_base=200, inner_iters_max=500, max_time_s=60.0,
                    alpha_max=1.5, fp64_polish=True, fp64_polish_rounds=5, fp64_polish_inner=800,
                )
                res = solve_tropmet(prob, cfg)
                e[mode] = _slim(res)
                c = res["cert"]
                best_lb = max(best_lb, c["dual_lb"])
                print(
                    f"  [PBMC5k-{tag} s={s} viol={n_ve}] {mode:18s} | conv={str(res['converged']):5s} | "
                    f"t={res['wall_time_s']:5.2f}s | gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} "
                    f"p={c['primal_lifted']:.4f} dmax={res['peak_max_deg']}",
                    flush=True,
                )
                del res
                torch.cuda.empty_cache()
            if s == 101 and ptype == "l2" and dissim == "bray_curtis":
                paf = solve_cpu_paf_l2(prob, tol_feas=1e-5, max_time_s=90.0, max_rounds=30)
                e["cpu_paf"] = paf
                print(f"    -> PBMC5k CPU PAF: t={paf['wall_time_s']:.2f}s (rds={paf['rounds']}) d_raw={paf['cert']['delta_raw_fp64']:.2e}", flush=True)
                me = solve_gpu_metric_embedding(prob, rank=256, variant="ta_maxplus", n_steps=800, lr=0.03, max_time_s=45.0, seed=s)
                me["rel_subopt_vs_dual_lb"] = (me["cert"]["primal_lifted"] - best_lb) / max(1e-12, best_lb)
                e["metric_embedding_ta_r256"] = me
                print(f"    -> PBMC5k ME-ta r=256: p={me['cert']['primal_lifted']:.2f} vs dual_LB={best_lb:.2f}", flush=True)
            out["crossdomain_pbmc5k_sc_organic"][tag][str(s)] = e
            _save(out, args.out)
            del prob, init_v
            torch.cuda.empty_cache()

    # 5. Table B Adversarial Hub-Corruption (n_hubs=12, 3 seeds)
    print("\n================ 5. TABLE B: ADVERSARIAL HUB REPAIR (n_hubs=12, 3 seeds) ================", flush=True)
    for n, key_n in [(4096, "table_b_20ng_js_l2_4096_hubs12"), (8192, "table_b_20ng_js_l2_8192_hubs12")]:
        for s in SEEDS:
            prob, meta = load_real_nonmetric_repair("20newsgroups", n, dissim="js", problem_type="l2", n_hubs=12, seed=s, device=device)
            e = {"seed": s, "meta": {k: v for k, v in meta.items() if k != "labels"}}
            for mode in ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"]:
                cfg = TropMETConfig(
                    mode=mode, tol_gap=1e-4, tol_feas=1e-5, max_outer_rounds=40,
                    inner_iters_base=200, inner_iters_max=500, max_time_s=60.0,
                    alpha_max=1.5, fp64_polish=True, fp64_polish_rounds=5, fp64_polish_inner=600,
                )
                res = solve_tropmet(prob, cfg)
                e[mode] = _slim(res)
                c = res["cert"]
                print(
                    f"  [Hub-{n} s={s}] {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:5.2f}s | "
                    f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} dmax={res['peak_max_deg']}",
                    flush=True,
                )
                del res
                torch.cuda.empty_cache()
            out[key_n][str(s)] = e
            _save(out, args.out)
            del prob
            torch.cuda.empty_cache()

    for s in SEEDS:
        prob, meta = load_real_nonmetric_repair("20newsgroups", 4096, dissim="bray_curtis", problem_type="l1", n_hubs=12, seed=s, device=device)
        e = {"seed": s, "meta": {k: v for k, v in meta.items() if k != "labels"}}
        for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]:
            cfg = TropMETConfig(
                mode=mode, tol_gap=1e-6, tol_feas=1e-6, max_outer_rounds=100,
                inner_iters_base=240, inner_iters_max=600, max_time_s=90.0,
                alpha_max=1.5, fp64_polish=True, fp64_polish_rounds=5, fp64_polish_inner=1200,
            )
            res = solve_tropmet(prob, cfg)
            e[mode] = _slim(res)
            c = res["cert"]
            print(
                f"  [BC-l1 s={s}] {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:5.2f}s | "
                f"gap_loc={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} d_lift={c['delta_lifted_fp64']:.2e}",
                flush=True,
            )
            del res
            torch.cuda.empty_cache()
        out["table_b_20ng_bc_l1_4096_hubs12"][str(s)] = e
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    out["total_wall_s"] = time.perf_counter() - t0_all
    _save(out, args.out)
    print(f"\n=== Tier-2 Block 3 finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
