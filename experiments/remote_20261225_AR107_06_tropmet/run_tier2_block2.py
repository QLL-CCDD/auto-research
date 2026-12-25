"""
AR107-06 (TropMET) Tier-2 Confirm Block 2 (~1.6 GPUh on a100-gpu0):
  Table A Pure-Organic (n_hubs=0) 3-Seed Confirm Matrix (seeds=[101, 202, 303]):
    1. 20NG-CC 4k (sym 90s: tropmet_pdhg, ruiz_pdhg, unprecond_pdhg, atomic_pdhg + rounding)
    2. CIFAR10-CC 4k (sym 90s: tropmet_pdhg, ruiz_pdhg, unprecond_pdhg + rounding)
    3. 20NG-CC 8k (sym 300s, fp64_polish_rounds=20 -> delta_raw <= 1e-5: all 4 arms + rounding)
    4. 20NG-JS-l2 4k & 8k organic (n_hubs=0: all 5 GPU arms)
    5. CIFAR10-SqCos-l2 4k organic natural scale (sym 50s: all 5 GPU arms + calibrated MetricEmbedding)
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch

from tropmet_core import TropMETConfig, enforce_strict_fp32, solve_tropmet
from baselines_tropmet import run_cc_pivot_and_rounding, solve_gpu_metric_embedding
from data_loaders_tropmet import (
    load_20newsgroups_features,
    load_cifar10_visual_features,
    load_real_cclp_from_features,
    load_real_nonmetric_repair,
)
from run_stage0b import run_clusterfug_feature_greedy

SEEDS = [101, 202, 303]


def _slim(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("d_lifted", "history")}


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _run_cc_seed(
    prob, meta: dict, modes: list[str], t_cap: float, seed: int,
    polish_rounds: int = 12, polish_inner: int = 400,
) -> dict:
    entry = {"seed": seed, "meta": {k: v for k, v in meta.items() if k != "X_feat"}}
    best_d = None
    best_lb = 0.0
    for mode in modes:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-3, tol_feas=1e-5,
            max_outer_rounds=260 if prob.n >= 8192 else 180,
            inner_iters_base=300, inner_iters_max=700,
            max_time_s=t_cap, alpha_max=2.5, fp64_polish=True,
            fp64_polish_rounds=polish_rounds, fp64_polish_inner=polish_inner,
        )
        res = solve_tropmet(prob, cfg)
        entry[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  [s={seed}] {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.1f} "
            f"g={c['dual_lb']:.1f} dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB",
            flush=True,
        )
        if mode == "tropmet_pdhg":
            best_d = res["d_lifted"]
            best_lb = c["dual_lb"]
        del res
        torch.cuda.empty_cache()

    n_tr = 4 if prob.n <= 4096 else 2
    cc_rnd = run_cc_pivot_and_rounding(prob, d_lp=best_d, dual_lb=best_lb, seed=seed, n_trials=n_tr)
    cf = run_clusterfug_feature_greedy(prob, meta["X_feat"], seed=seed)
    if best_lb > 1e-12:
        cf["certified_approx_ratio_via_tropmet_dual"] = cf["clusterfug_greedy_ls_cost"] / best_lb
    entry["cc_rounding"] = cc_rnd
    entry["clusterfug_baseline"] = cf
    print(
        f"  [s={seed} Round] dual_LB={best_lb:.1f} | pivot={cc_rnd['pivot_ls_cost']:.1f} | "
        f"cfug={cf['clusterfug_greedy_ls_cost']:.1f} | lp_rnd={cc_rnd['lp_round_ls_cost']:.1f} "
        f"(ratio={cc_rnd['certified_approx_ratio_lp_round_ls']:.4f})",
        flush=True,
    )
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    enforce_strict_fp32()
    device = "cuda"
    t0_all = time.perf_counter()
    out = {
        "idea_id": "AR107-06",
        "stage": "tier2_block2_organic_3seed",
        "seeds": SEEDS,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": False,
        "cclp_20ng_4096": {},
        "cclp_cifar10_4096": {},
        "cclp_20ng_8192": {},
        "metric_20ng_js_l2_4096_organic": {},
        "metric_20ng_js_l2_8192_organic": {},
        "metric_cifar10_sqcos_l2_4096_organic": {},
    }
    print(f"Tier-2 Block 2 (Pure-Organic 3-Seed Confirm) | Device={out['device']} | allow_tf32=False", flush=True)

    # 1. 20NG-CC 4k (3 seeds)
    print("\n================ 1. 20NG-CC 4k ORGANIC (seeds=[101,202,303], sym 90s) ================", flush=True)
    for s in SEEDS:
        X, _, _ = load_20newsgroups_features(4096, n_features=256, seed=s)
        prob, meta = load_real_cclp_from_features(f"20NG-CC-4096-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device=device)
        out["cclp_20ng_4096"][str(s)] = _run_cc_seed(
            prob, meta, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"], 90.0, s
        )
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 2. CIFAR10-CC 4k (3 seeds)
    print("\n================ 2. CIFAR10-CC 4k ORGANIC (seeds=[101,202,303], sym 90s) ================", flush=True)
    for s in SEEDS:
        X, _ = load_cifar10_visual_features(4096, seed=s)
        prob, meta = load_real_cclp_from_features(f"CIFAR10-CC-4096-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device=device)
        out["cclp_cifar10_4096"][str(s)] = _run_cc_seed(
            prob, meta, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"], 90.0, s
        )
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 3. 20NG-JS-l2 4k & 8k ORGANIC (n_hubs=0, 3 seeds — fast ~2 min total)
    print("\n================ 3. 20NG-JS-l2 4k & 8k ORGANIC (n_hubs=0, seeds=[101,202,303]) ================", flush=True)
    for n, key_n in [(4096, "metric_20ng_js_l2_4096_organic"), (8192, "metric_20ng_js_l2_8192_organic")]:
        for s in SEEDS:
            prob, meta = load_real_nonmetric_repair(
                "20newsgroups", n, dissim="js", problem_type="l2",
                n_hubs=0, seed=s, device=device, normalize_mode="median",
            )
            e = {"seed": s, "meta": {k: v for k, v in meta.items() if k != "labels"}}
            for mode in ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"]:
                cfg = TropMETConfig(
                    mode=mode, tol_gap=1e-4, tol_feas=1e-5, max_outer_rounds=40,
                    inner_iters_base=200, inner_iters_max=500, max_time_s=60.0,
                    alpha_max=1.5, fp64_polish=True, fp64_polish_rounds=5, fp64_polish_inner=600,
                )
                res = solve_tropmet(prob, cfg)
                e[mode] = _slim(res)
                c = res["cert"]
                print(
                    f"  [JS-{n} s={s}] {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:5.2f}s | "
                    f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} dmax={res['peak_max_deg']}",
                    flush=True,
                )
                del res
                torch.cuda.empty_cache()
            out[key_n][str(s)] = e
            _save(out, args.out)
            del prob
            torch.cuda.empty_cache()

    # 4. CIFAR10-SqCos-l2 4k ORGANIC natural scale (3 seeds)
    print("\n================ 4. CIFAR10-SqCos-l2 4k ORGANIC NATURAL (seeds=[101,202,303]) ================", flush=True)
    for s in SEEDS:
        prob, meta = load_real_nonmetric_repair(
            "cifar10", 4096, dissim="sq_cosine", problem_type="l2",
            n_hubs=0, seed=s, device=device, normalize_mode="natural",
        )
        e = {"seed": s, "meta": {k: v for k, v in meta.items() if k != "labels"}}
        best_lb = 0.0
        for mode in ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"]:
            cfg = TropMETConfig(
                mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=90,
                inner_iters_base=200, inner_iters_max=500, max_time_s=50.0,
                alpha_max=1.35, fp64_polish=True, fp64_polish_rounds=4, fp64_polish_inner=600,
            )
            res = solve_tropmet(prob, cfg)
            e[mode] = _slim(res)
            c = res["cert"]
            best_lb = max(best_lb, c["dual_lb"])
            print(
                f"  [SqCos-4k s={s}] {mode:18s} | t={res['wall_time_s']:5.2f}s | gap={c['rel_gap']:.2e} "
                f"d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.2f} g={c['dual_lb']:.2f}",
                flush=True,
            )
            del res
            torch.cuda.empty_cache()
        me = solve_gpu_metric_embedding(prob, rank=256, variant="ta_maxplus", n_steps=800, lr=0.03, max_time_s=45.0, seed=s)
        me["rel_subopt_vs_dual_lb"] = (me["cert"]["primal_lifted"] - best_lb) / max(1e-12, best_lb)
        e["metric_embedding_ta_r256"] = me
        print(f"  [SqCos-4k s={s}] ME-ta r=256 | steps={me['steps_done']} p={me['cert']['primal_lifted']:.2f} (+{100*me['rel_subopt_vs_dual_lb']:.1f}%)", flush=True)
        out["metric_cifar10_sqcos_l2_4096_organic"][str(s)] = e
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 5. 20NG-CC 8k ORGANIC (3 seeds, sym 300s, fp64_polish_rounds=20 -> delta_raw <= 1e-5!)
    print("\n================ 5. 20NG-CC 8k ORGANIC (seeds=[101,202,303], sym 300s, 20-rd FP64 polish) ================", flush=True)
    for s in SEEDS:
        X, _, _ = load_20newsgroups_features(8192, n_features=256, seed=s)
        prob, meta = load_real_cclp_from_features(f"20NG-CC-8192-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device=device)
        out["cclp_20ng_8192"][str(s)] = _run_cc_seed(
            prob, meta, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"],
            300.0, s, polish_rounds=20, polish_inner=500,
        )
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    out["total_wall_s"] = time.perf_counter() - t0_all
    _save(out, args.out)
    print(f"\n=== Tier-2 Block 2 finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
