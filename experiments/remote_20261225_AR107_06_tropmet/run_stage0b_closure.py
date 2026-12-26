"""
AR107-06 (TropMET) Proposal-B Targeted Stage-0b Closure (<= 0.60 GPUh on a100-gpu1):
  1. 20Newsgroups-BC-l1 (n=4,096): Local Tropical-Closure Lift (delta_lifted_fp64 == 0.0, target rel_gap < 1e-6)
  2. CIFAR10-SqCos-l2 (n=4,096 & n=8,192): Natural [0, 4] scale (no median blowup) + head-to-head
     tropmet_dual_fista vs tropmet_pdhg vs gpu_paf_pierra vs unprecond_pdhg
  3. 20Newsgroups-Dense-CC (n=8,192, 2.75e11 constraints): Symmetric 400s budget across
     tropmet_pdhg vs ruiz_pdhg vs unprecond_pdhg to verify certified <1e-3 convergence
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
)
from baselines_tropmet import run_cc_pivot_and_rounding
from run_stage0b import run_clusterfug_feature_greedy
from data_loaders_tropmet import (
    load_20newsgroups_features,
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
    ap.add_argument("--only-closure1", action="store_true")
    ap.add_argument("--only-tropmet-c1", action="store_true")
    args = ap.parse_args()

    enforce_strict_fp32()
    device = "cuda"
    t0_all = time.perf_counter()

    if (args.only_closure1 or args.only_tropmet_c1) and os.path.exists(args.out):
        with open(args.out) as f:
            out = json.load(f)
    else:
        out = {
            "idea_id": "AR107-06",
            "stage": "stage0b_proposal_b_closure",
            "probe_seed": args.seed,
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32": False,
            "closure3_20ng_bc_l1_local_lift": {},
            "closure2_cifar10_sqcos_natural": {},
            "closure1_20ng_cc_8192_400s": {},
        }

    print(
        f"Stage-0b Proposal-B Closure | Device={out['device']} | allow_tf32=False | only_c1={args.only_closure1}",
        flush=True,
    )

    if not args.only_closure1 and not args.only_tropmet_c1:
        # =========================================================================
        # CLOSURE 3: 20Newsgroups-BrayCurtis-l1 (n=4,096) with Local Tropical Lift
        # =========================================================================
        print("\n================ CLOSURE 3: 20Newsgroups-BC-l1 (n=4096, Local Tropical Lift) ================", flush=True)
        prob_bc, meta_bc = load_real_nonmetric_repair(
            "20newsgroups", 4096, dissim="bray_curtis", problem_type="l1",
            missing_rate=0.0, n_hubs=12, seed=args.seed, device=device, normalize_mode="median",
        )
        entry_c3 = {"meta": {k: v for k, v in meta_bc.items() if k != "labels"}}
        for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]:
            cfg = TropMETConfig(
                mode=mode, tol_gap=1e-6, tol_feas=1e-6,
                max_outer_rounds=100, inner_iters_base=240, inner_iters_max=600,
                max_time_s=90.0, alpha_max=1.5, fp64_polish=True, fp64_polish_rounds=5,
                fp64_polish_inner=1200,
            )
            res = solve_tropmet(prob_bc, cfg)
            entry_c3[mode] = _slim(res)
            c = res["cert"]
            unif_gap = max(0.0, c["primal_lifted_uniform"] - c["dual_lb"]) / max(1.0, abs(c["dual_lb"]), abs(c["primal_lifted_uniform"]))
            print(
                f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s | "
                f"gap_local={c['rel_gap']:.2e} (gap_unif={unif_gap:.2e}) d_raw={c['delta_raw_fp64']:.2e} "
                f"d_lift={c['delta_lifted_fp64']:.2e} p_loc={c['primal_lifted']:.6f} g={c['dual_lb']:.6f} "
                f"dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB",
                flush=True,
            )
        out["closure3_20ng_bc_l1_local_lift"] = entry_c3
        _save(out, args.out)
        del prob_bc
        torch.cuda.empty_cache()

        # =========================================================================
        # CLOSURE 2: CIFAR10-SqCos-l2 (4k & 8k) Natural [0, 4] Scale + Dual-FISTA vs GPU-PAF
        # =========================================================================
        print("\n================ CLOSURE 2: CIFAR10-SqCos-l2 Natural Scale (4k & 8k) ================", flush=True)
        for n, n_hubs, t_cap, arms in [
            (4096, 16, 60.0, ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg"]),
            (8192, 16, 120.0, ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "unprecond_pdhg"]),
        ]:
            prob_c, meta_c = load_real_nonmetric_repair(
                "cifar10", n, dissim="sq_cosine", problem_type="l2",
                missing_rate=0.0, n_hubs=n_hubs, seed=args.seed, device=device, normalize_mode="natural",
            )
            print(
                f"\n--- CIFAR10-SqCos-l2 NATURAL (n={n}, d0_mean={meta_c['d0_mean']:.4f}, d0_max={meta_c['d0_max']:.4f}, cap={t_cap:.0f}s) ---",
                flush=True,
            )
            entry_c2 = {"meta": {k: v for k, v in meta_c.items() if k != "labels"}}
            for mode in arms:
                cfg = TropMETConfig(
                    mode=mode, tol_gap=1e-3, tol_feas=1e-5,
                    max_outer_rounds=90 if n == 4096 else 80,
                    inner_iters_base=200, inner_iters_max=500,
                    max_time_s=t_cap, alpha_max=1.35, fp64_polish=True, fp64_polish_rounds=3,
                    fp64_polish_inner=600,
                )
                res = solve_tropmet(prob_c, cfg)
                entry_c2[mode] = _slim(res)
                c = res["cert"]
                print(
                    f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
                    f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
                    f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} d_lift={c['delta_lifted_fp64']:.2e} "
                    f"p={c['primal_lifted']:.4f} g={c['dual_lb']:.4f} |A|/E={res['peak_active_ratio']:.2f} "
                    f"dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB",
                    flush=True,
                )
            out["closure2_cifar10_sqcos_natural"][f"cifar10_sqcos_l2_natural_{n}"] = entry_c2
            _save(out, args.out)
            del prob_c
            torch.cuda.empty_cache()

    # =========================================================================
    # CLOSURE 1: 20Newsgroups-Dense-CC (n=8,192) Symmetric 380s Budget
    # =========================================================================
    print("\n================ CLOSURE 1: 20Newsgroups-Dense-CC (n=8,192, Symmetric 380s Cap) ================", flush=True)
    X_ng, _, _ = load_20newsgroups_features(8192, n_features=256, seed=args.seed)
    prob_cc, meta_cc = load_real_cclp_from_features(
        "20Newsgroups-CC-8192", X_ng, pos_quantile=0.88, knn_boost=2.0, device=device,
    )
    entry_c1 = out.get("closure1_20ng_cc_8192_400s", {}) if args.only_tropmet_c1 else {"meta": {k: v for k, v in meta_cc.items() if k != "X_feat"}}
    best_d_cc = None
    best_dual_lb = 0.0
    c1_modes = ["tropmet_pdhg"] if args.only_tropmet_c1 else ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]
    c1_cap = 200.0 if args.only_tropmet_c1 else 380.0
    for mode in c1_modes:
        cfg = TropMETConfig(
            mode=mode, tol_gap=1e-3, tol_feas=1e-5,
            max_outer_rounds=260, inner_iters_base=300, inner_iters_max=700,
            max_time_s=c1_cap, alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=10,
            fp64_polish_inner=400,
        )
        res = solve_tropmet(prob_cc, cfg)
        key_name = "tropmet_pdhg_polish_fixed" if args.only_tropmet_c1 else mode
        entry_c1[key_name] = _slim(res)
        c = res["cert"]
        print(
            f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
            f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} d_lift={c['delta_lifted_fp64']:.2e} "
            f"p={c['primal_lifted']:.1f} g={c['dual_lb']:.1f} |A|/E={res['peak_active_ratio']:.2f} "
            f"dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB",
            flush=True,
        )
        if mode == "tropmet_pdhg":
            best_d_cc = res["d_lifted"]
            best_dual_lb = c["dual_lb"]
        del res
        torch.cuda.empty_cache()

    cc_rnd = run_cc_pivot_and_rounding(prob_cc, d_lp=best_d_cc, dual_lb=best_dual_lb, seed=args.seed, n_trials=2)
    cf_res = run_clusterfug_feature_greedy(prob_cc, meta_cc["X_feat"], seed=args.seed)
    if best_dual_lb and best_dual_lb > 1e-12:
        cf_res["certified_approx_ratio_via_tropmet_dual"] = cf_res["clusterfug_greedy_ls_cost"] / best_dual_lb
    entry_c1["cc_rounding"] = cc_rnd
    entry_c1["clusterfug_baseline"] = cf_res
    print(
        f"  [Rounding] dual_LB={best_dual_lb:.1f} | pivot_ls={cc_rnd['pivot_ls_cost']:.1f} | "
        f"clusterfug_ls={cf_res['clusterfug_greedy_ls_cost']:.1f} | lp_round_ls={cc_rnd['lp_round_ls_cost']:.1f} | "
        f"cert_ratio(LP-round)={cc_rnd['certified_approx_ratio_lp_round_ls']:.4f}",
        flush=True,
    )
    out["closure1_20ng_cc_8192_400s"] = entry_c1
    out["total_wall_s"] = time.perf_counter() - t0_all
    _save(out, args.out)
    print(f"\n=== Proposal-B Closure finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
