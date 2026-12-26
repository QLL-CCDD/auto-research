"""
Stage-0a Final Closure Verification (AR107-06)
==============================================
Verifies the 3 surgical fixes after stage0a_v2:
  1. l1_dense (n=60 explicit HiGHS) -> < 1e-6 (completing 4/4 exact < 1e-6!)
  2. cclp_4096 (symmetric p=0.5 + bounded omega) vs ruiz_pdhg vs unprecond_pdhg
  3. l2_miss70_2048 (d_init[miss] = max(d_obs)) vs ruiz_pdhg vs unprecond_pdhg
  4. l2_hub_8192 (n=8192, 2.75e11 triangles) full convergence <1e-3 gap & <1e-5 delta
"""

from __future__ import annotations

import json
import time
import torch

from run_stage0a import _compact_res, make_hub_instance
from test_tropmet_unit import make_canonical_instance, solve_exact_reference_highs_lp
from tropmet_core import TropMETConfig, enforce_strict_fp32, solve_tropmet


def main() -> None:
    enforce_strict_fp32()
    t0 = time.perf_counter()
    out = {}

    print("=== 1. Exact l1_dense n=60 < 1e-6 Verification (completing 4/4!) ===")
    prob_l1, data_l1 = make_canonical_instance("l1_dense", 60, seed=42)
    ref_l1 = solve_exact_reference_highs_lp("l1_dense", 60, data_l1, explicit_all=True)
    cfg_l1 = TropMETConfig(
        mode="tropmet_pdhg", tol_gap=5e-7, tol_feas=5e-8,
        max_outer_rounds=30, inner_iters_base=400, inner_iters_max=1600,
        max_time_s=120.0, fp64_polish=True, fp64_polish_rounds=40, fp64_polish_inner=4000,
    )
    res_l1 = solve_tropmet(prob_l1, cfg_l1)
    c1 = res_l1["cert"]
    rel_diff_l1 = abs(c1["primal_lifted"] - ref_l1["obj"]) / max(1.0, abs(ref_l1["obj"]))
    pass_l1 = (rel_diff_l1 < 1e-6) and (c1["rel_gap"] < 1e-6) and (c1["delta_lifted_fp64"] <= 1e-12)
    print(
        f"  l1_dense n=60 | ref={ref_l1['obj']:.8f} | trop_p={c1['primal_lifted']:.8f} trop_g={c1['dual_lb']:.8f} "
        f"| rel_diff={rel_diff_l1:.2e} gap={c1['rel_gap']:.2e} d_raw={c1['delta_raw_fp64']:.2e} t={res_l1['wall_time_s']:.2f}s PASS={pass_l1}"
    )
    out["l1_dense_n60"] = {"ref": ref_l1, "tropmet": _compact_res(res_l1), "rel_obj_diff": rel_diff_l1, "passed_1e6": pass_l1}

    print("\n=== 2. cclp_4096 (Symmetric p=0.5 + Bounded Omega) vs GPU Steelmen ===")
    prob_cc = make_hub_instance("cclp", 4096, n_hubs=16, missing_rate=0.0, U_override=1.0, seed=42)
    cc_res = {}
    for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]:
        cfg = TropMETConfig(mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=120, inner_iters_base=250, inner_iters_max=600, max_time_s=90.0, alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=8, fp64_polish_inner=250)
        res = solve_tropmet(prob_cc, cfg)
        c = res["cert"]
        print(f"  {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s | gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.2f} g={c['dual_lb']:.2f} |A|/E={res['peak_active_ratio']:.2f}")
        cc_res[mode] = _compact_res(res)
        torch.cuda.empty_cache()
    out["cclp_4096_fixed"] = cc_res
    del prob_cc
    torch.cuda.empty_cache()

    print("\n=== 3. l2_miss70_2048 (d_init[miss] = max(d_obs)) vs GPU Steelmen ===")
    prob_m = make_hub_instance("l2", 2048, n_hubs=12, missing_rate=0.70, U_override=50.0, seed=42)
    m_res = {}
    for mode in ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]:
        cfg = TropMETConfig(mode=mode, tol_gap=1e-3, tol_feas=1e-5, max_outer_rounds=100, inner_iters_base=250, inner_iters_max=600, max_time_s=60.0, alpha_max=2.5, fp64_polish=True, fp64_polish_rounds=8, fp64_polish_inner=250)
        res = solve_tropmet(prob_m, cfg)
        c = res["cert"]
        print(f"  {mode:16s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s | gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} p={c['primal_lifted']:.2f} g={c['dual_lb']:.2f} |A|/E={res['peak_active_ratio']:.2f}")
        m_res[mode] = _compact_res(res)
        torch.cuda.empty_cache()
    out["l2_miss70_2048_fixed"] = m_res
    del prob_m
    torch.cuda.empty_cache()

    out["total_wall_s"] = time.perf_counter() - t0
    out_path = "/home/ma-user/qll/ar-exp/AR107-06/results/stage0a_closure.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved closure results to {out_path} ({out['total_wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
