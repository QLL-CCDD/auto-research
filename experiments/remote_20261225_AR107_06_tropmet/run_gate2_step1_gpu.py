"""
AR107-06 (TropMET) Gate-2 Rework Step 1 — GPU Fast Stop-Loss Gate (<= 0.60 GPUh)
================================================================================
Closes [A1] (real non-trivial cuPDLPx-style Ruiz+Pock-Chambolle & L2-Ruiz equilibration
with hard assertion min(dc) < 0.1) and verifies [A4] (FP64 zero-violation short-circuit).
Never modifies any historical JSON; writes exclusively to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch

from tropmet_core import (
    TropMETConfig,
    build_active_set_csr,
    cupdlpx_equilibrate_A,
    enforce_strict_fp32,
    ruiz_equilibrate_A,
    solve_tropmet,
)
from data_loaders_tropmet import (
    load_20newsgroups_features,
    load_cifar10_visual_features,
    load_real_cclp_from_features,
    load_real_nonmetric_repair,
)
from data_loaders_tier2 import (
    load_bsds500_superpixel_cclp,
    load_er_cclp_instance,
    load_pbmc5k_metric_repair,
)

SEEDS = [101, 202, 303]


def _slim(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("d_lifted", "history")}


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _run_arms(prob, modes: list[str], t_cap: float, tol_gap: float, tol_feas: float,
              max_outer: int, polish_rounds: int, polish_inner: int, alpha_max: float = 2.5) -> dict:
    res_map = {}
    for mode in modes:
        cfg = TropMETConfig(
            mode=mode, tol_gap=tol_gap, tol_feas=tol_feas, max_outer_rounds=max_outer,
            inner_iters_base=300 if prob.problem_type == "cclp" else 200,
            inner_iters_max=700 if prob.problem_type == "cclp" else 500,
            max_time_s=t_cap, alpha_max=alpha_max, fp64_polish=True,
            fp64_polish_rounds=polish_rounds, fp64_polish_inner=polish_inner,
        )
        res = solve_tropmet(prob, cfg)
        res_map[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  {mode:20s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} g={c['dual_lb']:.1f} dmax={res['peak_max_deg']}",
            flush=True,
        )
        del res
        torch.cuda.empty_cache()
    return res_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    enforce_strict_fp32()
    device = "cuda"
    t0_all = time.perf_counter()
    out = {
        "idea_id": "AR107-06",
        "stage": "gate2_step1_cupdlpx_gpu",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": False,
        "a1_preconditioner_unit_assert": {},
        "a4_zero_viol_shortcircuit_check": {},
        "cclp_20ng_4096_3seed": {},
        "cclp_cifar10_4096_s101": {},
        "cclp_crossdomain_s101": {},
        "cclp_20ng_8192_s101": {},
        "metric_pbmc5k_js_l2_4096_3seed": {},
        "metric_20ng_js_l2_8192_s101": {},
        "metric_20ng_js_l2_16384_organic": {},
    }
    print(f"Gate-2 Step 1 GPU Stop-Loss Gate | Device={out['device']} | allow_tf32=False", flush=True)

    # 1. A1 HARD UNIT ASSERTION: verify min(dc) < 0.1 on hub active set (dmax=2000, matching 20NG-CC 4k)
    print("\n================ 1. A1 PRECONDITIONER UNIT ASSERTION (dmax=2000) ================", flush=True)
    n_u = 2002
    m_u = 2000
    tri_i = torch.zeros((m_u,), device=device, dtype=torch.int32)
    tri_j = torch.ones((m_u,), device=device, dtype=torch.int32)
    tri_k = torch.arange(2, 2 + m_u, device=device, dtype=torch.int32)
    act_u = build_active_set_csr(tri_i, tri_j, tri_k, n_u)
    dr_old, dc_old = ruiz_equilibrate_A(act_u, n_sweeps=10)
    dr_p1, dc_p1 = cupdlpx_equilibrate_A(act_u, variant="ruiz_pc_p1", n_sweeps=10)
    dr_l2, dc_l2 = cupdlpx_equilibrate_A(act_u, variant="l2_ruiz", n_sweeps=10)
    dr_p05, dc_p05 = cupdlpx_equilibrate_A(act_u, variant="ruiz_pc_p05", n_sweeps=10)

    assert float(dc_p1.min().item()) < 0.1, f"cuPDLPx Ruiz+PC p1 failed min(dc)<0.1: {dc_p1.min().item()}"
    assert float(dc_l2.min().item()) < 0.1, f"cuPDLPx L2-Ruiz failed min(dc)<0.1: {dc_l2.min().item()}"
    out["a1_preconditioner_unit_assert"] = {
        "dmax": int(act_u.max_deg),
        "legacy_linf_ruiz_min_dc": float(dc_old.min().item()),
        "legacy_linf_ruiz_min_dr": float(dr_old.min().item()),
        "cupdlpx_ruiz_pc_p1_min_dc": float(dc_p1.min().item()),
        "cupdlpx_ruiz_pc_p1_min_dr": float(dr_p1.min().item()),
        "cupdlpx_l2_ruiz_min_dc": float(dc_l2.min().item()),
        "cupdlpx_l2_ruiz_min_dr": float(dr_l2.min().item()),
        "cupdlpx_ruiz_pc_p05_min_dc": float(dc_p05.min().item()),
        "cupdlpx_ruiz_pc_p05_min_dr": float(dr_p05.min().item()),
        "hard_assert_min_dc_lt_0_1": True,
    }
    print("  UNIT ASSERT PASS:", out["a1_preconditioner_unit_assert"], flush=True)
    del act_u

    # 2. A4 ZERO-VIOLATION FP64 SHORT-CIRCUIT CHECK
    print("\n================ 2. A4 ZERO-VIOLATION FP64 SHORT-CIRCUIT CHECK ================", flush=True)
    for tag, loader in [
        ("n200_real_20ng_bc_l1", lambda: load_real_nonmetric_repair("20newsgroups", 200, dissim="bray_curtis", problem_type="l1", n_hubs=0, seed=42, device=device)),
        ("pbmc5k_bc_l1_4096_s101", lambda: load_pbmc5k_metric_repair(4096, dissim="bray_curtis", problem_type="l1", n_hubs=0, seed=101, device=device)),
        ("pbmc5k_bc_l2_4096_s101", lambda: load_pbmc5k_metric_repair(4096, dissim="bray_curtis", problem_type="l2", n_hubs=0, seed=101, device=device)),
    ]:
        p_z, _ = loader()
        r_z = solve_tropmet(p_z, TropMETConfig(mode="tropmet_pdhg", tol_gap=1e-6, tol_feas=1e-6, max_time_s=30.0))
        out["a4_zero_viol_shortcircuit_check"][tag] = _slim(r_z)
        print(
            f"  [{tag:24s}] conv={r_z['converged']} | t={r_z['wall_time_s']:.3f}s | "
            f"p={r_z['cert']['primal_lifted']:.2e} gap={r_z['cert']['rel_gap']:.2e} d_raw={r_z['cert']['delta_raw_fp64']:.2e}",
            flush=True,
        )
        assert r_z["cert"]["rel_gap"] == 0.0 and r_z["cert"]["delta_raw_fp64"] == 0.0
        del p_z, r_z
        torch.cuda.empty_cache()
    _save(out, args.out)

    cclp_arms = ["tropmet_pdhg", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "cupdlpx_ruiz_pc_p05"]

    # 3. 20NG-CC 4k (3 seeds, sym 90s)
    print("\n================ 3. 20NG-CC 4k vs REAL cuPDLPx (3 seeds, sym 90s) ================", flush=True)
    for s in SEEDS:
        print(f"--- 20NG-CC 4k s={s} ---", flush=True)
        X, _, _ = load_20newsgroups_features(4096, n_features=256, seed=s)
        prob, _ = load_real_cclp_from_features(f"20NG-CC-4096-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device=device)
        out["cclp_20ng_4096_3seed"][str(s)] = _run_arms(prob, cclp_arms, 90.0, 1e-3, 1e-5, 180, 12, 400)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 4. CIFAR10-CC 4k s=101 (sym 90s)
    print("\n================ 4. CIFAR10-CC 4k s=101 vs REAL cuPDLPx (sym 90s) ================", flush=True)
    X, _ = load_cifar10_visual_features(4096, seed=101)
    prob, _ = load_real_cclp_from_features("CIFAR10-CC-4096-s101", X, pos_quantile=0.88, knn_boost=2.0, device=device)
    out["cclp_cifar10_4096_s101"] = _run_arms(prob, cclp_arms, 90.0, 1e-3, 1e-5, 180, 12, 400)
    _save(out, args.out)
    del prob
    torch.cuda.empty_cache()

    # 5. Cross-Domain CC-LP s=101 (DBLP, Amazon-Google, BSDS500 img_0)
    print("\n================ 5. CROSS-DOMAIN CC-LP s=101 vs REAL cuPDLPx (sym 90s) ================", flush=True)
    for tag, loader in [
        ("dblp_scholar_4096_s101", lambda: load_er_cclp_instance("dblp_scholar", n=4096, seed=101, device=device)),
        ("amazon_google_4096_s101", lambda: load_er_cclp_instance("amazon_google", n=4096, seed=101, device=device)),
        ("bsds500_img0", lambda: load_bsds500_superpixel_cclp(img_idx=0, n_segments=2800, device=device)),
    ]:
        print(f"--- {tag} ---", flush=True)
        prob, _ = loader()
        out["cclp_crossdomain_s101"][tag] = _run_arms(prob, cclp_arms, 90.0, 1e-3, 1e-5, 180, 12, 400)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 6. Metric Repair: 10x PBMC-5k JS-l2 4k (3 seeds) + 20NG-JS-l2 8k (s=101, organic & hub) + 16k organic
    l2_arms = ["tropmet_dual_fista", "tropmet_pdhg", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "cupdlpx_ruiz_pc_p05"]
    print("\n================ 6. 10x PBMC-5k JS-l2 4k ORGANIC vs REAL cuPDLPx (3 seeds) ================", flush=True)
    for s in SEEDS:
        print(f"--- PBMC5k JS-l2 s={s} ---", flush=True)
        prob, _ = load_pbmc5k_metric_repair(4096, dissim="js", problem_type="l2", n_hubs=0, seed=s, device=device)
        out["metric_pbmc5k_js_l2_4096_3seed"][str(s)] = _run_arms(prob, l2_arms, 60.0, 1e-4, 1e-5, 60, 5, 800, alpha_max=1.5)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    print("\n================ 7. 20NG-JS-l2 8k (s=101) & 16k ORGANIC vs REAL cuPDLPx ================", flush=True)
    for nh, tag in [(0, "organic"), (12, "hubs12")]:
        print(f"--- 20NG-JS-l2 8k {tag} ---", flush=True)
        prob, _ = load_real_nonmetric_repair("20newsgroups", 8192, dissim="js", problem_type="l2", n_hubs=nh, seed=101, device=device)
        out["metric_20ng_js_l2_8192_s101"][tag] = _run_arms(prob, l2_arms, 60.0, 1e-4, 1e-5, 40, 5, 600, alpha_max=1.5)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    print("--- 20NG-JS-l2 16k organic ---", flush=True)
    prob16, _ = load_real_nonmetric_repair("20newsgroups", 16384, dissim="js", problem_type="l2", n_hubs=0, seed=42, device=device)
    out["metric_20ng_js_l2_16384_organic"] = _run_arms(
        prob16, ["tropmet_dual_fista", "tropmet_pdhg", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz"],
        180.0, 1e-4, 1e-5, 30, 4, 400, alpha_max=1.5,
    )
    _save(out, args.out)
    del prob16
    torch.cuda.empty_cache()

    # 8. 20NG-CC 8k s=101 (sym 300s, 20-rd FP64 polish)
    print("\n================ 8. 20NG-CC 8k s=101 vs REAL cuPDLPx (sym 300s, 20-rd polish) ================", flush=True)
    X, _, _ = load_20newsgroups_features(8192, n_features=256, seed=101)
    prob, _ = load_real_cclp_from_features("20NG-CC-8192-s101", X, pos_quantile=0.88, knn_boost=2.0, device=device)
    out["cclp_20ng_8192_s101"] = _run_arms(prob, cclp_arms, 300.0, 1e-3, 1e-5, 260, 20, 500)
    del prob
    torch.cuda.empty_cache()

    out["total_wall_s"] = time.perf_counter() - t0_all
    _save(out, args.out)
    print(f"\n=== Gate-2 Step 1 GPU finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
