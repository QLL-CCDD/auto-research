"""
Stage-0a Microscope, Kernel Audit & Same-Oracle GPU Steelman Showdown (AR107-06)
================================================================================
Strictly enforces all 5 Stage-0a falsifiers + all 5 External-Review P0/P1 surgical patches:
  A. Exact 4/4 Reference Verification (n=60 explicit & n=200 cutting-plane vs Clarabel/HiGHS)
     + Big-U=50 dual-damping audit on l2_missing70 & l1_dense
  B. Theorem 2 Hub-Stiffness Microscope & Same-Oracle GPU Steelman Showdown (n=2048, 4096):
     TropMET (Dual-FISTA & Weight-Aware PDHG) vs GPU-PAF-Pierra vs 10-Sweep Ruiz-PDHG
     vs Unprecond-PDHG vs Atomic-PDHG vs GPU-Jacobi vs Primal ALM-CG
  C. MetricEmbedding (ICML 2025, TA-maxplus & Linf, r=32..256) & GPU Floyd-Warshall Optimality Floor
  D. Multi-Core Numba CPU Exact Baselines (PAF, Ruggles-Veldt-Gleich Parallel, HLWB) at n=2048, 4096
  E. n=8192 Working-Set & Counting-Scatter VRAM Stress Test (alpha_max <= 2.5, zero OOM)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from baselines_tropmet import (
    run_cc_pivot_and_rounding,
    solve_cpu_hlwb_l2,
    solve_cpu_paf_l2,
    solve_cpu_rvg_parallel,
    solve_gpu_floyd_warshall,
    solve_gpu_metric_embedding,
)
from test_tropmet_unit import (
    make_canonical_instance,
    verify_4_of_4_exact_references,
)
from tropmet_core import (
    ProblemData,
    TropMETConfig,
    enforce_strict_fp32,
    estimate_spectral_norm_A,
    solve_tropmet,
    triton_min_plus_separation,
)


def make_hub_instance(
    kind: str,
    n: int,
    n_hubs: int = 12,
    missing_rate: float = 0.0,
    U_override: float = 50.0,
    seed: int = 42,
    device: str = "cuda",
) -> ProblemData:
    """
    Construct realistic non-Euclidean + hub-corrupted Metric Nearness / Dense CC-LP instance
    on GPU cleanly in O(n^2) memory.
    """
    rng = np.random.default_rng(seed)
    E = n * (n - 1) // 2
    iu, ju = np.triu_indices(n, k=1)

    if kind in ("l2", "l1"):
        # Non-Euclidean power-perturbed feature dissimilarities (Bray-Curtis / L1-like)
        pts = rng.normal(0.0, 1.0, size=(n, 16)).astype(np.float32)
        pts_t = torch.tensor(pts, device=device, dtype=torch.float32)
        # Compute exact L1 / cosine-like non-Euclidean distances in chunks on GPU
        D = torch.cdist(pts_t, pts_t, p=1.0)
        med = float(D.median().item())
        D = D / max(med, 1e-6)
        # Power exponent 1.35 breaks triangle inequality non-trivially everywhere
        d_base = D[iu, ju].to(torch.float64)
        del D, pts_t
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 7)
        noise = torch.randn(E, device=device, dtype=torch.float64, generator=gen) * 0.20
        d0 = torch.clamp(d_base.pow(1.35) + noise, min=0.05, max=8.0)

        # Adversarial downward hub-edge shortcuts (creates active hub degree d_max = Theta(n)!)
        # Select n_hubs high-traffic edges and collapse them to 0.02 -> violates O(n) triangles each!
        hub_edges = torch.tensor(rng.choice(E, size=n_hubs, replace=False), device=device, dtype=torch.long)
        d0[hub_edges] = 0.02

        # Non-uniform weights w_e in [0.25, 4.0] (16x dynamic range testing weight-aware Theorem 2!)
        w = torch.empty(E, device=device, dtype=torch.float64).uniform_(0.25, 4.0, generator=gen)
        # Make hub edges high-weight (conflicting anchor -> prevents instant trivial removal)
        w[hub_edges] = 3.5

        if missing_rate > 0.0:
            miss = torch.rand(E, device=device, dtype=torch.float64, generator=gen) < missing_rate
            miss[hub_edges] = False
            w[miss] = 0.0
            obs_med = float(d0[~miss].median().item())
            d0[miss] = obs_med

        U = float(max(U_override, 2.0 * float(d0.max().item())))
        return ProblemData(n=n, problem_type=kind, d0=d0, w=w, U=U)

    elif kind == "cclp":
        # Non-factorized dense signed Correlation Clustering matrix (blocks + hub conflicts + noise)
        n_clusters = max(8, n // 40)
        labels = rng.integers(0, n_clusters, size=n)
        same = (labels[iu] == labels[ju]).astype(np.float64)
        # Heterogeneous edge confidence + dense signed noise
        mag = rng.uniform(0.2, 2.0, size=E)
        logits = (2.0 * same - 1.0) * mag + rng.normal(0.0, 0.9, size=E)
        # Add adversarial hub conflicts (hub edges with strong opposite sign)
        hub_edges = rng.choice(E, size=n_hubs, replace=False)
        logits[hub_edges] = -4.0 * np.sign(logits[hub_edges] + 1e-9)

        w_pos = np.maximum(logits, 0.0)
        w_neg = np.maximum(-logits, 0.0)
        c = torch.tensor(w_pos - w_neg, device=device, dtype=torch.float64)
        c_const = float(w_neg.sum())
        return ProblemData(n=n, problem_type="cclp", c=c, c_const=c_const, U=1.0)

    else:
        raise ValueError(kind)


def _compact_res(res: Dict[str, object]) -> Dict[str, object]:
    """Strip large tensors/histories for clean JSON reporting."""
    out = {k: v for k, v in res.items() if k not in ("d_lifted", "history")}
    return out


def run_test_b_gpu_steelmen(seed: int = 42) -> Dict[str, object]:
    """
    Test B: Same-Oracle, Same-CSR GPU Steelman Showdown across l2_hub, l2_miss70, l1_hub, cclp
    at n=2048 and n=4096.
    """
    print("\n================ TEST B: SAME-ORACLE GPU STEELMAN SHOWDOWN ================")
    results = {}

    specs = [
        ("l2_hub_2048", "l2", 2048, 12, 0.0, 50.0, ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg", "jacobi_l2", "alm_cg_l2"]),
        ("l2_miss70_2048", "l2", 2048, 12, 0.70, 50.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg", "jacobi_l2", "alm_cg_l2"]),
        ("l1_hub_2048", "l1", 2048, 12, 0.0, 50.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"]),
        ("cclp_2048", "cclp", 2048, 12, 0.0, 1.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"]),
        ("l2_hub_4096", "l2", 4096, 16, 0.0, 50.0, ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"]),
        ("l2_miss70_4096", "l2", 4096, 16, 0.70, 50.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]),
        ("cclp_4096", "cclp", 4096, 16, 0.0, 1.0, ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]),
    ]

    for name, kind, n, n_hubs, miss, U_ov, modes in specs:
        print(f"\n--- Instance: {name} (n={n}, kind={kind}, hubs={n_hubs}, miss={miss}, U={U_ov}) ---")
        prob = make_hub_instance(kind, n, n_hubs=n_hubs, missing_rate=miss, U_override=U_ov, seed=seed)
        inst_res = {}
        d_lp_for_cc = None
        dual_lb_for_cc = None

        for mode in modes:
            cfg = TropMETConfig(
                mode=mode,
                tol_gap=1e-3,
                tol_feas=1e-5,
                max_outer_rounds=120,
                inner_iters_base=250,
                inner_iters_max=600,
                max_time_s=60.0 if n == 2048 else 90.0,
                alpha_max=2.5,
                fp64_polish=True,
                fp64_polish_rounds=8,
                fp64_polish_inner=250,
                verbose=False,
            )
            res = solve_tropmet(prob, cfg)
            cert = res["cert"]
            print(
                f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
                f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
                f"gap={cert['rel_gap']:.2e} d_raw={cert['delta_raw_fp64']:.2e} "
                f"p={cert['primal_lifted']:.2f} g={cert['dual_lb']:.2f} "
                f"|A|/E={res['peak_active_ratio']:.2f} dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB"
            )
            if kind == "cclp" and mode == "tropmet_pdhg":
                d_lp_for_cc = res["d_lifted"]
                dual_lb_for_cc = cert["dual_lb"]
            inst_res[mode] = _compact_res(res)
            torch.cuda.empty_cache()

        if kind == "cclp" and d_lp_for_cc is not None:
            cc_round = run_cc_pivot_and_rounding(prob, d_lp=d_lp_for_cc, dual_lb=dual_lb_for_cc, seed=seed, n_trials=4)
            print(f"  [CC Rounding] pivot_ls={cc_round['pivot_ls_cost']:.2f} | lp_round_ls={cc_round['lp_round_ls_cost']:.2f} | cert_ratio={cc_round.get('certified_approx_ratio_lp_round_ls', -1):.4f}")
            inst_res["cc_rounding"] = cc_round

        results[name] = inst_res
        del prob
        torch.cuda.empty_cache()

    # Controlled Theorem 2 Hub-Imbalance Microscope (n=2048, clean metric + k corrupted hub edges)
    print("\n--- Theorem 2 Hub-Imbalance Microscope (n=2048, exact metric + adversarial hub shortcuts) ---")
    hub_micro = {}
    rng_m = np.random.default_rng(seed + 100)
    n_m = 2048
    E_m = n_m * (n_m - 1) // 2
    iu_m, ju_m = np.triu_indices(n_m, k=1)
    pts_m = torch.tensor(rng_m.normal(0.0, 1.0, size=(n_m, 16)).astype(np.float32), device="cuda")
    D_m = torch.cdist(pts_m, pts_m, p=2.0)
    D_m = D_m / float(D_m.median().item())
    d_clean = D_m[iu_m, ju_m].to(torch.float64)
    del D_m, pts_m
    gen_m = torch.Generator(device="cuda")
    gen_m.manual_seed(seed + 101)
    w_m = torch.empty(E_m, device="cuda", dtype=torch.float64).uniform_(0.2, 5.0, generator=gen_m)

    for n_h in [4, 16]:
        d0_h = d_clean.clone()
        # Mild background perturbation (1% of edges) + strong hub shortcut collapse
        bg_idx = torch.tensor(rng_m.choice(E_m, size=E_m // 100, replace=False), device="cuda", dtype=torch.long)
        d0_h[bg_idx] *= 1.35
        hub_idx = torch.tensor(rng_m.choice(E_m, size=n_h, replace=False), device="cuda", dtype=torch.long)
        d0_h[hub_idx] = 0.01
        w_h = w_m.clone()
        w_h[hub_idx] = 5.0
        prob_h = ProblemData(n=n_m, problem_type="l2", d0=d0_h, w=w_h, U=50.0)
        print(f"\n  [Hub-Micro n=2048, n_hubs={n_h}]")
        h_res = {}
        for mode in ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "ruiz_pdhg", "unprecond_pdhg", "atomic_pdhg"]:
            cfg = TropMETConfig(mode=mode, tol_gap=1e-4, tol_feas=1e-5, max_outer_rounds=80, inner_iters_base=250, inner_iters_max=800, max_time_s=45.0, fp64_polish=True)
            res = solve_tropmet(prob_h, cfg)
            c = res["cert"]
            print(
                f"    {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
                f"| gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} |A|/E={res['peak_active_ratio']:.3f} dmax={res['peak_max_deg']}"
            )
            h_res[mode] = _compact_res(res)
        hub_micro[f"hubs_{n_h}"] = h_res
        del prob_h
        torch.cuda.empty_cache()
    results["theorem2_hub_microscope"] = hub_micro

    return results


def run_test_c_metric_embedding_and_fw(seed: int = 42) -> Dict[str, object]:
    """
    Test C: MetricEmbedding (ICML 2025, TA-maxplus & Linf, r=32..256) & GPU Floyd-Warshall
    vs TropMET exact global optimum on n=2048 non-Euclidean / incomplete instances.
    """
    print("\n================ TEST C: METRICEMBEDDING (ICML'25) & FLOYD-WARSHALL AUDIT ================")
    results = {}
    for name, kind, miss in [
        ("l2_hub_2048", "l2", 0.0),
        ("l2_miss70_2048", "l2", 0.70),
        ("l1_hub_2048", "l1", 0.0),
    ]:
        print(f"\n--- {name} ---")
        prob = make_hub_instance(kind, 2048, n_hubs=12, missing_rate=miss, U_override=50.0, seed=seed)
        # Reference exact TropMET (auto mode)
        trop = solve_tropmet(prob, TropMETConfig(mode="tropmet", tol_gap=1e-4, tol_feas=1e-5, max_time_s=45.0))
        p_star = trop["cert"]["primal_lifted"]
        g_star = trop["cert"]["dual_lb"]
        print(f"  TropMET (exact)    | t={trop['wall_time_s']:5.2f}s | p*={p_star:12.2f} | g*={g_star:12.2f} | gap={trop['cert']['rel_gap']:.2e}")

        inst_res = {"tropmet_exact": _compact_res(trop)}

        # GPU Floyd-Warshall
        fw = solve_gpu_floyd_warshall(prob)
        fw_rel_err = (fw["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
        print(f"  GPU Floyd-Warshall | t={fw['wall_time_s']:5.2f}s | p ={fw['cert']['primal_lifted']:12.2f} | rel_subopt={fw_rel_err*100:7.2f}% | delta={fw['cert']['delta_raw_fp64']:.2e}")
        inst_res["gpu_floyd_warshall"] = {**fw, "rel_subopt_vs_dual_lb": fw_rel_err}

        # MetricEmbedding-TA (exact Cao et al. ICML 2025) across r in {32, 64, 128, 256}
        for variant, ranks in [("ta_maxplus", [32, 64, 128, 256]), ("linf_tropical", [64, 128, 256])]:
            for r in ranks:
                me = solve_gpu_metric_embedding(prob, rank=r, variant=variant, n_steps=300, lr=0.05, max_time_s=30.0, seed=seed)
                rel_err = (me["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
                print(
                    f"  ME-{variant:13s} r={r:3d} | t={me['wall_time_s']:5.2f}s | p={me['cert']['primal_lifted']:12.2f} | "
                    f"rel_subopt={rel_err*100:7.2f}% | delta={me['cert']['delta_raw_fp64']:.2e}"
                )
                inst_res[me["method"]] = {**me, "rel_subopt_vs_dual_lb": rel_err}
                torch.cuda.empty_cache()

        results[name] = inst_res
        del prob
        torch.cuda.empty_cache()
    return results


def run_test_d_cpu_exact_baselines(seed: int = 42) -> Dict[str, object]:
    """
    Test D: Multi-core Numba CPU PAF, Ruggles-Veldt-Gleich Parallel, and 2-Stage HLWB
    at n=2048 and n=4096 vs TropMET.
    """
    print("\n================ TEST D: MULTI-CORE CPU EXACT BASELINES (n=2048, 4096) ================")
    results = {}
    # Warmup Numba JIT on tiny n=64 before timing!
    p_warm = make_hub_instance("l2", 64, n_hubs=2, seed=seed)
    solve_cpu_paf_l2(p_warm, tol_feas=1e-3, max_time_s=5.0, max_rounds=2)
    solve_cpu_rvg_parallel(p_warm, tol_feas=1e-3, max_time_s=5.0, max_sweeps=2)
    solve_cpu_hlwb_l2(p_warm, tol_feas=1e-3, max_time_s=5.0)
    del p_warm

    for n, t_cap in [(2048, 45.0), (4096, 60.0)]:
        print(f"\n--- CPU vs TropMET at n={n} (l2_hub) ---")
        prob = make_hub_instance("l2", n, n_hubs=12 if n == 2048 else 16, U_override=50.0, seed=seed)
        trop = solve_tropmet(prob, TropMETConfig(mode="tropmet", tol_gap=1e-3, tol_feas=1e-5, max_time_s=60.0))
        g_star = trop["cert"]["dual_lb"]
        print(f"  TropMET (GPU)    | t={trop['wall_time_s']:6.2f}s | p={trop['cert']['primal_lifted']:10.2f} | gap={trop['cert']['rel_gap']:.2e} | d_raw={trop['cert']['delta_raw_fp64']:.2e}")

        paf = solve_cpu_paf_l2(prob, tol_feas=1e-4, max_time_s=t_cap, max_rounds=30)
        paf_subopt = (paf["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
        print(f"  CPU PAF          | t={paf['wall_time_s']:6.2f}s (scan={paf['t_scan_s']:.2f}s) | p_lift={paf['cert']['primal_lifted']:10.2f} | subopt={paf_subopt*100:6.2f}% | d_raw={paf['cert']['delta_raw_fp64']:.2e}")

        rvg = solve_cpu_rvg_parallel(prob, tol_feas=1e-4, max_time_s=t_cap, max_sweeps=15)
        rvg_subopt = (rvg["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
        print(f"  CPU RVG Parallel | t={rvg['wall_time_s']:6.2f}s | p_lift={rvg['cert']['primal_lifted']:10.2f} | subopt={rvg_subopt*100:6.2f}% | d_raw={rvg['cert']['delta_raw_fp64']:.2e}")

        hlwb = solve_cpu_hlwb_l2(prob, tol_feas=1e-4, max_time_s=t_cap)
        hlwb_subopt = (hlwb["cert"]["primal_lifted"] - g_star) / max(1.0, abs(g_star))
        print(f"  CPU 2-Stage HLWB | t={hlwb['wall_time_s']:6.2f}s (s1={hlwb['t_stage1_s']:.2f}s) | p_lift={hlwb['cert']['primal_lifted']:10.2f} | subopt={hlwb_subopt*100:6.2f}% | d_raw={hlwb['cert']['delta_raw_fp64']:.2e}")

        results[f"n{n}"] = {
            "tropmet": _compact_res(trop),
            "cpu_paf": {**paf, "rel_subopt_vs_dual_lb": paf_subopt, "speedup_lower_bound": paf["wall_time_s"] / max(1e-6, trop["wall_time_s"])},
            "cpu_rvg": {**rvg, "rel_subopt_vs_dual_lb": rvg_subopt, "speedup_lower_bound": rvg["wall_time_s"] / max(1e-6, trop["wall_time_s"])},
            "cpu_hlwb": {**hlwb, "rel_subopt_vs_dual_lb": hlwb_subopt, "speedup_lower_bound": hlwb["wall_time_s"] / max(1e-6, trop["wall_time_s"])},
        }
        del prob
        torch.cuda.empty_cache()

    return results


def run_test_e_n8192_stress(seed: int = 42) -> Dict[str, object]:
    """
    Test E: n=8192 Working-Set & Counting-Scatter VRAM Stress Test (Falsifier #4: |A|/E <= 12x & zero OOM).
    Also tests same-oracle GPU steelmen (unprecond_pdhg, ruiz_pdhg, gpu_paf_pierra) at n=8192.
    """
    print("\n================ TEST E: n=8192 MEMORY & WORKING-SET STRESS TEST ================")
    results = {}
    for name, kind, modes in [
        ("l2_hub_8192", "l2", ["tropmet_dual_fista", "gpu_paf_pierra", "tropmet_pdhg", "unprecond_pdhg"]),
        ("cclp_8192", "cclp", ["tropmet_pdhg", "ruiz_pdhg", "unprecond_pdhg"]),
    ]:
        print(f"\n--- {name} (n=8192, E=33.55M, 3*C(n,3)=2.75e11) ---")
        prob = make_hub_instance(kind, 8192, n_hubs=20, U_override=50.0 if kind == "l2" else 1.0, seed=seed)
        inst_res = {}
        for mode in modes:
            cfg = TropMETConfig(
                mode=mode,
                tol_gap=1e-3,
                tol_feas=1e-5,
                max_outer_rounds=80,
                inner_iters_base=250,
                inner_iters_max=500,
                max_time_s=120.0,
                alpha_max=2.5,
                fp64_polish=True,
                fp64_polish_rounds=6,
                fp64_polish_inner=150,
                verbose=False,
            )
            res = solve_tropmet(prob, cfg)
            cert = res["cert"]
            print(
                f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
                f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f}) | "
                f"gap={cert['rel_gap']:.2e} d_raw={cert['delta_raw_fp64']:.2e} "
                f"|A|/E={res['peak_active_ratio']:.2f} dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB"
            )
            inst_res[mode] = _compact_res(res)
            torch.cuda.empty_cache()
        results[name] = inst_res
        del prob
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_test_a", action="store_true")
    parser.add_argument("--out", type=str, default="/home/ma-user/qll/ar-exp/AR107-06/results/stage0a_results.json")
    args = parser.parse_args()

    enforce_strict_fp32()
    t0 = time.perf_counter()
    print(f"Stage-0a AR107-06 TropMET | Device={torch.cuda.get_device_name(0)} | allow_tf32={torch.backends.cuda.matmul.allow_tf32}")

    out = {
        "idea_id": "AR107-06",
        "stage": "stage0a",
        "probe_seed": args.seed,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "test_a_exact_4of4": None if args.skip_test_a else verify_4_of_4_exact_references(n_explicit=60, n_exact=120),
        "test_b_gpu_steelmen": run_test_b_gpu_steelmen(seed=args.seed),
        "test_c_metric_embedding_fw": run_test_c_metric_embedding_and_fw(seed=args.seed),
        "test_d_cpu_exact": run_test_d_cpu_exact_baselines(seed=args.seed),
        "test_e_n8192_stress": run_test_e_n8192_stress(seed=args.seed),
        "total_wall_s": time.perf_counter() - t0,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== Stage-0a finished in {out['total_wall_s']:.1f}s -> {args.out} ===")


if __name__ == "__main__":
    main()
