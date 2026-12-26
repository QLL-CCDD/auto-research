"""
AR103-09 (BasePoly-GPU) — Stage-0a Part 0 v2:
1. Re-verify fixed Warp-Level Fujishige-Wolfe MNP (k_r <= 16) across all 4 weighted submodular types (<1e-12 KKT).
2. Front-line algorithm steelman showdown on true power-law public hypergraphs:
   - NDC-substances (d_max/d_mean = 162.6, d_max/d_med = 1475, d_max/d_min = 5901)
   - tags-ask-ubuntu (d_max/d_mean = 86.9, d_max/d_med = 677, d_max/d_min = 19631)
   - congress-bills (d_max/d_mean = 6.7, dense-skew reference + Discrete DSFM)
   comparing Inc-rHPDHG (alpha=0/0.5/1.0, rho=1.8) & Inc-HDRS vs PC-2011-Vanilla,
   Veto-1A (Unprecond rHPDHG), Veto-1B (Unprecond PDHG/DRS), Dual-FISTA (FixedL & Adaptive),
   and compiled CPU Incidence-RCDM.
3. Merges verified results into results/part0_checks.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from basepoly_gpu import (
    CUT_SQRT_SYM,
    CUT_UNIT,
    CSRHypergraph,
    check_base_polytope_kkt_2k,
    cpu_incidence_rcdm_qdsfm_numba,
    cpu_mnp_single_numba,
    launch_mnp_warp_gpu,
    solve_dual_fista,
    solve_inc_hdrs,
    solve_pdhg_family,
)
from run_part0 import _summarize_solver, load_xgi_congress_bills, solve_mnp_clarabel


def verify_mnp_fixed() -> Dict:
    print("\n=== [Part 0 v2 / Check 1b] Fixed Warp-Level Fujishige-Wolfe MNP Exactness (k_r <= 16) ===", flush=True)
    rng = np.random.default_rng(42)
    R_mnp = 500
    ks = rng.integers(3, 17, size=R_mnp)
    ks[:14] = np.arange(3, 17)
    ptr_mnp = np.zeros(R_mnp + 1, dtype=np.int64)
    np.cumsum(ks, out=ptr_mnp[1:])
    nnz_mnp = int(ptr_mnp[-1])
    v_mnp = rng.standard_normal(nnz_mnp) * 3.0
    a_mnp = rng.uniform(0.2, 5.0, size=nnz_mnp)
    w_mnp = rng.uniform(0.5, 4.0, size=R_mnp)

    ptr_g = torch.from_numpy(ptr_mnp).cuda()
    v_g = torch.from_numpy(v_mnp).cuda()
    a_g = torch.from_numpy(a_mnp).cuda()
    w_g = torch.from_numpy(w_mnp).cuda()

    mnp_results = {}
    for mtype, mname in [(0, "w_sqrt"), (1, "w_log1p"), (2, "w_sqrt_sym"), (3, "w_min_cut")]:
        y_gpu, iters_gpu = launch_mnp_warp_gpu(ptr_g, v_g, a_g, w_g, mnp_type=mtype, max_iters=400, tol_gap=1e-26)
        torch.cuda.synchronize()
        y_gpu_np = y_gpu.cpu().numpy()
        iters_np = iters_gpu.cpu().numpy()

        max_err_cpu = 0.0
        max_sub_v, max_eq_v, max_vi_v = 0.0, 0.0, 0.0
        max_err_clarabel = 0.0
        n_hit_max = int(np.sum(iters_np >= 400))
        for r in range(R_mnp):
            s, e = ptr_mnp[r], ptr_mnp[r + 1]
            y_cpu = cpu_mnp_single_numba(v_mnp[s:e], a_mnp[s:e], w_mnp[r], mtype, max_iters=400)
            err = float(np.max(np.abs(y_gpu_np[s:e] - y_cpu)))
            if err > max_err_cpu:
                max_err_cpu = err
            if r < 40:
                sv, ev, vv = check_base_polytope_kkt_2k(y_gpu_np[s:e], v_mnp[s:e], a_mnp[s:e], w_mnp[r], mtype)
                max_sub_v = max(max_sub_v, sv)
                max_eq_v = max(max_eq_v, ev)
                max_vi_v = max(max_vi_v, vv)
            if r < 8 and (e - s) <= 10:
                y_cl = solve_mnp_clarabel(v_mnp[s:e], a_mnp[s:e], w_mnp[r], mtype)
                max_err_clarabel = max(max_err_clarabel, float(np.max(np.abs(y_gpu_np[s:e] - y_cl))))

        mnp_results[mname] = {
            "max_err_gpu_vs_cpu": max_err_cpu,
            "max_err_gpu_vs_clarabel_k_le10": max_err_clarabel,
            "kkt_2k_max_subset_viol": max_sub_v,
            "kkt_2k_max_eq_viol": max_eq_v,
            "kkt_2k_max_vi_viol": max_vi_v,
            "mean_wolfe_iters": float(np.mean(iters_np)),
            "max_wolfe_iters": int(np.max(iters_np)),
            "n_hit_max_iters": n_hit_max,
            "pass_lt_1e12": (max_err_cpu < 1e-12 and max_sub_v < 1e-12 and max_eq_v < 1e-12 and max_vi_v < 1e-12),
        }
        print(
            f"  [MNP-fixed {mname:10s}] vs_cpu={max_err_cpu:.3e}, vs_clarabel={max_err_clarabel:.3e}, "
            f"2^k_KKT=({max_sub_v:.2e},{max_eq_v:.2e},{max_vi_v:.2e}), mean_it={np.mean(iters_np):.1f}, max_it={np.max(iters_np)}",
            flush=True,
        )

    # Throughput benchmark R=100k
    R_bench = 100_000
    ks_b = rng.integers(4, 17, size=R_bench)
    ptr_b = np.zeros(R_bench + 1, dtype=np.int64)
    np.cumsum(ks_b, out=ptr_b[1:])
    nnz_b = int(ptr_b[-1])
    ptr_bg = torch.from_numpy(ptr_b).cuda()
    v_bg = torch.randn(nnz_b, dtype=torch.float64, device="cuda") * 3.0
    a_bg = torch.rand(nnz_b, dtype=torch.float64, device="cuda") * 4.0 + 0.2
    w_bg = torch.rand(R_bench, dtype=torch.float64, device="cuda") * 2.0 + 0.5
    launch_mnp_warp_gpu(ptr_bg, v_bg, a_bg, w_bg, mnp_type=2, max_iters=400)
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        launch_mnp_warp_gpu(ptr_bg, v_bg, a_bg, w_bg, mnp_type=2, max_iters=400)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mnp_results["throughput_100k_cliques_k4_16_fp64_ms"] = float(np.median(times_ms))
    print(f"  [MNP-fixed throughput] 100k cliques (k in 4..16, FP64) = {np.median(times_ms):.2f} ms", flush=True)
    return mnp_results


def run_dataset_showdown(name: str, data_path: str, tlim: float = 8.0, max_it: int = 8000) -> Dict:
    print(f"\n=== [Part 0 v2 / Power-Law Showdown] Dataset: {name} ===", flush=True)
    N, edges = load_xgi_congress_bills(data_path)
    hg = CSRHypergraph(N, edges, cut_type=CUT_SQRT_SYM, dtype=torch.float64)
    d_mean = float(np.mean(hg.deg_np))
    d_med = float(np.median(hg.deg_np))
    print(
        f"  Stats: N={hg.N}, R={hg.R}, nnz={hg.nnz}, d_max={hg.d_max}, d_med={d_med:.1f}, d_mean={d_mean:.1f}, "
        f"d_max/d_mean={hg.d_max/d_mean:.1f}, d_max/d_med={hg.d_max/max(1.0,d_med):.1f}, k_med={hg.k_med:.1f}, k_max={hg.k_max}",
        flush=True,
    )

    rng = np.random.default_rng(777)
    deg_order = np.argsort(hg.deg_np)

    # Workload 1: H1 QDSFM Local Diffusion / Personalized PageRank (5 low-to-median degree seed nodes)
    c_ppr = np.zeros(N, dtype=np.float64)
    seeds = deg_order[int(0.4 * N) : int(0.4 * N) + 5]
    c_ppr[seeds] = -20.0

    # Workload 2: H2 QDSFM Hypergraph TV SSL (5% labeled +/- 5.0)
    c_ssl = np.zeros(N, dtype=np.float64)
    labeled = rng.choice(N, size=max(10, int(0.05 * N)), replace=False)
    c_ssl[labeled[: len(labeled) // 2]] = -5.0
    c_ssl[labeled[len(labeled) // 2 :]] = +5.0

    # Workload 3: H3 Exact Discrete DSFM (strictly concave sqrt(j(k-j)), Dual-FISTA inapplicable!)
    c_dsfm = rng.standard_normal(N) * np.maximum(1.0, np.sqrt(hg.deg_np))

    out = {
        "dataset_stats": {
            "name": name,
            "N": hg.N,
            "R": hg.R,
            "nnz": hg.nnz,
            "d_max": hg.d_max,
            "d_med": d_med,
            "d_mean": d_mean,
            "d_min_nz": hg.d_min_nz,
            "d_max_over_d_mean": hg.d_max / d_mean,
            "d_max_over_d_med": hg.d_max / max(1.0, d_med),
            "d_max_over_d_min": hg.d_max / max(1, hg.d_min_nz),
            "k_median": hg.k_med,
            "k_max": hg.k_max,
        },
        "workloads": {},
    }

    for wname, prob, c_np in [
        ("H1_QDSFM_PPR_sqrt_sym", "qdsfm", c_ppr),
        ("H2_QDSFM_SSL_sqrt_sym", "qdsfm", c_ssl),
        ("H3_DSFM_Discrete_sqrt_sym", "dsfm", c_dsfm),
    ]:
        print(f"\n  --- {name} / {wname} (tol=1e-8, tlim={tlim}s) ---", flush=True)
        c_gpu = torch.from_numpy(c_np).cuda()
        arms = {}

        # Inc-rHPDHG (alpha=0 = PC-2011+rHPDHG, alpha=0.5, alpha=1.0; rho=1.8)
        for fw_mode, label in [
            ("const", "Inc_rHPDHG_alpha0_PC2011_rH"),
            ("k_inv_half", "Inc_rHPDHG_alpha05"),
            ("k_inv", "Inc_rHPDHG_alpha10"),
        ]:
            res = solve_pdhg_family(
                hg, c_gpu, problem=prob, precond="isometry", factor_weight_mode=fw_mode,
                use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.8,
                max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
            )
            arms[label] = _summarize_solver(res)

        # Inc-HDRS (fixed delta-balanced gamma, alpha=0 and alpha=0.5)
        for fw_mode, label in [
            ("const", "Inc_HDRS_alpha0"),
            ("k_inv_half", "Inc_HDRS_alpha05"),
        ]:
            res = solve_inc_hdrs(
                hg, c_gpu, problem=prob, factor_weight_mode=fw_mode,
                use_halpern=True, use_restart=True, use_adaptive_gamma=True, reflection_rho=1.8,
                max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
            )
            arms[label] = _summarize_solver(res)

        # PC-2011 Vanilla (tau_i = 1/d_i, sigma_r = 1, NO Halpern, NO restart, NO adaptive sigma)
        res_pc = solve_pdhg_family(
            hg, c_gpu, problem=prob, precond="isometry", factor_weight_mode="const",
            use_halpern=False, use_restart=False, use_adaptive_sigma=False,
            max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
        )
        arms["PC2011_Vanilla_DiagPDHG"] = _summarize_solver(res_pc)

        # Veto-1A: Unpreconditioned rHPDHG (scalar tau = eta/(sigma0*d_max), SAME rho=1.8 + restarts + adaptive sigma0)
        res_v1a = solve_pdhg_family(
            hg, c_gpu, problem=prob, precond="unprecond", factor_weight_mode="const",
            use_halpern=True, use_restart=True, use_adaptive_sigma=True, reflection_rho=1.8,
            max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
        )
        arms["Veto1A_Unprecond_rHPDHG"] = _summarize_solver(res_v1a)

        # Veto-1B: Unpreconditioned Vanilla PDHG
        res_v1b = solve_pdhg_family(
            hg, c_gpu, problem=prob, precond="unprecond", factor_weight_mode="const",
            use_halpern=False, use_restart=False, use_adaptive_sigma=False,
            max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
        )
        arms["Veto1B_Unprecond_VanillaPDHG"] = _summarize_solver(res_v1b)

        if prob == "qdsfm":
            # Dual-FISTA (FixedL = d_max + O'Donoghue-Candes restart)
            res_ff = solve_dual_fista(
                hg, c_gpu, backtrack=False, restart=True,
                max_iters=max_it, tol_gap=1e-8, check_every=25, time_limit_s=tlim,
            )
            arms["Dual_FISTA_FixedL"] = _summarize_solver(res_ff)

            # Compiled CPU Incidence-RCDM (50 sweeps on small/med datasets)
            n_sw = 50 if hg.nnz < 250_000 else 15
            t0 = time.perf_counter()
            x_rcdm, y_rcdm = cpu_incidence_rcdm_qdsfm_numba(
                N, hg.ptr_np, hg.node_idx_np, hg.weights_np, hg.cut_type, c_np, n_sw
            )
            t_rcdm = time.perf_counter() - t0
            rcdm_cert = hg.qdsfm_certificate(torch.from_numpy(x_rcdm).cuda(), torch.from_numpy(y_rcdm).cuda(), c_gpu)
            arms["CPU_Incidence_RCDM"] = {
                "sweeps": n_sw,
                "time_s": t_rcdm,
                "best_gap": rcdm_cert["abs_gap"],
                "best_rel_gap": rcdm_cert["rel_gap"],
                "dual_obj": rcdm_cert["dual_obj"],
            }
        else:
            arms["Dual_FISTA_FixedL"] = {"applicable": False, "reason": "Dual D_L(y) = sum_i min(0, c_i + (K^T y)_i) is nonsmooth"}

        for aname, ainfo in arms.items():
            if "time_to_gap" in ainfo:
                t6 = ainfo["time_to_gap"].get("1e-06")
                t8 = ainfo["time_to_gap"].get("1e-08")
                i6 = ainfo["iters_to_gap"].get("1e-06")
                i8 = ainfo["iters_to_gap"].get("1e-08")
                t6s = f"{t6:.3f}s({i6})" if t6 is not None else "DNF"
                t8s = f"{t8:.3f}s({i8})" if t8 is not None else "DNF"
                print(
                    f"    {aname:30s} | t@1e-6={t6s:14s} | t@1e-8={t8s:14s} | "
                    f"final_gap={ainfo['best_gap']:.2e} ({ainfo['iters']}it, {ainfo['time_s']:.2f}s)",
                    flush=True,
                )
            elif "sweeps" in ainfo:
                print(f"    {aname:30s} | {ainfo['sweeps']} sweeps in {ainfo['time_s']:.2f}s | gap={ainfo['best_gap']:.2e}", flush=True)
            else:
                print(f"    {aname:30s} | N/A ({ainfo.get('reason','')})", flush=True)

        out["workloads"][wname] = arms

    return out


def main():
    base_json = "/root/qll/ar-exp/AR103-09/results/part0_checks.json"
    t0 = time.perf_counter()
    mnp_fixed = verify_mnp_fixed()

    showdowns = {}
    for ds_name, fname, tlim in [
        ("NDC-substances", "/root/qll/ar-exp/AR103-09/data/NDC-substances.json", 6.0),
        ("tags-ask-ubuntu", "/root/qll/ar-exp/AR103-09/data/tags-ask-ubuntu.json", 8.0),
        ("congress-bills", "/root/qll/ar-exp/AR103-09/data/congress-bills.json", 10.0),
    ]:
        showdowns[ds_name] = run_dataset_showdown(ds_name, fname, tlim=tlim)

    v2_s = time.perf_counter() - t0
    with open(base_json, "r", encoding="utf-8") as f:
        rep = json.load(f)

    # Archive run1 MNP for full audit transparency, store fixed MNP + power-law showdown
    rep["check1_kernel_exactness"]["warp_mnp_k_le16_run1_before_endpoint_fix"] = rep["check1_kernel_exactness"]["warp_mnp_k_le16"]
    rep["check1_kernel_exactness"]["warp_mnp_k_le16"] = mnp_fixed
    rep["check4_powerlaw_steelmen_v2"] = showdowns
    rep["meta"]["part0_v2_wall_s"] = v2_s
    rep["meta"]["total_part0_gpuh"] = (rep["meta"]["total_wall_s"] + v2_s) / 3600.0

    with open(base_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\n[DONE] Part 0 v2 merged into {base_json} in {v2_s:.1f}s (cumulative Part 0 = {rep['meta']['total_part0_gpuh']:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
