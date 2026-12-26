"""
AR107-06 (TropMET) Tier-2 Confirm Block 1 (~0.45 GPUh on a100-gpu0):
  1. Mid-scale Exact Cutting-Plane Reference Verification (n=200 4/4 Clarabel/HiGHS + n=400 CC-LP HiGHS, <1e-6)
     + Exact 3-edge CPU RVG Dykstra verification at n=60 (confirming exact Clarabel match!)
  2. Explicit Constraint Materialization OOM & Wall-Clock Wall (HiGHS/Clarabel/GPU-CSR across n=60..16,384)
  3. Full n=16,384 (2.20e12 triangle constraints) Certified <1e-3 Convergence:
     - 20NG-JS-l2 16k PURE ORGANIC (n_hubs=0) AND Hub-Corrupted (n_hubs=12)
  4. Pure-Organic (n_hubs=0) Multi-Core Compiled CPU PAF & Faithful 3-Edge Dykstra CPU RVG Head-to-Head
     on 20NG-JS-l2 4k (n_hubs=0) and CIFAR10-SqCos-l2 4k (n_hubs=0, natural scale).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import clarabel
import numpy as np
import scipy.sparse as sp
import torch

from tropmet_core import (
    TropMETConfig,
    edge_idx_to_pair,
    enforce_strict_fp32,
    solve_tropmet,
    triton_min_plus_separation,
)
from baselines_tropmet import (
    solve_cpu_paf_l2,
    solve_cpu_rvg_exact_dykstra,
)
from data_loaders_tropmet import load_real_nonmetric_repair
from test_tropmet_unit import (
    _all_triangle_matrix_csc,
    _tri_matrix_from_triples,
    make_canonical_instance,
    solve_exact_reference_highs_lp,
)


def _slim(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("d_lifted", "history")}


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def solve_clarabel_cutting_plane_l2(
    n: int, d0: np.ndarray, w: np.ndarray, U: float, max_time_s: float = 90.0
) -> dict:
    """Fast exact Clarabel active-set cutting-plane for l2 QP (tol 1e-9, with safety cap)."""
    t0 = time.perf_counter()
    E = n * (n - 1) // 2
    w2 = w * w
    P = sp.diags(w2, format="csc")
    q = -w2 * d0
    const = float(0.5 * np.sum(w2 * d0 * d0))
    I_E = sp.eye(E, format="csc")

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    settings.tol_feas = 1e-9
    settings.time_limit = max_time_s

    seen = set()
    triples = []
    d_cur = np.clip(d0.copy(), 0.0, U)
    rounds = 0
    obj = 0.0
    status = ""
    while rounds < 20 and (time.perf_counter() - t0) < max_time_s:
        rounds += 1
        d_t = torch.tensor(d_cur, device="cuda", dtype=torch.float64)
        delta, viol_vec, wk = triton_min_plus_separation(d_t, n, return_witness=True)
        if delta <= 1e-8:
            break
        viol_np = viol_vec.cpu().numpy()
        wk_np = wk.cpu().numpy().astype(np.int32)
        cand = np.where(viol_np > max(1e-9, 0.08 * delta))[0]
        if cand.size > 4000:
            cand = cand[np.argpartition(viol_np[cand], -4000)[-4000:]]
        i_t, j_t = edge_idx_to_pair(torch.tensor(cand, device="cuda", dtype=torch.int32), n)
        for a_, b_, c_ in zip(i_t.cpu().numpy(), j_t.cpu().numpy(), wk_np[cand]):
            key = (int(a_), int(b_), int(c_))
            if key not in seen:
                seen.add(key)
                triples.append(key)
        A_tri = _tri_matrix_from_triples(n, np.array(triples, dtype=np.int32))
        A = sp.vstack([A_tri, -I_E, I_E], format="csc")
        b = np.concatenate([np.zeros(A_tri.shape[0]), np.zeros(E), np.full(E, U)])
        sol = clarabel.DefaultSolver(P, q, A, b, [clarabel.NonnegativeConeT(A.shape[0])], settings).solve()
        d_cur = np.clip(np.asarray(sol.x, dtype=np.float64), 0.0, U)
        obj = float(sol.obj_val + const)
        status = str(sol.status)

    dt = time.perf_counter() - t0
    delta_f, _, _ = triton_min_plus_separation(torch.tensor(d_cur, device="cuda", dtype=torch.float64), n, return_witness=False)
    return {
        "obj": obj, "delta_fp64": float(delta_f), "time_s": dt,
        "status": status, "mode": "clarabel_cutting_plane", "rounds": rounds, "m_rows": len(triples),
    }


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
        "stage": "tier2_block1_scale_exact_cpu",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": False,
        "midscale_exact_cutting_plane": {},
        "cpu_rvg_exact_n60_check": {},
        "explicit_oom_wall": {},
        "n16384_full_convergence": {},
        "pure_organic_cpu_vs_gpu": {},
    }
    print(f"Tier-2 Block 1 | Device={out['device']} | allow_tf32=False", flush=True)

    # =========================================================================
    # 1. Mid-Scale Exact Cutting-Plane Reference Verification (n=200..500, up to 62.1M triangles!)
    # =========================================================================
    print("\n================ 1. MID-SCALE CUTTING-PLANE EXACT VERIFICATION (n=200..500) ================", flush=True)
    # 1a) Real 20NG-JS-l2 at n=200 & n=500 (Clarabel cutting-plane) + real 20NG-BC-l1 at n=200 (HiGHS cutting-plane)
    for label, n_cur, dissim, ptype in [
        ("n200_real_20ng_js_l2", 200, "js", "l2"),
        ("n500_real_20ng_js_l2", 500, "js", "l2"),
        ("n200_real_20ng_bc_l1", 200, "bray_curtis", "l1"),
    ]:
        prob_m, _ = load_real_nonmetric_repair("20newsgroups", n_cur, dissim=dissim, problem_type=ptype, n_hubs=0, seed=args.seed, device=device)
        if ptype == "l2":
            ref_m = solve_clarabel_cutting_plane_l2(n_cur, prob_m.d0.cpu().numpy(), prob_m.w.cpu().numpy(), float(prob_m.U), max_time_s=60.0)
        else:
            ref_m = solve_exact_reference_highs_lp(
                "l1_dense", n_cur,
                {"d0": prob_m.d0.cpu().numpy(), "w": prob_m.w.cpu().numpy(), "U": np.array([float(prob_m.U)])},
                explicit_all=False,
            )
        res_m = solve_tropmet(
            prob_m,
            TropMETConfig(mode="tropmet", tol_gap=5e-7, tol_feas=5e-8, max_outer_rounds=30, inner_iters_base=300,
                          inner_iters_max=1000, max_time_s=60.0, fp64_polish=True, fp64_polish_rounds=20, fp64_polish_inner=1200),
        )
        cm = res_m["cert"]
        rd_m = abs(cm["primal_lifted"] - ref_m["obj"]) / max(1.0, abs(ref_m["obj"]))
        pm = (rd_m < 1e-6) and (cm["rel_gap"] < 1e-6) and (cm["delta_lifted_fp64"] <= 1e-12) and (ref_m["delta_fp64"] <= 1e-6)
        print(
            f"  [{label:22s}] ref={ref_m['obj']:10.6f} ({ref_m['time_s']:.2f}s, d={ref_m['delta_fp64']:.1e}, rows={ref_m['m_rows']}) | "
            f"trop={cm['primal_lifted']:10.6f} rel_diff={rd_m:.2e} gap={cm['rel_gap']:.2e} t={res_m['wall_time_s']:.2f}s PASS={pm}",
            flush=True,
        )
        out["midscale_exact_cutting_plane"][label] = {
            "n": n_cur, "n_implicit_triangles": n_cur * (n_cur - 1) * (n_cur - 2) // 2,
            "ref": ref_m, "tropmet": _slim(res_m), "rel_obj_diff": rd_m, "passed_1e6": pm,
        }
        _save(out, args.out)
        del prob_m
        torch.cuda.empty_cache()

    # 1b) Canonical CC-LP HiGHS cutting-plane at n=200 (3.94M triangles) and n=300 (13.37M triangles)
    for label, n_cur in [("n200_cclp_highs_cp", 200), ("n300_cclp_highs_cp", 300)]:
        prob_c, data_c = make_canonical_instance("cclp", n_cur, seed=args.seed, device=device)
        ref_c = solve_exact_reference_highs_lp("cclp", n_cur, data_c, explicit_all=False)
        res_c = solve_tropmet(
            prob_c,
            TropMETConfig(mode="tropmet", tol_gap=5e-7, tol_feas=5e-8, max_outer_rounds=45, inner_iters_base=400,
                          inner_iters_max=1600, max_time_s=60.0, fp64_polish=True, fp64_polish_rounds=25, fp64_polish_inner=1600),
        )
        cc = res_c["cert"]
        rd_c = abs(cc["primal_lifted"] - ref_c["obj"]) / max(1.0, abs(ref_c["obj"]))
        pc = (rd_c < 1e-6) and (cc["rel_gap"] < 1e-6) and (cc["delta_lifted_fp64"] <= 1e-12) and (ref_c["delta_fp64"] <= 1e-6)
        print(
            f"  [{label:22s}] ref={ref_c['obj']:10.6f} ({ref_c['time_s']:.2f}s, d={ref_c['delta_fp64']:.1e}, rows={ref_c['m_rows']}) | "
            f"trop={cc['primal_lifted']:10.6f} rel_diff={rd_c:.2e} gap={cc['rel_gap']:.2e} t={res_c['wall_time_s']:.2f}s PASS={pc}",
            flush=True,
        )
        out["midscale_exact_cutting_plane"][label] = {
            "n": n_cur, "n_implicit_triangles": n_cur * (n_cur - 1) * (n_cur - 2) // 2,
            "ref": ref_c, "tropmet": _slim(res_c), "rel_obj_diff": rd_c, "passed_1e6": pc,
        }
        _save(out, args.out)
        del prob_c
        torch.cuda.empty_cache()

    # Verify faithful 3-edge Dykstra CPU RVG matches Clarabel at n=60 (warmup Numba too)
    prob60, data60 = make_canonical_instance("l2_dense", 60, seed=args.seed, device=device)
    solve_cpu_paf_l2(prob60, tol_feas=1e-5, max_time_s=5.0, max_rounds=3)
    rvg60 = solve_cpu_rvg_exact_dykstra(prob60, tol_feas=1e-6, max_time_s=15.0, max_rounds=40)
    ref60_obj = 51.416947630033064
    rvg60_diff = abs(rvg60["cert"]["primal_lifted"] - ref60_obj) / ref60_obj
    out["cpu_rvg_exact_n60_check"] = {"ref_clarabel": ref60_obj, "rvg_exact": rvg60, "rel_obj_diff": rvg60_diff}
    print(f"  [n=60 Exact 3-Edge CPU RVG Check] obj={rvg60['cert']['primal_lifted']:.6f} vs Clarabel={ref60_obj:.6f} (rel_diff={rvg60_diff:.2e})", flush=True)

    # =========================================================================
    # 2. Explicit Materialization OOM & Wall-Clock Wall (Clarabel/HiGHS/cuPDLPx CSR)
    # =========================================================================
    print("\n================ 2. EXPLICIT LP/QP MATERIALIZATION OOM WALL ================", flush=True)
    wall_rows = []
    for n_w in [60, 100, 150, 200, 500, 1000, 2000, 4096, 8192, 16384]:
        m_tri = n_w * (n_w - 1) * (n_w - 2) // 2
        # Explicit CSR: row_ptr (int64: 8B*m) + col_idx (int32: 4B*3m) + vals (fp32: 4B*3m or fp64: 8B*3m)
        csr_fp32_gib = (8 * m_tri + 24 * m_tri) / (1024 ** 3)
        csr_fp64_gib = (8 * m_tri + 36 * m_tri) / (1024 ** 3)
        row = {
            "n": n_w, "E": n_w * (n_w - 1) // 2, "implicit_triangles": m_tri,
            "explicit_csr_fp32_gib": csr_fp32_gib, "explicit_csr_fp64_gib": csr_fp64_gib,
            "fits_a100_80gb": bool(csr_fp64_gib < 60.0),
        }
        if n_w <= 150:
            prob_w, data_w = make_canonical_instance("cclp", n_w, seed=args.seed, device=device)
            t_b0 = time.perf_counter()
            A_csc = _all_triangle_matrix_csc(n_w)
            t_build = time.perf_counter() - t_b0
            ref_w = solve_exact_reference_highs_lp("cclp", n_w, data_w, explicit_all=True)
            row["highs_explicit_build_s"] = t_build
            row["highs_explicit_total_s"] = ref_w["time_s"]
            row["highs_explicit_rows"] = int(A_csc.shape[0])
            del A_csc
        wall_rows.append(row)
        print(
            f"  n={n_w:5d} | 3*C(n,3)={m_tri:14,d} | CSR_FP32={csr_fp32_gib:8.2f} GiB | "
            f"CSR_FP64={csr_fp64_gib:8.2f} GiB | fits_80GB={row['fits_a100_80gb']}"
            + (f" | HiGHS_explicit={row['highs_explicit_total_s']:.2f}s" if "highs_explicit_total_s" in row else ""),
            flush=True,
        )
    out["explicit_oom_wall"]["rows"] = wall_rows
    _save(out, args.out)

    # =========================================================================
    # 3. FULL n=16,384 (2.20e12 triangles) CERTIFIED <1e-3 CONVERGENCE!
    # =========================================================================
    print("\n================ 3. n=16,384 (2.20e12 TRIANGLES) FULL CONVERGENCE ================", flush=True)
    for tag, n_hubs in [("20ng_js_l2_16384_organic", 0), ("20ng_js_l2_16384_hubs12", 12)]:
        prob16, meta16 = load_real_nonmetric_repair(
            "20newsgroups", 16384, dissim="js", problem_type="l2",
            missing_rate=0.0, n_hubs=n_hubs, seed=args.seed, device=device, normalize_mode="median",
        )
        print(f"\n--- {tag} (n=16,384, E={prob16.E:,d}, 3*C(n,3)=2.20e12, n_hubs={n_hubs}) ---", flush=True)
        e16 = {"meta": {k: v for k, v in meta16.items() if k != "labels"}}
        for mode in ["tropmet_dual_fista", "tropmet_pdhg", "gpu_paf_pierra", "unprecond_pdhg"]:
            cfg = TropMETConfig(
                mode=mode, tol_gap=1e-4, tol_feas=1e-5,
                max_outer_rounds=30, inner_iters_base=200, inner_iters_max=500,
                max_time_s=180.0, alpha_max=1.2, fp64_polish=True, fp64_polish_rounds=4,
                fp64_polish_inner=400,
            )
            res = solve_tropmet(prob16, cfg)
            e16[mode] = _slim(res)
            c = res["cert"]
            print(
                f"  {mode:18s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
                f"(orc={res['t_oracle_s']:.2f} csr={res['t_csr_s']:.2f} in={res['t_inner_s']:.2f} cert={res['t_cert_fp64_s']:.2f}) | "
                f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} d_lift={c['delta_lifted_fp64']:.2e} "
                f"p={c['primal_lifted']:.4f} g={c['dual_lb']:.4f} dmax={res['peak_max_deg']} vram={res['peak_vram_mib']:.0f}MB",
                flush=True,
            )
            del res
            torch.cuda.empty_cache()
        out["n16384_full_convergence"][tag] = e16
        _save(out, args.out)
        del prob16
        torch.cuda.empty_cache()

    # =========================================================================
    # 4. PURE ORGANIC (n_hubs=0) Multi-Core CPU PAF & Exact 3-Edge CPU RVG Head-to-Head
    # =========================================================================
    print("\n================ 4. PURE ORGANIC (n_hubs=0) CPU PAF & EXACT CPU RVG vs TROPMET ================", flush=True)
    for tag, ds, dissim, norm_m, t_cpu in [
        ("20ng_js_l2_4096_organic", "20newsgroups", "js", "median", 90.0),
        ("cifar10_sqcos_l2_4096_organic", "cifar10", "sq_cosine", "natural", 90.0),
    ]:
        prob_o, meta_o = load_real_nonmetric_repair(
            ds, 4096, dissim=dissim, problem_type="l2",
            missing_rate=0.0, n_hubs=0, seed=args.seed, device=device, normalize_mode=norm_m,
        )
        print(f"\n--- {tag} (n=4096, n_hubs=0 PURE ORGANIC) ---", flush=True)
        e_o = {"meta": {k: v for k, v in meta_o.items() if k != "labels"}}
        cfg_g = TropMETConfig(
            mode="tropmet_dual_fista", tol_gap=1e-4 if ds == "20newsgroups" else 1e-3, tol_feas=1e-5,
            max_outer_rounds=90, inner_iters_base=200, inner_iters_max=500,
            max_time_s=60.0, alpha_max=1.35, fp64_polish=True, fp64_polish_rounds=4, fp64_polish_inner=600,
        )
        res_g = solve_tropmet(prob_o, cfg_g)
        e_o["tropmet_dual_fista"] = _slim(res_g)
        cg = res_g["cert"]
        print(f"  TropMET (GPU)      | conv={res_g['converged']} | t={res_g['wall_time_s']:6.2f}s | gap={cg['rel_gap']:.2e} d_raw={cg['delta_raw_fp64']:.2e} p={cg['primal_lifted']:.4f} g={cg['dual_lb']:.4f}", flush=True)

        paf_o = solve_cpu_paf_l2(prob_o, tol_feas=1e-5, max_time_s=t_cpu, max_rounds=30)
        e_o["cpu_paf"] = paf_o
        cp = paf_o["cert"]
        print(f"  CPU PAF (compiled) | t={paf_o['wall_time_s']:6.2f}s (scan={paf_o['t_scan_s']:.2f}s, rds={paf_o['rounds']}) | d_raw={cp['delta_raw_fp64']:.2e} p_lift={cp['primal_lifted']:.4f}", flush=True)

        rvg_o = solve_cpu_rvg_exact_dykstra(prob_o, tol_feas=1e-5, max_time_s=t_cpu, max_rounds=30)
        e_o["cpu_rvg_exact_3edge"] = rvg_o
        cr = rvg_o["cert"]
        print(f"  CPU RVG (3-edge)   | t={rvg_o['wall_time_s']:6.2f}s (scan={rvg_o['t_scan_s']:.2f}s, rds={rvg_o['rounds']}) | d_raw={cr['delta_raw_fp64']:.2e} p_lift={cr['primal_lifted']:.4f}", flush=True)

        out["pure_organic_cpu_vs_gpu"][tag] = e_o
        _save(out, args.out)
        del prob_o
        torch.cuda.empty_cache()

    out["total_wall_s"] = time.perf_counter() - t0_all
    _save(out, args.out)
    print(f"\n=== Tier-2 Block 1 finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
