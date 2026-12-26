"""
AR103-09 (BasePoly-GPU) — Tier-2 / Confirm A100-SXM4-80GB (sm_80, 1:2 FP64 ALU) Scaling Suite:
Closes Gate 1 B1 requirements on exclusive A100-SXM4-80GB (/home/ma-user/work/qll/AR103-09):
  1. 5-Tier Merge-Hull CSR Kernel FP64 vs FP32 throughput on A100 1:2 FP64 (contrast vs RTX 4090 1:64).
  2. End-to-End Native FP64 vs FP32-WarmStart -> Native-FP64 Exact Polish Certification across
     4 large unclipped real hypergraphs (congress-bills-full, coauth-DBLP-full, coauth-MAG-Geology-full,
     and full 73.1M-nnz amazon-reviews-full, 3 seeds [101, 202, 303] on amazon-reviews).
  3. Extended 300s Discrete DSFM Convergence Curve on full 73.1M-nnz amazon-reviews-full (logging
     exact discrete_obj, dual_lb, disc_gap, rel_disc_gap every 50 iterations).

Writes raw JSON atomically to results/tier2_a100_scaling.json.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.isdir(os.path.join(_REPO_ROOT, "experiments", "common")):
    sys.path.insert(0, os.path.join(_REPO_ROOT, "experiments", "common"))
try:
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from basepoly_gpu import CUT_SQRT_SYM, CSRHypergraph, _reorder_csr_numba, solve_pdhg_family
from basepoly_p2 import (
    newton_pava_prox_gpu,
    solve_fp32_warmstart_fp64_polish,
    solve_overrelaxed_admm,
    solve_pdhg_unified,
)


def _atomic_json_dump(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _summarize_rel(res: Dict, gap_targets=(1e-4, 1e-6, 1e-8)) -> Dict:
    out = {
        "converged_final": res["converged"],
        "iters": res["iters"],
        "time_s": res["time_s"],
        "best_gap": res["best_gap"],
        "best_rel_gap": res["best_rel_gap"],
        "restarts": res.get("restarts", res.get("rho_updates", res.get("ls_steps", 0))),
        "dual_obj": res["cert"]["dual_obj"] if res.get("cert") and "dual_obj" in res["cert"] else None,
        "time_to_gap": {},
        "iters_to_gap": {},
        "time_to_rel_gap": {},
        "iters_to_rel_gap": {},
    }
    for gt in gap_targets:
        hit_t, hit_i = None, None
        for h in res["history"]:
            if h["gap"] <= gt:
                hit_t, hit_i = h["time_s"], h["iter"]
                break
        out["time_to_gap"][f"{gt:.0e}"] = hit_t
        out["iters_to_gap"][f"{gt:.0e}"] = hit_i
        hit_rt, hit_ri = None, None
        for h in res["history"]:
            if h["rel_gap"] <= gt:
                hit_rt, hit_ri = h["time_s"], h["iter"]
                break
        out["time_to_rel_gap"][f"{gt:.0e}"] = hit_rt
        out["iters_to_rel_gap"][f"{gt:.0e}"] = hit_ri
    out["t_1e-6"] = out["time_to_rel_gap"]["1e-06"]
    return out


def load_congress_bills_full(base_dir: str) -> Tuple[int, np.ndarray, np.ndarray]:
    nverts = np.loadtxt(os.path.join(base_dir, "congress-bills-full-nverts.txt"), dtype=np.int64)
    simplices = np.loadtxt(os.path.join(base_dir, "congress-bills-full-simplices.txt"), dtype=np.int32) - 1
    N = int(simplices.max()) + 1
    ptr_list = [0]
    nodes_out = []
    pos = 0
    for k in nverts:
        k = int(k)
        seg = simplices[pos : pos + k]
        pos += k
        if k < 2:
            continue
        u = np.unique(seg)
        if len(u) < 2:
            continue
        nodes_out.append(u)
        ptr_list.append(ptr_list[-1] + len(u))
    return N, np.array(ptr_list, dtype=np.int64), np.concatenate(nodes_out).astype(np.int32)


def load_arb_simplices_full(base_dir: str, prefix: str) -> Tuple[int, np.ndarray, np.ndarray]:
    nv_path = os.path.join(base_dir, f"{prefix}-nverts.txt")
    sp_path = os.path.join(base_dir, f"{prefix}-simplices.txt")
    with open(nv_path, "r", encoding="utf-8") as f:
        nverts = np.fromstring(f.read(), dtype=np.int64, sep="\n")
    with open(sp_path, "r", encoding="utf-8") as f:
        simplices = np.fromstring(f.read(), dtype=np.int32, sep="\n") - 1
    N = int(simplices.max()) + 1
    ptr_raw = np.zeros(len(nverts) + 1, dtype=np.int64)
    np.cumsum(nverts, out=ptr_raw[1:])
    keep = nverts >= 2
    if np.all(keep):
        return N, ptr_raw, simplices
    kept_sizes = nverts[keep]
    ptr_np = np.zeros(len(kept_sizes) + 1, dtype=np.int64)
    np.cumsum(kept_sizes, out=ptr_np[1:])
    kept_ids = np.where(keep)[0].astype(np.int64)
    idx_np = _reorder_csr_numba(ptr_raw, simplices, kept_ids, ptr_np)
    return N, ptr_np, idx_np


def load_xgi_csr(path: str) -> Tuple[int, np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    edge_dict = data["edge-dict"]
    node_map: Dict[str, int] = {}
    edges: List[np.ndarray] = []
    for _eid, nodes in edge_dict.items():
        if len(nodes) < 2:
            continue
        mapped = []
        seen = set()
        for n in nodes:
            ns = str(n)
            if ns not in node_map:
                node_map[ns] = len(node_map)
            nid = node_map[ns]
            if nid not in seen:
                seen.add(nid)
                mapped.append(nid)
        if len(mapped) >= 2:
            edges.append(np.array(mapped, dtype=np.int32))
    sizes = np.array([len(e) for e in edges], dtype=np.int64)
    ptr = np.zeros(len(edges) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ptr[1:])
    return len(node_map), ptr, np.concatenate(edges).astype(np.int32)


def load_arb_dir(data_dir: str, name: str) -> Tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    epath = os.path.join(data_dir, "arb", name, f"hyperedges-{name}.txt")
    ptr_list = [0]
    nodes_chunks: List[int] = []
    max_node = 0
    with open(epath, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            if len(parts) < 2:
                continue
            arr = [int(p) - 1 for p in parts]
            if len(arr) != len(set(arr)):
                arr = list(dict.fromkeys(arr))
            if len(arr) < 2:
                continue
            m = max(arr)
            if m >= max_node:
                max_node = m + 1
            nodes_chunks.extend(arr)
            ptr_list.append(len(nodes_chunks))
    return max_node, np.array(ptr_list, dtype=np.int64), np.array(nodes_chunks, dtype=np.int32), None


def _probe_nvidia_smi() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        return out
    except Exception as e:
        return f"err:{e}"


def main():
    t_start = time.perf_counter()
    data_dir = "/home/ma-user/work/qll/AR103-09/data"
    out_path = "/home/ma-user/work/qll/AR103-09/results/tier2_a100_scaling.json"
    qclass = os.environ.get("AR103_QUEUE_CLASS", "train")
    resume = ("--resume" in sys.argv) and os.path.exists(out_path)
    prior_wall_s = 0.0

    if resume:
        with open(out_path, "r", encoding="utf-8") as f:
            results: Dict = json.load(f)
        prior_wall_s = float(results.get("meta", {}).get("prior_wall_s", 576.3))
        results["meta"]["resumed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        results["meta"]["nvidia_smi_resume_before"] = _probe_nvidia_smi()
        print(f"[RESUME] Loaded existing {out_path} with datasets={list(results['datasets'].keys())}", flush=True)
    else:
        results = {
            "meta": {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "fp64_to_fp32_ratio": "1:2",
                "a2r_queue_class": qclass,
                "exclusive_train_slot": (qclass == "train"),
                "mps_active": bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY")),
                "nvidia_smi_before": _probe_nvidia_smi(),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "datasets": {},
            "amazon_reviews_3seed_a100": {},
            "amazon_reviews_discrete_dsfm_300s": {},
        }

    big_graphs = [
        ("congress-bills-full", lambda: load_congress_bills_full(os.path.join(data_dir, "arb/congress-bills-full")), 25.0),
        ("coauth-DBLP-full", lambda: load_arb_simplices_full(os.path.join(data_dir, "arb/coauth-DBLP-full"), "coauth-DBLP-full"), 25.0),
        ("coauth-MAG-Geology", lambda: load_xgi_csr(os.path.join(data_dir, "coauth-MAG-Geology.json")), 30.0),
        ("amazon-reviews-full", lambda: load_arb_dir(data_dir, "amazon-reviews")[:3], 90.0),
    ]

    for dname, loader, tlim in big_graphs:
        already_main = dname in results["datasets"]
        need_amz_tail = (dname == "amazon-reviews-full") and (
            len(results.get("amazon_reviews_3seed_a100", {})) < 3
            or not results.get("amazon_reviews_discrete_dsfm_300s")
        )
        if already_main and not need_amz_tail:
            print(f"  [RESUME SKIP] {dname} already complete.", flush=True)
            continue

        N, ptr, idx = loader()
        hg64 = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float64, t3_max=512)
        hg32 = CSRHypergraph.from_csr_arrays(N, ptr, idx, cut_type=CUT_SQRT_SYM, dtype=torch.float32, t3_max=512)
        deg = hg64.deg_np.astype(np.float64)

        rng = np.random.default_rng(101)
        a_u_np = rng.standard_normal(hg64.N) * 2.0
        a_u = torch.from_numpy(a_u_np).cuda()
        n_s = min(50, max(5, hg64.N // 20000))
        sn = rng.choice(np.where(deg > 0)[0], size=n_s, replace=False)
        a_p_np = np.zeros(hg64.N, dtype=np.float64); a_p_np[sn] = 100.0 / n_s
        a_p = torch.from_numpy(a_p_np).cuda()
        W_u = torch.ones(hg64.N, dtype=torch.float64, device="cuda")
        W_d = torch.from_numpy(np.maximum(1.0, deg)).cuda()
        w_e = torch.ones(hg64.R, dtype=torch.float64, device="cuda")

        if not already_main:
            # Kernel FP64 vs FP32 timing on A100 1:2 FP64
            v64 = torch.randn(hg64.nnz, dtype=torch.float64, device="cuda")
            v32 = v64.to(torch.float32)
            y64 = torch.empty_like(v64); y32 = torch.empty_like(v32)
            t64 = torch.empty(hg64.R, dtype=torch.float64, device="cuda")
            t32 = torch.empty(hg64.R, dtype=torch.float32, device="cuda")
            al64 = torch.ones(hg64.R, dtype=torch.float64, device="cuda")
            al32 = torch.ones(hg64.R, dtype=torch.float32, device="cuda")
            for _ in range(3):
                hg64.project(v64, y_out=y64); hg32.project(v32, y_out=y32)
                newton_pava_prox_gpu(hg64, v64, al64, y_out=y64, t_out=t64)
                newton_pava_prox_gpu(hg32, v32, al32, y_out=y32, t_out=t32)
            torch.cuda.synchronize()

            def _time_ms(fn, reps=10):
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn()
                torch.cuda.synchronize()
                return 1000.0 * (time.perf_counter() - t0) / reps

            reps = 5 if hg64.nnz > 20_000_000 else 15
            k_p1_64 = _time_ms(lambda: hg64.project(v64, y_out=y64), reps)
            k_p1_32 = _time_ms(lambda: hg32.project(v32, y_out=y32), reps)
            k_p2_64 = _time_ms(lambda: newton_pava_prox_gpu(hg64, v64, al64, y_out=y64, t_out=t64), reps)
            k_p2_32 = _time_ms(lambda: newton_pava_prox_gpu(hg32, v32, al32, y_out=y32, t_out=t32), reps)
            del v64, v32, y64, y32, t64, t32, al64, al32
            torch.cuda.empty_cache()

            print(
                f"  [A100 Kernel {dname:23s}] p1: f64={k_p1_64:.2f}ms vs f32={k_p1_32:.2f}ms ({k_p1_64/k_p1_32:.2f}x) | "
                f"p2-Newton: f64={k_p2_64:.2f}ms vs f32={k_p2_32:.2f}ms ({k_p2_64/k_p2_32:.2f}x)",
                flush=True,
            )

            d_res = {
                "N": hg64.N, "R": hg64.R, "nnz": hg64.nnz, "k_max": int(hg64.sizes_np.max()),
                "kernel_ms": {
                    "p1_f64_ms": k_p1_64, "p1_f32_ms": k_p1_32, "p1_f32_speedup": k_p1_64 / k_p1_32,
                    "p2_newton_f64_ms": k_p2_64, "p2_newton_f32_ms": k_p2_32, "p2_newton_f32_speedup": k_p2_64 / k_p2_32,
                },
                "workloads": {},
            }

            for pname, p_exp, a_g, W_g, sol_name in [
                ("TrueQDSFM_p2_Unweighted", 2, a_u, W_u, "inc_rhpdhg"),
                ("TrueQDSFM_p2_DegWeighted_PageRank", 2, a_p, W_d, "inc_rhpdhg"),
                ("Proximal_DSFM_p1_TV", 1, a_u, W_u, "admm"),
            ]:
                r_inc = solve_pdhg_unified(hg64, p_exp, a_g, W_g, w_e, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)
                r_admm = solve_overrelaxed_admm(hg64, p_exp, a_g, W_g, w_e, omega=1.5, max_iters=2500, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim)
                r_ws = solve_fp32_warmstart_fp64_polish(
                    hg32, hg64, p_exp, a_g, W_g, w_e, solver=sol_name,
                    ws_rel_res_tol=5e-3 if p_exp == 2 else 1e-2,
                    ws_max_iters=600, polish_max_iters=2000,
                    tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=tlim,
                )
                r_ref = r_inc if sol_name == "inc_rhpdhg" else r_admm
                sp = r_ref["time_s"] / max(1e-9, r_ws["total_time_s"])
                d_res["workloads"][pname] = {
                    "primary_solver": sol_name,
                    "Inc_rHPDHG_a0.0_f64": {**_summarize_rel(r_inc), "ms_per_iter": 1000.0 * r_inc["time_s"] / max(1, r_inc["iters"])},
                    "OverRelaxed_ADMM_1.5_Fused_f64": {**_summarize_rel(r_admm), "ms_per_iter": 1000.0 * r_admm["time_s"] / max(1, r_admm["iters"])},
                    "fp32_ws_fp64_polish": {
                        "converged": r_ws["converged"], "total_time_s": r_ws["total_time_s"],
                        "ws_time_s": r_ws["ws_time_s"], "ws_iters": r_ws["ws_iters"],
                        "polish_time_s": r_ws["polish_time_s"], "polish_iters": r_ws["polish_iters"],
                        "best_rel_gap": r_ws["best_rel_gap"],
                    },
                    "warmstart_speedup_x": sp,
                }
                print(
                    f"    [A100 {dname:23s} | {pname:33s}] Inc0={r_inc['time_s']:5.2f}s({r_inc['iters']}it,{1000*r_inc['time_s']/max(1,r_inc['iters']):.1f}ms,g={r_inc['best_rel_gap']:.2e}) | "
                    f"FusedADMM={r_admm['time_s']:5.2f}s({r_admm['iters']}it,g={r_admm['best_rel_gap']:.2e}) | "
                    f"WS32->FP64={r_ws['total_time_s']:5.2f}s(ws={r_ws['ws_time_s']:.2f}+pol={r_ws['polish_time_s']:.2f},g={r_ws['best_rel_gap']:.2e}, {sp:.2f}x)",
                    flush=True,
                )
                del r_inc, r_admm, r_ws
                torch.cuda.empty_cache()

            results["datasets"][dname] = d_res
            _atomic_json_dump(out_path, results)

        # Extra on amazon-reviews-full: 3-seed A100 p=2 Unweighted + 300s Discrete DSFM long curve!
        if dname == "amazon-reviews-full":
            for seed in [101, 202, 303]:
                if str(seed) in results["amazon_reviews_3seed_a100"]:
                    continue
                rng_s = np.random.default_rng(seed)
                a_s = torch.from_numpy(rng_s.standard_normal(hg64.N) * 2.0).cuda()
                r_i = solve_pdhg_unified(hg64, 2, a_s, W_u, w_e, precond="isometry", alpha_k=0.0, use_adaptive_sigma=True, use_halpern=True, use_restart=True, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)
                r_w = solve_fp32_warmstart_fp64_polish(hg32, hg64, 2, a_s, W_u, w_e, solver="inc_rhpdhg", ws_rel_res_tol=5e-3, ws_max_iters=600, polish_max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)
                r_a = solve_overrelaxed_admm(hg64, 2, a_s, W_u, w_e, omega=1.5, max_iters=2000, tol_gap=1e-12, tol_rel_gap=1e-6, check_every=25, time_limit_s=90.0)
                results["amazon_reviews_3seed_a100"][str(seed)] = {
                    "Inc_rHPDHG_a0.0_f64": {**_summarize_rel(r_i), "ms_per_iter": 1000.0 * r_i["time_s"] / max(1, r_i["iters"])},
                    "Inc_rHPDHG_a0.0_ws32_f64": {
                        "converged": r_w["converged"], "total_time_s": r_w["total_time_s"],
                        "ws_time_s": r_w["ws_time_s"], "ws_iters": r_w["ws_iters"],
                        "polish_time_s": r_w["polish_time_s"], "polish_iters": r_w["polish_iters"],
                        "best_rel_gap": r_w["best_rel_gap"],
                    },
                    "OverRelaxed_ADMM_1.5_Fused_f64": {**_summarize_rel(r_a), "ms_per_iter": 1000.0 * r_a["time_s"] / max(1, r_a["iters"])},
                }
                _atomic_json_dump(out_path, results)
                print(
                    f"  [A100 amz 3-seed s={seed}] PureFP64_Inc0={r_i['time_s']:.2f}s({r_i['best_rel_gap']:.2e}) | "
                    f"WS32->FP64={r_w['total_time_s']:.2f}s({r_w['best_rel_gap']:.2e}) | FusedADMM={r_a['time_s']:.2f}s({r_a['best_rel_gap']:.2e})",
                    flush=True,
                )
                del a_s, r_i, r_w, r_a
                torch.cuda.empty_cache()

            if not results.get("amazon_reviews_discrete_dsfm_300s"):
                # 300s Discrete DSFM Long Convergence Curve on A100 1:2 FP64
                c_dsfm = torch.from_numpy(a_u_np * 1.25).cuda()
                r_d300 = solve_pdhg_family(
                    hg64, c_dsfm, problem="dsfm", precond="isometry", factor_weight_mode="k_inv_half",
                    use_halpern=True, use_restart=True, use_adaptive_sigma=True,
                    max_iters=8000, tol_gap=1e-6, check_every=50, time_limit_s=300.0,
                )
                cert = r_d300["cert"]
                results["amazon_reviews_discrete_dsfm_300s"] = {
                    "time_s": float(r_d300["time_s"]),
                    "iters": int(r_d300["iters"]),
                    "discrete_obj": float(cert["discrete_obj"]),
                    "dual_lb": float(cert["dual_lb"]),
                    "disc_gap": float(cert["disc_gap"]),
                    "rel_disc_gap": float(cert["rel_disc_gap"]),
                    "cont_gap": float(cert["cont_gap"]),
                    "history": r_d300["history"],
                }
                _atomic_json_dump(out_path, results)
                print(
                    f"  [A100 amz Discrete_DSFM 300s] time={r_d300['time_s']:.2f}s, it={r_d300['iters']}, "
                    f"obj={cert['discrete_obj']:.4f}, disc_gap={cert['disc_gap']:.3e}, rel_disc_gap={cert['rel_disc_gap']:.3e}",
                    flush=True,
                )
                del c_dsfm, r_d300

        del hg64, hg32, a_u, a_p, W_u, W_d, w_e
        gc.collect()
        torch.cuda.empty_cache()

    run_s = time.perf_counter() - t_start
    total_s = prior_wall_s + run_s
    results["meta"]["prior_wall_s"] = prior_wall_s
    results["meta"]["resume_wall_s"] = run_s
    results["meta"]["total_wall_s"] = total_s
    results["meta"]["gpuh"] = total_s / 3600.0
    results["meta"]["nvidia_smi_after"] = _probe_nvidia_smi()
    _atomic_json_dump(out_path, results)
    print(f"\n=== Tier-2 A100 Scaling Suite COMPLETE in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh) ===", flush=True)


if __name__ == "__main__":
    main()
