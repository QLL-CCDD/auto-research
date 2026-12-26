"""
AR107-06 (TropMET) Gate-2 Rework Step 1 — OFFLINE CPU Benchmark (A3 G8 Fix)
===========================================================================
Runs 100% OFFLINE on CPU (CUDA_VISIBLE_DEVICES="", ZERO GPU slot held!) to benchmark
fair cache-optimized multi-core CPU PAF (`cpu_paf_opt`: contiguous row-wise D[i,k]+D[j,k]
float32 SIMD scan + compiled Numba dedup without seen.clear() bug) against TropMET GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import numba as nb
import torch

from baselines_tropmet import solve_cpu_paf_opt_l2
from data_loaders_tropmet import load_real_nonmetric_repair
from data_loaders_tier2 import load_pbmc5k_metric_repair


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    nb.set_num_threads(args.threads)
    t0_all = time.perf_counter()
    out = {
        "idea_id": "AR107-06",
        "stage": "gate2_step1_cpu_paf_opt",
        "numba_threads": int(nb.get_num_threads()),
        "cpu_model": "Intel(R) Xeon(R) Platinum 8378A CPU @ 3.00GHz",
        "benchmarks": {},
    }
    print(f"Gate-2 Step 1 Offline CPU PAF Opt | threads={nb.get_num_threads()}", flush=True)

    # Warmup JIT on tiny n=64
    p_w, _ = load_real_nonmetric_repair("20newsgroups", 64, dissim="js", problem_type="l2", n_hubs=2, seed=42, device="cpu")
    solve_cpu_paf_opt_l2(p_w, tol_feas=1e-4, max_time_s=5.0, max_rounds=2, cert_device="cpu")
    del p_w

    cases = [
        ("20ng_js_l2_4096_organic", lambda: load_real_nonmetric_repair("20newsgroups", 4096, dissim="js", problem_type="l2", n_hubs=0, seed=42, device="cpu"), 90.0),
        ("20ng_js_l2_4096_hubs12", lambda: load_real_nonmetric_repair("20newsgroups", 4096, dissim="js", problem_type="l2", n_hubs=12, seed=42, device="cpu"), 90.0),
        ("cifar10_sqcos_l2_4096_organic", lambda: load_real_nonmetric_repair("cifar10", 4096, dissim="sq_cosine", problem_type="l2", n_hubs=0, seed=42, device="cpu", normalize_mode="natural"), 90.0),
        ("pbmc5k_js_l2_4096_organic_s101", lambda: load_pbmc5k_metric_repair(n=4096, dissim="js", problem_type="l2", n_hubs=0, seed=101, device="cpu"), 90.0),
        ("pbmc5k_bc_l2_4096_organic_s101", lambda: load_pbmc5k_metric_repair(n=4096, dissim="bray_curtis", problem_type="l2", n_hubs=0, seed=101, device="cpu"), 90.0),
    ]

    for tag, loader, tcap in cases:
        prob, meta = loader()
        res = solve_cpu_paf_opt_l2(prob, tol_feas=1e-5, max_time_s=tcap, max_rounds=40, sweeps_per_round=8, cert_device="cpu")
        out["benchmarks"][tag] = {"meta": {k: v for k, v in meta.items() if k != "labels"}, "cpu_paf_opt": res}
        print(
            f"  [{tag:32s}] conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s "
            f"(scan={res['t_scan_s']:.2f}s dedup={res['t_dedup_s']:.2f}s proj={res['t_proj_s']:.2f}s rds={res['rounds']}) "
            f"| d_raw64={res['cert']['delta_raw_fp64']:.2e} p_raw={res['cert']['primal_raw']:.4f}",
            flush=True,
        )
        _save(out, args.out)
        del prob

    # Also test 64-thread scaling on 20NG-JS-l2 4k organic to verify memory-bandwidth saturation
    nb.set_num_threads(64)
    prob64, _ = load_real_nonmetric_repair("20newsgroups", 4096, dissim="js", problem_type="l2", n_hubs=0, seed=42, device="cpu")
    res64 = solve_cpu_paf_opt_l2(prob64, tol_feas=1e-5, max_time_s=90.0, max_rounds=40, sweeps_per_round=8, cert_device="cpu")
    out["benchmarks"]["20ng_js_l2_4096_organic_64threads"] = {"cpu_paf_opt": res64}
    print(
        f"  [20ng_js_l2_4096_organic_64t     ] conv={str(res64['converged']):5s} | t={res64['wall_time_s']:6.2f}s "
        f"(scan={res64['t_scan_s']:.2f}s rds={res64['rounds']}) | d_raw64={res64['cert']['delta_raw_fp64']:.2e}",
        flush=True,
    )
    out["total_wall_s"] = time.perf_counter() - t0_all
    _save(out, args.out)
    print(f"\n=== Offline CPU PAF Opt finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
