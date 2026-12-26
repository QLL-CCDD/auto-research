"""Part 0 Native-FP64 A100 Verification Suite (Review #86 P0-1..P0-5 Patched) for AR102-09."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks import (
    compute_cp_anova_nonadditivity,
    make_degenerate_stage_games,
    make_filar_tolwinski_cycling_mg,
    make_rapid_mixing_garnet_mg,
    make_slow_mixing_factored_mg,
    make_slow_mixing_rmdp,
    make_strongly_coupled_mixed_mg,
    rescale_factored_mg,
)
from charnes_ipm import (
    charnes_ipm_torch,
    enforce_native_fp64,
    omwu_batch_torch,
    solve_charnes_cpu_mt,
    solve_clarabel_batch_cpu,
    solve_highs_batch_cpu,
)
from cuda_charnes_kernel import charnes_ipm_hybrid_gpu, charnes_ipm_smem_gpu, get_cuda_charnes_module
from factored_solvers import (
    solve_mg_anderson,
    solve_mg_dense_rcpi,
    solve_mg_extragradient,
    solve_mg_factored_nash_cpu32,
    solve_mg_factored_nash_gpu,
    solve_mg_naive_simultaneous_pi,
    solve_mg_plain_hk,
    solve_mg_vi,
    solve_rmdp_anderson,
    solve_rmdp_dense_oracle,
    solve_rmdp_factored_nash_gpu,
    solve_rmdp_pdhg,
    solve_rmdp_plain_hk,
    solve_rmdp_vi,
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def strip_tensors(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, torch.Tensor)}


def run_section1_stage_exactness(device: torch.device, build_dir: str) -> dict[str, Any]:
    print("[Part0-1 | P0-1] Stage-Game Exactness vs HiGHS + Multi-Scale/Degenerate/Tail-Fallback Audit", flush=True)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(202601)

    suites: list[tuple[str, torch.Tensor, int]] = [
        ("general_1024x16x16_scale100", torch.empty((1024, 16, 16), dtype=torch.float64).normal_(0, 100.0, generator=gen), 128),
        ("general_512x32x32_scale100", torch.empty((512, 32, 32), dtype=torch.float64).normal_(0, 100.0, generator=gen), 64),
        ("general_256x64x64_scale100", torch.empty((256, 64, 64), dtype=torch.float64).normal_(0, 100.0, generator=gen), 32),
        ("nonsquare_128x16x32", torch.empty((128, 16, 32), dtype=torch.float64).normal_(0, 50.0, generator=gen), 64),
        ("nonsquare_128x32x16", torch.empty((128, 32, 16), dtype=torch.float64).normal_(0, 50.0, generator=gen), 64),
        ("nonsquare_64x12x48", torch.empty((64, 12, 48), dtype=torch.float64).normal_(0, 50.0, generator=gen), 64),
    ]

    results: dict[str, Any] = {"suites": {}, "degenerate": {}}
    all_chol_fails = 0
    max_highs_diff_all = 0.0

    for name, M_cpu, n_highs in suites:
        M_gpu = M_cpu.to(device)
        res_cublas = charnes_ipm_torch(M_gpu, tol=1e-11, max_iter=55)
        all_chol_fails += res_cublas["cholesky_failures"]

        res_smem = charnes_ipm_smem_gpu(M_gpu, tol=1e-11, max_iter=55, build_dir=build_dir)
        all_chol_fails += res_smem["cholesky_failures"]

        smem_vs_cublas_v = float((res_smem["v"] - res_cublas["v"]).abs().max().item())

        M_sub = M_cpu[:n_highs].numpy()
        highs_res = solve_highs_batch_cpu(M_sub, n_workers=16, warmup=0)
        v_highs = torch.tensor(highs_res["v"], dtype=torch.float64)
        diff_cublas_highs = float((res_cublas["v"][:n_highs].cpu() - v_highs).abs().max().item())
        diff_smem_highs = float((res_smem["v"][:n_highs].cpu() - v_highs).abs().max().item())
        max_highs_diff_all = max(max_highs_diff_all, diff_cublas_highs, diff_smem_highs)

        clarabel_diff = None
        if n_highs <= 64 and name == "nonsquare_128x16x32":
            cl = solve_clarabel_batch_cpu(M_sub[:16])
            if cl is not None:
                clarabel_diff = float((res_smem["v"][:16].cpu() - torch.tensor(cl["v"], dtype=torch.float64)).abs().max().item())

        entry = {
            "N": int(M_cpu.shape[0]),
            "A": int(M_cpu.shape[1]),
            "B": int(M_cpu.shape[2]),
            "cublas_med_gap": float(res_cublas["gap"].median().item()),
            "cublas_p99_gap": float(torch.quantile(res_cublas["gap"], 0.99).item()),
            "cublas_max_gap": float(res_cublas["gap"].max().item()),
            "cublas_mean_iters": float(res_cublas["iters"].float().mean().item()),
            "cublas_chol_failures": int(res_cublas["cholesky_failures"]),
            "cublas_gpu_retries": int(res_cublas["gpu_retry_count"]),
            "cublas_highs_fallbacks": int(res_cublas["highs_fallback_count"]),
            "smem_med_gap": float(res_smem["gap"].median().item()),
            "smem_p99_gap": float(torch.quantile(res_smem["gap"], 0.99).item()),
            "smem_max_gap": float(res_smem["gap"].max().item()),
            "smem_mean_iters": float(res_smem["iters"].float().mean().item()),
            "smem_chol_failures": int(res_smem["cholesky_failures"]),
            "smem_gpu_retries": int(res_smem["gpu_retry_count"]),
            "smem_highs_fallbacks": int(res_smem["highs_fallback_count"]),
            "smem_vs_cublas_max_v_diff": smem_vs_cublas_v,
            "highs_checked_n": n_highs,
            "cublas_vs_highs_max_v_diff": diff_cublas_highs,
            "smem_vs_highs_max_v_diff": diff_smem_highs,
            "clarabel_max_v_diff": clarabel_diff,
        }
        results["suites"][name] = entry
        print(
            f"  {name}: smem_med={entry['smem_med_gap']:.2e} p99={entry['smem_p99_gap']:.2e} "
            f"max={entry['smem_max_gap']:.2e} vs_HiGHS={diff_smem_highs:.2e} "
            f"retries={entry['smem_gpu_retries']} highs_fb={entry['smem_highs_fallbacks']}",
            flush=True,
        )

    M_deg, deg_labels = make_degenerate_stage_games(device)
    res_deg_cb = charnes_ipm_torch(M_deg, tol=1e-11, max_iter=60)
    res_deg_sm = charnes_ipm_smem_gpu(M_deg, tol=1e-11, max_iter=60, build_dir=build_dir)
    highs_deg = solve_highs_batch_cpu(M_deg.cpu().numpy(), n_workers=4, warmup=0)
    v_deg_h = torch.tensor(highs_deg["v"], dtype=torch.float64)
    all_chol_fails += res_deg_cb["cholesky_failures"] + res_deg_sm["cholesky_failures"]

    deg_rows = []
    for i, lbl in enumerate(deg_labels):
        d_cb = float(abs(res_deg_cb["v"][i].item() - v_deg_h[i].item()))
        d_sm = float(abs(res_deg_sm["v"][i].item() - v_deg_h[i].item()))
        max_highs_diff_all = max(max_highs_diff_all, d_cb, d_sm)
        deg_rows.append(
            {
                "label": lbl,
                "cublas_gap": float(res_deg_cb["gap"][i].item()),
                "smem_gap": float(res_deg_sm["gap"][i].item()),
                "cublas_vs_highs_v_diff": d_cb,
                "smem_vs_highs_v_diff": d_sm,
                "smem_iters": int(res_deg_sm["iters"][i].item()),
            }
        )
        print(f"    deg[{lbl}]: smem_gap={deg_rows[-1]['smem_gap']:.2e} vs_HiGHS={d_sm:.2e}", flush=True)

    results["degenerate"] = {
        "cases": deg_rows,
        "max_smem_gap": float(res_deg_sm["gap"].max().item()),
        "max_cublas_gap": float(res_deg_cb["gap"].max().item()),
        "total_cholesky_failures": int(all_chol_fails),
        "max_highs_v_diff_all": float(max_highs_diff_all),
        "smem_highs_fallbacks": int(res_deg_sm["highs_fallback_count"]),
    }
    return results


def run_section2_roofline_benchmark(device: torch.device, build_dir: str, cpu_workers: int = 32) -> dict[str, Any]:
    print(f"[Part0-2 | P0-5] A100 FP64 Stage-Game Roofline & Warmed {cpu_workers}-Core CPU Benchmark", flush=True)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(202602)

    for b_w in (8, 16, 32, 64):
        Mw = torch.randn((128, b_w, b_w), dtype=torch.float64, device=device)
        charnes_ipm_smem_gpu(Mw, tol=1e-10, build_dir=build_dir)
        charnes_ipm_torch(Mw, tol=1e-10)
    torch.cuda.synchronize(device)

    rows = []
    configs = [
        (16384, 8),
        (2048, 16),
        (16384, 16),
        (65536, 16),
        (2048, 32),
        (16384, 32),
        (65536, 32),
        (2048, 64),
        (16384, 64),
        (65536, 64),
    ]

    for N, B in configs:
        M_cpu = torch.empty((N, B, B), dtype=torch.float64).normal_(0.0, 10.0, generator=gen)
        M_gpu = M_cpu.to(device)

        smem_times = []
        smem_res = None
        for _ in range(3):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            smem_res = charnes_ipm_smem_gpu(M_gpu, tol=1e-10, max_iter=55, build_dir=build_dir)
            torch.cuda.synchronize(device)
            smem_times.append(time.perf_counter() - t0)
        t_smem = float(np.median(smem_times))

        cublas_times = []
        cb_res = None
        for _ in range(3):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            cb_res = charnes_ipm_torch(M_gpu, tol=1e-10, max_iter=55)
            torch.cuda.synchronize(device)
            cublas_times.append(time.perf_counter() - t0)
        t_cublas = float(np.median(cublas_times))

        best_gpu_t = min(t_smem, t_cublas)
        smem_speedup_vs_cublas = t_cublas / max(t_smem, 1e-9)

        omwu_stats = {}
        omwu_n = min(N, 16384 if B <= 32 else 4096)
        M_omwu = M_gpu[:omwu_n]
        for tol_tag, tol_v, cap_it in [("1e-2", 1e-2, 500), ("1e-6", 1e-6, 2000), ("1e-10", 1e-10, 2000)]:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            ores = omwu_batch_torch(M_omwu, tol=tol_v, max_iter=cap_it, check_every=50)
            torch.cuda.synchronize(device)
            dt = (time.perf_counter() - t0) * (float(N) / float(omwu_n))
            omwu_stats[tol_tag] = {
                "scaled_time_s": dt,
                "measured_n": omwu_n,
                "iters_used": int(ores["iters_used"]),
                "med_gap": float(ores["gap"].median().item()),
                "max_gap": float(ores["gap"].max().item()),
                "reached_all": bool(float(ores["gap"].max().item()) <= tol_v),
            }

        cpu_highs_n = N if (N <= 2048 and B <= 32) else min(N, 1024 if B <= 32 else 256)
        highs_cpu = solve_highs_batch_cpu(M_cpu[:cpu_highs_n].numpy(), n_workers=cpu_workers, warmup=32)
        t_highs_scaled = highs_cpu["time_s"] * (float(N) / float(cpu_highs_n))

        cpu_ipm_n = N if (N <= 2048 and B <= 32) else min(N, 2048 if B <= 32 else 512)
        ipm_cpu = solve_charnes_cpu_mt(M_cpu[:cpu_ipm_n], tol=1e-10, max_iter=55, n_workers=cpu_workers, warmup=True)
        t_ipm_cpu_scaled = ipm_cpu["time_s"] * (float(N) / float(cpu_ipm_n))

        row = {
            "N": N,
            "A": B,
            "B": B,
            "smem_time_s": t_smem,
            "smem_med_gap": float(smem_res["gap"].median().item()),
            "smem_max_gap": float(smem_res["gap"].max().item()),
            "smem_chol_fail": int(smem_res["cholesky_failures"]),
            "smem_highs_fb": int(smem_res["highs_fallback_count"]),
            "cublas_time_s": t_cublas,
            "cublas_med_gap": float(cb_res["gap"].median().item()),
            "cublas_max_gap": float(cb_res["gap"].max().item()),
            "smem_vs_cublas_speedup": smem_speedup_vs_cublas,
            "best_gpu_solver": "smem" if t_smem <= t_cublas else "cublas",
            "best_gpu_time_s": best_gpu_t,
            "omwu": omwu_stats,
            "cpu_highs_32c_time_s": t_highs_scaled,
            "cpu_highs_measured_n": cpu_highs_n,
            "cpu_charnes_32c_time_s": t_ipm_cpu_scaled,
            "cpu_charnes_measured_n": cpu_ipm_n,
            "gpu_vs_cpu_highs_32c_speedup": t_highs_scaled / max(best_gpu_t, 1e-9),
            "gpu_vs_cpu_charnes_32c_speedup": t_ipm_cpu_scaled / max(best_gpu_t, 1e-9),
        }
        rows.append(row)
        print(
            f"  |S|={N:5d} B={B:2d}: SMEM={t_smem*1e3:7.2f}ms (max_gap={row['smem_max_gap']:.1e}, fb={row['smem_highs_fb']}) "
            f"cuBLAS={t_cublas*1e3:7.2f}ms (SMEM/cuBLAS={smem_speedup_vs_cublas:5.2f}x) | "
            f"CPU32-HiGHS={t_highs_scaled:6.2f}s ({row['gpu_vs_cpu_highs_32c_speedup']:6.1f}x) "
            f"CPU32-IPM={t_ipm_cpu_scaled:6.2f}s ({row['gpu_vs_cpu_charnes_32c_speedup']:5.1f}x)",
            flush=True,
        )
        del M_gpu
        torch.cuda.empty_cache()

    return {"configs": rows}


def run_section3_parity_anticycling_and_p04(device: torch.device, build_dir: str) -> dict[str, Any]:
    print("[Part0-3 | P0-4] Dense RCPI Parity, Scale-Invariance (1e4 Phi, 1e-4 Psi), KL Boundary & FT Cycling", flush=True)
    stage_fn = lambda M, tol=1e-11: charnes_ipm_hybrid_gpu(M, tol=tol, smem_max_b=32, build_dir=build_dir)

    mg_parity = []
    for S, r in [(64, 16), (256, 32), (512, 32)]:
        game = make_slow_mixing_factored_mg(S=S, A=8, B=8, r=r, gamma=0.99, device=device, seed=300 + S)
        res_fn = solve_mg_factored_nash_gpu(game, stage_fn, tol=1e-11, stage_tol=1e-12)
        res_dense = solve_mg_dense_rcpi(game, stage_fn, tol=1e-11)
        max_diff = float((res_fn["v"] - res_dense["v"]).abs().max().item())
        mg_parity.append(
            {
                "S": S,
                "r": r,
                "max_v_diff_vs_dense_rcpi": max_diff,
                "fn_iters": res_fn["outer_iters"],
                "fn_hk_fb": res_fn["hk_fallbacks"],
                "fn_bellman_res": res_fn["full_S_bellman_res"],
            }
        )
        print(f"  MG Parity |S|={S}: max_diff={max_diff:.2e} iters={res_fn['outer_iters']}", flush=True)

    # P0-4 Scale-invariance stress test: (1e4 * Phi, 1e-4 * Psi)
    g_base = make_slow_mixing_factored_mg(S=256, A=8, B=8, r=32, gamma=0.999, device=device, seed=399)
    g_scaled = rescale_factored_mg(g_base, alpha=1e4)
    r_base = solve_mg_factored_nash_gpu(g_base, stage_fn, tol=1e-9, stage_tol=1e-12)
    r_scaled = solve_mg_factored_nash_gpu(g_scaled, stage_fn, tol=1e-9, stage_tol=1e-12)
    scale_inv_check = {
        "alpha": 1e4,
        "base_bellman_res": r_base["full_S_bellman_res"],
        "rescaled_bellman_res": r_scaled["full_S_bellman_res"],
        "max_v_diff_base_vs_rescaled": float((r_base["v"] - r_scaled["v"]).abs().max().item()),
        "base_iters": r_base["outer_iters"],
        "rescaled_iters": r_scaled["outer_iters"],
        "passed": bool(r_scaled["full_S_bellman_res"] <= 1e-8 and float((r_base["v"] - r_scaled["v"]).abs().max().item()) <= 1e-8),
    }
    print(
        f"  P0-4 Scale-Invariance (1e4 Phi, 1e-4 Psi): res={scale_inv_check['rescaled_bellman_res']:.2e} "
        f"diff={scale_inv_check['max_v_diff_base_vs_rescaled']:.2e} passed={scale_inv_check['passed']}",
        flush=True,
    )

    # RMDP parity (TV, KL, L2) + P0-4 KL sparse-support & large-radius lambda->0+ boundary
    rmdp_parity = []
    for bt, rad, sp in [("tv", 0.15, False), ("kl", 0.15, False), ("l2", 0.10, False), ("kl", 25.0, True)]:
        rmdp = make_slow_mixing_rmdp(S=256, A=8, r=32, gamma=0.99, ball_type=bt, radius=rad, device=device, seed=401, sparse_qbar=sp)
        res_fn = solve_rmdp_factored_nash_gpu(rmdp, tol=1e-10)
        res_dense = solve_rmdp_dense_oracle(rmdp, tol=1e-11)
        max_diff = float((res_fn["v"] - res_dense["v"]).abs().max().item())
        rmdp_parity.append(
            {
                "ball_type": bt,
                "radius": rad,
                "sparse_qbar": sp,
                "S": 256,
                "r": 32,
                "max_v_diff_vs_dense_oracle": max_diff,
                "fn_iters": res_fn["outer_iters"],
                "fn_bellman_res": res_fn["full_S_bellman_res"],
            }
        )
        print(f"  RMDP Parity ({bt}, rad={rad}, sparse={sp}): max_diff={max_diff:.2e} iters={res_fn['outer_iters']}", flush=True)

    # Filar-Tolwinski cycling stress: 16 adversarial instances
    ft_cases = []
    naive_cycled_cnt = 0
    fn_solved_cnt = 0
    for s_id in range(16):
        game = make_filar_tolwinski_cycling_mg(device=device, gamma=0.99, seed=s_id)
        r_naive = solve_mg_naive_simultaneous_pi(game, stage_fn, tol=1e-9, max_iter=60)
        r_fn = solve_mg_factored_nash_gpu(game, stage_fn, tol=1e-10, stage_tol=1e-12, max_iter=80)
        if not r_naive["converged"]:
            naive_cycled_cnt += 1
        if r_fn["converged"] and r_fn["full_S_bellman_res"] <= 1e-9:
            fn_solved_cnt += 1
        ft_cases.append(
            {
                "name": game.name,
                "naive_converged": bool(r_naive["converged"]),
                "naive_iters": int(r_naive["outer_iters"]),
                "fn_converged": bool(r_fn["converged"]),
                "fn_iters": int(r_fn["outer_iters"]),
                "fn_hk_fallbacks": int(r_fn["hk_fallbacks"]),
                "fn_bellman_res": float(r_fn["full_S_bellman_res"]),
            }
        )
    print(
        f"  Filar-Tolwinski Stress (16): naive_failed/cycled={naive_cycled_cnt}/16, "
        f"FactoredNash-GPU solved={fn_solved_cnt}/16",
        flush=True,
    )
    return {
        "mg_dense_rcpi_parity": mg_parity,
        "scale_invariance_p04": scale_inv_check,
        "rmdp_dense_oracle_parity": rmdp_parity,
        "filar_tolwinski_stress": {
            "total": len(ft_cases),
            "naive_failed_or_cycled": naive_cycled_cnt,
            "factored_nash_solved": fn_solved_cnt,
            "cases": ft_cases,
        },
    }


def run_section4_mg_steelmen(device: torch.device, build_dir: str, smem_max_b: int = 32, cpu_workers: int = 32) -> dict[str, Any]:
    print(f"[Part0-4 | P0-2/P0-3/P0-5] Zero-Sum MG Phase Boundary (Regime A vs B) & CP Bilinear VRAM Proof", flush=True)
    stage_fn = lambda M, tol=1e-11: charnes_ipm_hybrid_gpu(M, tol=tol, smem_max_b=smem_max_b, build_dir=build_dir)

    # (tag, kind, S, A, B, r, gamma, cp_rank, deg_frac, run_cpu32)
    scenarios = [
        # Regime A: Ordinary slow-mixing (honest check where Plain-HK takes ~7-10 steps!)
        ("regimeA_ordinary_S4096_A16_r64_g0999", "slowA", 4096, 16, 16, 64, 0.999, 0, 0.0, True),
        ("regimeA_deg40_S4096_A16_r64_g0999", "slowA", 4096, 16, 16, 64, 0.999, 0, 0.40, False),
        # Regime B: Strongly mixed-strategy coupled slow-mixing (P0-2 phase boundary vs Plain-Factored-HK!)
        ("regimeB_coupled_S4096_A16_r64_g099", "coupledB", 4096, 16, 16, 64, 0.99, 0, 0.0, False),
        ("regimeB_coupled_S4096_A16_r64_g0999", "coupledB", 4096, 16, 16, 64, 0.999, 0, 0.0, True),
        # P0-3 Honest Dense Phi large scales (16 GiB dense Phi at |S|=16384, A=B=32, r=128 & |S|=65536, A=B=16, r=128)
        ("regimeB_dense_S16384_A32_r128_g0999", "coupledB", 16384, 32, 32, 128, 0.999, 0, 0.0, False),
        ("regimeB_dense_S65536_A16_r128_g0999", "coupledB", 65536, 16, 16, 128, 0.999, 0, 0.0, False),
        # P0-3 CP Bilinear rank p=4 breaking 256 GiB dense wall at |S|=65536, A=B=64, r=128 (16 GiB CP vs 256 GiB dense!)
        ("regimeB_cp4_S65536_A64_r128_g0999", "coupledB", 65536, 64, 64, 128, 0.999, 4, 0.0, False),
        # Honest Where-It-Fails crossover: rapid-mixing dense Garnet
        ("rapid_crossover_S4096_A16_r64_g099", "rapid", 4096, 16, 16, 64, 0.99, 0, 0.0, False),
    ]

    out = {}
    for tag, kind, S, A, B, r, gamma, cp_rank, deg_frac, do_cpu32 in scenarios:
        print(f"  --- Scenario: {tag} (kind={kind}, S={S}, A=B={A}, r={r}, g={gamma}, cp={cp_rank}) ---", flush=True)
        if kind == "rapid":
            game = make_rapid_mixing_garnet_mg(S=S, A=A, B=B, r=r, gamma=gamma, device=device, seed=501)
        elif kind == "coupledB":
            game = make_strongly_coupled_mixed_mg(S=S, A=A, B=B, r=r, gamma=gamma, device=device, seed=502, cp_rank=cp_rank, name=tag)
        else:
            game = make_slow_mixing_factored_mg(S=S, A=A, B=B, r=r, gamma=gamma, device=device, seed=501, cp_rank=cp_rank, degenerate_frac=deg_frac, name=tag)

        theoretical_dense_phi_gib = float(S * A * B * r * 8) / (1024.0 ** 3)
        if game.is_cp_bilinear:
            assert game.Phi_U is not None and game.Phi_W is not None
            actual_phi_gib = float((game.Phi_U.numel() + game.Phi_W.numel()) * 8) / (1024.0 ** 3)
            anova_nonadd = compute_cp_anova_nonadditivity(game, n_states=32)
        else:
            actual_phi_gib = theoretical_dense_phi_gib
            anova_nonadd = None

        _ = stage_fn(game.synthesize_payoffs(torch.zeros(r, dtype=torch.float64, device=device))[:64], tol=1e-10)
        torch.cuda.synchronize(device)

        arms: dict[str, Any] = {}
        r_fn = solve_mg_factored_nash_gpu(game, stage_fn, tol=1e-8, stage_tol=1e-11, max_iter=80)
        arms["FactoredNash-GPU"] = strip_tensors(r_fn)

        r_hk = solve_mg_plain_hk(game, stage_fn, tol=1e-8, stage_tol=1e-11, max_iter=100, time_cap_s=50.0)
        arms["Plain-Factored-HK"] = strip_tensors(r_hk)

        cap_s = 30.0 if S <= 16384 else 40.0
        r_aa10 = solve_mg_anderson(game, stage_fn, m=10, tol=1e-8, stage_tol=1e-11, max_iter=300, time_cap_s=cap_s, cert_stage_solver=stage_fn)
        arms["AA-10"] = strip_tensors(r_aa10)

        r_aa25 = solve_mg_anderson(game, stage_fn, m=25, tol=1e-8, stage_tol=1e-11, max_iter=300, time_cap_s=cap_s, cert_stage_solver=stage_fn)
        arms["AA-25"] = strip_tensors(r_aa25)

        if S <= 16384 and A <= 16:
            r_vi = solve_mg_vi(game, stage_fn, tol=1e-8, stage_tol=1e-11, max_iter=250, time_cap_s=20.0)
            arms["VI"] = strip_tensors(r_vi)

            r_aa_omwu = solve_mg_anderson(
                game, omwu_batch_torch, m=10, tol=1e-8, max_iter=100, time_cap_s=20.0,
                solver_name="AA-10-OMWU", stage_kwargs={"tol": 1e-6, "max_iter": 200, "check_every": 50},
                cert_stage_solver=stage_fn,
            )
            arms["AA-10-OMWU"] = strip_tensors(r_aa_omwu)

        r_eg = solve_mg_extragradient(game, tol=1e-8, max_iter=800 if S <= 16384 else 400, time_cap_s=25.0, cert_stage_solver=stage_fn)
        arms["GPU-Extragradient-PDHG"] = strip_tensors(r_eg)

        if do_cpu32:
            r_cpu32 = solve_mg_factored_nash_cpu32(game, tol=1e-8, stage_tol=1e-11, max_iter=80, n_workers=cpu_workers)
            arms[f"FactoredNash-CPU{cpu_workers}"] = strip_tensors(r_cpu32)

        fn_t = max(arms["FactoredNash-GPU"]["time_s"], 1e-9)
        same_gpu_speedups = {
            k: arms[k]["time_s"] / fn_t
            for k in arms
            if k != "FactoredNash-GPU" and not k.startswith("FactoredNash-CPU")
        }
        cross_hw_speedup = (
            arms[f"FactoredNash-CPU{cpu_workers}"]["time_s"] / fn_t
            if f"FactoredNash-CPU{cpu_workers}" in arms
            else None
        )
        t_dict = arms["FactoredNash-GPU"]["timings"]
        t_sum = max(sum(t_dict.values()), 1e-9)
        timing_pct = {k: round(100.0 * v / t_sum, 2) for k, v in t_dict.items()}

        out[tag] = {
            "kind": kind,
            "S": S, "A": A, "B": B, "r": r, "gamma": gamma,
            "cp_rank": cp_rank,
            "cp_anova_nonadditivity_l1": anova_nonadd,
            "degenerate_frac": deg_frac,
            "theoretical_dense_phi_gib": theoretical_dense_phi_gib,
            "actual_phi_gib": actual_phi_gib,
            "arms": arms,
            "fn_timing_pct": timing_pct,
            "same_gpu_algo_speedup_over": same_gpu_speedups,
            "cross_hw_a100_vs_cpu32_same_algo_speedup": cross_hw_speedup,
        }
        for k, v_arm in arms.items():
            print(
                f"    {k:22s}: conv={str(v_arm['converged']):5s} t={v_arm['time_s']:7.3f}s "
                f"it={v_arm['outer_iters']:4d} res={v_arm['full_S_bellman_res']:.2e} "
                f"vram={v_arm['peak_vram_gib']:.2f}GiB",
                flush=True,
            )
        print(
            f"    -> FN pct={timing_pct} hk_fb={arms['FactoredNash-GPU']['hk_fallbacks']} "
            f"same_gpu={ {k: round(v, 2) for k, v in same_gpu_speedups.items()} } "
            f"cross_hw_cpu32={round(cross_hw_speedup, 2) if cross_hw_speedup else None}",
            flush=True,
        )
        del game
        torch.cuda.empty_cache()

    return out


def run_section5_rmdp_steelmen(device: torch.device) -> dict[str, Any]:
    print("[Part0-5 | P0-2/P0-4] Coupled Non-Rectangular r-Rectangular Robust MDPs (KL / TV-L1 / L2)", flush=True)
    scenarios = [
        ("rmdp_kl_S4096_r64_g0999", 4096, 16, 64, 0.999, "kl", 0.15),
        ("rmdp_tv_S4096_r64_g0999", 4096, 16, 64, 0.999, "tv", 0.15),
        ("rmdp_l2_S4096_r64_g0999", 4096, 16, 64, 0.999, "l2", 0.08),
        ("rmdp_kl_S16384_r128_g0999", 16384, 16, 128, 0.999, "kl", 0.15),
        ("rmdp_tv_S16384_r128_g0999", 16384, 16, 128, 0.999, "tv", 0.15),
        ("rmdp_tv_S65536_r128_g0999", 65536, 16, 128, 0.999, "tv", 0.15),
        ("rmdp_kl_S65536_r128_g0999", 65536, 16, 128, 0.999, "kl", 0.15),
    ]

    out = {}
    for tag, S, A, r, gamma, bt, rad in scenarios:
        print(f"  --- RMDP Scenario: {tag} (S={S}, A={A}, r={r}, gamma={gamma}, ball={bt}) ---", flush=True)
        rmdp = make_slow_mixing_rmdp(S=S, A=A, r=r, gamma=gamma, ball_type=bt, radius=rad, device=device, seed=601)

        arms: dict[str, Any] = {}
        r_fn = solve_rmdp_factored_nash_gpu(rmdp, tol=1e-8, max_iter=80)
        arms["FactoredNash-GPU"] = strip_tensors(r_fn)

        r_hk = solve_rmdp_plain_hk(rmdp, tol=1e-8, max_iter=80)
        arms["Factored-RPI"] = strip_tensors(r_hk)

        r_aa10 = solve_rmdp_anderson(rmdp, m=10, tol=1e-8, max_iter=350, time_cap_s=30.0)
        arms["AA-10"] = strip_tensors(r_aa10)

        r_aa25 = solve_rmdp_anderson(rmdp, m=25, tol=1e-8, max_iter=350, time_cap_s=30.0)
        arms["AA-25"] = strip_tensors(r_aa25)

        r_pdhg = solve_rmdp_pdhg(rmdp, tol=1e-8, max_iter=500, time_cap_s=25.0)
        arms["GPU-PDHG"] = strip_tensors(r_pdhg)

        if S <= 16384:
            r_vi = solve_rmdp_vi(rmdp, tol=1e-8, max_iter=350, time_cap_s=20.0)
            arms["VI"] = strip_tensors(r_vi)

        fn_t = max(arms["FactoredNash-GPU"]["time_s"], 1e-9)
        speedups = {k: arms[k]["time_s"] / fn_t for k in arms if k != "FactoredNash-GPU"}
        t_dict = arms["FactoredNash-GPU"]["timings"]
        t_sum = max(sum(t_dict.values()), 1e-9)
        timing_pct = {k: round(100.0 * v / t_sum, 2) for k, v in t_dict.items()}

        out[tag] = {
            "S": S, "A": A, "r": r, "gamma": gamma, "ball_type": bt, "radius": rad,
            "arms": arms,
            "fn_timing_pct": timing_pct,
            "same_gpu_algo_speedup_over": speedups,
        }
        for k, v_arm in arms.items():
            print(
                f"    {k:18s}: conv={str(v_arm['converged']):5s} t={v_arm['time_s']:7.3f}s "
                f"it={v_arm['outer_iters']:4d} res={v_arm['full_S_bellman_res']:.2e} "
                f"vram={v_arm['peak_vram_gib']:.2f}GiB",
                flush=True,
            )
        print(
            f"    -> FN pct={timing_pct} speedups={ {k: round(v, 2) for k, v in speedups.items()} }",
            flush=True,
        )
        del rmdp
        torch.cuda.empty_cache()

    return out


def run_part0_all(out_path: Path, build_dir: str, cpu_workers: int = 32) -> dict[str, Any]:
    enforce_native_fp64()
    assert torch.cuda.is_available(), "CUDA GPU is mandatory for Part 0!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    is_native_fp64 = "A100" in gpu_name or "H100" in gpu_name or "H200" in gpu_name or "V100" in gpu_name
    print(f"=== AR102-09 FactoredNash-GPU Part 0 (P0-1..P0-5 Patched) | GPU: {gpu_name} | PyTorch {torch.__version__} ===", flush=True)

    t_jit = time.perf_counter()
    get_cuda_charnes_module(build_dir=build_dir)
    jit_s = time.perf_counter() - t_jit
    print(f"CUDA SMEM extension v2 compiled/loaded in {jit_s:.2f}s", flush=True)

    t_all = time.perf_counter()
    sec1 = run_section1_stage_exactness(device, build_dir=build_dir)
    sec2 = run_section2_roofline_benchmark(device, build_dir=build_dir, cpu_workers=cpu_workers)

    b32_row = next((r for r in sec2["configs"] if r["N"] == 16384 and r["B"] == 32), None)
    b64_row = next((r for r in sec2["configs"] if r["N"] == 16384 and r["B"] == 64), None)
    smem_max_b = 32
    if b64_row and b64_row["smem_vs_cublas_speedup"] > 1.0:
        smem_max_b = 64
    elif b32_row and b32_row["smem_vs_cublas_speedup"] < 1.0:
        smem_max_b = 16

    sec3 = run_section3_parity_anticycling_and_p04(device, build_dir=build_dir)
    sec4 = run_section4_mg_steelmen(device, build_dir=build_dir, smem_max_b=smem_max_b, cpu_workers=cpu_workers)
    sec5 = run_section5_rmdp_steelmen(device)

    total_wall_s = time.perf_counter() - t_all
    gpuh = total_wall_s / 3600.0

    gate1_exact_ok = (
        sec1["degenerate"]["total_cholesky_failures"] == 0
        and sec1["degenerate"]["max_highs_v_diff_all"] <= 1e-9
        and all(v["smem_med_gap"] <= 1e-10 and v["smem_max_gap"] <= 1e-8 for v in sec1["suites"].values())
        and sec1["degenerate"]["max_smem_gap"] <= 1e-8
        and all(x["max_v_diff_vs_dense_rcpi"] <= 1e-9 for x in sec3["mg_dense_rcpi_parity"])
        and all(x["max_v_diff_vs_dense_oracle"] <= 1e-9 for x in sec3["rmdp_dense_oracle_parity"])
        and sec3["scale_invariance_p04"]["passed"]
    )
    gate2_anticycling_ok = (
        sec3["filar_tolwinski_stress"]["factored_nash_solved"] == sec3["filar_tolwinski_stress"]["total"]
    )
    smem_b16_rows = [r for r in sec2["configs"] if r["B"] in (8, 16)]
    gate4_smem_2x_ok = any(r["smem_vs_cublas_speedup"] >= 2.0 for r in smem_b16_rows)

    # P0-2 phase boundary summary vs Plain-Factored-HK
    hk_ratio_regimeA = sec4["regimeA_ordinary_S4096_A16_r64_g0999"]["same_gpu_algo_speedup_over"]["Plain-Factored-HK"]
    hk_ratio_regimeB_4k = sec4["regimeB_coupled_S4096_A16_r64_g0999"]["same_gpu_algo_speedup_over"]["Plain-Factored-HK"]
    hk_ratio_regimeB_65k = sec4["regimeB_dense_S65536_A16_r128_g0999"]["same_gpu_algo_speedup_over"]["Plain-Factored-HK"]

    payload = {
        "meta": {
            "topic_id": "AR102-09",
            "stage": "part0_a100_fp64_p0_patched",
            "review_86_patches_applied": ["P0-1", "P0-2", "P0-3", "P0-4", "P0-5"],
            "gpu_name": gpu_name,
            "hardware_wallclock_valid": is_native_fp64,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cpu_count": os.cpu_count(),
            "cpu_workers_used": cpu_workers,
            "platform": platform.platform(),
            "allow_tf32": False,
            "dtype": "torch.float64",
            "jit_compile_s": jit_s,
            "total_wall_s": total_wall_s,
            "gpuh_used": gpuh,
            "empirical_smem_max_b": smem_max_b,
        },
        "gates": {
            "gate1_exactness_p01_p04_zero_chol_fail": gate1_exact_ok,
            "gate2_filar_tolwinski_zero_cycling": gate2_anticycling_ok,
            "gate4_smem_2x_over_cublas_at_b8_b16": gate4_smem_2x_ok,
            "p02_hk_speedup_regimeA_ordinary_4k": hk_ratio_regimeA,
            "p02_hk_speedup_regimeB_coupled_4k": hk_ratio_regimeB_4k,
            "p02_hk_speedup_regimeB_coupled_65k": hk_ratio_regimeB_65k,
        },
        "section1_stage_exactness": sec1,
        "section2_roofline_and_cpu32": sec2,
        "section3_parity_anticycling_p04": sec3,
        "section4_mg_steelmen": sec4,
        "section5_rmdp_steelmen": sec5,
    }

    atomic_write_json(out_path, payload)
    print(f"=== Part 0 (P0-1..P0-5 Patched) COMPLETE in {total_wall_s:.1f}s ({gpuh:.4f} GPUh) -> {out_path} ===", flush=True)
    print(f"Gates: {json.dumps(payload['gates'])}", flush=True)
    return payload
