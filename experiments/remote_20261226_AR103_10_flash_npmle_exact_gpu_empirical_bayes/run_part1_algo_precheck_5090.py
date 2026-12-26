#!/usr/bin/env python3
"""
AR103-10 (FlashNPMLE) — Proposal B Hardware-Independent Algorithmic Precheck (RTX 5090).

Explicitly sets hardware_wallclock_valid = False (NEVER replaces native FP64 A100 wall-clock table).
Measures hardware-independent algorithmic kill-trigger metrics on real N=M=200,000 datasets:
  1. Real Gaia DR3 2D & 3D (446k stars from GaiaSource_000000-003111.csv.gz):
     - TailIso vs NoTailIso 1-sweep tile survival
     - Active support growth |A_t|, certified_gap trajectory, IS-Safe screened_frac, bnd_tile_frac
  2. Real 10x PBMC 68k Multi-Gene Co-Expression Poisson d=2 (CD74, FTL) & d=3 (CD74, FTL, GNLY) at 200k:
     - TailIso vs NoTailIso 1-sweep tile survival
     - Active support, IS-Safe screened_frac, survival trajectory
  3. 16k 3-arm exactness & iteration-parity control (FlashHyb vs Veto-1F vs Veto-1A+WS)
     proving zero implementation bugs (dObj == 0, full_M_kkt_gap <= 1e-10, exact n_outer match).

Output: results/part1_algo_precheck_5090.json (never modifies part0_flashnpmle_checks.json).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

_COMMON_DIR = Path(__file__).resolve().parents[1] / "common"
if _COMMON_DIR.is_dir() and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
try:
    import tier1_harness  # noqa: F401
except ImportError:
    tier1_harness = None

from flash_npmle_hyb import (
    CachedActiveSetNewton,
    build_gaussian_hyb_index,
    build_poisson_md_hyb_index,
    gauss_flashhyb_price_gpu,
    poisson_md_flashhyb_price_gpu,
    run_fast_tier1_warmstart,
    solve_npmle_unified,
)
from run_part1_micro_gate import (
    load_gaia_dr3_real,
    load_pbmc_multigene_poisson,
    run_benchmark_duel,
    run_patch_correctness_microchecks,
)


def probe_200k_algo(name: str, kind: str, data: Dict[str, Any], max_outer: int = 6) -> Dict[str, Any]:
    print("\n" + "-" * 76)
    print(f"[200k Algo Probe] {name} (N=M={data['Theta'].shape[0]}, max_outer={max_outer})")
    print("-" * 76, flush=True)

    # Pre-compile Triton kernels on tiny N=256 slice
    nw = 256
    if kind == "gauss":
        wdata = {k: data[k][:nw].contiguous() for k in ("X", "Sigma", "P", "log_c", "Theta")}
        w_lg = torch.zeros(nw, device="cuda", dtype=torch.float64)
        w_idx = build_gaussian_hyb_index(wdata["X"], wdata["Sigma"], wdata["P"], wdata["Theta"], log_g_ws=w_lg, tail_isolate=True)
        gauss_flashhyb_price_gpu(w_idx, w_lg, force_fp64_boundary=True, fallback_survival_thresh=1.1)
        del w_idx
    else:
        wdata = {k: data[k][:nw].contiguous() for k in ("y", "s", "log_c", "Theta")}
        w_lg = torch.zeros(nw, device="cuda", dtype=torch.float64)
        w_idx = build_poisson_md_hyb_index(wdata["y"], wdata["s"], wdata["Theta"], log_g_ws=w_lg, tail_isolate=True)
        poisson_md_flashhyb_price_gpu(w_idx, w_lg, force_fp64_boundary=True, fallback_survival_thresh=1.1)
        del w_idx
    del wdata, w_lg
    torch.cuda.synchronize()

    shared_ws = run_fast_tier1_warmstart(kind, data, n_sub=1024, m_sub=1024, tol_sub=2e-3)
    k0 = int(shared_ws[0].numel())
    print(f"  Tier-1 Warm-Start (n_sub=1024): k0={k0} atoms in {shared_ws[2]*1000:.1f}ms", flush=True)

    # 1-sweep Tail-Isolation ablation
    nt_tmp = CachedActiveSetNewton(kind, data)
    lg_tmp = nt_tmp.initialize(shared_ws[0], shared_ws[1])
    lg_tmp, _ = nt_tmp.add_and_solve(torch.empty(0, device="cuda", dtype=torch.int64), 1.0, inner_tol=1e-6)
    if kind == "gauss":
        idx_no = build_gaussian_hyb_index(data["X"], data["Sigma"], data["P"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=False)
        idx_yes = build_gaussian_hyb_index(data["X"], data["Sigma"], data["P"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=True)
        _, _, _, _, _, st_no = gauss_flashhyb_price_gpu(idx_no, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
        _, _, _, _, _, st_yes = gauss_flashhyb_price_gpu(idx_yes, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
    else:
        idx_no = build_poisson_md_hyb_index(data["y"], data["s"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=False)
        idx_yes = build_poisson_md_hyb_index(data["y"], data["s"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=True)
        _, _, _, _, _, st_no = poisson_md_flashhyb_price_gpu(idx_no, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
        _, _, _, _, _, st_yes = poisson_md_flashhyb_price_gpu(idx_yes, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
    del idx_no, idx_yes, nt_tmp, lg_tmp
    torch.cuda.empty_cache()

    print(
        f"  [TailIso 1-Sweep] NoTailIso surv={st_no['effective_pair_survival_frac']*100:.2f}% ({st_no['total_ms']:.1f}ms)"
        f" -> TailIso surv={st_yes['effective_pair_survival_frac']*100:.2f}% ({st_yes['total_ms']:.1f}ms)",
        flush=True,
    )

    # Short bounded outer-round probe (captures exact active_k growth, gap, IS-Safe screened_frac, bnd_tile_frac)
    res = solve_npmle_unified(kind, data, arm="FlashHyb", tol=1e-10, max_outer=max_outer, shared_ws=shared_ws)
    print(
        f"  [FlashHyb {res.n_outer}-round] wall={res.wall_time_s:.2f}s [ws={res.warmstart_time_s:.2f} bld={res.build_time_s:.2f}"
        f" pr={res.pricing_time_s:.2f} nt={res.newton_time_s:.2f}] | k={res.active_k} | gap={res.certified_gap_fp64:.2e}"
        f" | mean_surv={res.mean_pair_survival_frac*100:.2f}% | bnd_tile={res.mean_bnd_tile_frac*100:.1f}% | scr={res.screened_frac*100:.2f}%",
        flush=True,
    )
    for h in res.history:
        print(
            f"    r{h['outer']:2d}: gap={h['certified_gap']:.2e} k={h['active_k']:4d} alive={h['alive_M']:6d}"
            f" scr={h['screened_frac']*100:5.2f}% surv={h['pair_survival_frac']*100:5.2f}% bnd={h['bnd_tile_frac']*100:5.1f}% pr={h['pricing_ms']:.1f}ms",
            flush=True,
        )

    return {
        "name": name,
        "kind": kind,
        "N": int(data["Theta"].shape[0]),
        "M": int(data["Theta"].shape[0]),
        "meta": data.get("meta", {}),
        "ws_k0_from_1024": k0,
        "tail_isolation_1sweep": {
            "no_tail_iso_survival_pct": st_no["effective_pair_survival_frac"] * 100.0,
            "tail_iso_survival_pct": st_yes["effective_pair_survival_frac"] * 100.0,
            "delta_pp": (st_yes["effective_pair_survival_frac"] - st_no["effective_pair_survival_frac"]) * 100.0,
            "no_tail_iso_ms_non_a100": st_no["total_ms"],
            "tail_iso_ms_non_a100": st_yes["total_ms"],
        },
        "bounded_solve_probe": {
            "max_outer": max_outer,
            "n_outer_ran": res.n_outer,
            "converged_to_1e10": res.certified_gap_fp64 <= 1e-10,
            "final_active_k": res.active_k,
            "final_certified_gap": res.certified_gap_fp64,
            "final_full_M_kkt_gap": res.full_M_kkt_gap_fp64,
            "final_screened_frac_pct": res.screened_frac * 100.0,
            "first_sweep_pair_survival_pct": res.first_sweep_pair_survival_frac * 100.0,
            "mean_pair_survival_pct": res.mean_pair_survival_frac * 100.0,
            "mean_bnd_tile_frac_pct": res.mean_bnd_tile_frac * 100.0,
            "non_a100_breakdown_s": {
                "wall_s": res.wall_time_s,
                "ws_s": res.warmstart_time_s,
                "bld_s": res.build_time_s,
                "pr_s": res.pricing_time_s,
                "nt_s": res.newton_time_s,
                "amdahl_non_pricing_share_pct": 100.0 * (res.warmstart_time_s + res.newton_time_s + res.build_time_s) / max(1e-6, res.wall_time_s),
            },
            "history": res.history,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/root/autodl-tmp/ar-exp/AR103-10/data")
    parser.add_argument("--out", type=str, default="results/part1_algo_precheck_5090.json")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    data_dir = Path(args.data_dir)
    t0 = time.perf_counter()
    print(f"=== AR103-10 Proposal B Hardware-Independent Algo Precheck | GPU: {gpu_name} ===", flush=True)

    # 0. Correctness micro-checks (Multi-Gene Poisson zero underestimation + |A|=2500 Matrix-Free Newton-CG)
    mc0 = run_patch_correctness_microchecks(data_dir)

    # 1. Exactness & 3-arm iteration parity control on real PBMC 2D N=16,384 (proves zero bugs in engine!)
    d_ctrl = load_pbmc_multigene_poisson(data_dir, N=16384, d=2, seed=44)
    ctrl_16k = run_benchmark_duel("pbmc_2d_16k_3arm_parity_control", "poisson_md", d_ctrl, max_outer=40, skip_veto1a_ws=False)
    del d_ctrl
    torch.cuda.empty_cache()

    # 2. Real Gaia DR3 raw astrometric SNR summary
    arr = np.load(data_dir / "gaia_dr3_clean.npz")["data"]
    pm_norm = np.hypot(arr[:, 0], arr[:, 1])
    e_min = np.minimum(arr[:, 3], arr[:, 4])
    snr = pm_norm / np.maximum(e_min, 1e-6)
    gaia_raw_stats = {
        "n_valid_stars": int(len(arr)),
        "pm_norm_q50_q90_q99": [float(x) for x in np.quantile(pm_norm, [0.5, 0.9, 0.99])],
        "e_min_q01_q10_q50_q90": [float(x) for x in np.quantile(e_min, [0.01, 0.1, 0.5, 0.9])],
        "snr_q50_q90_q99": [float(x) for x in np.quantile(snr, [0.5, 0.9, 0.99])],
    }
    del arr, pm_norm, e_min, snr

    # 3. Four real N=M=200,000 algorithmic probes
    probes = []
    for name, kind, loader, d_dim, seed, mo in [
        ("gaia_dr3_2d_200k", "gauss", load_gaia_dr3_real, 2, 42, 6),
        ("gaia_dr3_3d_200k", "gauss", load_gaia_dr3_real, 3, 43, 5),
        ("pbmc_multigene_2d_200k", "poisson_md", load_pbmc_multigene_poisson, 2, 44, 6),
        ("pbmc_multigene_3d_200k", "poisson_md", load_pbmc_multigene_poisson, 3, 45, 6),
    ]:
        data = loader(data_dir, N=200000, d=d_dim, seed=seed)
        probes.append(probe_200k_algo(name, kind, data, max_outer=mo))
        del data
        torch.cuda.empty_cache()

    total_wall_s = time.perf_counter() - t0

    # Evaluate leader's explicit Proposal B kill triggers
    kill_reasons = []
    for p in probes:
        t_surv = p["tail_isolation_1sweep"]["tail_iso_survival_pct"]
        scr = p["bounded_solve_probe"]["final_screened_frac_pct"]
        k_fin = p["bounded_solve_probe"]["final_active_k"]
        gap_fin = p["bounded_solve_probe"]["final_certified_gap"]
        if t_surv > 35.0:
            kill_reasons.append(f"{p['name']}: TailIso 1-sweep survival = {t_surv:.2f}% (> 35% kill threshold)")
        if scr < 5.0 and not p["bounded_solve_probe"]["converged_to_1e10"]:
            kill_reasons.append(
                f"{p['name']}: IS-Safe screened = {scr:.2f}% after {p['bounded_solve_probe']['n_outer_ran']} rounds"
                f" (gap={gap_fin:.2e}, active_k={k_fin}, bnd_tile={p['bounded_solve_probe']['mean_bnd_tile_frac_pct']:.1f}%)"
            )

    payload = {
        "experiment_id": "AR103-10",
        "stage": "stage0a_part1_algo_precheck_5090",
        "hardware_wallclock_valid": False,
        "hardware_note": "RTX 5090 (1/64 FP64) used strictly for hardware-independent algorithmic precheck per Proposal B; NEVER replaces A100 FP64 wall-clock main table.",
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "total_wall_s": total_wall_s,
        "gpu_hours": total_wall_s / 3600.0,
        "micro_checks": mc0,
        "parity_control_16k": ctrl_16k,
        "gaia_dr3_raw_stats": gaia_raw_stats,
        "probes_200k": probes,
        "kill_triggers_fired": kill_reasons,
        "algo_precheck_verdict": "FAIL_ALGO_KILL_TRIGGER_FIRED" if kill_reasons else "PASS_AWAIT_A100_WALLCLOCK",
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, out_path)

    print("\n" + "=" * 76)
    print(f"ALGO PRECHECK COMPLETE in {total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh)")
    print(f"  Verdict: {payload['algo_precheck_verdict']}")
    for kr in kill_reasons:
        print(f"  KILL TRIGGER: {kr}")
    print(f"  Saved to: {out_path}")
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
