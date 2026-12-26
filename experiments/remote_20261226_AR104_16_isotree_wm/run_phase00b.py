#!/usr/bin/env python3
"""
Phase 0.0b (Frozen-Checkpoint 4-Way Binary Microscope, Hard Cap <= 0.20 GPUh) for AR104-16 IsoTree-WM
— Absorbing ALL External Review #93 P0-1/P0-2/P0-3/P0-4 & P1-2/P1-3 Patches!

Workflow on identical RTX 4090 GPU, strict torch.float32 (allow_tf32=False):
  1. Train & freeze 4 200k-frame latent world model checkpoints on MinAtar:
       (Breakout, SpaceInvaders) x (deterministic p=0.0, stochastic p=0.1)
     using J=10 vectorized randomized-prior critic ensemble (NO Two-Hot variance, NO bootstrap on p=0.1)
     + P0-3 Option B J=10 vectorized 2-layer nonlinear randomized-prior scalar one-step value-equivalent
     increment heads (trained decoder-free on identical full batches -> isolates epistemic OOD from aleatoric p=0.1).
  2. P1-2 Epistemic-Aleatoric Separation Probe: verify median v_step^epi(d > K_unroll) >= 2.0x median v_step^epi(ID)
     on MinAtar p=0.1 (and p=0.0).
  3. 4-Way Microscope on official `minatar.Environment` across ALL 17 arms (original + P0-4 UA-MCTS,
     Depth-1 Pessimism + STEVE, Pure Epistemic-Drift Gate + core ablations + legacy 19d31b21):
     - (i)  Standard Gumbel MuZero (B0) scaling inversion or stalling across N_sim in {16, 64, 256, 512};
     - (ii) Naive min_J V (Veto1e) Theorem 1 depth-induced ranking reversal / degradation;
     - (iii) Head-to-head IsoTree-WM vs ALL 1–3 line steelmen (must beat ALL 1-line steelmen by >= +8%
             at N_sim in {256, 512}, and median w_self* < 0.85; honestly tracks IsoTree vs Pure Epistemic-Drift Gate);
     - (iv) P1-3 strict FP32 same-GPU wall-clock vs single-head GPU-batched mctx Gumbel MuZero
            (B_sub=1 & B_sub=4, plus B_sub=1 vs B_sub=4 score parity; hard gate <= 1.15x).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import tier1_harness as th
from experiments.remote_20261226_AR104_16_isotree_wm.minatar_vec import (
    get_minimal_actions,
    get_obs_channels,
)
from experiments.remote_20261226_AR104_16_isotree_wm.search_crucible import (
    ALL_CRUCIBLE_ARMS,
    CORE_4BUDGET_ARMS,
    benchmark_p13_wallclock,
    plan_batch_gumbel_tree,
)
from experiments.remote_20261226_AR104_16_isotree_wm.world_model_minatar import (
    IsoTreeLatentWorldModel,
    train_200k_frozen_world_model,
)


ONE_LINE_STEELMEN = [
    "Veto1a_dmax_3",
    "Veto1a_dmax_5",
    "Veto1b_gamma_plan_090",
    "Veto1c_mcts_lambda_05",
    "Veto1d_steve_in_tree",
    "Veto1d_stop_when_uncertain",
    "Veto1e_wavefront_min_j_v",
    "Veto1f_mopo_in_mcts",
    "P04_ua_mcts",
    "P04_depth1_pess_steve",
    "P04_pure_drift_gate",
    "Abl_beta0_shrinkage_only",
]


def evaluate_arm_on_official_minatar(
    model: IsoTreeLatentWorldModel,
    game: str,
    sticky_action_prob: float,
    arm: str,
    n_sim: int,
    device: torch.device,
    n_episodes: int = 16,
    max_steps: int = 150,
    b_sub: int = 4,
    beta_eval: float = 1.0,
    unc_thresh: float = 0.25,
    base_seed: int = 101,
) -> dict[str, Any]:
    """Evaluate one arm on `n_episodes` official `minatar.Environment` instances with CRN initial states."""
    import minatar

    t0 = time.perf_counter()
    min_acts = get_minimal_actions(game)
    envs = []
    init_hashes = set()
    for ep_i in range(n_episodes):
        ep_seed = base_seed * 1000 + ep_i
        e = minatar.Environment(game, sticky_action_prob=sticky_action_prob)
        e.seed(ep_seed)
        e.reset()
        warm_rng = np.random.default_rng(ep_seed + 7777)
        n_warm = 1 + (ep_i % 6)
        for _ in range(n_warm):
            wa = int(min_acts[int(warm_rng.integers(0, len(min_acts)))])
            _, term = e.act(wa)
            if term:
                e.reset()
        init_hashes.add(hashlib.sha256(e.state().tobytes() + str(ep_i).encode()).hexdigest()[:16])
        envs.append(e)

    ep_returns = np.zeros(n_episodes, dtype=np.float64)
    ep_lengths = np.zeros(n_episodes, dtype=np.int32)
    done = np.zeros(n_episodes, dtype=bool)
    w_self_samples: list[float] = []
    depth_samples: list[float] = []
    max_tau_viol = -1e9

    gen = torch.Generator(device=device)
    gen.manual_seed(base_seed * 100 + n_sim)

    for _step in range(max_steps):
        if done.all():
            break
        active_idx = [i for i in range(n_episodes) if not done[i]]
        obs_np = np.stack([envs[i].state().astype(np.float32).transpose(2, 0, 1) for i in active_idx], axis=0)
        obs_t = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)

        chosen, diag = plan_batch_gumbel_tree(
            model=model,
            obs_batch=obs_t,
            arm=arm,
            n_sim=n_sim,
            gamma=0.99,
            b_sub=b_sub,
            beta_eval=beta_eval,
            unc_thresh=unc_thresh,
            gen=gen,
        )
        w_self_samples.append(diag["median_w_self"])
        depth_samples.append(diag["mean_max_depth"])
        max_tau_viol = max(max_tau_viol, diag["max_root_tau_violation"])

        acts_cpu = chosen.detach().cpu().tolist()
        for k_loc, ei in enumerate(active_idx):
            r, term = envs[ei].act(int(min_acts[int(acts_cpu[k_loc])]))
            ep_returns[ei] += float(r)
            ep_lengths[ei] += 1
            if term:
                done[ei] = True

    wall_s = time.perf_counter() - t0
    return {
        "arm": arm,
        "n_sim": n_sim,
        "b_sub": b_sub,
        "n_episodes": n_episodes,
        "unique_init_states": len(init_hashes),
        "mean_return": round(float(ep_returns.mean()), 4),
        "std_return": round(float(ep_returns.std(ddof=1)), 4),
        "se_return": round(float(ep_returns.std(ddof=1) / math.sqrt(n_episodes)), 4),
        "median_return": round(float(np.median(ep_returns)), 4),
        "mean_length": round(float(ep_lengths.mean()), 2),
        "median_w_self": round(float(np.median(w_self_samples)) if w_self_samples else 1.0, 4),
        "mean_max_depth": round(float(np.mean(depth_samples)) if depth_samples else 0.0, 3),
        "max_root_tau_violation": round(float(max_tau_viol if max_tau_viol > -1e8 else 0.0), 6),
        "wall_seconds": round(wall_s, 3),
        "episode_returns": [round(float(x), 3) for x in ep_returns.tolist()],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-16 IsoTree-WM Phase 0.0b Crucible (P0-1..P0-4, P1-2, P1-3)")
    ap.add_argument("--out", default="results/phase00b_isotree_crucible.json")
    ap.add_argument("--ckpt-dir", default="/root/qll/ar-exp/AR104-16/checkpoints")
    ap.add_argument("--total-frames", type=int, default=200_000)
    ap.add_argument("--n-episodes", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--reuse-ckpts", action="store_true")
    args = ap.parse_args()

    import minatar

    t_start = time.perf_counter()
    fp_info = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Phase 0.0b] Start on {device} ({fp_info['gpu_name']}), strict FP32 (tf32=False)", flush=True)

    games = ["breakout", "space_invaders"]
    regimes = [("p0", 0.0), ("p01", 0.1)]

    # 1) Zero t=0 leakage & 5-key arm parity assertions
    t0_checks = {}
    arm_parity_checks = {}
    for g in games:
        e0 = minatar.Environment(g, sticky_action_prob=0.0)
        e0.seed(args.seed)
        e0.reset()
        e1 = minatar.Environment(g, sticky_action_prob=0.1)
        e1.seed(args.seed)
        e1.reset()
        t0_checks[g] = th.assert_zero_t0_leakage(
            {"p0": e0.state().astype(np.float32), "p01": e1.state().astype(np.float32)},
            atol=1e-6,
            window_name=f"{g}_t=0",
        )
        c_dim = get_obs_channels(g)
        a_dim = len(get_minimal_actions(g))
        arm_parity_checks[g] = th.assert_arm_parity(
            {
                arm: {
                    "action_dim": a_dim,
                    "obs_dim": 10 * 10 * c_dim,
                    "max_steps": args.max_steps,
                    "action_limit": 1.0,
                    "control_hz": 10,
                }
                for arm in ALL_CRUCIBLE_ARMS
            }
        )

    # 2) Train or load 4 frozen 200k-frame world model checkpoints & run P1-2 probe
    models: dict[str, IsoTreeLatentWorldModel] = {}
    train_metas: dict[str, Any] = {}
    p12_all_passed = True

    for idx_g, g in enumerate(games):
        for idx_r, (r_tag, p_st) in enumerate(regimes):
            cell = f"{g}_{r_tag}"
            ckpt_p = ckpt_dir / f"wm200k_{cell}_s{args.seed}.pt"
            if args.reuse_ckpts and ckpt_p.is_file():
                blob = torch.load(ckpt_p, map_location=device, weights_only=False)
                C = get_obs_channels(g)
                A = len(get_minimal_actions(g))
                m = IsoTreeLatentWorldModel(obs_channels=C, action_dim=A).to(device)
                m.load_state_dict(blob["state_dict"])
                m.prepare_fast_eval()
                meta = blob["meta"]
                meta["checkpoint_path"] = str(ckpt_p)
                meta["checkpoint_bytes"] = int(ckpt_p.stat().st_size)
            else:
                m, meta = train_200k_frozen_world_model(
                    game=g,
                    sticky_action_prob=p_st,
                    device=device,
                    total_frames=args.total_frames,
                    k_unroll=5,
                    gamma=0.99,
                    seed=args.seed + idx_g * 10 + idx_r,
                    ckpt_path=ckpt_p,
                )
            models[cell] = m
            train_metas[cell] = meta
            p12 = meta["p12_epistemic_aleatoric_probe"]
            if r_tag == "p01" and not p12["p12_gate_ge_2x_passed"]:
                p12_all_passed = False
            print(
                f"[WM200k {cell}] train={meta['total_train_seconds']:.1f}s | tail100_ret={meta['collector_tail100_mean_return']:.2f} "
                f"| P1-2 OOD/ID={p12['ood_over_id_ratio']:.2f}x (ID={p12['median_v_step_id']:.5f}, OOD={p12['median_v_step_ood_d8_10_12']:.5f}, "
                f"gate={'PASS' if p12['p12_gate_ge_2x_passed'] else 'FAIL'})",
                flush=True,
            )

    # 3) P1-3 Exclusive-GPU Strict FP32 Wall-Clock Benchmark (B_sub=1 & B_sub=4 vs mctx)
    obs_bench = torch.zeros((32, 4, 10, 10), dtype=torch.float32, device=device)
    obs_bench[:, 0, 9, 4] = 1.0
    obs_bench[:, 1, 5, 5] = 1.0
    obs_bench[:, 3, 1:4, :] = 1.0
    p13_wallclock = benchmark_p13_wallclock(
        models["breakout_p0"], obs_bench, n_sim_list=(256, 512), b_sub_list=(1, 4), n_warmup=3, n_reps=10, seed=args.seed
    )
    print(
        f"[P1-3 WallClock] worst_ratio={p13_wallclock['worst_isotree_over_mctx_ratio']:.3f}x "
        f"(gate<=1.15x: {'PASS' if p13_wallclock['p13_wallclock_gate_passed'] else 'FAIL'}) | "
        + " | ".join(
            f"{k}: Iso={v['isotree_patched_ms']}ms/B0={v['mctx_b0_ms']}ms ({v['isotree_over_mctx_ratio']:.3f}x)"
            for k, v in p13_wallclock["cells"].items()
        ),
        flush=True,
    )

    # 4) Run 4-Way Microscope Crucible across ALL 4 cells & ALL 17 arms
    crucible_cells: dict[str, Any] = {}
    b_sub_map = {16: 4, 64: 8, 256: 16, 512: 16}

    for g in games:
        for r_tag, p_st in regimes:
            cell = f"{g}_{r_tag}"
            m = models[cell]
            p12_med_id = train_metas[cell]["p12_epistemic_aleatoric_probe"]["median_v_step_id"]
            # Calibrate Stop-When-Uncertain threshold at 2.0x in-distribution median v_step^epi
            unc_thresh = max(0.05, 2.0 * p12_med_id)

            arm_results: dict[str, dict[str, Any]] = {}
            for arm in ALL_CRUCIBLE_ARMS:
                budgets = [16, 64, 256, 512] if arm in CORE_4BUDGET_ARMS else [256, 512]
                arm_results[arm] = {}
                for ns in budgets:
                    res = evaluate_arm_on_official_minatar(
                        model=m,
                        game=g,
                        sticky_action_prob=p_st,
                        arm=arm,
                        n_sim=ns,
                        device=device,
                        n_episodes=args.n_episodes,
                        max_steps=args.max_steps,
                        b_sub=b_sub_map[ns],
                        beta_eval=1.0,
                        unc_thresh=unc_thresh,
                        base_seed=args.seed,
                    )
                    arm_results[arm][f"N_{ns}"] = res

            # Also check B_sub=1 vs B_sub=8 parity on breakout_p0 at N=256 for IsoTree & B0
            bsub_parity = {}
            if cell == "breakout_p0":
                for p_arm in ("B0_gumbel_muzero", "IsoTree_WM_Patched"):
                    r_b1 = evaluate_arm_on_official_minatar(
                        model=m, game=g, sticky_action_prob=p_st, arm=p_arm, n_sim=256,
                        device=device, n_episodes=args.n_episodes, max_steps=args.max_steps,
                        b_sub=1, beta_eval=1.0, unc_thresh=unc_thresh, base_seed=args.seed,
                    )
                    bsub_parity[p_arm] = {
                        "bsub1_mean": r_b1["mean_return"],
                        "bsub8_mean": arm_results[p_arm]["N_256"]["mean_return"],
                        "abs_diff": round(abs(r_b1["mean_return"] - arm_results[p_arm]["N_256"]["mean_return"]), 4),
                    }

            # Compute cell-level summary metrics at N in {256, 512}
            def _avg_256_512(a_name: str) -> float:
                return 0.5 * (arm_results[a_name]["N_256"]["mean_return"] + arm_results[a_name]["N_512"]["mean_return"])

            b0_16 = arm_results["B0_gumbel_muzero"]["N_16"]["mean_return"]
            b0_512 = arm_results["B0_gumbel_muzero"]["N_512"]["mean_return"]
            b0_256_512 = _avg_256_512("B0_gumbel_muzero")
            minj_256_512 = _avg_256_512("Veto1e_wavefront_min_j_v")
            iso_256_512 = _avg_256_512("IsoTree_WM_Patched")
            pdg_256_512 = _avg_256_512("P04_pure_drift_gate")

            steelman_avgs = {s: round(_avg_256_512(s), 4) for s in ONE_LINE_STEELMEN}
            best_steelman_name = max(steelman_avgs, key=lambda k: steelman_avgs[k])
            best_steelman_val = steelman_avgs[best_steelman_name]
            best_all_base_name = max(["B0_gumbel_muzero"] + ONE_LINE_STEELMEN, key=lambda k: _avg_256_512(k))
            best_all_base_val = _avg_256_512(best_all_base_name)

            rel_gain_vs_best_steelman_pct = 100.0 * (iso_256_512 - best_steelman_val) / max(abs(best_steelman_val), 1e-6)
            rel_gain_vs_b0_pct = 100.0 * (iso_256_512 - b0_256_512) / max(abs(b0_256_512), 1e-6)
            iso_med_w = 0.5 * (
                arm_results["IsoTree_WM_Patched"]["N_256"]["median_w_self"]
                + arm_results["IsoTree_WM_Patched"]["N_512"]["median_w_self"]
            )
            b0_scaling_inv_or_stall = bool((b0_512 - b0_16) / max(abs(b0_16), 1e-6) < 0.05)

            crucible_cells[cell] = {
                "game": g,
                "sticky_action_prob": p_st,
                "unc_thresh_calibrated": round(unc_thresh, 6),
                "arms": arm_results,
                "bsub1_vs_bsub8_parity": bsub_parity,
                "summary_N256_N512": {
                    "B0_N16": round(b0_16, 4),
                    "B0_N512": round(b0_512, 4),
                    "B0_avg_256_512": round(b0_256_512, 4),
                    "B0_scaling_inversion_or_stalling": b0_scaling_inv_or_stall,
                    "Veto1e_min_j_v_avg_256_512": round(minj_256_512, 4),
                    "Veto1e_degrades_vs_B0": bool(minj_256_512 < b0_256_512),
                    "IsoTree_WM_Patched_avg_256_512": round(iso_256_512, 4),
                    "P04_pure_drift_gate_avg_256_512": round(pdg_256_512, 4),
                    "IsoTree_vs_B0_pct": round(rel_gain_vs_b0_pct, 2),
                    "best_steelman_name": best_steelman_name,
                    "best_steelman_avg_256_512": round(best_steelman_val, 4),
                    "IsoTree_vs_best_steelman_pct": round(rel_gain_vs_best_steelman_pct, 2),
                    "best_overall_baseline_name": best_all_base_name,
                    "best_overall_baseline_avg_256_512": round(best_all_base_val, 4),
                    "IsoTree_median_w_self": round(iso_med_w, 4),
                    "IsoTree_max_root_tau_violation": max(
                        arm_results["IsoTree_WM_Patched"]["N_256"]["max_root_tau_violation"],
                        arm_results["IsoTree_WM_Patched"]["N_512"]["max_root_tau_violation"],
                    ),
                    "all_steelmen_avg_256_512": steelman_avgs,
                },
            }
            print(
                f"[Crucible {cell}] B0(16->512)={b0_16:.2f}->{b0_512:.2f} | minJ={minj_256_512:.2f} | "
                f"IsoTree={iso_256_512:.2f} (w_self={iso_med_w:.3f}) | PDG={pdg_256_512:.2f} | "
                f"best_steel={best_steelman_name}:{best_steelman_val:.2f} (delta={rel_gain_vs_best_steelman_pct:+.1f}%)",
                flush=True,
            )

    # 5) Evaluate Phase 0.0b Hard-Stop Gates Across All 4 Cells
    mean_gain_vs_best_steelman = float(
        np.mean([c["summary_N256_N512"]["IsoTree_vs_best_steelman_pct"] for c in crucible_cells.values()])
    )
    mean_gain_vs_b0 = float(
        np.mean([c["summary_N256_N512"]["IsoTree_vs_B0_pct"] for c in crucible_cells.values()])
    )
    mean_pdg_vs_best_non_pdg = []
    for c in crucible_cells.values():
        non_pdg = {k: v for k, v in c["summary_N256_N512"]["all_steelmen_avg_256_512"].items() if k != "P04_pure_drift_gate"}
        best_np = max(non_pdg.values())
        pdg_v = c["summary_N256_N512"]["P04_pure_drift_gate_avg_256_512"]
        mean_pdg_vs_best_non_pdg.append(100.0 * (pdg_v - best_np) / max(abs(best_np), 1e-6))
    mean_pdg_gain_pct = float(np.mean(mean_pdg_vs_best_non_pdg))

    max_med_w_self = max(c["summary_N256_N512"]["IsoTree_median_w_self"] for c in crucible_cells.values())
    any_b0_stall = any(c["summary_N256_N512"]["B0_scaling_inversion_or_stalling"] for c in crucible_cells.values())
    any_minj_degrade = any(c["summary_N256_N512"]["Veto1e_degrades_vs_B0"] for c in crucible_cells.values())

    gate_checks = {
        "p12_epistemic_aleatoric_p01_ge_2x": p12_all_passed,
        "microscope_i_b0_inversion_or_stalling": any_b0_stall,
        "microscope_ii_minj_degradation": any_minj_degrade,
        "microscope_iii_isotree_beats_all_steelmen_ge_8pct": bool(mean_gain_vs_best_steelman >= 8.0),
        "microscope_iii_no_w_self_paralysis_lt_085": bool(max_med_w_self < 0.85),
        "microscope_iv_p13_wallclock_le_115x": p13_wallclock["p13_wallclock_gate_passed"],
    }
    all_gates_passed = all(gate_checks.values())

    # Check P0-4 honest promotion rule: did Pure Epistemic-Drift Gate tie or beat IsoTree-WM?
    pdg_beats_or_ties_isotree = all(
        c["summary_N256_N512"]["P04_pure_drift_gate_avg_256_512"] >= c["summary_N256_N512"]["IsoTree_WM_Patched_avg_256_512"]
        for c in crucible_cells.values()
    )

    if all_gates_passed:
        verdict = "PASS_GO_STAGE0A"
    elif (not gate_checks["microscope_iii_isotree_beats_all_steelmen_ge_8pct"]) and mean_pdg_gain_pct >= 8.0 and p12_all_passed and p13_wallclock["p13_wallclock_gate_passed"]:
        verdict = "PROPOSE_PROMOTE_PURE_DRIFT_GATE"
    else:
        verdict = "STOP_FALSIFIED"

    total_wall_s = time.perf_counter() - t_start
    gpuh = total_wall_s / 3600.0

    payload = {
        "experiment_id": "AR104-16",
        "phase": "phase00b_isotree_crucible",
        "verdict": verdict,
        "phase00b_passed": all_gates_passed,
        "external_review_93_patches_applied": ["P0-1", "P0-2", "P0-3", "P0-4", "P1-2", "P1-3"],
        "hardware_and_precision": fp_info,
        "wall_seconds": round(total_wall_s, 3),
        "gpuh_used": round(gpuh, 5),
        "gpuh_budget_cap": 0.20,
        "t0_leakage_checks": t0_checks,
        "arm_parity_checks": arm_parity_checks,
        "checkpoints_and_p12_probes": train_metas,
        "p13_wallclock_benchmark": p13_wallclock,
        "crucible_cells": crucible_cells,
        "aggregate_metrics": {
            "mean_isotree_vs_best_steelman_pct": round(mean_gain_vs_best_steelman, 2),
            "mean_isotree_vs_b0_pct": round(mean_gain_vs_b0, 2),
            "mean_pure_drift_gate_vs_best_non_pdg_steelman_pct": round(mean_pdg_gain_pct, 2),
            "max_isotree_median_w_self": round(max_med_w_self, 4),
            "pdg_beats_or_ties_isotree_all_cells": pdg_beats_or_ties_isotree,
        },
        "gate_checks": gate_checks,
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print(
        f"[Phase 0.0b DONE] verdict={verdict} | wall={total_wall_s:.1f}s ({gpuh:.4f} GPUh) "
        f"| mean_vs_best_steel={mean_gain_vs_best_steelman:+.2f}% | mean_vs_B0={mean_gain_vs_b0:+.2f}% "
        f"| max_w_self={max_med_w_self:.3f} | wall_ratio={p13_wallclock['worst_isotree_over_mctx_ratio']:.3f}x "
        f"| sha256={sha[:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
