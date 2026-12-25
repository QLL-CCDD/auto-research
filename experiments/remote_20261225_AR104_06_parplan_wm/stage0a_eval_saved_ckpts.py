#!/usr/bin/env python3
"""
AR104-06 (ParPlan-WM) Stage-0a Checkpoint Evaluator & Concavity Diagnostic:
Loads 150k-step trained finite-horizon MO-TD-MPC2 checkpoints (mo-hopper-v5 & mo-walker2d-v5)
and evaluates ALL 12 arms (including all 4 External Audit #43 steelmen) on the exact same
backbone and exact same physical GPU (strict torch.float32, allow_tf32=False):
  1. Empirical 9-anchor CCS/Pareto front concavity diagnostic (exact anchor returns & best single-anchor U).
  2. Full 12-arm x 3 unseen nonlinear utilities x N episodes evaluation:
       * ParPlan-WM(H=5,root_top2)
       * ParPlan-WM(H=5,root_top2_r2)
       * ParPlan-WM(H=3,root_top2)
       * ParPlan-WM(H=5,mean_q)
       * Outer-Loop-LeafSwitch  [Audit #43 P0-1 Steelman #3, 1.0x]
       * Static-t0-CCS-Select   [Audit #43 P0-1 Steelman #1, 1.0x]
       * Lagrangian-Budget-Dual [Audit #43 P0-1 Steelman #2, 1.0x]
       * NL-GPI(H=0)            [Planning-Free World-Model-Ablated Killer]
       * Linear-TDMPC2
       * CCS-Mixture
       * Myopic-Tchebycheff
       * MF-ShadowTilt
  3. Logs BOTH gamma=0.99 aligned discounted metrics AND undiscounted episode diagnostics,
     plus 5-key assert_arm_parity, assert_zero_t0_leakage(atol=1e-6), and SHA-256 fingerprints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
for candidate in [
    THIS_DIR.parent / "common",
    THIS_DIR / "common",
    Path.home() / "qll/ar-exp/AR104-06/code",
]:
    if (candidate / "tier1_harness.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import tier1_harness as th
from parplan_wm_core import (
    MOTDMPC2Backbone,
    RobustQuantileNormalizer,
    build_simplex_anchors,
    eval_utility_np,
)
from stage0a_mo_mujoco_duel import (
    eval_episode_mujoco,
    get_unseen_utilities_for_env,
    make_mo_env,
)


def evaluate_checkpoint(
    env_id: str,
    ckpt_path: Path,
    eval_episodes: int,
    device: torch.device,
    out_path: str,
) -> int:
    t0 = time.perf_counter()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    seed = int(ck["seed"])
    hw_info = th.enforce_strict_fp32(seed=seed, deterministic=True)

    env_probe = make_mo_env(env_id, max_episode_steps=500)
    obs0, _ = env_probe.reset(seed=seed)
    obs_dim = int(obs0.shape[0])
    act_dim = int(env_probe.action_space.shape[0])
    k_obj = int(env_probe.unwrapped.reward_space.shape[0])
    act_lim = float(np.max(np.abs(env_probe.action_space.high)))
    env_probe.close()

    model = MOTDMPC2Backbone(
        obs_dim=obs_dim, act_dim=act_dim, k_obj=k_obj, latent_dim=256, hidden_dim=256, k_ens=5
    ).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    norm_d = ck["normalizer"]
    normalizer = RobustQuantileNormalizer(
        z_p05=np.asarray(norm_d["z_p05"], dtype=np.float32),
        z_p95=np.asarray(norm_d["z_p95"], dtype=np.float32),
        clip_low=float(norm_d.get("clip_low", -0.25)),
        clip_high=float(norm_d.get("clip_high", 1.25)),
    )
    r_scale = np.asarray(ck["r_scale"], dtype=np.float32)
    sr_min_t = torch.as_tensor(ck["step_r_min"], dtype=torch.float32, device=device)
    sr_span_t = torch.as_tensor(ck["step_r_span"], dtype=torch.float32, device=device)

    utilities = get_unseen_utilities_for_env(env_id, k_obj)
    anchors_np = build_simplex_anchors(k_obj, n_anchors=9)
    anchors_t = torch.as_tensor(anchors_np, dtype=torch.float32, device=device)

    arms = [
        "ParPlan-WM(H=5,root_top2)",
        "ParPlan-WM(H=5,root_top2_r2)",
        "ParPlan-WM(H=3,root_top2)",
        "ParPlan-WM(H=5,mean_q)",
        "Outer-Loop-LeafSwitch",
        "Static-t0-CCS-Select",
        "Lagrangian-Budget-Dual",
        "NL-GPI(H=0)",
        "Linear-TDMPC2",
        "CCS-Mixture",
        "Myopic-Tchebycheff",
        "MF-ShadowTilt",
    ]
    arm_configs = {
        arm: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": 500,
            "action_limit": act_lim,
            "control_hz": 125.0,
        }
        for arm in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)

    # 1. Empirical 9-anchor Pareto front diagnostic (using policy prior directly)
    print(f"[{env_id}] Measuring empirical 9-anchor Pareto front...", flush=True)
    anchor_front: list[dict[str, Any]] = []
    env_anc = make_mo_env(env_id, max_episode_steps=500)
    for j, w_a in enumerate(anchors_np):
        disc_list, undisc_list = [], []
        w_t = torch.as_tensor(w_a, dtype=torch.float32, device=device).unsqueeze(0)
        for r_i in range(3):
            o, _ = env_anc.reset(seed=seed * 2000 + r_i)
            o = np.asarray(o, dtype=np.float32)
            gd = np.zeros(k_obj, dtype=np.float32)
            gu = np.zeros(k_obj, dtype=np.float32)
            disc = 1.0
            for st in range(500):
                tau_t = torch.tensor([[max(0.0, (500 - st) / 500.0)]], dtype=torch.float32, device=device)
                with torch.no_grad():
                    z = model.encode(torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0))
                    a_t, _ = model.sample_action(z, w_t, tau_t, deterministic=True)
                o, r, term, trunc, _ = env_anc.step(a_t.squeeze(0).cpu().numpy().astype(np.float32))
                o = np.asarray(o, dtype=np.float32)
                r = np.asarray(r, dtype=np.float32)
                gd += disc * r
                gu += r
                disc *= 0.99
                if term or trunc:
                    break
            disc_list.append(gd)
            undisc_list.append(gu)
        mean_d = np.mean(disc_list, axis=0)
        mean_u = np.mean(undisc_list, axis=0)
        gn = normalizer.normalize_np(mean_d, clip=True)
        anchor_front.append({
            "anchor_idx": j,
            "weights": [round(float(x), 3) for x in w_a],
            "mean_disc_return": [round(float(x), 2) for x in mean_d],
            "mean_undisc_return": [round(float(x), 2) for x in mean_u],
            "mean_norm_disc_return": [round(float(x), 4) for x in gn],
            "utilities_on_anchor_mean": {u.name: round(eval_utility_np(gn, u, for_planning=False), 4) for u in utilities},
        })
    env_anc.close()

    # Best single static anchor oracle on this front (upper bound of pure CCS stationary selection!)
    best_static_anchor_oracle = {
        u.name: max(af["utilities_on_anchor_mean"][u.name] for af in anchor_front) for u in utilities
    }
    print(f"[{env_id}] Best static anchor policy-prior oracle U: {best_static_anchor_oracle}", flush=True)

    # 2. Full 12-arm x 3 unseen utilities evaluation
    raw_records: dict[str, dict[str, list[dict[str, Any]]]] = {u.name: {a: [] for a in arms} for u in utilities}
    t0_obs_by_util: dict[str, np.ndarray] = {}

    for u in utilities:
        print(f"[{env_id}] Evaluating utility '{u.name}' ({eval_episodes} eps x {len(arms)} arms)...", flush=True)
        for ep_i in range(eval_episodes):
            ep_seed = seed * 1000 + ep_i
            for arm in arms:
                rec = eval_episode_mujoco(
                    env_id=env_id,
                    arm_name=arm,
                    model=model,
                    normalizer=normalizer,
                    r_scale=r_scale,
                    utility_spec=u,
                    ep_seed=ep_seed,
                    device=device,
                    anchors_t=anchors_t,
                    step_r_min=sr_min_t,
                    step_r_span=sr_span_t,
                    max_episode_steps=500,
                    gamma=0.99,
                )
                if ep_i == 0 and arm == "ParPlan-WM(H=5,root_top2)":
                    t0_obs_by_util[u.name] = rec["obs_t0"]
                rec_clean = {k: v for k, v in rec.items() if k != "obs_t0"}
                raw_records[u.name][arm].append(rec_clean)

    t0_leakage = th.assert_zero_t0_leakage(t0_obs_by_util, atol=1e-6, window_name=f"{env_id}_t0_across_unseen_utilities")

    # 3. Aggregate summary
    summary_by_utility: dict[str, dict[str, Any]] = {}
    for u in utilities:
        u_sum: dict[str, Any] = {}
        for arm in arms:
            recs = raw_records[u.name][arm]
            utils_arr = np.array([r["utility"] for r in recs], dtype=np.float64)
            bud_arr = np.array([1.0 if r["budget_satisfied"] else 0.0 for r in recs], dtype=np.float64)
            prim_arr = np.array([r["primary_norm_return"] for r in recs], dtype=np.float64)
            fall_arr = np.array([1.0 if r["terminated_early"] else 0.0 for r in recs], dtype=np.float64)
            g_arr = np.array([r["norm_disc_return"] for r in recs], dtype=np.float64)
            gu_arr = np.array([r["undisc_return"] for r in recs], dtype=np.float64)
            ess_vals = [r["mean_mppi_ess"] for r in recs if r["mean_mppi_ess"] is not None]
            u_sum[arm] = {
                "n_episodes": len(recs),
                "mean_utility": round(float(utils_arr.mean()), 4),
                "std_utility": round(float(utils_arr.std()), 4),
                "mean_norm_disc_return": [round(float(x), 4) for x in g_arr.mean(axis=0)],
                "mean_undisc_return": [round(float(x), 2) for x in gu_arr.mean(axis=0)],
                "budget_sat_rate_pct": round(float(bud_arr.mean() * 100.0), 2),
                "primary_norm_return": round(float(prim_arr.mean()), 4),
                "early_fall_rate_pct": round(float(fall_arr.mean() * 100.0), 2),
                "mean_mppi_ess": round(float(np.mean(ess_vals)), 2) if ess_vals else None,
            }
        summary_by_utility[u.name] = u_sum

    overall_arm_mean_u = {
        arm: round(float(np.mean([summary_by_utility[u.name][arm]["mean_utility"] for u in utilities])), 4)
        for arm in arms
    }
    ours_u = overall_arm_mean_u["ParPlan-WM(H=5,root_top2)"]
    steelmen = [
        "Outer-Loop-LeafSwitch",
        "Static-t0-CCS-Select",
        "Lagrangian-Budget-Dual",
        "NL-GPI(H=0)",
        "Linear-TDMPC2",
        "CCS-Mixture",
        "Myopic-Tchebycheff",
        "MF-ShadowTilt",
    ]
    gaps = {
        b: {
            "baseline_mean_u": overall_arm_mean_u[b],
            "ours_mean_u": ours_u,
            "abs_gain": round(ours_u - overall_arm_mean_u[b], 4),
            "rel_gain_pct": round(((ours_u - overall_arm_mean_u[b]) / max(abs(overall_arm_mean_u[b]), 1e-4)) * 100.0, 2),
        }
        for b in steelmen
    }

    payload = {
        "experiment": f"AR104-06_stage0a_mujoco_{env_id}_seed{seed}_eval",
        "env_id": env_id,
        "train_seed": seed,
        "gamma": 0.99,
        "gamma_T_truncation_bound": round(float(0.99 ** 500), 6),
        "hardware": hw_info,
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
        "assertions": {
            "arm_parity": parity_receipt,
            "zero_t0_leakage": t0_leakage,
            "probe_seed": seed,
            "holdout_seeds_reserved": [201, 202, 203, 204, 205],
        },
        "normalizer_frozen_from_train": normalizer.to_dict(),
        "empirical_anchor_front": anchor_front,
        "best_static_anchor_oracle_u": best_static_anchor_oracle,
        "summary_by_utility": summary_by_utility,
        "overall_arm_mean_utility": overall_arm_mean_u,
        "gaps_vs_all_steelmen": gaps,
    }
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print(f"\n[DONE {env_id}] Wrote {out_path} (sha256={sha[:16]}) in {payload['eval_wall_sec']}s", flush=True)
    for arm in arms:
        u_str = " | ".join(
            f"{u.name[:6]}={summary_by_utility[u.name][arm]['mean_utility']:+.3f}"
            + (
                f"(sat={summary_by_utility[u.name][arm]['budget_sat_rate_pct']:.0f}%)"
                if u.kind == "budget_floor"
                else f"(fall={summary_by_utility[u.name][arm]['early_fall_rate_pct']:.0f}%)"
            )
            for u in utilities
        )
        print(f"  {arm:27s}: mean={overall_arm_mean_u[arm]:+.4f} | {u_str}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--eval_episodes", type=int, default=6)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return evaluate_checkpoint(args.env_id, Path(args.ckpt), args.eval_episodes, device, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
