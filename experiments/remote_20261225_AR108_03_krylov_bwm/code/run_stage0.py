#!/usr/bin/env python3
"""
AR108-03 (KrylovBWM) Stage-0a Microscope & Stage-0b Prototype Runner (v2 with 5 External Review Patches).
Strict torch.float32 (allow_tf32=False), single physical GPU, probe_seeds=[101, 202].

Stage-0a arms (Headroom & Anti-Strawman Microscope):
  - B1_BWM_1step                    : Faithful 1-step BWM (2609.36305)
  - Veto1a_BWM_MultiStepFwd         : BWM + K-step forward MSE + 1-step IDM
  - Veto1e_BWM_MultiStepFwd_SIGReg  : BWM + K-step forward MSE + SIGReg + 1-step IDM (Patch 3 anti-strawman!)
  - Veto1b_BWM_Neural_EPIDM         : BWM + K-step forward MSE + decoupled Neural EP-IDM (2610.07540)
  - Veto1b_Plus_BWM_SIGReg_EPIDM    : BWM + K-step forward MSE + SIGReg + decoupled Neural EP-IDM (Patch 3 lethal!)
  - Veto1c_BWM_3Frame_SIGReg_IDM    : 3-Frame + SIGReg + 1-step forward + 1-step IDM

Stage-0b arms (Ours + Patch 2/4 Surgical Ablations):
  - KrylovBWM                       : Core parameter-free K-step coherent Krylov (detached 2-step Picard, relative ridge, ConstGain)
  - KrylovBWM_WithGainMod           : + Pointwise state-modulated gain g_j(z) + soft log-mean penalty (Patch 4 optional ablation)
  - Abl_KrylovBWM_1StepAuto         : 1-step autonomous Krylov C_K^(1) only (Patch 2 ablation)
  - Abl_KrylovBWM_BilinearGN1Step   : 1-step exact bilinear Gauss-Newton with d(M a)/dz (Patch 2 ablation)
  - Abl_KrylovBWM_FixedRidge        : Fixed ridge gamma=1e-2 vs 0-homogeneous relative ridge (Patch 2 ablation)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import tier1_harness
from envs import (
    CartPoleSwingupEnv,
    PushTEnv,
    collect_cartpole_dataset,
    collect_pusht_dataset,
    eval_cartpole_state_oracle,
    eval_pusht_state_oracle,
    make_cartpole_eval_episodes,
    make_pusht_eval_episodes,
    run_pre_gpu_assertions,
)
from eval_probes import (
    eval_cartpole_planning,
    eval_pusht_planning,
    evaluate_representation_and_rollout,
    train_world_model_arm,
)


def make_arm_configs(base_l_stack: int, k_horizon: int) -> dict[str, dict[str, Any]]:
    return {
        "B1_BWM_1step": {
            "name": "B1_BWM_1step",
            "stage": "stage0a",
            "l_stack": base_l_stack,
            "fwd_steps": 1,
            "use_krylov_k": False,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": False,
        },
        "Veto1a_BWM_MultiStepFwd": {
            "name": "Veto1a_BWM_MultiStepFwd",
            "stage": "stage0a",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": False,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": False,
        },
        "Veto1e_BWM_MultiStepFwd_SIGReg": {
            "name": "Veto1e_BWM_MultiStepFwd_SIGReg",
            "stage": "stage0a",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": False,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": False,
        },
        "Veto1b_BWM_Neural_EPIDM": {
            "name": "Veto1b_BWM_Neural_EPIDM",
            "stage": "stage0a",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": False,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": True,
        },
        "Veto1b_Plus_BWM_SIGReg_EPIDM": {
            "name": "Veto1b_Plus_BWM_SIGReg_EPIDM",
            "stage": "stage0a",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": False,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": True,
        },
        "Veto1c_BWM_3Frame_SIGReg_IDM": {
            "name": "Veto1c_BWM_3Frame_SIGReg_IDM",
            "stage": "stage0a",
            "l_stack": 3,
            "fwd_steps": 1,
            "use_krylov_k": False,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": False,
        },
        # --- Stage-0b Ours & Patch 2/4 Surgical Ablations ---
        "KrylovBWM": {
            "name": "KrylovBWM",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "KrylovBWM_WithGainMod": {
            "name": "KrylovBWM_WithGainMod",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "use_gain_mod": True,
            "use_sigreg": False,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "KrylovBWM_SIGReg": {
            "name": "KrylovBWM_SIGReg",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "KrylovBWM_SIGReg_WithGainMod": {
            "name": "KrylovBWM_SIGReg_WithGainMod",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "use_gain_mod": True,
            "use_sigreg": True,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "KrylovBWM_SIGReg_K4_p2": {
            "name": "KrylovBWM_SIGReg_K4_p2",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "p_t_override": 2,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "KrylovBWM_SIGReg_K8_p2": {
            "name": "KrylovBWM_SIGReg_K8_p2",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "k_override": 8,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "p_t_override": 2,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "KrylovBWM_SIGReg_K8_p3": {
            "name": "KrylovBWM_SIGReg_K8_p3",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "k_override": 8,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "p_t_override": 3,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "KrylovBWM_SIGReg_K4_p2_lam01": {
            "name": "KrylovBWM_SIGReg_K4_p2_lam01",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "p_t_override": 2,
            "lambda_inv_k": 0.1,
            "use_gain_mod": False,
            "use_sigreg": True,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "Abl_KrylovBWM_1StepAuto": {
            "name": "Abl_KrylovBWM_1StepAuto",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "auto_1step",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "Abl_KrylovBWM_BilinearGN1Step": {
            "name": "Abl_KrylovBWM_BilinearGN1Step",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "bilinear_gn_1step",
            "use_relative_ridge": True,
            "use_coherent_basis": True,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
        "Abl_KrylovBWM_FixedRidge": {
            "name": "Abl_KrylovBWM_FixedRidge",
            "stage": "stage0b",
            "l_stack": base_l_stack,
            "fwd_steps": k_horizon,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": False,
            "use_coherent_basis": True,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        },
    }


def aggregate_seed_runs(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not seed_runs:
        return {}
    agg: dict[str, Any] = {"n_seeds": len(seed_runs), "seeds": [r["seed"] for r in seed_runs]}
    for sec in ("train", "probes", "planning"):
        keys = set()
        for r in seed_runs:
            for k, v in r.get(sec, {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    keys.add(k)
        out = {}
        for k in sorted(keys):
            vals = [float(r[sec][k]) for r in seed_runs if isinstance(r.get(sec, {}).get(k), (int, float))]
            if vals:
                out[k] = round(float(np.mean(vals)), 4)
                if len(vals) > 1:
                    out[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
        agg[sec] = out
    gm_keys = set()
    for r in seed_runs:
        for k, v in r.get("probes", {}).get("gain_metrics", {}).items():
            if isinstance(v, (int, float)):
                gm_keys.add(k)
    if gm_keys:
        agg["gain_metrics"] = {
            k: round(float(np.mean([float(r["probes"]["gain_metrics"][k]) for r in seed_runs if k in r["probes"].get("gain_metrics", {})])), 5)
            for k in sorted(gm_keys)
        }
    return agg


def run_nullspace_k_sweep(
    device: torch.device,
    seed: int = 101,
    epochs: int = 45,
    batch_size: int = 128,
) -> dict[str, Any]:
    """
    Patch 1 + Leader #2 Microscope:
    On CartPole-Swingup (m=1, n_ctrl=4) WITH an explicit 8x8 random RGB exogenous distractor:
      - Compare K=2 (Km=2 < 4), K=4 (Km=4 == 4), K=6 unconstrained (Km=6 > 4),
        and K=6 coherent basis E (p=4 == n_ctrl)!
    Directly measures held-out R2_unact vs R2_exogenous_distractor, val/train invK gap, and detached 2-step gradient stability.
    """
    print("[NULLSPACE-SWEEP] Collecting CartPole dataset with exogenous visual distractor...", flush=True)
    tr_data = collect_cartpole_dataset(seed=seed + 5000, num_episodes=120, ep_len=70, add_distractor=True)
    va_data = collect_cartpole_dataset(seed=seed + 6000, num_episodes=36, ep_len=70, add_distractor=True)

    configs = [
        ("K2_Km2_unconstrained", 2, 1, False),
        ("K4_Km4_exact_nctrl", 4, 2, True),
        ("K6_Km6_unconstrained_over", 6, 2, False),
        ("K6_p4_coherent_E", 6, 2, True),
    ]
    results = {}
    for tag, k_val, l_st, use_coh in configs:
        arm_cfg = {
            "name": tag,
            "l_stack": l_st,
            "fwd_steps": k_val,
            "use_krylov_k": True,
            "krylov_mode": "picard_2step_detached",
            "use_relative_ridge": True,
            "use_coherent_basis": use_coh,
            "use_gain_mod": False,
            "use_sigreg": False,
            "use_neural_epidm": False,
            "warmup_frac": 0.20,
        }
        print(f"  [NULLSPACE-SWEEP] Training {tag} (K={k_val}, coherent_E={use_coh}, L={l_st})...", flush=True)
        model, tr_sum = train_world_model_arm(
            arm_cfg=arm_cfg, train_data=tr_data, val_data=va_data,
            action_dim=1, n_ctrl=4, k_horizon=k_val, device=device,
            seed=seed + k_val, epochs=epochs, batch_size=batch_size,
        )
        probe_sum = evaluate_representation_and_rollout(
            model=model, val_data=va_data, l_stack=l_st,
            state_names=CartPoleSwingupEnv.state_names,
            act_indices=CartPoleSwingupEnv.act_indices,
            unact_indices=CartPoleSwingupEnv.unact_indices,
            action_dim=1, n_phys=4, device=device, is_pusht=False,
        )
        results[tag] = {
            "K": k_val,
            "Km": k_val,
            "p_dim": tr_sum["basis_p_dim"],
            "n_ctrl": 4,
            "use_coherent_basis": use_coh,
            "r2_act": probe_sum["r2_act"],
            "r2_unact": probe_sum["r2_unact"],
            "r2_exogenous_distractor": probe_sum["r2_noise_target"],
            "latent_unact_to_act_var_ratio": probe_sum["latent_unact_to_act_var_ratio"],
            "pca_eff_rank": probe_sum["pca_eff_rank"],
            "train_invK_mse": tr_sum["train_invK_mse"],
            "val_invK_krylov_mse": tr_sum["val_invK_krylov_mse"],
            "invK_val_over_train_ratio": tr_sum["invK_val_over_train_ratio"],
            "val_CK_singular_values_mean": tr_sum["val_CK_singular_values_mean"],
            "grad_norm_p99": tr_sum["grad_norm_p99"],
            "grad_norm_max": tr_sum["grad_norm_max"],
            "nan_or_inf_steps": tr_sum["nan_or_inf_steps"],
            "two_step_diff_mean": tr_sum["two_step_diff_mean"],
        }
        print(
            f"    -> {tag}: p={tr_sum['basis_p_dim']}, R2_act={probe_sum['r2_act']:.3f}, R2_unact={probe_sum['r2_unact']:.3f}, "
            f"R2_dist={probe_sum['r2_noise_target']:.4f}, val/tr={tr_sum['invK_val_over_train_ratio']}, "
            f"grad_p99={tr_sum['grad_norm_p99']:.2f}, nan={tr_sum['nan_or_inf_steps']}",
            flush=True,
        )
    return results


def run_benchmark_suite(
    suite_name: str,
    arm_names: list[str],
    seeds: list[int],
    device: torch.device,
    epochs: int,
    batch_size: int,
    n_eval_eps_per_seed: int,
    out_dir: Path,
    existing_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    is_cp = suite_name == "cartpole_swingup"
    base_l_stack = 2 if is_cp else 1
    k_horizon = 4 if is_cp else 3
    action_dim = 1 if is_cp else 2
    n_ctrl = 4 if is_cp else 5
    gn_horizon = 12 if is_cp else 10

    arm_cfgs = make_arm_configs(base_l_stack=base_l_stack, k_horizon=k_horizon)
    suite_res = existing_results if existing_results is not None else {
        "suite": suite_name,
        "action_dim": action_dim,
        "n_ctrl": n_ctrl,
        "k_horizon": k_horizon,
        "base_l_stack": base_l_stack,
        "gn_horizon": gn_horizon,
        "probe_seeds": seeds,
        "holdout_seeds": [303, 404, 505, 606, 707],
        "arms": {},
    }

    if is_cp:
        eval_specs = make_cartpole_eval_episodes(seeds, n_per_seed=n_eval_eps_per_seed)
        if "state_oracle" not in suite_res:
            suite_res["state_oracle"] = eval_cartpole_state_oracle(eval_specs)
            print(f"[{suite_name}] State Oracle: {suite_res['state_oracle']}", flush=True)
    else:
        eval_specs = make_pusht_eval_episodes(seeds, n_per_seed=n_eval_eps_per_seed)
        if "state_oracle" not in suite_res:
            suite_res["state_oracle"] = eval_pusht_state_oracle(eval_specs)
            print(f"[{suite_name}] State Oracle: {suite_res['state_oracle']}", flush=True)

    datasets_by_seed: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for s in seeds:
        print(f"[{suite_name}] Collecting train/val datasets for seed={s}...", flush=True)
        if is_cp:
            tr = collect_cartpole_dataset(seed=s, num_episodes=160, ep_len=80, add_distractor=False)
            va = collect_cartpole_dataset(seed=s + 10_000, num_episodes=40, ep_len=80, add_distractor=False)
        else:
            tr = collect_pusht_dataset(seed=s, num_episodes=180, ep_len=70, add_distractor=False)
            va = collect_pusht_dataset(seed=s + 10_000, num_episodes=44, ep_len=70, add_distractor=False)
        datasets_by_seed[s] = (tr, va)

    for arm_name in arm_names:
        cfg = arm_cfgs[arm_name]
        if arm_name in suite_res["arms"] and len(suite_res["arms"][arm_name].get("per_seed", [])) == len(seeds):
            print(f"[{suite_name}] Skipping already completed arm {arm_name}", flush=True)
            continue

        per_seed = []
        for s in seeds:
            tr_data, va_data = datasets_by_seed[s]
            seed_eval_specs = [sp for sp in eval_specs if sp["seed"] == s]
            print(f"[{suite_name}] Training {arm_name} | seed={s} | epochs={epochs} ...", flush=True)
            model, tr_sum = train_world_model_arm(
                arm_cfg=cfg, train_data=tr_data, val_data=va_data,
                action_dim=action_dim, n_ctrl=n_ctrl, k_horizon=k_horizon, device=device,
                seed=s, epochs=epochs, batch_size=batch_size,
            )
            probe_sum = evaluate_representation_and_rollout(
                model=model, val_data=va_data, l_stack=int(cfg["l_stack"]),
                state_names=CartPoleSwingupEnv.state_names if is_cp else PushTEnv.state_names,
                act_indices=CartPoleSwingupEnv.act_indices if is_cp else PushTEnv.act_indices,
                unact_indices=CartPoleSwingupEnv.unact_indices if is_cp else PushTEnv.unact_indices,
                action_dim=action_dim, n_phys=n_ctrl, device=device, is_pusht=not is_cp,
            )
            if is_cp:
                plan_sum = eval_cartpole_planning(
                    model=model, l_stack=int(cfg["l_stack"]), eval_specs=seed_eval_specs,
                    goal_img=tr_data["goal_img"], device=device, horizon=gn_horizon, n_iters=6,
                    replan_every=2, also_eval_cem=True,
                )
                print(
                    f"  -> {arm_name} s{s}: R2_act={probe_sum['r2_act']:.3f}, R2_unact={probe_sum['r2_unact']:.3f}, "
                    f"U/A_var={probe_sum['latent_unact_to_act_var_ratio']:.3f}, PCA_m={probe_sum['pca_top_m_var_ratio']:.3f}, "
                    f"LRC30={probe_sum['lrc30_mean_cos']:.3f}, GN_ret={plan_sum['gn_return_pct']:.1f}%/SR={plan_sum['gn_sr_pct']:.1f}%, "
                    f"CEM_ret={plan_sum['cem_return_pct']:.1f}%/SR={plan_sum['cem_sr_pct']:.1f}%, "
                    f"kappa_nc={plan_sum['kappa_JH_nctrl_median']:.1f}, ms={plan_sum['plan_ms_per_step']:.2f}",
                    flush=True,
                )
            else:
                plan_sum = eval_pusht_planning(
                    model=model, l_stack=int(cfg["l_stack"]), eval_specs=seed_eval_specs,
                    device=device, horizon=gn_horizon, n_iters=6, replan_every=2, also_eval_cem=True,
                )
                print(
                    f"  -> {arm_name} s{s}: R2_act={probe_sum['r2_act']:.3f}, R2_unact={probe_sum['r2_unact']:.3f}, "
                    f"R2_untch={probe_sum['r2_unact_untouched']}, U/A_var={probe_sum['latent_unact_to_act_var_ratio']:.3f}, "
                    f"GN_IoU={plan_sum['gn_iou_pct']:.1f}%/Prog={plan_sum['gn_progress_pct']:.1f}%/SR35={plan_sum['gn_sr_pos35_pct']:.1f}%, "
                    f"CEM_IoU={plan_sum['cem_iou_pct']:.1f}%/SR35={plan_sum['cem_sr_pos35_pct']:.1f}%, "
                    f"Contact={plan_sum['gn_contact_rate_pct']:.1f}%, kappa_nc={plan_sum['kappa_JH_nctrl_median']:.1f}, ms={plan_sum['plan_ms_per_step']:.2f}",
                    flush=True,
                )

            per_seed.append({
                "seed": int(s),
                "train": tr_sum,
                "probes": probe_sum,
                "planning": plan_sum,
            })

        suite_res["arms"][arm_name] = {
            "config": cfg,
            "aggregate": aggregate_seed_runs(per_seed),
            "per_seed": per_seed,
        }
        tier1_harness.atomic_write_json_no_bom(out_dir / f"raw_{suite_name}.json", suite_res)

    return suite_res


def main() -> None:
    parser = argparse.ArgumentParser(description="AR108-03 KrylovBWM Stage-0a/0b Runner (v2)")
    parser.add_argument("--mode", choices=["sanity", "quick_probe", "krylov_sigreg_test", "cartpole_basis_test", "final_confirm", "stage0a", "stage0b", "all", "nullspace"], default="sanity")
    parser.add_argument("--out-dir", type=str, default="/root/qll/ar-exp/AR108-03/results")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-eval", type=int, default=12)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hw_info = tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    assert hw_info["cuda_available"], "CUDA GPU required!"
    device = torch.device("cuda:0")
    print(f"[HW] {hw_info}", flush=True)

    pre_assertions = run_pre_gpu_assertions(tier1_harness)
    print(f"[PRE-ASSERTIONS] PASSED: {json.dumps(pre_assertions)}", flush=True)

    probe_seeds = [101, 202]
    stage0a_arms = [
        "B1_BWM_1step",
        "Veto1a_BWM_MultiStepFwd",
        "Veto1e_BWM_MultiStepFwd_SIGReg",
        "Veto1b_BWM_Neural_EPIDM",
        "Veto1b_Plus_BWM_SIGReg_EPIDM",
        "Veto1c_BWM_3Frame_SIGReg_IDM",
    ]
    stage0b_arms = [
        "KrylovBWM",
        "KrylovBWM_WithGainMod",
        "Abl_KrylovBWM_1StepAuto",
        "Abl_KrylovBWM_BilinearGN1Step",
        "Abl_KrylovBWM_FixedRidge",
    ]

    if args.mode == "sanity":
        cp_eval = make_cartpole_eval_episodes(probe_seeds, n_per_seed=6)
        pt_eval = make_pusht_eval_episodes(probe_seeds, n_per_seed=6)
        cp_oracle = eval_cartpole_state_oracle(cp_eval)
        pt_oracle = eval_pusht_state_oracle(pt_eval)
        print(f"[SANITY] CartPole Oracle: {cp_oracle}", flush=True)
        print(f"[SANITY] Push-T Oracle:   {pt_oracle}", flush=True)
        tr_cp = collect_cartpole_dataset(seed=101, num_episodes=40, ep_len=60)
        va_cp = collect_cartpole_dataset(seed=10101, num_episodes=12, ep_len=60)
        for test_arm in ("KrylovBWM", "KrylovBWM_WithGainMod", "Abl_KrylovBWM_BilinearGN1Step"):
            cfg = make_arm_configs(base_l_stack=2, k_horizon=4)[test_arm]
            model, tr_sum = train_world_model_arm(
                arm_cfg=cfg, train_data=tr_cp, val_data=va_cp,
                action_dim=1, n_ctrl=4, k_horizon=4, device=device, seed=101, epochs=3, batch_size=128,
            )
            plan_sum = eval_cartpole_planning(
                model=model, l_stack=2, eval_specs=cp_eval[:2],
                goal_img=tr_cp["goal_img"], device=device, horizon=12, n_iters=10, also_eval_cem=True,
            )
            print(
                f"[SANITY] {test_arm}: 3-ep train={tr_sum['train_wall_s']}s, grad_max={tr_sum['grad_norm_max']}, "
                f"nan={tr_sum['nan_or_inf_steps']}, GN_ms={plan_sum['plan_ms_per_step']}, "
                f"CEM_ms={plan_sum['cem_ms_per_step']}, kappa={plan_sum['kappa_JH_median']}",
                flush=True,
            )
        # Also verify Push-T coherent basis p=4 <= n_ctrl=5
        tr_pt = collect_pusht_dataset(seed=101, num_episodes=30, ep_len=50)
        va_pt = collect_pusht_dataset(seed=10101, num_episodes=10, ep_len=50)
        cfg_pt = make_arm_configs(base_l_stack=1, k_horizon=3)["KrylovBWM"]
        m_pt, tr_pt_sum = train_world_model_arm(
            arm_cfg=cfg_pt, train_data=tr_pt, val_data=va_pt,
            action_dim=2, n_ctrl=5, k_horizon=3, device=device, seed=101, epochs=3, batch_size=128,
        )
        pl_pt = eval_pusht_planning(
            model=m_pt, l_stack=1, eval_specs=pt_eval[:2], device=device, horizon=10, n_iters=10, also_eval_cem=True,
        )
        print(
            f"[SANITY] Push-T KrylovBWM: p_dim={tr_pt_sum['basis_p_dim']} (<=5), 3-ep train={tr_pt_sum['train_wall_s']}s, "
            f"GN_ms={pl_pt['plan_ms_per_step']}, CEM_ms={pl_pt['cem_ms_per_step']}, kappa={pl_pt['kappa_JH_median']}",
            flush=True,
        )
        return

    if args.mode == "nullspace":
        ns_res = run_nullspace_k_sweep(device=device, seed=101, epochs=45, batch_size=args.batch_size)
        tier1_harness.atomic_write_json_no_bom(out_dir / "raw_nullspace_sweep.json", {
            "hw_info": hw_info,
            "pre_assertions": pre_assertions,
            "nullspace_sweep": ns_res,
        })
        return

    if args.mode == "quick_probe":
        qp_arms = [
            "B1_BWM_1step",
            "Veto1e_BWM_MultiStepFwd_SIGReg",
            "Veto1b_BWM_Neural_EPIDM",
            "Veto1b_Plus_BWM_SIGReg_EPIDM",
            "KrylovBWM",
        ]
        qp_dir = out_dir / "quick_probe"
        qp_dir.mkdir(parents=True, exist_ok=True)
        run_benchmark_suite(
            suite_name="cartpole_swingup", arm_names=qp_arms, seeds=[101],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            n_eval_eps_per_seed=args.n_eval, out_dir=qp_dir,
        )
        run_benchmark_suite(
            suite_name="pusht", arm_names=qp_arms, seeds=[101],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            n_eval_eps_per_seed=args.n_eval, out_dir=qp_dir,
        )
        return

    if args.mode == "krylov_sigreg_test":
        # Append fair SIGReg-matched KrylovBWM arms directly onto quick_probe results (zero re-run of baselines!)
        ks_arms = ["KrylovBWM_SIGReg", "KrylovBWM_SIGReg_WithGainMod"]
        qp_dir = out_dir / "quick_probe"
        qp_dir.mkdir(parents=True, exist_ok=True)
        cp_ex = json.loads((qp_dir / "raw_cartpole_swingup.json").read_text(encoding="utf-8")) if (qp_dir / "raw_cartpole_swingup.json").exists() else None
        pt_ex = json.loads((qp_dir / "raw_pusht.json").read_text(encoding="utf-8")) if (qp_dir / "raw_pusht.json").exists() else None
        run_benchmark_suite(
            suite_name="cartpole_swingup", arm_names=ks_arms, seeds=[101],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            n_eval_eps_per_seed=args.n_eval, out_dir=qp_dir, existing_results=cp_ex,
        )
        run_benchmark_suite(
            suite_name="pusht", arm_names=ks_arms, seeds=[101],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            n_eval_eps_per_seed=args.n_eval, out_dir=qp_dir, existing_results=pt_ex,
        )
        return

    if args.mode == "cartpole_basis_test":
        # Test coherent low-order temporal basis (p_t=2/3, K=4/8) on CartPole to cure dt^3 Vandermonde singularity
        cb_arms = ["KrylovBWM_SIGReg_K4_p2", "KrylovBWM_SIGReg_K8_p2", "KrylovBWM_SIGReg_K8_p3"]
        qp_dir = out_dir / "quick_probe"
        cp_ex = json.loads((qp_dir / "raw_cartpole_swingup.json").read_text(encoding="utf-8")) if (qp_dir / "raw_cartpole_swingup.json").exists() else None
        run_benchmark_suite(
            suite_name="cartpole_swingup", arm_names=cb_arms, seeds=[101],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            n_eval_eps_per_seed=args.n_eval, out_dir=qp_dir, existing_results=cp_ex,
        )
        return

    if args.mode == "final_confirm":
        # 1. CartPole G20 check: lambda_inv_k=0.1 on K4_p2 (seed 101)
        qp_dir = out_dir / "quick_probe"
        qp_dir.mkdir(parents=True, exist_ok=True)
        cp_ex = json.loads((qp_dir / "raw_cartpole_swingup.json").read_text(encoding="utf-8")) if (qp_dir / "raw_cartpole_swingup.json").exists() else None
        run_benchmark_suite(
            suite_name="cartpole_swingup", arm_names=["KrylovBWM_SIGReg_K4_p2_lam01"], seeds=[101],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            n_eval_eps_per_seed=args.n_eval, out_dir=qp_dir, existing_results=cp_ex,
        )
        # 2. Push-T seed=202 replication across all 5 core arms (completing probe_seeds=[101, 202]!)
        pt_s202_dir = out_dir / "pusht_s202"
        pt_s202_dir.mkdir(parents=True, exist_ok=True)
        pt_arms = [
            "B1_BWM_1step",
            "Veto1e_BWM_MultiStepFwd_SIGReg",
            "Veto1b_BWM_Neural_EPIDM",
            "Veto1b_Plus_BWM_SIGReg_EPIDM",
            "KrylovBWM_SIGReg",
        ]
        run_benchmark_suite(
            suite_name="pusht", arm_names=pt_arms, seeds=[202],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            n_eval_eps_per_seed=args.n_eval, out_dir=pt_s202_dir,
        )
        # 3. Exogenous-distractor Nullspace Overfitting & Gradient Stability Sweep (K=2, 4, 6_unconstrained, 6_coherent_E)
        ns_res = run_nullspace_k_sweep(device=device, seed=101, epochs=35, batch_size=args.batch_size)
        tier1_harness.atomic_write_json_no_bom(out_dir / "raw_nullspace_sweep.json", {
            "hw_info": hw_info,
            "pre_assertions": pre_assertions,
            "nullspace_sweep": ns_res,
        })
        print("[DONE] final_confirm complete.", flush=True)
        return

    arms_to_run = stage0a_arms if args.mode == "stage0a" else (stage0b_arms if args.mode == "stage0b" else stage0a_arms + stage0b_arms)

    cp_path = out_dir / "raw_cartpole_swingup.json"
    pt_path = out_dir / "raw_pusht.json"
    cp_existing = json.loads(cp_path.read_text(encoding="utf-8")) if cp_path.exists() else None
    pt_existing = json.loads(pt_path.read_text(encoding="utf-8")) if pt_path.exists() else None

    cp_res = run_benchmark_suite(
        suite_name="cartpole_swingup",
        arm_names=arms_to_run,
        seeds=probe_seeds,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_eval_eps_per_seed=args.n_eval,
        out_dir=out_dir,
        existing_results=cp_existing,
    )
    pt_res = run_benchmark_suite(
        suite_name="pusht",
        arm_names=arms_to_run,
        seeds=probe_seeds,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_eval_eps_per_seed=args.n_eval,
        out_dir=out_dir,
        existing_results=pt_existing,
    )

    ns_path = out_dir / "raw_nullspace_sweep.json"
    ns_res = None
    if args.mode in ("stage0a", "all"):
        ns_res = run_nullspace_k_sweep(device=device, seed=101, epochs=45, batch_size=args.batch_size)
        tier1_harness.atomic_write_json_no_bom(ns_path, {
            "hw_info": hw_info,
            "pre_assertions": pre_assertions,
            "nullspace_sweep": ns_res,
        })
    elif ns_path.exists():
        ns_res = json.loads(ns_path.read_text(encoding="utf-8")).get("nullspace_sweep")

    combined = {
        "experiment_id": "AR108-03",
        "title": "Krylov Bilinear World Models: Multi-Horizon Controllability Recovery for Underactuated Visual Control",
        "mode": args.mode,
        "hw_info": hw_info,
        "pre_assertions": pre_assertions,
        "cartpole_swingup": cp_res,
        "pusht": pt_res,
        "nullspace_sweep": ns_res,
    }
    tier1_harness.atomic_write_json_no_bom(out_dir / f"stage0_combined_{args.mode}.json", combined)
    print(f"[DONE] Saved combined results to {out_dir / f'stage0_combined_{args.mode}.json'}", flush=True)


if __name__ == "__main__":
    main()
