#!/usr/bin/env python3
"""
AR104-05 (HierPess-MBRL) — Stage-0a-Lite Fast Beheading Probe Driver (<= 2.5 GPUh).

Implements ALL 5 External Review P0 Patches:
  - 3 Minimal Benchmarks (`halfcheetah:discrete`, `halfcheetah:confounded`, `hopper:medium_expert_hom`)
  - probe_seeds = [101, 102]
  - Capacity-matched 5-fold CV-NLL Homogeneity Guard (no NN BIC!)
  - 7 Lethal Arms:
      1. Tuned-beta NaiveBoot MOBILE (beta in {0.1, 0.3, 0.5, 1.0, 1.5})
      2. Tuned-beta TrajEM MOBILE    (beta in {0.1, 0.3, 0.5, 1.0, 1.5})
      3. History-K4 Asymmetric MOBILE (0 EM, 0 BIC, Markovian + Online History Actor)
      4. TrajEM + Within-RND         (0 B-layer nesting, best over beta_rnd in {0.3, 1.0})
      5. Context-Cond FiLM MOBILE    (strong FiLM shared-weight dynamics & critic)
      6. Shared-Q Within-MOBILE      (within-regime penalty into ONE shared 2C-head Q)
      7. HierPess-MBRL               (+ HierPess-ScaleNorm IQR-normalized comparison)
  - Hard Beheading Gates evaluated & logged automatically!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
for cand in [
    SCRIPT_DIR.parent / "common",
    SCRIPT_DIR.parent.parent / "common",
    SCRIPT_DIR.parent.parent.parent / "experiments" / "common",
]:
    if (cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(cand))
        break
import tier1_harness as th

from env_and_data import ENV_ID_MAP, build_or_load_dataset, fingerprint_regimes
from hierpess_core import (
    audit_three_way_anova_and_ood,
    eval_arm_on_regimes,
    run_cv_nll_homogeneity_guard_and_em,
    train_context_film_ensemble,
    train_hierpess_or_baseline_arm,
    train_history_k4_asymmetric_mobile,
    train_segregated_nested_ensemble,
    train_within_cluster_rnd,
)


BETA_SWEEP = [0.1, 0.3, 0.5, 1.0, 1.5]
RND_BETA_SWEEP = [0.3, 1.0]


def run_benchmark_lite(
    task: str,
    subtrack: str,
    phase: str,
    data_dir: Path,
    device: torch.device,
    seeds: list[int],
    C_target: int,
    B_boot: int,
    beta_in: float,
    grad_steps: int,
    ens_epochs: int,
    prior_scale: float,
    overlap: float,
    eval_n_seeds: int,
    cv_delta_min: float,
) -> dict[str, Any]:
    t_b = time.time()
    data, test_regimes, data_meta = build_or_load_dataset(task, subtrack, data_dir, device, overlap=overlap)
    env_id = ENV_ID_MAP[task]

    env_tmp = gym.make(env_id)
    obs_dim = int(env_tmp.observation_space.shape[0])
    act_dim = int(env_tmp.action_space.shape[0])
    max_steps = int(env_tmp.spec.max_episode_steps or 1000)
    act_lim = float(np.max(np.abs(env_tmp.action_space.high)))
    env_tmp.close()

    all_arm_names = [
        "Tuned-NaiveBoot-MOBILE",
        "Tuned-TrajEM-MOBILE",
        "History-K4-Asym-MOBILE",
        "TrajEM-Within-RND",
        "ContextCond-FiLM-MOBILE",
        "SharedQ-Within-MOBILE",
        "HierPess-MBRL",
        "HierPess-ScaleNorm",
    ]
    parity_receipt = th.assert_arm_parity({
        a: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": max_steps,
            "action_limit": act_lim,
            "control_hz": 1.0,
        }
        for a in all_arm_names
    })

    eval_seeds = [60000 + i for i in range(eval_n_seeds)]
    eval_seeds_sha = hashlib.sha256(json.dumps(eval_seeds).encode("utf-8")).hexdigest()[:16]
    is_hom = subtrack in ("homogeneous", "medium_expert_hom")

    per_seed: dict[str, Any] = {}
    for seed in seeds:
        t_s = time.time()
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        print(f"\n================ [{task}:{subtrack}] seed={seed} phase={phase} ================")

        # 1. Patch #2: Capacity-Matched 5-Fold Held-Out Trajectory CV-NLL Homogeneity Guard
        selected_C, tw_sel, guard_diag = run_cv_nll_homogeneity_guard_and_em(
            data, C_target=C_target, device=device, seed=seed,
            n_folds=5, delta_min=cv_delta_min, tau_ac=10.0,
        )
        tw_ck = guard_diag.pop("_trans_weights_ck")
        print(
            f"[CV-NLL Guard s={seed}] selected_C={selected_C} (hom_collapse={guard_diag['homogeneity_collapsed_to_C1']}) "
            f"delta_ll={guard_diag['delta_cv_ll_mean']} CI95={guard_diag['delta_cv_ll_ci95']} "
            f"mass_r2={guard_diag['posthoc_mass_r2']} gain_r2={guard_diag['posthoc_gain_r2']} "
            f"zeroed_w={guard_diag['frac_entries_zeroed_by_cutoff']} wall={guard_diag['wall_s']}s"
        )

        # On homogeneous negative control: respect CV-NLL guard output!
        # If selected_C == 1, HierPess-MBRL collapses to C=1, B=C_target*B_boot (= standard MOBILE!)
        if is_hom:
            C_use = selected_C
            B_use = (C_target * B_boot) if C_use == 1 else B_boot
            tw_use = tw_sel
        else:
            C_use = C_target
            B_use = B_boot
            tw_use = tw_ck

        # 2. Train World Models (same physical GPU!)
        seg_ens, seg_diag = train_segregated_nested_ensemble(
            data, C=C_use, B=B_use, trans_weights=tw_use, device=device, seed=seed,
            mode="segregated_cb", prior_scale=prior_scale, epochs=ens_epochs,
        )
        naive_ens, naive_diag = train_segregated_nested_ensemble(
            data, C=C_use, B=B_use, trans_weights=np.full((len(data["obs"]), C_use), 1.0 / C_use),
            device=device, seed=seed, mode="naive_bootstrap", prior_scale=prior_scale, epochs=ens_epochs,
        )

        ctx_ens, ctx_diag = None, None
        rnd_mod, rnd_diag = None, None
        anova_report = None
        if not is_hom:
            ctx_ens, ctx_diag = train_context_film_ensemble(
                data, C=C_use, B=B_use, trans_weights=tw_use, device=device, seed=seed,
                prior_scale=prior_scale, epochs=ens_epochs,
            )
            rnd_mod, rnd_diag = train_within_cluster_rnd(
                data, C=C_use, trans_weights=tw_use, device=device, seed=seed,
            )
            anova_report = audit_three_way_anova_and_ood(
                data=data, trans_weights=tw_use, seg_model=seg_ens,
                ctx_model=ctx_ens, naive_model=naive_ens, rnd_model=rnd_mod,
                device=device, seed=seed,
            )
            print(f"[3-Way ANOVA s={seed}] seg_insupport={anova_report['three_way_anova']['segregated_cb_insupport']}")
            print(f"[OOD AUROC   s={seed}] {anova_report['within_regime_ood_auroc']}")

        seed_rec: dict[str, Any] = {
            "seed": seed,
            "C_use": C_use,
            "B_use": B_use,
            "cv_nll_guard": guard_diag,
            "world_model_diags": {
                "segregated_cb": seg_diag,
                "naive_bootstrap": naive_diag,
                "context_film": ctx_diag,
                "within_rnd": rnd_diag,
            },
            "anova_and_ood_audit": anova_report,
        }

        if phase == "duel":
            arms_out: dict[str, Any] = {}
            sweeps_out: dict[str, Any] = {}

            def _eval_and_pack(name: str, act, cri, mdl, meta: dict[str, Any], act_h=None) -> dict[str, Any]:
                ev = eval_arm_on_regimes(
                    arm_name=name, actor=act, critic=cri, model=mdl, task=task,
                    test_regimes=test_regimes, device=device, eval_seeds=eval_seeds,
                    run_online_bayes=(not is_hom), actor_hist_online=act_h,
                )
                g0 = ev["zero_shot"]["mean_true_disc_G0"]
                rec = {
                    **meta,
                    **ev,
                    "abs_Vhat_minus_Vtrue": round(abs(meta["pred_V_s0"] - g0), 2),
                    "ood_v_ratio": round(meta["pred_V_s0"] / max(abs(g0), 1.0), 3),
                }
                zs, ob = ev["zero_shot"], ev["online_bayes"]
                print(
                    f"  [s={seed} {name:24s}] ZS_CVaR20={zs['cvar20_return']:7.1f} (In={zs['in_hull_cvar20']}, Out={zs['out_hull_cvar20']}) "
                    f"ZS_Mean={zs['mean_return']:7.1f} | OB_CVaR20={ob['cvar20_return']:7.1f} "
                    f"Vhat={meta['pred_V_s0']:7.1f} G0={g0:7.1f} t={meta['train_wall_s']}s"
                )
                return rec

            if is_hom:
                # Homogeneous Guardrail: HierPess-MBRL (with CV-NLL selected C_use) vs NaiveBoot-MOBILE (same beta)
                for arm_nm, mdl_use, tw_a in [
                    ("HierPess-MBRL", seg_ens, tw_use),
                    ("NaiveBoot-MOBILE", naive_ens, np.full((len(data["obs"]), C_use), 1.0 / C_use)),
                ]:
                    act, cri, meta = train_hierpess_or_baseline_arm(
                        arm_name=arm_nm, model=mdl_use, data=data, trans_weights=tw_a,
                        env_key=task, device=device, seed=seed, grad_steps=grad_steps, beta_in=beta_in,
                    )
                    arms_out[arm_nm] = _eval_and_pack(arm_nm, act, cri, mdl_use, meta)
            else:
                # 1. Tuned-beta NaiveBoot MOBILE (full sweep over BETA_SWEEP!)
                nb_sweep = {}
                for b_val in BETA_SWEEP:
                    act, cri, meta = train_hierpess_or_baseline_arm(
                        arm_name="NaiveBoot-MOBILE", model=naive_ens, data=data,
                        trans_weights=np.full((len(data["obs"]), C_use), 1.0 / C_use),
                        env_key=task, device=device, seed=seed, grad_steps=grad_steps, beta_in=b_val,
                    )
                    nb_sweep[f"beta_{b_val}"] = _eval_and_pack(f"NaiveBoot(b={b_val})", act, cri, naive_ens, meta)
                best_nb_k = max(nb_sweep.keys(), key=lambda k: nb_sweep[k]["zero_shot"]["cvar20_return"])
                sweeps_out["NaiveBoot-MOBILE"] = nb_sweep
                arms_out["Tuned-NaiveBoot-MOBILE"] = {**nb_sweep[best_nb_k], "best_beta_key": best_nb_k}

                # 2. Tuned-beta TrajEM MOBILE (full sweep over BETA_SWEEP — Hard Gate #1!)
                em_sweep = {}
                for b_val in BETA_SWEEP:
                    act, cri, meta = train_hierpess_or_baseline_arm(
                        arm_name="TrajEM-MOBILE", model=seg_ens, data=data, trans_weights=tw_use,
                        env_key=task, device=device, seed=seed, grad_steps=grad_steps, beta_in=b_val,
                    )
                    em_sweep[f"beta_{b_val}"] = _eval_and_pack(f"TrajEM-MOB(b={b_val})", act, cri, seg_ens, meta)
                best_em_k = max(em_sweep.keys(), key=lambda k: em_sweep[k]["zero_shot"]["cvar20_return"])
                sweeps_out["TrajEM-MOBILE"] = em_sweep
                arms_out["Tuned-TrajEM-MOBILE"] = {**em_sweep[best_em_k], "best_beta_key": best_em_k}

                # 3. History-K4 Asymmetric MOBILE (0 EM, 0 BIC — Hard Gate #2a!)
                act_m, act_h, cri_h, meta_h = train_history_k4_asymmetric_mobile(
                    data=data, M_models=C_use * B_use, K_critic_heads=C_use, env_key=task,
                    device=device, seed=seed, K_hist=4, ens_epochs=ens_epochs,
                    grad_steps=grad_steps, beta=1.0, prior_scale=prior_scale,
                )
                arms_out["History-K4-Asym-MOBILE"] = _eval_and_pack(
                    "History-K4-Asym-MOBILE", act_m, cri_h, None, meta_h, act_h=act_h
                )

                # 4. TrajEM + Within-RND (0 B-layer nesting — Hard Gate #2b!)
                rnd_sweep = {}
                for br in RND_BETA_SWEEP:
                    act, cri, meta = train_hierpess_or_baseline_arm(
                        arm_name="TrajEM-Within-RND", model=seg_ens, data=data, trans_weights=tw_use,
                        env_key=task, device=device, seed=seed, rnd_model=rnd_mod,
                        grad_steps=grad_steps, beta_in=br,
                    )
                    rnd_sweep[f"beta_{br}"] = _eval_and_pack(f"Within-RND(b={br})", act, cri, seg_ens, meta)
                best_rnd_k = max(rnd_sweep.keys(), key=lambda k: rnd_sweep[k]["zero_shot"]["cvar20_return"])
                sweeps_out["TrajEM-Within-RND"] = rnd_sweep
                arms_out["TrajEM-Within-RND"] = {**rnd_sweep[best_rnd_k], "best_beta_key": best_rnd_k}

                # 5. Context-Cond FiLM MOBILE (Theorem 2 strong FiLM steelman — Hard Gate #2c!)
                act, cri, meta = train_hierpess_or_baseline_arm(
                    arm_name="ContextCond-FiLM-MOBILE", model=ctx_ens, data=data, trans_weights=tw_use,
                    env_key=task, device=device, seed=seed, grad_steps=grad_steps, beta_in=beta_in,
                )
                arms_out["ContextCond-FiLM-MOBILE"] = _eval_and_pack("ContextCond-FiLM-MOBILE", act, cri, ctx_ens, meta)

                # 6. Shared-Q Within-MOBILE
                act, cri, meta = train_hierpess_or_baseline_arm(
                    arm_name="SharedQ-Within-MOBILE", model=seg_ens, data=data, trans_weights=tw_use,
                    env_key=task, device=device, seed=seed, grad_steps=grad_steps, beta_in=beta_in,
                )
                arms_out["SharedQ-Within-MOBILE"] = _eval_and_pack("SharedQ-Within-MOBILE", act, cri, seg_ens, meta)

                # 7. HierPess-MBRL (Raw Std_b) & HierPess-ScaleNorm (Patch #1 IQR scale-norm comparison!)
                for hp_name in ("HierPess-MBRL", "HierPess-ScaleNorm"):
                    act, cri, meta = train_hierpess_or_baseline_arm(
                        arm_name=hp_name, model=seg_ens, data=data, trans_weights=tw_use,
                        env_key=task, device=device, seed=seed, grad_steps=grad_steps, beta_in=beta_in,
                    )
                    arms_out[hp_name] = _eval_and_pack(hp_name, act, cri, seg_ens, meta)

            seed_rec["arms"] = arms_out
            seed_rec["beta_sweeps"] = sweeps_out

        seed_rec["seed_wall_s"] = round(time.time() - t_s, 2)
        per_seed[str(seed)] = seed_rec

    # Aggregate across seeds
    duel_agg: dict[str, Any] = {}
    if phase == "duel":
        present = list(per_seed[str(seeds[0])].get("arms", {}).keys())
        for arm in present:
            vals = [per_seed[str(s)]["arms"][arm] for s in seeds if arm in per_seed[str(s)].get("arms", {})]
            duel_agg[arm] = {
                "zs_cvar20_mean": round(float(np.mean([v["zero_shot"]["cvar20_return"] for v in vals])), 2),
                "zs_cvar20_std": round(float(np.std([v["zero_shot"]["cvar20_return"] for v in vals])), 2),
                "zs_in_hull_cvar20_mean": round(float(np.mean([v["zero_shot"]["in_hull_cvar20"] for v in vals])), 2) if vals[0]["zero_shot"]["in_hull_cvar20"] is not None else None,
                "zs_out_hull_cvar20_mean": round(float(np.mean([v["zero_shot"]["out_hull_cvar20"] for v in vals])), 2) if vals[0]["zero_shot"]["out_hull_cvar20"] is not None else None,
                "zs_mean_mean": round(float(np.mean([v["zero_shot"]["mean_return"] for v in vals])), 2),
                "ob_cvar20_mean": round(float(np.mean([v["online_bayes"]["cvar20_return"] for v in vals])), 2),
                "ob_mean_mean": round(float(np.mean([v["online_bayes"]["mean_return"] for v in vals])), 2),
                "pred_V_s0_mean": round(float(np.mean([v["pred_V_s0"] for v in vals])), 2),
                "true_G0_mean": round(float(np.mean([v["zero_shot"]["mean_true_disc_G0"] for v in vals])), 2),
                "abs_Vhat_minus_Vtrue_mean": round(float(np.mean([v["abs_Vhat_minus_Vtrue"] for v in vals])), 2),
            }

    anova_agg: dict[str, Any] = {}
    if not is_hom:
        auds = [per_seed[str(s)]["anova_and_ood_audit"] for s in seeds if per_seed[str(s)].get("anova_and_ood_audit")]
        if auds:
            akeys = list(auds[0]["within_regime_ood_auroc"].keys())
            anova_agg["within_regime_ood_auroc_mean"] = {
                k: {
                    "action_ood_auroc": round(float(np.mean([a["within_regime_ood_auroc"][k]["action_ood_auroc_mean"] for a in auds])), 4),
                    "cross_regime_ood_auroc": round(float(np.mean([a["within_regime_ood_auroc"][k]["cross_regime_ood_auroc_mean"] for a in auds])), 4),
                }
                for k in akeys
            }
            anova_agg["anova_identity_max_err"] = max(a["three_way_anova"]["segregated_cb_insupport"]["anova_identity_max_err"] for a in auds)

    return {
        "task": task,
        "env_id": env_id,
        "subtrack": subtrack,
        "phase": phase,
        "seeds": seeds,
        "arm_parity": parity_receipt,
        "eval_seeds_sha": eval_seeds_sha,
        "test_regimes_sha": fingerprint_regimes(test_regimes),
        "dataset_meta": data_meta,
        "anova_aggregate": anova_agg,
        "duel_aggregate": duel_agg,
        "per_seed": per_seed,
        "benchmark_wall_s": round(time.time() - t_b, 2),
    }


def evaluate_beheading_gates(results: dict[str, Any]) -> dict[str, Any]:
    """Automatically evaluate External Review Patch #5 Hard Beheading Gates."""
    gates: dict[str, Any] = {}

    def _rel_gain_pct(ours: float, base: float) -> float:
        return round(100.0 * (ours - base) / max(abs(base), 1.0), 2)

    for bkey in ("halfcheetah:discrete", "halfcheetah:confounded"):
        if bkey not in results or not results[bkey].get("duel_aggregate"):
            continue
        agg = results[bkey]["duel_aggregate"]
        ours_raw = agg["HierPess-MBRL"]["zs_cvar20_mean"]
        ours_sn = agg["HierPess-ScaleNorm"]["zs_cvar20_mean"]
        ours_best = max(ours_raw, ours_sn)
        ours_name = "HierPess-MBRL" if ours_raw >= ours_sn else "HierPess-ScaleNorm"

        g_b: dict[str, Any] = {
            "ours_arm": ours_name,
            "ours_zs_cvar20": ours_best,
            "vs_Tuned_TrajEM_pct": _rel_gain_pct(ours_best, agg["Tuned-TrajEM-MOBILE"]["zs_cvar20_mean"]),
            "vs_Tuned_NaiveBoot_pct": _rel_gain_pct(ours_best, agg["Tuned-NaiveBoot-MOBILE"]["zs_cvar20_mean"]),
            "vs_HistoryK4_pct": _rel_gain_pct(ours_best, agg["History-K4-Asym-MOBILE"]["zs_cvar20_mean"]),
            "vs_WithinRND_pct": _rel_gain_pct(ours_best, agg["TrajEM-Within-RND"]["zs_cvar20_mean"]),
            "vs_ContextFiLM_pct": _rel_gain_pct(ours_best, agg["ContextCond-FiLM-MOBILE"]["zs_cvar20_mean"]),
            "vs_SharedQ_pct": _rel_gain_pct(ours_best, agg["SharedQ-Within-MOBILE"]["zs_cvar20_mean"]),
        }
        g_b["gate1_beats_tuned_trajem_gt5pct"] = bool(g_b["vs_Tuned_TrajEM_pct"] > 5.0)
        g_b["gate2a_beats_historyk4_ge8pct"] = bool(g_b["vs_HistoryK4_pct"] >= 8.0)
        g_b["gate2b_beats_withinrnd_ge8pct"] = bool(g_b["vs_WithinRND_pct"] >= 8.0)
        if bkey == "halfcheetah:confounded":
            au = results[bkey]["anova_aggregate"].get("within_regime_ood_auroc_mean", {})
            hp_auc = au.get("HierPess_segregated_within", {}).get("cross_regime_ood_auroc", 0.0)
            fl_auc = au.get("ContextCond_FiLM_within", {}).get("cross_regime_ood_auroc", 0.0)
            g_b["cross_regime_ood_auroc_gap_vs_FiLM"] = round(hp_auc - fl_auc, 4)
            g_b["gate2c_confounded_beats_FiLM_cvar8pct_and_auc006"] = bool(
                g_b["vs_ContextFiLM_pct"] >= 8.0 and (hp_auc - fl_auc) >= 0.06
            )
        gates[bkey] = g_b

    if "hopper:medium_expert_hom" in results and results["hopper:medium_expert_hom"].get("duel_aggregate"):
        agg_h = results["hopper:medium_expert_hom"]["duel_aggregate"]
        hp_h = agg_h["HierPess-MBRL"]["zs_mean_mean"]
        nb_h = agg_h["NaiveBoot-MOBILE"]["zs_mean_mean"]
        deg_pct = _rel_gain_pct(hp_h, nb_h)
        collapsed_all = all(
            v["cv_nll_guard"]["homogeneity_collapsed_to_C1"]
            for v in results["hopper:medium_expert_hom"]["per_seed"].values()
        )
        gates["hopper:medium_expert_hom"] = {
            "all_seeds_collapsed_C1": collapsed_all,
            "HierPess_mean": hp_h,
            "NaiveBoot_mean": nb_h,
            "delta_pct": deg_pct,
            "gate3_guardrail_deg_le2pct": bool(deg_pct >= -2.0),
        }
    return gates


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["data", "anova", "duel"], required=True)
    ap.add_argument("--benchmarks", type=str, nargs="+", default=[
        "halfcheetah:discrete",
        "halfcheetah:confounded",
        "hopper:medium_expert_hom",
    ])
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--C", type=int, default=4)
    ap.add_argument("--B", type=int, default=5)
    ap.add_argument("--beta-in", type=float, default=1.5)
    ap.add_argument("--grad-steps", type=int, default=20000)
    ap.add_argument("--ens-epochs", type=int, default=80)
    ap.add_argument("--prior-scale", type=float, default=0.25)
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--eval-n-seeds", type=int, default=5)
    ap.add_argument("--cv-delta-min", type=float, default=0.15)
    args = ap.parse_args()

    t0 = time.time()
    fp32_info = th.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AR104-05 Stage-0a-Lite] phase={args.phase} device={device} fp32={fp32_info}")

    data_dir = Path(args.data_dir)
    pairs = [(x.split(":")[0].strip().lower(), x.split(":")[1].strip().lower()) for x in args.benchmarks]

    payload: dict[str, Any] = {
        "experiment": "AR104-05_hierpess_mbrl_stage0a_lite",
        "phase": args.phase,
        "external_review_patches_applied": ["P0_1_prop1_kmc5_iqr_unbiasedmve_wcut", "P0_2_5fold_cvnll_hom_me", "P0_3_tunedbeta_histk4_rnd_film", "P0_4_tempered_infogate_hull_split", "P0_5_stage0a_lite_beheading"],
        "fp32_hardware": fp32_info,
        "seeds": args.seeds,
        "config": {
            "C": args.C,
            "B": args.B,
            "beta_in": args.beta_in,
            "beta_sweep": BETA_SWEEP,
            "rnd_beta_sweep": RND_BETA_SWEEP,
            "grad_steps": args.grad_steps,
            "ens_epochs": args.ens_epochs,
            "prior_scale": args.prior_scale,
            "overlap": args.overlap,
            "cv_delta_min": args.cv_delta_min,
        },
        "results": {},
    }

    if args.phase == "data":
        for task, subtrack in pairs:
            _, _, meta = build_or_load_dataset(task, subtrack, data_dir, device, overlap=args.overlap)
            payload["results"][f"{task}:{subtrack}"] = meta
    else:
        for task, subtrack in pairs:
            key = f"{task}:{subtrack}"
            payload["results"][key] = run_benchmark_lite(
                task=task, subtrack=subtrack, phase=args.phase, data_dir=data_dir,
                device=device, seeds=args.seeds, C_target=args.C, B_boot=args.B,
                beta_in=args.beta_in, grad_steps=args.grad_steps, ens_epochs=args.ens_epochs,
                prior_scale=args.prior_scale, overlap=args.overlap,
                eval_n_seeds=args.eval_n_seeds, cv_delta_min=args.cv_delta_min,
            )
            # Incremental save after every benchmark so partial results survive any interruption!
            if args.phase == "duel":
                payload["beheading_gates"] = evaluate_beheading_gates(payload["results"])
            payload["total_wall_s"] = round(time.time() - t0, 2)
            th.atomic_write_json_no_bom(args.out, payload)

    if args.phase == "duel":
        payload["beheading_gates"] = evaluate_beheading_gates(payload["results"])
        print("\n================ HARD BEHEADING GATES ================")
        print(json.dumps(payload["beheading_gates"], indent=2))

    payload["total_wall_s"] = round(time.time() - t0, 2)
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"\nSAVED {args.out} sha256={sha} total_wall_s={payload['total_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
