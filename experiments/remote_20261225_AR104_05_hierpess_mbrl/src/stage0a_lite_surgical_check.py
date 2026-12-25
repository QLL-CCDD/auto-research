#!/usr/bin/env python3
"""
AR104-05 (HierPess-MBRL) — Stage-0a-Lite Surgical Confirmation (~14 min on boden4c2-gpu0).

Runs TWO targeted checks to make the Stage-0a-Lite verdict 100% airtight within <= 2.5 GPUh:
  Part A: `halfcheetah:confounded` (seeds=[101, 102]) 5-Fold CV-NLL + 3-Way ANOVA + Within-Regime OOD AUROC
          (testing Theorem 2: segregated C x B vs FiLM Context-Cond vs 0-nesting Within-RND)
          + 1-seed (`s=101`) head-to-head RL duel at matched beta=1.0 (HierPess vs Within-RND vs ContextCond-FiLM vs NaiveBoot).
  Part B: `halfcheetah:discrete` (seeds=[101, 102]) `HierPess-MBRL` at matched beta_in in {0.5, 1.0}
          (ruling out any "locked beta_in=1.5" confound against Tuned-NaiveBoot / Within-RND!).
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

from env_and_data import build_or_load_dataset, fingerprint_regimes
from hierpess_core import (
    audit_three_way_anova_and_ood,
    eval_arm_on_regimes,
    run_cv_nll_homogeneity_guard_and_em,
    train_context_film_ensemble,
    train_hierpess_or_baseline_arm,
    train_segregated_nested_ensemble,
    train_within_cluster_rnd,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--grad-steps", type=int, default=20000)
    ap.add_argument("--ens-epochs", type=int, default=80)
    args = ap.parse_args()

    t0 = time.time()
    fp32_info = th.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    eval_seeds = [60000 + i for i in range(5)]

    out_payload: dict[str, Any] = {
        "experiment": "AR104-05_stage0a_lite_surgical_confirmation",
        "fp32_hardware": fp32_info,
        "seeds": args.seeds,
        "eval_seeds_sha": hashlib.sha256(json.dumps(eval_seeds).encode("utf-8")).hexdigest()[:16],
        "part_a_confounded_theorem2": {},
        "part_b_discrete_hierpess_beta_sweep": {},
    }

    # ------------------------------------------------------------------
    # Part A: halfcheetah:confounded (seeds=[101, 102]) Theorem 2 Audit
    # ------------------------------------------------------------------
    data_cf, test_regs_cf, meta_cf = build_or_load_dataset("halfcheetah", "confounded", data_dir, device, overlap=0.15)
    cf_per_seed: dict[str, Any] = {}
    for seed in args.seeds:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        print(f"\n=== [Part A: halfcheetah:confounded] seed={seed} ===")
        sel_C, _, guard_diag = run_cv_nll_homogeneity_guard_and_em(
            data_cf, C_target=4, device=device, seed=seed, n_folds=5, delta_min=0.15, tau_ac=10.0,
        )
        tw_ck = guard_diag.pop("_trans_weights_ck")
        seg_ens, seg_d = train_segregated_nested_ensemble(
            data_cf, C=4, B=5, trans_weights=tw_ck, device=device, seed=seed,
            mode="segregated_cb", prior_scale=0.25, epochs=args.ens_epochs,
        )
        naive_ens, naive_d = train_segregated_nested_ensemble(
            data_cf, C=4, B=5, trans_weights=np.full((len(data_cf["obs"]), 4), 0.25),
            device=device, seed=seed, mode="naive_bootstrap", prior_scale=0.25, epochs=args.ens_epochs,
        )
        ctx_ens, ctx_d = train_context_film_ensemble(
            data_cf, C=4, B=5, trans_weights=tw_ck, device=device, seed=seed,
            prior_scale=0.25, epochs=args.ens_epochs,
        )
        rnd_mod, rnd_d = train_within_cluster_rnd(data_cf, C=4, trans_weights=tw_ck, device=device, seed=seed)
        anova_aud = audit_three_way_anova_and_ood(
            data=data_cf, trans_weights=tw_ck, seg_model=seg_ens,
            ctx_model=ctx_ens, naive_model=naive_ens, rnd_model=rnd_mod,
            device=device, seed=seed,
        )
        print(f"[Conf CV-NLL s={seed}] delta_ll={guard_diag['delta_cv_ll_mean']} mass_r2={guard_diag['posthoc_mass_r2']} gain_r2={guard_diag['posthoc_gain_r2']}")
        print(f"[Conf ANOVA  s={seed}] {anova_aud['three_way_anova']['segregated_cb_insupport']}")
        print(f"[Conf AUROC  s={seed}] {anova_aud['within_regime_ood_auroc']}")

        s_rec: dict[str, Any] = {
            "cv_nll_guard": guard_diag,
            "anova_and_ood_audit": anova_aud,
        }
        # On seed 101, run matched beta=1.0 head-to-head RL duel on confounded!
        if seed == args.seeds[0]:
            rl_cf: dict[str, Any] = {}
            for arm_nm, mdl, tw_a, rnd_a, b_val in [
                ("NaiveBoot-MOBILE", naive_ens, np.full((len(data_cf["obs"]), 4), 0.25), None, 1.0),
                ("ContextCond-FiLM-MOBILE", ctx_ens, tw_ck, None, 1.0),
                ("TrajEM-Within-RND", seg_ens, tw_ck, rnd_mod, 1.0),
                ("HierPess-MBRL", seg_ens, tw_ck, None, 1.0),
            ]:
                act, cri, meta = train_hierpess_or_baseline_arm(
                    arm_name=arm_nm, model=mdl, data=data_cf, trans_weights=tw_a,
                    env_key="halfcheetah", device=device, seed=seed, rnd_model=rnd_a,
                    grad_steps=args.grad_steps, beta_in=b_val,
                )
                ev = eval_arm_on_regimes(
                    arm_name=arm_nm, actor=act, critic=cri, model=mdl, task="halfcheetah",
                    test_regimes=test_regs_cf, device=device, eval_seeds=eval_seeds, run_online_bayes=True,
                )
                rl_cf[arm_nm] = {**meta, **ev}
                zs, ob = ev["zero_shot"], ev["online_bayes"]
                print(
                    f"  [Conf s={seed} {arm_nm:24s} b={b_val}] ZS_CVaR20={zs['cvar20_return']:7.1f} "
                    f"(In={zs['in_hull_cvar20']}, Out={zs['out_hull_cvar20']}) ZS_Mean={zs['mean_return']:7.1f} "
                    f"OB_CVaR20={ob['cvar20_return']:7.1f} Vhat={meta['pred_V_s0']:7.1f} Vmin={meta['pred_V_s0_min']:8.1f}"
                )
            s_rec["rl_duel_b10"] = rl_cf
        cf_per_seed[str(seed)] = s_rec

    au_keys = list(cf_per_seed[str(args.seeds[0])]["anova_and_ood_audit"]["within_regime_ood_auroc"].keys())
    cf_auroc_agg = {
        k: {
            "action_ood_auroc": round(float(np.mean([cf_per_seed[str(s)]["anova_and_ood_audit"]["within_regime_ood_auroc"][k]["action_ood_auroc_mean"] for s in args.seeds])), 4),
            "cross_regime_ood_auroc": round(float(np.mean([cf_per_seed[str(s)]["anova_and_ood_audit"]["within_regime_ood_auroc"][k]["cross_regime_ood_auroc_mean"] for s in args.seeds])), 4),
        }
        for k in au_keys
    }
    out_payload["part_a_confounded_theorem2"] = {
        "dataset_meta": meta_cf,
        "test_regimes_sha": fingerprint_regimes(test_regs_cf),
        "auroc_2seed_mean": cf_auroc_agg,
        "theorem2_gap_HierPess_minus_FiLM_cross_regime_auroc": round(
            cf_auroc_agg["HierPess_segregated_within"]["cross_regime_ood_auroc"]
            - cf_auroc_agg["ContextCond_FiLM_within"]["cross_regime_ood_auroc"], 4
        ),
        "per_seed": cf_per_seed,
    }
    th.atomic_write_json_no_bom(args.out, out_payload)

    # ------------------------------------------------------------------
    # Part B: halfcheetah:discrete (seeds=[101, 102]) HierPess-MBRL beta in {0.5, 1.0}
    # ------------------------------------------------------------------
    data_dc, test_regs_dc, _ = build_or_load_dataset("halfcheetah", "discrete", data_dir, device)
    dc_per_seed: dict[str, Any] = {}
    for seed in args.seeds:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        print(f"\n=== [Part B: halfcheetah:discrete HierPess beta={0.5, 1.0}] seed={seed} ===")
        _, _, guard_diag = run_cv_nll_homogeneity_guard_and_em(
            data_dc, C_target=4, device=device, seed=seed, n_folds=5, delta_min=0.15, tau_ac=10.0,
        )
        tw_ck = guard_diag.pop("_trans_weights_ck")
        seg_ens, _ = train_segregated_nested_ensemble(
            data_dc, C=4, B=5, trans_weights=tw_ck, device=device, seed=seed,
            mode="segregated_cb", prior_scale=0.25, epochs=args.ens_epochs,
        )
        beta_res: dict[str, Any] = {}
        for b_val in (0.5, 1.0):
            act, cri, meta = train_hierpess_or_baseline_arm(
                arm_name="HierPess-MBRL", model=seg_ens, data=data_dc, trans_weights=tw_ck,
                env_key="halfcheetah", device=device, seed=seed,
                grad_steps=args.grad_steps, beta_in=b_val,
            )
            ev = eval_arm_on_regimes(
                arm_name="HierPess-MBRL", actor=act, critic=cri, model=seg_ens, task="halfcheetah",
                test_regimes=test_regs_dc, device=device, eval_seeds=eval_seeds, run_online_bayes=True,
            )
            beta_res[f"beta_{b_val}"] = {**meta, **ev}
            zs, ob = ev["zero_shot"], ev["online_bayes"]
            print(
                f"  [Disc s={seed} HierPess(b={b_val})] ZS_CVaR20={zs['cvar20_return']:7.1f} "
                f"(In={zs['in_hull_cvar20']}, Out={zs['out_hull_cvar20']}) ZS_Mean={zs['mean_return']:7.1f} "
                f"OB_CVaR20={ob['cvar20_return']:7.1f} Vhat={meta['pred_V_s0']:7.1f} Vmin={meta['pred_V_s0_min']:8.1f}"
            )
        dc_per_seed[str(seed)] = beta_res

    dc_agg = {}
    for bk in ("beta_0.5", "beta_1.0"):
        vals = [dc_per_seed[str(s)][bk] for s in args.seeds]
        dc_agg[bk] = {
            "zs_cvar20_mean": round(float(np.mean([v["zero_shot"]["cvar20_return"] for v in vals])), 2),
            "zs_in_hull_cvar20_mean": round(float(np.mean([v["zero_shot"]["in_hull_cvar20"] for v in vals])), 2),
            "zs_out_hull_cvar20_mean": round(float(np.mean([v["zero_shot"]["out_hull_cvar20"] for v in vals])), 2),
            "zs_mean_mean": round(float(np.mean([v["zero_shot"]["mean_return"] for v in vals])), 2),
            "ob_cvar20_mean": round(float(np.mean([v["online_bayes"]["cvar20_return"] for v in vals])), 2),
            "pred_V_s0_mean": round(float(np.mean([v["pred_V_s0"] for v in vals])), 2),
            "pred_V_s0_min_worst": round(float(min(v["pred_V_s0_min"] for v in vals)), 2),
        }
    out_payload["part_b_discrete_hierpess_beta_sweep"] = {"aggregate": dc_agg, "per_seed": dc_per_seed}
    out_payload["total_wall_s"] = round(time.time() - t0, 2)
    sha = th.atomic_write_json_no_bom(args.out, out_payload)
    print(f"\nSAVED {args.out} sha256={sha} total_wall_s={out_payload['total_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
