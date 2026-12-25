#!/usr/bin/env python3
"""
AR104-01 (KernelOp-WM) Formal 3-Seed Stage-0a Microscope + Stage-0b Full Multi-Arm Duel Runner.

Executes one task per physical GPU (strict G12 same-physical-GPU parity across all arms!) on
probe_seeds=[101, 102, 103] (strictly disjoint from holdout_seeds=[201..205]), strict torch.float32
(allow_tf32=False), with ALL 4 External Blank Review P0/P1 fixes applied:
  1. Hard controls: Risk-Neutral Inner Product (lambda_var=0, lambda_ood=0), 512D Matched-Dim
     Nonlinear-Action Point WM (point_wm_512), Cholesky-QR Bilinear WM, K-JEPA Point Rollout,
     and 5-Member Probabilistic Ensemble with identical batched differentiable planner (both
     matched-wallclock and matched-iters).
  2. Strict Markovian per-step i.i.d. stochastic dynamics (full state observed; identical physics
     kernel between training collection and evaluation); RFF coarse scale <= 1.40; full ||mu||^2
     quantile + r>1 exploitation (quad vs linquad barrier) + OOD spectral contraction diagnostics.
  3. Scheme A short-horizon OGBench manipulation + unwrapped-angle DMControl goal-reaching
     (reacher-easy, IK err < 1e-4, Oracle PD 100%) + DMControl reward-driven (acrobot-swingup)
     with full-state deterministic guardrails.
  4. No fabricated lambda_var=-0.5 on reward-driven DMControl tasks (P1 fix #4).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import tier1_harness
from envs_ar104 import (
    DMCAcrobotRewardEnv,
    DMCReacherGoalEnv,
    OGBenchCubeShortHorizonEnv,
    collect_markov_dataset,
)
from models_ar104 import (
    BilinearWM,
    DifferentiableMPCPlanner,
    Ensemble5WM,
    KJEPAPointWM,
    KernelOpWM,
    PointWM512,
)
from run_stage0a_microscope import (
    HOLDOUT_SEEDS,
    PROBE_SEEDS,
    RFF_SIGMAS,
    make_env,
    make_score_fn,
    norm_obs_tensor,
    probe_multistep_mmd_drift,
    probe_ood_action_detection,
    train_world_model,
    verify_t0_and_fingerprints,
)


def make_score_fn_v2(
    arm_type: str,
    model: torch.nn.Module,
    obs_t: torch.Tensor,
    goal_t: torch.Tensor | None,
    task_type: str,
    lambda_var: float = 0.0,
    lambda_ood: float = 0.0,
    ood_barrier_mode: str = "linquad",
    ens_lambda_var: float = 0.10,
):
    """
    Identical to make_score_fn except Ensemble5WM uses clean mean-trajectory rollout per member
    (sample_noise=None) across all M=5 independent members so epistemic disagreement var_m(sim)
    and aleatoric predicted variance are evaluated without random 64D unit-sphere corruption (G8 fix).
    """
    if arm_type != "ensemble5":
        return make_score_fn(
            arm_type=arm_type,
            model=model,
            obs_t=obs_t,
            goal_t=goal_t,
            task_type=task_type,
            lambda_var=lambda_var,
            lambda_ood=lambda_ood,
            ood_barrier_mode=ood_barrier_mode,
        )

    with torch.no_grad():
        z0 = model.encode(obs_t, use_ema=False)
        zg = model.encode(goal_t, use_ema=True) if goal_t is not None else None

    def score_fn(actions: torch.Tensor):
        K, H, _ = actions.shape
        zs, vars_m = model.rollout_ensemble(z0.expand(K, -1), actions, sample_noise=None)
        w = torch.full((H,), 0.3 / max(1, H - 1), device=actions.device, dtype=torch.float32)
        w[-1] = 0.7 if H > 1 else 1.0
        if task_type == "goal":
            sims = (zs * zg.view(1, 1, 1, -1)).sum(dim=-1)  # (M, K, H)
            mean_sim = sims.mean(dim=0)
            epist_var = sims.var(dim=0, unbiased=False)
            aleat_var = vars_m.mean(dim=0).mean(dim=-1)
            var_pen = epist_var + 0.1 * aleat_var
            step_scores = mean_sim - ens_lambda_var * var_pen
        else:
            M = zs.shape[0]
            rs = model.rew(zs.reshape(M, K * H, -1)).view(M, K, H)
            mean_r = rs.mean(dim=0)
            epist_var = rs.var(dim=0, unbiased=False)
            aleat_var = vars_m.mean(dim=0).mean(dim=-1)
            var_pen = epist_var + 0.1 * aleat_var
            step_scores = mean_r - ens_lambda_var * var_pen
        return (step_scores * w.unsqueeze(0)).sum(dim=-1), {"terminal_norm_sq": var_pen[:, -1]}

    return score_fn


def eval_closed_loop_v2(
    task_name: str,
    regime: str,
    task_type: str,
    arm_type: str,
    model: torch.nn.Module,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    ep_specs: list[dict[str, Any]],
    plan_horizon: int,
    num_candidates: int,
    num_iters: int,
    device: torch.device,
    lambda_var: float = 0.0,
    lambda_ood: float = 0.0,
    ood_barrier_mode: str = "linquad",
    ens_lambda_var: float = 0.10,
) -> dict[str, Any]:
    env = make_env(task_name, regime)
    planner = DifferentiableMPCPlanner(
        action_dim=env.action_dim,
        horizon=plan_horizon,
        num_candidates=num_candidates,
        num_iters=num_iters,
        lr=0.18,
        device=device,
    )
    records = []
    all_term_nsq, all_plan_ms, all_act_norms = [], [], []
    all_slip_rates, all_contact_rates, all_cube_disps = [], [], []
    total_nan_guards = 0

    for sp in ep_specs:
        ep_seed = int(sp["ep_seed"])
        obs, info = env.reset(seed=ep_seed)
        goal_obs = info.get("goal", None)
        goal_t = norm_obs_tensor(goal_obs, obs_mean, obs_std).unsqueeze(0) if goal_obs is not None else None
        planner.reset()
        plan_rng = np.random.default_rng(ep_seed * 31 + 7)
        step_rng = np.random.default_rng(ep_seed * 97 + 13)

        ep_rew = 0.0
        ep_success_any_last = False
        ep_final_dist = 999.0
        ep_slips = 0
        ep_contacts = 0
        ep_max_disp = 0.0
        ep_ms, ep_nsq, ep_anorms = [], [], []

        for t in range(env.max_steps):
            obs_t = norm_obs_tensor(obs, obs_mean, obs_std).unsqueeze(0)
            score_fn = make_score_fn_v2(
                arm_type=arm_type,
                model=model,
                obs_t=obs_t,
                goal_t=goal_t,
                task_type=task_type,
                lambda_var=lambda_var,
                lambda_ood=lambda_ood,
                ood_barrier_mode=ood_barrier_mode,
                ens_lambda_var=ens_lambda_var,
            )
            act, aux = planner.plan(score_fn, plan_rng)
            total_nan_guards += int(aux.get("nan_guards", 0))
            obs, rew, done, step_info = env.step(act, rng=step_rng)
            ep_rew += float(rew)
            ep_ms.append(aux["plan_ms"])
            ep_nsq.append(aux.get("terminal_norm_sq", 1.0))
            ep_anorms.append(float(step_info.get("action_norm", np.linalg.norm(act))))
            if step_info.get("slipped", False):
                ep_slips += 1
            if step_info.get("in_contact", False):
                ep_contacts += 1
            if "cube_disp" in step_info:
                ep_max_disp = max(ep_max_disp, float(step_info["cube_disp"]))
            if "dist" in step_info:
                ep_final_dist = float(step_info["dist"])
            if t >= env.max_steps - 10 and step_info.get("success", False):
                ep_success_any_last = True
            if done:
                break

        if task_type == "goal":
            ep_success = bool(ep_success_any_last or (ep_final_dist < (0.05 if task_name == "dmc_reacher" else 0.045)))
        else:
            ep_success = bool(ep_rew >= 15.0)

        all_term_nsq.extend(ep_nsq)
        all_plan_ms.extend(ep_ms)
        all_act_norms.extend(ep_anorms)
        all_slip_rates.append(ep_slips / float(env.max_steps))
        all_contact_rates.append(ep_contacts / float(env.max_steps))
        all_cube_disps.append(ep_max_disp)

        records.append(
            {
                "ep_key": sp["ep_key"],
                "task": f"{task_name}_{regime}",
                "train_seed": sp["train_seed"],
                "init_state_idx": sp["init_state_idx"],
                "success": bool(ep_success),
                "return": round(float(ep_rew), 4),
                "final_dist": round(float(ep_final_dist), 5) if task_type == "goal" else None,
                "mean_action_norm": round(float(np.mean(ep_anorms)), 4),
                "slip_rate": round(ep_slips / float(env.max_steps), 4),
                "contact_rate": round(ep_contacts / float(env.max_steps), 4),
                "max_cube_disp": round(float(ep_max_disp), 4),
                "mean_terminal_norm_sq": round(float(np.mean(ep_nsq)), 4),
            }
        )

    nsq_arr = np.asarray(all_term_nsq, dtype=np.float64)
    return {
        "n_episodes": len(records),
        "sr_pct": round(100.0 * float(np.mean([r["success"] for r in records])), 2),
        "mean_return": round(float(np.mean([r["return"] for r in records])), 4),
        "mean_final_dist": round(float(np.mean([r["final_dist"] for r in records])), 5) if task_type == "goal" else None,
        "mean_plan_ms_per_step": round(float(np.mean(all_plan_ms)), 3),
        "mean_action_norm": round(float(np.mean(all_act_norms)), 4),
        "mean_slip_rate": round(float(np.mean(all_slip_rates)), 4),
        "mean_contact_rate": round(float(np.mean(all_contact_rates)), 4),
        "mean_max_cube_disp": round(float(np.mean(all_cube_disps)), 4),
        "total_nan_guards": int(total_nan_guards),
        "planned_terminal_norm_sq": {
            "mean": round(float(np.mean(nsq_arr)), 4),
            "std": round(float(np.std(nsq_arr)), 4),
            "min": round(float(np.min(nsq_arr)), 4),
            "p10": round(float(np.quantile(nsq_arr, 0.10)), 4),
            "p50": round(float(np.quantile(nsq_arr, 0.50)), 4),
            "p90": round(float(np.quantile(nsq_arr, 0.90)), 4),
            "max": round(float(np.max(nsq_arr)), 4),
            "frac_gt_1": round(float(np.mean(nsq_arr > 1.0)), 4),
            "frac_gt_105": round(float(np.mean(nsq_arr > 1.05)), 4),
            "frac_lt_05": round(float(np.mean(nsq_arr < 0.5)), 4),
        },
        "episodes": records,
    }


def summarize_acc(ep_list: list[dict[str, Any]], stat_list: list[dict[str, Any]]) -> dict[str, Any]:
    sr = 100.0 * float(np.mean([e["success"] for e in ep_list]))
    ret = float(np.mean([e["return"] for e in ep_list]))
    ret_std = float(np.std([e["return"] for e in ep_list], ddof=1)) if len(ep_list) > 1 else 0.0
    dists = [e["final_dist"] for e in ep_list if e["final_dist"] is not None]
    seed_srs = []
    for s in sorted({e["train_seed"] for e in ep_list}):
        sub = [e["success"] for e in ep_list if e["train_seed"] == s]
        seed_srs.append(round(100.0 * float(np.mean(sub)), 2))
    return {
        "n": len(ep_list),
        "unique_init_states": len({(e["task"], e["init_state_idx"]) for e in ep_list}),
        "sr_pct": round(sr, 2),
        "seed_srs_pct": seed_srs,
        "seed_std_pp": round(float(np.std(seed_srs, ddof=1)) if len(seed_srs) > 1 else 0.0, 2),
        "mean_return": round(ret, 4),
        "std_return": round(ret_std, 4),
        "mean_final_dist": round(float(np.mean(dists)), 5) if dists else None,
        "mean_plan_ms": round(float(np.mean([s["mean_plan_ms_per_step"] for s in stat_list])), 3),
        "mean_action_norm": round(float(np.mean([s["mean_action_norm"] for s in stat_list])), 4),
        "mean_slip_rate": round(float(np.mean([s["mean_slip_rate"] for s in stat_list])), 4),
        "mean_contact_rate": round(float(np.mean([s["mean_contact_rate"] for s in stat_list])), 4),
        "mean_max_cube_disp": round(float(np.mean([s["mean_max_cube_disp"] for s in stat_list])), 4),
        "total_nan_guards": int(sum(s.get("total_nan_guards", 0) for s in stat_list)),
        "terminal_norm_sq": {
            "mean": round(float(np.mean([s["planned_terminal_norm_sq"]["mean"] for s in stat_list])), 4),
            "p50": round(float(np.mean([s["planned_terminal_norm_sq"]["p50"] for s in stat_list])), 4),
            "p90": round(float(np.mean([s["planned_terminal_norm_sq"]["p90"] for s in stat_list])), 4),
            "max": round(float(np.max([s["planned_terminal_norm_sq"]["max"] for s in stat_list])), 4),
            "frac_gt_1": round(float(np.mean([s["planned_terminal_norm_sq"]["frac_gt_1"] for s in stat_list])), 4),
            "frac_gt_105": round(float(np.mean([s["planned_terminal_norm_sq"]["frac_gt_105"] for s in stat_list])), 4),
            "frac_lt_05": round(float(np.mean([s["planned_terminal_norm_sq"]["frac_lt_05"] for s in stat_list])), 4),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["dmc_reacher", "ogbench_cube_single", "dmc_acrobot"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-steps", type=int, default=800)
    ap.add_argument("--eval-eps-per-seed", type=int, default=10)
    ap.add_argument("--plan-candidates", type=int, default=20)
    ap.add_argument("--plan-iters", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=PROBE_SEEDS)
    args = ap.parse_args()

    fp_info = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Formal Stage-0a/0b MUST run on CUDA GPU!"

    task_meta = {
        "dmc_reacher": {"task_type": "goal", "plan_horizon": 12, "train_horizon": 10, "collect_eps": 450, "kind": "reacher"},
        "ogbench_cube_single": {"task_type": "goal", "plan_horizon": 15, "train_horizon": 10, "collect_eps": 450, "kind": "cube"},
        "dmc_acrobot": {"task_type": "reward", "plan_horizon": 12, "train_horizon": 10, "collect_eps": 350, "kind": "acrobot"},
    }[args.task]

    tname = args.task
    ttype = task_meta["task_type"]
    H_plan = task_meta["plan_horizon"]
    H_tr = task_meta["train_horizon"]
    use_rew = ttype == "reward"

    t_global = time.perf_counter()

    # RFF unit-norm assertion
    rff_test = KernelOpWM(obs_dim=6, action_dim=2, sigmas=RFF_SIGMAS, seed=101).to(device)
    rff_max_err = rff_test.rff.verify_unit_norm(device)
    del rff_test

    # Hard assertions: t=0 zero leakage, disjoint fingerprints, 5-key arm parity
    t0_fp = verify_t0_and_fingerprints(tname)
    env_probe = make_env(tname, "stochastic")
    arm_cfg = {
        "action_dim": env_probe.action_dim,
        "obs_dim": env_probe.obs_dim,
        "max_steps": env_probe.max_steps,
        "action_limit": env_probe.action_limit,
        "control_hz": env_probe.control_hz,
    }
    stage0b_arm_names = [
        "bilinear_wm",
        "kjepa_point",
        "point_wm_512",
        "ensemble_5m_matched_wallclock",
        "ensemble_5m_matched_iters",
        "kernelop_risk_neutral",
        "kernelop_certified",
    ]
    if ttype == "goal":
        stage0b_arm_names.append("kernelop_naive_mmd2")
    arm_parity_receipt = tier1_harness.assert_arm_parity({a: dict(arm_cfg) for a in stage0b_arm_names})

    print(f"=== FORMAL STAGE-0A/0B: {tname} ({ttype}) on {fp_info['gpu_name']} ===", flush=True)
    ds_stoch = collect_markov_dataset(
        lambda: make_env(tname, "stochastic"),
        num_episodes=task_meta["collect_eps"],
        seed_offset=50000,
        task_kind=task_meta["kind"],
    )
    ds_det = collect_markov_dataset(
        lambda: make_env(tname, "deterministic"),
        num_episodes=task_meta["collect_eps"],
        seed_offset=60000,
        task_kind=task_meta["kind"],
    )

    specs_all = tier1_harness.make_crn_episode_specs(
        tasks=[tname],
        seeds=list(args.seeds),
        episodes_per_task_seed=args.eval_eps_per_seed,
        base_offset=100_000,
    )

    obs_mean_s = torch.tensor(ds_stoch["obs_mean"], device=device, dtype=torch.float32)
    obs_std_s = torch.tensor(ds_stoch["obs_std"], device=device, dtype=torch.float32)
    obs_mean_d = torch.tensor(ds_det["obs_mean"], device=device, dtype=torch.float32)
    obs_std_d = torch.tensor(ds_det["obs_std"], device=device, dtype=torch.float32)

    # Full univariate scan (Stage-0a Probe 2) + exact Stage-0b canonical arms
    lambda_scan_grid = (
        [
            ("kernelop_naive_mmd2", -0.5, 0.0, "quad"),
            ("kernelop_risk_neutral", 0.0, 0.0, "linquad"),
            ("scan_disp_lv0.1_lo0.0", 0.10, 0.0, "linquad"),
            ("scan_disp_lv0.25_lo0.0", 0.25, 0.0, "linquad"),
            ("scan_disp_lv0.5_lo0.0", 0.50, 0.0, "linquad"),
            ("scan_cert_quad_lv0.25_lo1.0", 0.25, 1.0, "quad"),
            ("kernelop_certified", 0.25, 1.0, "linquad"),
        ]
        if ttype == "goal"
        else [
            ("kernelop_risk_neutral", 0.0, 0.0, "linquad"),
            ("scan_disp_lv0.1_lo0.0", 0.10, 0.0, "linquad"),
            ("scan_disp_lv0.25_lo0.0", 0.25, 0.0, "linquad"),
            ("kernelop_certified", 0.25, 1.0, "linquad"),
        ]
    )

    scan_eps: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _, _ in lambda_scan_grid}
    scan_stats: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _, _ in lambda_scan_grid}

    base_eps: dict[str, list[dict[str, Any]]] = {
        "bilinear_wm": [],
        "kjepa_point": [],
        "point_wm_512": [],
        "ensemble_5m_matched_wallclock": [],
        "ensemble_5m_matched_iters": [],
    }
    base_stats: dict[str, list[dict[str, Any]]] = {k: [] for k in base_eps}

    det_eps: dict[str, list[dict[str, Any]]] = {"bilinear_wm": [], "kernelop_risk_neutral": [], "kernelop_certified": []}
    det_stats: dict[str, list[dict[str, Any]]] = {k: [] for k in det_eps}

    per_seed_mmd, per_seed_ood = [], []
    train_logs: dict[str, Any] = {}

    for tr_seed in args.seeds:
        seed_specs = [sp for sp in specs_all if sp["train_seed"] == tr_seed]
        print(f"  [{tname}] Seed {tr_seed}: training 5 models (stochastic)...", flush=True)
        kop = KernelOpWM(env_probe.obs_dim, env_probe.action_dim, sigmas=RFF_SIGMAS, seed=tr_seed, use_reward_head=use_rew)
        bilin = BilinearWM(env_probe.obs_dim, env_probe.action_dim, use_reward_head=use_rew)
        kjepa = KJEPAPointWM(env_probe.obs_dim, env_probe.action_dim, sigmas=RFF_SIGMAS, seed=tr_seed, use_reward_head=use_rew)
        pt512 = PointWM512(env_probe.obs_dim, env_probe.action_dim, use_reward_head=use_rew)
        ens5 = Ensemble5WM(env_probe.obs_dim, env_probe.action_dim, use_reward_head=use_rew)

        tl = {
            "kernelop": train_world_model(kop, ds_stoch, args.train_steps, H_tr, 128, 1e-3, device, tr_seed, use_rew),
            "bilinear": train_world_model(bilin, ds_stoch, args.train_steps, H_tr, 128, 1e-3, device, tr_seed, use_rew),
            "kjepa": train_world_model(kjepa, ds_stoch, args.train_steps, H_tr, 128, 1e-3, device, tr_seed, use_rew),
            "point512": train_world_model(pt512, ds_stoch, args.train_steps, H_tr, 128, 1e-3, device, tr_seed, use_rew),
            "ensemble5": train_world_model(ens5, ds_stoch, args.train_steps, H_tr, 128, 1e-3, device, tr_seed, use_rew),
        }
        train_logs[str(tr_seed)] = tl
        print(f"    Train done: { {k: (v['train_sec'], v['total_loss']) for k, v in tl.items()} }", flush=True)

        # Probes 1 & 3
        per_seed_mmd.append(probe_multistep_mmd_drift(tname, {"kernelop": kop, "kjepa": kjepa, "ensemble5": ens5}, obs_mean_s, obs_std_s, tr_seed))
        per_seed_ood.append(probe_ood_action_detection(tname, kop, ens5, ds_stoch, obs_mean_s, obs_std_s, tr_seed))

        # Probe 2 + KernelOp Stage-0b arms
        for label, lv, lo, ood_mode in lambda_scan_grid:
            res = eval_closed_loop_v2(
                tname, "stochastic", ttype, "kernelop", kop, obs_mean_s, obs_std_s,
                seed_specs, H_plan, args.plan_candidates, args.plan_iters, device,
                lambda_var=lv, lambda_ood=lo, ood_barrier_mode=ood_mode,
            )
            scan_eps[label].extend(res["episodes"])
            scan_stats[label].append({k: v for k, v in res.items() if k != "episodes"})
            print(f"      {label}: SR={res['sr_pct']}% ret={res['mean_return']} ms={res['mean_plan_ms_per_step']} norm2={res['planned_terminal_norm_sq']['mean']} (>1:{res['planned_terminal_norm_sq']['frac_gt_1']})", flush=True)

        # Baselines (including Ensemble5 matched-wallclock & matched-iters!)
        wc_cands = max(8, int(round(args.plan_candidates * 0.65)))
        wc_iters = max(6, int(round(args.plan_iters * 0.70)))
        for bname, atype, mdl, kc, ni in [
            ("bilinear_wm", "bilinear", bilin, args.plan_candidates, args.plan_iters),
            ("kjepa_point", "kjepa", kjepa, args.plan_candidates, args.plan_iters),
            ("point_wm_512", "point512", pt512, args.plan_candidates, args.plan_iters),
            ("ensemble_5m_matched_wallclock", "ensemble5", ens5, wc_cands, wc_iters),
            ("ensemble_5m_matched_iters", "ensemble5", ens5, args.plan_candidates, args.plan_iters),
        ]:
            res = eval_closed_loop_v2(
                tname, "stochastic", ttype, atype, mdl, obs_mean_s, obs_std_s,
                seed_specs, H_plan, kc, ni, device,
            )
            base_eps[bname].extend(res["episodes"])
            base_stats[bname].append({k: v for k, v in res.items() if k != "episodes"})
            print(f"      {bname}: SR={res['sr_pct']}% ret={res['mean_return']} ms={res['mean_plan_ms_per_step']}", flush=True)

        # Deterministic guardrail
        kop_d = KernelOpWM(env_probe.obs_dim, env_probe.action_dim, sigmas=RFF_SIGMAS, seed=tr_seed + 50, use_reward_head=use_rew)
        bilin_d = BilinearWM(env_probe.obs_dim, env_probe.action_dim, use_reward_head=use_rew)
        train_world_model(kop_d, ds_det, args.train_steps, H_tr, 128, 1e-3, device, tr_seed + 50, use_rew)
        train_world_model(bilin_d, ds_det, args.train_steps, H_tr, 128, 1e-3, device, tr_seed + 50, use_rew)
        for dname, atype, mdl, lv, lo in [
            ("bilinear_wm", "bilinear", bilin_d, 0.0, 0.0),
            ("kernelop_risk_neutral", "kernelop", kop_d, 0.0, 0.0),
            ("kernelop_certified", "kernelop", kop_d, 0.25, 1.0),
        ]:
            res = eval_closed_loop_v2(
                tname, "deterministic", ttype, atype, mdl, obs_mean_d, obs_std_d,
                seed_specs, H_plan, args.plan_candidates, args.plan_iters, device,
                lambda_var=lv, lambda_ood=lo, ood_barrier_mode="linquad",
            )
            det_eps[dname].extend(res["episodes"])
            det_stats[dname].append({k: v for k, v in res.items() if k != "episodes"})
        print(f"      det guardrail seed {tr_seed}: bilin={det_stats['bilinear_wm'][-1]['sr_pct']}% kop0={det_stats['kernelop_risk_neutral'][-1]['sr_pct']}% kopC={det_stats['kernelop_certified'][-1]['sr_pct']}%", flush=True)

    # Aggregate Probes 1 & 3
    agg_mmd: dict[str, Any] = {
        "disp_corr_h10_mean": round(float(np.mean([d["disp_corr_h10"] for d in per_seed_mmd])), 4),
        "horizons": {
            h: {k: round(float(np.mean([d["horizons"][h][k] for d in per_seed_mmd])), 4) for k in per_seed_mmd[0]["horizons"][h]}
            for h in per_seed_mmd[0]["horizons"]
        },
    }
    agg_ood: dict[str, Any] = {}
    for ood_name in per_seed_ood[0]:
        agg_ood[ood_name] = {}
        for h_str in per_seed_ood[0][ood_name]:
            first = per_seed_ood[0][ood_name][h_str]
            agg_ood[ood_name][h_str] = {
                k: round(float(np.mean([d[ood_name][h_str][k] for d in per_seed_ood])), 4)
                for k in first
                if isinstance(first[k], (int, float))
            }
            agg_ood[ood_name][h_str]["id_norm_sq_seed0"] = first["id_norm_sq_quantiles"]
            agg_ood[ood_name][h_str]["ood_norm_sq_seed0"] = first["ood_norm_sq_quantiles"]

    # Stage-0b canonical arms dictionary (NO hidden arms, G4!)
    stage0b_episodes: dict[str, list[dict[str, Any]]] = {
        "bilinear_wm": base_eps["bilinear_wm"],
        "kjepa_point": base_eps["kjepa_point"],
        "point_wm_512": base_eps["point_wm_512"],
        "ensemble_5m_matched_wallclock": base_eps["ensemble_5m_matched_wallclock"],
        "ensemble_5m_matched_iters": base_eps["ensemble_5m_matched_iters"],
        "kernelop_risk_neutral": scan_eps["kernelop_risk_neutral"],
        "kernelop_certified": scan_eps["kernelop_certified"],
    }
    if ttype == "goal":
        stage0b_episodes["kernelop_naive_mmd2"] = scan_eps["kernelop_naive_mmd2"]

    # Statistical evaluation via tier1_harness (McNemar + clustered Bootstrap CI + Holm-p + Cold-Water 4Q)
    cw_eval = tier1_harness.evaluate_arms_and_cold_water(
        arm_episodes=stage0b_episodes,
        ours_key="kernelop_certified",
        init_or_vanilla_keys=["bilinear_wm", "kjepa_point"],
        tuned_baseline_keys=["point_wm_512", "ensemble_5m_matched_wallclock", "ensemble_5m_matched_iters"],
        veto1_keys=["kernelop_risk_neutral"] + (["kernelop_naive_mmd2"] if ttype == "goal" else []),
        cluster_key="train_seed",
    )

    stage0b_arms_summary = {
        k: summarize_acc(stage0b_episodes[k], base_stats[k] if k in base_stats else scan_stats[k])
        for k in stage0b_episodes
    }
    scan_summary = {label: summarize_acc(scan_eps[label], scan_stats[label]) for label, _, _, _ in lambda_scan_grid}
    det_summary = {k: summarize_acc(det_eps[k], det_stats[k]) for k in det_eps}

    payload = {
        "experiment_id": "AR104-01",
        "task": tname,
        "task_type": ttype,
        "fp32_info": fp_info,
        "rff_sigmas": list(RFF_SIGMAS),
        "rff_unit_norm_max_err": rff_max_err,
        "probe_seeds": list(args.seeds),
        "holdout_seeds_locked": list(HOLDOUT_SEEDS),
        "t0_and_fingerprint_receipt": t0_fp,
        "arm_parity_receipt": arm_parity_receipt,
        "train_logs": train_logs,
        "stage0a_probe1_multistep_mmd": agg_mmd,
        "stage0a_probe2_lambda_scan": scan_summary,
        "stage0a_probe3_ood_detection": agg_ood,
        "stage0b_arms": stage0b_arms_summary,
        "stage0b_eval": cw_eval,
        "deterministic_guardrail": det_summary,
        "wall_sec": round(time.perf_counter() - t_global, 2),
    }

    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"\nFORMAL_TASK_DONE | task={tname} | out={args.out} | sha256={sha[:16]} | wall_sec={payload['wall_sec']}", flush=True)
    print(cw_eval["cold_water_markdown"], flush=True)


if __name__ == "__main__":
    main()
