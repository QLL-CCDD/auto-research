#!/usr/bin/env python3
"""
AR104-09 (SensePlan-WM) — Stage-0a Part 1B:
Full Audit-#53-Patched Steelman Duel on the 2 High-Headroom Tasks Locked by Part 1A
across strictly disjoint probe_seeds=[101, 102] (zero overlap with holdout [201..205])
at matched observation budget B=10% (and explicit c_obs Pareto + G27 c_obs=0 check).

Arms (ALL on identical shared-trunk M=4 FP32 TD-MPC2 backbone, same physical GPU, 5-key parity,
strict blind-step zero o_t & r_t leakage):
  - oracle_100pct          : Upper bound (100% obs)
  - senseplan_wm           : Full Audit-#53 SensePlan-WM (Variable-Gap CLR + Burst Cold-Start +
                             ACNO Q_obs + Stop-Grad Bounded Delta_cost + Survival-Weighted Stage-2 MPPI)
  - no_sensing_frugal_mppi : Ablation (VoO_H trigger + standard omniscient MPPI)
  - horizon_max_voo1_2line : Audit #53 P0-4 minimal lookahead steelman max_{h in {0,2,4}} gamma^h VoO_1 > tau_B
  - atm_1step_budget       : Audit #53 P0-4 fair budget-matched 1-Step ATM (VoO_1 > tau_B, Delta_cost=0)
  - rolloutvar_qstd        : Holt et al. NeurIPS'23 (Q-Std > tau_B)
  - pad_1line              : 1-Line Policy Action Disagreement (Var(actor) > tau_B)
  - driftclock_dynstd      : Wang 2607.01537 family (Latent spread > tau_B)
  - periodic_k             : Krishna et al. ICLR'25 (Periodic-10 at B=10%)
  - tacos_hold             : Treven et al. NeurIPS'24 (Coupled ZOH action hold at B=10%)
  - augmented_acno         : Veto-1g Joint (a_t, m_t) binary sensing Q-head RL
  - no_gap_consistency     : Ablation (1-step only dynamics on B=10% sparse data)
  - g27_c0_senseplan       : G27 zero-cost c_obs=0 bypass non-regression check vs oracle_100pct
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

from experiments.common.tier1_harness import (
    assert_arm_parity,
    assert_zero_t0_leakage,
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)
from senseplan_tdmpc2 import (
    ActiveSensingEnvWrapper,
    DualBudgetController,
    SensePlanTDMPC2,
    SensePlanTrainer,
    SparseEpisodeBuffer,
    TDMPC2Config,
    run_episode_with_arm,
)


def calibrate_threshold_for_budget(
    env: ActiveSensingEnvWrapper,
    model: SensePlanTDMPC2,
    arm: str,
    target_budget: float,
    calib_seeds: list[int],
    c_obs_hint: float = 1.0,
) -> float:
    """
    Calibrate trigger threshold tau_B on disjoint calibration probe episodes so EVERY
    threshold-based baseline (PAD, DynStd, Q-Std, budget-matched 1-Step ATM,
    2-Line Horizon-Max-VoO1, SensePlan-WM, Augmented-ACNO) runs at EXACT matched budget B!
    """
    if arm in ("oracle_100pct", "open_loop_0pct", "periodic_k", "tacos_hold"):
        return 0.0

    # Pass 1: collect score distribution under a mild periodic/active pass
    scores_all: list[float] = []
    # Collect scores with a loose threshold to get realistic blind-age distribution
    init_tau = 1e9  # collect blind scores first, plus periodic-10 trajectory scores
    for es in calib_seeds:
        # Run periodic_k once and record arm scores at blind ages 1..10 cleanly via helper pass
        res = run_episode_with_arm(
            env, model, arm=arm, ep_seed=es, target_budget=target_budget, c_obs=c_obs_hint, tau_override=0.0, use_mppi=False
        )
        scores_all.extend(res["scores_trace"])
        res_hi = run_episode_with_arm(
            env, model, arm=arm, ep_seed=es, target_budget=target_budget, c_obs=c_obs_hint, tau_override=1e6, use_mppi=False
        )
        scores_all.extend(res_hi["scores_trace"])

    arr = np.asarray(scores_all, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0

    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.5))
    if hi <= lo + 1e-9:
        return lo

    # Binary search 7 iterations for exact realized observation rate == target_budget
    best_tau = 0.5 * (lo + hi)
    best_err = 1e9
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        rates = []
        for es in calib_seeds:
            r = run_episode_with_arm(
                env, model, arm=arm, ep_seed=es, target_budget=target_budget, c_obs=c_obs_hint, tau_override=mid, use_mppi=False
            )
            rates.append(r["obs_rate"])
        mean_rate = float(np.mean(rates))
        err = abs(mean_rate - target_budget)
        if err < best_err:
            best_err = err
            best_tau = mid
        if mean_rate > target_budget:
            lo = mid
        else:
            hi = mid
    return float(best_tau)


def train_online_agent(
    suite_name: str,
    task_name: str,
    mode: str,
    device: torch.device,
    seed: int,
    train_steps: int,
    action_repeat: int,
    max_steps: int,
    impulse_prob: float,
    impulse_scale: float,
    target_budget: float = 0.10,
    c_obs_train: float = 1.0,
) -> tuple[SensePlanTDMPC2, dict[str, Any]]:
    """
    Train an online model from scratch on exact physical environment:
      mode in {
        'oracle_100pct',
        'senseplan_wm',        # B=10% online with P0-3 burst cold-start + VoO_H + ACNO Q_obs + Delta_cost
        'gap_periodic',        # B=10% online with Periodic-10 + variable-gap CLR consistency
        'no_gap_consistency',  # B=10% online with 1-step-only dynamics (Component 1 ablation)
        'augmented_acno',      # B=10% online with joint binary sensing Q-head (Veto-1g)
        'g27_c0_senseplan',    # c_obs=0 explicit bypass check
      }
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + hash(mode) % 997)
    torch.manual_seed(seed)

    env = ActiveSensingEnvWrapper(
        suite_name=suite_name,
        task_name=task_name,
        action_repeat=action_repeat,
        max_steps=max_steps,
        impulse_prob=impulse_prob,
        impulse_scale=impulse_scale,
        seed=seed,
    )
    cfg = TDMPC2Config(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        latent_dim=256,
        hidden_dim=256,
        m_heads=4,
        horizon=5,
        mppi_samples=256,
        mppi_elites=32,
        mppi_iters=5,
    )
    model = SensePlanTDMPC2(cfg, device=device)
    acno_mode = mode in ("senseplan_wm", "augmented_acno")
    gap_cons = mode != "no_gap_consistency"
    trainer = SensePlanTrainer(model, acno_mode=acno_mode, gap_consistency=gap_cons)
    buf = SparseEpisodeBuffer(max_episodes=600)

    is_dense = mode in ("oracle_100pct", "g27_c0_senseplan")
    cold_start_steps = 4500 if not is_dense else 0
    seed_steps = 2000
    dual = DualBudgetController(target_budget=target_budget, init_tau=c_obs_train, eta=0.05)

    # 1. Seed episodes (strictly respecting budget B for sparse modes via P0-3 burst pairs!)
    steps_done = 0
    ep_idx = 0
    burst_period = max(2, int(round(2.0 / max(target_budget, 1e-4))))
    period_k = max(1, int(round(1.0 / max(target_budget, 1e-4))))

    while steps_done < seed_steps:
        o0, _ = env.reset(seed * 10000 + ep_idx)
        obs_b = np.zeros((max_steps + 1, env.obs_dim), dtype=np.float32)
        mask_b = np.zeros((max_steps + 1,), dtype=np.uint8)
        act_b = np.zeros((max_steps, env.act_dim), dtype=np.float32)
        rew_b = np.zeros((max_steps,), dtype=np.float32)
        done_b = np.zeros((max_steps,), dtype=np.float32)
        obs_b[0] = o0
        mask_b[0] = 1
        t_len = 0
        for t in range(max_steps):
            a = rng.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
            if is_dense:
                do_obs = True
            elif mode in ("senseplan_wm", "augmented_acno"):
                # P0-3: burst-pair cold start at exact budget B
                rem = (t + 1) % burst_period
                do_obs = (rem == 0) or (rem == 1)
            else:
                do_obs = ((t + 1) % period_k == 0)
            o_n, r_n, d_n, info = env.step_acno(a, observe_next=do_obs)
            if do_obs and o_n is not None:
                obs_b[t + 1] = o_n
                mask_b[t + 1] = 1
            act_b[t] = a
            rew_b[t] = float(info["true_reward"])
            done_b[t] = 1.0 if d_n else 0.0
            t_len += 1
            if d_n:
                break
        buf.add_episode(obs_b[: t_len + 1], mask_b[: t_len + 1], act_b[:t_len], rew_b[:t_len], done_b[:t_len])
        steps_done += t_len
        ep_idx += 1

    eff_c_init = 0.0 if is_dense else c_obs_train
    for _ in range(250):
        trainer.update(buf, batch_size=128, c_obs=eff_c_init, rng=rng, train_delta_cost=(mode == "senseplan_wm"))

    # 2. Online training loop
    train_obs_rates: list[float] = []
    train_returns: list[float] = []
    while steps_done < train_steps:
        ep_seed = seed * 10000 + ep_idx
        in_burst = (not is_dense) and (steps_done < cold_start_steps) and (mode in ("senseplan_wm", "augmented_acno"))
        run_arm = {
            "oracle_100pct": "oracle_100pct",
            "g27_c0_senseplan": "senseplan_wm",
            "senseplan_wm": "senseplan_wm",
            "gap_periodic": "periodic_k",
            "no_gap_consistency": "periodic_k",
            "augmented_acno": "augmented_acno",
        }[mode]

        eff_c = 0.0 if is_dense else (dual.tau if mode in ("senseplan_wm", "augmented_acno") else c_obs_train)
        res = run_episode_with_arm(
            env,
            model,
            arm=run_arm,
            ep_seed=ep_seed,
            target_budget=target_budget,
            c_obs=eff_c,
            dual=(dual if (mode in ("senseplan_wm", "augmented_acno") and not in_burst) else None),
            burst_cold_start=in_burst,
            explore_noise=0.10,
            rng=rng,
            use_mppi=True,
        )
        tr = res["trajectory"]
        buf.add_episode(tr["obs"], tr["mask"], tr["act"], tr["rew"], tr["done"])
        steps_done += res["steps"]
        ep_idx += 1
        train_obs_rates.append(res["obs_rate_pct"])
        train_returns.append(res["return"])

        for _ in range(res["steps"]):
            trainer.update(
                buf,
                batch_size=128,
                c_obs=(0.0 if is_dense else max(eff_c, 0.05)),
                rng=rng,
                train_delta_cost=(mode == "senseplan_wm"),
            )
            # Train Veto-1g binary sensing Q-head jointly
            if mode == "augmented_acno":
                b_aug = buf.sample_variable_gap_batch(64, max_gap=10, bptt_cap=5, rng=rng)
                o_s = torch.as_tensor(b_aug["o_start"], device=device)
                a_s = torch.as_tensor(b_aug["acts"][:, 0, :], device=device)
                with torch.no_grad():
                    z_s, _ = model.encode(o_s)
                    z_m = z_s.unsqueeze(0).expand(cfg.m_heads, o_s.shape[0], cfg.latent_dim)
                    a_m = a_s.unsqueeze(0).expand(cfg.m_heads, o_s.shape[0], cfg.act_dim)
                    z_n, _, std_n = model.step_dynamics_ensemble(z_m, a_m)
                    st_n = model.compute_voo1_and_stats(z_n.transpose(0, 1), std_n.mean(dim=(0, 2)), blind_age=1.0, target_q=True)
                    q_obs_tgt = st_n["v_obs_mean"] - max(eff_c, 0.05)
                    q_bld_tgt = st_n["max_q_blind"]
                    tgt_bin = torch.stack([q_bld_tgt, q_obs_tgt], dim=-1)
                    log_c = torch.full((o_s.shape[0], 1), math.log1p(max(eff_c, 0.05)), device=device)
                    inp_aug = torch.cat([st_n["z_bar"], st_n["psi"], log_c], dim=-1)
                pred_bin = model.aug_sense_head(inp_aug)
                aug_loss = F.smooth_l1_loss(pred_bin, tgt_bin)
                trainer.aug_opt.zero_grad()
                aug_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.aug_sense_head.parameters(), 10.0)
                trainer.aug_opt.step()

    env.close()
    meta = {
        "mode": mode,
        "seed": seed,
        "train_steps": steps_done,
        "mean_train_obs_rate_pct": float(np.mean(train_obs_rates[-20:])),
        "final_dual_tau": float(dual.tau),
        "last10_train_return": float(np.mean(train_returns[-10:])),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    print(f"  [Trained {task_name}|{mode}|s{seed}] {meta}", flush=True)
    return model, meta


def evaluate_task_seed_duel(
    suite_name: str,
    task_name: str,
    device: torch.device,
    seed: int,
    train_steps: int,
    action_repeat: int,
    max_steps: int,
    impulse_prob: float,
    impulse_scale: float,
    target_budget: float = 0.10,
    eval_episodes: int = 20,
    c_obs_train: float = 1.0,
) -> dict[str, Any]:
    """Run full 10-arm + ablations duel on 1 (task, probe_seed) pair."""
    t0 = time.perf_counter()
    env_eval = ActiveSensingEnvWrapper(
        suite_name=suite_name,
        task_name=task_name,
        action_repeat=action_repeat,
        max_steps=max_steps,
        impulse_prob=impulse_prob,
        impulse_scale=impulse_scale,
        seed=seed,
    )

    # Disjoint calibration seeds vs evaluation seeds (both strictly inside probe_seed namespace, disjoint from holdout [201..205])
    calib_seeds = [seed * 100_000 + 100 + i for i in range(6)]
    eval_seeds = [seed * 100_000 + 500 + i for i in range(eval_episodes)]

    # Train distinct online models
    models: dict[str, SensePlanTDMPC2] = {}
    train_metas: dict[str, Any] = {}
    for mode in (
        "oracle_100pct",
        "g27_c0_senseplan",
        "senseplan_wm",
        "gap_periodic",
        "no_gap_consistency",
        "augmented_acno",
    ):
        m, meta = train_online_agent(
            suite_name=suite_name,
            task_name=task_name,
            mode=mode,
            device=device,
            seed=seed,
            train_steps=train_steps,
            action_repeat=action_repeat,
            max_steps=max_steps,
            impulse_prob=impulse_prob,
            impulse_scale=impulse_scale,
            target_budget=target_budget,
            c_obs_train=c_obs_train,
        )
        m.eval()
        models[mode] = m
        train_metas[mode] = meta

    # Helper to evaluate one arm on a given model at exact matched budget B
    def eval_arm(model: SensePlanTDMPC2, arm: str, c_obs_hint: float = 0.0, matched_budget: bool = True) -> dict[str, Any]:
        tau_b = None
        if matched_budget and arm not in ("oracle_100pct", "open_loop_0pct", "periodic_k", "tacos_hold"):
            tau_b = calibrate_threshold_for_budget(
                env_eval, model, arm=arm, target_budget=target_budget, calib_seeds=calib_seeds, c_obs_hint=max(c_obs_hint, 0.2)
            )
        rets, srs, rates, imp_counts = [], [], [], []
        for es in eval_seeds:
            r = run_episode_with_arm(
                env_eval,
                model,
                arm=arm,
                ep_seed=es,
                target_budget=target_budget,
                c_obs=(0.0 if not matched_budget else max(c_obs_hint, 0.2)),
                tau_override=tau_b,
                use_mppi=True,
            )
            rets.append(r["return"])
            srs.append(1.0 if r["success"] else 0.0)
            rates.append(r["obs_rate_pct"])
            imp_counts.append(r["impulse_count"])
        return {
            "mean_return": float(np.mean(rets)),
            "se_return": float(np.std(rets, ddof=1) / math.sqrt(len(rets))),
            "sr_pct": float(100.0 * np.mean(srs)),
            "mean_obs_rate_pct": float(np.mean(rates)),
            "calibrated_tau": None if tau_b is None else float(tau_b),
            "n_episodes": len(eval_seeds),
            "mean_impulses": float(np.mean(imp_counts)),
            "per_episode_returns": [round(float(x), 3) for x in rets],
            "per_episode_success": [bool(x > 0.5) for x in srs],
        }

    # Table 1: Full Online Sparse-Sensing Duel (each baseline on its faithful online-trained gap model)
    c_sp = max(train_metas["senseplan_wm"]["final_dual_tau"], c_obs_train)
    arms_online: dict[str, Any] = {
        "oracle_100pct": eval_arm(models["oracle_100pct"], "oracle_100pct", c_obs_hint=0.0, matched_budget=False),
        "g27_c0_senseplan": eval_arm(models["g27_c0_senseplan"], "senseplan_wm", c_obs_hint=0.0, matched_budget=False),
        "senseplan_wm": eval_arm(models["senseplan_wm"], "senseplan_wm", c_obs_hint=c_sp, matched_budget=True),
        "no_sensing_frugal_mppi": eval_arm(models["senseplan_wm"], "no_sensing_frugal_mppi", c_obs_hint=c_sp, matched_budget=True),
        "horizon_max_voo1_2line": eval_arm(models["gap_periodic"], "horizon_max_voo1_2line", c_obs_hint=c_obs_train, matched_budget=True),
        "atm_1step_budget": eval_arm(models["gap_periodic"], "atm_1step_budget", c_obs_hint=c_obs_train, matched_budget=True),
        "rolloutvar_qstd": eval_arm(models["gap_periodic"], "rolloutvar_qstd", c_obs_hint=c_obs_train, matched_budget=True),
        "pad_1line": eval_arm(models["gap_periodic"], "pad_1line", c_obs_hint=c_obs_train, matched_budget=True),
        "driftclock_dynstd": eval_arm(models["gap_periodic"], "driftclock_dynstd", c_obs_hint=c_obs_train, matched_budget=True),
        "periodic_k": eval_arm(models["gap_periodic"], "periodic_k", c_obs_hint=0.0, matched_budget=True),
        "tacos_hold": eval_arm(models["gap_periodic"], "tacos_hold", c_obs_hint=0.0, matched_budget=True),
        "augmented_acno": eval_arm(models["augmented_acno"], "augmented_acno", c_obs_hint=c_obs_train, matched_budget=True),
        "no_gap_consistency": eval_arm(models["no_gap_consistency"], "periodic_k", c_obs_hint=0.0, matched_budget=True),
    }

    # Table 2: Exact Same-Backbone Trigger Isolation on SensePlan-WM's trained backbone
    # (Directly isolates Delta_cost vs 1-Step ATM vs 2-Line Horizon-Max-VoO1 vs PAD/DynStd/Q-Std/Periodic!)
    arms_same_backbone: dict[str, Any] = {
        "senseplan_wm": arms_online["senseplan_wm"],
        "no_sensing_frugal_mppi": arms_online["no_sensing_frugal_mppi"],
        "horizon_max_voo1_2line": eval_arm(models["senseplan_wm"], "horizon_max_voo1_2line", c_obs_hint=c_sp, matched_budget=True),
        "atm_1step_budget": eval_arm(models["senseplan_wm"], "atm_1step_budget", c_obs_hint=c_sp, matched_budget=True),
        "rolloutvar_qstd": eval_arm(models["senseplan_wm"], "rolloutvar_qstd", c_obs_hint=c_sp, matched_budget=True),
        "pad_1line": eval_arm(models["senseplan_wm"], "pad_1line", c_obs_hint=c_sp, matched_budget=True),
        "driftclock_dynstd": eval_arm(models["senseplan_wm"], "driftclock_dynstd", c_obs_hint=c_sp, matched_budget=True),
        "periodic_k": eval_arm(models["senseplan_wm"], "periodic_k", c_obs_hint=0.0, matched_budget=True),
        "tacos_hold": eval_arm(models["senseplan_wm"], "tacos_hold", c_obs_hint=0.0, matched_budget=True),
    }

    env_eval.close()
    return {
        "suite": suite_name,
        "task": task_name,
        "seed": seed,
        "target_budget": target_budget,
        "action_repeat": action_repeat,
        "max_steps": max_steps,
        "impulse_prob": impulse_prob,
        "impulse_scale": impulse_scale,
        "train_metas": train_metas,
        "arms_online": arms_online,
        "arms_same_backbone": arms_same_backbone,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-09 Stage-0a Part 1B Full Steelman Duel")
    ap.add_argument("--tasks", type=str, required=True, help="JSON list of task specs [{suite,task,steps,ar,max_steps,imp_p,imp_s,c_obs}]")
    ap.add_argument("--seeds", type=str, default="101,102")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "experiments/remote_20261225_AR104_09_senseplan_wm/results/stage0a_part1b_duel.json"),
    )
    args = ap.parse_args()

    t_all = time.perf_counter()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    for s in seeds:
        if s in (201, 202, 203, 204, 205):
            raise AssertionError(f"G5 BLOCKED: probe seed {s} overlaps holdout_seeds [201..205]!")

    fp32_info = enforce_strict_fp32(seed=seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task_specs = json.loads(args.tasks)

    print(f"[Part 1B] device={device} gpu={fp32_info.get('gpu_name')} seeds={seeds} B={args.budget}", flush=True)

    runs: dict[str, Any] = {}
    for spec in task_specs:
        tkey = f"{spec['suite']}:{spec['task']}"
        runs[tkey] = {}
        for sd in seeds:
            print(f"\n[Part 1B] === {tkey} | probe_seed={sd} ===", flush=True)
            res = evaluate_task_seed_duel(
                suite_name=spec["suite"],
                task_name=spec["task"],
                device=device,
                seed=sd,
                train_steps=int(spec.get("steps", 25000)),
                action_repeat=int(spec.get("ar", 2)),
                max_steps=int(spec.get("max_steps", 150)),
                impulse_prob=float(spec.get("imp_p", 0.0)),
                impulse_scale=float(spec.get("imp_s", 0.0)),
                target_budget=float(args.budget),
                eval_episodes=int(args.eval_episodes),
                c_obs_train=float(spec.get("c_obs", 1.0)),
            )
            runs[tkey][f"seed_{sd}"] = res
            print(f"[Part 1B] Summary {tkey} s{sd} (Online Arms):", flush=True)
            for ak, av in res["arms_online"].items():
                print(
                    f"  {ak:24s}: ret={av['mean_return']:7.2f}±{av['se_return']:5.2f} | SR={av['sr_pct']:5.1f}% | obs={av['mean_obs_rate_pct']:5.1f}%",
                    flush=True,
                )
            # Incremental atomic save after every (task, seed)
            payload = {
                "idea_id": "AR104-09",
                "stage": "stage0a_part1b_steelman_duel",
                "probe_seeds": seeds,
                "target_budget": float(args.budget),
                "fp32_hardware": fp32_info,
                "task_specs": task_specs,
                "runs": runs,
                "elapsed_seconds": float(time.perf_counter() - t_all),
            }
            atomic_write_json_no_bom(args.out, payload)

    # Compute aggregated multi-seed summary per task
    summary: dict[str, Any] = {}
    for tkey, seed_map in runs.items():
        agg_online: dict[str, Any] = {}
        agg_same: dict[str, Any] = {}
        first_res = next(iter(seed_map.values()))
        for ak in first_res["arms_online"]:
            rets = [r["arms_online"][ak]["mean_return"] for r in seed_map.values()]
            srs = [r["arms_online"][ak]["sr_pct"] for r in seed_map.values()]
            obs = [r["arms_online"][ak]["mean_obs_rate_pct"] for r in seed_map.values()]
            agg_online[ak] = {
                "mean_return": float(np.mean(rets)),
                "sr_pct": float(np.mean(srs)),
                "mean_obs_rate_pct": float(np.mean(obs)),
            }
        for ak in first_res["arms_same_backbone"]:
            rets = [r["arms_same_backbone"][ak]["mean_return"] for r in seed_map.values()]
            srs = [r["arms_same_backbone"][ak]["sr_pct"] for r in seed_map.values()]
            obs = [r["arms_same_backbone"][ak]["mean_obs_rate_pct"] for r in seed_map.values()]
            agg_same[ak] = {
                "mean_return": float(np.mean(rets)),
                "sr_pct": float(np.mean(srs)),
                "mean_obs_rate_pct": float(np.mean(obs)),
            }
        summary[tkey] = {"online_agg": agg_online, "same_backbone_agg": agg_same}

    payload = {
        "idea_id": "AR104-09",
        "stage": "stage0a_part1b_steelman_duel",
        "probe_seeds": seeds,
        "target_budget": float(args.budget),
        "fp32_hardware": fp32_info,
        "task_specs": task_specs,
        "runs": runs,
        "summary": summary,
        "elapsed_seconds": float(time.perf_counter() - t_all),
    }
    sha = atomic_write_json_no_bom(args.out, payload)
    print(f"\n[Part 1B] COMPLETE in {time.perf_counter() - t_all:.1f}s -> {args.out} (sha={sha[:12]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
