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
    run_batched_eval_episodes,
    run_episode_with_arm,
)


def calibrate_threshold_for_budget(
    suite_name: str,
    task_name: str,
    model: SensePlanTDMPC2,
    arm: str,
    target_budget: float,
    calib_seeds: list[int],
    calib_envs: list[ActiveSensingEnvWrapper],
    action_repeat: int = 2,
    max_steps: int = 150,
    impulse_prob: float = 0.0,
    impulse_scale: float = 0.0,
    c_obs_hint: float = 1.0,
) -> float:
    """
    Fast batched MPPI-matched calibration of trigger threshold tau_B on disjoint calibration probe
    episodes reusing pre-created envs so EVERY threshold arm runs at EXACT matched budget B
    under the exact MPPI state distribution!
    """
    if arm in ("oracle_100pct", "open_loop_0pct", "periodic_k", "tacos_hold"):
        return 0.0

    # Collect score distribution under MPPI at high-obs (tau=-1e9) and blind (tau=1e9) extremes
    r_hi = run_batched_eval_episodes(
        suite_name=suite_name,
        task_name=task_name,
        model=model,
        arm=arm,
        ep_seeds=calib_seeds,
        action_repeat=action_repeat,
        max_steps=max_steps,
        impulse_prob=impulse_prob,
        impulse_scale=impulse_scale,
        target_budget=target_budget,
        c_obs=c_obs_hint,
        tau_override=-1e9,
        use_mppi=True,
        envs=calib_envs,
        collect_scores=True,
    )
    r_lo = run_batched_eval_episodes(
        suite_name=suite_name,
        task_name=task_name,
        model=model,
        arm=arm,
        ep_seeds=calib_seeds,
        action_repeat=action_repeat,
        max_steps=max_steps,
        impulse_prob=impulse_prob,
        impulse_scale=impulse_scale,
        target_budget=target_budget,
        c_obs=c_obs_hint,
        tau_override=1e9,
        use_mppi=True,
        envs=calib_envs,
        collect_scores=True,
    )
    arr = np.asarray(r_hi.get("scores_trace", []) + r_lo.get("scores_trace", []), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0

    lo = float(np.min(arr)) - 1e-4
    hi = float(np.max(arr)) + 1e-4
    if hi <= lo + 1e-9:
        return lo

    # Warm-start at empirical (1 - B) quantile, then refine with up to 7 MPPI bisection steps
    best_tau = float(np.percentile(arr, 100.0 * (1.0 - target_budget)))
    best_err = 1e9
    for step_i in range(8):
        mid = best_tau if step_i == 0 else 0.5 * (lo + hi)
        res_b = run_batched_eval_episodes(
            suite_name=suite_name,
            task_name=task_name,
            model=model,
            arm=arm,
            ep_seeds=calib_seeds,
            action_repeat=action_repeat,
            max_steps=max_steps,
            impulse_prob=impulse_prob,
            impulse_scale=impulse_scale,
            target_budget=target_budget,
            c_obs=c_obs_hint,
            tau_override=mid,
            use_mppi=True,
            envs=calib_envs,
        )
        mean_rate = float(res_b["mean_obs_rate_pct"]) / 100.0
        err = abs(mean_rate - target_budget)
        if err < best_err:
            best_err = err
            best_tau = mid
        if err <= 0.005:
            break
        if mean_rate > target_budget:
            lo = max(lo, mid)
        else:
            hi = min(hi, mid)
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
    dual = DualBudgetController(target_budget=target_budget, init_tau=c_obs_train, eta=0.03)

    # 1. Seed episodes (strictly respecting budget B for sparse modes via mixed burst-pair + periodic cold start!)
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
        use_burst_ep = (mode in ("senseplan_wm", "augmented_acno")) and (ep_idx % 2 == 1)
        for t in range(max_steps):
            a = rng.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
            if is_dense:
                do_obs = True
            elif use_burst_ep:
                # P0-3: burst-pair cold start at exact budget B (populates gap=1 anchors)
                rem = (t + 1) % burst_period
                do_obs = (rem == 0) or (rem == 1)
            else:
                # Exact budget B periodic anchors (populates gap=10 <= max_gap=12 consistency anchors)
                do_obs = ((t + 1) % period_k == 0)
            o_n, r_n, d_n, info = env.step_acno(a, observe_next=do_obs)
            if do_obs and o_n is not None:
                obs_b[t + 1] = o_n
                mask_b[t + 1] = 1
            act_b[t] = a
            rew_b[t] = float(info["true_reward"])
            done_b[t] = 1.0 if info.get("terminated", False) else 0.0
            t_len += 1
            if d_n:
                break
        buf.add_episode(obs_b[: t_len + 1], mask_b[: t_len + 1], act_b[:t_len], rew_b[:t_len], done_b[:t_len])
        steps_done += t_len
        ep_idx += 1

    eff_c_fixed = 0.0 if is_dense else float(c_obs_train)
    for _ in range(250):
        trainer.update(buf, batch_size=128, c_obs=eff_c_fixed, rng=rng, train_delta_cost=(mode == "senseplan_wm"))

    # 2. Online training loop (fast actor warmup first 45% then fast MPPI, batch=256 UTD=0.75)
    train_obs_rates: list[float] = []
    train_returns: list[float] = []
    mppi_start = int(0.45 * train_steps)
    while steps_done < train_steps:
        ep_seed = seed * 10000 + ep_idx
        in_cold = (not is_dense) and (steps_done < cold_start_steps) and (mode in ("senseplan_wm", "augmented_acno"))
        in_burst = in_cold and (ep_idx % 2 == 1)
        run_arm = {
            "oracle_100pct": "oracle_100pct",
            "g27_c0_senseplan": "senseplan_wm",
            "senseplan_wm": ("periodic_k" if (in_cold and not in_burst) else "senseplan_wm"),
            "gap_periodic": "periodic_k",
            "no_gap_consistency": "periodic_k",
            "augmented_acno": ("periodic_k" if (in_cold and not in_burst) else "augmented_acno"),
        }[mode]

        use_mppi_now = steps_done >= mppi_start
        if use_mppi_now:
            model.cfg.mppi_samples = 128
            model.cfg.mppi_iters = 4
        res = run_episode_with_arm(
            env,
            model,
            arm=run_arm,
            ep_seed=ep_seed,
            target_budget=target_budget,
            c_obs=eff_c_fixed,
            dual=(dual if (mode in ("senseplan_wm", "augmented_acno") and not in_cold) else None),
            burst_cold_start=in_burst,
            explore_noise=0.15 if not use_mppi_now else 0.08,
            rng=rng,
            use_mppi=use_mppi_now,
        )
        tr = res["trajectory"]
        buf.add_episode(tr["obs"], tr["mask"], tr["act"], tr["rew"], tr["done"])
        steps_done += res["steps"]
        ep_idx += 1
        train_obs_rates.append(res["obs_rate_pct"])
        train_returns.append(res["return"])

        n_upd = max(1, int(res["steps"] * 0.75))
        for _ in range(n_upd):
            # CRITICAL: train Q_obs & Delta_cost with STATIONARY fixed c_obs_train (never fluctuating dual.tau!)
            trainer.update(
                buf,
                batch_size=256,
                c_obs=eff_c_fixed,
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
                    q_obs_tgt = st_n["v_obs_mean"] - max(eff_c_fixed, 0.05)
                    q_bld_tgt = st_n["max_q_blind"]
                    tgt_bin = torch.stack([q_bld_tgt, q_obs_tgt], dim=-1)
                    log_c = torch.full((o_s.shape[0], 1), math.log1p(max(eff_c_fixed, 0.05)), device=device)
                    inp_aug = torch.cat([st_n["z_bar"], st_n["psi"], log_c], dim=-1)
                pred_bin = model.aug_sense_head(inp_aug)
                aug_loss = F.smooth_l1_loss(pred_bin, tgt_bin)
                trainer.aug_opt.zero_grad()
                aug_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.aug_sense_head.parameters(), 10.0)
                trainer.aug_opt.step()

    # Restore identical full eval MPPI config (N=256, I=5) across all models
    model.cfg.mppi_samples = 256
    model.cfg.mppi_iters = 5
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
    ckpt_dir: Path | None = None,
    run_extra_ablations: bool = True,
) -> dict[str, Any]:
    """Run full 10-arm + ablations duel on 1 (task, probe_seed) pair at B=10% (primary) & B=5% (tight companion)."""
    t0 = time.perf_counter()

    # Disjoint calibration seeds vs evaluation seeds (both strictly inside probe_seed namespace, disjoint from holdout [201..205])
    calib_seeds = [seed * 100_000 + 100 + i for i in range(6)]
    eval_seeds = [seed * 100_000 + 500 + i for i in range(eval_episodes)]

    # Train distinct online models (reuse verified Part 1A Oracle-100% checkpoint if exact match exists!)
    models: dict[str, SensePlanTDMPC2] = {}
    train_metas: dict[str, Any] = {}
    modes_to_run = ["oracle_100pct", "senseplan_wm", "gap_periodic", "augmented_acno"]
    if run_extra_ablations:
        modes_to_run.extend(["no_gap_consistency", "g27_c0_senseplan"])

    for mode in modes_to_run:
        reused = False
        if mode == "oracle_100pct" and ckpt_dir is not None:
            tag = f"{suite_name}_{task_name}_imp{int(round(impulse_prob*1000))}_s{seed}.pt"
            cand_ckpt = ckpt_dir / tag
            if cand_ckpt.exists():
                ck = torch.load(cand_ckpt, map_location=device, weights_only=False)
                cfg = TDMPC2Config(**ck["cfg"])
                m = SensePlanTDMPC2(cfg, device=device)
                m.load_state_dict(ck["model"])
                m.cfg.mppi_samples = 256
                m.cfg.mppi_iters = 5
                m.eval()
                models[mode] = m
                train_metas[mode] = {"mode": mode, "seed": seed, "reused_part1a_ckpt": str(cand_ckpt)}
                print(f"  [Reused Part 1A Oracle ckpt {cand_ckpt.name}]", flush=True)
                reused = True
        if not reused:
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

    # Pre-create reusable calibration envs (6) and eval envs (eval_episodes) to eliminate ~29x env creation overhead!
    calib_envs = [
        ActiveSensingEnvWrapper(
            suite_name=suite_name,
            task_name=task_name,
            action_repeat=action_repeat,
            max_steps=max_steps,
            impulse_prob=impulse_prob,
            impulse_scale=impulse_scale,
            seed=es,
        )
        for es in calib_seeds
    ]
    eval_envs = [
        ActiveSensingEnvWrapper(
            suite_name=suite_name,
            task_name=task_name,
            action_repeat=action_repeat,
            max_steps=max_steps,
            impulse_prob=impulse_prob,
            impulse_scale=impulse_scale,
            seed=es,
        )
        for es in eval_seeds
    ]

    # Helper to evaluate one arm on a given model at exact matched budget B (10x faster batched + reused envs!)
    def eval_arm(
        model: SensePlanTDMPC2, arm: str, budget_b: float, c_obs_hint: float = 0.0, matched_budget: bool = True
    ) -> dict[str, Any]:
        tau_b = None
        eff_c_eval = 0.0 if not matched_budget else float(c_obs_hint)
        if matched_budget and arm not in ("oracle_100pct", "open_loop_0pct", "periodic_k", "tacos_hold"):
            tau_b = calibrate_threshold_for_budget(
                suite_name=suite_name,
                task_name=task_name,
                model=model,
                arm=arm,
                target_budget=budget_b,
                calib_seeds=calib_seeds,
                calib_envs=calib_envs,
                action_repeat=action_repeat,
                max_steps=max_steps,
                impulse_prob=impulse_prob,
                impulse_scale=impulse_scale,
                c_obs_hint=eff_c_eval,
            )
        t_ev = time.perf_counter()
        out = run_batched_eval_episodes(
            suite_name=suite_name,
            task_name=task_name,
            model=model,
            arm=arm,
            ep_seeds=eval_seeds,
            action_repeat=action_repeat,
            max_steps=max_steps,
            impulse_prob=impulse_prob,
            impulse_scale=impulse_scale,
            target_budget=budget_b,
            c_obs=eff_c_eval,
            tau_override=tau_b,
            use_mppi=True,
            envs=eval_envs,
        )
        out["eval_wallclock_s"] = float(time.perf_counter() - t_ev)
        out["calibrated_tau"] = None if tau_b is None else float(tau_b)
        return out

    # Table 1: Full Online Sparse-Sensing Duel at primary budget B (10%) using stationary fixed c_obs_train!
    c_sp = float(c_obs_train)
    arms_online: dict[str, Any] = {
        "oracle_100pct": eval_arm(models["oracle_100pct"], "oracle_100pct", 1.0, c_obs_hint=0.0, matched_budget=False),
        "senseplan_wm": eval_arm(models["senseplan_wm"], "senseplan_wm", target_budget, c_obs_hint=c_sp, matched_budget=True),
        "no_sensing_frugal_mppi": eval_arm(models["senseplan_wm"], "no_sensing_frugal_mppi", target_budget, c_obs_hint=c_sp, matched_budget=True),
        "horizon_max_voo1_2line": eval_arm(models["gap_periodic"], "horizon_max_voo1_2line", target_budget, c_obs_hint=c_obs_train, matched_budget=True),
        "atm_1step_budget": eval_arm(models["gap_periodic"], "atm_1step_budget", target_budget, c_obs_hint=c_obs_train, matched_budget=True),
        "rolloutvar_qstd": eval_arm(models["gap_periodic"], "rolloutvar_qstd", target_budget, c_obs_hint=c_obs_train, matched_budget=True),
        "pad_1line": eval_arm(models["gap_periodic"], "pad_1line", target_budget, c_obs_hint=c_obs_train, matched_budget=True),
        "driftclock_dynstd": eval_arm(models["gap_periodic"], "driftclock_dynstd", target_budget, c_obs_hint=c_obs_train, matched_budget=True),
        "periodic_k": eval_arm(models["gap_periodic"], "periodic_k", target_budget, c_obs_hint=0.0, matched_budget=True),
        "tacos_hold": eval_arm(models["gap_periodic"], "tacos_hold", target_budget, c_obs_hint=0.0, matched_budget=True),
        "augmented_acno": eval_arm(models["augmented_acno"], "augmented_acno", target_budget, c_obs_hint=c_obs_train, matched_budget=True),
    }
    if "no_gap_consistency" in models:
        arms_online["no_gap_consistency"] = eval_arm(models["no_gap_consistency"], "periodic_k", target_budget, c_obs_hint=0.0, matched_budget=True)
    if "g27_c0_senseplan" in models:
        arms_online["g27_c0_senseplan"] = eval_arm(models["g27_c0_senseplan"], "senseplan_wm", 1.0, c_obs_hint=0.0, matched_budget=False)

    # Table 2: Exact Same-Backbone Trigger Isolation on SensePlan-WM's trained backbone at B=10%
    arms_same_backbone: dict[str, Any] = {
        "senseplan_wm": arms_online["senseplan_wm"],
        "no_sensing_frugal_mppi": arms_online["no_sensing_frugal_mppi"],
        "horizon_max_voo1_2line": eval_arm(models["senseplan_wm"], "horizon_max_voo1_2line", target_budget, c_obs_hint=c_sp, matched_budget=True),
        "atm_1step_budget": eval_arm(models["senseplan_wm"], "atm_1step_budget", target_budget, c_obs_hint=c_sp, matched_budget=True),
        "rolloutvar_qstd": eval_arm(models["senseplan_wm"], "rolloutvar_qstd", target_budget, c_obs_hint=c_sp, matched_budget=True),
        "pad_1line": eval_arm(models["senseplan_wm"], "pad_1line", target_budget, c_obs_hint=c_sp, matched_budget=True),
        "driftclock_dynstd": eval_arm(models["senseplan_wm"], "driftclock_dynstd", target_budget, c_obs_hint=c_sp, matched_budget=True),
        "periodic_k": eval_arm(models["senseplan_wm"], "periodic_k", target_budget, c_obs_hint=0.0, matched_budget=True),
        "tacos_hold": eval_arm(models["senseplan_wm"], "tacos_hold", target_budget, c_obs_hint=0.0, matched_budget=True),
    }

    # Table 3: Tight-Budget B=5% Companion Slice on Same Backbone (checks active timing under stricter budget!)
    b_tight = 0.05
    arms_same_backbone_b5: dict[str, Any] = {
        "senseplan_wm": eval_arm(models["senseplan_wm"], "senseplan_wm", b_tight, c_obs_hint=c_sp, matched_budget=True),
        "no_sensing_frugal_mppi": eval_arm(models["senseplan_wm"], "no_sensing_frugal_mppi", b_tight, c_obs_hint=c_sp, matched_budget=True),
        "horizon_max_voo1_2line": eval_arm(models["senseplan_wm"], "horizon_max_voo1_2line", b_tight, c_obs_hint=c_sp, matched_budget=True),
        "atm_1step_budget": eval_arm(models["senseplan_wm"], "atm_1step_budget", b_tight, c_obs_hint=c_sp, matched_budget=True),
        "rolloutvar_qstd": eval_arm(models["senseplan_wm"], "rolloutvar_qstd", b_tight, c_obs_hint=c_sp, matched_budget=True),
        "pad_1line": eval_arm(models["senseplan_wm"], "pad_1line", b_tight, c_obs_hint=c_sp, matched_budget=True),
        "driftclock_dynstd": eval_arm(models["senseplan_wm"], "driftclock_dynstd", b_tight, c_obs_hint=c_sp, matched_budget=True),
        "periodic_k": eval_arm(models["senseplan_wm"], "periodic_k", b_tight, c_obs_hint=0.0, matched_budget=True),
        "tacos_hold": eval_arm(models["senseplan_wm"], "tacos_hold", b_tight, c_obs_hint=0.0, matched_budget=True),
    }

    for env in calib_envs:
        env.close()
    for env in eval_envs:
        env.close()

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
        "arms_same_backbone_b5": arms_same_backbone_b5,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-09 Stage-0a Part 1B Full Steelman Duel")
    ap.add_argument("--tasks", type=str, required=True, help="JSON list of task specs [{suite,task,steps,ar,max_steps,imp_p,imp_s,c_obs}]")
    ap.add_argument("--seeds", type=str, default="101,102")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--ckpt-dir", type=str, default=str(Path.home() / "qll/ar-exp/AR104-09/ckpts"))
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
    ckpt_dir = Path(args.ckpt_dir)

    print(f"[Part 1B] device={device} gpu={fp32_info.get('gpu_name')} seeds={seeds} B={args.budget}", flush=True)

    runs: dict[str, Any] = {f"{spec['suite']}:{spec['task']}": {} for spec in task_specs}
    # Seed-outer, task-inner order: completes BOTH suites on seed=101 first (~1.4 GPUh) before seed=102!
    for s_idx, sd in enumerate(seeds):
        for spec in task_specs:
            tkey = f"{spec['suite']}:{spec['task']}"
            print(f"\n[Part 1B] === {tkey} | probe_seed={sd} ===", flush=True)
            res = evaluate_task_seed_duel(
                suite_name=spec["suite"],
                task_name=spec["task"],
                device=device,
                seed=sd,
                train_steps=int(spec.get("steps", 20000)),
                action_repeat=int(spec.get("ar", 2)),
                max_steps=int(spec.get("max_steps", 150)),
                impulse_prob=float(spec.get("imp_p", 0.0)),
                impulse_scale=float(spec.get("imp_s", 0.0)),
                target_budget=float(args.budget),
                eval_episodes=int(args.eval_episodes),
                c_obs_train=float(spec.get("c_obs", 1.0)),
                ckpt_dir=ckpt_dir,
                run_extra_ablations=(s_idx == 0),
            )
            runs[tkey][f"seed_{sd}"] = res
            print(f"[Part 1B] Summary {tkey} s{sd} (Online Arms @ B={args.budget*100:.0f}%):", flush=True)
            for ak, av in res["arms_online"].items():
                print(
                    f"  {ak:24s}: ret={av['mean_return']:7.2f}±{av['se_return']:5.2f} | SR={av['sr_pct']:5.1f}% | obs={av['mean_obs_rate_pct']:5.1f}%",
                    flush=True,
                )
            print(f"[Part 1B] Summary {tkey} s{sd} (Same-Backbone Isolation @ B=10%):", flush=True)
            for ak, av in res["arms_same_backbone"].items():
                print(
                    f"  {ak:24s}: ret={av['mean_return']:7.2f}±{av['se_return']:5.2f} | SR={av['sr_pct']:5.1f}% | obs={av['mean_obs_rate_pct']:5.1f}%",
                    flush=True,
                )
            print(f"[Part 1B] Summary {tkey} s{sd} (Same-Backbone Isolation @ B=5%):", flush=True)
            for ak, av in res["arms_same_backbone_b5"].items():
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
        agg_same_b5: dict[str, Any] = {}
        all_online_keys = list(next(iter(seed_map.values()))["arms_online"].keys())
        for ak in all_online_keys:
            vals = [r["arms_online"][ak] for r in seed_map.values() if ak in r["arms_online"]]
            agg_online[ak] = {
                "mean_return": float(np.mean([v["mean_return"] for v in vals])),
                "sr_pct": float(np.mean([v["sr_pct"] for v in vals])),
                "mean_obs_rate_pct": float(np.mean([v["mean_obs_rate_pct"] for v in vals])),
                "n_seeds": len(vals),
            }
        for ak in next(iter(seed_map.values()))["arms_same_backbone"]:
            vals = [r["arms_same_backbone"][ak] for r in seed_map.values()]
            agg_same[ak] = {
                "mean_return": float(np.mean([v["mean_return"] for v in vals])),
                "sr_pct": float(np.mean([v["sr_pct"] for v in vals])),
                "mean_obs_rate_pct": float(np.mean([v["mean_obs_rate_pct"] for v in vals])),
                "n_seeds": len(vals),
            }
        for ak in next(iter(seed_map.values()))["arms_same_backbone_b5"]:
            vals = [r["arms_same_backbone_b5"][ak] for r in seed_map.values()]
            agg_same_b5[ak] = {
                "mean_return": float(np.mean([v["mean_return"] for v in vals])),
                "sr_pct": float(np.mean([v["sr_pct"] for v in vals])),
                "mean_obs_rate_pct": float(np.mean([v["mean_obs_rate_pct"] for v in vals])),
                "n_seeds": len(vals),
            }
        summary[tkey] = {"online_agg": agg_online, "same_backbone_agg_b10": agg_same, "same_backbone_agg_b5": agg_same_b5}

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
