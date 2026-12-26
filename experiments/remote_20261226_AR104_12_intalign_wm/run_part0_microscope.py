#!/usr/bin/env python3
"""Part 0: Ground-Truth MuJoCo Counterfactual Action-Intervention Microscope for AR104-12 (IntAlign-WM).

Directly tests:
  1. Hard Stop Gate #0a (Depth-0 Anchor Fidelity vs Depth-k Open-Loop Rollout, k=0..4):
     Trains standard TD-MPC2 on real MuJoCo tasks (dog-trot, cheetah-run, peg-insert-side-v3),
     injects matched box-feasible counterfactual action perturbations delta_a directly into
     the true MuJoCo simulator (exact physics snapshot/restore), and compares depth-0 anchor
     vs depth-k open-loop rollout against true physical displacements in latent space.
  2. Closed-Loop Intervention Gap Closure & Wall-Clock Audit:
     On the same physical GPU and same probe seed, trains:
       - vanilla_tdmpc2     (standard 0th-order TD-MPC2)
       - noisy_latent_0th   (1-line Gaussian latent noise 0th-order consistency steelman)
       - intalign_wm        (L_act + L_tan scale-normalized origin alignment)
     Evaluates all 3 models on the EXACT SAME physical probe trajectories and true MuJoCo
     counterfactuals (both single-step at depth k=0..4 and multi-step propagated from t=0),
     measuring gap closure, inference wall-clock (1.00x check), training wall-clock overhead,
     Theorem 1 denominator/sensitivity stability, and Theorem 3 SimNorm simplex conservation
     & controllable-subspace variance reduction over isotropic R^d PDE ALR.

Hard compliance:
  - Strict torch.float32 (allow_tf32=False, set_float32_matmul_precision("highest"))
  - Imports experiments/common/tier1_harness.py (enforce_strict_fp32, assert_zero_t0_leakage,
    assert_arm_parity, atomic_write_json_no_bom)
  - Zero extra parameters, zero 2nd-order backprop, same physical GPU for all arms
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIRS = (_THIS_DIR / "common", _THIS_DIR.parent / "common")
for _p in (str(_THIS_DIR), *(str(d) for d in _COMMON_DIRS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th  # noqa: E402
from mujoco_envs import MuJoCoTaskEnv, verify_exact_state_restore  # noqa: E402
from tdmpc2_core import (  # noqa: E402
    EpisodeReplayBuffer,
    TDMPC2Agent,
    TDMPC2Config,
    sample_box_feasible_action_perturbation,
    simplex_safe_step,
)

PART0_TASKS = ["dog-trot", "cheetah-run", "peg-insert-side-v3"]
PART0_ARMS_ALL = [
    "vanilla_tdmpc2",
    "cf_0th_anchor",
    "noisy_latent_0th",
    "aux_state_decoder",
    "intalign_orig",
    "intalign_dec_detach",
    "intalign_dec_e2e",
]
PART0_ARMS = PART0_ARMS_ALL


def _set_strict_fp32_all(seed: int) -> dict[str, Any]:
    info = th.enforce_strict_fp32(seed=seed, deterministic=True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    info["float32_matmul_precision"] = "highest"
    return info


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cosine_and_gain(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> dict[str, float]:
    """Compute directional cosine, gain ratio, gain distortion |g-1|, and relative L2 error."""
    # pred, gt: (N, D)
    pred_n = np.linalg.norm(pred, axis=-1)
    gt_n = np.linalg.norm(gt, axis=-1)
    valid = gt_n > 1e-6
    if not np.any(valid):
        return {
            "n_valid": 0,
            "cos_mean": float("nan"),
            "cos_median": float("nan"),
            "gain_ratio_mean": float("nan"),
            "gain_ratio_median": float("nan"),
            "gain_dist_mean": float("nan"),
            "gain_dist_median": float("nan"),
            "log_gain_abs_mean": float("nan"),
            "rel_l2_mean": float("nan"),
            "pred_norm_mean": float(np.mean(pred_n)),
            "gt_norm_mean": float(np.mean(gt_n)),
        }
    p = pred[valid]
    g = gt[valid]
    pn = pred_n[valid]
    gn = gt_n[valid]
    cos = np.sum(p * g, axis=-1) / np.maximum(pn * gn, eps)
    cos = np.clip(cos, -1.0, 1.0)
    gain = pn / np.maximum(gn, eps)
    gain_dist = np.abs(gain - 1.0)
    log_gain = np.abs(np.log(np.maximum(gain, 1e-6)))
    rel_l2 = np.linalg.norm(p - g, axis=-1) / np.maximum(gn, eps)
    return {
        "n_valid": int(np.sum(valid)),
        "cos_mean": float(np.mean(cos)),
        "cos_median": float(np.median(cos)),
        "gain_ratio_mean": float(np.mean(gain)),
        "gain_ratio_median": float(np.median(gain)),
        "gain_dist_mean": float(np.mean(gain_dist)),
        "gain_dist_median": float(np.median(gain_dist)),
        "log_gain_abs_mean": float(np.mean(log_gain)),
        "rel_l2_mean": float(np.mean(rel_l2)),
        "pred_norm_mean": float(np.mean(pn)),
        "gt_norm_mean": float(np.mean(gn)),
    }


def verify_t0_leakage_and_parity(task_name: str, seed: int) -> dict[str, Any]:
    """Run hard 10s pre-flight assertions: exact restore, zero t=0 leakage, 5-key arm parity."""
    restore_info = verify_exact_state_restore(task_name, seed=seed)

    # Zero t=0 leakage check across 3 identical-seed fresh resets (representing distinct arms/regimes)
    t0_obs: dict[str, np.ndarray] = {}
    arm_cfgs: dict[str, dict[str, Any]] = {}
    fixed_ep_seed = seed * 10000 + 42
    for arm in PART0_ARMS:
        env = MuJoCoTaskEnv(task_name, seed=seed)
        t0_obs[arm] = env.reset(episode_seed=fixed_ep_seed)
        arm_cfgs[arm] = env.arm_parity_config()

    t0_res = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name=f"{task_name}:t=0")
    parity_res = th.assert_arm_parity(arm_cfgs)
    return {
        "restore": restore_info,
        "t0_leakage": t0_res,
        "arm_parity": parity_res,
    }


def train_online_arm(
    task_name: str,
    arm: str,
    seed: int,
    total_steps: int,
    seed_steps: int,
    eval_episodes: int,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[TDMPC2Agent, dict[str, Any]]:
    """Train one TD-MPC2 arm strictly online from scratch and time training + inference."""
    _set_strict_fp32_all(seed)
    env = MuJoCoTaskEnv(task_name, seed=seed)
    cfg = TDMPC2Config(
        arm=arm,
        horizon=args.horizon,
        plan_horizon=args.plan_horizon,
        batch_size=args.batch_size,
        intalign_eps=args.eps,
        lambda_act=args.lambda_act,
        lambda_tan=args.lambda_tan,
        noisy_latent_sigma=args.noisy_sigma,
        mppi_iterations=args.mppi_iters,
        mppi_samples=args.mppi_samples,
    )
    agent = TDMPC2Agent(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        cfg=cfg,
        device=device,
        total_steps=max(total_steps - seed_steps, 1),
    )
    buf = EpisodeReplayBuffer(obs_dim=env.obs_dim, action_dim=env.action_dim, capacity=max(total_steps + 2000, 50_000))
    sample_rng = np.random.default_rng(seed + 777)
    act_rng = np.random.default_rng(seed + 1337)

    ep_id = 0
    obs = env.reset(episode_seed=seed * 10000 + ep_id)
    agent.reset_planner()
    ep_ret = 0.0
    ep_succ = 0.0
    train_ep_returns: list[float] = []
    train_ep_successes: list[float] = []

    update_wall_s = 0.0
    n_updates = 0
    plan_wall_s = 0.0
    n_plans = 0
    last_metrics: dict[str, float] = {}
    # Time a clean 200-step window near the end (after warmup) without per-step sync overhead
    timing_start = max(seed_steps + 200, total_steps - 250)
    timing_end = min(total_steps, timing_start + 200)

    _sync_cuda(device)
    t_train_start = time.perf_counter()

    for step in range(total_steps):
        do_time = (timing_start <= step < timing_end)
        if step < seed_steps:
            action = act_rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
        else:
            if do_time:
                _sync_cuda(device)
                tp0 = time.perf_counter()
                action = agent.plan(obs, eval_mode=False)
                _sync_cuda(device)
                plan_wall_s += time.perf_counter() - tp0
                n_plans += 1
            else:
                action = agent.plan(obs, eval_mode=False)

        next_obs, reward, done, info = env.step(action)
        buf.add(obs, action, reward, next_obs, done, ep_id)
        ep_ret += reward
        ep_succ = max(ep_succ, float(info.get("success", 0.0)))
        obs = next_obs

        if step >= seed_steps and buf.size > cfg.batch_size + cfg.horizon + 2:
            batch = buf.sample_chunks(cfg.batch_size, cfg.horizon, sample_rng, device)
            if do_time:
                _sync_cuda(device)
                tu0 = time.perf_counter()
                last_metrics = agent.update(batch)
                _sync_cuda(device)
                update_wall_s += time.perf_counter() - tu0
                n_updates += 1
            else:
                last_metrics = agent.update(batch)

        if done:
            train_ep_returns.append(float(ep_ret))
            train_ep_successes.append(float(ep_succ))
            ep_id += 1
            obs = env.reset(episode_seed=seed * 10000 + ep_id)
            agent.reset_planner()
            ep_ret = 0.0
            ep_succ = 0.0

    _sync_cuda(device)
    total_train_wall_s = time.perf_counter() - t_train_start

    # Dedicated clean inference/planning wall-clock benchmark (200 MPPI calls) + H=3 vs H=5 & Q-overestimation audit (P0-3)
    eval_env = MuJoCoTaskEnv(task_name, seed=seed + 50000)
    eval_returns: list[float] = []
    eval_successes: list[float] = []
    eval_ep_seeds: list[int] = []
    bench_plan_times_ms: list[float] = []
    q_preds_all: list[float] = []
    mc_returns_all: list[float] = []

    for ei in range(eval_episodes):
        ep_seed = seed * 100000 + 80000 + ei
        eval_ep_seeds.append(ep_seed)
        e_obs = eval_env.reset(episode_seed=ep_seed)
        agent.reset_planner()
        e_ret = 0.0
        e_succ = 0.0
        e_done = False
        ep_rews: list[float] = []
        ep_qpreds: list[float] = []
        step_i = 0
        while not e_done:
            if len(bench_plan_times_ms) < 200:
                _sync_cuda(device)
                tb0 = time.perf_counter()
                e_act = agent.plan(e_obs, eval_mode=True, horizon_override=args.plan_horizon)
                _sync_cuda(device)
                bench_plan_times_ms.append((time.perf_counter() - tb0) * 1000.0)
            else:
                e_act = agent.plan(e_obs, eval_mode=True, horizon_override=args.plan_horizon)
            if step_i % 10 == 0:
                with torch.no_grad():
                    ot = torch.as_tensor(e_obs, dtype=torch.float32, device=device).unsqueeze(0)
                    at = torch.as_tensor(e_act, dtype=torch.float32, device=device).unsqueeze(0)
                    zv = agent.model.encode(ot)
                    qv = float(agent.model.predict_q(zv, at, target=False, mode="avg").item())
                    ep_qpreds.append((step_i, qv))
            e_obs, e_r, e_done, e_info = eval_env.step(e_act)
            ep_rews.append(float(e_r))
            e_ret += e_r
            e_succ = max(e_succ, float(e_info.get("success", 0.0)))
            step_i += 1
        # Compute discounted MC returns from recorded episode rewards to audit Q-overestimation (MRS.Q check)
        gamma = cfg.discount
        G_arr = np.zeros(len(ep_rews), dtype=np.float64)
        running_g = 0.0
        for idx_r in range(len(ep_rews) - 1, -1, -1):
            running_g = ep_rews[idx_r] + gamma * running_g
            G_arr[idx_r] = running_g
        for st_idx, qv in ep_qpreds:
            if st_idx < len(G_arr):
                q_preds_all.append(qv)
                mc_returns_all.append(float(G_arr[st_idx]))
        eval_returns.append(float(e_ret))
        eval_successes.append(float(e_succ))

    # P0-3: Also evaluate MPPI at H=5 on 2 disjoint held-out episodes to check H=3 vs H=5 horizon scaling
    eval_h5_returns: list[float] = []
    eval_h5_successes: list[float] = []
    n_h5_eps = min(2, max(1, eval_episodes))
    for ei in range(n_h5_eps):
        ep_seed = seed * 100000 + 85000 + ei
        e_obs = eval_env.reset(episode_seed=ep_seed)
        agent.reset_planner()
        e_ret = 0.0
        e_succ = 0.0
        e_done = False
        while not e_done:
            e_act = agent.plan(e_obs, eval_mode=True, horizon_override=5)
            e_obs, e_r, e_done, e_info = eval_env.step(e_act)
            e_ret += e_r
            e_succ = max(e_succ, float(e_info.get("success", 0.0)))
        eval_h5_returns.append(float(e_ret))
        eval_h5_successes.append(float(e_succ))

    q_overest_mean = float(np.mean(np.asarray(q_preds_all) - np.asarray(mc_returns_all))) if q_preds_all else 0.0
    mc_ret_mean = float(np.mean(mc_returns_all)) if mc_returns_all else 0.0
    q_pred_mean = float(np.mean(q_preds_all)) if q_preds_all else 0.0

    param_count = sum(p.numel() for p in agent.model.parameters())
    summary = {
        "arm": arm,
        "task": task_name,
        "seed": int(seed),
        "total_steps": int(total_steps),
        "seed_steps": int(seed_steps),
        "n_updates": int(agent.update_step),
        "param_count": int(param_count),
        "total_train_wall_s": float(total_train_wall_s),
        "update_wall_s_window": float(update_wall_s),
        "ms_per_update": float(1000.0 * update_wall_s / max(n_updates, 1)),
        "train_plan_ms_per_step": float(1000.0 * plan_wall_s / max(n_plans, 1)),
        "eval_plan_ms_per_step_mean": float(np.mean(bench_plan_times_ms)) if bench_plan_times_ms else 0.0,
        "eval_plan_ms_per_step_median": float(np.median(bench_plan_times_ms)) if bench_plan_times_ms else 0.0,
        "eval_episodes": int(eval_episodes),
        "unique_eval_ep_seeds": len(set(eval_ep_seeds)),
        "eval_return_mean": float(np.mean(eval_returns)),
        "eval_return_std": float(np.std(eval_returns)),
        "eval_success_rate_pct": float(100.0 * np.mean(eval_successes)),
        "eval_h5_return_mean": float(np.mean(eval_h5_returns)),
        "eval_h5_success_rate_pct": float(100.0 * np.mean(eval_h5_successes)),
        "q_pred_mean": q_pred_mean,
        "mc_discounted_return_mean": mc_ret_mean,
        "q_overestimation_mean": q_overest_mean,
        "train_last5_return_mean": float(np.mean(train_ep_returns[-5:])) if train_ep_returns else 0.0,
        "nan_or_inf_count": int(agent.nan_or_inf_count),
        "last_update_metrics": last_metrics,
        "diag_history_tail": agent.diag_history[-5:],
    }
    return agent, summary


def collect_shared_gt_counterfactual_dataset(
    task_name: str,
    collector_agent: TDMPC2Agent,
    seed: int,
    n_trajs: int,
    max_depth: int,
    n_cf_dirs: int,
    eps: float,
) -> dict[str, Any]:
    """Collect shared held-out real MuJoCo trajectory segments & exact simulator counterfactuals.

    All arms are evaluated on this EXACT SAME physical dataset (zero distribution-shift confound).
    For each trajectory i in 0..n_trajs-1:
      - Factual trajectory: s_0, a_0, s_1, a_1, ..., s_{max_depth+1} (length max_depth+2 obs, max_depth+1 acts)
      - Single-step counterfactual at every depth k in 0..max_depth, direction m in 0..n_cf_dirs-1:
          restore exact MuJoCo state X_k, step (a_k + da_{i,k,m}) -> s_{k+1}^{cf}, r_{k}^{cf}
      - Multi-step propagated counterfactual from t=0, direction m in 0..n_cf_dirs-1:
          restore exact MuJoCo state X_0, step (a_0 + da_{i,0,m}), then factual a_1..a_{max_depth-1}
          -> s_1^{prop}, ..., s_{max_depth}^{prop}
    """
    env = MuJoCoTaskEnv(task_name, seed=seed + 90000)
    rng = np.random.default_rng(seed + 424242)
    torch_gen = torch.Generator(device="cpu").manual_seed(seed + 424242)

    L = max_depth + 1  # number of action steps: k = 0, 1, ..., max_depth
    obs_seq = np.zeros((n_trajs, L + 1, env.obs_dim), dtype=np.float32)
    act_seq = np.zeros((n_trajs, L, env.action_dim), dtype=np.float32)
    rew_seq = np.zeros((n_trajs, L), dtype=np.float32)

    cf_da = np.zeros((n_trajs, L, n_cf_dirs, env.action_dim), dtype=np.float32)
    gt_cf_next_obs = np.zeros((n_trajs, L, n_cf_dirs, env.obs_dim), dtype=np.float32)
    gt_cf_rew_diff = np.zeros((n_trajs, L, n_cf_dirs), dtype=np.float32)

    gt_prop_obs = np.zeros((n_trajs, max_depth, n_cf_dirs, env.obs_dim), dtype=np.float32)

    restore_max_err = 0.0
    traj_idx = 0
    ep_idx = 0
    segs_per_ep = 3 if env.spec.max_steps >= 100 else 1
    stride = max(L + 5, (env.spec.max_steps - L - 15) // max(segs_per_ep, 1))

    while traj_idx < n_trajs:
        ep_seed = seed * 100000 + 200000 + ep_idx
        ep_idx += 1
        obs = env.reset(episode_seed=ep_seed)
        collector_agent.reset_planner()
        done = False

        for seg_i in range(segs_per_ep):
            if traj_idx >= n_trajs or done:
                break
            gap = int(rng.integers(5, 16)) if seg_i == 0 else int(rng.integers(max(5, stride // 2), max(6, stride)))
            for _ in range(gap):
                a = collector_agent.plan(obs, eval_mode=False)
                obs, _, done, _ = env.step(a)
                if done:
                    break
            if done:
                break

            # Record L+1 states and L factual steps + exact MuJoCo snapshots
            snaps: list[dict[str, Any]] = []
            seg_obs = [obs.copy()]
            seg_act: list[np.ndarray] = []
            seg_rew: list[float] = []
            aborted = False
            for k in range(L):
                snaps.append(env.get_sim_state())
                a_k = collector_agent.plan(obs, eval_mode=False)
                next_obs, r_k, done, _ = env.step(a_k)
                seg_act.append(a_k.copy())
                seg_rew.append(float(r_k))
                seg_obs.append(next_obs.copy())
                obs = next_obs
                if done and k < L - 1:
                    aborted = True
                    break
            if aborted:
                break

            obs_seq[traj_idx] = np.stack(seg_obs, axis=0)
            act_seq[traj_idx] = np.stack(seg_act, axis=0)
            rew_seq[traj_idx] = np.asarray(seg_rew, dtype=np.float32)

            # Save end-of-segment simulator state so we can continue this episode after counterfactual branching
            end_snap = env.get_sim_state()

            # Sample box-feasible counterfactual perturbations for every depth k=0..max_depth
            a_t = torch.from_numpy(act_seq[traj_idx]).unsqueeze(1).expand(L, n_cf_dirs, env.action_dim).contiguous()
            da_t = sample_box_feasible_action_perturbation(a_t, eps=eps, generator=torch_gen)
            cf_da[traj_idx] = da_t.numpy()

            # 1. Single-step MuJoCo counterfactuals at each depth k=0..max_depth
            for k in range(L):
                if traj_idx < 3 and k == 0:
                    env.set_sim_state(snaps[k])
                    chk_obs, _, _, _ = env.step(seg_act[k])
                    restore_max_err = max(restore_max_err, float(np.max(np.abs(chk_obs - seg_obs[k + 1]))))

                for m in range(n_cf_dirs):
                    env.set_sim_state(snaps[k])
                    a_cf = seg_act[k] + cf_da[traj_idx, k, m]
                    obs_cf, r_cf, _, _ = env.step(a_cf)
                    gt_cf_next_obs[traj_idx, k, m] = obs_cf
                    gt_cf_rew_diff[traj_idx, k, m] = float(r_cf - seg_rew[k])

            # 2. Multi-step propagated MuJoCo counterfactuals from t=0 (perturb a_0, keep a_1..a_{max_depth-1} factual)
            for m in range(n_cf_dirs):
                env.set_sim_state(snaps[0])
                a0_cf = seg_act[0] + cf_da[traj_idx, 0, m]
                o_p, _, _, _ = env.step(a0_cf)
                gt_prop_obs[traj_idx, 0, m] = o_p
                for step_j in range(1, max_depth):
                    o_p, _, _, _ = env.step(seg_act[step_j])
                    gt_prop_obs[traj_idx, step_j, m] = o_p

            # Restore end-of-segment state to continue rolling out next segment cleanly
            env.set_sim_state(end_snap)
            traj_idx += 1

    dataset_fingerprint = hashlib.sha256(obs_seq.tobytes() + act_seq.tobytes() + cf_da.tobytes()).hexdigest()[:16]
    return {
        "task": task_name,
        "n_trajs": int(n_trajs),
        "max_depth": int(max_depth),
        "n_cf_dirs": int(n_cf_dirs),
        "eps": float(eps),
        "restore_max_err": float(restore_max_err),
        "fingerprint": dataset_fingerprint,
        "obs_seq": obs_seq,
        "act_seq": act_seq,
        "rew_seq": rew_seq,
        "cf_da": cf_da,
        "gt_cf_next_obs": gt_cf_next_obs,
        "gt_cf_rew_diff": gt_cf_rew_diff,
        "gt_prop_obs": gt_prop_obs,
    }


@torch.no_grad()
def evaluate_model_on_gt_microscope(
    agent: TDMPC2Agent,
    ds: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a trained world model on the exact MuJoCo counterfactual dataset + Theorem 3 checks."""
    model = agent.model
    model.eval()

    obs_seq = torch.as_tensor(ds["obs_seq"], dtype=torch.float32, device=device)          # (N, L+1, obs)
    act_seq = torch.as_tensor(ds["act_seq"], dtype=torch.float32, device=device)          # (N, L, A)
    cf_da = torch.as_tensor(ds["cf_da"], dtype=torch.float32, device=device)              # (N, L, M, A)
    gt_cf_obs = torch.as_tensor(ds["gt_cf_next_obs"], dtype=torch.float32, device=device) # (N, L, M, obs)
    gt_cf_rew_diff = ds["gt_cf_rew_diff"]                                                 # (N, L, M)
    gt_prop_obs = torch.as_tensor(ds["gt_prop_obs"], dtype=torch.float32, device=device)  # (N, max_depth, M, obs)

    N, L, M, A = cf_da.shape
    max_depth = ds["max_depth"]
    D = model.latent_dim

    # 1. Encode all true observations s_0..s_L -> z_true (N, L+1, D)
    z_true = model.encode(obs_seq)  # (N, L+1, D)

    # 2. Open-loop factual rollout from z_0 -> z_hat[0..L]
    z_hats: list[torch.Tensor] = [z_true[:, 0, :]]
    for k in range(L):
        z_hats.append(model.next_latent(z_hats[-1], act_seq[:, k, :]))
    z_hat_all = torch.stack(z_hats, dim=1)  # (N, L+1, D)

    # Factual open-loop MSE at every depth k=1..L (includes G27 1-step MSE at k=1!)
    factual_mse_by_depth: dict[str, float] = {}
    for k in range(1, L + 1):
        mse_k = float(torch.mean((z_hat_all[:, k, :] - z_true[:, k, :]) ** 2).item())
        factual_mse_by_depth[f"k={k}"] = mse_k

    # 3. Single-step counterfactual at every depth k = 0..max_depth (Depth-0 anchor vs Depth-k rollout)
    by_depth: dict[str, Any] = {}
    for k in range(L):
        # Ground-truth latent displacement: h(s_{k+1}^{cf}) - h(s_{k+1}^{fact})
        z_gt_fact = z_true[:, k + 1, :].unsqueeze(1).expand(N, M, D)
        z_gt_cf = model.encode(gt_cf_obs[:, k, :, :])  # (N, M, D)
        delta_gt = (z_gt_cf - z_gt_fact).reshape(N * M, D).cpu().numpy()

        # Depth-0 anchor prediction: d(z_k, a_k + da) - d(z_k, a_k)
        z_k_d0 = z_true[:, k, :].unsqueeze(1).expand(N, M, D).reshape(N * M, D)
        a_k_fact = act_seq[:, k, :].unsqueeze(1).expand(N, M, A).reshape(N * M, A)
        a_k_cf = (act_seq[:, k, :].unsqueeze(1) + cf_da[:, k, :, :]).reshape(N * M, A)

        d0_fact = model.next_latent(z_k_d0, a_k_fact)
        d0_cf = model.next_latent(z_k_d0, a_k_cf)
        delta_d0 = (d0_cf - d0_fact).cpu().numpy()

        # Depth-k open-loop rollout prediction: d(z_hat_{0->k}, a_k + da) - d(z_hat_{0->k}, a_k)
        z_k_dk = z_hat_all[:, k, :].unsqueeze(1).expand(N, M, D).reshape(N * M, D)
        dk_fact = model.next_latent(z_k_dk, a_k_fact)
        dk_cf = model.next_latent(z_k_dk, a_k_cf)
        delta_dk = (dk_cf - dk_fact).cpu().numpy()

        # Reward counterfactual correlation (d0 vs dk)
        r_d0_diff = (model.predict_reward(z_k_d0, a_k_cf) - model.predict_reward(z_k_d0, a_k_fact)).squeeze(-1).cpu().numpy()
        r_dk_diff = (model.predict_reward(z_k_dk, a_k_cf) - model.predict_reward(z_k_dk, a_k_fact)).squeeze(-1).cpu().numpy()
        r_gt_diff = gt_cf_rew_diff[:, k, :].reshape(N * M)
        r_std_gt = float(np.std(r_gt_diff))
        corr_r_d0 = float(np.corrcoef(r_d0_diff, r_gt_diff)[0, 1]) if (r_std_gt > 1e-8 and np.std(r_d0_diff) > 1e-8) else 0.0
        corr_r_dk = float(np.corrcoef(r_dk_diff, r_gt_diff)[0, 1]) if (r_std_gt > 1e-8 and np.std(r_dk_diff) > 1e-8) else 0.0

        m_d0 = _cosine_and_gain(delta_d0, delta_gt)
        m_dk = _cosine_and_gain(delta_dk, delta_gt)
        # Also directly compare depth-k vs depth-0 anchor (internal consistency error)
        m_dk_vs_d0 = _cosine_and_gain(delta_dk, delta_d0)

        by_depth[f"k={k}"] = {
            "d0_vs_gt": m_d0,
            "dk_vs_gt": m_dk,
            "dk_vs_d0_anchor": m_dk_vs_d0,
            "delta_cos_d0_minus_dk": float(m_d0["cos_mean"] - m_dk["cos_mean"]),
            "delta_gain_dist_dk_minus_d0": float(m_dk["gain_dist_mean"] - m_d0["gain_dist_mean"]),
            "delta_rel_l2_dk_minus_d0": float(m_dk["rel_l2_mean"] - m_d0["rel_l2_mean"]),
            "reward_cf_corr_d0": corr_r_d0,
            "reward_cf_corr_dk": corr_r_dk,
        }

    # 4. Multi-step propagated counterfactual from t=0 to t=1..max_depth (tests Theorem 2 & L_tan!)
    propagated_by_depth: dict[str, Any] = {}
    z_prop = z_true[:, 0, :].unsqueeze(1).expand(N, M, D).reshape(N * M, D)
    a0_cf = (act_seq[:, 0, :].unsqueeze(1) + cf_da[:, 0, :, :]).reshape(N * M, A)
    z_prop = model.next_latent(z_prop, a0_cf)
    for step_j in range(max_depth):
        if step_j > 0:
            aj_fact = act_seq[:, step_j, :].unsqueeze(1).expand(N, M, A).reshape(N * M, A)
            z_prop = model.next_latent(z_prop, aj_fact)
        z_wm_fact = z_hat_all[:, step_j + 1, :].unsqueeze(1).expand(N, M, D).reshape(N * M, D)
        delta_wm_prop = (z_prop - z_wm_fact).cpu().numpy()

        z_gt_prop = model.encode(gt_prop_obs[:, step_j, :, :]).reshape(N * M, D)
        z_gt_fact = z_true[:, step_j + 1, :].unsqueeze(1).expand(N, M, D).reshape(N * M, D)
        delta_gt_prop = (z_gt_prop - z_gt_fact).cpu().numpy()

        propagated_by_depth[f"k={step_j + 1}"] = _cosine_and_gain(delta_wm_prop, delta_gt_prop)

    # 5. Theorem 3 & P0-2 Diagnostics:
    #    - Raw z+u_k negative-coordinate violation rate vs simplex_safe_step (0.0%!) vs isotropic ALR
    #    - 1-step u^(1) vs 2-step Krylov u^(2) capture of 1-step col(J_a) and 2-step col([J_a, J_z J_a])
    #    - Calibrated ||E_k J_a||_F^2 error metric (P0-2)
    n_t3 = min(24, N)
    z0_t3 = z_true[:n_t3, 0, :]       # (n_t3, D)
    z1_t3 = z_true[:n_t3, 1, :]       # (n_t3, D)
    z2_t3 = z_true[:n_t3, 2, :]       # (n_t3, D)
    a0_t3 = act_seq[:n_t3, 0, :]      # (n_t3, A)
    a1_t3 = act_seq[:n_t3, 1, :]      # (n_t3, A)
    da0_t3 = cf_da[:n_t3, 0, 0, :]    # (n_t3, A)

    d_base0 = model.next_latent(z0_t3, a0_t3)
    u_ctrl1 = model.next_latent(z0_t3, a0_t3 + da0_t3) - d_base0  # 1-step pushed-forward tangent u_1^(1)

    alpha1, raw_neg_frac_u1, safe_neg_frac_u1, safe_simplex_err = simplex_safe_step(
        z1_t3, z1_t3, u_ctrl1, simnorm_dim=model.simnorm_dim
    )
    d_base1 = model.next_latent(z1_t3, a1_t3)
    u_krylov2 = model.next_latent(z1_t3 + alpha1 * u_ctrl1, a1_t3) - d_base1  # 2-step Krylov tangent u_2^(2)

    # Isotropic R^d probe matched in L2 norm to u_ctrl1
    gen_t3 = torch.Generator(device=device).manual_seed(2026)
    v_iso = torch.randn(u_ctrl1.shape, device=device, dtype=torch.float32, generator=gen_t3)
    v_iso = v_iso / torch.clamp(v_iso.norm(dim=-1, keepdim=True), min=1e-8)
    u_iso = v_iso * u_ctrl1.norm(dim=-1, keepdim=True)

    G = D // model.simnorm_dim
    V = model.simnorm_dim
    err_ctrl_raw_simplex = float(((z1_t3 + u_ctrl1).view(n_t3, G, V).sum(dim=-1) - 1.0).abs().max().item())
    err_iso_simplex = float(((z1_t3 + u_iso).view(n_t3, G, V).sum(dim=-1) - 1.0).abs().max().item())
    iso_neg_frac = float(((z1_t3 + u_iso) < 0.0).any(dim=-1).float().mean().item())

    # Subspace capture & calibrated ||E_k J_a||_F^2 (comparing J_a(z_hat_3) vs J_a(z_3))
    ctrl_capture_u1_on_Ja: list[float] = []
    ctrl_capture_iso_on_Ja: list[float] = []
    krylov_capture_on_2step: list[float] = []
    u1_capture_on_2step: list[float] = []
    ek_ja_frob_sq: list[float] = []
    ja_d0_frob_sq: list[float] = []

    eps_jac = 0.02
    eye_a = torch.eye(A, device=device, dtype=torch.float32) * eps_jac
    z3_d0 = z_true[:n_t3, 3, :]
    z3_dk = z_hat_all[:n_t3, 3, :]
    a3_t3 = act_seq[:n_t3, 3, :]

    for i in range(n_t3):
        zi = z0_t3[i : i + 1].expand(A, D)
        ai = a0_t3[i : i + 1].expand(A, A)
        a_plus = torch.clamp(ai + eye_a, -1.0, 1.0)
        a_minus = torch.clamp(ai - eye_a, -1.0, 1.0)
        J_a0 = (model.next_latent(zi, a_plus) - model.next_latent(zi, a_minus)).T / (2.0 * eps_jac)  # (D, A)
        Q1, _ = torch.linalg.qr(J_a0, mode="reduced")

        # 2-step Krylov basis [J_a(z1, a1), J_z(z1, a1) J_a(z0, a0)] at step 2
        z1i = z1_t3[i : i + 1].expand(A, D)
        a1i = a1_t3[i : i + 1].expand(A, A)
        J_a1 = (model.next_latent(z1i, torch.clamp(a1i + eye_a, -1.0, 1.0)) - model.next_latent(z1i, torch.clamp(a1i - eye_a, -1.0, 1.0))).T / (2.0 * eps_jac)
        # Push columns of J_a0 forward through dynamics at (z1, a1) with simplex-safe scaling
        cols_a0 = (J_a0 * (2.0 * eps_jac)).T  # (A, D)
        al_c, _, _, _ = simplex_safe_step(z1i, z1i, cols_a0, simnorm_dim=model.simnorm_dim)
        Jz_Ja = (model.next_latent(z1i + al_c * cols_a0, a1i) - model.next_latent(z1i, a1i)).T / torch.clamp(al_c.T, min=1e-6)
        Q2, _ = torch.linalg.qr(torch.cat([J_a1, Jz_Ja], dim=1), mode="reduced")

        uc = u_ctrl1[i]
        uk = u_krylov2[i]
        ui = u_iso[i]
        if float((uc @ uc).item()) > 1e-12:
            p1 = Q1.T @ uc
            ctrl_capture_u1_on_Ja.append(float((p1 @ p1).item() / (uc @ uc).item()))
            p2 = Q2.T @ uc
            u1_capture_on_2step.append(float((p2 @ p2).item() / (uc @ uc).item()))
        if float((uk @ uk).item()) > 1e-12:
            pk = Q2.T @ uk
            krylov_capture_on_2step.append(float((pk @ pk).item() / (uk @ uk).item()))
        if float((ui @ ui).item()) > 1e-12:
            pi_v = Q1.T @ ui
            ctrl_capture_iso_on_Ja.append(float((pi_v @ pi_v).item() / (ui @ ui).item()))

        # Calibrated ||E_3 J_a||_F^2 where E_3 = J_a(z_hat_3, a_3) - J_a(z_3, a_3)
        z3i_d0 = z3_d0[i : i + 1].expand(A, D)
        z3i_dk = z3_dk[i : i + 1].expand(A, D)
        a3i = a3_t3[i : i + 1].expand(A, A)
        a3p = torch.clamp(a3i + eye_a, -1.0, 1.0)
        a3m = torch.clamp(a3i - eye_a, -1.0, 1.0)
        J3_d0 = (model.next_latent(z3i_d0, a3p) - model.next_latent(z3i_d0, a3m)) / (2.0 * eps_jac)
        J3_dk = (model.next_latent(z3i_dk, a3p) - model.next_latent(z3i_dk, a3m)) / (2.0 * eps_jac)
        ek_ja_frob_sq.append(float(((J3_dk - J3_d0) ** 2).sum().item()))
        ja_d0_frob_sq.append(float((J3_d0 ** 2).sum().item()))

    mean_cap_int = float(np.mean(ctrl_capture_u1_on_Ja)) if ctrl_capture_u1_on_Ja else 0.0
    mean_cap_iso = float(np.mean(ctrl_capture_iso_on_Ja)) if ctrl_capture_iso_on_Ja else 0.0
    mean_ja_norm = float(np.sqrt(np.mean(ja_d0_frob_sq))) if ja_d0_frob_sq else 0.0
    mean_ek_ja_sq = float(np.mean(ek_ja_frob_sq)) if ek_ja_frob_sq else 0.0
    rel_ek_ja_sq = float(mean_ek_ja_sq / max(float(np.mean(ja_d0_frob_sq)), 1e-12)) if ja_d0_frob_sq else 0.0

    # Aggregate depth k=1..max_depth summary (plus explicit k=0 and k=3 checks per P0-3!)
    ks = [f"k={k}" for k in range(1, L)]
    k0_cos_d0 = float(by_depth["k=0"]["d0_vs_gt"]["cos_mean"])
    k3_cos_d0 = float(by_depth["k=3"]["d0_vs_gt"]["cos_mean"]) if "k=3" in by_depth else k0_cos_d0
    k3_cos_dk = float(by_depth["k=3"]["dk_vs_gt"]["cos_mean"]) if "k=3" in by_depth else k0_cos_d0
    agg = {
        "k0_cos_d0": k0_cos_d0,
        "k3_cos_d0": k3_cos_d0,
        "k3_cos_dk": k3_cos_dk,
        "k3_delta_cos_d0_minus_dk": float(k3_cos_d0 - k3_cos_dk),
        "k0_minus_k3_dk_cos": float(k0_cos_d0 - k3_cos_dk),
        "mean_k1_k4_cos_d0": float(np.mean([by_depth[k]["d0_vs_gt"]["cos_mean"] for k in ks])),
        "mean_k1_k4_cos_dk": float(np.mean([by_depth[k]["dk_vs_gt"]["cos_mean"] for k in ks])),
        "mean_k1_k4_delta_cos": float(np.mean([by_depth[k]["delta_cos_d0_minus_dk"] for k in ks])),
        "max_k1_k4_delta_cos": float(np.max([by_depth[k]["delta_cos_d0_minus_dk"] for k in ks])),
        "mean_k1_k4_gain_dist_d0": float(np.mean([by_depth[k]["d0_vs_gt"]["gain_dist_mean"] for k in ks])),
        "mean_k1_k4_gain_dist_dk": float(np.mean([by_depth[k]["dk_vs_gt"]["gain_dist_mean"] for k in ks])),
        "mean_k1_k4_delta_gain_dist": float(np.mean([by_depth[k]["delta_gain_dist_dk_minus_d0"] for k in ks])),
        "max_k1_k4_delta_gain_dist": float(np.max([by_depth[k]["delta_gain_dist_dk_minus_d0"] for k in ks])),
        "mean_k1_k4_rel_l2_d0": float(np.mean([by_depth[k]["d0_vs_gt"]["rel_l2_mean"] for k in ks])),
        "mean_k1_k4_rel_l2_dk": float(np.mean([by_depth[k]["dk_vs_gt"]["rel_l2_mean"] for k in ks])),
        "mean_k1_k4_prop_cos": float(np.mean([propagated_by_depth[k]["cos_mean"] for k in ks])),
        "mean_k1_k4_prop_gain_dist": float(np.mean([propagated_by_depth[k]["gain_dist_mean"] for k in ks])),
        "mean_k1_k4_prop_rel_l2": float(np.mean([propagated_by_depth[k]["rel_l2_mean"] for k in ks])),
        "mean_d0_pred_norm": float(np.mean([by_depth[k]["d0_vs_gt"]["pred_norm_mean"] for k in ks])),
        "mean_ja_frob_norm": mean_ja_norm,
        "ek_ja_frob_sq_k3": mean_ek_ja_sq,
        "rel_ek_ja_frob_sq_k3": rel_ek_ja_sq,
        "factual_1step_mse": factual_mse_by_depth["k=1"],
    }

    return {
        "factual_mse_by_depth": factual_mse_by_depth,
        "by_depth": by_depth,
        "propagated_by_depth": propagated_by_depth,
        "aggregate_k1_k4": agg,
        "theorem3_diagnostics": {
            "action_dim": int(A),
            "latent_dim": int(D),
            "theoretical_iso_capture_da_over_d": float(A / D),
            "raw_u1_neg_coord_violation_frac": raw_neg_frac_u1,
            "simplex_safe_u1_neg_coord_violation_frac": safe_neg_frac_u1,
            "iso_alr_neg_coord_violation_frac": iso_neg_frac,
            "intalign_raw_simplex_sum_max_err": err_ctrl_raw_simplex,
            "intalign_safe_simplex_sum_max_err": safe_simplex_err,
            "iso_alr_simplex_sum_max_err": err_iso_simplex,
            "intalign_u1_capture_on_Ja": mean_cap_int,
            "iso_alr_capture_on_Ja": mean_cap_iso,
            "variance_efficiency_ratio": float(mean_cap_int / max(mean_cap_iso, 1e-8)),
            "u1_capture_on_2step_krylov_subspace": float(np.mean(u1_capture_on_2step)) if u1_capture_on_2step else 0.0,
            "u2_krylov_capture_on_2step_subspace": float(np.mean(krylov_capture_on_2step)) if krylov_capture_on_2step else 0.0,
            "ek_ja_frob_sq_k3": mean_ek_ja_sq,
            "ja_d0_frob_norm_k3": mean_ja_norm,
            "rel_ek_ja_frob_sq_k3": rel_ek_ja_sq,
        },
    }


def _save_dataset_npz(path: Path, ds: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        obs_seq=ds["obs_seq"],
        act_seq=ds["act_seq"],
        rew_seq=ds["rew_seq"],
        cf_da=ds["cf_da"],
        gt_cf_next_obs=ds["gt_cf_next_obs"],
        gt_cf_rew_diff=ds["gt_cf_rew_diff"],
        gt_prop_obs=ds["gt_prop_obs"],
        meta=np.array(
            [
                ds["task"],
                str(ds["n_trajs"]),
                str(ds["max_depth"]),
                str(ds["n_cf_dirs"]),
                str(ds["eps"]),
                str(ds["restore_max_err"]),
                ds["fingerprint"],
            ],
            dtype=object,
        ),
    )


def _load_dataset_npz(path: Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=True)
    meta = z["meta"]
    return {
        "task": str(meta[0]),
        "n_trajs": int(meta[1]),
        "max_depth": int(meta[2]),
        "n_cf_dirs": int(meta[3]),
        "eps": float(meta[4]),
        "restore_max_err": float(meta[5]),
        "fingerprint": str(meta[6]),
        "obs_seq": z["obs_seq"],
        "act_seq": z["act_seq"],
        "rew_seq": z["rew_seq"],
        "cf_da": z["cf_da"],
        "gt_cf_next_obs": z["gt_cf_next_obs"],
        "gt_cf_rew_diff": z["gt_cf_rew_diff"],
        "gt_prop_obs": z["gt_prop_obs"],
    }


def _safe_closure(van_gap: float, meth_gap: float) -> float:
    if abs(van_gap) < 1e-8:
        return 0.0
    return float((van_gap - meth_gap) / van_gap)


def main() -> int:
    import json

    ap = argparse.ArgumentParser(description="AR104-12 Part 0 Ground-Truth MuJoCo Counterfactual Microscope (P0-1..P0-4 Patched)")
    ap.add_argument("--tasks", nargs="+", default=PART0_TASKS)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=[
            "cf_0th_anchor",
            "noisy_latent_0th",
            "aux_state_decoder",
            "intalign_orig",
            "intalign_dec_detach",
            "intalign_dec_e2e",
        ],
        help="Phase 2 arms to compare against cached/fresh vanilla_tdmpc2",
    )
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--steps", type=int, default=8000, help="Online env steps per arm per task")
    ap.add_argument("--seed-steps", type=int, default=1000)
    ap.add_argument("--eval-episodes", type=int, default=3)
    ap.add_argument("--n-probe-trajs", type=int, default=48)
    ap.add_argument("--n-cf-dirs", type=int, default=4)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--plan-horizon", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--mppi-iters", type=int, default=6)
    ap.add_argument("--mppi-samples", type=int, default=512)
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--lambda-act", type=float, default=0.05)
    ap.add_argument("--lambda-tan", type=float, default=0.05)
    ap.add_argument("--noisy-sigma", type=float, default=0.05)
    ap.add_argument("--cache-dir", type=str, default=str(_THIS_DIR / "cache_part0"))
    ap.add_argument("--load-phase1-json", type=str, default="", help="Load Phase 1 vanilla results + cached datasets to run Phase 2 directly")
    ap.add_argument("--out", type=str, default=str(_THIS_DIR / "results" / "part0_mujoco_microscope.json"))
    ap.add_argument("--smoke", action="store_true", help="Fast 30s smoke test + speed benchmark")
    ap.add_argument("--phase1-only", action="store_true", help="Run only Wave 0a Vanilla TD-MPC2 Gate #0a check")
    ap.add_argument("--force-phase2", action="store_true", help="Run Phase 2 even if Gate #0a does not trigger on a subset")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 600
        args.seed_steps = 200
        args.eval_episodes = 2
        args.n_probe_trajs = 8
        args.n_cf_dirs = 2
        if args.out.endswith("part0_mujoco_microscope.json"):
            args.out = str(_THIS_DIR / "results" / "part0_smoke.json")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    fp32_info = _set_strict_fp32_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_global_start = time.perf_counter()

    print(f"[AR104-12 Part 0] device={device} gpu={fp32_info['gpu_name']} dtype=float32 allow_tf32=False")
    print(f"[AR104-12 Part 0] tasks={args.tasks} seed={args.seed} steps={args.steps} n_probe_trajs={args.n_probe_trajs}")

    preflight: dict[str, Any] = {}
    for task in args.tasks:
        preflight[task] = verify_t0_leakage_and_parity(task, args.seed)
        r_err = preflight[task]["restore"]["obs_restore_max_err"]
        print(f"  [preflight PASS] {task}: obs_dim={preflight[task]['restore']['obs_dim']}, "
              f"act_dim={preflight[task]['restore']['action_dim']}, restore_err={r_err:.2e}, t0_leak=0, parity=OK")

    results_by_task: dict[str, Any] = {}
    gate0a_pass_any = False
    shared_datasets: dict[str, dict[str, Any]] = {}

    if args.load_phase1_json:
        p1 = json.loads(Path(args.load_phase1_json).read_text(encoding="utf-8"))
        for task in args.tasks:
            results_by_task[task] = p1["tasks"][task]
            shared_datasets[task] = _load_dataset_npz(cache_dir / f"ds_{task}_s{args.seed}.npz")
            if results_by_task[task]["gate0a_depth0_anchor_check"]["gate0a_verdict"] == "PASS":
                gate0a_pass_any = True
        print(f"[Wave 0b] Loaded Phase 1 vanilla baseline & cached GT MuJoCo datasets from {args.load_phase1_json}")
    else:
        # Wave 0a: Train Vanilla TD-MPC2 on ALL tasks first and check Hard Stop Gate #0a (P0-3)!
        for task in args.tasks:
            print(f"\n=== [Wave 0a | Gate #0a] {task} | vanilla_tdmpc2 (steps={args.steps}) ===", flush=True)
            van_agent, van_train = train_online_arm(
                task_name=task,
                arm="vanilla_tdmpc2",
                seed=args.seed,
                total_steps=args.steps,
                seed_steps=args.seed_steps,
                eval_episodes=args.eval_episodes,
                device=device,
                args=args,
            )
            ds = collect_shared_gt_counterfactual_dataset(
                task_name=task,
                collector_agent=van_agent,
                seed=args.seed,
                n_trajs=args.n_probe_trajs,
                max_depth=args.max_depth,
                n_cf_dirs=args.n_cf_dirs,
                eps=args.eps,
            )
            _save_dataset_npz(cache_dir / f"ds_{task}_s{args.seed}.npz", ds)
            van_micro = evaluate_model_on_gt_microscope(van_agent, ds, device)
            agg = van_micro["aggregate_k1_k4"]
            t3 = van_micro["theorem3_diagnostics"]

            # Review #78 P0-3 Gate #0a:
            #   (a) Depth-0 fidelity >= 0.65 (hard stop if < 0.60)
            #   (b) Origin drift delta_cos(k=0 vs k=3) >= 0.05 OR max_k1_k4_delta_cos >= 0.05 OR delta_gain_dist >= 0.15
            d0_fid_ge_065 = agg["k0_cos_d0"] >= 0.65 or agg["mean_k1_k4_cos_d0"] >= 0.65
            d0_fid_ge_060 = agg["k0_cos_d0"] >= 0.60 or agg["mean_k1_k4_cos_d0"] >= 0.60
            pass_cos_drift = (
                agg["k3_delta_cos_d0_minus_dk"] >= 0.05
                or agg["k0_minus_k3_dk_cos"] >= 0.05
                or agg["max_k1_k4_delta_cos"] >= 0.05
            )
            pass_gain_drift = agg["max_k1_k4_delta_gain_dist"] >= 0.15 or agg["mean_k1_k4_delta_gain_dist"] >= 0.15
            task_gate0a_pass = bool(d0_fid_ge_060 and (pass_cos_drift or pass_gain_drift))
            gate0a_pass_any = gate0a_pass_any or task_gate0a_pass

            print(
                f"  [Gate #0a {task}] wall={van_train['total_train_wall_s']:.1f}s "
                f"({van_train['ms_per_update']:.2f} ms/upd, plan={van_train['eval_plan_ms_per_step_mean']:.2f} ms/step) "
                f"H3_ret={van_train['eval_return_mean']:.2f} H5_ret={van_train['eval_h5_return_mean']:.2f} "
                f"succ={van_train['eval_success_rate_pct']:.1f}% Q_over={van_train['q_overestimation_mean']:+.2f} | "
                f"k0_cos={agg['k0_cos_d0']:.4f} k3_d0={agg['k3_cos_d0']:.4f} k3_dk={agg['k3_cos_dk']:.4f} "
                f"(k3_dcos={agg['k3_delta_cos_d0_minus_dk']:+.4f}, max_dcos={agg['max_k1_k4_delta_cos']:+.4f}) | "
                f"d0_gd={agg['mean_k1_k4_gain_dist_d0']:.4f} dk_gd={agg['mean_k1_k4_gain_dist_dk']:.4f} "
                f"(max_dgd={agg['max_k1_k4_delta_gain_dist']:+.4f}) | "
                f"raw_neg={100*t3['raw_u1_neg_coord_violation_frac']:.1f}% safe_neg={100*t3['simplex_safe_u1_neg_coord_violation_frac']:.1f}% "
                f"||Ja||={agg['mean_ja_frob_norm']:.4f} => gate0a={'PASS' if task_gate0a_pass else 'FAIL'}",
                flush=True,
            )

            shared_datasets[task] = ds
            results_by_task[task] = {
                "dataset_meta": {
                    "n_trajs": ds["n_trajs"],
                    "max_depth": ds["max_depth"],
                    "n_cf_dirs": ds["n_cf_dirs"],
                    "eps": ds["eps"],
                    "restore_max_err": ds["restore_max_err"],
                    "fingerprint": ds["fingerprint"],
                },
                "gate0a_depth0_anchor_check": {
                    "d0_fidelity_ge_065_status": "MET" if d0_fid_ge_065 else "NOT_MET",
                    "d0_fidelity_ge_060_status": "MET" if d0_fid_ge_060 else "NOT_MET",
                    "cos_drift_ge_005_status": "MET" if pass_cos_drift else "NOT_MET",
                    "gain_dist_drift_ge_015_status": "MET" if pass_gain_drift else "NOT_MET",
                    "gate0a_verdict": "PASS" if task_gate0a_pass else "FAIL",
                    "k0_cos_d0": agg["k0_cos_d0"],
                    "k3_delta_cos_d0_minus_dk": agg["k3_delta_cos_d0_minus_dk"],
                    "k0_minus_k3_dk_cos": agg["k0_minus_k3_dk_cos"],
                    "mean_k1_k4_delta_cos": agg["mean_k1_k4_delta_cos"],
                    "max_k1_k4_delta_cos": agg["max_k1_k4_delta_cos"],
                    "mean_k1_k4_delta_gain_dist": agg["mean_k1_k4_delta_gain_dist"],
                    "max_k1_k4_delta_gain_dist": agg["max_k1_k4_delta_gain_dist"],
                },
                "arms": {
                    "vanilla_tdmpc2": {
                        "train": van_train,
                        "microscope": van_micro,
                    }
                },
            }

    # Wave 0b: Closed-loop comparison across all P0-1/P0-2/P0-3 arms
    phase2_ran = False
    if not args.phase1_only and (gate0a_pass_any or args.smoke or args.force_phase2):
        phase2_ran = True
        for task in args.tasks:
            ds = shared_datasets[task]
            van_train = results_by_task[task]["arms"]["vanilla_tdmpc2"]["train"]
            van_micro = results_by_task[task]["arms"]["vanilla_tdmpc2"]["microscope"]
            van_agg = van_micro["aggregate_k1_k4"]

            for arm in args.arms:
                if arm == "vanilla_tdmpc2":
                    continue
                print(f"\n=== [Wave 0b] {task} | {arm} (steps={args.steps}) ===", flush=True)
                agent, tr = train_online_arm(
                    task_name=task,
                    arm=arm,
                    seed=args.seed,
                    total_steps=args.steps,
                    seed_steps=args.seed_steps,
                    eval_episodes=args.eval_episodes,
                    device=device,
                    args=args,
                )
                micro = evaluate_model_on_gt_microscope(agent, ds, device)
                agg = micro["aggregate_k1_k4"]

                train_wc_ratio = tr["total_train_wall_s"] / max(van_train["total_train_wall_s"], 1e-6)
                update_wc_ratio = tr["ms_per_update"] / max(van_train["ms_per_update"], 1e-6)
                infer_wc_ratio = tr["eval_plan_ms_per_step_mean"] / max(van_train["eval_plan_ms_per_step_mean"], 1e-6)

                cos_gap_closure_self_anchor = _safe_closure(van_agg["mean_k1_k4_delta_cos"], agg["mean_k1_k4_delta_cos"])
                gdist_gap_closure_self_anchor = _safe_closure(van_agg["mean_k1_k4_delta_gain_dist"], agg["mean_k1_k4_delta_gain_dist"])
                cos_gap_closure_vs_van_d0 = _safe_closure(
                    van_agg["mean_k1_k4_cos_d0"] - van_agg["mean_k1_k4_cos_dk"],
                    van_agg["mean_k1_k4_cos_d0"] - agg["mean_k1_k4_cos_dk"],
                )
                gdist_gap_closure_vs_van_d0 = _safe_closure(
                    van_agg["mean_k1_k4_gain_dist_dk"] - van_agg["mean_k1_k4_gain_dist_d0"],
                    agg["mean_k1_k4_gain_dist_dk"] - van_agg["mean_k1_k4_gain_dist_d0"],
                )
                rel_l2_reduction_dk = _safe_closure(van_agg["mean_k1_k4_rel_l2_dk"], agg["mean_k1_k4_rel_l2_dk"])
                prop_rel_l2_reduction = _safe_closure(van_agg["mean_k1_k4_prop_rel_l2"], agg["mean_k1_k4_prop_rel_l2"])
                mse1_delta_pct = 100.0 * (agg["factual_1step_mse"] - van_agg["factual_1step_mse"]) / max(van_agg["factual_1step_mse"], 1e-9)

                # P0-1 / P0-3 ||J_a|| non-collapse guard (decay must be < 10%)
                ja_norm_ratio_vs_van = agg["mean_ja_frob_norm"] / max(van_agg["mean_ja_frob_norm"], 1e-8)
                d0_pred_norm_ratio_vs_van = agg["mean_d0_pred_norm"] / max(van_agg["mean_d0_pred_norm"], 1e-8)
                ja_collapse_guard = "PASS" if ja_norm_ratio_vs_van >= 0.90 else "COLLAPSE_ALERT"

                comparison = {
                    "train_wall_clock_ratio_vs_vanilla": float(train_wc_ratio),
                    "update_wall_clock_ratio_vs_vanilla": float(update_wc_ratio),
                    "infer_wall_clock_ratio_vs_vanilla": float(infer_wc_ratio),
                    "cos_gap_closure_self_anchor": float(cos_gap_closure_self_anchor),
                    "gdist_gap_closure_self_anchor": float(gdist_gap_closure_self_anchor),
                    "cos_gap_closure_vs_van_d0": float(cos_gap_closure_vs_van_d0),
                    "gdist_gap_closure_vs_van_d0": float(gdist_gap_closure_vs_van_d0),
                    "dk_rel_l2_reduction_vs_vanilla": float(rel_l2_reduction_dk),
                    "prop_rel_l2_reduction_vs_vanilla": float(prop_rel_l2_reduction),
                    "dk_cos_gain_abs": float(agg["mean_k1_k4_cos_dk"] - van_agg["mean_k1_k4_cos_dk"]),
                    "k3_dk_cos_gain_abs": float(agg["k3_cos_dk"] - van_agg["k3_cos_dk"]),
                    "dk_gdist_reduction_abs": float(van_agg["mean_k1_k4_gain_dist_dk"] - agg["mean_k1_k4_gain_dist_dk"]),
                    "prop_cos_gain_abs": float(agg["mean_k1_k4_prop_cos"] - van_agg["mean_k1_k4_prop_cos"]),
                    "ja_frob_norm_ratio_vs_vanilla": float(ja_norm_ratio_vs_van),
                    "d0_pred_norm_ratio_vs_vanilla": float(d0_pred_norm_ratio_vs_van),
                    "ja_non_collapse_verdict": ja_collapse_guard,
                    "rel_ek_ja_reduction_vs_vanilla": float(_safe_closure(van_agg["rel_ek_ja_frob_sq_k3"], agg["rel_ek_ja_frob_sq_k3"])),
                    "factual_1step_mse_delta_pct": float(mse1_delta_pct),
                }

                results_by_task[task]["arms"][arm] = {
                    "train": tr,
                    "microscope": micro,
                    "comparison_vs_vanilla": comparison,
                }
                print(
                    f"  [{arm} {task}] wall={tr['total_train_wall_s']:.1f}s (train={train_wc_ratio:.3f}x, upd={update_wc_ratio:.3f}x, infer={infer_wc_ratio:.3f}x) "
                    f"H3={tr['eval_return_mean']:.1f} H5={tr['eval_h5_return_mean']:.1f} succ={tr['eval_success_rate_pct']:.1f}% | "
                    f"d0_cos={agg['mean_k1_k4_cos_d0']:.4f} dk_cos={agg['mean_k1_k4_cos_dk']:.4f} (d_cos={agg['mean_k1_k4_delta_cos']:+.4f}, k3_dk={agg['k3_cos_dk']:.4f}) | "
                    f"dk_gd={agg['mean_k1_k4_gain_dist_dk']:.4f} prop_cos={agg['mean_k1_k4_prop_cos']:.4f} ({comparison['prop_cos_gain_abs']:+.4f}) | "
                    f"||Ja||_rat={ja_norm_ratio_vs_van:.3f} ({ja_collapse_guard}) mse1={mse1_delta_pct:+.1f}% nan={tr['nan_or_inf_count']}",
                    flush=True,
                )

    total_wall_s = time.perf_counter() - t_global_start
    payload = {
        "experiment": "AR104-12_IntAlign-WM_Part0_MuJoCo_Microscope_P0Patched",
        "smoke": bool(args.smoke),
        "phase1_only": bool(args.phase1_only),
        "phase2_ran": bool(phase2_ran),
        "gate0a_overall_verdict": "PASS" if gate0a_pass_any else "FAIL",
        "hardware_and_precision": fp32_info,
        "config": vars(args),
        "total_wall_s": float(total_wall_s),
        "total_gpuh": float(total_wall_s / 3600.0),
        "preflight_assertions": preflight,
        "tasks": results_by_task,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[AR104-12 Part 0 DONE] total_wall_s={total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh) out={args.out} sha256={sha[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
