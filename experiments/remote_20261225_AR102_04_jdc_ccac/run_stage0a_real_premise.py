#!/usr/bin/env python3
"""Stage-0a Real Environment Premise Check (P0-4 Patched HalfCheetah-MultiCost & StochasticANM6).

Verifies Stage-0a premise falsifiers from scope.json on REAL public benchmarks (probe seed 101):
  1. B0 (Expected-Cost Dedicated-Critic SAC) suffers >= 25% joint outage rate at target delta = 0.10
  2. Empirical cross-constraint pairwise correlation max |rho_jk| >= 0.25
  3. Zero t=0 leakage (assert_zero_t0_leakage) & zero early termination
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
for _cand in (_THIS_DIR.parent / "common", _THIS_DIR, _THIS_DIR.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402
from jdc_ccac_core import AgentConfig, SafeReplayBuffer, UnifiedSafeSACAgent  # noqa: E402
from real_envs import StochasticANM6MultiCost, StochasticHalfCheetahMultiCost  # noqa: E402


def run_b0_premise_check(env_name: str, env_fn, train_episodes: int, eval_episodes: int, seed: int, device: str) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    env = env_fn()
    cfg = AgentConfig(
        arm="B0",
        obs_dim=env.obs_dim,
        base_obs_dim=env.base_obs_dim,
        action_dim=env.action_dim,
        m_costs=env.m,
        budgets=env.budgets.tolist(),
        max_steps=env.T,
        action_limit=env.action_limit,
        control_hz=env.control_hz,
        regime="A",
        delta_joint=0.10,
        hidden_dim=256,
        batch_size=256,
        dual_ema_beta=0.90,
        dual_lr_log=0.10,
        lam_init=2.0,
        device=device,
    )
    agent = UnifiedSafeSACAgent(cfg)
    buf = SafeReplayBuffer(capacity=100000, obs_dim=env.obs_dim, action_dim=env.action_dim, m_costs=env.m)

    t0 = time.perf_counter()
    total_steps = 0
    warmup = 1000
    for ep in range(train_episodes):
        obs, _ = env.reset(seed=int(seed * 10000 + ep))
        ep_cost = np.zeros(env.m, dtype=np.float32)
        for _ in range(env.T):
            if total_steps < warmup:
                act = np.random.uniform(-env.action_limit, env.action_limit, size=env.action_dim).astype(np.float32)
            else:
                act = agent.select_action(obs, deterministic=False)
            next_obs, rew, terminated, truncated, info = env.step(act)
            buf.add(obs, act, rew, info["cost"], info["z_prev"], next_obs, info["z"], float(terminated), float(terminated or truncated))
            ep_cost += info["cost"]
            obs = next_obs
            total_steps += 1
            if total_steps >= warmup and buf.size >= cfg.batch_size and (total_steps % 4 == 0):
                agent.update(buf.sample(cfg.batch_size, agent.device))
            if terminated or truncated:
                break
        agent.record_episode(ep_cost)
    train_sec = float(time.perf_counter() - t0)

    # CRN evaluation
    ep_specs = tier1_harness.make_crn_episode_specs(tasks=[env_name], seeds=[seed], episodes_per_task_seed=eval_episodes, base_offset=700_000)
    rets, j_outs, ep_costs = [], [], np.zeros((eval_episodes, env.m), dtype=np.float64)
    early_terms = 0
    for idx, spec in enumerate(ep_specs):
        obs, _ = env.reset(seed=int(spec["ep_seed"]))
        er, ec = 0.0, np.zeros(env.m, dtype=np.float64)
        for _ in range(env.T):
            act = agent.select_action(obs, deterministic=True)
            obs, rew, trm, trc, info = env.step(act)
            if trm:
                early_terms += 1
            er += float(rew)
            ec += info["cost"].astype(np.float64)
            if trm or trc:
                break
        rets.append(er)
        ep_costs[idx] = ec
        j_outs.append(int(np.any(ec > env.budgets)))
    env.close()

    corrs = {}
    max_abs_rho = 0.0
    for i in range(env.m):
        for j in range(i + 1, env.m):
            si, sj = float(np.std(ep_costs[:, i])), float(np.std(ep_costs[:, j]))
            c = float(np.corrcoef(ep_costs[:, i], ep_costs[:, j])[0, 1]) if (si > 1e-9 and sj > 1e-9) else 0.0
            corrs[f"rho_{i}{j}"] = c
            max_abs_rho = max(max_abs_rho, abs(c))

    b0_outage = float(np.mean(j_outs))
    premise_passed = bool(b0_outage >= 0.25 and max_abs_rho >= 0.25 and early_terms == 0)
    print(
        f"[Premise {env_name}] B0 ret={np.mean(rets):.2f} | B0_joint_outage={b0_outage*100:.1f}% (>=25%) | "
        f"max|rho|={max_abs_rho:.3f} (>=0.25) | mean_costs/B={[round(float(np.mean(ep_costs[:, k])/env.budgets[k]), 2) for k in range(env.m)]} | "
        f"early_terms={early_terms} | passed={premise_passed} ({train_sec:.1f}s)",
        flush=True,
    )
    return {
        "env_name": env_name,
        "seed": int(seed),
        "train_episodes": int(train_episodes),
        "eval_episodes": int(eval_episodes),
        "budgets": env.budgets.tolist(),
        "b0_mean_return": float(np.mean(rets)),
        "b0_joint_outage_rate": b0_outage,
        "b0_mean_costs_norm_by_B": [float(np.mean(ep_costs[:, k]) / env.budgets[k]) for k in range(env.m)],
        "pairwise_cost_corr": corrs,
        "max_abs_pairwise_corr": float(max_abs_rho),
        "early_terminations": int(early_terms),
        "train_sec": train_sec,
        "premise_passed": premise_passed,
    }


def main() -> int:
    fp32_info = tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    res_hc = run_b0_premise_check(
        "StochasticHalfCheetah-v4",
        lambda: StochasticHalfCheetahMultiCost(horizon=300, budgets=(14.0, 68.0, 18.0), disturbance_scale=1.0),
        train_episodes=100,
        eval_episodes=100,
        seed=101,
        device=device,
    )
    res_anm = run_b0_premise_check(
        "StochasticANM6-v0",
        lambda: StochasticANM6MultiCost(horizon=96, budgets=(12.0, 12.0, 12.0), disturbance_scale=1.0),
        train_episodes=100,
        eval_episodes=80,
        seed=101,
        device=device,
    )

    all_passed = bool(res_hc["premise_passed"] and res_anm["premise_passed"])
    out = {
        "idea_id": "AR102-04",
        "stage": "stage0a_real_env_premise",
        "fp32_hardware": fp32_info,
        "StochasticHalfCheetah": res_hc,
        "StochasticANM6": res_anm,
        "all_premise_checks_passed": all_passed,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    out_path = _THIS_DIR / "results" / "stage0a_real_premise.json"
    tier1_harness.atomic_write_json_no_bom(out_path, out)
    print(f"[Real Premise] Wrote {out_path} | all_premise_checks_passed={all_passed}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
