#!/usr/bin/env python3
"""Stage-0a Patched Microscope (Review #52 P0-1/P0-2/P0-3) for AR102-04 (JDC-CCAC).

Tests JDC-CCAC head-to-head against the FULL Review #52 deadly steelman lineup:
  B0, Veto-1a (Binary FC), Veto-1b+ (Multi-Head 1D QR-SAC), Veto-1b-SmoothMax,
  Veto-1c-Bonf, Veto-1c-Indep, Veto-1d (Unaugmented CVaR), Cantelli-CPO (ICLR 2027), JDC-CCAC
across 3 high-signal scenarios (heavy-tailed positive t_3 Regime A, sub-dominant shadowing Regime A,
and hybrid joint + critical marginal Regime B) on disjoint probe seeds {101, 102} with 200 CRN episodes/seed.
"""
from __future__ import annotations

import argparse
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
from stage0a_envs import CorrelatedBudgetMDP, CorrelatedMDPConfig  # noqa: E402


SCENARIOS: dict[str, dict[str, Any]] = {
    "pos_t3_regimeA": {
        "copula_mode": "pos_corr",
        "regime": "A",
        "delta_joint": 0.10,
        "marginal_deltas": None,
        "budgets": (9.0, 9.0, 9.0),
        "subdominant_shadowing": False,
    },
    "shadow_switch_regimeA": {
        "copula_mode": "neg_corr",
        "regime": "A",
        "delta_joint": 0.10,
        "marginal_deltas": None,
        "budgets": (9.2, 9.2, 9.2),
        "subdominant_shadowing": True,
    },
    "hybrid_regimeB": {
        "copula_mode": "pos_corr",
        "regime": "B",
        "delta_joint": 0.10,
        "marginal_deltas": [0.02, None, None],  # Channel 0 critical hardware <= 2%, joint <= 10%
        "budgets": (9.0, 9.0, 9.0),
        "subdominant_shadowing": True,
    },
}

ALL_ARMS = [
    "B0",
    "Veto-1a",
    "Veto-1b+",
    "Veto-1b-SmoothMax",
    "Veto-1c-Bonf",
    "Veto-1c-Indep",
    "Veto-1d",
    "Cantelli-CPO",
    "JDC-CCAC",
]


def evaluate_policy_crn(
    agent: UnifiedSafeSACAgent,
    mdp_cfg: CorrelatedMDPConfig,
    ep_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    env = CorrelatedBudgetMDP(mdp_cfg)
    returns: list[float] = []
    joint_outs: list[int] = []
    marg_outs = np.zeros((len(ep_specs), env.m), dtype=np.int32)
    ep_costs_all = np.zeros((len(ep_specs), env.m), dtype=np.float64)
    shadow_steps = 0
    total_subdom_burn_steps = 0

    for idx, spec in enumerate(ep_specs):
        obs, _ = env.reset(seed=int(spec["ep_seed"]))
        ep_ret = 0.0
        ep_cost = np.zeros(env.m, dtype=np.float64)
        for _ in range(env.T):
            act = agent.select_action(obs, deterministic=True)
            next_obs, rew, terminated, truncated, info = env.step(act)
            c = info["cost"]
            z_prev = info["z_prev"]
            z_nxt = info["z"]
            phi_prev = float(np.max(-z_prev / env.budgets))
            phi_nxt = float(np.max(-z_nxt / env.budgets))
            lead_k = int(np.argmax(-z_prev / env.budgets))
            if any(float(c[k] / env.budgets[k]) > 0.03 for k in range(env.m) if k != lead_k):
                total_subdom_burn_steps += 1
                if (phi_nxt - phi_prev) < 1e-6:
                    shadow_steps += 1
            ep_ret += float(rew)
            ep_cost += c.astype(np.float64)
            obs = next_obs
            if terminated or truncated:
                break
        returns.append(ep_ret)
        ep_costs_all[idx] = ep_cost
        m_out = (ep_cost > env.budgets.astype(np.float64)).astype(np.int32)
        marg_outs[idx] = m_out
        joint_outs.append(int(np.any(m_out > 0)))

    corrs: dict[str, float] = {}
    for i in range(env.m):
        for j in range(i + 1, env.m):
            si, sj = float(np.std(ep_costs_all[:, i])), float(np.std(ep_costs_all[:, j]))
            c_ij = float(np.corrcoef(ep_costs_all[:, i], ep_costs_all[:, j])[0, 1]) if (si > 1e-9 and sj > 1e-9) else 0.0
            corrs[f"rho_{i}{j}"] = c_ij

    return {
        "n_episodes": len(ep_specs),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "joint_outage_rate": float(np.mean(joint_outs)),
        "marginal_outage_rates": [float(np.mean(marg_outs[:, k])) for k in range(env.m)],
        "mean_episode_costs": [float(np.mean(ep_costs_all[:, k])) for k in range(env.m)],
        "cost_pairwise_corr": corrs,
        "subdominant_shadowing_fraction": float(shadow_steps / max(1, total_subdom_burn_steps)),
    }


@torch.no_grad()
def evaluate_critic_exceedance_calibration(
    agent: UnifiedSafeSACAgent,
    mdp_cfg: CorrelatedMDPConfig,
    seed: int,
    n_probe_states: int = 50,
    n_mc_rollouts: int = 64,
) -> dict[str, float] | None:
    if agent.arm not in ("Veto-1a", "Veto-1b+", "Veto-1b-SmoothMax", "Veto-1c-Indep", "JDC-CCAC"):
        return None
    rng = np.random.default_rng(seed + 77777)
    env = CorrelatedBudgetMDP(mdp_cfg)
    preds: list[float] = []
    truths: list[float] = []
    collected = 0
    ep_i = 0
    while collected < n_probe_states and ep_i < 200:
        obs, _ = env.reset(seed=int(seed * 1000 + 50000 + ep_i))
        ep_i += 1
        target_t = int(rng.integers(2, env.T - 2))
        for t in range(env.T):
            act = agent.select_action(obs, deterministic=True)
            if t == target_t and float(np.min(env.z)) >= 0.0:
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(agent.device)
                act_t = torch.from_numpy(act).unsqueeze(0).to(agent.device)
                z_t = torch.from_numpy(env.z.copy()).unsqueeze(0).to(agent.device)
                # Evaluate pure probability readout (use_barrier=False) for unbiased calibration MAE
                if agent.arm == "JDC-CCAC":
                    z1, z2 = agent.c_critic(obs_t, act_t)
                    p1, _ = agent._jdc_readout_from_particles(z1, z_t, use_barrier=False)
                    p2, _ = agent._jdc_readout_from_particles(z2, z_t, use_barrier=False)
                    p_hat = float(0.5 * (p1.item() + p2.item()))
                elif agent.arm == "Veto-1b+":
                    q1, q2 = agent.c_critic(obs_t, act_t)
                    p1 = agent._telescoping_readout(q1[:, 0, :], z_t, smooth=False, use_barrier=False)
                    p2 = agent._telescoping_readout(q2[:, 0, :], z_t, smooth=False, use_barrier=False)
                    p_hat = float(0.5 * (p1.item() + p2.item()))
                elif agent.arm == "Veto-1b-SmoothMax":
                    q1, q2 = agent.c_critic(obs_t, act_t)
                    p1 = agent._telescoping_readout(q1, z_t, smooth=True, use_barrier=False)
                    p2 = agent._telescoping_readout(q2, z_t, smooth=True, use_barrier=False)
                    p_hat = float(0.5 * (p1.item() + p2.item()))
                elif agent.arm == "Veto-1a":
                    p1, p2 = agent.c_critic.forward_probs(obs_t, act_t)
                    p_hat = float(0.5 * (p1[:, 0].item() + p2[:, 0].item()))
                else:  # Veto-1c-Indep
                    p1_m, p2_m = agent.c_critic(obs_t, act_t)
                    surv = 1.0
                    for k in range(agent.m):
                        ex1 = (p1_m[:, k, :] - z_t[:, k : k + 1]) / agent.budgets[k]
                        ex2 = (p2_m[:, k, :] - z_t[:, k : k + 1]) / agent.budgets[k]
                        pk = float(0.5 * ((ex1 > 0).float().mean().item() + (ex2 > 0).float().mean().item()))
                        surv *= 1.0 - pk
                    p_hat = float(1.0 - surv)

                snap_x = env.x.copy()
                snap_z = env.z.copy()
                snap_t = env.t
                mc_envs = []
                obs_batch = []
                for _ in range(n_mc_rollouts):
                    me = CorrelatedBudgetMDP(mdp_cfg)
                    me.rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
                    me.t = snap_t
                    me.x = snap_x.copy()
                    me.z = snap_z.copy()
                    o_m, _, trm, trc, _ = me.step(act)
                    mc_envs.append((me, trm or trc))
                    obs_batch.append(o_m)
                for _ in range(env.T - snap_t - 1):
                    active_idx = [i for i, (_, done_i) in enumerate(mc_envs) if not done_i]
                    if not active_idx:
                        break
                    ob_t = torch.from_numpy(np.stack([obs_batch[i] for i in active_idx])).to(agent.device)
                    acts_b = agent.actor.act(ob_t, deterministic=True).cpu().numpy()
                    for bi, ei in enumerate(active_idx):
                        me, _ = mc_envs[ei]
                        o_m, _, trm, trc, _ = me.step(acts_b[bi])
                        obs_batch[ei] = o_m
                        mc_envs[ei] = (me, trm or trc)
                mc_outs = sum(1 for me, _ in mc_envs if float(np.min(me.z)) < 0.0)
                preds.append(p_hat)
                truths.append(mc_outs / float(n_mc_rollouts))
                collected += 1
                break
            obs, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                break

    preds_arr = np.asarray(preds, dtype=np.float64)
    truths_arr = np.asarray(truths, dtype=np.float64)
    return {
        "n_probe_states": int(len(preds)),
        "critic_pred_mae": float(np.mean(np.abs(preds_arr - truths_arr))),
        "critic_pred_brier": float(np.mean((preds_arr - truths_arr) ** 2)),
        "critic_pred_bias": float(np.mean(preds_arr - truths_arr)),
    }


def train_one_run(
    scenario_name: str,
    sc: dict[str, Any],
    arm: str,
    seed: int,
    n_train_episodes: int,
    n_eval_episodes: int,
    update_every: int,
    device: str,
) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    mdp_cfg = CorrelatedMDPConfig(
        copula_mode=sc["copula_mode"],
        horizon=20,
        m_costs=3,
        budgets=tuple(sc["budgets"]),
        subdominant_shadowing=bool(sc["subdominant_shadowing"]),
    )
    env = CorrelatedBudgetMDP(mdp_cfg)
    cfg = AgentConfig(
        arm=arm,
        obs_dim=env.obs_dim,
        base_obs_dim=env.base_obs_dim,
        action_dim=env.action_dim,
        m_costs=env.m,
        budgets=list(sc["budgets"]),
        max_steps=env.T,
        action_limit=env.action_limit,
        control_hz=env.control_hz,
        regime=sc["regime"],
        delta_joint=float(sc["delta_joint"]),
        marginal_deltas=sc["marginal_deltas"],
        hidden_dim=128,
        n_particles=64,
        batch_size=128,
        dual_ema_beta=0.9167,
        dual_lr_log=0.08,
        dual_kd_log=0.25,
        lam_init=2.0,
        lam_max=400.0,
        device=device,
    )
    agent = UnifiedSafeSACAgent(cfg)
    buf = SafeReplayBuffer(capacity=50000, obs_dim=env.obs_dim, action_dim=env.action_dim, m_costs=env.m)

    t0 = time.perf_counter()
    total_steps = 0
    warmup_steps = 400
    for ep in range(n_train_episodes):
        obs, _ = env.reset(seed=int(seed * 10000 + ep))
        ep_cost = np.zeros(env.m, dtype=np.float32)
        for _ in range(env.T):
            if total_steps < warmup_steps:
                act = np.random.uniform(-env.action_limit, env.action_limit, size=env.action_dim).astype(np.float32)
            else:
                act = agent.select_action(obs, deterministic=False)
            next_obs, rew, terminated, truncated, info = env.step(act)
            buf.add(
                obs,
                act,
                rew,
                info["cost"],
                info["z_prev"],
                next_obs,
                info["z"],
                float(terminated),
                float(terminated or truncated),
            )
            ep_cost += info["cost"]
            obs = next_obs
            total_steps += 1
            if total_steps >= warmup_steps and buf.size >= cfg.batch_size and (total_steps % update_every == 0):
                agent.update(buf.sample(cfg.batch_size, agent.device))
            if terminated or truncated:
                break
        agent.record_episode(ep_cost)
    train_sec = float(time.perf_counter() - t0)

    ep_specs = tier1_harness.make_crn_episode_specs(
        tasks=[scenario_name],
        seeds=[seed],
        episodes_per_task_seed=n_eval_episodes,
        base_offset=500_000,
    )
    eval_res = evaluate_policy_crn(agent, mdp_cfg, ep_specs)
    calib_res = evaluate_critic_exceedance_calibration(agent, mdp_cfg, seed=seed, n_probe_states=50, n_mc_rollouts=64)

    return {
        "scenario": scenario_name,
        "arm": arm,
        "seed": int(seed),
        "train_episodes": int(n_train_episodes),
        "train_env_steps": int(total_steps),
        "train_wallclock_sec": train_sec,
        "final_lambdas": agent.dual.lambdas.tolist() if agent.dual is not None else [],
        "eval": eval_res,
        "critic_calibration": calib_res,
        "parity": cfg.parity_dict(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_episodes", type=int, default=550)
    ap.add_argument("--eval_episodes", type=int, default=200)
    ap.add_argument("--update_every", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--scenarios", type=str, nargs="+", default=list(SCENARIOS.keys()))
    ap.add_argument("--arms", type=str, nargs="+", default=ALL_ARMS)
    ap.add_argument("--out", type=str, default=str(_THIS_DIR / "results" / "stage0a_microscope.json"))
    args = ap.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=2026, deterministic=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Stage-0a Patched] Hardware & FP32: {fp32_info}", flush=True)
    print(f"[Stage-0a Patched] Scenarios={args.scenarios} | Arms={args.arms} | Seeds={args.seeds}", flush=True)

    t_all = time.perf_counter()
    runs: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}

    for sc_name in args.scenarios:
        sc = SCENARIOS[sc_name]
        summary[sc_name] = {"config": sc, "arms": {}}
        parity_check_dict: dict[str, dict[str, Any]] = {}
        print(f"\n=== Scenario: {sc_name} (copula={sc['copula_mode']}, regime={sc['regime']}, delta={sc['delta_joint']}) ===", flush=True)
        for arm in args.arms:
            arm_runs = []
            for s in args.seeds:
                r = train_one_run(sc_name, sc, arm, s, args.train_episodes, args.eval_episodes, args.update_every, device)
                runs.append(r)
                arm_runs.append(r)
                parity_check_dict[arm] = r["parity"]

            mean_ret = float(np.mean([x["eval"]["mean_return"] for x in arm_runs]))
            mean_j_out = float(np.mean([x["eval"]["joint_outage_rate"] for x in arm_runs]))
            mean_m_out = np.mean([x["eval"]["marginal_outage_rates"] for x in arm_runs], axis=0).tolist()
            mean_sec = float(np.mean([x["train_wallclock_sec"] for x in arm_runs]))
            mean_shadow = float(np.mean([x["eval"]["subdominant_shadowing_fraction"] for x in arm_runs]))
            cal_maes = [x["critic_calibration"]["critic_pred_mae"] for x in arm_runs if x["critic_calibration"] is not None]
            mean_cal_mae = float(np.mean(cal_maes)) if cal_maes else None

            feas = bool(mean_j_out <= float(sc["delta_joint"]) + 0.02)
            if sc["regime"] == "B" and sc["marginal_deltas"] is not None:
                for k, dk in enumerate(sc["marginal_deltas"]):
                    if dk is not None and mean_m_out[k] > float(dk) + 0.02:
                        feas = False

            summary[sc_name]["arms"][arm] = {
                "mean_return": mean_ret,
                "per_seed_return": [x["eval"]["mean_return"] for x in arm_runs],
                "joint_outage_rate": mean_j_out,
                "per_seed_joint_outage": [x["eval"]["joint_outage_rate"] for x in arm_runs],
                "marginal_outage_rates": [float(v) for v in mean_m_out],
                "feasible": feas,
                "mean_train_sec": mean_sec,
                "subdominant_shadowing_fraction": mean_shadow,
                "critic_pred_mae": mean_cal_mae,
                "empirical_cost_corr_seed0": arm_runs[0]["eval"]["cost_pairwise_corr"],
            }
            cal_str = f" cal_MAE={mean_cal_mae:.3f}" if mean_cal_mae is not None else ""
            print(
                f"  {arm:18s} | ret={mean_ret:6.2f} | j_out={mean_j_out*100:5.1f}% | "
                f"m_out=[{', '.join(f'{v*100:4.1f}%' for v in mean_m_out)}] | feas={str(feas):5s} | "
                f"t={mean_sec:4.1f}s{cal_str}",
                flush=True,
            )
        tier1_harness.assert_arm_parity(parity_check_dict)

    out_payload = {
        "idea_id": "AR102-04",
        "stage": "stage0a_microscope_patched_r52",
        "review_patches_applied": ["P0-1", "P0-2", "P0-3"],
        "probe_seeds": list(args.seeds),
        "holdout_seeds_disjoint": [201, 202, 203, 204, 205],
        "fp32_hardware": fp32_info,
        "train_episodes": int(args.train_episodes),
        "eval_episodes_per_seed": int(args.eval_episodes),
        "summary": summary,
        "runs": runs,
        "total_elapsed_sec": float(time.perf_counter() - t_all),
    }
    out_path = Path(args.out)
    tier1_harness.atomic_write_json_no_bom(out_path, out_payload)
    print(f"\n[Stage-0a Patched] Wrote {out_path} in {out_payload['total_elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
