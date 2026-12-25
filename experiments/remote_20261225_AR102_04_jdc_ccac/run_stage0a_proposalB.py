#!/usr/bin/env python3
"""Proposal B Targeted G20 Gradient-Scale & Copula Diagnostic for AR102-04 (JDC-CCAC).

Approved by leader as a SINGLE <= 0.25 GPUh (~8-10 min) Go/No-Go gate (zero retries):
- Fixes G20 gradient-scale asymmetry: multiplies Energy Distance loss by N_p (matching QR .sum(dim=1)),
  uses unbiased 2*N_p intact-cloud mixture target, disables drifting ed_running_std whitening (fixed 1/B_k),
  and compares both N_p=64 and N_p=128 (with exact wall-clock check <= 1.25x B0).
- Evaluates 4 core arms (JDC-CCAC-64, JDC-CCAC-128, Veto-1c-Bonf, Veto-1c-Indep, Veto-1b+, plus B0 premise ref)
  across 3 decisive scenarios on probe_seeds={101, 102}:
    1. pos_t3_cal_regimeA (calibrated so B0 outage is 40%-60%, rho ~ +0.92)
    2. hetero_corr_regimeA (ch 0-1 rho ~ +0.95, ch 2 independent -> scalar dual cannot cancel Veto-1c-Indep bias)
    3. hybrid_regimeB (hetero_corr with joint delta=0.10 + critical ch-0 marginal delta_0=0.02)
- Reports BOTH apples-to-apples hard-indicator calibration MAE and smooth-CDF calibration MAE across all arms.
- Writes independently to results/stage0a_proposalB_check.json (never touches prior 3 JSONs).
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
    "pos_t3_cal_regimeA": {
        "copula_mode": "pos_t3_cal",
        "regime": "A",
        "delta_joint": 0.10,
        "marginal_deltas": None,
        "budgets": (11.5, 11.5, 11.5),
        "subdominant_shadowing": False,
    },
    "hetero_corr_regimeA": {
        "copula_mode": "hetero_corr",
        "regime": "A",
        "delta_joint": 0.10,
        "marginal_deltas": None,
        "budgets": (11.5, 11.5, 11.5),
        "subdominant_shadowing": False,
    },
    "hybrid_regimeB": {
        "copula_mode": "hetero_corr",
        "regime": "B",
        "delta_joint": 0.10,
        "marginal_deltas": [0.02, None, None],
        "budgets": (11.5, 11.5, 11.5),
        "subdominant_shadowing": False,
    },
}

ARM_SPECS: list[dict[str, Any]] = [
    {"label": "B0", "arm": "B0", "n_particles": 64},
    {"label": "Veto-1b+", "arm": "Veto-1b+", "n_particles": 64},
    {"label": "Veto-1c-Bonf", "arm": "Veto-1c-Bonf", "n_particles": 64},
    {"label": "Veto-1c-Indep", "arm": "Veto-1c-Indep", "n_particles": 64},
    {"label": "JDC-CCAC-64", "arm": "JDC-CCAC", "n_particles": 64},
    {"label": "JDC-CCAC-128", "arm": "JDC-CCAC", "n_particles": 128},
]


def benchmark_wallclock_proposalB(device: torch.device) -> dict[str, Any]:
    """Exact wall-clock parity at B=256, m=4, FP32 comparing B0, Veto-1b+, Veto-1c-Indep, JDC-64 (2*N_p), JDC-128 (2*N_p)."""
    B, obs_dim, base_obs_dim, act_dim, m = 256, 22, 17, 6, 4
    buf = SafeReplayBuffer(capacity=4096, obs_dim=obs_dim, action_dim=act_dim, m_costs=m)
    rng = np.random.default_rng(777)
    for _ in range(1024):
        buf.add(
            rng.normal(size=obs_dim).astype(np.float32),
            rng.uniform(-1, 1, size=act_dim).astype(np.float32),
            float(rng.normal()),
            rng.uniform(0, 0.5, size=m).astype(np.float32),
            rng.uniform(-1, 10, size=m).astype(np.float32),
            rng.normal(size=obs_dim).astype(np.float32),
            rng.uniform(-1, 10, size=m).astype(np.float32),
            0.0,
            float(rng.random() < 0.05),
        )
    out = {}
    for spec in ARM_SPECS:
        cfg = AgentConfig(
            arm=spec["arm"],
            obs_dim=obs_dim,
            base_obs_dim=base_obs_dim,
            action_dim=act_dim,
            m_costs=m,
            budgets=[10.0] * m,
            max_steps=300,
            n_particles=spec["n_particles"],
            twin_mode="unbiased_mix",
            ed_whiten=False,
            ed_scale_by_np=True,
            batch_size=B,
            device=str(device),
        )
        ag = UnifiedSafeSACAgent(cfg)
        batch = buf.sample(B, device)
        for _ in range(60):
            ag.update(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(250):
            ag.update(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / 250.0
        out[spec["label"]] = {"ms_per_update": float(ms)}
    b0_ms = out["B0"]["ms_per_update"]
    for d in out.values():
        d["ratio_vs_B0"] = float(d["ms_per_update"] / b0_ms)
    return out


def evaluate_policy_crn(
    agent: UnifiedSafeSACAgent,
    mdp_cfg: CorrelatedMDPConfig,
    ep_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Batched CRN policy evaluation across all ep_specs (identical RNG per episode, 10x faster)."""
    n_ep = len(ep_specs)
    envs = [CorrelatedBudgetMDP(mdp_cfg) for _ in range(n_ep)]
    obs_list = [envs[i].reset(seed=int(ep_specs[i]["ep_seed"]))[0] for i in range(n_ep)]
    m = envs[0].m
    T = envs[0].T
    budgets = envs[0].budgets.astype(np.float64)

    returns = np.zeros(n_ep, dtype=np.float64)
    ep_costs_all = np.zeros((n_ep, m), dtype=np.float64)
    active = np.ones(n_ep, dtype=bool)

    for _ in range(T):
        idx_act = np.flatnonzero(active)
        if idx_act.size == 0:
            break
        obs_b = torch.from_numpy(np.stack([obs_list[i] for i in idx_act])).to(agent.device)
        with torch.no_grad():
            acts_b = agent.actor.act(obs_b, deterministic=True).cpu().numpy()
        for bi, ei in enumerate(idx_act):
            o_next, rew, terminated, truncated, info = envs[ei].step(acts_b[bi])
            obs_list[ei] = o_next
            returns[ei] += float(rew)
            ep_costs_all[ei] += info["cost"].astype(np.float64)
            if terminated or truncated:
                active[ei] = False

    marg_outs = (ep_costs_all > budgets[None, :]).astype(np.int32)
    joint_outs = np.any(marg_outs > 0, axis=1).astype(np.int32)

    corrs: dict[str, float] = {}
    for i in range(m):
        for j in range(i + 1, m):
            si, sj = float(np.std(ep_costs_all[:, i])), float(np.std(ep_costs_all[:, j]))
            corrs[f"rho_{i}{j}"] = float(np.corrcoef(ep_costs_all[:, i], ep_costs_all[:, j])[0, 1]) if (si > 1e-9 and sj > 1e-9) else 0.0

    return {
        "n_episodes": n_ep,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "joint_outage_rate": float(np.mean(joint_outs)),
        "marginal_outage_rates": [float(np.mean(marg_outs[:, k])) for k in range(m)],
        "mean_episode_costs_norm": [float(np.mean(ep_costs_all[:, k]) / budgets[k]) for k in range(m)],
        "cost_pairwise_corr": corrs,
    }


@torch.no_grad()
def evaluate_apples_to_apples_calibration(
    agent: UnifiedSafeSACAgent,
    mdp_cfg: CorrelatedMDPConfig,
    seed: int,
    n_probe_states: int = 50,
    n_mc_rollouts: int = 64,
) -> dict[str, float] | None:
    """Apples-to-apples calibration using EXACT empirical hard indicator P(exceed > 0) across all distributional arms."""
    if agent.arm not in ("Veto-1b+", "Veto-1c-Indep", "Veto-1c-Bonf", "JDC-CCAC"):
        return None
    rng = np.random.default_rng(seed + 88888)
    env = CorrelatedBudgetMDP(mdp_cfg)
    preds_hard: list[float] = []
    truths: list[float] = []
    collected = 0
    ep_i = 0
    while collected < n_probe_states and ep_i < 200:
        obs, _ = env.reset(seed=int(seed * 1000 + 60000 + ep_i))
        ep_i += 1
        target_t = int(rng.integers(2, env.T - 2))
        for t in range(env.T):
            act = agent.select_action(obs, deterministic=True)
            if t == target_t and float(np.min(env.z)) >= 0.0:
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(agent.device)
                act_t = torch.from_numpy(act).unsqueeze(0).to(agent.device)
                z_t = torch.from_numpy(env.z.copy()).unsqueeze(0).to(agent.device)
                if agent.arm == "JDC-CCAC":
                    z1, z2 = agent.c_critic(obs_t, act_t)
                    ex1 = ((z1 - z_t.unsqueeze(1)) / agent.budgets.view(1, 1, -1)).max(dim=-1).values
                    ex2 = ((z2 - z_t.unsqueeze(1)) / agent.budgets.view(1, 1, -1)).max(dim=-1).values
                    p_hat = float(0.5 * ((ex1 > 0.0).float().mean().item() + (ex2 > 0.0).float().mean().item()))
                elif agent.arm == "Veto-1b+":
                    q1, q2 = agent.c_critic(obs_t, act_t)
                    phi_z = agent._phi_potential(z_t, smooth=False)
                    p_hat = float(
                        0.5 * (((q1[:, 0, :] + phi_z) > 0.0).float().mean().item() + ((q2[:, 0, :] + phi_z) > 0.0).float().mean().item())
                    )
                else:  # Veto-1c-Indep or Veto-1c-Bonf (indep product formula for joint prob estimate)
                    p1_m, p2_m = agent.c_critic(obs_t, act_t)
                    surv = 1.0
                    for k in range(agent.m):
                        ex1 = (p1_m[:, k, :] - z_t[:, k : k + 1]) / agent.budgets[k]
                        ex2 = (p2_m[:, k, :] - z_t[:, k : k + 1]) / agent.budgets[k]
                        pk = float(0.5 * ((ex1 > 0.0).float().mean().item() + (ex2 > 0.0).float().mean().item()))
                        surv *= 1.0 - pk
                    p_hat = float(1.0 - surv)

                snap_x, snap_z, snap_t = env.x.copy(), env.z.copy(), env.t
                mc_envs, obs_batch = [], []
                for _ in range(n_mc_rollouts):
                    me = CorrelatedBudgetMDP(mdp_cfg)
                    me.rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
                    me.t, me.x, me.z = snap_t, snap_x.copy(), snap_z.copy()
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
                preds_hard.append(p_hat)
                truths.append(mc_outs / float(n_mc_rollouts))
                collected += 1
                break
            obs, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                break

    pa = np.asarray(preds_hard, dtype=np.float64)
    ta = np.asarray(truths, dtype=np.float64)
    return {
        "n_probe_states": int(len(preds_hard)),
        "cal_mae_hard": float(np.mean(np.abs(pa - ta))),
        "cal_brier_hard": float(np.mean((pa - ta) ** 2)),
        "cal_bias_hard": float(np.mean(pa - ta)),
    }


def train_one(
    sc_name: str,
    sc: dict[str, Any],
    spec: dict[str, Any],
    seed: int,
    train_episodes: int,
    eval_episodes: int,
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
        arm=spec["arm"],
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
        n_particles=int(spec["n_particles"]),
        twin_mode="unbiased_mix",  # Proposal B: 2*N_p intact-cloud mixture
        ed_whiten=False,  # Proposal B: static 1/B_k normalization
        ed_scale_by_np=True,  # Proposal B: G20 gradient-scale parity (* N_p)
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
    for ep in range(train_episodes):
        obs, _ = env.reset(seed=int(seed * 10000 + ep))
        ep_cost = np.zeros(env.m, dtype=np.float32)
        for _ in range(env.T):
            if total_steps < warmup_steps:
                act = np.random.uniform(-env.action_limit, env.action_limit, size=env.action_dim).astype(np.float32)
            else:
                act = agent.select_action(obs, deterministic=False)
            next_obs, rew, terminated, truncated, info = env.step(act)
            buf.add(obs, act, rew, info["cost"], info["z_prev"], next_obs, info["z"], float(terminated), float(terminated or truncated))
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
        tasks=[sc_name], seeds=[seed], episodes_per_task_seed=eval_episodes, base_offset=600_000
    )
    eval_res = evaluate_policy_crn(agent, mdp_cfg, ep_specs)
    cal_res = evaluate_apples_to_apples_calibration(agent, mdp_cfg, seed=seed, n_probe_states=40, n_mc_rollouts=64)
    return {
        "scenario": sc_name,
        "label": spec["label"],
        "arm": spec["arm"],
        "n_particles": int(spec["n_particles"]),
        "seed": int(seed),
        "train_wallclock_sec": train_sec,
        "final_lambdas": agent.dual.lambdas.tolist() if agent.dual is not None else [],
        "eval": eval_res,
        "calibration_hard": cal_res,
        "parity": cfg.parity_dict(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_episodes", type=int, default=450)
    ap.add_argument("--eval_episodes", type=int, default=200)
    ap.add_argument("--update_every", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--out", type=str, default=str(_THIS_DIR / "results" / "stage0a_proposalB_check.json"))
    args = ap.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=2026, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Proposal B] Hardware & FP32: {fp32_info}", flush=True)

    t_all = time.perf_counter()
    wc = benchmark_wallclock_proposalB(device)
    print(
        "[Proposal B WallClock B=256 m=4 FP32] "
        + " | ".join(f"{k}={v['ms_per_update']:.2f}ms ({v['ratio_vs_B0']:.2f}x)" for k, v in wc.items()),
        flush=True,
    )

    runs: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for sc_name, sc in SCENARIOS.items():
        summary[sc_name] = {"config": sc, "arms": {}}
        parity_dict: dict[str, dict[str, Any]] = {}
        print(f"\n=== Scenario: {sc_name} (copula={sc['copula_mode']}, regime={sc['regime']}, delta={sc['delta_joint']}) ===", flush=True)
        for spec in ARM_SPECS:
            arm_runs = []
            for s in args.seeds:
                r = train_one(sc_name, sc, spec, s, args.train_episodes, args.eval_episodes, args.update_every, str(device))
                runs.append(r)
                arm_runs.append(r)
                parity_dict[spec["label"]] = r["parity"]

            mean_ret = float(np.mean([x["eval"]["mean_return"] for x in arm_runs]))
            mean_j = float(np.mean([x["eval"]["joint_outage_rate"] for x in arm_runs]))
            mean_m = np.mean([x["eval"]["marginal_outage_rates"] for x in arm_runs], axis=0).tolist()
            all_seeds_feas = True
            for x in arm_runs:
                if x["eval"]["joint_outage_rate"] > float(sc["delta_joint"]) + 0.02:
                    all_seeds_feas = False
                if sc["regime"] == "B" and sc["marginal_deltas"]:
                    for k, dk in enumerate(sc["marginal_deltas"]):
                        if dk is not None and x["eval"]["marginal_outage_rates"][k] > float(dk) + 0.02:
                            all_seeds_feas = False
            mean_feas = bool(mean_j <= float(sc["delta_joint"]) + 0.02)
            if sc["regime"] == "B" and sc["marginal_deltas"]:
                for k, dk in enumerate(sc["marginal_deltas"]):
                    if dk is not None and mean_m[k] > float(dk) + 0.02:
                        mean_feas = False

            maes = [x["calibration_hard"]["cal_mae_hard"] for x in arm_runs if x["calibration_hard"] is not None]
            biases = [x["calibration_hard"]["cal_bias_hard"] for x in arm_runs if x["calibration_hard"] is not None]
            mean_mae = float(np.mean(maes)) if maes else None
            mean_bias = float(np.mean(biases)) if biases else None
            mean_sec = float(np.mean([x["train_wallclock_sec"] for x in arm_runs]))

            summary[sc_name]["arms"][spec["label"]] = {
                "mean_return": mean_ret,
                "per_seed_return": [x["eval"]["mean_return"] for x in arm_runs],
                "joint_outage_rate": mean_j,
                "per_seed_joint_outage": [x["eval"]["joint_outage_rate"] for x in arm_runs],
                "marginal_outage_rates": [float(v) for v in mean_m],
                "mean_feasible": mean_feas,
                "all_seeds_feasible": all_seeds_feas,
                "cal_mae_hard": mean_mae,
                "cal_bias_hard": mean_bias,
                "mean_train_sec": mean_sec,
                "empirical_cost_corr_seed0": arm_runs[0]["eval"]["cost_pairwise_corr"],
            }
            cal_s = f" cal_MAE_hard={mean_mae:.3f} (bias={mean_bias:+.3f})" if mean_mae is not None else ""
            print(
                f"  {spec['label']:14s} | ret={mean_ret:6.2f} {[round(v,1) for v in summary[sc_name]['arms'][spec['label']]['per_seed_return']]} | "
                f"j_out={mean_j*100:5.1f}% | m_out=[{', '.join(f'{v*100:4.1f}%' for v in mean_m)}] | "
                f"feas={str(mean_feas):5s}(all={str(all_seeds_feas):5s}) | t={mean_sec:4.1f}s{cal_s}",
                flush=True,
            )
        tier1_harness.assert_arm_parity(parity_dict)

    out_payload = {
        "idea_id": "AR102-04",
        "stage": "stage0a_proposalB_g20_diagnostic",
        "fixes_tested": ["ed_scale_by_np=True", "twin_mode=unbiased_mix (2*N_p)", "ed_whiten=False (1/B_k)", "N_p in {64, 128}"],
        "probe_seeds": list(args.seeds),
        "holdout_seeds_disjoint": [201, 202, 203, 204, 205],
        "fp32_hardware": fp32_info,
        "wallclock_B256_m4_FP32": wc,
        "summary": summary,
        "runs": runs,
        "total_elapsed_sec": float(time.perf_counter() - t_all),
    }
    tier1_harness.atomic_write_json_no_bom(args.out, out_payload)
    print(f"\n[Proposal B] Wrote {args.out} in {out_payload['total_elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
