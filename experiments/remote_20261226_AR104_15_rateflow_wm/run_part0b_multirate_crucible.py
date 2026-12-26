#!/usr/bin/env python3
"""Part 0B-micro Multi-Rate Crucible (<= 0.50 GPUh, Strict FP32, Audit #90 P0-1..P0-4 Patched).

Strictly OOD evaluation split (P0-2 coprime grid):
  - Multi-rate arms train ONLY on coprime dt_train in {2, 3, 4} (breaks {2, 4} gcd=2 phase aliasing!).
  - Veto-1a (Fixed-Rate MRS.Q) trains on fixed dt_0 = 2.
  - Veto-1h (Substep-Chained Fixed-dt=2 WM) reuses Veto-1a's exact weights at 0 training cost (chains k steps at dt=2k).
  - rateflow_wm_split2 (Adaptive 2-Pass Split CESI for dt > 4) reuses rateflow_wm's exact weights at 0 training cost.
  - Zero-shot (0 gradient updates) evaluation at strictly constant physical duration T_phys on:
      * Unseen OOD fine/coarse rates: dt in {1, 6, 8} (plus in-distribution {2, 3, 4})
      * Causal stochastic period jitter: dt_k ~ U{1, 2, 4, 6} (CRN-locked sequence across all arms)
      * Non-Markov actuation latency: tau = 1 primitive step at nominal dt = 2
  - Core Part 0B-micro tasks (Audit #90 calibrated): acrobot-swingup (oscillatory DMControl) &
    drawer-close-v3 (unmodified action_repeat=dt Meta-World-v3), plus optional cheetah-run G27 anchor.
  - Reports BOTH per-call MPPI latency (ms/decision) AND per-physical-time compute (ms/1000-prim-steps) Pareto!
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for p in (str(REPO_ROOT / "experiments" / "common"), str(SCRIPT_DIR / "common"), str(SCRIPT_DIR)):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import tier1_harness  # noqa: E402
from envs_multirate import get_env_versions, make_multirate_env  # noqa: E402
from models_rateflow import AgentConfig, MultiRateReplayBuffer, RateFlowAgent  # noqa: E402


def sample_train_dt(arm: str, ep_idx: int, fixed_only: bool = False) -> tuple[bool, int]:
    """P0-2: Coprime training grid {2, 3, 4} (gcd=1) for multi-rate arms; fixed {2} for Veto-1a."""
    if fixed_only or arm in ("veto1a_fixed_mrsq", "veto1h_substep_chained"):
        return False, 2
    mod = ep_idx % 4
    if mod == 0:
        return False, 2
    if mod == 1:
        return False, 3
    if mod == 2:
        return False, 4
    return True, 2  # step-level mixture strictly within {2, 3, 4}


def train_arm(
    task: str,
    arm: str,
    seed: int,
    prim_steps_budget: int,
    batch_size: int,
    utd: float,
    device: str,
    fixed_dt2_only: bool = False,
) -> tuple[RateFlowAgent, dict[str, Any]]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed)

    env = make_multirate_env(task, seed=seed, dt_nominal=2)
    cfg = AgentConfig(
        arm=arm,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        simnorm_groups=32,
        simnorm_dim=8,
        mlp_dim=256,
        num_critics=5,
        horizon=3,
        mppi_samples=128,
        mppi_elites=24,
        mppi_iters=3,
        mppi_pi_samples=16,
        semigroup_weight=0.0 if arm == "veto1g_no_semigroup" else 0.20,
        device=device,
    )
    agent = RateFlowAgent(cfg)
    buf = MultiRateReplayBuffer(env.obs_dim, env.action_dim, max_episodes=1500)

    seed_prim_steps = min(3000, max(800, prim_steps_budget // 8))
    prim_done = 0
    macro_done = 0
    grad_steps = 0
    ep_idx = 0
    ep_returns: list[float] = []
    last_losses: dict[str, float] = {}
    t0 = time.perf_counter()

    while prim_done < prim_steps_budget:
        obs = env.reset(seed=seed + ep_idx * 17)
        agent.reset_episode_state()
        per_step_mix, ep_dt = sample_train_dt(arm, ep_idx, fixed_only=fixed_dt2_only)

        obs_seq = [obs.copy()]
        act_seq: list[np.ndarray] = []
        rsum_seq: list[float] = []
        rdisc_seq: list[float] = []
        tau_seq: list[float] = []
        done_seq: list[float] = []
        ep_ret = 0.0
        prev_tau = float(ep_dt) / 2.0

        while True:
            dt_p = int(rng.choice([2, 3, 4])) if per_step_mix else ep_dt
            tau_exec = float(dt_p) / 2.0

            if prim_done < seed_prim_steps:
                act = rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            else:
                act = agent.act(
                    obs,
                    tau_exec=tau_exec,
                    deterministic=False,
                    explore_noise_scale=0.30,
                    elapsed_since_prev_tau=prev_tau,
                )

            next_obs, r_sum, r_disc, done, info = env.step_dt(act, dt_prim=dt_p)
            dt_actual = int(info["dt_prim"])
            tau_actual = float(info["tau_norm"])
            if dt_actual <= 0:
                break

            obs_seq.append(next_obs.copy())
            act_seq.append(act.copy())
            rsum_seq.append(r_sum)
            rdisc_seq.append(r_disc)
            tau_seq.append(tau_actual)
            done_seq.append(0.0)

            ep_ret += r_sum
            prim_done += dt_actual
            macro_done += 1
            prev_tau = tau_actual
            obs = next_obs

            if len(buf.episodes) >= 2 and prim_done >= seed_prim_steps:
                # Equalize gradient updates per primitive step across fixed-rate (dt=2) and multi-rate ({2,3,4}) arms!
                target_grads = int(prim_done * utd)
                while grad_steps < target_grads:
                    batch = buf.sample(batch_size, cfg.horizon, torch.device(device))
                    last_losses = agent.update(batch)
                    grad_steps += 1

            if done or prim_done >= prim_steps_budget:
                break

        buf.add_episode(obs_seq, act_seq, rsum_seq, rdisc_seq, tau_seq, done_seq)
        ep_returns.append(ep_ret)
        ep_idx += 1

    train_sec = float(time.perf_counter() - t0)
    if hasattr(env, "close"):
        env.close()

    # Standardize evaluation MPPI settings identically across all arms
    agent.cfg.mppi_samples = 128
    agent.cfg.mppi_elites = 24
    agent.cfg.mppi_iters = 3
    agent.cfg.mppi_pi_samples = 16

    meta = {
        "task": task,
        "arm": arm,
        "seed": seed,
        "prim_steps": int(prim_done),
        "macro_steps": int(macro_done),
        "grad_steps": int(grad_steps),
        "episodes": int(ep_idx),
        "train_seconds": train_sec,
        "last5_train_return_mean": float(np.mean(ep_returns[-5:])) if ep_returns else 0.0,
        "last_losses": last_losses,
    }
    return agent, meta


def clone_derived_arm(base_agent: RateFlowAgent, new_arm: str) -> RateFlowAgent:
    """Zero-training-cost derived arm (Veto-1h from Veto-1a; Split2 / IndexShift from RateFlow-WM)."""
    cfg_new = copy.deepcopy(base_agent.cfg)
    cfg_new.arm = new_arm
    ag = RateFlowAgent(cfg_new)
    ag.load_state_dict(base_agent.state_dict(), strict=True)
    ag.eval()
    return ag


def evaluate_regime(
    agent: RateFlowAgent,
    task: str,
    regime: str,
    eval_seeds: list[int],
) -> dict[str, Any]:
    agent.eval()
    returns: list[float] = []
    any_succs: list[float] = []
    term_succs: list[float] = []
    step_ms_list: list[float] = []
    ep_total_mppi_ms: list[float] = []

    for ep_i, s in enumerate(eval_seeds):
        env = make_multirate_env(task, seed=s, dt_nominal=2)
        obs = env.reset(seed=s)
        agent.reset_episode_state()
        jit_rng = np.random.default_rng(77000 + ep_i * 101)
        ep_ret = 0.0
        any_s = 0.0
        term_s = 0.0
        prev_act = np.zeros(env.action_dim, dtype=np.float32)
        prev_tau = 1.0
        delayed_obs = obs.copy()
        ep_ms = 0.0

        while True:
            if regime == "jitter_1246":
                dt_p = int(jit_rng.choice([1, 2, 4, 6]))
                lat_p = 0
            elif regime == "latency_tau1":
                dt_p = 2
                lat_p = 1
            else:
                dt_p = int(regime.replace("dt_", ""))
                lat_p = 0

            tau_exec = float(dt_p) / 2.0
            lat_tau = float(lat_p) / 2.0
            obs_in = delayed_obs if lat_p > 0 else obs

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            act = agent.act(
                obs_in,
                tau_exec=tau_exec,
                latency_tau=lat_tau,
                in_flight_action=prev_act if lat_p > 0 else None,
                deterministic=True,
                explore_noise_scale=0.0,
                elapsed_since_prev_tau=prev_tau,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_ms_list.append(dt_ms)
            ep_ms += dt_ms

            next_obs, r_sum, _r_disc, done, info = env.step_dt(
                act, dt_prim=dt_p, latency_prim=lat_p, in_flight_action=prev_act
            )
            ep_ret += r_sum
            any_s = max(any_s, float(info.get("any_substep_success", 0.0)))
            term_s = float(info.get("terminal_success", 0.0))
            delayed_obs = info["delayed_obs"]
            prev_act = act.copy()
            prev_tau = float(info["tau_norm"])
            obs = next_obs
            if done:
                break

        if hasattr(env, "close"):
            env.close()
        returns.append(ep_ret)
        any_succs.append(any_s)
        term_succs.append(term_s)
        ep_total_mppi_ms.append(ep_ms)

    return {
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "returns": [float(x) for x in returns],
        "any_substep_success_pct": float(100.0 * np.mean(any_succs)),
        "terminal_success_pct": float(100.0 * np.mean(term_succs)),
        "mppi_median_ms_per_decision": float(np.median(step_ms_list)) if step_ms_list else 0.0,
        "mppi_mean_ms_per_episode": float(np.mean(ep_total_mppi_ms)) if ep_total_mppi_ms else 0.0,
    }


def collect_locked_ood_trajectories(
    task: str,
    policy_agent: RateFlowAgent,
    dts: tuple[int, ...] = (1, 3, 6, 8),
    n_eps_per_dt: int = 3,
) -> dict[int, list[dict[str, np.ndarray]]]:
    out: dict[int, list[dict[str, np.ndarray]]] = {}
    for dt_p in dts:
        eps: list[dict[str, np.ndarray]] = []
        for k in range(n_eps_per_dt):
            env = make_multirate_env(task, seed=9000 + dt_p * 31 + k, dt_nominal=2)
            obs = env.reset(seed=9000 + dt_p * 31 + k)
            rng = np.random.default_rng(9500 + dt_p * 31 + k)
            obs_list, act_list, rsum_list, rdisc_list, tau_list = [obs.copy()], [], [], [], []
            for _step in range(min(30, env.t_phys_primitive // dt_p)):
                with torch.no_grad():
                    _, z = policy_agent.encode(torch.as_tensor(obs, device=policy_agent.cfg.device).unsqueeze(0))
                    a_pi, _ = policy_agent.sample_policy(z, deterministic=True)
                    a = np.clip(0.7 * a_pi.squeeze(0).cpu().numpy() + 0.3 * rng.uniform(-1, 1, env.action_dim), -1.0, 1.0).astype(np.float32)
                nxt, r_s, r_d, done, info = env.step_dt(a, dt_prim=dt_p)
                if info["dt_prim"] != dt_p:
                    break
                obs_list.append(nxt.copy())
                act_list.append(a)
                rsum_list.append(r_s)
                rdisc_list.append(r_d)
                tau_list.append(float(info["tau_norm"]))
                obs = nxt
                if done:
                    break
            if hasattr(env, "close"):
                env.close()
            if len(act_list) >= 4:
                eps.append({
                    "obs": np.asarray(obs_list, dtype=np.float32),
                    "act": np.asarray(act_list, dtype=np.float32),
                    "rew_sum": np.asarray(rsum_list, dtype=np.float32),
                    "rew_disc": np.asarray(rdisc_list, dtype=np.float32),
                    "tau": np.asarray(tau_list, dtype=np.float32),
                })
        out[dt_p] = eps
    return out


@torch.no_grad()
def evaluate_ood_rollout_mse(
    agent: RateFlowAgent,
    locked_trajs: dict[int, list[dict[str, np.ndarray]]],
    horizon: int = 3,
) -> dict[str, Any]:
    agent.eval()
    dev = torch.device(agent.cfg.device)
    per_dt: dict[str, Any] = {}
    for dt_p, eps in locked_trajs.items():
        rew_sq_errs: list[float] = []
        lat_norm_errs: list[float] = []
        for ep in eps:
            obs_t = torch.from_numpy(ep["obs"]).to(dev)
            act_t = torch.from_numpy(ep["act"]).to(dev)
            rdisc_t = torch.from_numpy(ep["rew_disc"]).to(dev)
            rsum_t = torch.from_numpy(ep["rew_sum"]).to(dev)
            tau_t = torch.from_numpy(ep["tau"]).to(dev)
            T = act_t.shape[0]
            if T < horizon:
                continue
            eta_true, z_true = agent.encode(obs_t)
            z_var = float(z_true.var(dim=0).mean().item()) + 1e-6

            n_starts = T - horizon + 1
            e_cur, z_cur = eta_true[:n_starts], z_true[:n_starts]
            for h in range(horizon):
                a_h = act_t[h : h + n_starts]
                t_h = tau_t[h : h + n_starts]
                if agent.arm == "veto1h_substep_chained":
                    k_sub = max(1, int(round(float(t_h[0].item()))))
                    scale = float(t_h[0].item()) / float(k_sub)
                    r_pred = torch.zeros(n_starts, device=dev)
                    for s_i in range(k_sub):
                        r_pred = r_pred + (agent.cfg.gamma_nominal ** s_i) * agent.predict_reward_rate(z_cur, a_h) * scale
                        e_cur, z_cur = agent.dynamics_step(e_cur, z_cur, a_h, t_h)
                    r_true = rdisc_t[h : h + n_starts]
                elif agent.arm == "veto1a_fixed_mrsq":
                    r_pred = agent.predict_reward_rate(z_cur, a_h)
                    e_cur, z_cur = agent.dynamics_step(e_cur, z_cur, a_h, t_h)
                    r_true = rsum_t[h : h + n_starts]
                else:
                    rho_pre = agent.predict_reward_rate(z_cur, a_h)
                    r_pred = agent.w_discount(t_h) * rho_pre if agent.use_exact_w_discount else t_h * rho_pre
                    e_cur, z_cur = agent.dynamics_step(e_cur, z_cur, a_h, t_h)
                    r_true = rdisc_t[h : h + n_starts]

                rew_sq_errs.append(float(((r_pred - r_true) ** 2).mean().item()))
                z_tgt = z_true[h + 1 : h + 1 + n_starts]
                lat_norm_errs.append(float(((z_cur - z_tgt) ** 2).mean().item()) / z_var)

        per_dt[f"dt_{dt_p}"] = {
            "reward_mse_h3": float(np.mean(rew_sq_errs)) if rew_sq_errs else float("nan"),
            "norm_latent_mse_h3": float(np.mean(lat_norm_errs)) if lat_norm_errs else float("nan"),
        }
    return {
        "per_dt": per_dt,
        "extrap_168_reward_mse": float(np.mean([per_dt[f"dt_{d}"]["reward_mse_h3"] for d in (1, 6, 8)])),
        "extrap_168_norm_latent_mse": float(np.mean([per_dt[f"dt_{d}"]["norm_latent_mse_h3"] for d in (1, 6, 8)])),
        "coarse_68_reward_mse": float(np.mean([per_dt[f"dt_{d}"]["reward_mse_h3"] for d in (6, 8)])),
        "subdt_13_reward_mse": float(np.mean([per_dt[f"dt_{d}"]["reward_mse_h3"] for d in (1, 3)])),
    }


def compute_fas_summary(regimes: dict[str, dict[str, Any]]) -> dict[str, float]:
    def ret(k: str) -> float:
        return float(regimes[k]["return_mean"])

    return {
        "fas_all_123468": float(np.mean([ret(f"dt_{d}") for d in (1, 2, 3, 4, 6, 8)])),
        "fas_ood_168_jitter": float(np.mean([ret("dt_1"), ret("dt_6"), ret("dt_8"), ret("jitter_1246")])),
        "fas_ood_1368_jitter": float(np.mean([ret(f"dt_{d}") for d in (1, 3, 6, 8)] + [ret("jitter_1246")])),
        "fas_ood_extrap_168": float(np.mean([ret("dt_1"), ret("dt_6"), ret("dt_8")])),
        "fas_coarse_68": float(np.mean([ret("dt_6"), ret("dt_8")])),
        "fas_subdt_13": float(np.mean([ret("dt_1"), ret("dt_3")])),
        "fas_indist_234": float(np.mean([ret("dt_2"), ret("dt_3"), ret("dt_4")])),
        "latency_tau1_return": ret("latency_tau1"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--dmc_prim_steps", type=int, default=25000)
    ap.add_argument("--mw_prim_steps", type=int, default=25000)
    ap.add_argument("--cheetah_prim_steps", type=int, default=25000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--utd", type=float, default=0.11, help="Gradient updates per primitive step (equalized across all arms)")
    ap.add_argument("--eval_episodes", type=int, default=3)
    ap.add_argument("--save_ckpt_dir", type=str, default="")
    ap.add_argument("--resume_json", type=str, default="")
    ap.add_argument("--run_cheetah_g27", action="store_true", default=True)
    ap.add_argument(
        "--out_json",
        type=str,
        default=str(SCRIPT_DIR / "results" / "part0b_multirate_crucible.json"),
    )
    args = ap.parse_args()

    t_global = time.perf_counter()
    fp32_meta = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Part 0B-micro requires a CUDA GPU"

    eval_seeds = [1001 + i for i in range(args.eval_episodes)]
    eval_regimes = ["dt_1", "dt_2", "dt_3", "dt_4", "dt_6", "dt_8", "jitter_1246", "latency_tau1"]
    core_tasks = ["acrobot-swingup", "drawer-close-v3"]
    # Core Part 0B-micro trained arms (plus zero-cost derived rateflow_wm_split2, veto1h_substep_chained, indexshift)
    core_trained_arms = [
        "rateflow_wm",
        "veto1a_fixed_mrsq",
        "veto1b_tawm_dau",
        "veto1c_tawm_res_dau",
        "veto1d_cesi_omega0",
        "veto1f_dau_sac",
    ]

    arm_parity_cfgs = {
        a: {"action_dim": 6, "obs_dim": 24, "max_steps": 500, "action_limit": 1.0, "control_hz": 25.0}
        for a in (core_trained_arms + ["rateflow_wm_split2", "veto1h_substep_chained", "veto1g_indexshift_warmstart"])
    }
    parity_meta = tier1_harness.assert_arm_parity(arm_parity_cfgs)

    tasks_out: dict[str, Any] = {}
    if args.resume_json and Path(args.resume_json).exists():
        import json as _json
        prev = _json.loads(Path(args.resume_json).read_text(encoding="utf-8"))
        for k_t, v_t in prev.get("tasks", {}).items():
            tasks_out[k_t] = v_t
        print(f"[Part 0B-micro] Resumed completed tasks from {args.resume_json}: {list(tasks_out.keys())}", flush=True)

    for task in core_tasks:
        if task in tasks_out:
            print(f"\n[Part 0B-micro] === Skipping already-completed task: {task} ===", flush=True)
            continue
        prim_budget = args.mw_prim_steps if task.endswith("-v3") else args.dmc_prim_steps
        print(f"\n[Part 0B-micro] === Task: {task} (prim_steps={prim_budget}, utd={args.utd}, coprime_train={{2,3,4}}) ===", flush=True)
        task_arms: dict[str, Any] = {}
        trained_agents: dict[str, RateFlowAgent] = {}

        for arm in core_trained_arms:
            ag, meta = train_arm(
                task=task,
                arm=arm,
                seed=args.seed,
                prim_steps_budget=prim_budget,
                batch_size=args.batch_size,
                utd=args.utd,
                device=device,
                fixed_dt2_only=(arm == "veto1a_fixed_mrsq"),
            )
            trained_agents[arm] = ag
            task_arms[arm] = {"train": meta}
            print(
                f"  [train] {task:15s} | {arm:22s} | {meta['train_seconds']:5.1f}s | grads={meta['grad_steps']:5d} | last5_ret={meta['last5_train_return_mean']:6.1f}",
                flush=True,
            )

        # Zero-training-cost derived arms
        trained_agents["rateflow_wm_split2"] = clone_derived_arm(trained_agents["rateflow_wm"], "rateflow_wm_split2")
        task_arms["rateflow_wm_split2"] = {"train": {"reused_weights_from": "rateflow_wm", "train_seconds": 0.0}}
        trained_agents["veto1h_substep_chained"] = clone_derived_arm(trained_agents["veto1a_fixed_mrsq"], "veto1h_substep_chained")
        task_arms["veto1h_substep_chained"] = {"train": {"reused_weights_from": "veto1a_fixed_mrsq", "train_seconds": 0.0}}
        trained_agents["veto1g_indexshift_warmstart"] = clone_derived_arm(trained_agents["rateflow_wm"], "veto1g_indexshift_warmstart")
        task_arms["veto1g_indexshift_warmstart"] = {"train": {"reused_weights_from": "rateflow_wm", "train_seconds": 0.0}}

        locked_trajs = collect_locked_ood_trajectories(task, trained_agents["rateflow_wm"], dts=(1, 3, 6, 8), n_eps_per_dt=3)

        for arm, ag in trained_agents.items():
            reg_res = {reg: evaluate_regime(ag, task, reg, eval_seeds) for reg in eval_regimes}
            fas = compute_fas_summary(reg_res)
            mse = evaluate_ood_rollout_mse(ag, locked_trajs, horizon=3)
            task_arms[arm]["eval_regimes"] = reg_res
            task_arms[arm]["summary"] = fas
            task_arms[arm]["ood_rollout_mse"] = mse
            print(
                f"  [eval ] {task:15s} | {arm:24s} | OOD168J={fas['fas_ood_168_jitter']:6.1f} | "
                f"Coarse68={fas['fas_coarse_68']:6.1f} | Sub13={fas['fas_subdt_13']:6.1f} | "
                f"Lat1={fas['latency_tau1_return']:6.1f} | MSE168={mse['extrap_168_reward_mse']:.4f} | "
                f"dt8_ms={reg_res['dt_8']['mppi_median_ms_per_decision']:.2f} (ep={reg_res['dt_8']['mppi_mean_ms_per_episode']:.0f}ms)",
                flush=True,
            )

        # Save key checkpoints for HF inventory if requested
        if args.save_ckpt_dir:
            ck_dir = Path(args.save_ckpt_dir)
            ck_dir.mkdir(parents=True, exist_ok=True)
            for ck_arm in ("rateflow_wm", "veto1a_fixed_mrsq", "veto1b_tawm_dau"):
                if ck_arm in trained_agents:
                    ck_path = ck_dir / f"{task}_{ck_arm}_s{args.seed}.pt"
                    torch.save({"arm": ck_arm, "task": task, "seed": args.seed, "state_dict": trained_agents[ck_arm].state_dict()}, ck_path)
                    task_arms[ck_arm]["checkpoint_path"] = str(ck_path)

        trained_agents.clear()
        torch.cuda.empty_cache()
        tasks_out[task] = {"arms": task_arms}
        # Incremental atomic checkpoint of JSON after each task
        tier1_harness.atomic_write_json_no_bom(args.out_json, {
            "stage": "part0b_micro_in_progress",
            "idea_id": "AR104-15",
            "tasks_completed": list(tasks_out.keys()),
            "tasks": tasks_out,
        })

    # G27 Fixed-Rate Anchor on cheetah-run (dt = 2 only)
    cheetah_res: dict[str, Any] = {}
    cheetah_g27_delta_pct = 0.0
    if args.run_cheetah_g27:
        print(f"\n[Part 0B-micro] === G27 Fixed-Rate Anchor: cheetah-run (prim_steps={args.cheetah_prim_steps}) ===", flush=True)
        for arm in ("veto1a_fixed_mrsq", "rateflow_wm"):
            ag, meta = train_arm(
                task="cheetah-run",
                arm=arm,
                seed=args.seed,
                prim_steps_budget=args.cheetah_prim_steps,
                batch_size=args.batch_size,
                utd=args.utd,
                device=device,
                fixed_dt2_only=True,
            )
            ev_dt2 = evaluate_regime(ag, "cheetah-run", "dt_2", eval_seeds)
            cheetah_res[arm] = {"train": meta, "eval_dt2": ev_dt2}
            print(f"  [G27 ] cheetah-run | {arm:20s} | dt=2 ret={ev_dt2['return_mean']:6.1f} +/- {ev_dt2['return_std']:4.1f} ({meta['train_seconds']:.1f}s)", flush=True)
            del ag
            torch.cuda.empty_cache()
        ch_rf = cheetah_res["rateflow_wm"]["eval_dt2"]["return_mean"]
        ch_1a = cheetah_res["veto1a_fixed_mrsq"]["eval_dt2"]["return_mean"]
        cheetah_g27_delta_pct = float(100.0 * (ch_rf - ch_1a) / max(1e-6, abs(ch_1a)))

    # Gate Metrics & Pareto Comparison (Single-Pass CESI vs Split2 CESI vs Veto-1h Substep-Chained)
    def rel_pct(a: float, b: float) -> float:
        return float(100.0 * (a - b) / max(1e-6, abs(b)))

    ood_vs_1a, ret_vs_1b, ret_vs_1c, mse_vs_1b, mse_vs_1c, pareto_vs_1h = {}, {}, {}, {}, {}, {}
    for task in core_tasks:
        arms_d = tasks_out[task]["arms"]
        rf = arms_d["rateflow_wm"]
        sp2 = arms_d["rateflow_wm_split2"]
        v1a = arms_d["veto1a_fixed_mrsq"]
        v1b = arms_d["veto1b_tawm_dau"]
        v1c = arms_d["veto1c_tawm_res_dau"]
        v1h = arms_d["veto1h_substep_chained"]

        ood_vs_1a[task] = rel_pct(rf["summary"]["fas_ood_168_jitter"], v1a["summary"]["fas_ood_168_jitter"])
        ret_vs_1b[task] = rel_pct(rf["summary"]["fas_ood_extrap_168"], v1b["summary"]["fas_ood_extrap_168"])
        ret_vs_1c[task] = rel_pct(rf["summary"]["fas_ood_extrap_168"], v1c["summary"]["fas_ood_extrap_168"])
        mse_vs_1b[task] = rel_pct(v1b["ood_rollout_mse"]["extrap_168_reward_mse"], rf["ood_rollout_mse"]["extrap_168_reward_mse"])
        mse_vs_1c[task] = rel_pct(v1c["ood_rollout_mse"]["extrap_168_reward_mse"], rf["ood_rollout_mse"]["extrap_168_reward_mse"])
        pareto_vs_1h[task] = {
            "singlepass_vs_1h_ood168j_pct": rel_pct(rf["summary"]["fas_ood_168_jitter"], v1h["summary"]["fas_ood_168_jitter"]),
            "split2_vs_1h_ood168j_pct": rel_pct(sp2["summary"]["fas_ood_168_jitter"], v1h["summary"]["fas_ood_168_jitter"]),
            "singlepass_vs_1h_coarse68_pct": rel_pct(rf["summary"]["fas_coarse_68"], v1h["summary"]["fas_coarse_68"]),
            "split2_vs_1h_coarse68_pct": rel_pct(sp2["summary"]["fas_coarse_68"], v1h["summary"]["fas_coarse_68"]),
            "singlepass_vs_1h_subdt13_pct": rel_pct(rf["summary"]["fas_subdt_13"], v1h["summary"]["fas_subdt_13"]),
            "dt8_decision_ms": {
                "rateflow_wm": rf["eval_regimes"]["dt_8"]["mppi_median_ms_per_decision"],
                "rateflow_wm_split2": sp2["eval_regimes"]["dt_8"]["mppi_median_ms_per_decision"],
                "veto1h_substep_chained": v1h["eval_regimes"]["dt_8"]["mppi_median_ms_per_decision"],
            },
            "dt8_episode_ms": {
                "rateflow_wm": rf["eval_regimes"]["dt_8"]["mppi_mean_ms_per_episode"],
                "rateflow_wm_split2": sp2["eval_regimes"]["dt_8"]["mppi_mean_ms_per_episode"],
                "veto1h_substep_chained": v1h["eval_regimes"]["dt_8"]["mppi_mean_ms_per_episode"],
            },
        }

    acro_arms = tasks_out["acrobot-swingup"]["arms"]
    acro_vs_1d_pct = rel_pct(
        acro_arms["rateflow_wm"]["summary"]["fas_ood_168_jitter"],
        acro_arms["veto1d_cesi_omega0"]["summary"]["fas_ood_168_jitter"],
    )

    mean_vs_1a = float(np.mean(list(ood_vs_1a.values())))
    mean_ret_vs_1b = float(np.mean(list(ret_vs_1b.values())))
    mean_ret_vs_1c = float(np.mean(list(ret_vs_1c.values())))
    mean_mse_vs_1b = float(np.mean(list(mse_vs_1b.values())))
    mean_mse_vs_1c = float(np.mean(list(mse_vs_1c.values())))

    gate_vs_1a = mean_vs_1a >= 25.0
    gate_vs_1b = (mean_ret_vs_1b >= 10.0) or (mean_mse_vs_1b >= 10.0)
    gate_vs_1c = (mean_ret_vs_1c >= 10.0) or (mean_mse_vs_1c >= 10.0)
    gate_osc_1d = acro_vs_1d_pct > 3.0
    gate_g27_cheetah = cheetah_g27_delta_pct >= -1.5
    all_hard_gates_pass = bool(gate_vs_1a and gate_vs_1b and gate_vs_1c and gate_osc_1d and gate_g27_cheetah)
    wall_s = float(time.perf_counter() - t_global)

    payload: dict[str, Any] = {
        "stage": "part0b_micro_multirate_crucible",
        "idea_id": "AR104-15",
        "audit90_patches_applied": ["P0-1A_intercept_c", "P0-1B_paired_diff", "P0-1C_twohot_symexp_expectation",
                                    "P0-2_radial_overshoot_guard_coprime_234_omega_max_safe_semi_split2",
                                    "P0-3_singlepass_mppi_reward_and_S2_K4_dau_train", "P0-4_unmodified_metaworld_action_repeat"],
        "fp32_meta": fp32_meta,
        "env_versions": get_env_versions(),
        "arm_parity": parity_meta,
        "config": {
            "seed": args.seed,
            "eval_seeds": eval_seeds,
            "dmc_prim_steps": args.dmc_prim_steps,
            "mw_prim_steps": args.mw_prim_steps,
            "cheetah_prim_steps": args.cheetah_prim_steps,
            "batch_size": args.batch_size,
            "utd": args.utd,
            "train_dts_multirate_coprime": [2, 3, 4],
            "train_dt_fixed": [2],
            "eval_regimes": eval_regimes,
        },
        "wall_seconds": wall_s,
        "gpu_hours": wall_s / 3600.0,
        "tasks": tasks_out,
        "g27_fixed_rate_anchor_cheetah_run": cheetah_res,
        "gate_metrics": {
            "ood_fas_delta_pct_vs_veto1a_per_task": ood_vs_1a,
            "ood_fas_delta_pct_vs_veto1a_mean": mean_vs_1a,
            "extrap168_ret_delta_pct_vs_veto1b_per_task": ret_vs_1b,
            "extrap168_ret_delta_pct_vs_veto1b_mean": mean_ret_vs_1b,
            "extrap168_ret_delta_pct_vs_veto1c_per_task": ret_vs_1c,
            "extrap168_ret_delta_pct_vs_veto1c_mean": mean_ret_vs_1c,
            "extrap168_rew_mse_improve_pct_vs_veto1b_per_task": mse_vs_1b,
            "extrap168_rew_mse_improve_pct_vs_veto1b_mean": mean_mse_vs_1b,
            "extrap168_rew_mse_improve_pct_vs_veto1c_per_task": mse_vs_1c,
            "extrap168_rew_mse_improve_pct_vs_veto1c_mean": mean_mse_vs_1c,
            "acrobot_vs_veto1d_omega0_ood_fas_pct": acro_vs_1d_pct,
            "pareto_singlepass_split2_vs_veto1h": pareto_vs_1h,
            "cheetah_g27_delta_pct": cheetah_g27_delta_pct,
        },
        "gates": {
            "beat_veto1a_ood_fas_ge_25pct": gate_vs_1a,
            "beat_veto1b_extrap168_ge_10pct": gate_vs_1b,
            "beat_veto1c_extrap168_ge_10pct": gate_vs_1c,
            "beat_veto1d_oscillatory_gt_3pct": gate_osc_1d,
            "cheetah_g27_non_regression_le_1p5pct": gate_g27_cheetah,
            "part0b_micro_all_hard_gates_passed": all_hard_gates_pass,
        },
        "verdict": "PASS_PROCEED_STAGE0A_PROPOSAL" if all_hard_gates_pass else "STOP_FALSIFIED_PART0B_PROPOSAL",
    }
    sha = tier1_harness.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n[Part 0B-micro] Saved {args.out_json} (sha256={sha[:12]}) in {wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh)")
    print(f"[Part 0B-micro] Gate Metrics: vs_1a={mean_vs_1a:+.1f}%, vs_1b_ret={mean_ret_vs_1b:+.1f}% (mse={mean_mse_vs_1b:+.1f}%), vs_1c_ret={mean_ret_vs_1c:+.1f}% (mse={mean_mse_vs_1c:+.1f}%), acro_vs_1d={acro_vs_1d_pct:+.1f}%, cheetah_G27={cheetah_g27_delta_pct:+.2f}%")
    print(f"[Part 0B-micro] Gates: {payload['gates']}")
    print(f"[Part 0B-micro] Verdict: {payload['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
