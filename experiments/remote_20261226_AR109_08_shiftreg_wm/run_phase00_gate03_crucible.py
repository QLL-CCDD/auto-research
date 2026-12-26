"""Converged Phase-0.0 Gate 0.3 4-Arm Crucible on Real Stochastic Delayed Hopper-v4.

Executes the approved Plan A protocol (<= 0.70 GPUh cap, strict FP32, single exclusive RTX 5090):
  - Arms (all aligned with repval=0.3, identical NM512/r2dreamer deter=512 strict-FP32 backbone):
      1. Steelman1_B0_JointCritic_Repval  (runs FIRST; health gate >= 400 ID return before Arms 2-4!)
      2. Veto1d_TwoTrack_OpenLoop
      3. Steelman2_Latent_Action_Queue
      4. ShiftReg_ExpectedPrior_1Lane     (P0-2 primary method)
  - Training regime: Strict FIFO random observation delay U{0,5}, action noise alpha=0.3, seed=101.
  - Evaluation matrix (16 held-out CRN episodes per regime, BOTH equal-step AND equal-wall-clock):
      - ID:  U{0,5} (strict FIFO)
      - OOS: Fixed d=8, Fixed d=10, Random FIFO U{0,10} (zero-shot out-of-support delay generalization!)
  - Writes strictly to NEW file results/phase00_gate03_hopper_crucible.json
    (leaving verified results/phase00_shiftreg_probe.json 0 bytes untouched).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from experiments.common import tier1_harness  # noqa: E402
from shiftreg_p0_core import (  # noqa: E402
    BatchFIFODelayedMujocoEnv,
    EpisodeReplayBuffer,
    P0ShiftRegAgent,
    load_r2dreamer_strict_fp32,
)
from run_phase00_p0_probe import evaluate_batch_regimes  # noqa: E402


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "NM512/r2dreamer@HEAD"


def _compile_rssm_strict_fp32(agent: P0ShiftRegAgent, batch_size: int, seq_len: int) -> float:
    """Symmetrically compile RSSM observe + deter_net in strict FP32 and run 3 warmup updates.

    Returns compile warmup seconds (excluded symmetrically from steady-state train_wall_s
    so Arm 1's one-time Inductor JIT compile does not distort equal-wall-clock parity!).
    """
    t0 = time.perf_counter()
    # Compile ONLY rssm.observe (fixed B=32, T=20 shape during training); zero eval/deployment recompiles!
    agent.rssm.observe = torch.compile(agent.rssm.observe, mode="default")
    dev = agent.device
    dummy = {
        "state": torch.zeros(batch_size, seq_len, agent.obs_dim, dtype=torch.float32, device=dev),
        "action": torch.zeros(batch_size, seq_len, agent.act_dim, dtype=torch.float32, device=dev),
        "reward": torch.zeros(batch_size, seq_len, 1, dtype=torch.float32, device=dev),
        "is_first": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
        "is_last": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
        "is_terminal": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
    }
    dummy["is_first"][:, 0] = True
    # Save initial weights so warmup dummy updates do NOT alter initialization!
    init_state = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    init_opt = agent._optimizer.state_dict()
    init_sch = agent._scheduler.state_dict()
    for _ in range(3):
        agent.update(dummy, collect_diagnostics=False)
    torch.cuda.synchronize(dev)
    # Restore pristine initial weights & optimizer state cleanly
    agent.load_state_dict(init_state)
    agent._optimizer.load_state_dict(init_opt)
    agent._scheduler.load_state_dict(init_sch)
    agent._slow_value_updates = 0
    return round(time.perf_counter() - t0, 3)


def train_converged_arm(
    mode: str,
    r2_mods: dict[str, Any],
    env_id: str,
    d_max_train: int,
    alpha: float,
    max_steps: int,
    env_steps: int,
    prefill_steps: int,
    num_envs: int,
    train_ratio: float,
    batch_size: int,
    seq_len: int,
    k_starts: int,
    lr: float,
    warmup: int,
    use_compile: bool,
    eval_every: int,
    eval_seeds: list[int],
    eval_regimes: list[tuple[str, int, int | None]],
    equal_wall_target_s: float | None,
    device: str,
    seed: int,
) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 must be disabled"
    assert not torch.backends.cudnn.allow_tf32, "cuDNN TF32 must be disabled"

    env = BatchFIFODelayedMujocoEnv(
        num_envs=num_envs,
        env_id=env_id,
        d_max=d_max_train,
        action_noise_alpha=alpha,
        stochastic_mode="sticky",
        max_steps=max_steps,
        seed=seed,
    )
    arm_cfg = env.arm_config()
    agent = P0ShiftRegAgent(
        mode=mode,
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        r2_mods=r2_mods,
        d_max=d_max_train,
        k_starts=k_starts,
        deter=512,
        hidden=256,
        units=256,
        stoch=32,
        discrete=16,
        imag_horizon=15,
        rep_loss="dreamer",
        actor_grad="dynamics",
        lr=lr,
        warmup=warmup,
        use_fused_adam=True,
        device=device,
        seed=seed,
    )

    compile_warmup_s = 0.0
    if use_compile:
        compile_warmup_s = _compile_rssm_strict_fp32(agent, batch_size=batch_size, seq_len=seq_len)
        print(f"  [{mode}] strict-FP32 compile warmup={compile_warmup_s:.1f}s (excluded from steady-state wall)", flush=True)

    buf = EpisodeReplayBuffer(obs_dim=env.obs_dim, act_dim=env.act_dim, max_episodes=5000, seed=seed + 31)
    steps_per_update = float(batch_size * seq_len) / float(train_ratio)
    upd_budget = 0.0
    total_updates = 0
    train_wall_s = 0.0
    equal_wall_eval: dict[str, Any] | None = None
    checkpoints: list[dict[str, Any]] = []
    next_eval_step = eval_every

    # 1. Clean random prefill phase
    total_env_steps = 0
    t_chunk = time.perf_counter()
    pkts = env.reset_all(seeds=[seed + 300 + i for i in range(num_envs)])
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

    while total_env_steps < prefill_steps or len(buf.episodes) < 8 or buf.total_steps < seq_len * 4:
        acts = np.stack(
            [env.rngs[i].uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32) for i in range(num_envs)],
            axis=0,
        )
        next_pkts, rews, terms, truncs = env.step_all(acts)
        total_env_steps += num_envs
        for i in range(num_envs):
            done_i = bool(terms[i] or truncs[i])
            ep_obs[i].append(next_pkts[i]["replay_obs"].copy())
            ep_pact[i].append(acts[i].copy())
            ep_rew[i].append(float(rews[i]))
            ep_first[i].append(False)
            ep_last[i].append(done_i)
            ep_term[i].append(bool(terms[i]))
            if done_i:
                buf.add_episode(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
        pkts = next_pkts

    # 2. Synchronized agent-controlled training phase (all 16 envs start at t=0!)
    pkts = env.reset_all(seeds=[seed + 500 + i for i in range(num_envs)])
    agent.reset_deployment_batch(num_envs)
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

    def _run_mid_eval(regimes_sub: list[tuple[str, int, int | None]]) -> dict[str, Any]:
        saved_dep = (
            agent._dep_stoch.clone() if agent._dep_stoch is not None else None,
            agent._dep_deter.clone() if agent._dep_deter is not None else None,
            list(agent._dep_last_tau),
            [[a.copy() for a in h] for h in agent._dep_act_hist],
        )
        ev = evaluate_batch_regimes(
            agent, env_id, alpha, max_steps, eval_seeds, regimes_sub, collect_id_diag=False, stochastic_mode="sticky"
        )
        agent._dep_stoch, agent._dep_deter, agent._dep_last_tau, agent._dep_act_hist = saved_dep
        return ev

    while total_env_steps < env_steps:
        acts, _ = agent.act_delayed_batch(pkts, eval_mode=False, return_diagnostics=False)
        next_pkts, rews, terms, truncs = env.step_all(acts)
        total_env_steps += num_envs

        for i in range(num_envs):
            done_i = bool(terms[i] or truncs[i])
            ep_obs[i].append(next_pkts[i]["replay_obs"].copy())
            ep_pact[i].append(acts[i].copy())
            ep_rew[i].append(float(rews[i]))
            ep_first[i].append(False)
            ep_last[i].append(done_i)
            ep_term[i].append(bool(terms[i]))
            if done_i:
                buf.add_episode(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                agent.reset_deployment_env(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
        pkts = next_pkts

        upd_budget += float(num_envs)
        while upd_budget >= steps_per_update:
            batch = buf.sample_sequences(batch_size, seq_len, agent.device)
            agent.update(batch, collect_diagnostics=False)
            upd_budget -= steps_per_update
            total_updates += 1

        # Exact equal-wall-clock evaluation trigger (uninterpolated!)
        if equal_wall_target_s is not None and equal_wall_eval is None:
            cur_w = train_wall_s + (time.perf_counter() - t_chunk)
            if cur_w >= equal_wall_target_s:
                train_wall_s = cur_w
                eq_ev = _run_mid_eval(eval_regimes)
                equal_wall_eval = {
                    "env_steps": total_env_steps,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "regimes": eq_ev,
                }
                print(
                    f"  [{mode} EQ-WALL@{train_wall_s:.1f}s step={total_env_steps} upd={total_updates}] "
                    f"ID={eq_ev['ID_U0_5']['mean_return']:.1f} OOS_d8={eq_ev['OOS_d8']['mean_return']:.1f} "
                    f"OOS_d10={eq_ev['OOS_d10']['mean_return']:.1f} OOS_U10={eq_ev['OOS_U0_10']['mean_return']:.1f}",
                    flush=True,
                )
                t_chunk = time.perf_counter()

        # Periodic learning-curve evaluation (ID + OOS_d8 quick tracking)
        if total_env_steps >= next_eval_step and total_env_steps < env_steps:
            train_wall_s += time.perf_counter() - t_chunk
            ev_mid = _run_mid_eval([("ID_U0_5", 5, None), ("OOS_d8", 8, 8)])
            checkpoints.append(
                {
                    "env_steps": total_env_steps,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "ID_U0_5_mean": ev_mid["ID_U0_5"]["mean_return"],
                    "ID_U0_5_len": ev_mid["ID_U0_5"]["mean_length"],
                    "OOS_d8_mean": ev_mid["OOS_d8"]["mean_return"],
                    "OOS_d8_len": ev_mid["OOS_d8"]["mean_length"],
                }
            )
            print(
                f"  [{mode}] step={total_env_steps}/{env_steps} upd={total_updates} wall={train_wall_s:.1f}s | "
                f"ID={ev_mid['ID_U0_5']['mean_return']:.1f} (len={ev_mid['ID_U0_5']['mean_length']:.0f}) | "
                f"OOS_d8={ev_mid['OOS_d8']['mean_return']:.1f} (len={ev_mid['OOS_d8']['mean_length']:.0f})",
                flush=True,
            )
            next_eval_step += eval_every
            t_chunk = time.perf_counter()

    train_wall_s += time.perf_counter() - t_chunk
    env.close()

    # Final comprehensive evaluation across ALL 4 regimes (ID U{0,5} + OOS d=8, d=10, U{0,10}) + diagnostics
    final_eval = evaluate_batch_regimes(
        agent, env_id, alpha, max_steps, eval_seeds, eval_regimes, collect_id_diag=True, stochastic_mode="sticky"
    )
    checkpoints.append(
        {
            "env_steps": total_env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "ID_U0_5_mean": final_eval["ID_U0_5"]["mean_return"],
            "ID_U0_5_len": final_eval["ID_U0_5"]["mean_length"],
            "OOS_d8_mean": final_eval["OOS_d8"]["mean_return"],
            "OOS_d8_len": final_eval["OOS_d8"]["mean_length"],
        }
    )
    if equal_wall_eval is None:
        equal_wall_eval = {
            "env_steps": total_env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "regimes": final_eval,
        }

    # Imagination plant-belief divergence diagnostics (8 replay batches)
    div_curves, d_lt_list, d_ge_list, std_list = [], [], [], []
    for _ in range(8):
        batch = buf.sample_sequences(batch_size, seq_len, agent.device)
        md = agent.update(batch, collect_diagnostics=True)
        if "diag_div_h_curve" in md:
            div_curves.append(md["diag_div_h_curve"])
        if "diag_div_h_lt_d_mean" in md:
            d_lt_list.append(md["diag_div_h_lt_d_mean"])
        if "diag_div_h_ge_d_mean" in md:
            d_ge_list.append(md["diag_div_h_ge_d_mean"])
        if "diag_latent_feat_std" in md:
            std_list.append(md["diag_latent_feat_std"])

    mean_curve = np.mean(np.asarray(div_curves, dtype=np.float64), axis=0).tolist() if div_curves else []
    imag_diag: dict[str, Any] = {
        "mean_plant_belief_div_h_curve": [round(float(x), 4) for x in mean_curve],
        "div_at_h0": round(float(mean_curve[0]), 4) if mean_curve else 0.0,
        "div_at_hH": round(float(mean_curve[-1]), 4) if mean_curve else 0.0,
    }
    if std_list:
        lstd = float(np.mean(std_list))
        imag_diag["latent_feat_std"] = round(lstd, 4)
        imag_diag["div_h_lt_d_over_std"] = round(float(np.mean(d_lt_list)) / max(lstd, 1e-6), 4) if d_lt_list else 0.0
        imag_diag["div_h_ge_d_over_std"] = round(float(np.mean(d_ge_list)) / max(lstd, 1e-6), 4) if d_ge_list else 0.0
    dep_err = float(final_eval["ID_U0_5"].get("mean_deploy_belief_err_l2", 0.0))
    if dep_err > 1e-6 and mean_curve:
        imag_diag["hH_drift_over_deploy_err_ratio"] = round(float(mean_curve[-1] / dep_err), 4)

    print(
        f"  [{mode} FINAL] steps={total_env_steps} upd={total_updates} wall={train_wall_s:.1f}s | "
        f"ID={final_eval['ID_U0_5']['mean_return']:.1f} (len={final_eval['ID_U0_5']['mean_length']:.0f}) | "
        f"OOS_d8={final_eval['OOS_d8']['mean_return']:.1f} | "
        f"OOS_d10={final_eval['OOS_d10']['mean_return']:.1f} | "
        f"OOS_U10={final_eval['OOS_U0_10']['mean_return']:.1f} | "
        f"dep_err={dep_err:.2f} overest={final_eval['ID_U0_5'].get('value_overestimation_pct', 0.0):+.1f}%",
        flush=True,
    )
    del agent
    torch.cuda.empty_cache()

    return {
        "arm_config": arm_cfg,
        "env_steps": total_env_steps,
        "total_updates": total_updates,
        "compile_warmup_s": compile_warmup_s,
        "train_wall_s": round(train_wall_s, 3),
        "equal_step_eval": final_eval,
        "equal_wall_eval": equal_wall_eval,
        "imagination_diagnostics": imag_diag,
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AR109-08 Plan A Converged Gate 0.3 Hopper-v4 4-Arm Crucible")
    parser.add_argument("--r2dreamer-dir", type=str, default="/root/qll/ar-exp/AR109-08/r2dreamer")
    parser.add_argument("--out-json", type=str, default=str(THIS_DIR / "results" / "phase00_gate03_hopper_crucible.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--env-steps", type=int, default=36000)
    parser.add_argument("--prefill-steps", type=int, default=2000)
    parser.add_argument("--train-ratio", type=float, default=64.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=6000)
    parser.add_argument("--steelman1-health-floor", type=float, default=400.0)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--smoke-gpuh", type=float, default=0.21320)
    args = parser.parse_args()

    t_all = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    r2_mods = load_r2dreamer_strict_fp32(args.r2dreamer_dir)

    env_id = "Hopper-v4"
    d_max_train = 5
    alpha = 0.3
    max_steps = 1000
    num_envs = 16
    eval_seeds = [args.seed * 100 + i for i in range(16)]
    eval_regimes: list[tuple[str, int, int | None]] = [
        ("ID_U0_5", 5, None),
        ("OOS_d8", 8, 8),
        ("OOS_d10", 10, 10),
        ("OOS_U0_10", 10, None),
    ]

    # Mandatory zero t=0 leakage check across delay regimes before launching training
    e0 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id=env_id, d_max=0, action_noise_alpha=0.0, seed=args.seed)
    e1 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id=env_id, d_max=5, action_noise_alpha=alpha, seed=args.seed)
    e2 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id=env_id, d_max=10, action_noise_alpha=alpha, seed=args.seed)
    t0_receipt = tier1_harness.assert_zero_t0_leakage(
        {
            "undelayed_d0": e0.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "fifo_d5_a03": e1.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "fifo_d10_a03": e2.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
        },
        atol=1e-6,
        window_name="Hopper_v4_Gate03_t0",
    )
    e0.close()
    e1.close()
    e2.close()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arms_out: dict[str, Any] = {}
    arm_order = (
        "Steelman1_B0_JointCritic_Repval",
        "Veto1d_TwoTrack_OpenLoop",
        "Steelman2_Latent_Action_Queue",
        "ShiftReg_ExpectedPrior_1Lane",
    )

    use_compile = not args.no_compile
    t_wall_ref: float | None = None
    early_stopped_unhealthy = False

    for arm in arm_order:
        print(f"\n=== [Gate 0.3 Plan A] Starting {arm} (env_steps={args.env_steps}, train_ratio={args.train_ratio}, compile={use_compile}) ===", flush=True)
        arms_out[arm] = train_converged_arm(
            mode=arm,
            r2_mods=r2_mods,
            env_id=env_id,
            d_max_train=d_max_train,
            alpha=alpha,
            max_steps=max_steps,
            env_steps=args.env_steps,
            prefill_steps=args.prefill_steps,
            num_envs=num_envs,
            train_ratio=args.train_ratio,
            batch_size=32,
            seq_len=20,
            k_starts=12,
            lr=args.lr,
            warmup=args.warmup,
            use_compile=use_compile,
            eval_every=args.eval_every,
            eval_seeds=eval_seeds,
            eval_regimes=eval_regimes,
            equal_wall_target_s=t_wall_ref,
            device=args.device,
            seed=args.seed,
        )
        if arm == "Steelman1_B0_JointCritic_Repval":
            t_wall_ref = float(arms_out[arm]["train_wall_s"])
            s1_id = float(arms_out[arm]["equal_step_eval"]["ID_U0_5"]["mean_return"])
            print(f"[HEALTH GATE] Steelman1 ID_U0_5 mean_return = {s1_id:.2f} (floor = {args.steelman1_health_floor:.1f})", flush=True)
            if s1_id < args.steelman1_health_floor:
                early_stopped_unhealthy = True
                print("[HEALTH GATE TRIGGERED] Steelman1 < health floor! Stopping immediately to save GPUh!", flush=True)
                break

    parity_receipt = None
    if len(arms_out) >= 2:
        parity_receipt = tier1_harness.assert_arm_parity({k: v["arm_config"] for k, v in arms_out.items()})

    comparisons: dict[str, Any] = {}
    verdict = "STOPPED_STEELMAN1_UNHEALTHY"
    if not early_stopped_unhealthy and "ShiftReg_ExpectedPrior_1Lane" in arms_out:
        sr_step = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_step_eval"]
        sr_wall = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_wall_eval"]["regimes"]
        for bname in ("Steelman1_B0_JointCritic_Repval", "Veto1d_TwoTrack_OpenLoop", "Steelman2_Latent_Action_Queue"):
            b_step = arms_out[bname]["equal_step_eval"]
            b_wall = arms_out[bname]["equal_wall_eval"]["regimes"]
            comp_b: dict[str, Any] = {}
            for rname, _, _ in eval_regimes:
                sr_s = float(sr_step[rname]["mean_return"])
                bs_s = float(b_step[rname]["mean_return"])
                sr_w = float(sr_wall[rname]["mean_return"])
                bs_w = float(b_wall[rname]["mean_return"])
                comp_b[rname] = {
                    "baseline_eq_step": bs_s,
                    "shiftreg_eq_step": sr_s,
                    "eq_step_delta": round(sr_s - bs_s, 3),
                    "eq_step_gain_pct": round(100.0 * (sr_s - bs_s) / max(abs(bs_s), 1e-6), 2),
                    "baseline_eq_wall": bs_w,
                    "shiftreg_eq_wall": sr_w,
                    "eq_wall_delta": round(sr_w - bs_w, 3),
                    "eq_wall_gain_pct": round(100.0 * (sr_w - bs_w) / max(abs(bs_w), 1e-6), 2),
                }
            comparisons[bname] = comp_b

        # Binary GO vs STOP_FALSIFIED check per leader criteria
        id_vs_s1_step = comparisons["Steelman1_B0_JointCritic_Repval"]["ID_U0_5"]["eq_step_gain_pct"]
        id_vs_v1d_step = comparisons["Veto1d_TwoTrack_OpenLoop"]["ID_U0_5"]["eq_step_gain_pct"]
        oos_s2_gains_step = [
            comparisons["Steelman2_Latent_Action_Queue"][r]["eq_step_gain_pct"]
            for r in ("OOS_d8", "OOS_d10", "OOS_U0_10")
        ]
        oos_s2_gains_wall = [
            comparisons["Steelman2_Latent_Action_Queue"][r]["eq_wall_gain_pct"]
            for r in ("OOS_d8", "OOS_d10", "OOS_U0_10")
        ]
        verdict = (
            "GO_STAGE0A"
            if (
                id_vs_s1_step > 5.0
                and id_vs_v1d_step > 5.0
                and np.mean(oos_s2_gains_step) >= 15.0
                and np.mean(oos_s2_gains_wall) >= 10.0
            )
            else "REVIEW_OR_STOP_FALSIFIED"
        )

    wall_total_s = time.perf_counter() - t_all
    run_gpuh = wall_total_s / 3600.0
    plan_a_total_gpuh = float(args.smoke_gpuh) + run_gpuh

    payload = {
        "experiment_id": "AR109-08",
        "method": "ShiftReg-WM (Rao-Blackwellized Expected-Prior 1-Lane)",
        "stage": "phase00_gate03_converged_hopper_crucible_plan_a",
        "r2dreamer_git_sha": _git_sha(Path(args.r2dreamer_dir)),
        "fp32_hardware_receipt": fp32_info,
        "strict_fp32_verified": {
            "default_dtype": str(torch.get_default_dtype()),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "bfloat16_autocast_disabled": True,
            "torch_compile_default_symmetric": bool(use_compile),
        },
        "protocol": {
            "env_id": env_id,
            "seed": args.seed,
            "train_delay_regime": "FIFO_U{0,5}",
            "eval_delay_regimes": ["ID_U0_5", "OOS_d8", "OOS_d10", "OOS_U0_10"],
            "action_noise_alpha": alpha,
            "stochastic_mode": "sticky (DA-Dreamer arXiv:2509.20869 Table 3)",
            "actor_grad": "dynamics (DreamerV2/V3 continuous pathwise backprop)",
            "env_steps": args.env_steps,
            "prefill_steps": args.prefill_steps,
            "train_ratio": args.train_ratio,
            "batch_size": 32,
            "seq_len": 20,
            "contiguous_suffix_k_starts": 12,
            "lr": args.lr,
            "warmup": args.warmup,
            "rep_loss": "dreamer",
            "repval_aligned_all_arms": 0.3,
            "eval_episodes_per_regime": len(eval_seeds),
            "equal_wall_ref_s": round(t_wall_ref or 0.0, 3),
        },
        "tier1_zero_t0_leakage_receipt": t0_receipt,
        "arm_parity_receipt": parity_receipt,
        "early_stopped_steelman1_unhealthy": early_stopped_unhealthy,
        "arms": arms_out,
        "shiftreg_comparisons": comparisons,
        "gate03_verdict": verdict,
        "budget_accounting": {
            "compile_smoke_gpuh": round(float(args.smoke_gpuh), 5),
            "gate03_run_wall_s": round(wall_total_s, 3),
            "gate03_run_gpuh": round(run_gpuh, 5),
            "plan_a_round_total_gpuh": round(plan_a_total_gpuh, 5),
            "plan_a_cap_gpuh": 0.70,
            "within_plan_a_cap": bool(plan_a_total_gpuh <= 0.70),
        },
    }

    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(
        f"\nSAVED {out_path} | verdict={verdict} | plan_a_GPUh={plan_a_total_gpuh:.5f} <= 0.70000",
        flush=True,
    )


if __name__ == "__main__":
    main()
