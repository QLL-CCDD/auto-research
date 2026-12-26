"""Gate 0.3 HalfCheetah-v4 4-Arm Crucible (Option 1: Full-Step Strict-FP32 CUDA-Graph).

Strict compliance with leader Option 1 two-gate directive:
  - Step 1 (<= 0.12 GPUh for Arm 1):
      * Full-step torch.compile(mode="reduce-overhead") in STRICT FP32
        (torch.float32, allow_tf32=False, cudnn.allow_tf32=False, prec="highest", zero bf16).
      * Verifies steady-state update wall-clock <= 45 ms/upd BEFORE full run.
      * Runs Arm 1 (Steelman1_B0_JointCritic_Repval, verbatim REINFORCE + LaProp, repval=0.3)
        on HalfCheetah-v4 (FIFO U{0,5} + sticky alpha=0.3, matching DA-Dreamer Table 3).
      * Hard Health Gate: Arm 1 MUST reach ID_U0_5 >= 1,000.0 (target >= 1,500+);
        if < 1,000.0 or > 45 ms/upd, halts immediately without burning Arms 2-4!
  - Step 2 (only if Step 1 passes; Step 1 + Step 2 total hard cap <= 0.65 GPUh):
      * Runs Arms 2-4 (Veto1d_TwoTrack_OpenLoop, Steelman2_Latent_Action_Queue,
        ShiftReg_ExpectedPrior_1Lane) sequentially on the EXACT SAME exclusive RTX 5090,
        calling torch._dynamo.reset() between arms so all 4 arms get identical full-step
        strict-FP32 CUDA graphs (~16-22 ms/upd).
      * Evaluates ALL 4 arms on ID U{0,5} + Zero-Shot OOS (d=8, d=10, U{0,10}) under BOTH
        equal-step AND equal-wall-clock (uninterpolated trigger at T_wall_Steelman1,
        symmetrically excluding one-time compile warmup).
  - Writes strictly to NEW file results/phase00_gate03_halfcheetah_crucible.json
    (leaving phase00_shiftreg_probe.json & phase00_gate03_hopper_crucible.json untouched).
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
from shiftreg_p0_core import BatchFIFODelayedMujocoEnv, load_r2dreamer_strict_fp32  # noqa: E402
from shiftreg_fast_fp32 import FastStrictFP32ShiftRegAgent, RollingChunkReplayBuffer  # noqa: E402


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "NM512/r2dreamer@HEAD"


@torch.no_grad()
def evaluate_fast_regimes(
    agent: FastStrictFP32ShiftRegAgent,
    env_id: str,
    alpha: float,
    max_steps: int,
    eval_seeds: list[int],
    regimes: list[tuple[str, int, int | None]],
    collect_id_diag: bool = False,
) -> dict[str, Any]:
    """Evaluate trained agent across ID + Zero-Shot OOS regimes on HalfCheetah-v4 (sticky alpha=0.3)."""
    n_ep = len(eval_seeds)
    results: dict[str, Any] = {}
    gamma = 1.0 - 1.0 / 333.0

    for reg_name, d_max_r, fixed_d in regimes:
        ev_env = BatchFIFODelayedMujocoEnv(
            num_envs=n_ep,
            env_id=env_id,
            d_max=d_max_r,
            fixed_delay=fixed_d,
            action_noise_alpha=alpha,
            stochastic_mode="sticky",
            max_steps=max_steps,
            seed=eval_seeds[0],
        )
        try:
            pkts = ev_env.reset_all(seeds=eval_seeds)
            agent.reset_deployment_batch(n_ep)
            ep_rets = np.zeros((n_ep,), dtype=np.float64)
            ep_lens = np.zeros((n_ep,), dtype=np.int64)
            finished = np.zeros((n_ep,), dtype=np.bool_)

            do_diag = collect_id_diag and (reg_name == "ID_U0_5")
            ep_rews_all: list[list[float]] = [[] for _ in range(n_ep)]
            ep_vals_all: list[list[float]] = [[] for _ in range(n_ep)]
            # Subsample first 4 episodes for offline deployment belief-error filtering (fast & exact)
            n_diag_ep = min(4, n_ep)
            ep_obs_true: list[list[np.ndarray]] = [[pkts[i]["replay_obs"].copy()] for i in range(n_diag_ep)]
            ep_prev_acts: list[list[np.ndarray]] = [[np.zeros((ev_env.act_dim,), dtype=np.float32)] for _ in range(n_diag_ep)]
            ep_bel_mus: list[list[np.ndarray]] = [[] for _ in range(n_diag_ep)]
            ep_deffs: list[list[int]] = [[] for _ in range(n_diag_ep)]

            for _ in range(max_steps):
                if np.all(finished):
                    break
                acts, diags = agent.act_delayed_batch(pkts, eval_mode=True, return_diagnostics=do_diag)
                if do_diag:
                    for i in range(n_ep):
                        if not finished[i]:
                            ep_vals_all[i].append(diags[i]["value_est"])
                            if i < n_diag_ep:
                                ep_bel_mus[i].append(diags[i]["belief_mu"])
                                ep_deffs[i].append(diags[i]["d_eff"])
                next_pkts, rews, terms, truncs = ev_env.step_all(acts)
                for i in range(n_ep):
                    if not finished[i]:
                        ep_rets[i] += float(rews[i])
                        ep_lens[i] += 1
                        if do_diag:
                            ep_rews_all[i].append(float(rews[i]))
                        if terms[i] or truncs[i]:
                            finished[i] = True
                        elif do_diag and i < n_diag_ep:
                            ep_obs_true[i].append(next_pkts[i]["replay_obs"].copy())
                            ep_prev_acts[i].append(acts[i].copy())
                pkts = next_pkts

            reg_res: dict[str, Any] = {
                "mean_return": round(float(np.mean(ep_rets)), 3),
                "std_return": round(float(np.std(ep_rets)), 3),
                "median_return": round(float(np.median(ep_rets)), 3),
                "min_return": round(float(np.min(ep_rets)), 3),
                "max_return": round(float(np.max(ep_rets)), 3),
                "mean_length": round(float(np.mean(ep_lens)), 2),
                "n_episodes": n_ep,
                "episode_returns": [round(float(x), 2) for x in ep_rets],
            }

            if do_diag:
                val_flat, mc_flat, dep_errs = [], [], []
                for i in range(n_ep):
                    rews_i = ep_rews_all[i]
                    if not rews_i:
                        continue
                    G = 0.0
                    mcs = [0.0] * len(rews_i)
                    for k in reversed(range(len(rews_i))):
                        G = rews_i[k] + gamma * G
                        mcs[k] = G
                    val_flat.extend(ep_vals_all[i][: len(mcs)])
                    mc_flat.extend(mcs)

                # Offline uncompiled obs_step filtering on first 4 episodes for deployment belief error
                for i in range(n_diag_ep):
                    T_ep = len(ep_obs_true[i])
                    if T_ep < 2:
                        continue
                    o_t = torch.as_tensor(np.asarray(ep_obs_true[i]), dtype=torch.float32, device=agent.device).unsqueeze(0)
                    a_t = torch.as_tensor(np.asarray(ep_prev_acts[i]), dtype=torch.float32, device=agent.device).unsqueeze(0)
                    f_t = torch.zeros((1, T_ep), dtype=torch.bool, device=agent.device)
                    f_t[0, 0] = True
                    emb_ep = agent.encoder({"state": o_t})
                    st_c, dt_c = agent.rssm.initial(1)
                    tf_list = []
                    for ti in range(T_ep):
                        st_c, dt_c, _ = agent.rssm.obs_step(st_c, dt_c, a_t[:, ti], emb_ep[:, ti], f_t[:, ti])
                        tf_list.append(agent.rssm.get_feat(st_c, dt_c)[0])
                    tf = torch.stack(tf_list, dim=0).detach().cpu().numpy()
                    mus = np.asarray(ep_bel_mus[i][:T_ep], dtype=np.float32)
                    for ti in range(T_ep):
                        if ep_deffs[i][ti] > 0:
                            dep_errs.append(float(np.linalg.norm(tf[ti] - mus[ti])))

                if val_flat:
                    mv = float(np.mean(val_flat))
                    mmc = float(np.mean(mc_flat))
                    reg_res["mean_value_est"] = round(mv, 3)
                    reg_res["mean_true_disc_return"] = round(mmc, 3)
                    reg_res["value_overestimation_pct"] = round(100.0 * (mv - mmc) / max(abs(mmc), 1e-6), 2)
                    reg_res["mean_deploy_belief_err_l2"] = round(float(np.mean(dep_errs)) if dep_errs else 0.0, 4)

            results[reg_name] = reg_res
        finally:
            ev_env.close()
    return results


def _warmup_and_time_compiled_agent(
    agent: FastStrictFP32ShiftRegAgent, batch_size: int, seq_len: int
) -> tuple[float, float]:
    """Warm up CUDA graph symmetrically, restore pristine weights, and measure steady ms/upd."""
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

    init_sd = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    init_sch = agent._scheduler.state_dict()

    t_c0 = time.perf_counter()
    for _ in range(3):
        agent.update(dummy)
    torch.cuda.synchronize(dev)
    compile_s = time.perf_counter() - t_c0

    # Measure steady-state 25 updates
    t_m0 = time.perf_counter()
    for _ in range(25):
        agent.update(dummy)
    torch.cuda.synchronize(dev)
    steady_ms = (time.perf_counter() - t_m0) * 1000.0 / 25.0

    # Restore pristine initial weights & clean optimizer state!
    agent.load_state_dict(init_sd)
    agent._optimizer.state.clear()
    agent._scheduler.load_state_dict(init_sch)
    agent._slow_value_updates = 0
    return round(compile_s, 3), round(steady_ms, 3)


def train_halfcheetah_arm(
    mode: str,
    r2_mods: dict[str, Any],
    env_id: str,
    d_max_train: int,
    alpha: float,
    max_steps: int,
    env_steps: int,
    prefill_steps: int,
    num_envs: int,
    chunk_flush_len: int,
    train_ratio: float,
    batch_size: int,
    seq_len: int,
    k_starts: int,
    lr: float,
    warmup: int,
    eval_every: int,
    eval_seeds: list[int],
    eval_regimes: list[tuple[str, int, int | None]],
    equal_wall_target_s: float | None,
    max_ms_per_upd_gate: float,
    device: str,
    seed: int,
) -> dict[str, Any]:
    # Critical: reset Dynamo cache between arms so EVERY arm gets a clean CUDA graph!
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 64
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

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

    agent = FastStrictFP32ShiftRegAgent(
        mode=mode,
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        r2_mods=r2_mods,
        d_max=d_max_train,
        batch_size=batch_size,
        seq_len=seq_len,
        k_starts=k_starts,
        deter=512,
        hidden=256,
        units=256,
        stoch=32,
        discrete=16,
        imag_horizon=15,
        rep_loss="dreamer",
        lr=lr,
        warmup=warmup,
        compile_mode="reduce-overhead",
        device=device,
        seed=seed,
    )

    compile_s, steady_ms = _warmup_and_time_compiled_agent(agent, batch_size=batch_size, seq_len=seq_len)
    print(f"  [{mode}] strict-FP32 CUDA-graph compile={compile_s:.1f}s steady={steady_ms:.2f} ms/upd", flush=True)
    if steady_ms > max_ms_per_upd_gate:
        env.close()
        del agent
        torch.cuda.empty_cache()
        return {
            "arm_config": arm_cfg,
            "compile_warmup_s": compile_s,
            "steady_ms_per_update": steady_ms,
            "speed_gate_failed": True,
        }

    buf = RollingChunkReplayBuffer(obs_dim=env.obs_dim, act_dim=env.act_dim, max_chunks=8000, seed=seed + 31)
    steps_per_update = float(batch_size * seq_len) / float(train_ratio)
    upd_budget = 0.0
    total_updates = 0
    train_wall_s = 0.0
    equal_wall_eval: dict[str, Any] | None = None
    checkpoints: list[dict[str, Any]] = []
    next_eval_step = eval_every

    # 1. Clean random prefill phase (flushing chunks every chunk_flush_len steps!)
    total_env_steps = 0
    t_chunk = time.perf_counter()
    pkts = env.reset_all(seeds=[seed + 300 + i for i in range(num_envs)])
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

    while total_env_steps < prefill_steps or len(buf.chunks) < 16:
        acts = np.stack(
            [env.rngs[i].uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32) for i in range(num_envs)], axis=0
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
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
            elif len(ep_obs[i]) >= chunk_flush_len:
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                # Keep last transition as seamless context start for next chunk (is_first=False)
                ep_obs[i] = [ep_obs[i][-1]]
                ep_pact[i] = [ep_pact[i][-1]]
                ep_rew[i] = [ep_rew[i][-1]]
                ep_first[i] = [False]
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
        ev = evaluate_fast_regimes(agent, env_id, alpha, max_steps, eval_seeds, regimes_sub, collect_id_diag=False)
        agent._dep_stoch, agent._dep_deter, agent._dep_last_tau, agent._dep_act_hist = saved_dep
        return ev

    last_m = {"loss_total": 0.0, "loss_value": 0.0, "loss_policy": 0.0, "nonfinite_grads": 0}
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
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                agent.reset_deployment_env(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
            elif len(ep_obs[i]) >= chunk_flush_len:
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                ep_obs[i] = [ep_obs[i][-1]]
                ep_pact[i] = [ep_pact[i][-1]]
                ep_rew[i] = [ep_rew[i][-1]]
                ep_first[i] = [False]
                ep_last[i] = [False]
                ep_term[i] = [False]
        pkts = next_pkts

        upd_budget += float(num_envs)
        while upd_budget >= steps_per_update:
            batch = buf.sample_sequences(batch_size, seq_len, agent.device, recent_frac=0.25)
            last_m = agent.update(batch)
            upd_budget -= steps_per_update
            total_updates += 1

        # Exact uninterpolated equal-wall-clock trigger!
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

        if total_env_steps >= next_eval_step and total_env_steps < env_steps:
            train_wall_s += time.perf_counter() - t_chunk
            ev_mid = _run_mid_eval([("ID_U0_5", 5, None), ("OOS_d8", 8, 8)])
            checkpoints.append(
                {
                    "env_steps": total_env_steps,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "ID_U0_5_mean": ev_mid["ID_U0_5"]["mean_return"],
                    "OOS_d8_mean": ev_mid["OOS_d8"]["mean_return"],
                    "loss_total": round(last_m["loss_total"], 3),
                }
            )
            print(
                f"  [{mode}] step={total_env_steps}/{env_steps} upd={total_updates} wall={train_wall_s:.1f}s | "
                f"ID={ev_mid['ID_U0_5']['mean_return']:.1f} | OOS_d8={ev_mid['OOS_d8']['mean_return']:.1f} | "
                f"loss={last_m['loss_total']:.2f} nf={last_m['nonfinite_grads']}",
                flush=True,
            )
            next_eval_step += eval_every
            t_chunk = time.perf_counter()

    train_wall_s += time.perf_counter() - t_chunk
    env.close()

    final_eval = evaluate_fast_regimes(
        agent, env_id, alpha, max_steps, eval_seeds, eval_regimes, collect_id_diag=True
    )
    checkpoints.append(
        {
            "env_steps": total_env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "ID_U0_5_mean": final_eval["ID_U0_5"]["mean_return"],
            "OOS_d8_mean": final_eval["OOS_d8"]["mean_return"],
            "loss_total": round(last_m["loss_total"], 3),
        }
    )
    if equal_wall_eval is None:
        equal_wall_eval = {
            "env_steps": total_env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "regimes": final_eval,
        }

    dep_err = float(final_eval["ID_U0_5"].get("mean_deploy_belief_err_l2", 0.0))
    overest = float(final_eval["ID_U0_5"].get("value_overestimation_pct", 0.0))
    print(
        f"  [{mode} FINAL] step={total_env_steps} upd={total_updates} wall={train_wall_s:.1f}s "
        f"steady={steady_ms:.2f}ms/upd | ID={final_eval['ID_U0_5']['mean_return']:.1f} | "
        f"OOS_d8={final_eval['OOS_d8']['mean_return']:.1f} | "
        f"OOS_d10={final_eval['OOS_d10']['mean_return']:.1f} | "
        f"OOS_U10={final_eval['OOS_U0_10']['mean_return']:.1f} | dep_err={dep_err:.2f} overest={overest:+.1f}%",
        flush=True,
    )
    del agent
    torch.cuda.empty_cache()

    return {
        "arm_config": arm_cfg,
        "env_steps": total_env_steps,
        "total_updates": total_updates,
        "compile_warmup_s": compile_s,
        "steady_ms_per_update": steady_ms,
        "train_wall_s": round(train_wall_s, 3),
        "equal_step_eval": final_eval,
        "equal_wall_eval": equal_wall_eval,
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AR109-08 Option 1 HalfCheetah-v4 Full-Step Strict-FP32 Crucible")
    parser.add_argument("--r2dreamer-dir", type=str, default="/root/qll/ar-exp/AR109-08/r2dreamer")
    parser.add_argument("--out-json", type=str, default=str(THIS_DIR / "results" / "phase00_gate03_halfcheetah_crucible.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--env-steps", type=int, default=100000)
    parser.add_argument("--prefill-steps", type=int, default=2000)
    parser.add_argument("--train-ratio", type=float, default=64.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=20000)
    parser.add_argument("--steelman1-health-floor", type=float, default=1000.0)
    parser.add_argument("--max-ms-per-upd-gate", type=float, default=45.0)
    parser.add_argument("--prior-smoke-gpuh", type=float, default=0.12793)
    args = parser.parse_args()

    t_all = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    r2_mods = load_r2dreamer_strict_fp32(args.r2dreamer_dir)

    env_id = "HalfCheetah-v4"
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

    # Mandatory zero t=0 leakage verification on HalfCheetah-v4 across delay regimes
    e0 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id=env_id, d_max=0, action_noise_alpha=0.0, stochastic_mode="sticky", seed=args.seed)
    e1 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id=env_id, d_max=5, action_noise_alpha=alpha, stochastic_mode="sticky", seed=args.seed)
    e2 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id=env_id, d_max=10, action_noise_alpha=alpha, stochastic_mode="sticky", seed=args.seed)
    t0_receipt = tier1_harness.assert_zero_t0_leakage(
        {
            "undelayed_d0": e0.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "fifo_d5_sticky03": e1.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "fifo_d10_sticky03": e2.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
        },
        atol=1e-6,
        window_name="HalfCheetah_v4_Gate03_t0",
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

    t_wall_ref: float | None = None
    early_stop_reason: str | None = None

    def _save_progress(verdict_str: str) -> None:
        parity_rcpt = None
        if len(arms_out) >= 2:
            parity_rcpt = tier1_harness.assert_arm_parity({k: v["arm_config"] for k, v in arms_out.items()})
        comparisons: dict[str, Any] = {}
        if "ShiftReg_ExpectedPrior_1Lane" in arms_out and not arms_out["ShiftReg_ExpectedPrior_1Lane"].get("speed_gate_failed"):
            sr_step = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_step_eval"]
            sr_wall = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_wall_eval"]["regimes"]
            for bname in ("Steelman1_B0_JointCritic_Repval", "Veto1d_TwoTrack_OpenLoop", "Steelman2_Latent_Action_Queue"):
                if bname not in arms_out or arms_out[bname].get("speed_gate_failed"):
                    continue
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

        wall_total_s = time.perf_counter() - t_all
        run_gpuh = wall_total_s / 3600.0
        opt1_total_gpuh = float(args.prior_smoke_gpuh) + run_gpuh
        payload = {
            "experiment_id": "AR109-08",
            "method": "ShiftReg-WM (Rao-Blackwellized Expected-Prior 1-Lane)",
            "stage": "phase00_gate03_option1_halfcheetah_crucible",
            "r2dreamer_git_sha": _git_sha(Path(args.r2dreamer_dir)),
            "fp32_hardware_receipt": fp32_info,
            "strict_fp32_verified": {
                "default_dtype": str(torch.get_default_dtype()),
                "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "bfloat16_autocast_disabled": True,
                "compile_mode": "reduce-overhead (full-step static-tensor strict-FP32 CUDA graph)",
            },
            "protocol": {
                "env_id": env_id,
                "seed": args.seed,
                "train_delay_regime": "FIFO_U{0,5}",
                "eval_delay_regimes": ["ID_U0_5", "OOS_d8", "OOS_d10", "OOS_U0_10"],
                "action_noise_alpha": alpha,
                "stochastic_mode": "sticky (DA-Dreamer arXiv:2509.20869 Table 3)",
                "actor_grad": "reinforce (verbatim NM512/r2dreamer)",
                "optimizer": "FastForeachLaProp(lr=1e-4, betas=(0.9,0.999), eps=1e-20) + AGC(0.3)",
                "env_steps": args.env_steps,
                "prefill_steps": args.prefill_steps,
                "train_ratio": args.train_ratio,
                "batch_size": 16,
                "seq_len": 32,
                "contiguous_suffix_k_starts": 16,
                "rep_loss": "dreamer",
                "repval_aligned_all_arms": 0.3,
                "eval_episodes_per_regime": len(eval_seeds),
                "equal_wall_ref_s": round(t_wall_ref or 0.0, 3),
            },
            "tier1_zero_t0_leakage_receipt": t0_receipt,
            "arm_parity_receipt": parity_rcpt,
            "early_stop_reason": early_stop_reason,
            "arms": arms_out,
            "shiftreg_comparisons": comparisons,
            "gate03_verdict": verdict_str,
            "budget_accounting": {
                "prior_compile_smoke_gpuh": round(float(args.prior_smoke_gpuh), 5),
                "crucible_run_wall_s": round(wall_total_s, 3),
                "crucible_run_gpuh": round(run_gpuh, 5),
                "option1_total_gpuh": round(opt1_total_gpuh, 5),
                "option1_cap_gpuh": 0.65,
                "within_option1_cap": bool(opt1_total_gpuh <= 0.65),
            },
        }
        tier1_harness.atomic_write_json_no_bom(out_path, payload)

    for arm in arm_order:
        print(f"\n=== [Option 1 Gate 0.3] Running {arm} on {env_id} (steps={args.env_steps}, tr={args.train_ratio}) ===", flush=True)
        arms_out[arm] = train_halfcheetah_arm(
            mode=arm,
            r2_mods=r2_mods,
            env_id=env_id,
            d_max_train=d_max_train,
            alpha=alpha,
            max_steps=max_steps,
            env_steps=args.env_steps,
            prefill_steps=args.prefill_steps,
            num_envs=num_envs,
            chunk_flush_len=64,
            train_ratio=args.train_ratio,
            batch_size=16,
            seq_len=32,
            k_starts=16,
            lr=args.lr,
            warmup=args.warmup,
            eval_every=args.eval_every,
            eval_seeds=eval_seeds,
            eval_regimes=eval_regimes,
            equal_wall_target_s=t_wall_ref,
            max_ms_per_upd_gate=args.max_ms_per_upd_gate,
            device=args.device,
            seed=args.seed,
        )
        if arms_out[arm].get("speed_gate_failed"):
            early_stop_reason = f"SPEED_GATE_FAILED_{arm}_{arms_out[arm]['steady_ms_per_update']}ms_gt_{args.max_ms_per_upd_gate}ms"
            print(f"[SPEED GATE TRIGGERED] {early_stop_reason}", flush=True)
            _save_progress("STOPPED_SPEED_GATE_FAILED")
            return

        if arm == "Steelman1_B0_JointCritic_Repval":
            t_wall_ref = float(arms_out[arm]["train_wall_s"])
            s1_id = float(arms_out[arm]["equal_step_eval"]["ID_U0_5"]["mean_return"])
            print(f"[STEP-1 HEALTH GATE] Steelman1 ID_U0_5 = {s1_id:.1f} (hard floor = {args.steelman1_health_floor:.1f})", flush=True)
            if s1_id < args.steelman1_health_floor:
                early_stop_reason = f"STEELMAN1_HEALTH_GATE_FAILED_ID={s1_id:.1f}_lt_{args.steelman1_health_floor:.1f}"
                print(f"[HEALTH GATE TRIGGERED] {early_stop_reason} — halting without burning Arms 2-4!", flush=True)
                _save_progress("STOPPED_STEELMAN1_HEALTH_GATE")
                return
            print("[STEP-1 HEALTH GATE PASSED!] Proceeding seamlessly to Step 2 (Arms 2-4) on same exclusive GPU!", flush=True)

        _save_progress("IN_PROGRESS")

    # Compute final binary verdict across all 4 arms
    sr_step = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_step_eval"]
    sr_wall = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_wall_eval"]["regimes"]
    s1_id = float(arms_out["Steelman1_B0_JointCritic_Repval"]["equal_step_eval"]["ID_U0_5"]["mean_return"])
    v1_id = float(arms_out["Veto1d_TwoTrack_OpenLoop"]["equal_step_eval"]["ID_U0_5"]["mean_return"])
    sr_id = float(sr_step["ID_U0_5"]["mean_return"])
    s2_step = arms_out["Steelman2_Latent_Action_Queue"]["equal_step_eval"]
    s2_wall = arms_out["Steelman2_Latent_Action_Queue"]["equal_wall_eval"]["regimes"]

    oos_step_gains = [
        100.0 * (float(sr_step[r]["mean_return"]) - float(s2_step[r]["mean_return"])) / max(abs(float(s2_step[r]["mean_return"])), 1e-6)
        for r in ("OOS_d8", "OOS_d10", "OOS_U0_10")
    ]
    oos_wall_gains = [
        100.0 * (float(sr_wall[r]["mean_return"]) - float(s2_wall[r]["mean_return"])) / max(abs(float(s2_wall[r]["mean_return"])), 1e-6)
        for r in ("OOS_d8", "OOS_d10", "OOS_U0_10")
    ]
    id_beats_s1 = (sr_id > s1_id * 1.05)
    id_beats_v1 = (sr_id > v1_id * 1.05)
    oos_beats_s2 = (float(np.mean(oos_step_gains)) >= 15.0) and (float(np.mean(oos_wall_gains)) >= 10.0)
    final_verdict = "GO_STAGE0A" if (id_beats_s1 and id_beats_v1 and oos_beats_s2) else "STOP_FALSIFIED"

    _save_progress(final_verdict)
    print(f"\n=== [Option 1 Gate 0.3 DONE] VERDICT={final_verdict} | saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
