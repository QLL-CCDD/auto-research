#!/usr/bin/env python3
"""Train converged Oracle Target Q_tgt^* TD-MPC2 checkpoints on Part 0A abrupt shifts (P0-3).

Uses official verified Hugging Face single-task TD-MPC2 source checkpoints (0 GPUh pretraining):
  - walker-walk-1.pt (nominal 994.9 +- 1.2)
  - quadruped-walk-1.pt (nominal 979.1 +- 10.9)
  - cheetah-run-1.pt (nominal 862.8 +- 10.2)

Trains converged target Q_tgt^* ceilings on:
  1. walker_rknee_0.0x (Primary Cliff 1: right-knee 0.0x fault)
  2. walker_rknee_0.0x_mass2.0x (Extreme Cliff 1b: right-knee 0.0x + 2.0x mass)
  3. quadruped_frleg_0.0x (Primary Cliff 2: front-right leg 0.0x fault)
  4. quadruped_frleg_0.0x_mass2.5x (Primary Cliff 2b: front-right leg 0.0x + 2.5x mass)
  5. cheetah_bthigh_0.15x_mass2.5x (Non-Cliff Control: rear-thigh 0.15x + 2.5x mass)

Strict torch.float32 (allow_tf32=False). Uses fast N=64, I=3 MPPI during training collection
matching P0-3 Part 0A parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from shifted_envs import PART0A_SPECS, make_env
from tdmpc2_core import SequenceReplayBuffer, TDMPC2Agent, TDMPC2Config, enforce_strict_fp32_env


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_policy(
    agent: TDMPC2Agent,
    spec_key: str,
    eval_seeds: list[int],
    num_samples: int = 64,
    iterations: int = 3,
) -> dict[str, Any]:
    spec = PART0A_SPECS[spec_key]
    rets = []
    for s in eval_seeds:
        env = make_env(spec, seed=s)
        obs = env.reset(seed=s)
        ep_ret = 0.0
        for t in range(spec.episode_length):
            act = agent.act(
                obs,
                t0=(t == 0),
                eval_mode=True,
                mpc=True,
                num_samples=num_samples,
                iterations=iterations,
                num_elites=max(8, num_samples // 4),
                num_pi_trajs=max(4, num_samples // 8),
            )
            obs, r, done, _ = env.step(act)
            ep_ret += float(r)
            if done:
                break
        rets.append(ep_ret)
    return {
        "mean_return": float(np.mean(rets)),
        "std_return": float(np.std(rets)),
        "returns": [float(x) for x in rets],
    }


def train_oracle_target(
    spec_key: str,
    init_ckpt: Path,
    save_path: Path,
    total_steps: int = 30000,
    seed: int = 11,
    seed_steps: int = 2000,
    eval_every: int = 5000,
    early_stop_ret: float = 920.0,
) -> dict[str, Any]:
    spec = PART0A_SPECS[spec_key]
    eval_seeds = [1001, 1002, 1003]

    env = make_env(spec, seed=seed)
    cfg = TDMPC2Config(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        episode_length=spec.episode_length,
    )
    agent = TDMPC2Agent(cfg, device="cuda")
    agent.load(init_ckpt)
    print(f"\n[{spec_key}] Warm-started from {init_ckpt.name} (discount={cfg.discount:.4f})", flush=True)

    buf = SequenceReplayBuffer(
        capacity_episodes=max(200, (total_steps // spec.episode_length) + 20),
        episode_length=spec.episode_length,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
    )
    rng = np.random.default_rng(seed * 9973 + 17)
    t_start = time.time()

    env_steps = 0
    ep_idx = 0
    best_ret = -1e9
    best_eval: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    streak = 0

    while env_steps < total_steps:
        ep_seed = int(seed * 100000 + ep_idx)
        obs = env.reset(seed=ep_seed)
        obs_buf = [obs.copy()]
        act_buf = []
        rew_buf = []
        ep_ret = 0.0

        for t in range(spec.episode_length):
            if env_steps < seed_steps:
                base_a = agent.act(obs, t0=(t == 0), eval_mode=False, mpc=False)
                act = np.clip(base_a + rng.normal(0.0, 0.35, size=env.action_dim).astype(np.float32), -1.0, 1.0)
            else:
                act = agent.act(
                    obs,
                    t0=(t == 0),
                    eval_mode=False,
                    mpc=True,
                    num_samples=64,
                    iterations=3,
                    num_elites=16,
                    num_pi_trajs=8,
                )
            next_obs, r, done, _ = env.step(act)
            obs_buf.append(next_obs.copy())
            act_buf.append(act.copy())
            rew_buf.append(float(r))
            ep_ret += float(r)
            obs = next_obs
            env_steps += 1
            if done:
                break

        buf.add_episode(
            np.asarray(obs_buf, dtype=np.float32),
            np.asarray(act_buf, dtype=np.float32),
            np.asarray(rew_buf, dtype=np.float32),
        )
        ep_idx += 1

        if env_steps >= seed_steps and buf.size >= 4:
            for _ in range(len(act_buf)):
                o_b, a_b, r_b = buf.sample(cfg.batch_size, cfg.horizon, agent.device, rng)
                agent.update(o_b, a_b, r_b)

        if env_steps >= eval_every and (env_steps % eval_every < spec.episode_length or env_steps >= total_steps):
            ev = evaluate_policy(agent, spec_key, eval_seeds, num_samples=64, iterations=3)
            wall = time.time() - t_start
            rec = {
                "env_steps": int(env_steps),
                "episodes": int(ep_idx),
                "wall_s": float(wall),
                "train_ep_ret": float(ep_ret),
                "eval_mean_return": ev["mean_return"],
                "eval_std_return": ev["std_return"],
            }
            history.append(rec)
            saved = False
            if ev["mean_return"] > best_ret:
                best_ret = ev["mean_return"]
                best_eval = ev
                saved = True
                agent.save(save_path, metadata={
                    "spec_key": spec_key,
                    "task_id": spec.task_id,
                    "shift_name": spec.shift_name,
                    "env_steps": int(env_steps),
                    "seed": int(seed),
                    "init_ckpt": init_ckpt.name,
                    "eval_mean_return": ev["mean_return"],
                })
            print(
                f"[{spec_key}] step={env_steps:6d}/{total_steps} wall={wall:5.1f}s "
                f"train_ret={ep_ret:6.1f} eval_ret={ev['mean_return']:6.1f} +- {ev['std_return']:4.1f} saved={saved}",
                flush=True,
            )
            if ev["mean_return"] >= early_stop_ret:
                streak += 1
                if streak >= 2:
                    print(f"[{spec_key}] Early-stop >= {early_stop_ret} reached twice at step {env_steps}.", flush=True)
                    break
            else:
                streak = 0

    wall_total = time.time() - t_start
    return {
        "spec_key": spec_key,
        "save_path": str(save_path),
        "sha256": sha256_file(save_path) if save_path.exists() else None,
        "total_steps_run": int(env_steps),
        "wall_s": float(wall_total),
        "gpuh": float(wall_total / 3600.0),
        "best_eval": best_eval,
        "history": history,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--only", type=str, default="", help="Optional comma-separated spec_keys to train")
    args = ap.parse_args()

    fp32_meta = enforce_strict_fp32_env(seed=1)
    ckpt_dir = Path(args.ckpt_dir)

    jobs = [
        ("walker_rknee_0.0x", "walker-walk-1.pt", "walker_rknee_0.0x_oracle_tgt.pt", 11, 920.0),
        ("walker_rknee_0.0x_mass2.0x", "walker-walk-1.pt", "walker_rknee_0.0x_mass2.0x_oracle_tgt.pt", 12, 880.0),
        ("quadruped_frleg_0.0x", "quadruped-walk-1.pt", "quadruped_frleg_0.0x_oracle_tgt.pt", 13, 920.0),
        ("quadruped_frleg_0.0x_mass2.5x", "quadruped-walk-1.pt", "quadruped_frleg_0.0x_mass2.5x_oracle_tgt.pt", 14, 920.0),
        ("cheetah_bthigh_0.15x_mass2.5x", "cheetah-run-1.pt", "cheetah_bthigh_0.15x_mass2.5x_oracle_tgt.pt", 15, 750.0),
    ]
    if args.only.strip():
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        jobs = [j for j in jobs if j[0] in wanted]
        assert jobs, f"No matching jobs for {wanted}"

    t0 = time.time()
    summary: dict[str, Any] = {"fp32_meta": fp32_meta, "runs": {}}
    for spec_key, src_name, dst_name, sd, es_ret in jobs:
        summary["runs"][spec_key] = train_oracle_target(
            spec_key=spec_key,
            init_ckpt=ckpt_dir / src_name,
            save_path=ckpt_dir / dst_name,
            total_steps=args.steps,
            seed=sd,
            early_stop_ret=es_ret,
        )

    summary["total_wall_s"] = float(time.time() - t0)
    summary["total_gpuh"] = float(summary["total_wall_s"] / 3600.0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll 5 Oracle target trainings finished in {summary['total_wall_s']:.1f}s ({summary['total_gpuh']:.3f} GPUh).", flush=True)


if __name__ == "__main__":
    main()
