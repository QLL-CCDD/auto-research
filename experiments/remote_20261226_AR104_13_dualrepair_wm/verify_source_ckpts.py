#!/usr/bin/env python3
"""Verify official TD-MPC2 source checkpoints on nominal & shifted envs + zero t=0 leakage + sim replay parity."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from shifted_envs import PART0A_SPECS, make_env
from tdmpc2_core import TDMPC2Agent, TDMPC2Config, enforce_strict_fp32_env


def eval_agent(agent: TDMPC2Agent, spec_key: str, seeds: list[int], init_zero_step: bool = False) -> dict:
    spec = PART0A_SPECS[spec_key]
    returns = []
    successes = []
    t0_start = time.time()
    for s in seeds:
        env = make_env(spec, seed=s, init_zero_step=init_zero_step)
        obs = env.reset(seed=s)
        ep_ret = 0.0
        ep_succ = 0.0
        for step in range(spec.episode_length):
            action = agent.act(obs, t0=(step == 0), eval_mode=True, mpc=True)
            obs, r, done, info = env.step(action)
            ep_ret += float(r)
            ep_succ = max(ep_succ, float(info.get("success", 0.0)))
            if done:
                break
        returns.append(ep_ret)
        successes.append(ep_succ)
    return {
        "spec_key": spec_key,
        "task_id": spec.task_id,
        "shift_name": spec.shift_name,
        "seeds": seeds,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "returns": [float(x) for x in returns],
        "success_rate": float(np.mean(successes)),
        "successes": [float(x) for x in successes],
        "wall_s": float(time.time() - t0_start),
    }


def check_sim_replay_and_t0_leakage() -> dict:
    checks = {}
    pairs = [
        ("walker_nominal", "walker_rknee_0.0x"),
        ("walker_nominal", "walker_rknee_0.15x"),
        ("cheetah_nominal", "cheetah_bthigh_0.15x_mass2.5x"),
        ("cheetah_nominal", "cheetah_bthigh_0.0x_mass2.5x"),
        ("push_v3_nominal", "push_v3_mass3.0x_fric0.25x"),
    ]
    for nom_k, sh_k in pairs:
        e_nom = make_env(PART0A_SPECS[nom_k], seed=101)
        e_sh = make_env(PART0A_SPECS[sh_k], seed=101)
        o_nom = e_nom.reset(seed=101)
        o_sh = e_sh.reset(seed=101)
        t0_diff = float(np.max(np.abs(o_nom - o_sh)))
        assert t0_diff <= 1e-6, f"t=0 leakage between {nom_k} and {sh_k}: {t0_diff}"

        # Bit-exact snapshot/restore check on shifted env
        rng = np.random.default_rng(12345)
        for _ in range(5):
            e_sh.step(rng.uniform(-1.0, 1.0, size=e_sh.action_dim).astype(np.float32))
        snap = e_sh.get_sim_state()
        seq = [rng.uniform(-1.0, 1.0, size=e_sh.action_dim).astype(np.float32) for _ in range(8)]
        obs_a, rew_a = [], []
        for a in seq:
            o, r, _, _ = e_sh.step(a)
            obs_a.append(o)
            rew_a.append(r)
        e_sh.set_sim_state(snap)
        obs_b, rew_b = [], []
        for a in seq:
            o, r, _, _ = e_sh.step(a)
            obs_b.append(o)
            rew_b.append(r)
        replay_obs_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(obs_a, obs_b)))
        replay_rew_diff = float(max(abs(a - b) for a, b in zip(rew_a, rew_b)))
        assert replay_obs_diff <= 1e-6 and replay_rew_diff <= 1e-6, (
            f"Replay mismatch on {sh_k}: obs_diff={replay_obs_diff}, rew_diff={replay_rew_diff}"
        )
        checks[sh_k] = {
            "t0_max_abs_diff": t0_diff,
            "t0_zero_leakage_ok": bool(t0_diff <= 1e-6),
            "replay_obs_diff": replay_obs_diff,
            "replay_rew_diff": replay_rew_diff,
            "replay_exact_ok": bool(replay_obs_diff <= 1e-6 and replay_rew_diff <= 1e-6),
        }
    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    fp32_meta = enforce_strict_fp32_env(seed=42)
    print("FP32 Meta:", fp32_meta, flush=True)

    checks = check_sim_replay_and_t0_leakage()
    print("t=0 & replay checks:", json.dumps(checks, indent=2), flush=True)

    seeds = [101, 102, 103]
    results = {"fp32_meta": fp32_meta, "checks": checks, "evals": {}}

    task_groups = [
        ("walker-walk-1.pt", ["walker_nominal", "walker_rknee_0.0x", "walker_rknee_0.15x"]),
        ("cheetah-run-1.pt", ["cheetah_nominal", "cheetah_bthigh_0.15x_mass2.5x", "cheetah_bthigh_0.0x_mass2.5x"]),
        ("mw-push-1.pt", ["push_v3_nominal", "push_v3_mass3.0x_fric0.25x"]),
    ]

    ckpt_dir = Path(args.ckpt_dir)
    for ckpt_name, spec_keys in task_groups:
        spec0 = PART0A_SPECS[spec_keys[0]]
        env0 = make_env(spec0, seed=101)
        cfg = TDMPC2Config(
            obs_dim=env0.obs_dim,
            action_dim=env0.action_dim,
            episode_length=spec0.episode_length,
        )
        agent = TDMPC2Agent(cfg, device="cuda")
        meta = agent.load(ckpt_dir / ckpt_name)
        print(f"\nLoaded {ckpt_name} (discount={cfg.discount:.4f}): {meta}", flush=True)
        for k in spec_keys:
            res = eval_agent(agent, k, seeds, init_zero_step=False)
            results["evals"][k] = res
            print(
                f"  {k:34s}: ret={res['mean_return']:7.1f} +- {res['std_return']:5.1f}, "
                f"sr={res['success_rate']*100:5.1f}%, wall={res['wall_s']:.1f}s",
                flush=True,
            )
            if k == "push_v3_nominal":
                # Also check with init_zero_step=True (exact tdmpc2 wrapper reset) for diagnostic comparison
                res_zs = eval_agent(agent, k, seeds, init_zero_step=True)
                results["evals"]["push_v3_nominal_init_zero_step"] = res_zs
                print(
                    f"  {'push_v3_nominal (init_zero_step)':34s}: ret={res_zs['mean_return']:7.1f} +- {res_zs['std_return']:5.1f}, "
                    f"sr={res_zs['success_rate']*100:5.1f}%, wall={res_zs['wall_s']:.1f}s",
                    flush=True,
                )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved:", args.out, flush=True)


if __name__ == "__main__":
    main()
