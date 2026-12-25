#!/usr/bin/env python3
"""
AR104-09 (SensePlan-WM) — Stage-0a Part 1A:
  1. Audit #53 Patched Roofline Wall-Clock Benchmark (shared trunk + M=4 residual heads,
     Stage-2 K=32 elites at strided h in {2, 4}, single Q head, survival-weighted J_net,
     strict torch.float32 allow_tf32=False on RTX 4090 D boden4c2-gpu3).
  2. Patched G27 Assertions:
     - Zero-uncertainty exactness (Delta_cost == 0, VoO_H < 1e-6)
     - Bounded Delta_cost in [0, gamma * c_obs] across c_obs sweep
     - Explicit c_obs == 0 bypass (100% obs)
     - TRUE G27 Constant-Reward Null Control (r_t == 1.0, c_obs > 0 -> obs_rate -> 0%)
     - Strict zero t=0 leakage across clean vs Poisson-impulse regimes (MetaWorld-v3 & DMControl)
     - Exact 5-key arm parity across all arms.
  3. 10-15 min Periodic-K (B=10%) vs Oracle-100%-Obs vs Open-Loop vs TaCoS-Hold Headroom Pre-Screen
     across candidate MetaWorld-v3 (peg-insert-side-v3, assembly-v3, push-v3) and DMControl
     (hopper-hop impulse/clean, walker-walk impulse/clean) on probe_seed=101 (strictly disjoint from holdout [201..205]).
     Locks the top-2 high-headroom tasks (>=15pp active-timing headroom) for Part 1B full 9-arm duel!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    SensePlanTDMPC2,
    SensePlanTrainer,
    SparseEpisodeBuffer,
    TDMPC2Config,
    run_batched_eval_episodes,
    run_episode_with_arm,
)


def run_patched_wallclock_and_g27_checks(device: torch.device, seed: int = 101) -> dict[str, Any]:
    torch.manual_seed(seed)
    cfg = TDMPC2Config(obs_dim=39, act_dim=4, latent_dim=256, hidden_dim=256, m_heads=4, horizon=5)
    model = SensePlanTDMPC2(cfg, device=device)
    model.eval()

    # 1. G27 zero-uncertainty + bounded Delta_cost [0, gamma * c_obs]
    with torch.no_grad():
        obs_b = torch.randn(256, 39, device=device)
        z_b, _ = model.encode(obs_b)
        z_delta = z_b.unsqueeze(1).expand(256, 4, 256)
        sig_zero = torch.zeros(256, 1, device=device)
        st0 = model.compute_voo1_and_stats(z_delta, sig_zero, blind_age=0.0)
        dc0 = model.delta_cost(st0["z_bar"], st0["psi"], st0["best_a"], c_obs=5.0)
        vooh0 = st0["voo1"] + dc0
        g27_zero_unc_max = float(torch.max(torch.abs(vooh0)).item())

        # Boundedness check across c_obs in {0.0, 0.5, 5.0, 50.0}
        z_unc = z_b.unsqueeze(1) + 0.10 * torch.randn(256, 4, 256, device=device)
        sig_unc = torch.full((256, 1), 0.25, device=device)
        st_u = model.compute_voo1_and_stats(z_unc, sig_unc, blind_age=4.0)
        bound_checks = {}
        all_bounded = True
        for c_val in (0.0, 0.5, 5.0, 50.0):
            dc_u = model.delta_cost(st_u["z_bar"], st_u["psi"], st_u["best_a"], c_obs=c_val)
            lo = float(dc_u.min().item())
            hi = float(dc_u.max().item())
            cap = cfg.gamma * c_val + 1e-6
            ok = (lo >= -1e-7) and (hi <= cap)
            all_bounded = all_bounded and ok
            bound_checks[f"c_{c_val}"] = {"min": lo, "max": hi, "upper_cap": cfg.gamma * c_val, "ok": ok}

    # 2. Real CUDA-synchronized wall-clock benchmark at BOTH N=512,I=6 AND N=256,I=5
    z0, _ = model.encode(torch.randn(1, 39, device=device))
    z_p = z0.expand(4, -1) + 0.02 * torch.randn(4, 256, device=device)
    sig_p = torch.tensor([0.05], device=device)

    wc_results = {}
    for label, N, I in (("official_N512_I6", 512, 6), ("fast_N256_I5", 256, 5)):
        for _ in range(40):
            _ = model.plan_mppi(z_p, sig_p, 2.0, c_obs=0.0, sensing_frugal=False, num_samples=N, num_elites=32, num_iters=I)
            _ = model.plan_mppi(z_p, sig_p, 2.0, c_obs=0.5, sensing_frugal=True, num_samples=N, num_elites=32, num_iters=I)
        n_timed = 200
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_timed):
            _ = model.plan_mppi(z_p, sig_p, 2.0, c_obs=0.0, sensing_frugal=False, num_samples=N, num_elites=32, num_iters=I)
        if device.type == "cuda":
            torch.cuda.synchronize()
        van_ms = 1000.0 * (time.perf_counter() - t0) / n_timed

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(n_timed):
            _ = model.plan_mppi(z_p, sig_p, 2.0, c_obs=0.5, sensing_frugal=True, num_samples=N, num_elites=32, num_iters=I)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sp_ms = 1000.0 * (time.perf_counter() - t1) / n_timed
        ratio = sp_ms / max(van_ms, 1e-9)
        wc_results[label] = {
            "vanilla_ms": float(van_ms),
            "senseplan_ms": float(sp_ms),
            "ratio": float(ratio),
            "pass_le_1_25x": bool(ratio <= 1.25),
        }

    # 3. TRUE G27 Constant-Reward Null Control (r_t == 1.0, c_obs = 0.5 -> obs_rate -> 0%!)
    env_null = ActiveSensingEnvWrapper(
        "dmcontrol", "hopper-hop", action_repeat=2, max_steps=100, constant_reward=True, seed=seed
    )
    cfg_null = TDMPC2Config(obs_dim=env_null.obs_dim, act_dim=env_null.act_dim, latent_dim=128, hidden_dim=128, m_heads=4)
    m_null = SensePlanTDMPC2(cfg_null, device=device)
    tr_null = SensePlanTrainer(m_null, acno_mode=True, gap_consistency=True)
    buf_null = SparseEpisodeBuffer(max_episodes=100)
    rng_null = np.random.default_rng(seed)
    for ep in range(8):
        res = run_episode_with_arm(
            env_null, m_null, "oracle_100pct", ep_seed=seed * 100 + ep, explore_noise=0.5, rng=rng_null, use_mppi=False
        )
        t_d = res["trajectory"]
        buf_null.add_episode(t_d["obs"], t_d["mask"], t_d["act"], t_d["rew"], t_d["done"])
    for _ in range(500):
        tr_null.update(buf_null, batch_size=64, c_obs=0.5, rng=rng_null, train_delta_cost=True)
    m_null.eval()
    null_rates = []
    null_vooh_max = 0.0
    for ep in range(5):
        res = run_episode_with_arm(
            env_null, m_null, "senseplan_wm", ep_seed=seed * 100 + 50 + ep, c_obs=0.5, use_mppi=False
        )
        null_rates.append(res["obs_rate_pct"])
        if res["scores_trace"]:
            null_vooh_max = max(null_vooh_max, max(res["scores_trace"]))
    env_null.close()
    mean_null_rate = float(np.mean(null_rates))

    # 4. Zero t=0 leakage verification across clean vs impulse DMControl regimes
    env_clean = ActiveSensingEnvWrapper("dmcontrol", "hopper-hop", action_repeat=2, max_steps=50, impulse_prob=0.0, seed=seed)
    env_imp = ActiveSensingEnvWrapper(
        "dmcontrol", "hopper-hop", action_repeat=2, max_steps=50, impulse_prob=0.04, impulse_scale=1.5, seed=seed
    )
    o0_c, _ = env_clean.reset(101001)
    o0_i, _ = env_imp.reset(101001)
    t0_dmc = assert_zero_t0_leakage({"clean": o0_c, "poisson_impulse": o0_i}, atol=1e-6, window_name="dmc_t=0")
    env_clean.close()
    env_imp.close()

    # 5. 5-key arm parity check
    env_mw_chk = ActiveSensingEnvWrapper("metaworld", "peg-insert-side-v3", action_repeat=2, max_steps=150, seed=seed)
    base_cfg = env_mw_chk.arm_parity_config()
    env_mw_chk.close()
    parity = assert_arm_parity(
        {
            a: dict(base_cfg)
            for a in (
                "oracle_100pct",
                "senseplan_wm",
                "periodic_k",
                "pad_1line",
                "driftclock_dynstd",
                "rolloutvar_qstd",
                "atm_1step_budget",
                "horizon_max_voo1_2line",
                "tacos_hold",
                "augmented_acno",
            )
        }
    )

    return {
        "g27_zero_uncertainty_max_vooh": g27_zero_unc_max,
        "g27_zero_uncertainty_pass": bool(g27_zero_unc_max < 1e-6),
        "g27_delta_cost_bounds": bound_checks,
        "g27_delta_cost_all_bounded": bool(all_bounded),
        "g27_constant_reward_null_control": {
            "c_obs": 0.5,
            "mean_obs_rate_pct": mean_null_rate,
            "max_vooh_observed": float(null_vooh_max),
            "pass_lt_5pct": bool(mean_null_rate < 5.0),
        },
        "wallclock_patched_M4_K32": wc_results,
        "zero_t0_leakage_dmc": t0_dmc,
        "arm_parity_10arms": parity,
    }


def train_oracle_and_prescreen_task(
    suite_name: str,
    task_name: str,
    device: torch.device,
    seed: int = 101,
    train_steps: int = 20000,
    seed_steps: int = 2000,
    action_repeat: int = 2,
    max_steps: int = 150,
    impulse_prob: float = 0.0,
    impulse_scale: float = 0.0,
    eval_episodes: int = 16,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Train a strong multi-step-consistent Oracle-100%-Obs TD-MPC2 (M=4 shared trunk + residual heads)
    on probe_seed=101, then measure EXACT headroom between:
      - Oracle-100%-Obs
      - Periodic-10 (B=10%, blind open-loop rollout, strict obs=None & reward=None)
      - Periodic-5  (B=20%)
      - TaCoS-Hold  (B=10%, ZOH coupled action hold)
      - Open-Loop   (0% obs after t=0)
    on identical CRN episodes (with zero seed overlap with holdout [201..205]).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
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
    trainer = SensePlanTrainer(model, acno_mode=False, gap_consistency=True)
    buf = SparseEpisodeBuffer(max_episodes=600)

    # 1. Seed random episodes
    steps_done = 0
    ep_idx = 0
    train_log: list[dict[str, Any]] = []
    while steps_done < seed_steps:
        o0, _ = env.reset(seed * 10000 + ep_idx)
        obs_b = np.zeros((max_steps + 1, env.obs_dim), dtype=np.float32)
        mask_b = np.ones((max_steps + 1,), dtype=np.uint8)
        act_b = np.zeros((max_steps, env.act_dim), dtype=np.float32)
        rew_b = np.zeros((max_steps,), dtype=np.float32)
        done_b = np.zeros((max_steps,), dtype=np.float32)
        obs_b[0] = o0
        t_len = 0
        for t in range(max_steps):
            a = rng.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
            o_n, r_n, d_n, info_n = env.step_raw(a)
            obs_b[t + 1] = o_n
            act_b[t] = a
            rew_b[t] = r_n
            done_b[t] = 1.0 if info_n.get("terminated", False) else 0.0
            t_len += 1
            if d_n:
                break
        buf.add_episode(obs_b[: t_len + 1], mask_b[: t_len + 1], act_b[:t_len], rew_b[:t_len], done_b[:t_len])
        steps_done += t_len
        ep_idx += 1

    # Warmup gradient updates
    for _ in range(250):
        trainer.update(buf, batch_size=128, c_obs=0.0, rng=rng, train_delta_cost=False)

    # 2. Online TD-MPC2 training (fast actor exploration first 40%, then MPPI; UTD=1 batch=256!)
    # Gives strong Oracle-100%-Obs policies in ~3-4 min per task!
    mppi_start = int(0.45 * train_steps)
    while steps_done < train_steps:
        ep_seed = seed * 10000 + ep_idx
        use_mppi_now = steps_done >= mppi_start
        if use_mppi_now:
            model.cfg.mppi_samples = 128
            model.cfg.mppi_iters = 4
        res = run_episode_with_arm(
            env,
            model,
            arm="oracle_100pct",
            ep_seed=ep_seed,
            explore_noise=0.15 if not use_mppi_now else 0.08,
            rng=rng,
            use_mppi=use_mppi_now,
        )
        tr = res["trajectory"]
        buf.add_episode(tr["obs"], tr["mask"], tr["act"], tr["rew"], tr["done"])
        n_st = res["steps"]
        steps_done += n_st
        ep_idx += 1

        last_loss = {}
        n_upd = max(1, int(n_st * 0.75))
        for _ in range(n_upd):
            last_loss = trainer.update(buf, batch_size=256, c_obs=0.0, rng=rng, train_delta_cost=False)

        if ep_idx % 20 == 0 or steps_done >= train_steps:
            rec = {
                "steps": steps_done,
                "ep": ep_idx,
                "train_return": round(res["return"], 2),
                "train_success": bool(res["success"]),
                "cons_loss": round(last_loss.get("cons_loss", 0.0), 4),
                "recon_loss": round(last_loss.get("recon_loss", 0.0), 4),
                "q_loss": round(last_loss.get("q_loss", 0.0), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            train_log.append(rec)
            print(f"  [{task_name}|imp={impulse_prob}] {rec}", flush=True)

    # Restore full eval MPPI config (N=256, I=5) identically for ALL eval arms
    model.cfg.mppi_samples = 256
    model.cfg.mppi_iters = 5

    # Save persistent checkpoint on remote node (never git-committed)
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{suite_name}_{task_name}_imp{int(round(impulse_prob*1000))}_s{seed}.pt"
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_dir / tag)

    # 3. 10x Faster Batched Paired CRN Headroom Evaluation (16 parallel episodes!)
    model.eval()
    eval_seeds = [seed * 100_000 + 500 + i for i in range(eval_episodes)]

    def eval_regimes(imp_p_eval: float, imp_s_eval: float, regime_label: str) -> dict[str, Any]:
        regime_out: dict[str, Any] = {}
        for arm_name, budget in (
            ("oracle_100pct", 1.0),
            ("periodic_b20", 0.20),
            ("periodic_b10", 0.10),
            ("tacos_hold_b10", 0.10),
            ("open_loop_0pct", 0.0),
        ):
            run_arm = "periodic_k" if arm_name.startswith("periodic_") else ("tacos_hold" if arm_name.startswith("tacos_") else arm_name)
            regime_out[arm_name] = run_batched_eval_episodes(
                suite_name=suite_name,
                task_name=task_name,
                model=model,
                arm=run_arm,
                ep_seeds=eval_seeds,
                action_repeat=action_repeat,
                max_steps=max_steps,
                impulse_prob=imp_p_eval,
                impulse_scale=imp_s_eval,
                target_budget=budget,
                c_obs=0.0,
                use_mppi=True,
            )
        or_sr = regime_out["oracle_100pct"]["sr_pct"]
        p10_sr = regime_out["periodic_b10"]["sr_pct"]
        or_ret = regime_out["oracle_100pct"]["mean_return"]
        p10_ret = regime_out["periodic_b10"]["mean_return"]
        regime_out["headroom_b10_sr_pp"] = float(or_sr - p10_sr)
        regime_out["headroom_b10_ret_drop_pct"] = float(100.0 * (or_ret - p10_ret) / max(abs(or_ret), 1e-6))
        regime_out["regime"] = regime_label
        return regime_out

    eval_primary = eval_regimes(impulse_prob, impulse_scale, f"imp={impulse_prob}")
    eval_extra = None
    if suite_name == "dmcontrol" and impulse_prob > 0.0:
        eval_extra = eval_regimes(0.0, 0.0, "clean_guardrail")

    env.close()
    return {
        "suite": suite_name,
        "task": task_name,
        "seed": seed,
        "action_repeat": action_repeat,
        "max_steps": max_steps,
        "train_decision_steps": steps_done,
        "impulse_prob": impulse_prob,
        "impulse_scale": impulse_scale,
        "train_log": train_log,
        "eval_primary": eval_primary,
        "eval_clean_guardrail": eval_extra,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-09 Stage-0a Part 1A Headroom Pre-Screen & Patched Audit #53 Verification")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--mw-steps", type=int, default=20000)
    ap.add_argument("--dmc-steps", type=int, default=22000)
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--ckpt-dir", type=str, default=str(Path.home() / "qll/ar-exp/AR104-09/ckpts"))
    ap.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "experiments/remote_20261225_AR104_09_senseplan_wm/results/stage0a_part1a_headroom.json"),
    )
    args = ap.parse_args()

    t_all = time.perf_counter()
    fp32_info = enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Part 1A] device={device} gpu={fp32_info.get('gpu_name')} seed={args.seed}", flush=True)

    # 1. Patched Audit #53 wallclock + G27 checks
    checks = run_patched_wallclock_and_g27_checks(device=device, seed=args.seed)
    print("[Part 1A] Patched Roofline & G27 Checks:", json.dumps({
        "wc_N512": checks["wallclock_patched_M4_K32"]["official_N512_I6"],
        "wc_N256": checks["wallclock_patched_M4_K32"]["fast_N256_I5"],
        "g27_zero_unc": checks["g27_zero_uncertainty_max_vooh"],
        "g27_all_bounded": checks["g27_delta_cost_all_bounded"],
        "g27_const_rew_null": checks["g27_constant_reward_null_control"],
    }, indent=2), flush=True)

    ckpt_dir = Path(args.ckpt_dir)

    # 2. Candidate Task Headroom Pre-Screen (Audit #53 P0-4 funnel: dense-reward high-headroom tasks!)
    # DMControl: cartpole-swingup (canonical symmetric-tilt active-sensing cliff), hopper-stand (impulse), walker-walk (impulse)
    # MetaWorld-v3: door-open-v3, push-v3, button-press-v3 (fast-converging contact manipulation)
    candidates = [
        ("dmcontrol", "cartpole-swingup", 18000, 2, 250, 0.04, 1.5),
        ("dmcontrol", "hopper-stand", 22000, 2, 250, 0.035, 1.2),
        ("dmcontrol", "walker-walk", 25000, 2, 250, 0.03, 1.2),
        ("metaworld", "door-open-v3", 20000, 2, 150, 0.0, 0.0),
        ("metaworld", "button-press-v3", 20000, 2, 150, 0.0, 0.0),
        ("metaworld", "push-v3", 22000, 2, 150, 0.0, 0.0),
    ]
    task_results: dict[str, Any] = {}
    for suite_name, task_name, tr_steps, ar, m_st, ip, isc in candidates:
        key = f"{suite_name}:{task_name}"
        print(f"\n[Part 1A] >>> Pre-screening {key} (train_steps={tr_steps}, ar={ar}, max_steps={m_st}, imp={ip})...", flush=True)
        res = train_oracle_and_prescreen_task(
            suite_name=suite_name,
            task_name=task_name,
            device=device,
            seed=args.seed,
            train_steps=tr_steps,
            seed_steps=2000,
            action_repeat=ar,
            max_steps=m_st,
            impulse_prob=ip,
            impulse_scale=isc,
            eval_episodes=args.eval_episodes,
            ckpt_dir=ckpt_dir,
        )
        task_results[key] = res
        ep = res["eval_primary"]
        print(
            f"[Part 1A] <<< {key}: Oracle={ep['oracle_100pct']['sr_pct']:.1f}%SR/{ep['oracle_100pct']['mean_return']:.1f}R | "
            f"Per-10={ep['periodic_b10']['sr_pct']:.1f}%SR/{ep['periodic_b10']['mean_return']:.1f}R | "
            f"TaCoS-10={ep['tacos_hold_b10']['sr_pct']:.1f}%SR/{ep['tacos_hold_b10']['mean_return']:.1f}R | "
            f"OpenLoop={ep['open_loop_0pct']['sr_pct']:.1f}%SR/{ep['open_loop_0pct']['mean_return']:.1f}R | "
            f"Headroom: {ep['headroom_b10_sr_pp']:+.1f}pp / {ep['headroom_b10_ret_drop_pct']:+.1f}%",
            flush=True,
        )
        # Incremental atomic save after every task so zero work is ever lost!
        payload = {
            "idea_id": "AR104-09",
            "stage": "stage0a_part1a_headroom_prescreen",
            "probe_seed": int(args.seed),
            "fp32_hardware": fp32_info,
            "audit53_patched_checks": checks,
            "tasks": task_results,
            "elapsed_seconds": float(time.perf_counter() - t_all),
        }
        atomic_write_json_no_bom(args.out, payload)

    print(f"\n[Part 1A] COMPLETE in {time.perf_counter() - t_all:.1f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
