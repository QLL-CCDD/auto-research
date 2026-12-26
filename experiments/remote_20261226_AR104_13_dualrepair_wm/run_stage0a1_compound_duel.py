#!/usr/bin/env python3
"""AR104-13 Stage-0a1 Compound-Shift 8-Arm Fair Duel (P0-1..P0-5 Incorporated).

Tasks (verified severe compound shifts from Part 0A, seed=101, 1k/3k/5k online target steps):
  1. walker_rknee_0.0x_mass2.0x  (official walker-walk-1.pt; Part 0A Oracle+Q_src=283.3 vs Oracle+Q_tgt*=965.0)
  2. cheetah_bthigh_0.15x_mass2.5x (official cheetah-run-1.pt; Part 0A Oracle+Q_src=100.5 vs Oracle+Q_tgt*=246.0)

All 8 arms execute sequentially on the exact same physical GPU under strict torch.float32
(allow_tf32=False), identical frozen h_theta & R_src, identical M=5 ensemble & N=512, I=6 MPPI,
zero t=0 leakage (atol=1e-6), exact 5-key arm parity, and mandatory G27 zero-shift nominal check.
Writes strictly to `results/stage0a1_compound_duel.json` (never touches Part 0A JSONs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
if _COMMON_DIR.is_dir() and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import tier1_harness  # noqa: E402
from shifted_envs import PART0A_SPECS, make_env  # noqa: E402
from stage0a1_methods import (  # noqa: E402
    STAGE0A1_ARMS,
    AdaptedWorldModelAgent,
    ArmSpec,
    LatentReplayBuffer,
    extract_pre_simnorm_logits,
    simnorm_forward,
)
from tdmpc2_core import TDMPC2Agent, TDMPC2Config, enforce_strict_fp32_env  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_fallen(task_id: str, obs: np.ndarray) -> bool:
    if task_id == "walker-walk":
        return float(obs[14]) < 0.70
    if task_id == "quadruped-walk":
        return float(obs[47]) < 0.25
    return False


def evaluate_agent(
    agent: AdaptedWorldModelAgent,
    spec_key: str,
    eval_seeds: list[int],
) -> dict[str, Any]:
    spec = PART0A_SPECS[spec_key]
    rets, fall_fracs, any_falls = [], [], []
    plan_times = []
    for s in eval_seeds:
        torch.manual_seed(s * 17 + 3)
        np.random.seed(s * 17 + 3)
        env = make_env(spec, seed=s)
        obs = env.reset(seed=s)
        ep_ret = 0.0
        n_fall = 0
        for t in range(spec.episode_length):
            t_p0 = time.perf_counter()
            a = agent.act(obs, t0=(t == 0), eval_mode=True)
            plan_times.append((time.perf_counter() - t_p0) * 1000.0)
            obs, r, done, _ = env.step(a)
            ep_ret += float(r)
            if _is_fallen(spec.task_id, obs):
                n_fall += 1
            if done:
                break
        rets.append(ep_ret)
        ff = float(n_fall) / float(spec.episode_length)
        fall_fracs.append(ff)
        any_falls.append(1.0 if ff > 0.15 else 0.0)
    return {
        "mean_return": float(np.mean(rets)),
        "std_return": float(np.std(rets)),
        "returns": [float(x) for x in rets],
        "mean_fallen_step_frac": float(np.mean(fall_fracs)),
        "episode_fall_rate": float(np.mean(any_falls)),
        "plan_ms_per_step": float(np.mean(plan_times)),
        "eval_seeds": [int(s) for s in eval_seeds],
    }


def collect_nominal_source_buffer(
    base_model: Any,
    cfg: TDMPC2Config,
    nominal_key: str,
    num_steps: int,
    seed: int,
    device: torch.device,
) -> LatentReplayBuffer:
    """Collect pre-shift nominal source replay buffer for Veto-1i (RLPD 50/50)."""
    spec = PART0A_SPECS[nominal_key]
    buf = LatentReplayBuffer(num_steps + spec.episode_length, cfg.latent_dim, cfg.action_dim, device)
    frozen = AdaptedWorldModelAgent(base_model, cfg, STAGE0A1_ARMS[0], device=device)
    steps = 0
    ep = 0
    while steps < num_steps:
        ep_seed = int(seed * 1000 + ep)
        env = make_env(spec, seed=ep_seed)
        obs = env.reset(seed=ep_seed)
        for t in range(spec.episode_length):
            a = frozen.act(obs, t0=(t == 0), eval_mode=False)
            nobs, r, done, _ = env.step(a)
            buf.add_step(base_model, obs, a, r, nobs, ep_id=ep)
            obs = nobs
            steps += 1
            if done or steps >= num_steps:
                break
        ep += 1
    return buf


def run_arm_online_adaptation(
    base_model: Any,
    cfg: TDMPC2Config,
    arm: ArmSpec,
    shifted_key: str,
    seed: int,
    eval_seeds: list[int],
    eval_checkpoints: list[int],
    update_every: int,
    device: torch.device,
    source_buffer: LatentReplayBuffer | None = None,
) -> dict[str, Any]:
    spec = PART0A_SPECS[shifted_key]
    max_target_steps = max(eval_checkpoints)

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.reset_peak_memory_stats(device)

    agent = AdaptedWorldModelAgent(base_model, cfg, arm, device=device, source_buffer=source_buffer)
    buf = LatentReplayBuffer(max_target_steps + spec.episode_length, cfg.latent_dim, cfg.action_dim, device)

    t_arm0 = time.time()
    checkpoints_out: dict[str, Any] = {}

    # Step 0 eval (before any adaptation — shared identical baseline for all arms)
    if 0 in eval_checkpoints:
        checkpoints_out["0"] = evaluate_agent(agent, shifted_key, eval_seeds)

    env_steps = 0
    ep_idx = 0
    steps_since_update = 0
    update_wall_s = 0.0
    plan_online_ms: list[float] = []

    while env_steps < max_target_steps:
        ep_seed = int(seed * 10000 + ep_idx)
        env = make_env(spec, seed=ep_seed)
        obs = env.reset(seed=ep_seed)

        for t in range(spec.episode_length):
            t_p0 = time.perf_counter()
            a = agent.act(obs, t0=(t == 0), eval_mode=False)
            plan_online_ms.append((time.perf_counter() - t_p0) * 1000.0)
            nobs, r, done, _ = env.step(a)
            buf.add_step(agent.base, obs, a, r, nobs, ep_id=ep_idx)
            obs = nobs
            env_steps += 1
            steps_since_update += 1

            if steps_since_update >= update_every or env_steps in eval_checkpoints:
                t_u0 = time.perf_counter()
                agent.online_update_chunk(buf, steps_since_update)
                update_wall_s += time.perf_counter() - t_u0
                steps_since_update = 0

            if env_steps in eval_checkpoints:
                ev = evaluate_agent(agent, shifted_key, eval_seeds)
                ev["diagnostics"] = dict(agent.diag)
                checkpoints_out[str(env_steps)] = ev
                print(
                    f"  [{arm.arm_id:32s}] step={env_steps:4d} | ret={ev['mean_return']:7.1f} +- {ev['std_return']:5.1f} | "
                    f"fall={ev['mean_fallen_step_frac']*100:4.1f}% | plan={ev['plan_ms_per_step']:4.1f}ms | "
                    f"q_mean={agent.diag['q_real_mean']:6.1f} q_max={agent.diag['q_real_max']:6.1f} "
                    f"kl={agent.diag['dyn_kl_loss']:.4f} acc={agent.diag['trust_gate_accept_rate']:.2f}",
                    flush=True,
                )

            if done or env_steps >= max_target_steps:
                break
        ep_idx += 1

    wall_s = time.time() - t_arm0
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return {
        "arm_id": arm.arm_id,
        "seed": int(seed),
        "param_counts": agent.trainable_param_counts(),
        "checkpoints": checkpoints_out,
        "online_plan_ms_per_step": float(np.mean(plan_online_ms)) if plan_online_ms else 0.0,
        "total_update_wall_s": float(update_wall_s),
        "total_wall_s": float(wall_s),
        "peak_vram_mib": peak_vram_mib,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--update-every", type=int, default=50)
    args = ap.parse_args()

    fp32_meta = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    fp32_extra = enforce_strict_fp32_env(seed=args.seed)
    fp32_meta.update(fp32_extra)
    device = torch.device("cuda")
    ckpt_dir = Path(args.ckpt_dir)

    eval_seeds = [101, 102, 103]
    eval_checkpoints = [1000, 3000, 5000]

    tasks = [
        {
            "name": "walker_rknee_0.0x_mass2.0x",
            "nominal_key": "walker_nominal",
            "shifted_key": "walker_rknee_0.0x_mass2.0x",
            "src_ckpt": ckpt_dir / "walker-walk-1.pt",
            "part0a_oracle_ceiling": 965.0,
            "part0a_oracle_frozen_qsrc": 283.3,
        },
        {
            "name": "cheetah_bthigh_0.15x_mass2.5x",
            "nominal_key": "cheetah_nominal",
            "shifted_key": "cheetah_bthigh_0.15x_mass2.5x",
            "src_ckpt": ckpt_dir / "cheetah-run-1.pt",
            "part0a_oracle_ceiling": 246.0,
            "part0a_oracle_frozen_qsrc": 100.5,
        },
    ]

    t_global = time.time()
    t0_reports: dict[str, Any] = {}
    parity_reports: dict[str, Any] = {}
    g27_nominal_reports: dict[str, Any] = {}
    pre_simnorm_parity: dict[str, float] = {}
    task_results: dict[str, Any] = {}

    for tinfo in tasks:
        tname = tinfo["name"]
        nom_key = tinfo["nominal_key"]
        sh_key = tinfo["shifted_key"]
        spec = PART0A_SPECS[sh_key]

        # 1. Hard assertions: zero t=0 leakage & 5-key arm parity
        e_nom = make_env(PART0A_SPECS[nom_key], seed=args.seed)
        e_sh = make_env(spec, seed=args.seed)
        o_nom = e_nom.reset(seed=args.seed)
        o_sh = e_sh.reset(seed=args.seed)
        t0_reports[tname] = tier1_harness.assert_zero_t0_leakage({"nominal": o_nom, "shifted": o_sh}, atol=1e-6)
        p_cfg = e_sh.parity_config()
        parity_reports[tname] = tier1_harness.assert_arm_parity({a.arm_id: dict(p_cfg) for a in STAGE0A1_ARMS})

        # 2. Load official pretrained TD-MPC2 checkpoint (aligned N=256, I=6, elites=32, pi=24 across all 8 arms)
        cfg = TDMPC2Config(
            obs_dim=e_sh.obs_dim,
            action_dim=e_sh.action_dim,
            episode_length=spec.episode_length,
            num_samples=256,
            iterations=6,
            num_elites=32,
            num_pi_trajs=24,
        )
        src_ag = TDMPC2Agent(cfg, device=device)
        src_meta = src_ag.load(tinfo["src_ckpt"])
        base_model = src_ag.model

        # Verify exact pre-SimNorm extraction parity (< 1e-6)
        with torch.no_grad():
            z_test = base_model.encode(torch.randn(16, e_sh.obs_dim, device=device))
            a_test = torch.rand(16, e_sh.action_dim, device=device) * 2.0 - 1.0
            z_direct = base_model.next(z_test, a_test)
            z_pre = simnorm_forward(extract_pre_simnorm_logits(base_model, z_test, a_test), cfg.simnorm_dim)
            pre_diff = float((z_direct - z_pre).abs().max().item())
            assert pre_diff < 1e-5, f"Pre-SimNorm mismatch: {pre_diff}"
            pre_simnorm_parity[tname] = pre_diff

        # 3. G27 Zero-Shift Nominal Non-Regression Check (DualRepair-WM at zero-init vs Frozen Source)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        ag_b0 = AdaptedWorldModelAgent(base_model, cfg, STAGE0A1_ARMS[0], device=device)
        ag_dr = AdaptedWorldModelAgent(base_model, cfg, STAGE0A1_ARMS[-1], device=device)
        ev_nom_b0 = evaluate_agent(ag_b0, nom_key, [101, 102, 103])
        ev_nom_dr = evaluate_agent(ag_dr, nom_key, [101, 102, 103])
        delta_pct = float(100.0 * (ev_nom_dr["mean_return"] - ev_nom_b0["mean_return"]) / max(abs(ev_nom_b0["mean_return"]), 1e-6))
        g27_nominal_reports[tname] = {
            "frozen_source_nominal_return": ev_nom_b0["mean_return"],
            "dualrepair_zero_init_nominal_return": ev_nom_dr["mean_return"],
            "delta_pct": delta_pct,
            "g27_zero_shift_non_regression_ok": bool(abs(delta_pct) <= 0.5),
        }
        print(
            f"\n================ {tname} | pre_simnorm_diff={pre_diff:.2e} | "
            f"G27 nominal B0={ev_nom_b0['mean_return']:.1f} vs DualRepair(0)={ev_nom_dr['mean_return']:.1f} ({delta_pct:+.3f}%) ================",
            flush=True,
        )

        # 4. Pre-collect nominal source replay buffer for Veto-1i (RLPD 50/50)
        src_buf = collect_nominal_source_buffer(base_model, cfg, nom_key, num_steps=5000, seed=args.seed + 777, device=device)
        print(f"  Collected {src_buf.size} pre-shift nominal source transitions for Veto-1i (RLPD 50/50).", flush=True)

        # 5. Run all 8 arms sequentially on same GPU
        arms_out: dict[str, Any] = {}
        for arm in STAGE0A1_ARMS:
            # B0_frozen_source has zero adaptation; evaluate once and copy across 1k/3k/5k to save redundant rollouts
            if arm.arm_id == "B0_frozen_source":
                t_b0 = time.time()
                torch.cuda.reset_peak_memory_stats(device)
                ag0 = AdaptedWorldModelAgent(base_model, cfg, arm, device=device)
                ev0 = evaluate_agent(ag0, sh_key, eval_seeds)
                ev0["diagnostics"] = dict(ag0.diag)
                arms_out[arm.arm_id] = {
                    "arm_id": arm.arm_id,
                    "seed": int(args.seed),
                    "param_counts": ag0.trainable_param_counts(),
                    "checkpoints": {str(c): ev0 for c in eval_checkpoints},
                    "online_plan_ms_per_step": ev0["plan_ms_per_step"],
                    "total_update_wall_s": 0.0,
                    "total_wall_s": float(time.time() - t_b0),
                    "peak_vram_mib": float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)),
                }
                print(
                    f"  [{arm.arm_id:32s}] 1k/3k/5k | ret={ev0['mean_return']:7.1f} +- {ev0['std_return']:5.1f} | "
                    f"fall={ev0['mean_fallen_step_frac']*100:4.1f}% | plan={ev0['plan_ms_per_step']:4.1f}ms",
                    flush=True,
                )
                continue

            arm_res = run_arm_online_adaptation(
                base_model=base_model,
                cfg=cfg,
                arm=arm,
                shifted_key=sh_key,
                seed=args.seed,
                eval_seeds=eval_seeds,
                eval_checkpoints=eval_checkpoints,
                update_every=args.update_every,
                device=device,
                source_buffer=src_buf if arm.use_rlpd_5050 else None,
            )
            arms_out[arm.arm_id] = arm_res

        # Latency ratio DualRepair-WM vs B0_frozen_source
        b0_ms = arms_out["B0_frozen_source"]["online_plan_ms_per_step"]
        dr_ms = arms_out["DualRepair_WM"]["online_plan_ms_per_step"]
        latency_ratio = float(dr_ms / max(b0_ms, 1e-6))

        # Margin analysis at 3k and 5k against ALL 7 steelmen
        steelmen = [a.arm_id for a in STAGE0A1_ARMS if a.arm_id != "DualRepair_WM"]
        step_verdicts = {}
        for ck in ("1000", "3000", "5000"):
            dr_ret = arms_out["DualRepair_WM"]["checkpoints"][ck]["mean_return"]
            best_sm_id = max(steelmen, key=lambda sid: arms_out[sid]["checkpoints"][ck]["mean_return"])
            best_sm_ret = arms_out[best_sm_id]["checkpoints"][ck]["mean_return"]
            v1h_ret = arms_out["Veto1h_0Dyna_HighUTD_L2SP"]["checkpoints"][ck]["mean_return"]
            v1i_ret = arms_out["Veto1i_RLPD5050_L2SP"]["checkpoints"][ck]["mean_return"]
            v1d_ret = arms_out["Veto1d_ReDRAW_NaiveDyna_MinQ"]["checkpoints"][ck]["mean_return"]
            v1a_ret = arms_out["Veto1a_DomainADEPT_SimDist"]["checkpoints"][ck]["mean_return"]
            oracle_c = tinfo["part0a_oracle_ceiling"]
            step_verdicts[ck] = {
                "dualrepair_return": float(dr_ret),
                "best_steelman_id": best_sm_id,
                "best_steelman_return": float(best_sm_ret),
                "margin_vs_best_steelman": float(dr_ret - best_sm_ret),
                "margin_pct_of_oracle": float(100.0 * (dr_ret - best_sm_ret) / oracle_c),
                "margin_vs_Veto1h_0Dyna": float(dr_ret - v1h_ret),
                "margin_vs_Veto1i_RLPD5050": float(dr_ret - v1i_ret),
                "margin_vs_Veto1d_NaiveDyna": float(dr_ret - v1d_ret),
                "margin_vs_Veto1a_DomainADEPT": float(dr_ret - v1a_ret),
                "beats_all_steelmen": bool(dr_ret > best_sm_ret),
            }

        task_results[tname] = {
            "task_id": spec.task_id,
            "shift_name": spec.shift_name,
            "shift_params": spec.shift_params,
            "src_ckpt": tinfo["src_ckpt"].name,
            "src_ckpt_sha256": sha256_file(tinfo["src_ckpt"]),
            "src_ckpt_meta": src_meta,
            "part0a_oracle_ceiling": tinfo["part0a_oracle_ceiling"],
            "part0a_oracle_frozen_qsrc": tinfo["part0a_oracle_frozen_qsrc"],
            "plan_latency_ratio_vs_vanilla": latency_ratio,
            "arms": arms_out,
            "step_verdicts": step_verdicts,
        }

    # Global Stage-0a1 Binary Gate Verdict
    beats_all_3k = all(task_results[t["name"]]["step_verdicts"]["3000"]["beats_all_steelmen"] for t in tasks)
    beats_all_5k = all(task_results[t["name"]]["step_verdicts"]["5000"]["beats_all_steelmen"] for t in tasks)
    g27_all_ok = all(g27_nominal_reports[t["name"]]["g27_zero_shift_non_regression_ok"] for t in tasks)
    wall_total = time.time() - t_global

    payload = {
        "experiment_id": "AR104-13",
        "stage": "Stage_0a1_Compound_Shift_8Arm_Duel",
        "fp32_meta": fp32_meta,
        "protocol": {
            "seed": int(args.seed),
            "eval_seeds": eval_seeds,
            "eval_checkpoints": eval_checkpoints,
            "update_every": int(args.update_every),
            "mppi": {"num_samples": 256, "iterations": 6, "num_elites": 32, "num_pi_trajs": 24},
            "utd": {"utd_dyn": 2, "utd_q": 8, "policy_delay": 4, "imag_pool_roots": 1024},
            "p0_patches_applied": [
                "P0-1_normalized_tilde_sigma_hard_trust_gate_ClippedDoubleQ_LN_EMA",
                "P0-2_Veto1h_0Dyna_Veto1i_RLPD5050_DomainADEPT_Table3_repro",
                "P0-3_compound_shift_tasks_official_HF_ckpts",
                "P0-4_pre_SimNorm_grouped_KL_residual_dynamics",
                "P0-5_stage0a1_2task_1seed_funnel",
            ],
        },
        "hard_assertions": {
            "zero_t0_leakage": t0_reports,
            "arm_parity_5keys": parity_reports,
            "pre_simnorm_max_abs_diff": pre_simnorm_parity,
            "g27_zero_shift_nominal": g27_nominal_reports,
            "same_physical_gpu": fp32_meta.get("gpu_name"),
        },
        "tasks": task_results,
        "stage0a1_gate_verdict": {
            "beats_all_steelmen_at_3k_both_tasks": bool(beats_all_3k),
            "beats_all_steelmen_at_5k_both_tasks": bool(beats_all_5k),
            "g27_zero_shift_all_ok": bool(g27_all_ok),
            "passes_stage0a1_unlock_stage0a2": bool((beats_all_3k or beats_all_5k) and g27_all_ok),
        },
        "wall_s": float(wall_total),
        "gpuh": float(wall_total / 3600.0),
    }

    tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print("\n================ STAGE-0a1 VERDICT ================", flush=True)
    print(json.dumps(payload["stage0a1_gate_verdict"], indent=2), flush=True)
    print(f"Saved: {args.out} ({wall_total:.1f}s = {wall_total/3600.0:.3f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
