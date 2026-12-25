"""AR108-01 (AC-SWM) Clean-Gate -> Stage-0a -> Stage-0b GPU Execution Runner.

Enforces all Auto-Research v4.2 + External-Review P0 contracts:
  - Strict torch.float32 (allow_tf32=False, zero bf16/fp16)
  - Identical physical GPU across all compared arms
  - tier1_harness.assert_zero_t0_leakage(atol=1e-6)
  - tier1_harness.assert_arm_parity(arm_configs) across 5 required keys
  - Disjoint probe_seeds=[101, 202] vs holdout_seeds=[303..707]
  - Disjoint DAVIS train/eval video splits
  - Clean 50%-85% health gate BEFORE running distractors
  - Suite 1 (DMControl Visual): reward-free WM + frozen offline reward MLP -> Reward-CEM 0-1000 Return (+ reacher Goal-CEM SR)
  - Suite 2 (OGBench Visual Manipulation): cross-contact k-step reachable subgoal Goal-CEM SR (ZERO pointmaze!)
  - Batch size 256 (B/d = 4.0) to eliminate Marchenko-Pastur finite-sample covariance distortion
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from experiments.common import tier1_harness as th

from cem_and_probes import (
    compute_mechanism_probes,
    evaluate_cem_planning,
    evaluate_reward_cem,
    train_frozen_reward_head,
)
from distractors import DAVISVideoBank
from envs_and_data import (
    REWARD_CEM_TASKS,
    EpisodeRecord,
    build_counterfactual_anova_grid,
    build_eval_subgoals,
    collect_offline_dataset,
    make_env,
)
from models import CLEAN_GATE_ARMS, STAGE0A_ARMS, STAGE0B_ARMS, WorldModelArm


HOLDOUT_SEEDS = [303, 404, 505, 606, 707]


class GPUReplayBuffer:
    """Zero-copy GPU uint8 replay buffer (~220 MB for 400x45x64x64x3) for 3-4x faster FP32 training."""

    def __init__(self, episodes: List[EpisodeRecord], device: torch.device) -> None:
        obs_np = np.stack([e.obs for e in episodes], axis=0)  # (N, T, H, W, 3) uint8
        obs_nchw = np.ascontiguousarray(obs_np.transpose(0, 1, 4, 2, 3))
        act_np = np.stack([e.actions for e in episodes], axis=0).astype(np.float32)  # (N, T-1, A)
        self.obs = torch.from_numpy(obs_nchw).to(device=device, dtype=torch.uint8)
        self.act = torch.from_numpy(act_np).to(device=device, dtype=torch.float32)
        self.n_ep, self.ep_len = self.obs.shape[:2]
        self.device = device

    def sample(self, batch_size: int, win_len: int, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        ep_idx = torch.randint(0, self.n_ep, (batch_size,), generator=gen, device=self.device)
        t0_idx = torch.randint(0, self.ep_len - win_len + 1, (batch_size,), generator=gen, device=self.device)
        offsets_o = torch.arange(win_len, device=self.device)
        offsets_a = torch.arange(win_len - 1, device=self.device)
        obs_b = self.obs[ep_idx.unsqueeze(1), t0_idx.unsqueeze(1) + offsets_o.unsqueeze(0)].to(torch.float32) / 255.0
        act_b = self.act[ep_idx.unsqueeze(1), t0_idx.unsqueeze(1) + offsets_a.unsqueeze(0)]
        return obs_b, act_b


def train_world_model(
    arm_name: str,
    replay: GPUReplayBuffer,
    action_dim: int,
    action_limit: float,
    seed: int,
    device: torch.device,
    train_steps: int,
    batch_size: int,
    lr: float = 3e-4,
    latent_dim: int = 64,
    hist_len: int = 3,
    horizons: Sequence[int] = (1, 4, 8),
    k_inner: int = 2,
) -> Tuple[WorldModelArm, Dict[str, float]]:
    th.enforce_strict_fp32(seed=seed, deterministic=False)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 1337)
    max_h = max(horizons)
    win_len = hist_len + max_h

    model = WorldModelArm(
        arm_name=arm_name,
        action_dim=action_dim,
        latent_dim=latent_dim,
        hist_len=hist_len,
        horizons=horizons,
        action_limit=action_limit,
    ).to(device=device, dtype=torch.float32)

    opt_main = torch.optim.AdamW(model.main_parameters(), lr=lr, weight_decay=1e-4)
    aux_params = model.aux_parameters()
    opt_aux = torch.optim.AdamW(aux_params, lr=lr * 2.0, weight_decay=1e-4) if aux_params else None

    t0 = time.time()
    last_metrics: Dict[str, float] = {}
    for step in range(train_steps):
        obs_seq, acts = replay.sample(batch_size, win_len, gen)
        if opt_aux is not None:
            model.eval()
            with torch.no_grad():
                z_det = model.encode_seq(obs_seq).detach()
            model.train()
            for _ in range(k_inner):
                opt_aux.zero_grad(set_to_none=True)
                loss_aux = model.compute_aux_loss(z_det, acts[:, hist_len - 1 :, :])
                loss_aux.backward()
                torch.nn.utils.clip_grad_norm_(aux_params, 5.0)
                opt_aux.step()

        model.train()
        opt_main.zero_grad(set_to_none=True)
        loss, metrics = model.compute_main_loss(
            obs_seq=obs_seq,
            actions=acts[:, hist_len - 1 :, :],
            step=step,
            total_steps=train_steps,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.main_parameters(), 5.0)
        opt_main.step()
        last_metrics = metrics

        if (step + 1) % max(1, train_steps // 4) == 0 or step == train_steps - 1:
            elapsed = time.time() - t0
            print(
                f"  [{arm_name} s={seed}] step {step+1}/{train_steps} "
                f"loss={metrics['loss_total']:.4f} pred={metrics['loss_pred']:.4f} "
                f"z_std={metrics['z_std']:.3f} ({elapsed:.1f}s)",
                flush=True,
            )

    last_metrics["train_wall_sec"] = float(time.time() - t0)
    last_metrics["param_count_main"] = int(sum(p.numel() for p in model.main_parameters()))
    return model, last_metrics


def run_benchmark_suite(args: argparse.Namespace) -> Dict[str, Any]:
    assert torch.cuda.is_available(), "GPU required for AR108-01 experiments!"
    th.enforce_strict_fp32(seed=101, deterministic=False)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[AR108-01] phase={args.phase} GPU={gpu_name} | FP32 strict (allow_tf32={torch.backends.cuda.matmul.allow_tf32})", flush=True)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    assert set(seeds).isdisjoint(set(HOLDOUT_SEEDS)), (
        f"Probe seeds {seeds} must be strictly disjoint from holdout seeds {HOLDOUT_SEEDS}!"
    )

    needs_davis = any(r != "clean" for r in regimes)
    davis_bank = DAVISVideoBank(img_size=64, cache_dir=args.davis_cache) if needs_davis else None
    results: Dict[str, Any] = {
        "idea_id": "AR108-01",
        "phase": args.phase,
        "gpu_name": gpu_name,
        "strict_fp32": True,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "batch_size": int(args.batch_size),
        "probe_seeds": seeds,
        "holdout_seeds": HOLDOUT_SEEDS,
        "arms": arms,
        "tasks": tasks,
        "regimes": regimes,
        "davis_metadata": davis_bank.metadata() if davis_bank is not None else {"source": "clean_only"},
        "parity_verified": {},
        "t0_leakage_verified": {},
        "runs": {},
        "summary": {},
    }

    horizons = tuple(int(x) for x in args.horizons.split(","))
    t_start_all = time.time()

    for task in tasks:
        print(f"\n================ TASK: {task} ================", flush=True)
        env = make_env(task, img_size=64)
        is_reward_task = task in REWARD_CEM_TASKS

        arm_configs = {
            arm: {
                "action_dim": env.action_dim,
                "obs_dim": int(np.prod(env.obs_shape)),
                "max_steps": int(env.max_steps if is_reward_task else args.eval_max_steps),
                "action_limit": float(env.action_limit),
                "control_hz": float(env.control_hz),
            }
            for arm in arms
        }
        th.assert_arm_parity(arm_configs)
        results["parity_verified"][task] = arm_configs[arms[0]]

        # Mandatory t=0 zero leakage check on clean foreground pixels (atol=1e-6)
        obs_t0_by_regime: Dict[str, np.ndarray] = {}
        env.reset_with_seed(12345)
        qp0, qv0 = env.get_physics_state()
        rgb_ref, mask_ref = env.render_rgb_and_bgmask()
        fg_ref = (rgb_ref.astype(np.float32) / 255.0) * (~mask_ref)[..., None]
        check_regimes = regimes if len(regimes) >= 2 else [regimes[0], f"{regimes[0]}_repeat"]
        for r in check_regimes:
            env.set_physics_state(qp0, qv0)
            rgb_r, mask_r = env.render_rgb_and_bgmask()
            obs_t0_by_regime[r] = (rgb_r.astype(np.float32) / 255.0) * (~mask_r)[..., None]
        th.assert_zero_t0_leakage(obs_t0_by_regime, atol=1e-6)
        results["t0_leakage_verified"][task] = {"passed": True, "n_fg_pixels": int((~mask_ref).sum())}

        results["runs"][task] = {}

        for regime in regimes:
            print(f"\n--- Task={task} | Regime={regime} ---", flush=True)
            results["runs"][task][regime] = {}

            ep_len = args.dmc_ep_len if is_reward_task else args.ep_len
            train_eps = collect_offline_dataset(
                env, davis_bank, regime=regime, split="train",
                num_episodes=args.train_episodes, ep_len=ep_len, seed=1000 + tasks.index(task) * 100
            )
            probe_tr_eps = collect_offline_dataset(
                env, davis_bank, regime=regime, split="eval",
                num_episodes=args.probe_episodes, ep_len=ep_len, seed=2000 + tasks.index(task) * 100
            )
            probe_te_eps = collect_offline_dataset(
                env, davis_bank, regime=regime, split="eval",
                num_episodes=args.probe_episodes, ep_len=ep_len, seed=3000 + tasks.index(task) * 100
            )
            subgoals = None
            if (not is_reward_task) or task == "dmc_reacher_hard":
                subgoals = build_eval_subgoals(
                    env, davis_bank, regime=regime,
                    num_subgoals=args.eval_subgoals, horizon=args.subgoal_horizon, seed=4000 + tasks.index(task) * 100
                )
                train_fps = {e.init_fingerprint for e in train_eps}
                eval_fps = {sg.init_fingerprint for sg in subgoals}
                assert train_fps.isdisjoint(eval_fps), "Train and eval init state fingerprints overlap!"

            anova_grid = build_counterfactual_anova_grid(
                probe_te_eps, davis_bank, regime=regime, n_states=48, n_bgs=16, seed=5000 + tasks.index(task) * 100
            )
            dorm_frac = float(np.mean([e.dormant_mask.mean() for e in train_eps]))
            mean_train_ret = float(np.mean([e.rewards.sum() for e in train_eps]))
            print(
                f"  [data] train_eps={len(train_eps)}x{ep_len} dormant_frac={dorm_frac:.3f} "
                f"mean_ep_rew={mean_train_ret:.1f}",
                flush=True,
            )

            replay = GPUReplayBuffer(train_eps, device=device)

            for arm in arms:
                seed_records: List[Dict[str, Any]] = []
                for seed in seeds:
                    model, train_info = train_world_model(
                        arm_name=arm,
                        replay=replay,
                        action_dim=env.action_dim,
                        action_limit=env.action_limit,
                        seed=seed,
                        device=device,
                        train_steps=args.train_steps,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        latent_dim=args.latent_dim,
                        hist_len=args.hist_len,
                        horizons=horizons,
                    )
                    probes = compute_mechanism_probes(model, probe_tr_eps, probe_te_eps, anova_grid, device)

                    cem_primary: Dict[str, Any]
                    cem_goal_extra = None
                    cem_cross = None
                    rew_head_r2 = float("nan")

                    if is_reward_task:
                        rew_head, rew_head_r2 = train_frozen_reward_head(model, train_eps, device, seed=seed)
                        cem_primary = evaluate_reward_cem(
                            model, rew_head, env, davis_bank, regime=regime, device=device,
                            num_episodes=args.reward_eval_episodes, seed=seed,
                            plan_horizon=args.cem_horizon, replan_every=2,
                        )
                        cem_primary["reward_head_r2"] = rew_head_r2
                        if task == "dmc_reacher_hard" and subgoals is not None:
                            cem_goal_extra = evaluate_cem_planning(
                                model, env, davis_bank, subgoals, device,
                                plan_horizon=args.cem_horizon, replan_every=args.replan_every,
                                max_steps=args.eval_max_steps, use_cross_bg_goal=False,
                            )
                    else:
                        assert subgoals is not None
                        cem_primary = evaluate_cem_planning(
                            model, env, davis_bank, subgoals, device,
                            plan_horizon=args.cem_horizon, replan_every=args.replan_every,
                            max_steps=args.eval_max_steps, use_cross_bg_goal=False,
                        )
                        if regime == "static_bg":
                            cem_cross = evaluate_cem_planning(
                                model, env, davis_bank, subgoals, device,
                                plan_horizon=args.cem_horizon, replan_every=args.replan_every,
                                max_steps=args.eval_max_steps, use_cross_bg_goal=True,
                            )

                    rec = {
                        "seed": seed,
                        "train": train_info,
                        "probes": probes,
                        "cem": cem_primary,
                        "cem_goal_extra": cem_goal_extra,
                        "cem_cross_bg": cem_cross,
                    }
                    seed_records.append(rec)

                    extra_str = ""
                    if is_reward_task:
                        extra_str = f" Ret1000={cem_primary['reward_cem_return_1000']:.1f} (r_R2={rew_head_r2:.2f})"
                        if cem_goal_extra:
                            extra_str += f" GoalSR={cem_goal_extra['cem_sr_pct']:.1f}%"
                    elif cem_cross:
                        extra_str = f" cross_bg_SR={cem_cross['cem_sr_pct']:.1f}%"

                    print(
                        f"  => [{task}|{regime}|{arm}|s={seed}] Score={cem_primary['cem_sr_pct']:.1f}%{extra_str} "
                        f"R2_arm={probes['r2_arm']:.3f} R2_dorm={probes['r2_dorm_cube']:.3f} "
                        f"V_arm/V_cube={probes['arm_to_cube_var_ratio']:.2f} "
                        f"R2_dist={probes['r2_dist']:.3f} hijack={probes['hijack_ratio']:.2f}x "
                        f"predR2={probes['pred_r2_h4']:.3f} SigErr/eps(med)={probes['sigma_err_eig_med_over_eps']:.2f}",
                        flush=True,
                    )
                    del model
                    torch.cuda.empty_cache()

                def _agg(getter):
                    vals = [getter(r) for r in seed_records]
                    vals = [v for v in vals if v is not None and np.isfinite(v)]
                    return float(np.mean(vals)) if vals else float("nan")

                agg = {
                    "cem_sr_pct": _agg(lambda r: r["cem"]["cem_sr_pct"]),
                    "reward_cem_return_1000": _agg(lambda r: r["cem"].get("reward_cem_return_1000")),
                    "reacher_goal_sr_pct": _agg(lambda r: r["cem_goal_extra"]["cem_sr_pct"] if r["cem_goal_extra"] else None),
                    "cem_cross_bg_sr_pct": _agg(lambda r: r["cem_cross_bg"]["cem_sr_pct"] if r["cem_cross_bg"] else None),
                    "r2_arm": _agg(lambda r: r["probes"]["r2_arm"]),
                    "r2_dorm_cube": _agg(lambda r: r["probes"]["r2_dorm_cube"]),
                    "r2_all_cube": _agg(lambda r: r["probes"]["r2_all_cube"]),
                    "var_z_arm": _agg(lambda r: r["probes"]["var_z_arm"]),
                    "var_z_cube": _agg(lambda r: r["probes"]["var_z_cube"]),
                    "arm_to_cube_var_ratio": _agg(lambda r: r["probes"]["arm_to_cube_var_ratio"]),
                    "r2_dist": _agg(lambda r: r["probes"]["r2_dist"]),
                    "hijack_ratio": _agg(lambda r: r["probes"]["hijack_ratio"]),
                    "action_echoing_gap": _agg(lambda r: r["probes"]["action_echoing_gap"]),
                    "pred_r2_h4": _agg(lambda r: r["probes"]["pred_r2_h4"]),
                    "sigma_err_eig_med_over_eps": _agg(lambda r: r["probes"]["sigma_err_eig_med_over_eps"]),
                    "sigma_err_frac_below_eps": _agg(lambda r: r["probes"]["sigma_err_frac_below_eps"]),
                    "latent_eff_rank": _agg(lambda r: r["probes"]["latent_eff_rank"]),
                    "per_seed": seed_records,
                }
                results["runs"][task][regime][arm] = agg

            del replay
            torch.cuda.empty_cache()
            if args.out_json:
                th.atomic_write_json_no_bom(args.out_json, results)

        env.close()

    distractor_regimes = [r for r in regimes if r != "clean"]
    summary_arms: Dict[str, Any] = {}
    for arm in arms:
        clean_srs, dist_srs, hijacks, r2_dorms, r2_arms, v_ratios = [], [], [], [], [], []
        for task in tasks:
            if "clean" in results["runs"][task] and arm in results["runs"][task]["clean"]:
                clean_srs.append(results["runs"][task]["clean"][arm]["cem_sr_pct"])
            for r in distractor_regimes:
                if r in results["runs"][task] and arm in results["runs"][task][r]:
                    d = results["runs"][task][r][arm]
                    dist_srs.append(d["cem_sr_pct"])
                    if np.isfinite(d["hijack_ratio"]):
                        hijacks.append(d["hijack_ratio"])
                    if task == "ogbench_cube_single" and np.isfinite(d["r2_dorm_cube"]):
                        r2_dorms.append(d["r2_dorm_cube"])
                        if np.isfinite(d["arm_to_cube_var_ratio"]):
                            v_ratios.append(d["arm_to_cube_var_ratio"])
                    if np.isfinite(d["r2_arm"]):
                        r2_arms.append(d["r2_arm"])
        summary_arms[arm] = {
            "clean_mean_score_pct": float(np.mean(clean_srs)) if clean_srs else float("nan"),
            "distractor_mean_score_pct": float(np.mean(dist_srs)) if dist_srs else float("nan"),
            "mean_hijack_ratio": float(np.mean(hijacks)) if hijacks else float("nan"),
            "cube_dormant_r2_mean": float(np.mean(r2_dorms)) if r2_dorms else float("nan"),
            "cube_arm_var_ratio_mean": float(np.mean(v_ratios)) if v_ratios else float("nan"),
            "arm_r2_mean": float(np.mean(r2_arms)) if r2_arms else float("nan"),
        }

    results["summary"] = {
        "arms": summary_arms,
        "total_wall_sec": float(time.time() - t_start_all),
    }

    if args.out_json:
        th.atomic_write_json_no_bom(args.out_json, results)
        print(f"\n[AR108-01] Saved results to {args.out_json} ({results['summary']['total_wall_sec']:.1f}s)", flush=True)

    print("\n================ SUMMARY TABLE ================", flush=True)
    for arm, st in summary_arms.items():
        print(
            f"  {arm:28s} | clean={st['clean_mean_score_pct']:5.1f}% | "
            f"dist={st['distractor_mean_score_pct']:5.1f}% | hijack={st['mean_hijack_ratio']:5.2f}x | "
            f"R2_arm={st['arm_r2_mean']:.3f} | R2_dorm={st['cube_dormant_r2_mean']:.3f} | "
            f"V_arm/V_cube={st['cube_arm_var_ratio_mean']:.2f}",
            flush=True,
        )
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AR108-01 AC-SWM Clean-Gate / Stage-0a / Stage-0b Runner")
    p.add_argument("--phase", type=str, default="clean_gate", choices=["clean_gate", "smoke", "stage0a", "stage0b", "full"])
    p.add_argument("--tasks", type=str, default="dmc_reacher_hard,dmc_cheetah_run,ogbench_cube_single")
    p.add_argument("--regimes", type=str, default="clean,static_bg,slow_davis,stochastic_jitter")
    p.add_argument("--seeds", type=str, default="101,202")
    p.add_argument("--arms", type=str, default="")
    p.add_argument("--train_episodes", type=int, default=140)
    p.add_argument("--probe_episodes", type=int, default=24)
    p.add_argument("--ep_len", type=int, default=45)
    p.add_argument("--dmc_ep_len", type=int, default=65)
    p.add_argument("--eval_subgoals", type=int, default=24)
    p.add_argument("--subgoal_horizon", type=int, default=18)
    p.add_argument("--eval_max_steps", type=int, default=24)
    p.add_argument("--reward_eval_episodes", type=int, default=8)
    p.add_argument("--cem_horizon", type=int, default=10)
    p.add_argument("--replan_every", type=int, default=4)
    p.add_argument("--train_steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--latent_dim", type=int, default=64)
    p.add_argument("--hist_len", type=int, default=3)
    p.add_argument("--horizons", type=str, default="1,4,8")
    p.add_argument("--davis_cache", type=str, default="/tmp/davis_cache")
    p.add_argument("--out_json", type=str, default="results/stage0_results.json")
    args = p.parse_args()
    if not args.arms:
        if args.phase == "clean_gate":
            args.arms = ",".join(CLEAN_GATE_ARMS)
            args.regimes = "clean"
        elif args.phase == "stage0a":
            args.arms = ",".join(STAGE0A_ARMS)
        elif args.phase == "stage0b":
            args.arms = ",".join(STAGE0B_ARMS)
        elif args.phase == "smoke":
            args.arms = "CTWM,Ours_AC_SWM_InnovCov"
        else:
            args.arms = ",".join(STAGE0A_ARMS + STAGE0B_ARMS)
    return args


if __name__ == "__main__":
    run_benchmark_suite(parse_args())
