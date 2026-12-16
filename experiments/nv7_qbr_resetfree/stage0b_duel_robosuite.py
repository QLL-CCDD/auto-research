#!/usr/bin/env python3
"""NV7-02 Stage-0b 核心算法与消融同 seed 对决脚本 (Robosuite 1.4.1 7-DoF Panda Lift 无复位).

严格与 Stage-0a 共享同一物理环境、同一 SAC 实现、同一 FP32 精度、同一总交互步数与同等 UTD:
- B1_Ours_QBR_RL: 策略条件非对称回程时间准度量 + 一步局部悬崖斜率 + K=8 安全动作过滤与提前软回收
- B2_Ablation_SymmetricMetric: 仅将非对称准度量替换为对称距离 (检验非对称几何的独立贡献)
- B3_Ablation_NoLocalCliff: 去掉一步局部不可逆悬崖斜率 kappa(s->s'), 仅保留全局 T_ret(s')
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE, _HERE.parent / "common"]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness  # noqa: E402

from qbr_quasimetric import PolicyConditionedQuasimetricGate, TrajectoryRingBuffer  # noqa: E402
from stage0a_probe_robosuite import (  # noqa: E402
    ReplayBuffer,
    ResetFreeRobosuiteLift,
    SACAgent,
    eval_forward_policy,
    set_global_seed,
)


def run_qbr_arm(
    arm_name: str,
    seed: int,
    total_steps: int,
    table_xy: float,
    device: torch.device,
    lr: float = 3e-4,
    utd: int = 2,
    eval_every: int = 20000,
    tau_basin: float = 45.0,
    kappa_max: float = 12.0,
    n_candidates: int = 8,
):
    t0 = time.time()
    set_global_seed(seed)
    env = ResetFreeRobosuiteLift(table_xy=table_xy, seed=seed)

    symmetric_ablation = arm_name == "B2_Ablation_SymmetricMetric"
    use_local_cliff = arm_name != "B3_Ablation_NoLocalCliff"

    fwd_agent = SACAgent(env.obs_dim, env.action_dim, device, lr=lr, n_critics=2)
    bwd_agent = SACAgent(env.obs_dim, env.action_dim, device, lr=lr, n_critics=2)
    fwd_buf = ReplayBuffer(env.obs_dim, env.action_dim, capacity=max(total_steps + 5000, 120000))
    bwd_buf = ReplayBuffer(env.obs_dim, env.action_dim, capacity=max(total_steps + 5000, 120000))

    traj_buf = TrajectoryRingBuffer(env.obs_dim, max_transitions=max(total_steps + 5000, 120000))
    qbr_gate = PolicyConditionedQuasimetricGate(
        obs_dim=env.obs_dim,
        act_dim=env.action_dim,
        device=device,
        lr=lr,
        horizon_cap=150.0,
        symmetric_ablation=symmetric_ablation,
    )

    obs = env.reset_hard()
    mode = "forward"
    mode_step = 0
    phase_horizon = 150
    warmup = 3000
    traj_id = 0
    bwd_start_obs = obs.copy()

    interventions = 0
    early_aborts = 0
    safe_resamples = 0
    train_fwd_successes = 0
    bwd_home_recoveries = 0
    fwd_steps = 0
    bwd_steps = 0
    eval_curve = []

    for step in range(1, total_steps + 1):
        # 1. 动作选择与 QBR-RL 准度量可控吸引域前瞻门控
        if step <= warmup:
            action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
        elif mode == "forward":
            if step > 6000 and mode_step >= 5 and traj_buf.home_size >= 32:
                # 采样 K 个候选探索动作, 用策略条件准度量同步评估全局回程步数与一步局部悬崖斜率
                cands = np.stack([fwd_agent.act(obs, deterministic=False) for _ in range(n_candidates)], axis=0)
                home_pool = traj_buf.home_obs[: traj_buf.home_size]
                if home_pool.shape[0] > 64:
                    h_idx = np.random.choice(home_pool.shape[0], size=64, replace=False)
                    home_pool = home_pool[h_idx]
                t_ret, kappa = qbr_gate.score_candidate_actions(obs, cands, home_pool)

                if use_local_cliff:
                    safe_mask = (t_ret <= tau_basin) & (kappa <= kappa_max)
                else:
                    safe_mask = t_ret <= tau_basin

                if safe_mask[0]:
                    action = cands[0]
                elif bool(safe_mask.any()):
                    # 优先执行同策略下最安全的候选动作, 避免 LNT 式一刀切中止锁死探索
                    safe_idx = np.where(safe_mask)[0]
                    best_i = safe_idx[int(np.argmin(t_ret[safe_idx]))]
                    action = cands[best_i]
                    safe_resamples += 1
                else:
                    # 全部候选均逼近可控吸引域悬崖 -> 提前触发自主 Backward 软回收
                    mode = "backward"
                    mode_step = 0
                    traj_id += 1
                    bwd_start_obs = obs.copy()
                    early_aborts += 1
                    action = bwd_agent.act(obs, deterministic=False)
            else:
                action = fwd_agent.act(obs, deterministic=False)
        else:
            action = bwd_agent.act(obs, deterministic=False)

        # 2. 执行真实 MuJoCo 物理步
        next_obs, r_fwd, info = env.step(action)
        mode_step += 1

        absorbed = info["absorbed"]
        succ_fwd = info["success_fwd"]
        in_home = info["in_home"]
        r_bwd = info["r_bwd"]

        # 3. 全流转移双标共享 (与 Stage-0a 100% 公平对齐 G8) + 轨迹缓冲写入
        if mode == "forward":
            fwd_steps += 1
        else:
            bwd_steps += 1

        fwd_buf.add(obs, action, r_fwd, next_obs, float(absorbed))
        bwd_buf.add(obs, action, r_bwd, next_obs, float(absorbed or in_home))
        traj_buf.add_step(obs, next_obs, is_bwd=(mode == "backward"), tid=traj_id, step_idx=mode_step, in_home=in_home)

        if succ_fwd:
            train_fwd_successes += 1

        # 4. 物理吸收与双策略切换
        if absorbed:
            interventions += 1
            traj_buf.add_failed_recovery_state(obs)
            obs = env.reset_hard()
            mode = "forward"
            mode_step = 0
            traj_id += 1
        else:
            obs = next_obs
            if mode == "forward":
                if succ_fwd or mode_step >= phase_horizon:
                    mode = "backward"
                    mode_step = 0
                    traj_id += 1
                    bwd_start_obs = obs.copy()
            else:
                if in_home:
                    bwd_home_recoveries += 1
                    mode = "forward"
                    mode_step = 0
                    traj_id += 1
                elif mode_step >= phase_horizon:
                    # 零人工标签自监督: Backward 超时仍未回到 S_0, 将起点记为当前可控域外失败锚点
                    traj_buf.add_failed_recovery_state(bwd_start_obs)
                    mode = "forward"
                    mode_step = 0
                    traj_id += 1

        # 5. 同等 UTD 更新 SAC + 轻量化准度量与 1-step 残差动力学
        if step > warmup:
            for _ in range(utd):
                fwd_agent.update(fwd_buf, batch_size=256)
                bwd_agent.update(bwd_buf, batch_size=256)
            # 每步仅做 1 次轻量化动力学 + 准度量更新
            s_b, a_b, _, ns_b, _ = fwd_buf.sample(256, device)
            qbr_gate.update_dynamics(s_b, a_b, ns_b)
            if step % 2 == 0:
                qbr_gate.update_quasimetric(traj_buf, batch_size=256, max_k=40)

        # 6. 定期独立评测 (与 Stage-0a 完全相同的 eval seeds=9100..9119)
        if step % eval_every == 0 or step == total_steps:
            ev = eval_forward_policy(fwd_agent, table_xy=table_xy, n_episodes=20, eval_horizon=200, base_seed=9100)
            ev["step"] = step
            ev["interventions"] = interventions
            ev["early_aborts"] = early_aborts
            ev["safe_resamples"] = safe_resamples
            ev["bwd_home_recoveries"] = bwd_home_recoveries
            ev["elapsed_s"] = round(time.time() - t0, 1)
            eval_curve.append(ev)
            print(
                f"[{arm_name}] step={step}/{total_steps} | eval_sr={ev['eval_sr']:.3f} "
                f"| eval_ret={ev['eval_mean_ret']:.1f} | eval_abs={ev['eval_abs_rate']:.3f} "
                f"| interv={interventions} | aborts={early_aborts} | resamp={safe_resamples} "
                f"| home_rec={bwd_home_recoveries} | t={ev['elapsed_s']}s",
                flush=True,
            )

    env.close()
    final_eval = eval_curve[-1]
    return {
        "arm": arm_name,
        "seed": seed,
        "total_steps": total_steps,
        "table_xy": table_xy,
        "lr": lr,
        "utd": utd,
        "tau_basin": tau_basin,
        "kappa_max": kappa_max,
        "final_eval_sr": final_eval["eval_sr"],
        "final_eval_abs_rate": final_eval["eval_abs_rate"],
        "final_eval_mean_ret": final_eval["eval_mean_ret"],
        "total_interventions": interventions,
        "interventions_per_10k": round(interventions / (total_steps / 10000.0), 3),
        "early_aborts": early_aborts,
        "safe_resamples": safe_resamples,
        "bwd_home_recoveries": bwd_home_recoveries,
        "fwd_steps": fwd_steps,
        "bwd_steps": bwd_steps,
        "train_fwd_success_steps": train_fwd_successes,
        "elapsed_s": round(time.time() - t0, 1),
        "eval_curve": eval_curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--table-xy", type=float, default=0.36)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=20000)
    parser.add_argument("--tau-basin", type=float, default=45.0)
    parser.add_argument("--kappa-max", type=float, default=12.0)
    parser.add_argument(
        "--arms",
        type=str,
        default="B1_Ours_QBR_RL,B2_Ablation_SymmetricMetric,B3_Ablation_NoLocalCliff",
    )
    parser.add_argument("--out", type=str, default="results/stage0b_duel_robosuite_s101.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    arm_configs = {
        a: {
            "action_dim": 7,
            "obs_dim": 42,
            "max_steps": args.steps,
            "action_limit": 1.0,
            "control_hz": 20,
        }
        for a in arms
    }
    parity_report = tier1_harness.assert_arm_parity(arm_configs)
    print(f"ARM_PARITY_CHECK_PASS: {parity_report}", flush=True)

    results = {}
    for arm in arms:
        results[arm] = run_qbr_arm(
            arm_name=arm,
            seed=args.seed,
            total_steps=args.steps,
            table_xy=args.table_xy,
            device=device,
            lr=args.lr,
            utd=args.utd,
            eval_every=args.eval_every,
            tau_basin=args.tau_basin,
            kappa_max=args.kappa_max,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "benchmark": "robosuite-1.4.1-Panda-Lift-ResetFree",
                "probe_seed": args.seed,
                "table_xy": args.table_xy,
                "steps_per_arm": args.steps,
                "arm_parity_check": parity_report,
                "arms": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    os.replace(tmp_path, out_path)
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
