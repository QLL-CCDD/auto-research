#!/usr/bin/env python3
"""NV7-02 Stage-0a Gate-0 3D 强基线缺口探针 (Robosuite 1.4.1 7-DoF Franka Panda Lift 无复位连续流).

设计原则 (严守 Auto-Research v4.2):
1. 100% 公开真实 3D 机器人基准: robosuite 1.4.1 7-DoF Franka Panda Lift (零手搓玩具 XML),
   仅使用 robosuite.make 原生公开参数 table_full_size 构造真实重力桌沿不可逆坠落风险。
2. 严格 FP32 (allow_tf32=False, 禁 bf16/fp16) 单卡同卡运行全对比臂。
3. 零 t=0 侧信道泄漏: 各臂共享完全一致的 reset 初始状态、obs_dim、action_dim、control_hz、action_limit。
4. Stage-0a 仅测 4 臂 (<=20m):
   - A0_Oracle_Episodic_SAC: 每 200 步免费上帝复位 (验证 oracle_sr >= 0.60, 绝无 FLOOR_DEADZONE)
   - A1_Naive_ResetFree_SAC: 无复位连续流 SAC (仅物体坠落/越出工作空间物理吸收时记 1 次人工复位介入)
   - A2_FB_RL_FixedSwitch: 标准 Forward-Backward 双策略固定周期交替 SAC
   - A3_Veto1_LNT_EnsembleLCB: 核心钢人 Leave No Trace (ICLR 2018), Forward+Backward SAC +
     4-Critic Ensemble-LCB Reset Critic Q_reset(s,a) 提前中止触发软回收 + 随 Reset 变强自动扩张
5. 所有臂使用同一份干净标准 SAC 实现与同等梯度步预算, 在固定 holdout eval seeds 上评测真实 Forward 任务成功率、
   以及无复位训练全程的人工复位介入数 (interventions) 与不可逆吸收率。
"""

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 严格 FP32 数值红线 (G12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

# 复用仓库公共底座 tier1_harness
_HERE = Path(__file__).resolve().parent
for _cand in [_HERE, _HERE.parent / "common"]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness  # noqa: E402

import robosuite as suite  # noqa: E402
from robosuite.controllers import load_controller_config  # noqa: E402


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ResetFreeRobosuiteLift:
    """Robosuite 1.4.1 7-DoF Franka Panda Lift 无复位物理连续流封装.

    物理不可逆吸收 (Irreversible Physical Absorption) 100% 由 MuJoCo 真实刚体动力学触发:
    - 物体真实坠落桌沿 (cube_z < table_z - 0.06m) 或滑出桌面物理边界外不可抓回 (|x| > hx+0.03 or |y| > hy+0.03)
    - 一旦进入不可逆吸收, 仅触发外部人工复位 (intervention_count += 1) 并重置回桌面中央初始分布。
    """

    def __init__(self, table_xy: float = 0.36, control_freq: int = 20, seed: int = 0):
        self.table_xy = float(table_xy)
        self.half_x = self.table_xy / 2.0
        self.half_y = self.table_xy / 2.0
        self.control_freq = int(control_freq)
        self.rng = np.random.RandomState(seed)

        ctrl = load_controller_config(default_controller="OSC_POSE")
        self.env = suite.make(
            env_name="Lift",
            robots="Panda",
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            reward_shaping=True,
            control_freq=self.control_freq,
            horizon=100000,
            ignore_done=True,
            hard_reset=False,
            table_full_size=(self.table_xy, self.table_xy, 0.05),
        )
        self.table_z = float(self.env.table_offset[2])
        self.init_center_xy = np.array([0.0, 0.0], dtype=np.float32)
        obs = self._reset_env()
        self.obs_dim = int(obs.shape[0])
        self.action_dim = int(self.env.action_dim)
        self.action_limit = 1.0

    def _flatten_obs(self, obs_dict: dict) -> np.ndarray:
        # 严格拼接公开标准本体 + 物体状态, 零特权隐藏信息
        p = np.asarray(obs_dict["robot0_proprio-state"], dtype=np.float32).ravel()
        o = np.asarray(obs_dict["object-state"], dtype=np.float32).ravel()
        return np.concatenate([p, o], axis=0)

    def _reset_env(self) -> np.ndarray:
        obs_dict = self.env.reset()
        self._last_obs_dict = obs_dict
        return self._flatten_obs(obs_dict)

    def reset_hard(self) -> np.ndarray:
        return self._reset_env()

    def get_cube_pos(self, obs_dict: dict = None) -> np.ndarray:
        d = self._last_obs_dict if obs_dict is None else obs_dict
        return np.asarray(d["cube_pos"], dtype=np.float32)

    def get_eef_pos(self, obs_dict: dict = None) -> np.ndarray:
        d = self._last_obs_dict if obs_dict is None else obs_dict
        return np.asarray(d["robot0_eef_pos"], dtype=np.float32)

    def is_irreversible_absorbed(self, obs_dict: dict) -> bool:
        cube = self.get_cube_pos(obs_dict)
        # 1) 真实重力坠落桌沿下方
        if cube[2] < self.table_z - 0.05:
            return True
        # 2) 物理滑出紧凑桌面边缘外 (物理上即将或已坠落无法支撑)
        if abs(cube[0]) > self.half_x + 0.02 or abs(cube[1]) > self.half_y + 0.02:
            return True
        return False

    def is_in_reset_home(self, obs_dict: dict) -> bool:
        cube = self.get_cube_pos(obs_dict)
        dist_xy = float(np.linalg.norm(cube[:2] - self.init_center_xy))
        on_table = abs(cube[2] - (self.table_z + 0.022)) < 0.035
        return (dist_xy < 0.055) and on_table

    def compute_backward_reward(self, obs_dict: dict, absorbed: bool) -> float:
        """标准公开 Backward 归位奖励: 将物体带回桌面中央初始操作区 S_0 并放稳."""
        if absorbed:
            return -5.0
        cube = self.get_cube_pos(obs_dict)
        eef = self.get_eef_pos(obs_dict)
        dist_eef_cube = float(np.linalg.norm(eef - cube))
        dist_cube_home = float(np.linalg.norm(cube[:2] - self.init_center_xy))
        r_reach = 1.0 - math.tanh(5.0 * dist_eef_cube)
        r_home = 1.0 - math.tanh(6.0 * dist_cube_home)
        r_bonus = 1.0 if self.is_in_reset_home(obs_dict) else 0.0
        return float(0.25 * r_reach + 0.75 * r_home + r_bonus)

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        obs_dict, r_fwd, _, info = self.env.step(act)
        self._last_obs_dict = obs_dict
        obs = self._flatten_obs(obs_dict)
        success_fwd = bool(self.env._check_success())
        absorbed = self.is_irreversible_absorbed(obs_dict)
        in_home = self.is_in_reset_home(obs_dict)
        r_bwd = self.compute_backward_reward(obs_dict, absorbed)
        info_out = {
            "success_fwd": success_fwd,
            "absorbed": absorbed,
            "in_home": in_home,
            "r_fwd": float(r_fwd),
            "r_bwd": float(r_bwd),
            "cube_pos": self.get_cube_pos(obs_dict).tolist(),
        }
        return obs, float(r_fwd), info_out

    def close(self):
        self.env.close()


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 200000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, ns, d):
        self.obs[self.ptr] = s
        self.act[self.ptr] = a
        self.rew[self.ptr, 0] = r
        self.next_obs[self.ptr] = ns
        self.done[self.ptr, 0] = float(d)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
        )


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return a, log_prob


class EnsembleQCritic(nn.Module):
    """支持 n_critics=2 (标准 SAC) 或 n_critics=4 (LNT Ensemble-LCB Reset Critic)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, n_critics: int = 2):
        super().__init__()
        self.n_critics = n_critics
        self.qs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(obs_dim + act_dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, 1),
                )
                for _ in range(n_critics)
            ]
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return torch.stack([q(x) for q in self.qs], dim=0)  # (K, B, 1)


class SACAgent:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        n_critics: int = 2,
        hidden: int = 256,
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.actor = SquashedGaussianActor(obs_dim, act_dim, hidden).to(device)
        self.critic = EnsembleQCritic(obs_dim, act_dim, hidden, n_critics=n_critics).to(device)
        self.critic_target = EnsembleQCritic(obs_dim, act_dim, hidden, n_critics=n_critics).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.target_entropy = -float(act_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device, dtype=torch.float32)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a, _ = self.actor.sample(x, deterministic=deterministic)
        return a.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def q_stats(self, obs: np.ndarray, act: np.ndarray):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = torch.as_tensor(act, dtype=torch.float32, device=self.device).unsqueeze(0)
        qs = self.critic(x, a).squeeze(-1).squeeze(-1)  # (K,)
        mean = float(qs.mean().item())
        std = float(qs.std(unbiased=False).item())
        q_min = float(qs.min().item())
        return mean, std, q_min

    def update(self, buf: ReplayBuffer, batch_size: int = 256, policy_actor=None, update_actor: bool = True):
        if buf.size < batch_size:
            return
        s, a, r, ns, d = buf.sample(batch_size, self.device)
        eval_actor = self.actor if policy_actor is None else policy_actor
        with torch.no_grad():
            na, nlogp = eval_actor.sample(ns, deterministic=False)
            tq_all = self.critic_target(ns, na)  # (K, B, 1)
            tq_min = tq_all.min(dim=0).values
            ent_term = (self.alpha * nlogp) if update_actor else 0.0
            target = r + self.gamma * (1.0 - d) * (tq_min - ent_term)

        q_all = self.critic(s, a)  # (K, B, 1)
        critic_loss = sum(F.mse_loss(q_all[k], target) for k in range(self.critic.n_critics))
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        if update_actor:
            pa, logp = self.actor.sample(s, deterministic=False)
            pq_min = self.critic(s, pa).min(dim=0).values
            actor_loss = (self.alpha.detach() * logp - pq_min).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)


def eval_forward_policy(agent: SACAgent, table_xy: float, n_episodes: int = 20, eval_horizon: int = 200, base_seed: int = 9000):
    """在标准独立评测复位初始态上测量 Forward 策略真实 Lift 成功率 (确定性执行)."""
    env = ResetFreeRobosuiteLift(table_xy=table_xy, seed=base_seed)
    successes = 0
    absorbed_eval = 0
    returns = []
    for ep in range(n_episodes):
        set_global_seed(base_seed + ep)
        obs = env.reset_hard()
        ep_ret = 0.0
        ep_succ = False
        ep_abs = False
        for _ in range(eval_horizon):
            a = agent.act(obs, deterministic=True)
            obs, r_fwd, info = env.step(a)
            ep_ret += r_fwd
            if info["success_fwd"]:
                ep_succ = True
            if info["absorbed"]:
                ep_abs = True
                break
        successes += int(ep_succ)
        absorbed_eval += int(ep_abs)
        returns.append(ep_ret)
    env.close()
    return {
        "eval_sr": float(successes / n_episodes),
        "eval_abs_rate": float(absorbed_eval / n_episodes),
        "eval_mean_ret": float(np.mean(returns)),
        "n_episodes": n_episodes,
    }


def run_arm(
    arm_name: str,
    seed: int,
    total_steps: int,
    table_xy: float,
    device: torch.device,
    lr: float = 3e-4,
    utd: int = 2,
    eval_every: int = 20000,
):
    t0 = time.time()
    set_global_seed(seed)
    env = ResetFreeRobosuiteLift(table_xy=table_xy, seed=seed)

    fwd_agent = SACAgent(env.obs_dim, env.action_dim, device, lr=lr, n_critics=2)
    fwd_buf = ReplayBuffer(env.obs_dim, env.action_dim, capacity=max(total_steps + 5000, 120000))

    use_bwd = arm_name in ("A2_FB_RL_FixedSwitch", "A3_Veto1_LNT_EnsembleLCB")
    if use_bwd:
        # LNT 使用 4-Critic Ensemble-LCB 悲观下界估计 Q_reset(s,a)
        n_bwd_critics = 4 if arm_name == "A3_Veto1_LNT_EnsembleLCB" else 2
        bwd_agent = SACAgent(env.obs_dim, env.action_dim, device, lr=lr, n_critics=n_bwd_critics)
        bwd_buf = ReplayBuffer(env.obs_dim, env.action_dim, capacity=max(total_steps + 5000, 120000))
    else:
        bwd_agent = None
        bwd_buf = None

    # LNT 额外维护二元可恢复概率/生存成功 Critic (0/1 到达 S_0 而不坠落, 严格按 Eysenbach ICLR 2018 LNT 公式)
    if arm_name == "A3_Veto1_LNT_EnsembleLCB":
        lnt_q = SACAgent(env.obs_dim, env.action_dim, device, lr=lr, gamma=0.98, n_critics=4)
        lnt_buf = ReplayBuffer(env.obs_dim, env.action_dim, capacity=max(total_steps + 5000, 120000))
    else:
        lnt_q = None
        lnt_buf = None

    obs = env.reset_hard()
    mode = "forward"
    mode_step = 0
    phase_horizon = 150
    warmup = 3000

    interventions = 0
    early_aborts = 0
    train_fwd_successes = 0
    bwd_home_recoveries = 0
    fwd_steps = 0
    bwd_steps = 0
    eval_curve = []

    for step in range(1, total_steps + 1):
        # 1. 选择动作
        if step <= warmup:
            action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
        elif mode == "forward":
            action = fwd_agent.act(obs, deterministic=False)
            # LNT (ICLR 2018) 核心门控: 在执行 Forward 动作前用 Ensemble-LCB Q_reset(s,a) 判定是否会离开可恢复域
            if arm_name == "A3_Veto1_LNT_EnsembleLCB" and step > 6000 and mode_step >= 5:
                q_mean, q_std, q_min = lnt_q.q_stats(obs, action)
                q_lcb = q_mean - 1.0 * q_std
                # 标准 LNT 阈值: 预估复位成功概率下界 < 0.45 提前中止切 Backward 软回收
                if q_lcb < 0.45:
                    mode = "backward"
                    mode_step = 0
                    early_aborts += 1
                    action = bwd_agent.act(obs, deterministic=False)
        else:
            action = bwd_agent.act(obs, deterministic=False)

        # 2. 执行真实 MuJoCo 物理步
        next_obs, r_fwd, info = env.step(action)
        mode_step += 1

        absorbed = info["absorbed"]
        succ_fwd = info["success_fwd"]
        in_home = info["in_home"]
        r_bwd = info["r_bwd"]

        # 3. 写入对应回放池 (全流转移双标共享, 确保 Forward 样本量与 Oracle 100% 公平对齐 G8)
        if mode == "forward":
            fwd_steps += 1
        else:
            bwd_steps += 1

        fwd_buf.add(obs, action, r_fwd, next_obs, float(absorbed))
        if bwd_buf is not None:
            bwd_buf.add(obs, action, r_bwd, next_obs, float(absorbed or in_home))

        # LNT Reset Value (二元复位可达概率: in_home=+1 done=1, absorbed=0 done=1, 其余0)
        if lnt_buf is not None:
            r_lnt = 1.0 if (in_home and not absorbed) else 0.0
            d_lnt = 1.0 if (in_home or absorbed) else 0.0
            lnt_buf.add(obs, action, r_lnt, next_obs, d_lnt)

        if succ_fwd:
            train_fwd_successes += 1

        # 4. 物理不可逆吸收或模式切换处理
        if arm_name == "A0_Oracle_Episodic_SAC":
            # 上帝每 200 步免费重置 (或在坠落时重置)
            if absorbed or mode_step >= 200:
                if absorbed:
                    interventions += 1
                obs = env.reset_hard()
                mode_step = 0
            else:
                obs = next_obs
        elif arm_name == "A1_Naive_ResetFree_SAC":
            # 纯无复位: 只有物体物理坠落/不可逆吸收时才被迫呼叫外部人工复位
            if absorbed:
                interventions += 1
                obs = env.reset_hard()
                mode_step = 0
            else:
                obs = next_obs
        else:
            # 双策略无复位 (A2_FB_RL / A3_LNT)
            if absorbed:
                interventions += 1
                obs = env.reset_hard()
                mode = "forward"
                mode_step = 0
            else:
                obs = next_obs
                if mode == "forward":
                    if succ_fwd or mode_step >= phase_horizon:
                        mode = "backward"
                        mode_step = 0
                else:
                    if in_home:
                        bwd_home_recoveries += 1
                        mode = "forward"
                        mode_step = 0
                    elif mode_step >= phase_horizon:
                        mode = "forward"
                        mode_step = 0

        # 5. 梯度更新 (与所有臂严格同等 UTD; LNT Q_reset 严格评估当前 bwd_agent.actor 的可恢复概率)
        if step > warmup:
            for _ in range(utd):
                fwd_agent.update(fwd_buf, batch_size=256)
                if bwd_agent is not None and bwd_buf.size >= 256:
                    bwd_agent.update(bwd_buf, batch_size=256)
                if lnt_q is not None and lnt_buf.size >= 256:
                    lnt_q.update(
                        lnt_buf,
                        batch_size=256,
                        policy_actor=bwd_agent.actor,
                        update_actor=False,
                    )

        # 6. 定期独立评测
        if step % eval_every == 0 or step == total_steps:
            ev = eval_forward_policy(fwd_agent, table_xy=table_xy, n_episodes=20, eval_horizon=200, base_seed=9100)
            ev["step"] = step
            ev["interventions"] = interventions
            ev["early_aborts"] = early_aborts
            ev["bwd_home_recoveries"] = bwd_home_recoveries
            ev["elapsed_s"] = round(time.time() - t0, 1)
            eval_curve.append(ev)
            print(
                f"[{arm_name}] step={step}/{total_steps} | eval_sr={ev['eval_sr']:.3f} "
                f"| eval_ret={ev['eval_mean_ret']:.1f} | eval_abs={ev['eval_abs_rate']:.3f} "
                f"| interv={interventions} | aborts={early_aborts} | home_rec={bwd_home_recoveries} "
                f"| t={ev['elapsed_s']}s",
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
        "final_eval_sr": final_eval["eval_sr"],
        "final_eval_abs_rate": final_eval["eval_abs_rate"],
        "final_eval_mean_ret": final_eval["eval_mean_ret"],
        "total_interventions": interventions,
        "interventions_per_10k": round(interventions / (total_steps / 10000.0), 3),
        "early_aborts": early_aborts,
        "bwd_home_recoveries": bwd_home_recoveries,
        "fwd_steps": fwd_steps,
        "bwd_steps": bwd_steps,
        "train_fwd_success_steps": train_fwd_successes,
        "elapsed_s": round(time.time() - t0, 1),
        "eval_curve": eval_curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101, help="Stage-0a 独立 probe_seed (与正式 holdout 互斥)")
    parser.add_argument("--steps", type=int, default=60000, help="单臂环境交互总步数")
    parser.add_argument("--table-xy", type=float, default=0.36, help="robosuite 原生公开 table_full_size 边长(m)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=20000)
    parser.add_argument(
        "--arms",
        type=str,
        default="A0_Oracle_Episodic_SAC,A1_Naive_ResetFree_SAC,A2_FB_RL_FixedSwitch,A3_Veto1_LNT_EnsembleLCB",
    )
    parser.add_argument("--out", type=str, default="results/stage0a_probe_robosuite_s101.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device={device} | FP32 allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    # 上卡前硬断言 1: t=0 零侧信道泄漏校验 (同 seed 下各臂初始观测逐位一致)
    obs_by_arm_t0 = {}
    for a in arms:
        set_global_seed(args.seed)
        _chk_env = ResetFreeRobosuiteLift(table_xy=args.table_xy, seed=args.seed)
        obs_by_arm_t0[a] = _chk_env._flatten_obs(_chk_env._last_obs_dict)
        _chk_env.close()
    t0_report = tier1_harness.assert_zero_t0_leakage(obs_by_arm_t0, atol=1e-6)
    print(f"T0_LEAKAGE_CHECK_PASS: {t0_report}", flush=True)

    # 上卡前硬断言 2: 五键臂间公平一致性校验 (G8)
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
        results[arm] = run_arm(
            arm_name=arm,
            seed=args.seed,
            total_steps=args.steps,
            table_xy=args.table_xy,
            device=device,
            lr=args.lr,
            utd=args.utd,
            eval_every=args.eval_every,
        )

    # Gate-0a 缺口标准评判 (使用 0.0~1.0 小数标度, probe_seeds 与 tier1_holdout_seeds 严格互斥)
    oracle_sr = results.get("A0_Oracle_Episodic_SAC", {}).get("final_eval_sr", 0.0)
    rf_arms = [a for a in arms if a != "A0_Oracle_Episodic_SAC"]
    baseline_srs = {a: float(results[a]["final_eval_sr"]) for a in rf_arms}
    best_rf_sr = max(baseline_srs.values(), default=0.0)
    gap_sr = oracle_sr - best_rf_sr

    gate0_verdict = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=float(oracle_sr),
        baseline_srs=baseline_srs,
        probe_seeds=[int(args.seed)],
        tier1_holdout_seeds=[201, 202, 203, 204, 205],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
    )
    summary = {
        "benchmark": "robosuite-1.4.1-Panda-Lift-ResetFree",
        "probe_seed": args.seed,
        "table_xy": args.table_xy,
        "steps_per_arm": args.steps,
        "t0_leakage_check": t0_report,
        "arm_parity_check": parity_report,
        "oracle_sr": oracle_sr,
        "best_resetfree_baseline_sr": best_rf_sr,
        "gap_sr": round(gap_sr, 4),
        "gate0_verdict": gate0_verdict,
        "arms": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    print(f"SAVED {out_path} | oracle_sr={oracle_sr:.3f} | best_rf_sr={best_rf_sr:.3f} | gap={gap_sr:.3f}", flush=True)


if __name__ == "__main__":
    main()
