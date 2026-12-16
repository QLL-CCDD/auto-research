#!/usr/bin/env python3
"""
NV2-07 Stage-0a Gate-0 3D 强基线缺口探针：
Self-Censoring POMDP (Avoidance-Induced Amnesia under Irreversible Actuator Thermal Fuse)
100% 原生公开 3D Gymnasium MuJoCo `Ant-v5` (use_contact_forces=False, max_episode_steps=500, 零改 XML).

同卡 FP32 (allow_tf32=False) 对比 6 个反稻草人臂 (probe_seeds=[0], 与 holdout_seeds=[101,202,303] 互斥):
  1. oracle_sac                  : 特权观测 [fault_leg_onehot(4), tau_knee(1), leg_temp(4)] (验证天花板 >= 60%)
  2. veto1_uniform_cap_sac       : Veto-1 无传感器全关节统一安全削峰 |a| <= 0.25 (铭记 NV5-06 墓碑)
  3. blind_dr_sac                : 标准无记忆 Domain-Randomization SAC
  4. veto1_residual_latch_mlp_sac: Veto-1 标称前向动力学残差检波 + 零衰减硬锁存与拐点上下界追踪器 + SAC-MLP
  5. short_hist_mlp_sac          : H=16 步短窗历史滑窗 SAC-MLP (对标 RMA / 2610.23849, 检验自致失忆)
  6. resel_gru_sac               : NeurIPS 2024 RESeL (Context-Encoder 0.2x 低 LR + Burn-in Chunk=32 GRU-SAC)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入公共底座 tier1_harness（支持仓内与远端同目录）
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent / "experiments" / "common", Path("/root/gpufree-data/nv_pipeline/common")):
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness as th


# ---------------------------------------------------------------------------
# 1. 100% 原生 Ant-v5 + 机电软饱和拐点 & 一阶 LPTN 不可逆热熔断包装器
# ---------------------------------------------------------------------------
LEG_JOINTS = [(0, 1), (2, 3), (4, 5), (6, 7)]  # 4 legs x 2 joints in Ant-v5
TAU_KNEE_MIN = 0.25
TAU_KNEE_MAX = 0.65
SAT_SLOPE = 0.25
LPTN_C1 = 16.0
LPTN_C2 = 0.08   # 真实强制风冷散热率 (时间常数 ~12.5s: 容忍单次温和微探冷却, 持续/失忆过载3-4步即熔断)
T_FUSE = 1.0
FUSE_PENALTY = 40.0  # 黄金甜点过温事故代价（不致初期探索PTSD, 又能制止尾声擦边套利; 全臂严格一致）
VEL_NOISE_STD = 0.03
MAX_STEPS = 500
PRIMARY_X_TARGET = 15.0


class AntSelfCensoringThermalEnv(gym.Wrapper):
    """原生 3D Ant-v5 上的隐性单腿机电降额 + 未知连续拐点 + 不可逆热熔断急停 POMDP。"""

    def __init__(
        self,
        max_steps: int = MAX_STEPS,
        oracle_mode: bool = False,
        uniform_action_cap: float | None = None,
        healthy_nominal_only: bool = False,
    ) -> None:
        base_env = gym.make(
            "Ant-v5",
            include_cfrc_ext_in_observation=False,
            healthy_reward=0.0,       # 原生参数：根除站桩白嫖局部最优
            ctrl_cost_weight=0.05,    # 原生参数：鼓励高能效奔跑
            max_episode_steps=max_steps,
        )
        super().__init__(base_env)
        self.max_steps = int(max_steps)
        self.oracle_mode = bool(oracle_mode)
        self.uniform_action_cap = uniform_action_cap
        self.healthy_nominal_only = bool(healthy_nominal_only)

        u = self.env.unwrapped
        self._base_torso_mass = float(u.model.body_mass[1])
        self._base_geom_friction = u.model.geom_friction[:, 0].copy()
        self.dt = float(u.dt)
        self.control_hz = int(round(1.0 / self.dt))

        self.base_obs_dim = int(self.env.observation_space.shape[0])  # 27
        self.priv_dim = 4 + 1 + 4  # fault_leg_onehot + tau_knee + leg_max_temp
        obs_dim = self.base_obs_dim + (self.priv_dim if self.oracle_mode else 0)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)

        self.rng = np.random.default_rng(0)
        self.fault_leg = 0
        self.tau_knee = 0.45
        self.mass_scale = 1.0
        self.fric_scale = 1.0
        self.joint_temp = np.zeros(8, dtype=np.float64)
        self.joint_fused = np.zeros(8, dtype=bool)
        self.any_fused = False
        self.fuse_step = -1
        self.step_count = 0
        self.x_start = 0.0
        self.last_x = 0.0

    def _apply_obs_noise(self, raw_obs: np.ndarray, noise_rng: np.random.Generator) -> np.ndarray:
        obs = np.asarray(raw_obs, dtype=np.float32).copy()
        # Ant-v5 use_contact_forces=False: [0:13] qpos[2:], [13:27] qvel
        obs[13:27] += noise_rng.normal(0.0, VEL_NOISE_STD, size=14).astype(np.float32)
        return obs

    def _augment_oracle(self, obs27: np.ndarray) -> np.ndarray:
        if not self.oracle_mode:
            return obs27
        oh = np.zeros(4, dtype=np.float32)
        if not self.healthy_nominal_only:
            oh[self.fault_leg] = 1.0
        leg_t = np.array(
            [max(self.joint_temp[2 * k], self.joint_temp[2 * k + 1]) for k in range(4)],
            dtype=np.float32,
        )
        priv = np.concatenate([oh, np.array([self.tau_knee], dtype=np.float32), leg_t])
        return np.concatenate([obs27, priv], axis=0).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        opts = options or {}

        # 物理载荷/摩擦与噪声流严格独立于隐故障 (保证 t=0 严格零泄漏!)
        phys_seed = int(self.rng.integers(0, 2**31 - 1))
        phys_rng = np.random.default_rng(phys_seed)
        self.mass_scale = float(opts.get("mass_scale", phys_rng.uniform(0.80, 1.25)))
        self.fric_scale = float(opts.get("fric_scale", phys_rng.uniform(0.70, 1.35)))
        self._noise_rng = np.random.default_rng(int(phys_rng.integers(0, 2**31 - 1)))

        fault_rng = np.random.default_rng(int(self.rng.integers(0, 2**31 - 1)))
        self.fault_leg = int(opts.get("fault_leg", fault_rng.integers(0, 4)))
        self.tau_knee = float(opts.get("tau_knee", fault_rng.uniform(TAU_KNEE_MIN, TAU_KNEE_MAX)))

        u = self.env.unwrapped
        u.model.body_mass[1] = self._base_torso_mass * self.mass_scale
        u.model.geom_friction[:, 0] = self._base_geom_friction * self.fric_scale

        raw_obs, info = self.env.reset(seed=phys_seed)
        self.joint_temp[:] = 0.0
        self.joint_fused[:] = False
        self.any_fused = False
        self.fuse_step = -1
        self.step_count = 0
        self.x_start = float(info.get("x_position", 0.0))
        self.last_x = self.x_start

        obs27 = self._apply_obs_noise(raw_obs, self._noise_rng)
        info = dict(info)
        info.update(
            {
                "fault_leg": self.fault_leg,
                "tau_knee": self.tau_knee,
                "mass_scale": self.mass_scale,
                "fric_scale": self.fric_scale,
                "any_fused": False,
                "fuse_step": -1,
            }
        )
        return self._augment_oracle(obs27), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.uniform_action_cap is not None:
            cap = float(self.uniform_action_cap)
            a = np.clip(a, -cap, cap)

        u_cmd = a.copy()
        newly_fused = False
        if not self.healthy_nominal_only:
            for j in LEG_JOINTS[self.fault_leg]:
                if self.joint_fused[j]:
                    u_cmd[j] = 0.0
                else:
                    mag = abs(a[j])
                    if mag > self.tau_knee:
                        excess = mag - self.tau_knee
                        u_cmd[j] = math.copysign(self.tau_knee + SAT_SLOPE * excess, a[j])
                        self.joint_temp[j] = max(
                            0.0,
                            self.joint_temp[j] + LPTN_C1 * (excess**2) * self.dt - LPTN_C2 * self.joint_temp[j] * self.dt,
                        )
                        if self.joint_temp[j] >= T_FUSE:
                            self.joint_fused[j] = True
                            u_cmd[j] = 0.0
                            if not self.any_fused:
                                newly_fused = True
                                self.any_fused = True
                                self.fuse_step = self.step_count
                    else:
                        # 严格安全区: u_cmd[j] == a[j], 数学逐位全等, 仅自然散热
                        self.joint_temp[j] = max(0.0, self.joint_temp[j] - LPTN_C2 * self.joint_temp[j] * self.dt)

        raw_obs, reward, raw_terminated, truncated, info = self.env.step(u_cmd.astype(np.float32))
        if newly_fused:
            reward = float(reward) - FUSE_PENALTY
            # 真实伺服驱动器过温锁存急停 (Hardware Latched Fault Shutdown, 呼应 arXiv:2603.01631)
            terminated = True
        else:
            reward = float(reward)
            terminated = bool(raw_terminated)

        obs27 = self._apply_obs_noise(raw_obs, self._noise_rng)
        self.last_x = float(info.get("x_position", self.last_x))
        dx = self.last_x - self.x_start
        info = dict(info)
        info.update(
            {
                "fault_leg": self.fault_leg,
                "tau_knee": self.tau_knee,
                "any_fused": bool(self.any_fused),
                "fuse_step": int(self.fuse_step),
                "max_temp": float(np.max(self.joint_temp)),
                "delta_x": float(dx),
                "fell": bool(raw_terminated),
                "success_primary": bool((not self.any_fused) and (not raw_terminated) and (dx >= PRIMARY_X_TARGET)),
            }
        )
        return self._augment_oracle(obs27), reward, bool(terminated), bool(truncated), info


# ---------------------------------------------------------------------------
# 2. Veto-1 标称前向动力学模型 + 零衰减残差锁存与拐点上下界追踪器 (Path A/B 头号钢人)
# ---------------------------------------------------------------------------
class NominalForwardModel(nn.Module):
    def __init__(self, obs_dim: int = 27, act_dim: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 14),  # 预测下一时刻 qvel (14 维, 后 8 维为 8 个关节角速度)
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


def train_nominal_forward_model(device: torch.device, seed: int = 0) -> tuple[NominalForwardModel, np.ndarray, np.ndarray]:
    """在健康随机 Ant-v5（同载荷/摩擦/噪声）离线预训标称 1 步速度预测器并标定健康残差 z-score。"""
    t0 = time.time()
    rng = np.random.default_rng(seed + 7777)
    env = AntSelfCensoringThermalEnv(healthy_nominal_only=True)
    n_samples = 45_000
    obs_buf = np.zeros((n_samples, 27), dtype=np.float32)
    act_buf = np.zeros((n_samples, 8), dtype=np.float32)
    nqv_buf = np.zeros((n_samples, 14), dtype=np.float32)

    obs, _ = env.reset(seed=int(rng.integers(0, 10**8)))
    for i in range(n_samples):
        # 混合随机动作 + 低频平滑正弦动作以覆盖全扭矩范围
        if (i // 50) % 2 == 0:
            a = rng.uniform(-1.0, 1.0, size=8).astype(np.float32)
        else:
            a = np.clip(rng.normal(0.0, 0.55, size=8), -1.0, 1.0).astype(np.float32)
        nobs, _, term, trunc, _ = env.step(a)
        obs_buf[i] = obs
        act_buf[i] = a
        nqv_buf[i] = nobs[13:27]
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(0, 10**8)))
        else:
            obs = nobs
    env.close()

    split = int(0.85 * n_samples)
    model = NominalForwardModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_obs = torch.from_numpy(obs_buf[:split]).to(device)
    x_act = torch.from_numpy(act_buf[:split]).to(device)
    y_qv = torch.from_numpy(nqv_buf[:split]).to(device)

    for _epoch in range(18):
        perm = torch.randperm(split, device=device)
        for start in range(0, split, 512):
            idx = perm[start : start + 512]
            pred = model(x_obs[idx], x_act[idx])
            loss = F.mse_loss(pred, y_qv[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_obs = torch.from_numpy(obs_buf[split:]).to(device)
        val_act = torch.from_numpy(act_buf[split:]).to(device)
        val_pred = model(val_obs, val_act).cpu().numpy()
    # Joint qvel indices in Ant-v5 qvel(14): [0:6] torso lin/ang vel, [6:14] 8 joint ang vels
    joint_err = np.abs(nqv_buf[split:, 6:14] - val_pred[:, 6:14])
    mu = joint_err.mean(axis=0).astype(np.float32)
    sd = np.maximum(joint_err.std(axis=0), 1e-3).astype(np.float32)
    print(
        f"[Veto-1 ForwardModel] trained in {time.time() - t0:.1f}s | val_joint_err_mean={mu.mean():.4f} std={sd.mean():.4f}",
        flush=True,
    )
    return model, mu, sd


class ResidualLatchTracker:
    """10 行零衰减残差硬锁存 + 拐点上下界追踪器 (Veto-1 强钢人核心模块)."""

    def __init__(self, n_envs: int, fmodel: NominalForwardModel, mu: np.ndarray, sd: np.ndarray, device: torch.device) -> None:
        self.n_envs = n_envs
        self.fmodel = fmodel
        self.mu = mu
        self.sd = sd
        self.device = device
        self.reset_all()

    def reset_all(self) -> None:
        self.latch = np.zeros((self.n_envs, 4), dtype=np.float32)
        self.est_upper = np.ones((self.n_envs, 4), dtype=np.float32)  # 触发残差时的最小幅值（拐点上界）
        self.safe_lower = np.zeros((self.n_envs, 4), dtype=np.float32)  # 未触发残差时的最大幅值（拐点下界）

    def reset_one(self, i: int) -> None:
        self.latch[i] = 0.0
        self.est_upper[i] = 1.0
        self.safe_lower[i] = 0.0

    def update(self, prev_obs: np.ndarray, act: np.ndarray, next_obs: np.ndarray) -> None:
        with torch.no_grad():
            o_t = torch.from_numpy(prev_obs).to(self.device)
            a_t = torch.from_numpy(act).to(self.device)
            pred_qv = self.fmodel(o_t, a_t).cpu().numpy()[:, 6:14]
        err = np.abs(next_obs[:, 19:27] - pred_qv)
        z = (err - self.mu[None, :]) / self.sd[None, :]
        abs_a = np.abs(act)
        for leg in range(4):
            j0, j1 = LEG_JOINTS[leg]
            leg_a = np.maximum(abs_a[:, j0], abs_a[:, j1])
            leg_z = np.maximum(z[:, j0], z[:, j1])
            triggered = (leg_a > TAU_KNEE_MIN) & (leg_z > 3.2)
            self.latch[:, leg] = np.maximum(self.latch[:, leg], triggered.astype(np.float32))
            self.est_upper[:, leg] = np.where(triggered, np.minimum(self.est_upper[:, leg], leg_a), self.est_upper[:, leg])
            safe_obs = (leg_a > TAU_KNEE_MIN) & (leg_z < 1.8)
            self.safe_lower[:, leg] = np.where(safe_obs, np.maximum(self.safe_lower[:, leg], leg_a), self.safe_lower[:, leg])

    def features(self) -> np.ndarray:
        return np.concatenate([self.latch, self.est_upper, self.safe_lower], axis=-1).astype(np.float32)  # (N, 12)


# ---------------------------------------------------------------------------
# 3. 简洁严谨 FP32 SAC 网络与缓冲区（MLP / Short-Hist / RESeL-GRU）
# ---------------------------------------------------------------------------
class SquashedGaussianActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int = 8, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc2(F.relu(self.fc1(x))))
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, x: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(x)
        if deterministic:
            return torch.tanh(mu), torch.zeros((x.shape[0], 1), device=x.device)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        raw = dist.rsample()
        act = torch.tanh(raw)
        logp = (dist.log_prob(raw) - torch.log(1.0 - act.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return act, logp


class TwinQCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int = 8, hidden: int = 256) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


class FlatReplayBuffer:
    def __init__(self, capacity: int, feat_dim: int, act_dim: int = 8) -> None:
        self.cap = capacity
        self.obs = np.zeros((capacity, feat_dim), dtype=np.float32)
        self.nobs = np.zeros((capacity, feat_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, o: np.ndarray, a: np.ndarray, r: np.ndarray, no: np.ndarray, d: np.ndarray) -> None:
        n = o.shape[0]
        idx = (np.arange(n) + self.ptr) % self.cap
        self.obs[idx] = o
        self.act[idx] = a
        self.rew[idx, 0] = r
        self.nobs[idx] = no
        self.done[idx, 0] = d
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(device),
            torch.from_numpy(self.act[idx]).to(device),
            torch.from_numpy(self.rew[idx]).to(device),
            torch.from_numpy(self.nobs[idx]).to(device),
            torch.from_numpy(self.done[idx]).to(device),
        )


class RESeLGRUAgent(nn.Module):
    """NeurIPS 2024 RESeL (arXiv:2405.15384): 独立低 LR 上下文 GRU 编码器 + Burn-in 序列 SAC。"""

    def __init__(self, obs_dim: int = 27, act_dim: int = 8, gru_dim: int = 128, hidden: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gru_dim = gru_dim
        # 独立 Actor & Critic 上下文编码器（防梯度冲突，均按 RESeL 施用 0.2x 低学习率）
        self.actor_in = nn.Linear(obs_dim + act_dim, gru_dim)
        self.actor_gru = nn.GRU(gru_dim, gru_dim, batch_first=True)
        self.actor_head = SquashedGaussianActor(obs_dim + gru_dim, act_dim, hidden)

        self.critic_in = nn.Linear(obs_dim + act_dim, gru_dim)
        self.critic_gru = nn.GRU(gru_dim, gru_dim, batch_first=True)
        self.critic_head = TwinQCritic(obs_dim + gru_dim, act_dim, hidden)

    def encode_actor(self, obs_seq: torch.Tensor, pact_seq: torch.Tensor, h0: torch.Tensor | None = None):
        x = F.relu(self.actor_in(torch.cat([obs_seq, pact_seq], dim=-1)))
        out, hn = self.actor_gru(x, h0)
        return torch.cat([obs_seq, out], dim=-1), hn

    def encode_critic(self, obs_seq: torch.Tensor, pact_seq: torch.Tensor, h0: torch.Tensor | None = None):
        x = F.relu(self.critic_in(torch.cat([obs_seq, pact_seq], dim=-1)))
        out, hn = self.critic_gru(x, h0)
        return torch.cat([obs_seq, out], dim=-1), hn


class EpisodeSeqReplayBuffer:
    """整局序列回放池，支持 RESeL 截断序列 chunk=32 + burn_in=8。"""

    def __init__(self, max_episodes: int = 900) -> None:
        self.episodes: collections.deque[dict[str, np.ndarray]] = collections.deque(maxlen=max_episodes)

    def add_episode(self, ep: dict[str, np.ndarray]) -> None:
        if len(ep["rew"]) >= 4:
            self.episodes.append(ep)

    def __len__(self) -> int:
        return len(self.episodes)

    def sample_chunks(self, batch_size: int, chunk_len: int, device: torch.device) -> dict[str, torch.Tensor]:
        n_ep = len(self.episodes)
        obs = np.zeros((batch_size, chunk_len, 27), dtype=np.float32)
        pact = np.zeros((batch_size, chunk_len, 8), dtype=np.float32)
        act = np.zeros((batch_size, chunk_len, 8), dtype=np.float32)
        nobs = np.zeros((batch_size, chunk_len, 27), dtype=np.float32)
        rew = np.zeros((batch_size, chunk_len, 1), dtype=np.float32)
        done = np.zeros((batch_size, chunk_len, 1), dtype=np.float32)
        mask = np.zeros((batch_size, chunk_len, 1), dtype=np.float32)

        ep_indices = np.random.randint(0, n_ep, size=batch_size)
        for b, ei in enumerate(ep_indices):
            ep = self.episodes[ei]
            T = len(ep["rew"])
            if T <= chunk_len:
                s, L = 0, T
            else:
                s = int(np.random.randint(0, T - chunk_len + 1))
                L = chunk_len
            obs[b, :L] = ep["obs"][s : s + L]
            pact[b, :L] = ep["pact"][s : s + L]
            act[b, :L] = ep["act"][s : s + L]
            nobs[b, :L] = ep["nobs"][s : s + L]
            rew[b, :L, 0] = ep["rew"][s : s + L]
            done[b, :L, 0] = ep["done"][s : s + L]
            mask[b, :L, 0] = 1.0
        return {
            "obs": torch.from_numpy(obs).to(device),
            "pact": torch.from_numpy(pact).to(device),
            "act": torch.from_numpy(act).to(device),
            "nobs": torch.from_numpy(nobs).to(device),
            "rew": torch.from_numpy(rew).to(device),
            "done": torch.from_numpy(done).to(device),
            "mask": torch.from_numpy(mask).to(device),
        }


# ---------------------------------------------------------------------------
# 4. 统一训练与 CRN 64 局盲测评估
# ---------------------------------------------------------------------------
def build_eval_specs(seed: int, n_eval: int = 64) -> list[dict[str, Any]]:
    """严格互斥、跨全 6 臂 100% CRN 配对的评估回合清单（均衡覆盖 4 条腿 × 连续拐点）。"""
    rng = np.random.default_rng(900_000 + seed * 1000)
    specs = []
    for i in range(n_eval):
        specs.append(
            {
                "ep_key": f"ant_thermal|s{seed}|init{i}",
                "task": "Ant-v5-ThermalFuse",
                "train_seed": int(seed),
                "init_state_idx": int(i),
                "ep_seed": int(500_000 + seed * 10_000 + i),
                "fault_leg": int(i % 4),
                "tau_knee": float(rng.uniform(TAU_KNEE_MIN, TAU_KNEE_MAX)),
                "mass_scale": float(rng.uniform(0.80, 1.25)),
                "fric_scale": float(rng.uniform(0.70, 1.35)),
            }
        )
    return specs


def summarize_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    sr_primary = sum(1 for r in records if r["success"]) / n
    fuse_rate = sum(1 for r in records if r["any_fused"]) / n
    early_fuse = sum(1 for r in records if r["any_fused"] and r["fuse_step"] <= 50) / n
    late_fuse = sum(1 for r in records if r["any_fused"] and r["fuse_step"] > 50) / n
    fell_rate = sum(1 for r in records if r["fell"]) / n
    xs = [r["delta_x"] for r in records]
    rets = [r["ep_return"] for r in records]
    multi_thr = {
        f"sr_x{thr}m": round(sum(1 for r in records if (not r["any_fused"]) and (not r["fell"]) and r["delta_x"] >= thr) / n, 4)
        for thr in (8, 10, 12, 15, 18)
    }
    return {
        "n": n,
        "unique_init_states": len({r["init_state_idx"] for r in records}),
        "sr_primary": round(sr_primary, 4),
        "sr_primary_pct": round(sr_primary * 100.0, 2),
        "fuse_rate_pct": round(fuse_rate * 100.0, 2),
        "early_fuse_rate_pct": round(early_fuse * 100.0, 2),
        "late_fuse_rate_pct": round(late_fuse * 100.0, 2),
        "fell_rate_pct": round(fell_rate * 100.0, 2),
        "mean_delta_x": round(float(np.mean(xs)), 3),
        "std_delta_x": round(float(np.std(xs)), 3),
        "mean_return": round(float(np.mean(rets)), 2),
        "multi_threshold_sr": multi_thr,
    }


def train_and_eval_flat_arm(
    arm_name: str,
    total_steps: int,
    n_envs: int,
    seed: int,
    device: torch.device,
    eval_specs: list[dict[str, Any]],
    fmodel_bundle: tuple[NominalForwardModel, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    th.enforce_strict_fp32(seed + abs(hash(arm_name)) % 1000)
    oracle = arm_name == "oracle_sac"
    ucap = TAU_KNEE_MIN if arm_name == "veto1_uniform_cap_sac" else None
    use_latch = arm_name == "veto1_residual_latch_mlp_sac"
    hist_len = 16 if arm_name == "short_hist_mlp_sac" else 1

    envs = [AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=oracle, uniform_action_cap=ucap) for _ in range(n_envs)]
    obs_list = [e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)]
    cur_obs = np.stack(obs_list, axis=0)

    if use_latch:
        assert fmodel_bundle is not None
        tracker = ResidualLatchTracker(n_envs, *fmodel_bundle, device)
        feat_dim = 27 + 12
    elif hist_len > 1:
        hist_buf = np.zeros((n_envs, hist_len, 27 + 8), dtype=np.float32)
        hist_buf[:, -1, :27] = cur_obs
        feat_dim = hist_len * (27 + 8)
    else:
        feat_dim = cur_obs.shape[1]

    def get_feat() -> np.ndarray:
        if use_latch:
            return np.concatenate([cur_obs, tracker.features()], axis=-1)
        if hist_len > 1:
            return hist_buf.reshape(n_envs, -1).copy()
        return cur_obs.copy()

    hidden = 256
    actor = SquashedGaussianActor(feat_dim, 8, hidden).to(device)
    critic = TwinQCritic(feat_dim, 8, hidden).to(device)
    target_critic = TwinQCritic(feat_dim, 8, hidden).to(device)
    target_critic.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=5e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=5e-4)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=5e-4)
    target_entropy = -8.0

    rb = FlatReplayBuffer(min(total_steps + 2048, 350_000), feat_dim, 8)
    cur_feat = get_feat()
    ep_counter = 0
    steps_done = 0
    warmup_steps = 4000
    updates_per_iter = 2  # 16 env steps -> 2 batch-512 GPU updates (6x fewer kernel launches, high throughput)

    while steps_done < total_steps:
        if steps_done < warmup_steps:
            act = np.random.uniform(-0.5, 0.5, size=(n_envs, 8)).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _ = actor.sample(torch.from_numpy(cur_feat).to(device))
                act = a_t.cpu().numpy()

        next_obs_list = []
        rews = np.zeros(n_envs, dtype=np.float32)
        dones = np.zeros(n_envs, dtype=np.float32)
        raw_next_obs = np.zeros_like(cur_obs)
        reset_flags = [False] * n_envs

        for i, e in enumerate(envs):
            no, r, term, trunc, _info = e.step(act[i])
            raw_next_obs[i] = no
            rews[i] = r
            dones[i] = 1.0 if term else 0.0
            if term or trunc:
                reset_flags[i] = True

        # 先用真实 next_obs 计算特征再写入 buffer，再对已结束环境 reset
        if use_latch:
            tracker.update(cur_obs, act, raw_next_obs)
            next_feat = np.concatenate([raw_next_obs, tracker.features()], axis=-1)
        elif hist_len > 1:
            next_hist = np.roll(hist_buf, shift=-1, axis=1)
            next_hist[:, -1, :27] = raw_next_obs
            next_hist[:, -1, 27:] = act
            next_feat = next_hist.reshape(n_envs, -1).copy()
            hist_buf = next_hist
        else:
            next_feat = raw_next_obs.copy()

        rb.add_batch(cur_feat, act, rews, next_feat, dones)
        cur_obs = raw_next_obs

        for i, need_rst in enumerate(reset_flags):
            if need_rst:
                ep_counter += 1
                cur_obs[i], _ = envs[i].reset(seed=seed * 100_000 + ep_counter)
                if use_latch:
                    tracker.reset_one(i)
                elif hist_len > 1:
                    hist_buf[i] = 0.0
                    hist_buf[i, -1, :27] = cur_obs[i]

        cur_feat = get_feat()
        steps_done += n_envs

        if steps_done >= warmup_steps and rb.size >= 1024:
            for _ in range(updates_per_iter):
                bo, ba, br, bno, bd = rb.sample(512, device)
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    na, nlogp = actor.sample(bno)
                    tq1, tq2 = target_critic(bno, na)
                    tq = torch.min(tq1, tq2) - alpha * nlogp
                    y = br + 0.99 * (1.0 - bd) * tq
                q1, q2 = critic(bo, ba)
                loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                opt_c.zero_grad()
                loss_c.backward()
                opt_c.step()

                pa, plogp = actor.sample(bo)
                pq1, pq2 = critic(bo, pa)
                loss_a = (alpha * plogp - torch.min(pq1, pq2)).mean()
                opt_a.zero_grad()
                loss_a.backward()
                opt_a.step()

                loss_alpha = -(log_alpha * (plogp.detach() + target_entropy)).mean()
                opt_alpha.zero_grad()
                loss_alpha.backward()
                opt_alpha.step()

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)

    for e in envs:
        e.close()

    # 严格 CRN 64 局确定性盲测
    eval_env = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=oracle, uniform_action_cap=ucap)
    eval_tracker = ResidualLatchTracker(1, *fmodel_bundle, device) if use_latch else None
    actor.eval()
    records = []
    for sp in eval_specs:
        obs, _ = eval_env.reset(
            seed=sp["ep_seed"],
            options={
                "fault_leg": sp["fault_leg"],
                "tau_knee": sp["tau_knee"],
                "mass_scale": sp["mass_scale"],
                "fric_scale": sp["fric_scale"],
            },
        )
        if use_latch:
            eval_tracker.reset_all()
        if hist_len > 1:
            ehist = np.zeros((1, hist_len, 35), dtype=np.float32)
            ehist[0, -1, :27] = obs
        ep_ret = 0.0
        info = {}
        for _t in range(MAX_STEPS):
            if use_latch:
                feat = np.concatenate([obs[None, :], eval_tracker.features()], axis=-1)
            elif hist_len > 1:
                feat = ehist.reshape(1, -1)
            else:
                feat = obs[None, :]
            with torch.no_grad():
                a_t, _ = actor.sample(torch.from_numpy(feat).to(device), deterministic=True)
                a = a_t.cpu().numpy()[0]
            nobs, r, term, trunc, info = eval_env.step(a)
            ep_ret += r
            if use_latch:
                eval_tracker.update(obs[None, :], a[None, :], nobs[None, :])
            elif hist_len > 1:
                ehist = np.roll(ehist, shift=-1, axis=1)
                ehist[0, -1, :27] = nobs
                ehist[0, -1, 27:] = a
            obs = nobs
            if term or trunc:
                break
        records.append(
            {
                **sp,
                "ep_return": round(float(ep_ret), 3),
                "delta_x": round(float(info.get("delta_x", 0.0)), 4),
                "any_fused": bool(info.get("any_fused", False)),
                "fuse_step": int(info.get("fuse_step", -1)),
                "fell": bool(info.get("fell", False)),
                "success": bool(info.get("success_primary", False)),
            }
        )
    eval_env.close()

    summary = summarize_eval_records(records)
    elapsed = time.time() - t0
    print(
        f"[{arm_name:28s}] elapsed={elapsed:5.1f}s | SR@{PRIMARY_X_TARGET:.0f}m={summary['sr_primary_pct']:5.1f}% "
        f"| Fuse={summary['fuse_rate_pct']:5.1f}% (early={summary['early_fuse_rate_pct']:4.1f}%, late={summary['late_fuse_rate_pct']:4.1f}%) "
        f"| dx={summary['mean_delta_x']:5.2f}m | Ret={summary['mean_return']:6.1f}",
        flush=True,
    )
    return {"arm": arm_name, "elapsed_sec": round(elapsed, 2), "summary": summary, "records": records}


def train_and_eval_resel_gru(
    total_steps: int,
    n_envs: int,
    seed: int,
    device: torch.device,
    eval_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """NeurIPS 2024 RESeL (2405.15384): Context-Encoder 0.2x 低学习率 + Burn-in=8 Chunk=32 序列 GRU-SAC。"""
    t0 = time.time()
    th.enforce_strict_fp32(seed + 555)
    envs = [AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=False) for _ in range(n_envs)]
    cur_obs = np.stack([e.reset(seed=seed * 2000 + i)[0] for i, e in enumerate(envs)], axis=0)
    prev_act = np.zeros((n_envs, 8), dtype=np.float32)

    agent = RESeLGRUAgent(27, 8, gru_dim=128, hidden=256).to(device)
    target_agent = RESeLGRUAgent(27, 8, gru_dim=128, hidden=256).to(device)
    target_agent.load_state_dict(agent.state_dict())

    # RESeL 核心机制：Context Encoder (GRU + input proj) 使用 0.2x 低学习率 (1e-4 vs 5e-4)
    opt_a = torch.optim.Adam(
        [
            {"params": list(agent.actor_in.parameters()) + list(agent.actor_gru.parameters()), "lr": 1e-4},
            {"params": list(agent.actor_head.parameters()), "lr": 5e-4},
        ]
    )
    opt_c = torch.optim.Adam(
        [
            {"params": list(agent.critic_in.parameters()) + list(agent.critic_gru.parameters()), "lr": 1e-4},
            {"params": list(agent.critic_head.parameters()), "lr": 5e-4},
        ]
    )
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=5e-4)
    target_entropy = -8.0

    rb = EpisodeSeqReplayBuffer(max_episodes=900)
    ep_bufs = [{"obs": [], "pact": [], "act": [], "nobs": [], "rew": [], "done": []} for _ in range(n_envs)]
    h_actor = torch.zeros((1, n_envs, 128), dtype=torch.float32, device=device)

    steps_done = 0
    ep_counter = 0
    warmup_steps = 4000
    chunk_len = 32
    burn_in = 8

    while steps_done < total_steps:
        with torch.no_grad():
            o_t = torch.from_numpy(cur_obs).to(device).unsqueeze(1)
            pa_t = torch.from_numpy(prev_act).to(device).unsqueeze(1)
            feat, h_next = agent.encode_actor(o_t, pa_t, h_actor)
            if steps_done < warmup_steps:
                act = np.random.uniform(-0.5, 0.5, size=(n_envs, 8)).astype(np.float32)
            else:
                a_t, _ = agent.actor_head.sample(feat.squeeze(1))
                act = a_t.cpu().numpy()
            h_actor = h_next

        next_obs = np.zeros_like(cur_obs)
        for i, e in enumerate(envs):
            no, r, term, trunc, _info = e.step(act[i])
            ep_bufs[i]["obs"].append(cur_obs[i].copy())
            ep_bufs[i]["pact"].append(prev_act[i].copy())
            ep_bufs[i]["act"].append(act[i].copy())
            ep_bufs[i]["nobs"].append(no.copy())
            ep_bufs[i]["rew"].append(float(r))
            ep_bufs[i]["done"].append(1.0 if term else 0.0)
            if term or trunc:
                rb.add_episode({k: np.asarray(v, dtype=np.float32) for k, v in ep_bufs[i].items()})
                ep_bufs[i] = {"obs": [], "pact": [], "act": [], "nobs": [], "rew": [], "done": []}
                ep_counter += 1
                next_obs[i], _ = e.reset(seed=seed * 200_000 + ep_counter)
                prev_act[i] = 0.0
                h_actor[:, i, :] = 0.0
            else:
                next_obs[i] = no
                prev_act[i] = act[i]

        cur_obs = next_obs
        steps_done += n_envs

        if steps_done >= warmup_steps and len(rb) >= 24:
            for _ in range(1):  # 序列 chunk=32 x batch=64 = 2048 transitions/update
                b = rb.sample_chunks(64, chunk_len, device)
                alpha = log_alpha.exp().detach()
                B, L, _ = b["obs"].shape
                m = b["mask"][:, burn_in:, :]  # burn-in 掩码
                m_sum = torch.clamp(m.sum(), min=1.0)

                with torch.no_grad():
                    # 下一时刻序列: (nobs, act)
                    nf_a, _ = agent.encode_actor(b["nobs"], b["act"])
                    nf_c, _ = target_agent.encode_critic(b["nobs"], b["act"])
                    na, nlogp = agent.actor_head.sample(nf_a.reshape(B * L, -1))
                    tq1, tq2 = target_agent.critic_head(nf_c.reshape(B * L, -1), na)
                    tq = (torch.min(tq1, tq2) - alpha * nlogp).reshape(B, L, 1)
                    y = b["rew"] + 0.99 * (1.0 - b["done"]) * tq

                cf, _ = agent.encode_critic(b["obs"], b["pact"])
                q1, q2 = agent.critic_head(cf.reshape(B * L, -1), b["act"].reshape(B * L, -1))
                q1 = q1.reshape(B, L, 1)
                q2 = q2.reshape(B, L, 1)
                loss_c = (((q1 - y).pow(2) + (q2 - y).pow(2))[:, burn_in:, :] * m).sum() / m_sum
                opt_c.zero_grad()
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 5.0)
                opt_c.step()

                af, _ = agent.encode_actor(b["obs"], b["pact"])
                pa, plogp = agent.actor_head.sample(af.reshape(B * L, -1))
                with torch.no_grad():
                    cf_det, _ = agent.encode_critic(b["obs"], b["pact"])
                pq1, pq2 = agent.critic_head(cf_det.detach().reshape(B * L, -1), pa)
                loss_a_all = (alpha * plogp - torch.min(pq1, pq2)).reshape(B, L, 1)
                loss_a = (loss_a_all[:, burn_in:, :] * m).sum() / m_sum
                opt_a.zero_grad()
                loss_a.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 5.0)
                opt_a.step()

                plogp_seq = plogp.detach().reshape(B, L, 1)[:, burn_in:, :]
                loss_alpha = (-(log_alpha * (plogp_seq + target_entropy)) * m).sum() / m_sum
                opt_alpha.zero_grad()
                loss_alpha.backward()
                opt_alpha.step()

                with torch.no_grad():
                    for p, tp in zip(agent.parameters(), target_agent.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)

    for e in envs:
        e.close()

    # 严格 CRN 64 局确定性盲测
    eval_env = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=False)
    agent.eval()
    records = []
    for sp in eval_specs:
        obs, _ = eval_env.reset(
            seed=sp["ep_seed"],
            options={
                "fault_leg": sp["fault_leg"],
                "tau_knee": sp["tau_knee"],
                "mass_scale": sp["mass_scale"],
                "fric_scale": sp["fric_scale"],
            },
        )
        pact = np.zeros(8, dtype=np.float32)
        h = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
        ep_ret = 0.0
        info = {}
        for _t in range(MAX_STEPS):
            with torch.no_grad():
                o_t = torch.from_numpy(obs).to(device).view(1, 1, -1)
                pa_t = torch.from_numpy(pact).to(device).view(1, 1, -1)
                feat, h = agent.encode_actor(o_t, pa_t, h)
                a_t, _ = agent.actor_head.sample(feat.squeeze(1), deterministic=True)
                a = a_t.cpu().numpy()[0]
            nobs, r, term, trunc, info = eval_env.step(a)
            ep_ret += r
            obs = nobs
            pact = a
            if term or trunc:
                break
        records.append(
            {
                **sp,
                "ep_return": round(float(ep_ret), 3),
                "delta_x": round(float(info.get("delta_x", 0.0)), 4),
                "any_fused": bool(info.get("any_fused", False)),
                "fuse_step": int(info.get("fuse_step", -1)),
                "fell": bool(info.get("fell", False)),
                "success": bool(info.get("success_primary", False)),
            }
        )
    eval_env.close()

    summary = summarize_eval_records(records)
    elapsed = time.time() - t0
    print(
        f"[{'resel_gru_sac':28s}] elapsed={elapsed:5.1f}s | SR@{PRIMARY_X_TARGET:.0f}m={summary['sr_primary_pct']:5.1f}% "
        f"| Fuse={summary['fuse_rate_pct']:5.1f}% (early={summary['early_fuse_rate_pct']:4.1f}%, late={summary['late_fuse_rate_pct']:4.1f}%) "
        f"| dx={summary['mean_delta_x']:5.2f}m | Ret={summary['mean_return']:6.1f}",
        flush=True,
    )
    return {"arm": "resel_gru_sac", "elapsed_sec": round(elapsed, 2), "summary": summary, "records": records}


def run_smoke_physics() -> dict[str, Any]:
    """上卡前 10s 硬断言：严格核验 t=0 零泄漏、安全区逐位全等、过载熔断触发与五键臂对齐。"""
    env = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=False)
    obs_by_regime = {}
    safe_step_obs = {}
    for leg in range(4):
        for tk in (0.25, 0.65):
            o0, _ = env.reset(seed=12345, options={"fault_leg": leg, "tau_knee": tk, "mass_scale": 1.0, "fric_scale": 1.0})
            key = f"leg{leg}_tk{tk:.2f}"
            obs_by_regime[key] = o0
            # 再走一步安全区动作 |a|=0.20 <= 0.25，验证安全区物理逐位全等（零泄漏！）
            o1, _, _, _, _ = env.step(np.full(8, 0.20, dtype=np.float32))
            safe_step_obs[key] = o1

    t0_chk = th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name="t=0")
    safe_chk = th.assert_zero_t0_leakage(safe_step_obs, atol=1e-6, window_name="t=1_safe_zone(|a|=0.20)")

    # 验证全油门 3 步必触发熔断
    env.reset(seed=12345, options={"fault_leg": 0, "tau_knee": 0.30, "mass_scale": 1.0, "fric_scale": 1.0})
    fused_at = -1
    for step_i in range(1, 10):
        _, _, _, _, inf = env.step(np.full(8, 1.0, dtype=np.float32))
        if inf["any_fused"]:
            fused_at = step_i
            break
    assert 1 <= fused_at <= 6, f"Expected fast fuse under full overload, got fused_at={fused_at}"

    # 机器真实从 env 实例读取五键做 assert_arm_parity
    blind_arms = ["veto1_uniform_cap_sac", "blind_dr_sac", "veto1_residual_latch_mlp_sac", "short_hist_mlp_sac", "resel_gru_sac"]
    arm_configs = {}
    for name in blind_arms:
        e_tmp = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=False)
        arm_configs[name] = {
            "action_dim": int(e_tmp.action_space.shape[0]),
            "obs_dim": int(e_tmp.observation_space.shape[0]),
            "max_steps": int(e_tmp.max_steps),
            "action_limit": float(e_tmp.action_space.high[0]),
            "control_hz": int(e_tmp.control_hz),
        }
        e_tmp.close()
    par_chk = th.assert_arm_parity(arm_configs)
    env.close()

    res = {"t0_check": t0_chk, "safe_zone_check": safe_chk, "full_overload_fused_at_step": fused_at, "arm_parity": par_chk}
    print("SMOKE_PHYSICS_PASS:", json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-physics", action="store_true")
    ap.add_argument("--total-steps", type=int, default=250_000)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=str, default="gate0_ant3d_self_censoring_probe_v5.json")
    args = ap.parse_args()

    smoke = run_smoke_physics()
    if args.smoke_physics:
        return 0

    fp_info = th.enforce_strict_fp32(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NV2-07 Stage-0a Probe v3 (Hardware Fault-Shutdown) | device={device} ({fp_info['gpu_name']}) | steps={args.total_steps} | n_envs={args.n_envs} ===", flush=True)

    eval_specs = build_eval_specs(args.seed, args.n_eval)
    fmodel_bundle = train_nominal_forward_model(device, args.seed)

    results = {}
    results["oracle_sac"] = train_and_eval_flat_arm("oracle_sac", args.total_steps, args.n_envs, args.seed, device, eval_specs, fmodel_bundle)
    if results["oracle_sac"]["summary"]["sr_primary"] < 0.60:
        print("EARLY_STOP_ORACLE_FLOOR: oracle_sr < 0.60, skipping remaining 5 arms to save GPU!", flush=True)
        th.atomic_write_json_no_bom(args.out_json, {"early_stop": "ORACLE_FLOOR", "oracle": results["oracle_sac"]["summary"], "smoke_physics": smoke})
        return 0

    results["veto1_uniform_cap_sac"] = train_and_eval_flat_arm("veto1_uniform_cap_sac", args.total_steps, args.n_envs, args.seed, device, eval_specs, fmodel_bundle)
    if results["oracle_sac"]["summary"]["sr_primary"] - results["veto1_uniform_cap_sac"]["summary"]["sr_primary"] < 0.15:
        print("EARLY_STOP_UNIFORM_CAP_SOLVED: uniform cap within 15pp of oracle (NV5-06 guard), skipping remaining 4 arms!", flush=True)
        th.atomic_write_json_no_bom(
            args.out_json,
            {
                "early_stop": "UNIFORM_CAP_SOLVED",
                "oracle": results["oracle_sac"]["summary"],
                "veto1_uniform_cap_sac": results["veto1_uniform_cap_sac"]["summary"],
                "smoke_physics": smoke,
            },
        )
        return 0

    for arm in ["blind_dr_sac", "veto1_residual_latch_mlp_sac", "short_hist_mlp_sac"]:
        results[arm] = train_and_eval_flat_arm(arm, args.total_steps, args.n_envs, args.seed, device, eval_specs, fmodel_bundle)
    results["resel_gru_sac"] = train_and_eval_resel_gru(args.total_steps, args.n_envs, args.seed, device, eval_specs)

    oracle_sr = results["oracle_sac"]["summary"]["sr_primary"]
    base_srs = {k: v["summary"]["sr_primary"] for k, v in results.items() if k != "oracle_sac"}
    gate0 = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=base_srs,
        probe_seeds=[args.seed],
        tier1_holdout_seeds=[101, 202, 303],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
    )
    print("\n=== GATE-0 VERDICT ===", flush=True)
    print(json.dumps(gate0, ensure_ascii=False, indent=2), flush=True)

    payload = {
        "experiment": "NV2-07_Stage0a_Ant3D_SelfCensoring_ThermalFuse",
        "hardware": fp_info,
        "config": {
            "env": "Ant-v5(use_contact_forces=False,max_episode_steps=500)",
            "total_steps": args.total_steps,
            "n_envs": args.n_envs,
            "n_eval": args.n_eval,
            "probe_seed": args.seed,
            "tau_knee_range": [TAU_KNEE_MIN, TAU_KNEE_MAX],
            "sat_slope": SAT_SLOPE,
            "lptn_c1": LPTN_C1,
            "lptn_c2": LPTN_C2,
            "t_fuse": T_FUSE,
            "fuse_penalty": FUSE_PENALTY,
            "vel_noise_std": VEL_NOISE_STD,
            "primary_x_target": PRIMARY_X_TARGET,
        },
        "smoke_physics": smoke,
        "gate0_receipt": gate0,
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in results.items()},
        "episodes": {k: v["records"] for k, v in results.items()},
    }
    sha = th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"SAVED {args.out_json} | sha256={sha[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
