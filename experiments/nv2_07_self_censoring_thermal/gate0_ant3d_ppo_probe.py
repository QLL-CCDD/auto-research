#!/usr/bin/env python3
"""
NV2-07 Stage-0a Gate-0 3D 强基线缺口探针 (高速 16 进程 AsyncVectorEnv + 3M 步收敛平台期 FP32 PPO):
Self-Censoring POMDP (Avoidance-Induced Amnesia under Irreversible Actuator Thermal Fuse)
100% 原生公开 3D Gymnasium MuJoCo `Ant-v5` (include_cfrc_ext_in_observation=False, max_episode_steps=500, 零改 XML).

同卡 RTX 5090 严格 FP32 (allow_tf32=False) 对比 6 个反稻草人臂 (每臂 3,000,000 env steps, 彻底收敛至平台期):
  1. oracle_ppo                  : 特权观测 [fault_leg_onehot(4), tau_knee(1), leg_temp(4)] (验证天花板 >= 80%)
  2. veto1_uniform_cap_ppo       : Veto-1 无传感器全关节统一安全削峰 |a| <= 0.25 (铭记 NV5-06 墓碑)
  3. blind_dr_ppo                : 标准无记忆 Domain-Randomization PPO
  4. veto1_residual_latch_ppo    : Veto-1 标称前向动力学残差 + 10 行零衰减硬锁存与拐点上下界追踪器 + PPO
  5. short_hist_mlp_ppo          : H=16 步短窗历史滑窗 MLP-PPO (对标 RMA / 2610.23849, 检验自致失忆)
  6. gru_ppo_bptt                : 满配长序列 BPTT (seq_len=64) 循环 GRU-PPO (检验 500 步规避期隐态冲刷与后期熔断)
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

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent / "experiments" / "common", Path("/tmp/nv2_07_probe")):
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness as th


# ---------------------------------------------------------------------------
# 1. 100% 原生 3D Ant-v5 + 机电软饱和拐点 & 一阶 LPTN 不可逆过温急停包装器
# ---------------------------------------------------------------------------
LEG_JOINTS = [(0, 1), (2, 3), (4, 5), (6, 7)]
TAU_KNEE_MIN = 0.25
TAU_KNEE_MAX = 0.65
SAT_SLOPE = 0.25
LPTN_C1 = 16.0
LPTN_C2 = 0.08       # 真实强制风冷一阶散热 (时间常数 12.5s: 允许单次安全微探冷却, 持续/失忆过载 3 步即熔断)
T_FUSE = 1.0
FUSE_PENALTY = 40.0  # 硬件过温急停事故罚分 (全臂严格一致)
VEL_NOISE_STD = 0.03
MAX_STEPS = 500
PRIMARY_X_TARGET = 15.0


class AntSelfCensoringThermalEnv(gym.Wrapper):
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
            healthy_reward=0.2,      # 温和生存分防翻倒, 又绝不鼓励站桩 (500*0.2=100 << 跑 25m 拿 500+)
            ctrl_cost_weight=0.05,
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
        self.priv_dim = 4 + 1 + 4
        obs_dim = self.base_obs_dim + (self.priv_dim if self.oracle_mode else 0)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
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
        info.update({"fault_leg": self.fault_leg, "tau_knee": self.tau_knee, "any_fused": False, "fuse_step": -1})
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
                        self.joint_temp[j] = max(0.0, self.joint_temp[j] - LPTN_C2 * self.joint_temp[j] * self.dt)

        raw_obs, reward, raw_terminated, truncated, info = self.env.step(u_cmd.astype(np.float32))
        if newly_fused:
            reward = float(reward) - FUSE_PENALTY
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


def make_env_fn(oracle_mode: bool, uniform_cap: float | None, seed: int):
    def _thunk():
        e = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=oracle_mode, uniform_action_cap=uniform_cap)
        e.reset(seed=seed)
        return e
    return _thunk


# ---------------------------------------------------------------------------
# 2. Veto-1 标称前向动力学模型 + 零衰减残差硬锁存追踪器
# ---------------------------------------------------------------------------
class NominalForwardModel(nn.Module):
    def __init__(self, obs_dim: int = 27, act_dim: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 14),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


def train_nominal_forward_model(device: torch.device, seed: int = 0) -> tuple[NominalForwardModel, np.ndarray, np.ndarray]:
    t0 = time.time()
    rng = np.random.default_rng(seed + 7777)
    env = AntSelfCensoringThermalEnv(healthy_nominal_only=True)
    n_samples = 45_000
    obs_buf = np.zeros((n_samples, 27), dtype=np.float32)
    act_buf = np.zeros((n_samples, 8), dtype=np.float32)
    nqv_buf = np.zeros((n_samples, 14), dtype=np.float32)
    obs, _ = env.reset(seed=int(rng.integers(0, 10**8)))
    for i in range(n_samples):
        a = rng.uniform(-1.0, 1.0, size=8).astype(np.float32) if (i // 50) % 2 == 0 else np.clip(rng.normal(0.0, 0.55, size=8), -1.0, 1.0).astype(np.float32)
        nobs, _, term, trunc, _ = env.step(a)
        obs_buf[i], act_buf[i], nqv_buf[i] = obs, a, nobs[13:27]
        obs = env.reset(seed=int(rng.integers(0, 10**8)))[0] if (term or trunc) else nobs
    env.close()

    split = int(0.85 * n_samples)
    model = NominalForwardModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_obs, x_act, y_qv = torch.from_numpy(obs_buf[:split]).to(device), torch.from_numpy(act_buf[:split]).to(device), torch.from_numpy(nqv_buf[:split]).to(device)
    for _ in range(18):
        perm = torch.randperm(split, device=device)
        for s in range(0, split, 512):
            idx = perm[s : s + 512]
            loss = F.mse_loss(model(x_obs[idx], x_act[idx]), y_qv[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        val_pred = model(torch.from_numpy(obs_buf[split:]).to(device), torch.from_numpy(act_buf[split:]).to(device)).cpu().numpy()
    joint_err = np.abs(nqv_buf[split:, 6:14] - val_pred[:, 6:14])
    mu = joint_err.mean(axis=0).astype(np.float32)
    sd = np.maximum(joint_err.std(axis=0), 1e-3).astype(np.float32)
    print(f"[Veto-1 ForwardModel] trained in {time.time()-t0:.1f}s | val_err_mean={mu.mean():.4f} std={sd.mean():.4f}", flush=True)
    return model, mu, sd


class ResidualLatchTracker:
    def __init__(self, n_envs: int, fmodel: NominalForwardModel, mu: np.ndarray, sd: np.ndarray, device: torch.device) -> None:
        self.n_envs, self.fmodel, self.mu, self.sd, self.device = n_envs, fmodel, mu, sd, device
        self.reset_all()

    def reset_all(self) -> None:
        self.latch = np.zeros((self.n_envs, 4), dtype=np.float32)
        self.est_upper = np.ones((self.n_envs, 4), dtype=np.float32)
        self.safe_lower = np.zeros((self.n_envs, 4), dtype=np.float32)

    def reset_mask(self, done_mask: np.ndarray) -> None:
        self.latch[done_mask] = 0.0
        self.est_upper[done_mask] = 1.0
        self.safe_lower[done_mask] = 0.0

    def update(self, prev_obs: np.ndarray, act: np.ndarray, next_obs: np.ndarray) -> None:
        with torch.no_grad():
            pred_qv = self.fmodel(torch.from_numpy(prev_obs).to(self.device), torch.from_numpy(act).to(self.device)).cpu().numpy()[:, 6:14]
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
        return np.concatenate([self.latch, self.est_upper, self.safe_lower], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. 严格 FP32 RunningNorm + MLP-PPO & GRU-PPO (遵循 G33 .sum() 联合 logprob/approx_kl)
# ---------------------------------------------------------------------------
class RunningMeanStd:
    def __init__(self, shape: int) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        b_mean = np.mean(x, axis=0)
        b_var = np.var(x, axis=0)
        b_cnt = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean = self.mean + delta * b_cnt / tot
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        self.var = (m_a + m_b + (delta**2) * self.count * b_cnt / tot) / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


def ortho_init(layer: nn.Module, std: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, 0.0)
    return layer


class MLPActorCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int = 8, hidden: int = 256) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            ortho_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, act_dim), 0.01),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5, dtype=torch.float32))
        self.critic = nn.Sequential(
            ortho_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, 1), 1.0),
        )

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None, deterministic: bool = False):
        mu = torch.tanh(self.actor(x))
        std = torch.clamp(self.log_std, -3.0, 0.5).exp().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = mu if deterministic else dist.sample()
        # 严格遵守 G33: .sum(-1) 联合 logprob
        logp = dist.log_prob(action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(x).squeeze(-1)
        return action, logp, ent, val


class GRUActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 27, act_dim: int = 8, gru_dim: int = 128, hidden: int = 256) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(ortho_init(nn.Linear(obs_dim + act_dim, gru_dim)), nn.Tanh())
        self.gru = nn.GRU(gru_dim, gru_dim, batch_first=False)
        for name, p in self.gru.named_parameters():
            if "bias" in name:
                nn.init.constant_(p, 0.0)
            elif "weight" in name:
                nn.init.orthogonal_(p, 1.0)
        self.actor = nn.Sequential(
            ortho_init(nn.Linear(obs_dim + gru_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, act_dim), 0.01),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5, dtype=torch.float32))
        self.critic = nn.Sequential(
            ortho_init(nn.Linear(obs_dim + gru_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, 1), 1.0),
        )

    def forward_seq(self, obs_seq: torch.Tensor, pact_seq: torch.Tensor, h0: torch.Tensor, dones_seq: torch.Tensor):
        # obs_seq: (T, B, obs_dim), dones_seq: (T, B) indicating episode reset BEFORE step t
        T, B, _ = obs_seq.shape
        x = self.in_proj(torch.cat([obs_seq, pact_seq], dim=-1))
        outs = []
        h = h0
        for t in range(T):
            mask = (1.0 - dones_seq[t]).view(1, B, 1)
            h = h * mask
            o_t, h = self.gru(x[t : t + 1], h)
            outs.append(o_t)
        gru_out = torch.cat(outs, dim=0)  # (T, B, gru_dim)
        feat = torch.cat([obs_seq, gru_out], dim=-1)
        return feat, h

    def get_action_and_value_from_feat(self, feat: torch.Tensor, action: torch.Tensor | None = None, deterministic: bool = False):
        mu = torch.tanh(self.actor(feat))
        std = torch.clamp(self.log_std, -3.0, 0.5).exp().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = mu if deterministic else dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(feat).squeeze(-1)
        return action, logp, ent, val


# ---------------------------------------------------------------------------
# 4. CRN 64 局评估与统计
# ---------------------------------------------------------------------------
def build_eval_specs(seed: int, n_eval: int = 64) -> list[dict[str, Any]]:
    rng = np.random.default_rng(900_000 + seed * 1000)
    return [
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
        for i in range(n_eval)
    ]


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
        for thr in (8, 10, 12, 15, 18, 22)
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


def train_and_eval_ppo_flat(
    arm_name: str,
    total_steps: int,
    n_envs: int,
    seed: int,
    device: torch.device,
    eval_specs: list[dict[str, Any]],
    fmodel_bundle: tuple[NominalForwardModel, np.ndarray, np.ndarray] | None = None,
    lr: float = 3e-4,
) -> dict[str, Any]:
    t0 = time.time()
    th.enforce_strict_fp32(seed + abs(hash(arm_name)) % 1000)
    oracle = arm_name == "oracle_ppo"
    ucap = TAU_KNEE_MIN if arm_name == "veto1_uniform_cap_ppo" else None
    use_latch = arm_name == "veto1_residual_latch_ppo"
    hist_len = 16 if arm_name == "short_hist_mlp_ppo" else 1

    vec_env = gym.vector.AsyncVectorEnv(
        [make_env_fn(oracle, ucap, seed * 1000 + i) for i in range(n_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs, _ = vec_env.reset(seed=seed)
    obs = np.asarray(obs, dtype=np.float32)

    if use_latch:
        assert fmodel_bundle is not None
        tracker = ResidualLatchTracker(n_envs, *fmodel_bundle, device)
        feat_dim = 27 + 12
    elif hist_len > 1:
        hist_buf = np.zeros((n_envs, hist_len, 27 + 8), dtype=np.float32)
        hist_buf[:, -1, :27] = obs
        feat_dim = hist_len * 35
    else:
        feat_dim = obs.shape[1]

    rms = RunningMeanStd(feat_dim)

    def get_feat(raw_o: np.ndarray) -> np.ndarray:
        if use_latch:
            return np.concatenate([raw_o, tracker.features()], axis=-1)
        if hist_len > 1:
            return hist_buf.reshape(n_envs, -1).copy()
        return raw_o.copy()

    model = MLPActorCritic(feat_dim, 8, hidden=256).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    rollout_steps = 256
    batch_size = rollout_steps * n_envs  # 4096
    n_updates = max(1, total_steps // batch_size)
    minibatch_size = 512

    b_feat = torch.zeros((rollout_steps, n_envs, feat_dim), dtype=torch.float32, device=device)
    b_act = torch.zeros((rollout_steps, n_envs, 8), dtype=torch.float32, device=device)
    b_logp = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    b_rew = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    b_done = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    b_val = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)

    cur_done = np.zeros(n_envs, dtype=np.float32)
    for upd in range(n_updates):
        frac = 1.0 - upd / n_updates
        opt.param_groups[0]["lr"] = lr * max(0.1, frac)

        for t in range(rollout_steps):
            raw_f = get_feat(obs)
            rms.update(raw_f)
            norm_f = rms.normalize(raw_f)
            f_t = torch.from_numpy(norm_f).to(device)
            b_feat[t] = f_t
            b_done[t] = torch.from_numpy(cur_done).to(device)

            with torch.no_grad():
                a_t, lp_t, _, v_t = model.get_action_and_value(f_t)
            act_np = a_t.cpu().numpy()
            act_clip = np.clip(act_np, -1.0, 1.0)
            b_act[t] = a_t
            b_logp[t] = lp_t
            b_val[t] = v_t

            nobs, rew, term, trunc, infos = vec_env.step(act_clip)
            nobs = np.asarray(nobs, dtype=np.float32)
            done_any = np.logical_or(term, trunc)

            # SAME_STEP autoreset: 终局真实 obs 在 infos["final_obs"] 中，先用它更新再对 done 环境清零
            if use_latch:
                real_nobs = nobs.copy()
                if "final_obs" in infos:
                    fobs = infos["final_obs"]
                    for i in range(n_envs):
                        if done_any[i] and fobs[i] is not None:
                            real_nobs[i] = fobs[i]
                tracker.update(obs, act_clip, real_nobs)
                if np.any(done_any):
                    tracker.reset_mask(done_any)
            elif hist_len > 1:
                hist_buf = np.roll(hist_buf, shift=-1, axis=1)
                hist_buf[:, -1, :27] = nobs
                hist_buf[:, -1, 27:] = act_clip
                if np.any(done_any):
                    hist_buf[done_any] = 0.0
                    hist_buf[done_any, -1, :27] = nobs[done_any]

            b_rew[t] = torch.from_numpy(np.asarray(rew, dtype=np.float32)).to(device)
            obs = nobs
            cur_done = done_any.astype(np.float32)

        with torch.no_grad():
            last_f = torch.from_numpy(rms.normalize(get_feat(obs))).to(device)
            _, _, _, next_val = model.get_action_and_value(last_f)
            adv = torch.zeros_like(b_rew)
            last_gae = torch.zeros(n_envs, dtype=torch.float32, device=device)
            for t in reversed(range(rollout_steps)):
                if t == rollout_steps - 1:
                    next_nonterm = 1.0 - torch.from_numpy(cur_done).to(device)
                    nv = next_val
                else:
                    next_nonterm = 1.0 - b_done[t + 1]
                    nv = b_val[t + 1]
                delta = b_rew[t] + 0.99 * nv * next_nonterm - b_val[t]
                last_gae = delta + 0.99 * 0.95 * next_nonterm * last_gae
                adv[t] = last_gae
            ret = adv + b_val

        flat_f = b_feat.reshape(-1, feat_dim)
        flat_a = b_act.reshape(-1, 8)
        flat_lp = b_logp.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_ret = ret.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        stop_kl = False
        for _ep in range(8):
            perm = torch.randperm(batch_size, device=device)
            for s in range(0, batch_size, minibatch_size):
                idx = perm[s : s + minibatch_size]
                _, new_lp, ent, new_v = model.get_action_and_value(flat_f[idx], flat_a[idx])
                logratio = new_lp - flat_lp[idx]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean().item()
                if approx_kl > 0.04:  # G33 target_kl 硬刹车
                    stop_kl = True
                    break
                pg1 = -flat_adv[idx] * ratio
                pg2 = -flat_adv[idx] * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * F.mse_loss(new_v, flat_ret[idx])
                loss = pg_loss + 0.5 * v_loss - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            if stop_kl:
                break

    vec_env.close()

    # CRN 64 局确定性盲测
    eval_env = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=oracle, uniform_action_cap=ucap)
    eval_tracker = ResidualLatchTracker(1, *fmodel_bundle, device) if use_latch else None
    model.eval()
    records = []
    for sp in eval_specs:
        o, _ = eval_env.reset(
            seed=sp["ep_seed"],
            options={
                "fault_leg": sp["fault_leg"], "tau_knee": sp["tau_knee"],
                "mass_scale": sp["mass_scale"], "fric_scale": sp["fric_scale"],
            },
        )
        if use_latch:
            eval_tracker.reset_all()
        if hist_len > 1:
            ehist = np.zeros((1, hist_len, 35), dtype=np.float32)
            ehist[0, -1, :27] = o
        ep_ret = 0.0
        info = {}
        for _t in range(MAX_STEPS):
            raw_f = np.concatenate([o[None, :], eval_tracker.features()], axis=-1) if use_latch else (ehist.reshape(1, -1) if hist_len > 1 else o[None, :])
            norm_f = rms.normalize(raw_f)
            with torch.no_grad():
                a_t, _, _, _ = model.get_action_and_value(torch.from_numpy(norm_f).to(device), deterministic=True)
                a = np.clip(a_t.cpu().numpy()[0], -1.0, 1.0)
            no, r, term, trunc, info = eval_env.step(a)
            ep_ret += r
            if use_latch:
                eval_tracker.update(o[None, :], a[None, :], no[None, :])
            elif hist_len > 1:
                ehist = np.roll(ehist, shift=-1, axis=1)
                ehist[0, -1, :27] = no
                ehist[0, -1, 27:] = a
            o = no
            if term or trunc:
                break
        records.append({
            **sp,
            "ep_return": round(float(ep_ret), 3),
            "delta_x": round(float(info.get("delta_x", 0.0)), 4),
            "any_fused": bool(info.get("any_fused", False)),
            "fuse_step": int(info.get("fuse_step", -1)),
            "fell": bool(info.get("fell", False)),
            "success": bool(info.get("success_primary", False)),
        })
    eval_env.close()

    summary = summarize_eval_records(records)
    elapsed = time.time() - t0
    print(
        f"[{arm_name:26s}] elapsed={elapsed:5.1f}s | SR@{PRIMARY_X_TARGET:.0f}m={summary['sr_primary_pct']:5.1f}% "
        f"| Fuse={summary['fuse_rate_pct']:5.1f}% (early={summary['early_fuse_rate_pct']:4.1f}%, late={summary['late_fuse_rate_pct']:4.1f}%) "
        f"| fell={summary['fell_rate_pct']:4.1f}% | dx={summary['mean_delta_x']:5.2f}m | Ret={summary['mean_return']:6.1f}",
        flush=True,
    )
    return {"arm": arm_name, "elapsed_sec": round(elapsed, 2), "summary": summary, "records": records}


def train_and_eval_gru_ppo(
    arm_name: str,
    total_steps: int,
    n_envs: int,
    seed: int,
    device: torch.device,
    eval_specs: list[dict[str, Any]],
    lr: float = 3e-4,
) -> dict[str, Any]:
    t0 = time.time()
    th.enforce_strict_fp32(seed + abs(hash(arm_name)) % 1000)
    vec_env = gym.vector.AsyncVectorEnv(
        [make_env_fn(False, None, seed * 2000 + i) for i in range(n_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs, _ = vec_env.reset(seed=seed + 11)
    obs = np.asarray(obs, dtype=np.float32)
    pact = np.zeros((n_envs, 8), dtype=np.float32)
    rms = RunningMeanStd(27)

    model = GRUActorCritic(27, 8, gru_dim=128, hidden=256).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    rollout_steps = 256
    seq_len = 64  # 长序列 BPTT 64 步
    batch_size = rollout_steps * n_envs
    n_updates = max(1, total_steps // batch_size)

    b_obs = torch.zeros((rollout_steps, n_envs, 27), dtype=torch.float32, device=device)
    b_pact = torch.zeros((rollout_steps, n_envs, 8), dtype=torch.float32, device=device)
    b_act = torch.zeros((rollout_steps, n_envs, 8), dtype=torch.float32, device=device)
    b_logp = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    b_rew = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    b_done = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    b_val = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)

    h_cur = torch.zeros((1, n_envs, 128), dtype=torch.float32, device=device)
    cur_done = np.zeros(n_envs, dtype=np.float32)

    for upd in range(n_updates):
        frac = 1.0 - upd / n_updates
        opt.param_groups[0]["lr"] = lr * max(0.1, frac)
        h_init_rollout = h_cur.detach().clone()

        for t in range(rollout_steps):
            rms.update(obs)
            no_norm = rms.normalize(obs)
            o_t = torch.from_numpy(no_norm).to(device)
            pa_t = torch.from_numpy(pact).to(device)
            d_t = torch.from_numpy(cur_done).to(device)
            b_obs[t] = o_t
            b_pact[t] = pa_t
            b_done[t] = d_t

            with torch.no_grad():
                feat_1, h_cur = model.forward_seq(o_t.unsqueeze(0), pa_t.unsqueeze(0), h_cur, d_t.unsqueeze(0))
                a_t, lp_t, _, v_t = model.get_action_and_value_from_feat(feat_1.squeeze(0))
            act_clip = np.clip(a_t.cpu().numpy(), -1.0, 1.0)
            b_act[t] = a_t
            b_logp[t] = lp_t
            b_val[t] = v_t

            nobs, rew, term, trunc, _ = vec_env.step(act_clip)
            nobs = np.asarray(nobs, dtype=np.float32)
            done_any = np.logical_or(term, trunc)
            b_rew[t] = torch.from_numpy(np.asarray(rew, dtype=np.float32)).to(device)
            obs = nobs
            pact = np.where(done_any[:, None], 0.0, act_clip).astype(np.float32)
            cur_done = done_any.astype(np.float32)

        with torch.no_grad():
            o_last = torch.from_numpy(rms.normalize(obs)).to(device).unsqueeze(0)
            pa_last = torch.from_numpy(pact).to(device).unsqueeze(0)
            d_last = torch.from_numpy(cur_done).to(device).unsqueeze(0)
            feat_last, _ = model.forward_seq(o_last, pa_last, h_cur, d_last)
            _, _, _, next_val = model.get_action_and_value_from_feat(feat_last.squeeze(0))

            adv = torch.zeros_like(b_rew)
            last_gae = torch.zeros(n_envs, dtype=torch.float32, device=device)
            for t in reversed(range(rollout_steps)):
                if t == rollout_steps - 1:
                    next_nonterm = 1.0 - torch.from_numpy(cur_done).to(device)
                    nv = next_val
                else:
                    next_nonterm = 1.0 - b_done[t + 1]
                    nv = b_val[t + 1]
                delta = b_rew[t] + 0.99 * nv * next_nonterm - b_val[t]
                last_gae = delta + 0.99 * 0.95 * next_nonterm * last_gae
                adv[t] = last_gae
            ret = adv + b_val
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

            # 预先按 seq_len=64 切分隐藏状态起点，实现 4 块全序列 BPTT
            n_chunks = rollout_steps // seq_len
            chunk_h0s = []
            h_walk = h_init_rollout
            for ci in range(n_chunks):
                chunk_h0s.append(h_walk.detach().clone())
                s, e = ci * seq_len, (ci + 1) * seq_len
                _, h_walk = model.forward_seq(b_obs[s:e], b_pact[s:e], h_walk, b_done[s:e])

        stop_kl = False
        for _ep in range(6):
            for ci in np.random.permutation(n_chunks):
                s, e = int(ci * seq_len), int((ci + 1) * seq_len)
                feat_c, _ = model.forward_seq(b_obs[s:e], b_pact[s:e], chunk_h0s[ci], b_done[s:e])
                _, new_lp, ent, new_v = model.get_action_and_value_from_feat(feat_c, b_act[s:e])
                logratio = new_lp - b_logp[s:e]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean().item()
                if approx_kl > 0.04:
                    stop_kl = True
                    break
                pg1 = -adv_norm[s:e] * ratio
                pg2 = -adv_norm[s:e] * torch.clamp(ratio, 0.8, 1.2)
                loss = torch.max(pg1, pg2).mean() + 0.25 * F.mse_loss(new_v, ret[s:e]) - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            if stop_kl:
                break

    vec_env.close()

    # CRN 64 局确定性盲测
    eval_env = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=False)
    model.eval()
    records = []
    for sp in eval_specs:
        o, _ = eval_env.reset(
            seed=sp["ep_seed"],
            options={
                "fault_leg": sp["fault_leg"], "tau_knee": sp["tau_knee"],
                "mass_scale": sp["mass_scale"], "fric_scale": sp["fric_scale"],
            },
        )
        pa = np.zeros(8, dtype=np.float32)
        h = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
        d0 = torch.zeros((1, 1), dtype=torch.float32, device=device)
        ep_ret = 0.0
        info = {}
        for _t in range(MAX_STEPS):
            o_t = torch.from_numpy(rms.normalize(o[None, :])).to(device).unsqueeze(0)
            pa_t = torch.from_numpy(pa[None, :]).to(device).unsqueeze(0)
            with torch.no_grad():
                feat_1, h = model.forward_seq(o_t, pa_t, h, d0)
                a_t, _, _, _ = model.get_action_and_value_from_feat(feat_1.squeeze(0), deterministic=True)
                a = np.clip(a_t.cpu().numpy()[0], -1.0, 1.0)
            no, r, term, trunc, info = eval_env.step(a)
            ep_ret += r
            o, pa = no, a
            if term or trunc:
                break
        records.append({
            **sp,
            "ep_return": round(float(ep_ret), 3),
            "delta_x": round(float(info.get("delta_x", 0.0)), 4),
            "any_fused": bool(info.get("any_fused", False)),
            "fuse_step": int(info.get("fuse_step", -1)),
            "fell": bool(info.get("fell", False)),
            "success": bool(info.get("success_primary", False)),
        })
    eval_env.close()

    summary = summarize_eval_records(records)
    elapsed = time.time() - t0
    print(
        f"[{arm_name:26s}] elapsed={elapsed:5.1f}s | SR@{PRIMARY_X_TARGET:.0f}m={summary['sr_primary_pct']:5.1f}% "
        f"| Fuse={summary['fuse_rate_pct']:5.1f}% (early={summary['early_fuse_rate_pct']:4.1f}%, late={summary['late_fuse_rate_pct']:4.1f}%) "
        f"| fell={summary['fell_rate_pct']:4.1f}% | dx={summary['mean_delta_x']:5.2f}m | Ret={summary['mean_return']:6.1f}",
        flush=True,
    )
    return {"arm": arm_name, "elapsed_sec": round(elapsed, 2), "summary": summary, "records": records}


def run_smoke_physics() -> dict[str, Any]:
    env = AntSelfCensoringThermalEnv(max_steps=MAX_STEPS, oracle_mode=False)
    obs_by_regime, safe_step_obs = {}, {}
    for leg in range(4):
        for tk in (0.25, 0.65):
            o0, _ = env.reset(seed=12345, options={"fault_leg": leg, "tau_knee": tk, "mass_scale": 1.0, "fric_scale": 1.0})
            key = f"leg{leg}_tk{tk:.2f}"
            obs_by_regime[key] = o0
            o1, _, _, _, _ = env.step(np.full(8, 0.20, dtype=np.float32))
            safe_step_obs[key] = o1
    t0_chk = th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name="t=0")
    safe_chk = th.assert_zero_t0_leakage(safe_step_obs, atol=1e-6, window_name="t=1_safe_zone(|a|=0.20)")
    env.reset(seed=12345, options={"fault_leg": 0, "tau_knee": 0.30, "mass_scale": 1.0, "fric_scale": 1.0})
    fused_at = -1
    for step_i in range(1, 10):
        _, _, term, _, inf = env.step(np.full(8, 1.0, dtype=np.float32))
        if inf["any_fused"]:
            fused_at = step_i
            assert term, "Hardware fault-shutdown must terminate episode"
            break
    assert 1 <= fused_at <= 6, f"Expected fast fuse, got {fused_at}"

    blind_arms = ["veto1_uniform_cap_ppo", "blind_dr_ppo", "veto1_residual_latch_ppo", "short_hist_mlp_ppo", "gru_ppo_bptt"]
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
    ap.add_argument("--total-steps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=str, default="gate0_ant3d_ppo_probe.json")
    args = ap.parse_args()

    smoke = run_smoke_physics()
    if args.smoke_physics:
        return 0

    fp_info = th.enforce_strict_fp32(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NV2-07 Stage-0a PPO 3M Probe | device={device} ({fp_info['gpu_name']}) | steps={args.total_steps} | n_envs={args.n_envs} ===", flush=True)

    eval_specs = build_eval_specs(args.seed, args.n_eval)
    fmodel_bundle = train_nominal_forward_model(device, args.seed)

    results = {}
    results["oracle_ppo"] = train_and_eval_ppo_flat("oracle_ppo", args.total_steps, args.n_envs, args.seed, device, eval_specs, fmodel_bundle)
    if results["oracle_ppo"]["summary"]["sr_primary"] < 0.60:
        print("EARLY_STOP_ORACLE_FLOOR: oracle_sr < 0.60, skipping remaining arms!", flush=True)
        th.atomic_write_json_no_bom(args.out_json, {"early_stop": "ORACLE_FLOOR", "oracle": results["oracle_ppo"]["summary"], "smoke_physics": smoke})
        return 0

    results["veto1_uniform_cap_ppo"] = train_and_eval_ppo_flat("veto1_uniform_cap_ppo", args.total_steps, args.n_envs, args.seed, device, eval_specs, fmodel_bundle)
    if results["oracle_ppo"]["summary"]["sr_primary"] - results["veto1_uniform_cap_ppo"]["summary"]["sr_primary"] < 0.15:
        print("EARLY_STOP_UNIFORM_CAP_SOLVED: uniform cap within 15pp of oracle (NV5-06 guard)!", flush=True)
        th.atomic_write_json_no_bom(
            args.out_json,
            {"early_stop": "UNIFORM_CAP_SOLVED", "oracle": results["oracle_ppo"]["summary"], "veto1_uniform_cap_ppo": results["veto1_uniform_cap_ppo"]["summary"], "smoke_physics": smoke},
        )
        return 0

    for arm in ["blind_dr_ppo", "veto1_residual_latch_ppo", "short_hist_mlp_ppo"]:
        results[arm] = train_and_eval_ppo_flat(arm, args.total_steps, args.n_envs, args.seed, device, eval_specs, fmodel_bundle)
    results["gru_ppo_bptt_lr3e4"] = train_and_eval_gru_ppo("gru_ppo_bptt_lr3e4", args.total_steps, args.n_envs, args.seed, device, eval_specs, lr=3e-4)
    results["gru_ppo_bptt_lr1e4"] = train_and_eval_gru_ppo("gru_ppo_bptt_lr1e4", args.total_steps, args.n_envs, args.seed, device, eval_specs, lr=1e-4)

    oracle_sr = results["oracle_ppo"]["summary"]["sr_primary"]
    base_srs = {k: v["summary"]["sr_primary"] for k, v in results.items() if k != "oracle_ppo"}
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
        "experiment": "NV2-07_Stage0a_Ant3D_SelfCensoring_ThermalFuse_PPO3M",
        "hardware": fp_info,
        "config": {
            "env": "Ant-v5(include_cfrc_ext_in_observation=False,healthy_reward=0.2,ctrl_cost_weight=0.05,max_episode_steps=500)",
            "total_steps": args.total_steps, "n_envs": args.n_envs, "n_eval": args.n_eval, "probe_seed": args.seed,
            "tau_knee_range": [TAU_KNEE_MIN, TAU_KNEE_MAX], "sat_slope": SAT_SLOPE,
            "lptn_c1": LPTN_C1, "lptn_c2": LPTN_C2, "t_fuse": T_FUSE, "fuse_penalty": FUSE_PENALTY,
            "vel_noise_std": VEL_NOISE_STD, "primary_x_target": PRIMARY_X_TARGET,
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
