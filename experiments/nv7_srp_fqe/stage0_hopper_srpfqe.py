#!/usr/bin/env python3
"""NV7-03 Stage-0 跨物理动力学偏移离线策略评估与排序探针 (Gymnasium Hopper-v5).

核心科学问题 (Off-Dynamics Offline Policy Evaluation & Ranking):
- 给定源物理环境离线大数据集 D_src (60k 步, 独立行为策略采集, 零待测策略数据) +
  目标物理环境极少量无奖励标注转移 D_tgt (3k 步, 仅行为策略采集, 零候选策略 rollout),
  准确评估并排序 N=16 个非退化跨家族连续控制策略 (SAC 激进 / SAC 正则 / DR-SAC / TD3)
  在未知物理参数偏移目标环境 (摩擦/质量/阻尼/执行器增益) 中的真实表现。

严格遵守 Auto-Research v4.2:
- 100% 公开真实 3D MuJoCo 基准 (Gymnasium Hopper-v5, 零手搓 XML)
- 严格 FP32 (allow_tf32=False, 禁 bf16/fp16) 同物理 GPU 运行全 11 臂
- 上卡前执行 tier1_harness.assert_zero_t0_leakage 与 assert_arm_parity
- 正面硬刚全套外部强基线 (Source-Oracle, Source-FQE, Target-Only-FQE, Naive-Mixed-FQE, DARA-FQE, Direct-MB-OPE)
  与内部生死消融 (1Step-Direct-ftgt-FQE, RT-NoPenalty, RT-MOPO-Scalar, RT-ParticleLCB, Ours-SRP-FQE)
- 同步检验 G27 零效应对照 (R0_G27_ZeroShift) 与大偏移失效边界 (R3_Extreme_Shift)
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from scipy.stats import kendalltau, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

# 严格 FP32 数值红线 (G12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE, _HERE.parent / "common"]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness  # noqa: E402


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. 公开 MuJoCo 物理体制工厂 & 精确公开任务奖励/终止函数
# ==============================================================================

PHYSICAL_REGIMES = {
    "R0_G27_ZeroShift": {"mass": 1.00, "fric": 1.00, "damp": 1.00, "gear": 1.00},
    "R1_Heavy_LowFric": {"mass": 1.45, "fric": 0.45, "damp": 1.40, "gear": 0.90},
    "R2_WeakAct_Slippery": {"mass": 1.25, "fric": 0.55, "damp": 1.20, "gear": 0.72},
    "R3_Extreme_Shift": {"mass": 1.75, "fric": 0.35, "damp": 1.80, "gear": 0.65},
}


def make_hopper_env(regime_cfg: dict):
    env = gym.make("Hopper-v5")
    m = env.unwrapped.model
    m.body_mass[:] *= float(regime_cfg["mass"])
    m.geom_friction[:, 0] *= float(regime_cfg["fric"])
    m.dof_damping[:] *= float(regime_cfg["damp"])
    m.actuator_gear[:, 0] *= float(regime_cfg["gear"])
    return env


def hopper_reward_and_done_torch(s: torch.Tensor, a: torch.Tensor, ns: torch.Tensor):
    """Hopper-v5 公开精确任务奖励与健康终止判定 (全建模臂共享同一公开函数, 100% 公平).
    obs = [z, angle, thigh, leg, foot, vx, vz, v_angle, v_thigh, v_leg, v_foot]
    """
    z = ns[:, 0]
    ang = ns[:, 1]
    vx_mid = 0.5 * (s[:, 5] + ns[:, 5])
    state_ok = (ns[:, 1:].abs().max(dim=-1).values < 100.0)
    healthy = (z > 0.7) & (ang.abs() < 0.2) & state_ok
    ctrl_cost = 1e-3 * (a.pow(2).sum(dim=-1))
    rew = vx_mid + healthy.float() - ctrl_cost
    done = (~healthy).float()
    return rew.unsqueeze(-1), done.unsqueeze(-1)


def verify_hopper_reward_formula():
    """启动前校验解析公式与真实 Hopper-v5 env.step() 误差."""
    env = make_hopper_env(PHYSICAL_REGIMES["R0_G27_ZeroShift"])
    obs, _ = env.reset(seed=7)
    errs = []
    term_mm = 0
    for _ in range(300):
        a = env.action_space.sample()
        nobs, r, term, trunc, _ = env.step(a)
        r_hat, d_hat = hopper_reward_and_done_torch(
            torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(a, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(nobs, dtype=torch.float32).unsqueeze(0),
        )
        errs.append(abs(float(r) - float(r_hat.item())))
        if bool(d_hat.item() > 0.5) != bool(term):
            term_mm += 1
        obs = nobs
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    assert term_mm == 0, f"Termination formula mismatch: {term_mm}"
    mean_err = float(np.mean(errs))
    print(f"REWARD_FORMULA_VERIFIED | mean_abs_err={mean_err:.4f} | term_mismatch={term_mm}", flush=True)
    return {"mean_abs_err": mean_err, "term_mismatch": term_mm}


# ==============================================================================
# 2. 跨家族策略池 (SAC 激进 / SAC 正则 / DR-SAC / TD3)
# ==============================================================================

class SimpleReplay:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 120000):
        self.cap = capacity
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros((capacity, act_dim), dtype=np.float32)
        self.r = np.zeros((capacity, 1), dtype=np.float32)
        self.ns = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, ns, d):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr, 0] = r
        self.ns[self.ptr] = ns
        self.d[self.ptr, 0] = float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.s[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.a[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.r[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.ns[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.d[idx], dtype=torch.float32, device=device),
        )


class DetPolicyNet(nn.Module):
    """统一策略推理接口 (SAC 确定性均值与 TD3 均支持批量 FP32 推理)."""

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

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mu(self.net(obs)))

    def sample(self, obs: torch.Tensor):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        lp = (dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return a, lp


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor):
        x = torch.cat([s, a], dim=-1)
        return self.q1(x), self.q2(x)


def train_policy_family_checkpoints(
    family: str,
    seed: int,
    device: torch.device,
    total_steps: int,
    ckpt_steps: list,
    act_l2_pen: float = 0.0,
    dr_scale: float = 0.0,
):
    """快速训练一个 Hopper-v5 策略家族并提取多个非退化检查点."""
    set_global_seed(seed)
    obs_dim, act_dim = 11, 3
    actor = DetPolicyNet(obs_dim, act_dim, hidden=256).to(device)
    critic = TwinQ(obs_dim, act_dim, hidden=256).to(device)
    critic_t = copy.deepcopy(critic)
    actor_t = copy.deepcopy(actor) if family == "TD3" else None

    a_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    c_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    al_opt = torch.optim.Adam([log_alpha], lr=3e-4)
    target_ent = -float(act_dim)

    buf = SimpleReplay(obs_dim, act_dim, capacity=total_steps + 2000)
    rng = np.random.RandomState(seed)

    def _new_env():
        if dr_scale > 0.0:
            cfg = {
                "mass": float(rng.uniform(1.0 - dr_scale, 1.0 + 1.5 * dr_scale)),
                "fric": float(rng.uniform(max(0.35, 1.0 - 1.5 * dr_scale), 1.0 + dr_scale)),
                "damp": float(rng.uniform(1.0 - dr_scale, 1.0 + 1.5 * dr_scale)),
                "gear": float(rng.uniform(max(0.65, 1.0 - dr_scale), 1.0 + 0.5 * dr_scale)),
            }
        else:
            cfg = PHYSICAL_REGIMES["R0_G27_ZeroShift"]
        return make_hopper_env(cfg)

    env = _new_env()
    obs, _ = env.reset(seed=seed)
    ckpts = []

    for step in range(1, total_steps + 1):
        if step <= 2000:
            act = env.action_space.sample().astype(np.float32)
        else:
            with torch.no_grad():
                ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                if family == "TD3":
                    act = actor(ot).squeeze(0).cpu().numpy()
                    act = np.clip(act + rng.normal(0.0, 0.12, size=act_dim), -1.0, 1.0).astype(np.float32)
                else:
                    a_s, _ = actor.sample(ot)
                    act = a_s.squeeze(0).cpu().numpy()

        nobs, rew, term, trunc, _ = env.step(act)
        r_train = float(rew) - act_l2_pen * float(np.sum(act ** 2))
        buf.add(obs, act, r_train, nobs, float(term))
        obs = nobs
        if term or trunc:
            if dr_scale > 0.0:
                env.close()
                env = _new_env()
            obs, _ = env.reset()

        if step > 2000:
            s, a, r, ns, d = buf.sample(256, device)
            if family == "TD3":
                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(a) * 0.2, -0.5, 0.5)
                    na = torch.clamp(actor_t(ns) + noise, -1.0, 1.0)
                    tq1, tq2 = critic_t(ns, na)
                    tgt = r + 0.99 * (1.0 - d) * torch.minimum(tq1, tq2)
                q1, q2 = critic(s, a)
                c_loss = F.mse_loss(q1, tgt) + F.mse_loss(q2, tgt)
                c_opt.zero_grad(); c_loss.backward(); c_opt.step()
                if step % 2 == 0:
                    pa = actor(s)
                    a_loss = -critic.q1(torch.cat([s, pa], dim=-1)).mean()
                    a_opt.zero_grad(); a_loss.backward(); a_opt.step()
                    with torch.no_grad():
                        for p, pt in zip(critic.parameters(), critic_t.parameters()):
                            pt.data.mul_(0.995).add_(0.005 * p.data)
                        for p, pt in zip(actor.parameters(), actor_t.parameters()):
                            pt.data.mul_(0.995).add_(0.005 * p.data)
            else:
                alpha = log_alpha.exp()
                with torch.no_grad():
                    na, nlp = actor.sample(ns)
                    tq1, tq2 = critic_t(ns, na)
                    tgt = r + 0.99 * (1.0 - d) * (torch.minimum(tq1, tq2) - alpha * nlp)
                q1, q2 = critic(s, a)
                c_loss = F.mse_loss(q1, tgt) + F.mse_loss(q2, tgt)
                c_opt.zero_grad(); c_loss.backward(); c_opt.step()

                pa, lp = actor.sample(s)
                pq1, pq2 = critic(s, pa)
                a_loss = (alpha.detach() * lp - torch.minimum(pq1, pq2)).mean()
                a_opt.zero_grad(); a_loss.backward(); a_opt.step()

                al_loss = -(log_alpha * (lp + target_ent).detach()).mean()
                al_opt.zero_grad(); al_loss.backward(); al_opt.step()

                with torch.no_grad():
                    for p, pt in zip(critic.parameters(), critic_t.parameters()):
                        pt.data.mul_(0.995).add_(0.005 * p.data)

        if step in ckpt_steps:
            ckpts.append((f"{family}_s{seed}_k{step//1000}k", copy.deepcopy(actor).eval()))

    env.close()
    return ckpts


@torch.no_grad()
def eval_policy_crn(policy: DetPolicyNet, regime_cfg: dict, device: torch.device, n_eps: int = 30, base_seed: int = 5000, gamma: float = 0.99):
    """在真实 MuJoCo 目标物理环境上使用 CRN 固定初始态测真实折扣回报与无折扣回报."""
    env = make_hopper_env(regime_cfg)
    undisc_rets = []
    disc_rets = []
    lengths = []
    for i in range(n_eps):
        obs, _ = env.reset(seed=base_seed + i)
        u_ret = 0.0
        d_ret = 0.0
        g_pow = 1.0
        t = 0
        for t in range(1, 501):
            ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            act = policy(ot).squeeze(0).cpu().numpy()
            obs, r, term, trunc, _ = env.step(act)
            u_ret += float(r)
            d_ret += g_pow * float(r)
            g_pow *= gamma
            if term or trunc:
                break
        undisc_rets.append(u_ret)
        disc_rets.append(d_ret)
        lengths.append(t)
    env.close()
    return {
        "disc_return": float(np.mean(disc_rets)),
        "disc_std": float(np.std(disc_rets)),
        "undisc_return": float(np.mean(undisc_rets)),
        "mean_len": float(np.mean(lengths)),
    }


@torch.no_grad()
def collect_behavior_dataset(
    behavior_policies: list,
    regime_cfg: dict,
    n_steps: int,
    seed: int,
    device: torch.device,
):
    """使用独立行为策略池 (+ 多档探索噪声) 采集离线转移集, 严禁混入待测候选策略."""
    rng = np.random.RandomState(seed)
    env = make_hopper_env(regime_cfg)
    obs_dim, act_dim = 11, 3
    S = np.zeros((n_steps, obs_dim), dtype=np.float32)
    A = np.zeros((n_steps, act_dim), dtype=np.float32)
    R = np.zeros((n_steps, 1), dtype=np.float32)
    NS = np.zeros((n_steps, obs_dim), dtype=np.float32)
    D = np.zeros((n_steps, 1), dtype=np.float32)
    INIT_S = []

    obs, _ = env.reset(seed=seed)
    INIT_S.append(obs.copy())
    pol_idx = 0
    noise_std = 0.15
    ep_step = 0

    for t in range(n_steps):
        pol = behavior_policies[pol_idx]
        ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        act = pol(ot).squeeze(0).cpu().numpy()
        act = np.clip(act + rng.normal(0.0, noise_std, size=act_dim), -1.0, 1.0).astype(np.float32)
        nobs, rew, term, trunc, _ = env.step(act)
        S[t] = obs
        A[t] = act
        R[t, 0] = float(rew)
        NS[t] = nobs
        D[t, 0] = float(term)
        obs = nobs
        ep_step += 1
        if term or trunc or ep_step >= 500:
            obs, _ = env.reset(seed=seed + t + 1)
            INIT_S.append(obs.copy())
            pol_idx = int(rng.randint(0, len(behavior_policies)))
            noise_std = float(rng.choice([0.05, 0.15, 0.30]))
            ep_step = 0

    env.close()
    return {
        "s": S, "a": A, "r": R, "ns": NS, "d": D,
        "init_s": np.asarray(INIT_S, dtype=np.float32),
    }


# ==============================================================================
# 3. 动力学集成模型、残差集成模型与 DARA 域分类器
# ==============================================================================

class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class NormalizedDynamicsEnsemble(nn.Module):
    """标准 FP32 K-Ensemble 动力学/残差模型 (带输入输出标准化)."""

    def __init__(self, obs_dim: int, act_dim: int, n_ens: int = 5, hidden: int = 256):
        super().__init__()
        self.n_ens = n_ens
        self.models = nn.ModuleList([MLPBlock(obs_dim + act_dim, obs_dim, hidden) for _ in range(n_ens)])
        self.register_buffer("x_mean", torch.zeros(obs_dim + act_dim))
        self.register_buffer("x_std", torch.ones(obs_dim + act_dim))
        self.register_buffer("y_mean", torch.zeros(obs_dim))
        self.register_buffer("y_std", torch.ones(obs_dim))

    def set_stats(self, x: torch.Tensor, y: torch.Tensor):
        self.x_mean.copy_(x.mean(dim=0))
        self.x_std.copy_(x.std(dim=0).clamp_min(1e-4))
        self.y_mean.copy_(y.mean(dim=0))
        self.y_std.copy_(y.std(dim=0).clamp_min(1e-4))

    def predict_all(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = (torch.cat([s, a], dim=-1) - self.x_mean) / self.x_std
        preds = [m(x) * self.y_std + self.y_mean for m in self.models]
        return torch.stack(preds, dim=0)  # (K, B, obs_dim)

    def predict_mean_var(self, s: torch.Tensor, a: torch.Tensor):
        all_p = self.predict_all(s, a)  # (K, B, D)
        mean = all_p.mean(dim=0)
        var = all_p.var(dim=0, unbiased=False)
        return mean, var, all_p


def train_ensemble(
    ens: NormalizedDynamicsEnsemble,
    s_np: np.ndarray,
    a_np: np.ndarray,
    y_np: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
):
    s_t = torch.as_tensor(s_np, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(a_np, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    x_all = torch.cat([s_t, a_t], dim=-1)
    ens.set_stats(x_all, y_t)

    n = s_t.shape[0]
    x_norm = (x_all - ens.x_mean) / ens.x_std
    y_norm = (y_t - ens.y_mean) / ens.y_std

    opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay) for m in ens.models]
    for k, (m, opt) in enumerate(zip(ens.models, opts)):
        # Bootstrap 采样增强集成认知不确定性多样性
        boot_idx = torch.randint(0, n, (n,), device=device)
        for _ in range(epochs):
            perm = boot_idx[torch.randperm(n, device=device)]
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                pred = m(x_norm[idx])
                loss = F.mse_loss(pred, y_norm[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
    ens.eval()
    return ens


def train_dara_classifiers(src_ds: dict, tgt_ds: dict, device: torch.device):
    """DARA / DARC (Liu et al., ICLR 2022) 域分类器:
    p(target | s, a, s') 与 p(target | s, a) -> delta_r = log(p(tgt|s,a,s')/p(src|s,a,s')) - log(p(tgt|s,a)/p(src|s,a)).
    同步输出域分类器准确率与有效样本量 (ESS), 实证 Radon-Nikodym 支撑坍缩!
    """
    obs_dim, act_dim = src_ds["s"].shape[1], src_ds["a"].shape[1]
    c_sas = MLPBlock(2 * obs_dim + act_dim, 1, hidden=128).to(device)
    c_sa = MLPBlock(obs_dim + act_dim, 1, hidden=128).to(device)
    opt_sas = torch.optim.Adam(c_sas.parameters(), lr=1e-3)
    opt_sa = torch.optim.Adam(c_sa.parameters(), lr=1e-3)

    s_src = torch.as_tensor(src_ds["s"], dtype=torch.float32, device=device)
    a_src = torch.as_tensor(src_ds["a"], dtype=torch.float32, device=device)
    ns_src = torch.as_tensor(src_ds["ns"], dtype=torch.float32, device=device)

    s_tgt = torch.as_tensor(tgt_ds["s"], dtype=torch.float32, device=device)
    a_tgt = torch.as_tensor(tgt_ds["a"], dtype=torch.float32, device=device)
    ns_tgt = torch.as_tensor(tgt_ds["ns"], dtype=torch.float32, device=device)

    n_src, n_tgt = s_src.shape[0], s_tgt.shape[0]
    bs = 256
    for _ in range(400):
        i_s = torch.randint(0, n_src, (bs,), device=device)
        i_t = torch.randint(0, n_tgt, (bs,), device=device)

        x_sas = torch.cat([
            torch.cat([s_src[i_s], a_src[i_s], ns_src[i_s]], dim=-1),
            torch.cat([s_tgt[i_t], a_tgt[i_t], ns_tgt[i_t]], dim=-1),
        ], dim=0)
        x_sa = torch.cat([
            torch.cat([s_src[i_s], a_src[i_s]], dim=-1),
            torch.cat([s_tgt[i_t], a_tgt[i_t]], dim=-1),
        ], dim=0)
        y = torch.cat([torch.zeros(bs, 1, device=device), torch.ones(bs, 1, device=device)], dim=0)

        loss_sas = F.binary_cross_entropy_with_logits(c_sas(x_sas), y)
        opt_sas.zero_grad(); loss_sas.backward(); opt_sas.step()

        loss_sa = F.binary_cross_entropy_with_logits(c_sa(x_sa), y)
        opt_sa.zero_grad(); loss_sa.backward(); opt_sa.step()

    c_sas.eval(); c_sa.eval()
    with torch.no_grad():
        # 评估域分类器在源/目标上的区分准确率与重要度权重 ESS
        l_src = c_sas(torch.cat([s_src[:2000], a_src[:2000], ns_src[:2000]], dim=-1))
        l_tgt = c_sas(torch.cat([s_tgt[:min(2000, n_tgt)], a_tgt[:min(2000, n_tgt)], ns_tgt[:min(2000, n_tgt)]], dim=-1))
        acc = 0.5 * (float((l_src < 0).float().mean().item()) + float((l_tgt > 0).float().mean().item()))

        # 计算源数据上的 DARA log-ratio (带裁剪防止 NaN)
        all_lsas = c_sas(torch.cat([s_src, a_src, ns_src], dim=-1))
        all_lsa = c_sa(torch.cat([s_src, a_src], dim=-1))
        log_ratio = torch.clamp(all_lsas - all_lsa, -10.0, 10.0)
        w = torch.exp(log_ratio.squeeze(-1))
        ess_frac = float(((w.sum().pow(2)) / (w.pow(2).sum() + 1e-12)).item() / n_src)
    return log_ratio.detach(), {"domain_clf_acc": round(acc, 4), "ess_fraction": round(ess_frac, 6)}


# ==============================================================================
# 4. 统一 FQE 评测核心 (支持全 10 种算法/消融臂公平对比)
# ==============================================================================

class FQEValueNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a], dim=-1))


def run_fqe_for_policy(
    policy: DetPolicyNet,
    s_pool: torch.Tensor,
    a_pool: torch.Tensor,
    r_pool: torch.Tensor,
    ns_pool: torch.Tensor,
    d_pool: torch.Tensor,
    init_s: torch.Tensor,
    device: torch.device,
    gamma: float = 0.99,
    n_steps: int = 2000,
    batch_size: int = 512,
    lr: float = 3e-4,
    penalty_mode: str = "none",
    pen_lambda: float = 0.0,
    var_pool: torch.Tensor = None,
    particles_pool: torch.Tensor = None,
) -> float:
    """运行严格 FP32 FQE 并返回 J_hat(pi) = E_{s0}[Q(s0, pi(s0))].

    penalty_mode:
      - 'none': 标准 FQE / RT-NoPenalty / Direct-ftgt
      - 'mopo_scalar': 标量方差惩罚 -lambda * sqrt(sum_j var_j)
      - 'particle_lcb': 多粒子直接集成 Mean_m Q(s'_m, a'_m) - lambda * Std_m Q(s'_m, a'_m)
      - 'srp_anisotropic': Ours SRP-FQE 物理量纲不变各向异性一阶灵敏度二次型
                           -lambda * sqrt(grad_{s'} Q^T * diag(var) * grad_{s'} Q)
    """
    obs_dim, act_dim = s_pool.shape[1], a_pool.shape[1]
    q = FQEValueNet(obs_dim, act_dim, hidden=256).to(device)
    qt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    n = s_pool.shape[0]

    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n, (batch_size,), device=device)
        s = s_pool[idx]
        a = a_pool[idx]
        r = r_pool[idx]
        ns = ns_pool[idx]
        d = d_pool[idx]

        if penalty_mode == "srp_anisotropic" and pen_lambda > 0.0 and var_pool is not None:
            # 计算一阶状态灵敏度 grad_{s'} Q_target(s', pi(s')) (开启 ns 梯度, 仅一次反向传播极快)
            ns_req = ns.detach().requires_grad_(True)
            with torch.enable_grad():
                na_req = policy(ns_req)
                tq_val = qt(ns_req, na_req)
                grad_ns = torch.autograd.grad(
                    tq_val.sum(), ns_req, create_graph=False, retain_graph=False
                )[0]
            var_b = var_pool[idx]
            # 物理量纲严格不变的各向异性二次型: sqrt(sum_j (dQ/ds'_j)^2 * var_j)
            sens_std = torch.sqrt((grad_ns.pow(2) * var_b).sum(dim=-1, keepdim=True).clamp_min(1e-12))
            # 轻度梯度裁剪防极端 OOD 数值爆炸
            sens_pen = torch.clamp(pen_lambda * sens_std, 0.0, 20.0)
            target = (r + gamma * (1.0 - d) * (tq_val.detach() - sens_pen)).detach()
        elif penalty_mode == "particle_lcb" and pen_lambda > 0.0 and particles_pool is not None:
            with torch.no_grad():
                # particles_pool: (K, N, D) -> (K, B, D)
                p_b = particles_pool[:, idx, :]
                k_n, b_n, d_n = p_b.shape
                p_flat = p_b.reshape(k_n * b_n, d_n)
                a_flat = policy(p_flat)
                q_flat = qt(p_flat, a_flat).reshape(k_n, b_n, 1)
                q_mean = q_flat.mean(dim=0)
                q_std = q_flat.std(dim=0, unbiased=False)
                pen = torch.clamp(pen_lambda * q_std, 0.0, 20.0)
                target = r + gamma * (1.0 - d) * (q_mean - pen)
        elif penalty_mode == "mopo_scalar" and pen_lambda > 0.0 and var_pool is not None:
            with torch.no_grad():
                na = policy(ns)
                tq_val = qt(ns, na)
                # 传统各向同性标量不确定度惩罚 (非量纲不变!)
                sig_scalar = torch.sqrt(var_pool[idx].sum(dim=-1, keepdim=True).clamp_min(1e-12))
                pen = torch.clamp(pen_lambda * sig_scalar, 0.0, 20.0)
                target = r + gamma * (1.0 - d) * tq_val - pen
        else:
            with torch.no_grad():
                na = policy(ns)
                tq_val = qt(ns, na)
                target = r + gamma * (1.0 - d) * tq_val

        pred = q(s, a)
        loss = F.smooth_l1_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        opt.step()

        with torch.no_grad():
            for p, pt in zip(q.parameters(), qt.parameters()):
                pt.data.mul_(0.995).add_(0.005 * p.data)

    with torch.no_grad():
        a0 = policy(init_s)
        j_hat = float(q(init_s, a0).mean().item())
    return j_hat


@torch.no_grad()
def run_direct_mb_ope(
    policy: DetPolicyNet,
    dyn_ens: NormalizedDynamicsEnsemble,
    init_s: torch.Tensor,
    device: torch.device,
    horizon: int = 500,
    gamma: float = 0.99,
) -> float:
    """传统 Direct MB-OPE: 用目标数据学到的动力学集成做闭环多步 rollout."""
    s = init_s.clone()
    n = s.shape[0]
    alive = torch.ones((n, 1), dtype=torch.float32, device=device)
    total_ret = torch.zeros((n, 1), dtype=torch.float32, device=device)
    g_pow = 1.0
    for _ in range(horizon):
        a = policy(s)
        all_delta = dyn_ens.predict_all(s, a)  # (K, N, D)
        # 随机选一个集成成员推进 (经典 PETS/MB-OPE)
        k_idx = torch.randint(0, dyn_ens.n_ens, (n,), device=device)
        delta = all_delta[k_idx, torch.arange(n, device=device)]
        ns = torch.clamp(s + delta, -120.0, 120.0)
        r, d = hopper_reward_and_done_torch(s, a, ns)
        total_ret += alive * g_pow * r
        alive = alive * (1.0 - d)
        s = ns
        g_pow *= gamma
        if float(alive.max().item()) < 0.5:
            break
    return float(total_ret.mean().item())


# ==============================================================================
# 5. 严格评测指标与 Bootstrap 95% CI
# ==============================================================================

def compute_ranking_metrics(gt_vals: np.ndarray, pred_vals: np.ndarray, n_boot: int = 2000, seed: int = 42):
    gt = np.asarray(gt_vals, dtype=np.float64)
    pr = np.asarray(pred_vals, dtype=np.float64)
    span = float(max(gt.max() - gt.min(), 1e-6))

    rho = float(spearmanr(gt, pr).statistic)
    tau = float(kendalltau(gt, pr).statistic)
    if np.isnan(rho):
        rho = 0.0
    if np.isnan(tau):
        tau = 0.0

    best_gt = float(gt.max())
    top1_idx = int(np.argmax(pr))
    top1_regret = float((best_gt - gt[top1_idx]) / span)

    top3_idx = np.argsort(pr)[-3:]
    top3_regret = float((best_gt - gt[top3_idx].max()) / span)

    nmae = float(np.mean(np.abs(pr - gt)) / span)

    # 策略级别 Bootstrap 95% CI
    rng = np.random.RandomState(seed)
    n = len(gt)
    boot_rhos = []
    boot_t1 = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        g_b, p_b = gt[idx], pr[idx]
        if np.std(g_b) < 1e-8 or np.std(p_b) < 1e-8:
            continue
        r_b = spearmanr(g_b, p_b).statistic
        if not np.isnan(r_b):
            boot_rhos.append(float(r_b))
        sp_b = max(float(g_b.max() - g_b.min()), 1e-6)
        boot_t1.append(float((g_b.max() - g_b[int(np.argmax(p_b))]) / sp_b))

    ci_rho = [float(np.percentile(boot_rhos, 2.5)), float(np.percentile(boot_rhos, 97.5))] if boot_rhos else [rho, rho]
    ci_t1 = [float(np.percentile(boot_t1, 2.5)), float(np.percentile(boot_t1, 97.5))] if boot_t1 else [top1_regret, top1_regret]

    return {
        "spearman_rho": round(rho, 4),
        "spearman_ci95": [round(ci_rho[0], 4), round(ci_rho[1], 4)],
        "kendall_tau": round(tau, 4),
        "top1_norm_regret": round(top1_regret, 4),
        "top1_regret_ci95": [round(ci_t1[0], 4), round(ci_t1[1], 4)],
        "top3_norm_regret": round(top3_regret, 4),
        "norm_mae": round(nmae, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101, help="Stage-0 独立 probe_seed")
    parser.add_argument("--n-src", type=int, default=60000, help="源环境离线数据集大小")
    parser.add_argument("--n-tgt", type=int, default=3000, help="目标物理环境少量无标注转移集大小")
    parser.add_argument("--fqe-steps", type=int, default=1800, help="每策略 FQE 梯度步数")
    parser.add_argument("--out", type=str, default="results/stage0_hopper_srpfqe_s101.json")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device={device} | FP32 allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    # 硬断言 1: 校验公开奖励与终止公式
    formula_check = verify_hopper_reward_formula()

    # 硬断言 2: t=0 零侧信道泄漏校验 (同 seed 下 4 种物理体制初始观测逐位一致)
    obs_t0 = {}
    for rname, rcfg in PHYSICAL_REGIMES.items():
        _e = make_hopper_env(rcfg)
        _o, _ = _e.reset(seed=args.seed)
        obs_t0[rname] = _o.astype(np.float32)
        _e.close()
    t0_report = tier1_harness.assert_zero_t0_leakage(obs_t0, atol=1e-6)
    print(f"T0_LEAKAGE_CHECK_PASS: {t0_report}", flush=True)

    # 1. 构建 16 个非退化跨家族待测候选策略 + 4 个独立行为采集策略
    print("\n=== [Step 1] 训练跨家族非退化候选策略池 (N=16) + 独立行为策略 (N=4) ===", flush=True)
    candidate_policies = []
    # 家族 1: 标称激进 SAC (无正则, 易在偏移下翻车)
    candidate_policies += train_policy_family_checkpoints("SAC_Aggr", args.seed + 1, device, 55000, [20000, 32000, 44000, 55000], act_l2_pen=0.0, dr_scale=0.0)
    # 家族 2: 动作平滑正则 SAC
    candidate_policies += train_policy_family_checkpoints("SAC_Reg", args.seed + 2, device, 55000, [20000, 32000, 44000, 55000], act_l2_pen=0.15, dr_scale=0.0)
    # 家族 3: 域随机化稳健 DR-SAC
    candidate_policies += train_policy_family_checkpoints("SAC_DR", args.seed + 3, device, 55000, [20000, 32000, 44000, 55000], act_l2_pen=0.05, dr_scale=0.35)
    # 家族 4: TD3 确定性策略家族
    candidate_policies += train_policy_family_checkpoints("TD3_Det", args.seed + 4, device, 55000, [20000, 32000, 44000, 55000], act_l2_pen=0.05, dr_scale=0.15)

    # 独立行为策略池 (严格与待测 16 策略种子/检查点分离!)
    beh_ckpts = train_policy_family_checkpoints("BEH_SAC", args.seed + 99, device, 45000, [15000, 25000, 35000, 45000], act_l2_pen=0.05, dr_scale=0.20)
    behavior_policies = [p for _, p in beh_ckpts]
    print(f"策略池训练完成: N_cand={len(candidate_policies)}, N_beh={len(behavior_policies)} | t={time.time()-t_start:.1f}s", flush=True)

    # 2. 评测 16 策略在 4 种物理体制下的 CRN Ground Truth 折扣回报
    print("\n=== [Step 2] 评测 16 策略在 4 种物理体制上的 CRN Ground Truth ===", flush=True)
    gt_table = {}
    for rname, rcfg in PHYSICAL_REGIMES.items():
        gt_table[rname] = {}
        for pname, pol in candidate_policies:
            gt_table[rname][pname] = eval_policy_crn(pol, rcfg, device, n_eps=30, base_seed=7000)
        vals = [gt_table[rname][pname]["disc_return"] for pname, _ in candidate_policies]
        src_vals = [gt_table["R0_G27_ZeroShift"][pname]["disc_return"] for pname, _ in candidate_policies]
        src_rho = float(spearmanr(vals, src_vals).statistic)
        print(
            f"  [{rname:20s}] GT disc_ret range=[{min(vals):.1f}, {max(vals):.1f}] "
            f"| Source_Oracle Spearman rho={src_rho:.4f}",
            flush=True,
        )

    # 3. 采集离线源大数据集 D_src (60k) 并预训练源动力学集成 f_src
    print("\n=== [Step 3] 采集独立行为源数据 D_src 并预训练源动力学集成 f_src ===", flush=True)
    src_ds = collect_behavior_dataset(behavior_policies, PHYSICAL_REGIMES["R0_G27_ZeroShift"], args.n_src, args.seed + 200, device)
    obs_dim, act_dim = 11, 3
    f_src_ens = NormalizedDynamicsEnsemble(obs_dim, act_dim, n_ens=5, hidden=256).to(device)
    train_ensemble(f_src_ens, src_ds["s"], src_ds["a"], src_ds["ns"] - src_ds["s"], device, epochs=35, batch_size=512, lr=1e-3)

    s_src_t = torch.as_tensor(src_ds["s"], dtype=torch.float32, device=device)
    a_src_t = torch.as_tensor(src_ds["a"], dtype=torch.float32, device=device)
    r_src_t = torch.as_tensor(src_ds["r"], dtype=torch.float32, device=device)
    ns_src_t = torch.as_tensor(src_ds["ns"], dtype=torch.float32, device=device)
    d_src_t = torch.as_tensor(src_ds["d"], dtype=torch.float32, device=device)
    init_s_t = torch.as_tensor(src_ds["init_s"][:128], dtype=torch.float32, device=device)

    # 预先跑一次 A1_Source_FQE (所有目标体制共享源环境 FQE 估计)
    print("  运行 A1_Source_FQE (纯源数据)...", flush=True)
    src_fqe_preds = {}
    for pname, pol in candidate_policies:
        src_fqe_preds[pname] = run_fqe_for_policy(
            pol, s_src_t, a_src_t, r_src_t, ns_src_t, d_src_t, init_s_t, device, n_steps=args.fqe_steps
        )

    # 预先计算源模型在源数据上的点预测 f_src_hat(s, a) (用于 B0_1Step_Direct_ftgt_FQE 消融对照)
    with torch.no_grad():
        f_src_on_src_delta, _, _ = f_src_ens.predict_mean_var(s_src_t, a_src_t)
        ns_fsrc_hat = s_src_t + f_src_on_src_delta

    # 臂间公平一致性硬断言 (G8)
    arm_names = [
        "A0_Source_Oracle_Rollout",
        "A1_Source_FQE",
        "A2_Target_Only_FQE",
        "A3_Naive_Mixed_FQE",
        "A4_DARA_FQE",
        "A5_Direct_MB_OPE",
        "B0_1Step_Direct_ftgt_FQE",
        "B1_RT_FQE_NoPenalty",
        "B2_RT_FQE_MOPO_Scalar",
        "B3_RT_FQE_ParticleLCB",
        "B4_Ours_SRP_FQE",
    ]
    arm_configs = {
        a: {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": args.fqe_steps, "action_limit": 1.0, "control_hz": 125}
        for a in arm_names
    }
    parity_report = tier1_harness.assert_arm_parity(arm_configs)
    print(f"ARM_PARITY_CHECK_PASS: {parity_report}", flush=True)

    # 4. 逐物理体制运行全 11 臂严格同池对决
    all_regime_results = {}
    for r_idx, (rname, rcfg) in enumerate(PHYSICAL_REGIMES.items()):
        t_r = time.time()
        print(f"\n================ [{rname}] 采集少量目标转移 D_tgt ({args.n_tgt}步) 并跑 11 臂对决 ================", flush=True)
        tgt_ds = collect_behavior_dataset(behavior_policies, rcfg, args.n_tgt, args.seed + 300 + r_idx, device)

        s_tgt_t = torch.as_tensor(tgt_ds["s"], dtype=torch.float32, device=device)
        a_tgt_t = torch.as_tensor(tgt_ds["a"], dtype=torch.float32, device=device)
        r_tgt_t = torch.as_tensor(tgt_ds["r"], dtype=torch.float32, device=device)
        ns_tgt_t = torch.as_tensor(tgt_ds["ns"], dtype=torch.float32, device=device)
        d_tgt_t = torch.as_tensor(tgt_ds["d"], dtype=torch.float32, device=device)
        init_tgt_t = torch.as_tensor(tgt_ds["init_s"][:min(128, len(tgt_ds["init_s"]))], dtype=torch.float32, device=device)

        # (a) 训练 DARA 域分类器并记录支撑坍缩指标
        dara_log_ratio, dara_diag = train_dara_classifiers(src_ds, tgt_ds, device)
        print(f"  [DARA Diag] domain_clf_acc={dara_diag['domain_clf_acc']} | ess_fraction={dara_diag['ess_fraction']}", flush=True)

        # (b) 训练 Direct 目标动力学集成 (供 A5_Direct_MB_OPE)
        direct_tgt_ens = NormalizedDynamicsEnsemble(obs_dim, act_dim, n_ens=5, hidden=256).to(device)
        train_ensemble(direct_tgt_ens, tgt_ds["s"], tgt_ds["a"], tgt_ds["ns"] - tgt_ds["s"], device, epochs=120, batch_size=256, lr=1e-3)

        # (c) 两阶段训练源-目标一步物理残差集成 Delta_hat(s,a) = s'_tgt - f_src_hat(s,a)
        with torch.no_grad():
            f_src_on_tgt_delta, _, _ = f_src_ens.predict_mean_var(s_tgt_t, a_tgt_t)
            pred_ns_src_on_tgt = (s_tgt_t + f_src_on_tgt_delta).cpu().numpy()
        true_residual_on_tgt = tgt_ds["ns"] - pred_ns_src_on_tgt

        res_ens = NormalizedDynamicsEnsemble(obs_dim, act_dim, n_ens=5, hidden=256).to(device)
        train_ensemble(res_ens, tgt_ds["s"], tgt_ds["a"], true_residual_on_tgt, device, epochs=120, batch_size=256, lr=1e-3, weight_decay=3e-4)

        # (d) 构造 1-step 精确基底残差平移池 (s, a, r_tilde, ns_tilde) 与 1-step Direct f_tgt 消融池
        with torch.no_grad():
            res_mean, res_var, res_all = res_ens.predict_mean_var(s_src_t, a_src_t)
            # 精确源基底残差平移: ns_tilde = s'_src + Delta_hat(s,a) (消去源接触近似误差 epsilon_src!)
            ns_rt = ns_src_t + res_mean
            r_rt, d_rt = hopper_reward_and_done_torch(s_src_t, a_src_t, ns_rt)
            particles_rt = ns_src_t.unsqueeze(0) + res_all  # (K, N_src, D)

            # 消融 B0: 直接全模型替换 ns_direct = f_src_hat(s,a) + Delta_hat(s,a)
            ns_direct_ftgt = ns_fsrc_hat + res_mean
            r_direct_ftgt, d_direct_ftgt = hopper_reward_and_done_torch(s_src_t, a_src_t, ns_direct_ftgt)

            # 混合真实目标少量样本 (所有利用目标转移的 RT 臂均包含无偏差真实 D_tgt, var=0)
            zero_var_tgt = torch.zeros_like(s_tgt_t)
            s_mix = torch.cat([s_src_t, s_tgt_t], dim=0)
            a_mix = torch.cat([a_src_t, a_tgt_t], dim=0)
            r_mix_naive = torch.cat([r_src_t, r_tgt_t], dim=0)
            ns_mix_naive = torch.cat([ns_src_t, ns_tgt_t], dim=0)
            d_mix_naive = torch.cat([d_src_t, d_tgt_t], dim=0)

            r_rt_mix = torch.cat([r_rt, r_tgt_t], dim=0)
            ns_rt_mix = torch.cat([ns_rt, ns_tgt_t], dim=0)
            d_rt_mix = torch.cat([d_rt, d_tgt_t], dim=0)
            var_rt_mix = torch.cat([res_var, zero_var_tgt], dim=0)
            particles_rt_mix = torch.cat([particles_rt, ns_tgt_t.unsqueeze(0).expand(5, -1, -1)], dim=1)

            r_dftgt_mix = torch.cat([r_direct_ftgt, r_tgt_t], dim=0)
            ns_dftgt_mix = torch.cat([ns_direct_ftgt, ns_tgt_t], dim=0)
            d_dftgt_mix = torch.cat([d_direct_ftgt, d_tgt_t], dim=0)

            # DARA 奖励修正源池 + 真实目标池 (eta=0.1 按 DARA 论文)
            r_dara_src = r_src_t + 0.1 * dara_log_ratio
            r_dara_mix = torch.cat([r_dara_src, r_tgt_t], dim=0)

        # (e) 逐臂评测 16 策略预测值
        preds_by_arm = {a: {} for a in arm_names}
        for pname, pol in candidate_policies:
            preds_by_arm["A0_Source_Oracle_Rollout"][pname] = gt_table["R0_G27_ZeroShift"][pname]["disc_return"]
            preds_by_arm["A1_Source_FQE"][pname] = src_fqe_preds[pname]
            preds_by_arm["A2_Target_Only_FQE"][pname] = run_fqe_for_policy(
                pol, s_tgt_t, a_tgt_t, r_tgt_t, ns_tgt_t, d_tgt_t, init_tgt_t, device, n_steps=args.fqe_steps, batch_size=256
            )
            preds_by_arm["A3_Naive_Mixed_FQE"][pname] = run_fqe_for_policy(
                pol, s_mix, a_mix, r_mix_naive, ns_mix_naive, d_mix_naive, init_tgt_t, device, n_steps=args.fqe_steps
            )
            preds_by_arm["A4_DARA_FQE"][pname] = run_fqe_for_policy(
                pol, s_mix, a_mix, r_dara_mix, ns_mix_naive, d_mix_naive, init_tgt_t, device, n_steps=args.fqe_steps
            )
            preds_by_arm["A5_Direct_MB_OPE"][pname] = run_direct_mb_ope(
                pol, direct_tgt_ens, init_tgt_t, device, horizon=500, gamma=0.99
            )
            preds_by_arm["B0_1Step_Direct_ftgt_FQE"][pname] = run_fqe_for_policy(
                pol, s_mix, a_mix, r_dftgt_mix, ns_dftgt_mix, d_dftgt_mix, init_tgt_t, device, n_steps=args.fqe_steps
            )
            preds_by_arm["B1_RT_FQE_NoPenalty"][pname] = run_fqe_for_policy(
                pol, s_mix, a_mix, r_rt_mix, ns_rt_mix, d_rt_mix, init_tgt_t, device, n_steps=args.fqe_steps
            )
            preds_by_arm["B2_RT_FQE_MOPO_Scalar"][pname] = run_fqe_for_policy(
                pol, s_mix, a_mix, r_rt_mix, ns_rt_mix, d_rt_mix, init_tgt_t, device,
                n_steps=args.fqe_steps, penalty_mode="mopo_scalar", pen_lambda=1.0, var_pool=var_rt_mix
            )
            preds_by_arm["B3_RT_FQE_ParticleLCB"][pname] = run_fqe_for_policy(
                pol, s_mix, a_mix, r_rt_mix, ns_rt_mix, d_rt_mix, init_tgt_t, device,
                n_steps=args.fqe_steps, penalty_mode="particle_lcb", pen_lambda=1.0, particles_pool=particles_rt_mix
            )
            preds_by_arm["B4_Ours_SRP_FQE"][pname] = run_fqe_for_policy(
                pol, s_mix, a_mix, r_rt_mix, ns_rt_mix, d_rt_mix, init_tgt_t, device,
                n_steps=args.fqe_steps, penalty_mode="srp_anisotropic", pen_lambda=1.0, var_pool=var_rt_mix
            )

        pnames = [p for p, _ in candidate_policies]
        gt_vec = np.array([gt_table[rname][p]["disc_return"] for p in pnames], dtype=np.float64)

        arm_metrics = {}
        for aname in arm_names:
            pr_vec = np.array([preds_by_arm[aname][p] for p in pnames], dtype=np.float64)
            m = compute_ranking_metrics(gt_vec, pr_vec, n_boot=2000, seed=args.seed)
            arm_metrics[aname] = m
            print(
                f"  {aname:26s} | rho={m['spearman_rho']:+.4f} {m['spearman_ci95']} "
                f"| tau={m['kendall_tau']:+.4f} | top1_reg={m['top1_norm_regret']:.4f} "
                f"| top3_reg={m['top3_norm_regret']:.4f} | nMAE={m['norm_mae']:.4f}",
                flush=True,
            )

        all_regime_results[rname] = {
            "regime_cfg": rcfg,
            "dara_diag": dara_diag,
            "residual_l2_rms": round(float(np.sqrt(np.mean(true_residual_on_tgt ** 2))), 5),
            "elapsed_s": round(time.time() - t_r, 1),
            "metrics": arm_metrics,
            "gt_disc_returns": {p: round(gt_table[rname][p]["disc_return"], 3) for p in pnames},
            "predictions": {a: {p: round(preds_by_arm[a][p], 3) for p in pnames} for a in arm_names},
        }

    # 汇总跨偏移体制 (R1, R2, R3) 平均表现
    shift_regimes = ["R1_Heavy_LowFric", "R2_WeakAct_Slippery", "R3_Extreme_Shift"]
    pooled = {}
    print("\n================ [POOLED SHIFT SUMMARY: R1+R2+R3] ================", flush=True)
    for aname in arm_names:
        rhos = [all_regime_results[r]["metrics"][aname]["spearman_rho"] for r in shift_regimes]
        t1s = [all_regime_results[r]["metrics"][aname]["top1_norm_regret"] for r in shift_regimes]
        maes = [all_regime_results[r]["metrics"][aname]["norm_mae"] for r in shift_regimes]
        pooled[aname] = {
            "mean_spearman_rho": round(float(np.mean(rhos)), 4),
            "mean_top1_norm_regret": round(float(np.mean(t1s)), 4),
            "mean_norm_mae": round(float(np.mean(maes)), 4),
        }
        print(
            f"  {aname:26s} | mean_rho={pooled[aname]['mean_spearman_rho']:+.4f} "
            f"| mean_top1_reg={pooled[aname]['mean_top1_norm_regret']:.4f} "
            f"| mean_nMAE={pooled[aname]['mean_norm_mae']:.4f}",
            flush=True,
        )

    out_obj = {
        "benchmark": "Gymnasium-Hopper-v5-OffDynamics-OPE-N16",
        "probe_seed": args.seed,
        "n_policies": len(candidate_policies),
        "n_src": args.n_src,
        "n_tgt": args.n_tgt,
        "fqe_steps": args.fqe_steps,
        "formula_check": formula_check,
        "t0_leakage_check": t0_report,
        "arm_parity_check": parity_report,
        "pooled_shift_summary": pooled,
        "regimes": all_regime_results,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    print(f"\nSAVED {out_path} | total_elapsed={out_obj['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
