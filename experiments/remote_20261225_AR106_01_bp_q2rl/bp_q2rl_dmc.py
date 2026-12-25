#!/usr/bin/env python3
"""
AR106-01 (BP-Q2RL) Suite 2 — DMControl (cheetah-run d_a=6, quadruped-walk d_a=12) Stage-0a + Stage-0b Engine.

Directly tests BP-Q2RL vs Q2RL_Alpha1, Veto0_Q2RL_ZeroAdv, Veto1a, Veto1b, Veto1c_IBRL_Warmup,
Veto1d_ScaleNorm_ZeroLearn, TD3_Scratch, Abl1_StdOnly_GlobalAlpha, Abl2_StateAlpha_NoStd
in a 100% SOLVABLE continuous-control regime (where online TD3 learns cleanly above the suboptimal/
dynamics-shifted prior pi_0, zero floor dead-zone!), across both:
  - R_scale=0.004 (Q* ~ O(1..2), exact Theorem 1 chi^2_{d_a} dimensional singularity scale)
  - R_scale=1.0   (official unscaled DMControl reward, Q* ~ O(50..100))

Authentic suboptimal/dynamics-shifted prior pi_0: trained on nominal physics (friction=1.0, mass=1.0)
via real short-horizon TD3 rollouts -> MLE Gaussian BC -> ALL offline trajectories permanently discarded.
Online evaluation/training mixes nominal physics (S_+) and shifted physics (S_-: low friction 0.25,
mass 1.8x) with bit-identical t=0 observations (assert_zero_t0_leakage verified at atol=1e-6).

Strict torch.float32 (allow_tf32=False), identical physical GPU across all compared arms,
assert_arm_parity (5 keys), probe_seeds=[101, 102, 103] strictly disjoint from holdout=[201..205].
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from experiments.common import tier1_harness
except ImportError:
    import tier1_harness


PROBE_SEEDS = [101, 102, 103]
HOLDOUT_SEEDS = [201, 202, 203, 204, 205]

ALL_DMC_ARMS = [
    "Q2RL_Alpha1",
    "Veto0_Q2RL_ZeroAdv",
    "Veto1a_Q2RL_GlobalAlpha",
    "Veto1b_Q2RL_DecayAlpha",
    "Veto1c_IBRL_Warmup",
    "Veto1d_ScaleNorm_ZeroLearn",
    "TD3_Scratch",
    "Ours_BP_Q2RL_TD",
    "Ours_BP_Q2RL_Adv",
    "Abl1_StdOnly_GlobalAlpha",
    "Abl2_StateAlpha_NoStd",
]


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    sum_pos = float(np.sum(ranks[labels == 1]))
    return float((sum_pos - 0.5 * len(pos) * (len(pos) + 1.0)) / (len(pos) * len(neg)))


def flatten_dmc_obs(obs_dict: dict[str, Any]) -> np.ndarray:
    parts = [np.asarray(v, dtype=np.float32).ravel() for _, v in sorted(obs_dict.items())]
    return np.concatenate(parts, axis=0).astype(np.float32)


class DMControlShiftedEnv:
    """
    DMControl wrapper with action_repeat=2 (max_steps=500 -> raw episode return in [0, 500])
    and authentic physical dynamics regimes:
      regime=0 (S_+): nominal friction (1.0x) and nominal body mass (1.0x)
      regime=1 (S_-): shifted physics (0.25x floor friction, 1.8x body mass)
    At t=0, physics parameters do not leak into initial qpos/qvel -> zero t=0 side-channel leakage.
    """

    def __init__(self, domain: str, task: str, seed: int, reward_scale: float = 0.004, action_repeat: int = 2, max_steps: int = 250):
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.reward_scale = float(reward_scale)
        self.action_repeat = int(action_repeat)
        self.max_steps = int(max_steps)
        self.env = suite.load(domain, task, task_kwargs={"random": int(seed)})
        self._orig_friction = self.env.physics.model.geom_friction.copy()
        self._orig_mass = self.env.physics.model.body_mass.copy()
        self.action_dim = int(self.env.action_spec().shape[0])
        ts = self.env.reset()
        self.obs_dim = int(flatten_dmc_obs(ts.observation).shape[0])
        self.action_limit = 1.0
        self.control_hz = float(1.0 / (self.env.control_timestep() * self.action_repeat))
        self._step_count = 0
        self._cur_regime = 0

    def reset_regime(self, regime: int, ep_seed: int) -> np.ndarray:
        import mujoco

        self._cur_regime = int(regime)
        self.env.task._random = np.random.RandomState(int(ep_seed))
        # Always settle initial pose under nominal physics so t=0 observation has ZERO side-channel leakage!
        self.env.physics.model.geom_friction[:] = self._orig_friction
        self.env.physics.model.body_mass[:] = self._orig_mass
        mujoco.mj_setConst(self.env.physics.model.ptr, self.env.physics.data.ptr)
        self._step_count = 0
        ts = self.env.reset()
        o0 = flatten_dmc_obs(ts.observation)
        if self._cur_regime == 1:
            self.env.physics.model.geom_friction[:] = self._orig_friction * 0.25
            self.env.physics.model.body_mass[:] = self._orig_mass * 1.80
            mujoco.mj_setConst(self.env.physics.model.ptr, self.env.physics.data.ptr)
        return o0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, float, bool, bool]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        raw_r = 0.0
        last = False
        for _ in range(self.action_repeat):
            ts = self.env.step(act)
            raw_r += float(ts.reward or 0.0)
            if ts.last():
                last = True
                break
        self._step_count += 1
        truncated = last or (self._step_count >= self.max_steps)
        # DMControl locomotion tasks have no early failure termination -> done_bootstrap=0.0
        return flatten_dmc_obs(ts.observation), raw_r * self.reward_scale, raw_r, False, truncated

    def parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": round(self.control_hz, 4),
        }


# ---------------------------------------------------------------------------
# Networks (Identical FP32 TD3 + Frozen Gaussian Prior + Surgically Fixed StateAlphaHead)
# ---------------------------------------------------------------------------
class GaussianBCPrior(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.act_dim = act_dim
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Linear(hidden, act_dim)

    def set_obs_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(torch.clamp(std, min=1e-3))

    def dist_params(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net((s - self.obs_mean) / self.obs_std)
        mu = torch.tanh(self.mu_head(h))
        log_std = -2.8 + 2.3 * torch.sigmoid(self.log_std_head(h))
        return mu, log_std

    def nll_loss(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        mu, log_std = self.dist_params(s)
        z = (a - mu) * torch.exp(-log_std)
        return 0.5 * torch.sum(z ** 2 + 2.0 * log_std + math.log(2.0 * math.pi), dim=-1).mean()

    @torch.no_grad()
    def sample_and_stats(self, s: torch.Tensor, argmax: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.dist_params(s)
        std = torch.exp(log_std)
        if argmax:
            a = mu
            z_sq = torch.zeros(s.shape[0], dtype=torch.float32, device=s.device)
        else:
            eps = torch.randn_like(mu)
            a = mu + std * eps
            z_sq = torch.sum(eps ** 2, dim=-1)
        u0 = 0.5 * (float(self.act_dim) - z_sq)
        sig_u = torch.full((s.shape[0],), math.sqrt(0.5 * self.act_dim), dtype=torch.float32, device=s.device)
        return torch.clamp(a, -1.0, 1.0), u0, sig_u

    @torch.no_grad()
    def u0_and_sigma(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.dist_params(s)
        z_sq = torch.sum(((a - mu) * torch.exp(-log_std)) ** 2, dim=-1)
        u0 = 0.5 * (float(self.act_dim) - z_sq)
        sig_u = torch.full((s.shape[0],), math.sqrt(0.5 * self.act_dim), dtype=torch.float32, device=s.device)
        return u0, sig_u


class MLPValue(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


class TwinQCritic(nn.Module):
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

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def min_q(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(s, a)
        return torch.minimum(q1, q2)


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, expl_noise: float = 0.1):
        super().__init__()
        self.expl_noise = expl_noise
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(s))

    def act(self, s: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        mu = self.forward(s)
        if deterministic:
            return mu
        return torch.clamp(mu + self.expl_noise * torch.randn_like(mu), -1.0, 1.0)


class StateAlphaHead(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128, state_adaptive: bool = True):
        super().__init__()
        self.state_adaptive = state_adaptive
        if state_adaptive:
            self.trunk = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            )
            self.g_head = nn.Linear(hidden, 1)
            nn.init.zeros_(self.g_head.weight)
            nn.init.constant_(self.g_head.bias, -2.0)
            self.b_head = nn.Linear(hidden, 1)
            nn.init.zeros_(self.b_head.weight)
            nn.init.zeros_(self.b_head.bias)
        else:
            self.g_param = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
            self.b_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, s: torch.Tensor, sigma_ema: float) -> tuple[torch.Tensor, torch.Tensor]:
        if self.state_adaptive:
            h = self.trunk(s)
            return sigma_ema * F.softplus(self.g_head(h)).squeeze(-1), sigma_ema * self.b_head(h).squeeze(-1)
        B = s.shape[0]
        return (sigma_ema * F.softplus(self.g_param)).expand(B), (sigma_ema * self.b_param).expand(B)


class ReplayBuffer:
    def __init__(self, cap: int, obs_dim: int, act_dim: int):
        self.cap = cap
        self.s = np.zeros((cap, obs_dim), dtype=np.float32)
        self.a = np.zeros((cap, act_dim), dtype=np.float32)
        self.r = np.zeros((cap,), dtype=np.float32)
        self.sp = np.zeros((cap, obs_dim), dtype=np.float32)
        self.d = np.zeros((cap,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, sp, d):
        self.s[self.ptr] = s; self.a[self.ptr] = a; self.r[self.ptr] = r; self.sp[self.ptr] = sp; self.d[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, bs: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=bs)
        return (
            torch.tensor(self.s[idx], dtype=torch.float32, device=device),
            torch.tensor(self.a[idx], dtype=torch.float32, device=device),
            torch.tensor(self.r[idx], dtype=torch.float32, device=device),
            torch.tensor(self.sp[idx], dtype=torch.float32, device=device),
            torch.tensor(self.d[idx], dtype=torch.float32, device=device),
        )


def standardize_u(u0: torch.Tensor, sig_u: torch.Tensor, tau_u: float = 3.0) -> torch.Tensor:
    return tau_u * torch.tanh(u0 / (tau_u * torch.clamp(sig_u, min=1e-4)))


# ---------------------------------------------------------------------------
# Authentic Nominal-Physics Prior Training -> Permanent Offline Dataset Discard
# ---------------------------------------------------------------------------
def train_nominal_dmc_prior(
    domain: str, task: str, seed: int, device: torch.device, max_steps: int = 250
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Trains an authentic mid-level TD3 policy on NOMINAL physics (regime 0) for 25k steps,
    collects 20 real trajectories, distills a Gaussian MLP prior pi_0 via MLE, evaluates it on
    both nominal (S_+) and shifted (S_-) physics, and PERMANENTLY DISCARDS all offline trajectories!
    """
    tier1_harness.enforce_strict_fp32(seed=seed + 9000, deterministic=True)
    env = DMControlShiftedEnv(domain, task, seed=seed + 9000, reward_scale=1.0, action_repeat=2, max_steps=max_steps)
    obs_dim, act_dim = env.obs_dim, env.action_dim
    critic = TwinQCritic(obs_dim, act_dim, 256).to(device)
    critic_t = TwinQCritic(obs_dim, act_dim, 256).to(device); critic_t.load_state_dict(critic.state_dict())
    actor = DeterministicActor(obs_dim, act_dim, 256, expl_noise=0.15).to(device)
    actor_t = DeterministicActor(obs_dim, act_dim, 256, expl_noise=0.15).to(device); actor_t.load_state_dict(actor.state_dict())
    oq = torch.optim.Adam(critic.parameters(), lr=3e-4)
    op = torch.optim.Adam(actor.parameters(), lr=3e-4)
    buf = ReplayBuffer(35000, obs_dim, act_dim)
    rng = np.random.default_rng(seed + 9000)

    steps = 0
    ep = 0
    n_pretrain = 22_000 if domain == "cheetah" else 30_000
    while steps < n_pretrain:
        o = env.reset_regime(0, ep_seed=seed * 1000 + ep)
        ep += 1
        for _ in range(max_steps):
            if steps < 2000:
                a = rng.uniform(-1.0, 1.0, size=(act_dim,)).astype(np.float32)
            else:
                with torch.no_grad():
                    a = actor.act(torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0), deterministic=False)[0].cpu().numpy()
            on, r, _, term, trunc = env.step(a)
            buf.add(o, a, r, on, 0.0)
            o = on
            steps += 1
            if buf.size >= 1000 and steps % 2 == 0:
                for _ in range(2):
                    sb, ab, rb, spb, db = buf.sample(256, device)
                    with torch.no_grad():
                        ap = torch.clamp(actor_t.forward(spb) + torch.clamp(0.2 * torch.randn_like(ab), -0.5, 0.5), -1.0, 1.0)
                        y = rb + 0.99 * (1.0 - db) * critic_t.min_q(spb, ap)
                    q1, q2 = critic(sb, ab)
                    lq = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                    oq.zero_grad(); lq.backward(); oq.step()
                    lp = -critic.min_q(sb, actor.forward(sb)).mean()
                    op.zero_grad(); lp.backward(); op.step()
                    with torch.no_grad():
                        for p, pt in zip(critic.parameters(), critic_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)
                        for p, pt in zip(actor.parameters(), actor_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)
            if term or trunc or steps >= n_pretrain:
                break

    # Roll out 20 authentic nominal trajectories to train Gaussian BC prior pi_0
    demo_o, demo_a = [], []
    for ep_i in range(20):
        o = env.reset_regime(0, ep_seed=seed * 2000 + ep_i)
        for _ in range(max_steps):
            with torch.no_grad():
                a = actor.act(torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0), deterministic=False)[0].cpu().numpy()
            demo_o.append(o.copy()); demo_a.append(a.copy())
            o, _, _, term, trunc = env.step(a)
            if term or trunc:
                break

    Xo = torch.tensor(np.asarray(demo_o, dtype=np.float32), dtype=torch.float32, device=device)
    Xa = torch.tensor(np.asarray(demo_a, dtype=np.float32), dtype=torch.float32, device=device)
    prior = GaussianBCPrior(obs_dim, act_dim, 256).to(device)
    prior.set_obs_norm(Xo.mean(0), Xo.std(0))
    opt_b = torch.optim.Adam(prior.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(2500):
        idx = torch.randint(0, Xo.shape[0], (256,), device=device)
        loss = prior.nll_loss(Xo[idx], Xa[idx])
        opt_b.zero_grad(); loss.backward(); opt_b.step()
    prior.eval()

    # Evaluate zero-shot prior return on S_+ (nominal) vs S_- (shifted friction/mass)
    max_raw = float(max_steps * env.action_repeat)
    rets_p, rets_m = [], []
    for reg, out_l in ((0, rets_p), (1, rets_m)):
        for i in range(5):
            o = env.reset_regime(reg, ep_seed=880_000 + seed * 100 + i)
            tot_raw = 0.0
            for _ in range(max_steps):
                with torch.no_grad():
                    a, _, _ = prior.sample_and_stats(torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0), argmax=False)
                o, _, raw_r, term, trunc = env.step(a[0].cpu().numpy())
                tot_raw += raw_r
                if term or trunc:
                    break
            out_l.append(100.0 * tot_raw / max_raw)

    n_trans = int(Xo.shape[0])
    del demo_o, demo_a, Xo, Xa, buf
    meta = {
        "domain": domain,
        "task": task,
        "d_a": act_dim,
        "obs_dim": obs_dim,
        "demo_transitions_discarded": n_trans,
        "offline_dataset_retained_for_rl": 0,
        "prior_init_norm_ret_s_plus_pct": round(float(np.mean(rets_p)), 2),
        "prior_init_norm_ret_s_minus_pct": round(float(np.mean(rets_m)), 2),
        "prior_init_norm_ret_mean_pct": round(0.5 * float(np.mean(rets_p) + np.mean(rets_m)), 2),
    }
    return {k: v.detach().cpu() for k, v in prior.state_dict().items()}, meta


# ---------------------------------------------------------------------------
# Single-Arm Online RL Training Loop (Strict FP32, TD3 Backbone)
# ---------------------------------------------------------------------------
def run_single_dmc_arm(
    arm: str,
    domain: str,
    task: str,
    seed: int,
    reward_scale: float,
    prior_state: dict[str, Any],
    total_steps: int = 80_000,
    max_steps: int = 250,
    warmup_episodes: int = 12,
    gamma: float = 0.99,
    tau_u: float = 3.0,
    lambda_alpha: float = 1e-2,
    eval_every: int = 20_000,
) -> dict[str, Any]:
    t0 = time.time()
    torch.set_num_threads(1)
    fp32_info = tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = DMControlShiftedEnv(domain, task, seed=seed * 100 + 3, reward_scale=reward_scale, action_repeat=2, max_steps=max_steps)
    eval_env = DMControlShiftedEnv(domain, task, seed=seed * 100 + 9, reward_scale=reward_scale, action_repeat=2, max_steps=max_steps)
    obs_dim, act_dim = env.obs_dim, env.action_dim
    max_raw = float(max_steps * env.action_repeat)

    prior = GaussianBCPrior(obs_dim, act_dim, 256).to(device)
    prior.load_state_dict({k: v.to(device) for k, v in prior_state.items()})
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    critic = TwinQCritic(obs_dim, act_dim, 256).to(device)
    critic_t = TwinQCritic(obs_dim, act_dim, 256).to(device); critic_t.load_state_dict(critic.state_dict())
    actor = DeterministicActor(obs_dim, act_dim, 256, expl_noise=0.1).to(device)
    actor_t = DeterministicActor(obs_dim, act_dim, 256, expl_noise=0.1).to(device); actor_t.load_state_dict(actor.state_dict())
    opt_q = torch.optim.Adam(critic.parameters(), lr=3e-4)
    opt_pi = torch.optim.Adam(actor.parameters(), lr=3e-4)

    uses_q2rl = arm in (
        "Q2RL_Alpha1", "Veto0_Q2RL_ZeroAdv", "Veto1a_Q2RL_GlobalAlpha", "Veto1b_Q2RL_DecayAlpha",
        "Veto1d_ScaleNorm_ZeroLearn", "Ours_BP_Q2RL_TD", "Ours_BP_Q2RL_Adv",
        "Abl1_StdOnly_GlobalAlpha", "Abl2_StateAlpha_NoStd",
    )
    uses_ibrl = arm == "Veto1c_IBRL_Warmup"
    uses_warmup = uses_q2rl or uses_ibrl
    use_state_alpha = arm in ("Ours_BP_Q2RL_TD", "Ours_BP_Q2RL_Adv", "Abl2_StateAlpha_NoStd")
    use_learned_alpha = arm in ("Veto1a_Q2RL_GlobalAlpha", "Ours_BP_Q2RL_TD", "Ours_BP_Q2RL_Adv", "Abl1_StdOnly_GlobalAlpha", "Abl2_StateAlpha_NoStd")
    use_std_u = arm in ("Ours_BP_Q2RL_TD", "Ours_BP_Q2RL_Adv", "Abl1_StdOnly_GlobalAlpha")
    calib_mode = "td" if arm == "Ours_BP_Q2RL_TD" else "adv"

    v_bc = MLPValue(obs_dim, 256).to(device)
    v_psi = MLPValue(obs_dim, 256).to(device)
    v_psi_t = MLPValue(obs_dim, 256).to(device); v_psi_t.load_state_dict(v_psi.state_dict())
    opt_vpsi = torch.optim.Adam(v_psi.parameters(), lr=3e-4)

    calib_head = StateAlphaHead(obs_dim, 128, state_adaptive=use_state_alpha).to(device)
    opt_calib = torch.optim.Adam(calib_head.parameters(), lr=1e-3)
    sigma_y_ema = max(reward_scale * 20.0, 1e-3)
    sigma_g_warm = sigma_y_ema

    buf = ReplayBuffer(total_steps + warmup_episodes * max_steps + 2000, obs_dim, act_dim)
    rng = np.random.default_rng(seed + 17)

    # Phase A: Identical 12-rollout pi_0 warmup (half nominal S_+, half shifted S_-)
    if uses_warmup:
        ws, wa, wg = [], [], []
        for ep_i in range(warmup_episodes):
            reg = ep_i % 2
            o = env.reset_regime(reg, ep_seed=seed * 10_000 + ep_i)
            es, ea, er = [], [], []
            for _ in range(max_steps):
                with torch.no_grad():
                    a_t, _, _ = prior.sample_and_stats(torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0), argmax=False)
                act = a_t[0].cpu().numpy()
                on, r_s, _, term, trunc = env.step(act)
                buf.add(o, act, r_s, on, 0.0)
                es.append(o.copy()); ea.append(act.copy()); er.append(r_s)
                o = on
                if term or trunc:
                    break
            G = 0.0
            eg = [0.0] * len(er)
            for k in range(len(er) - 1, -1, -1):
                G = er[k] + gamma * G
                eg[k] = G
            ws.extend(es); wa.extend(ea); wg.extend(eg)

        Ws = torch.tensor(np.asarray(ws, dtype=np.float32), dtype=torch.float32, device=device)
        Wa = torch.tensor(np.asarray(wa, dtype=np.float32), dtype=torch.float32, device=device)
        Wg = torch.tensor(np.asarray(wg, dtype=np.float32), dtype=torch.float32, device=device)

        if uses_q2rl:
            opt_vbc = torch.optim.Adam(v_bc.parameters(), lr=1e-3, weight_decay=1e-4)
            for _ in range(300):
                idx = torch.randint(0, Ws.shape[0], (256,), device=device)
                lv = F.mse_loss(v_bc(Ws[idx]), Wg[idx])
                opt_vbc.zero_grad(); lv.backward(); opt_vbc.step()
            v_bc.eval()
            for p in v_bc.parameters(): p.requires_grad_(False)
            v_psi.load_state_dict(v_bc.state_dict())
            v_psi_t.load_state_dict(v_bc.state_dict())
            with torch.no_grad():
                mc_res = Wg - v_bc(Ws)
                sigma_g_warm = float(torch.std(mc_res).item() + 1e-6)
                sigma_y_ema = max(sigma_g_warm, 1e-4)
                u0_w, sigu_w = prior.u0_and_sigma(Ws, Wa)
                uf_w = standardize_u(u0_w, sigu_w, tau_u) if use_std_u else u0_w
            if use_learned_alpha:
                for _ in range(150):
                    idx = torch.randint(0, Ws.shape[0], (256,), device=device)
                    ap, bp = calib_head(Ws[idx], sigma_y_ema)
                    lc = torch.mean((mc_res[idx] - bp - ap * uf_w[idx]) ** 2) + lambda_alpha * torch.mean(ap ** 2)
                    opt_calib.zero_grad(); lc.backward(); opt_calib.step()

        # Identical Bellman TD critic warmup across ALL warmup arms
        for _ in range(250):
            sb, ab, rb, spb, db = buf.sample(256, device)
            with torch.no_grad():
                ap_bc, _, _ = prior.sample_and_stats(spb, argmax=False)
                y = rb + gamma * (1.0 - db) * critic_t.min_q(spb, ap_bc)
            q1, q2 = critic(sb, ab)
            lq = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_q.zero_grad(); lq.backward(); opt_q.step()
            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_t.parameters()): pt.data.mul_(0.99).add_(0.01 * p.data)

    @torch.no_grad()
    def get_alpha_u(s_t: torch.Tensor, u0: torch.Tensor, sig_u: torch.Tensor, step_now: int):
        B = s_t.shape[0]
        if arm == "Q2RL_Alpha1":
            return torch.ones(B, dtype=torch.float32, device=device), u0
        if arm == "Veto0_Q2RL_ZeroAdv":
            return torch.zeros(B, dtype=torch.float32, device=device), u0
        if arm == "Veto1b_Q2RL_DecayAlpha":
            return torch.full((B,), math.exp(-float(step_now) / 20_000.0), dtype=torch.float32, device=device), u0
        if arm == "Veto1d_ScaleNorm_ZeroLearn":
            return sigma_g_warm / torch.clamp(sig_u, min=1e-4), u0
        a_vec, _ = calib_head(s_t, max(sigma_y_ema, 1e-4))
        u_eff = standardize_u(u0, sig_u, tau_u) if use_std_u else u0
        return a_vec, u_eff

    @torch.no_grad()
    def select_action(obs_np: np.ndarray, step_now: int, det_rl: bool = False):
        s_t = torch.tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        a_rl = actor.act(s_t, deterministic=det_rl)
        if arm == "TD3_Scratch":
            return a_rl[0].cpu().numpy(), (False, False, False, False, 0.0)
        a_bc, u0, sig_u = prior.sample_and_stats(s_t, argmax=False)
        q_rl_arl = float(critic.min_q(s_t, a_rl).item())
        q_rl_abc = float(critic.min_q(s_t, a_bc).item())
        if uses_ibrl:
            pick_bc = q_rl_abc >= q_rl_arl
            return (a_bc if pick_bc else a_rl)[0].cpu().numpy(), (pick_bc, q_rl_arl > q_rl_abc, False, False, 0.0)
        vbc_v = float(v_bc(s_t).item())
        a_v, u_eff = get_alpha_u(s_t, u0, sig_u, step_now)
        q_prior = vbc_v + float((a_v * u_eff).item())
        pick_bc = q_prior >= q_rl_arl
        q_better = q_rl_arl > q_rl_abc
        vbc_ov = (vbc_v >= q_rl_arl) and q_better and pick_bc
        au_ov = (vbc_v < q_rl_arl) and q_better and pick_bc
        return (a_bc if pick_bc else a_rl)[0].cpu().numpy(), (pick_bc, q_better, vbc_ov, au_ov, float(a_v.item()))

    def evaluate(step_now: int, n_per_reg: int = 5) -> dict[str, Any]:
        ret_p, ret_m = [], []
        ap_l, am_l = [], []
        lt_all, lau_all, lvbc_all = [], [], []
        for reg, rlist, alist in ((0, ret_p, ap_l), (1, ret_m, am_l)):
            for i in range(n_per_reg):
                o = eval_env.reset_regime(reg, ep_seed=500_000 + seed * 1000 + reg * 100 + i)
                tot_raw = 0.0
                for _ in range(max_steps):
                    act, (pbc, qb, vov, aov, aval) = select_action(o, step_now, det_rl=True)
                    alist.append(aval)
                    if qb:
                        lt_all.append(1.0 if pbc else 0.0)
                        lau_all.append(1.0 if aov else 0.0)
                        lvbc_all.append(1.0 if vov else 0.0)
                    o, _, raw_r, term, trunc = eval_env.step(act)
                    tot_raw += raw_r
                    if term or trunc:
                        break
                rlist.append(100.0 * tot_raw / max_raw)
        auroc = compute_auroc(np.asarray(ap_l + am_l), np.asarray([1]*len(ap_l) + [0]*len(am_l)))
        ratio = float(np.mean(ap_l) / (np.mean(am_l) + 1e-6))
        def sm(x): return round(float(np.mean(x)), 4) if x else 0.0
        return {
            "step": step_now,
            "norm_ret_pct": round(0.5 * float(np.mean(ret_p) + np.mean(ret_m)), 2),
            "norm_ret_s_plus_pct": round(float(np.mean(ret_p)), 2),
            "norm_ret_s_minus_pct": round(float(np.mean(ret_m)), 2),
            "alpha_ratio": round(ratio, 4),
            "alpha_auroc": round(auroc, 4),
            "lockin_total": sm(lt_all),
            "lockin_alpha_u0": sm(lau_all),
            "lockin_vbc": sm(lvbc_all),
        }

    eval_curve = [evaluate(0, n_per_reg=4)]
    next_eval = eval_every
    late_tot, late_au, late_vbc = [], [], []
    steps = 0
    ep_i = 0

    while steps < total_steps:
        reg = ep_i % 2
        o = env.reset_regime(reg, ep_seed=seed * 100_000 + ep_i)
        ep_i += 1
        for _ in range(max_steps):
            if steps >= total_steps:
                break
            if arm == "TD3_Scratch" and steps < 1000:
                act = rng.uniform(-1.0, 1.0, size=(act_dim,)).astype(np.float32)
                pbc, qb, vov, aov = False, False, False, False
            else:
                act, (pbc, qb, vov, aov, _) = select_action(o, steps, det_rl=False)
            if steps >= int(0.8 * total_steps) and qb:
                late_tot.append(1.0 if pbc else 0.0)
                late_au.append(1.0 if aov else 0.0)
                late_vbc.append(1.0 if vov else 0.0)
            on, r_s, _, term, trunc = env.step(act)
            buf.add(o, act, r_s, on, 0.0)
            o = on
            steps += 1

            if buf.size >= 1000 and steps % 2 == 0:
                for _ in range(2):
                    sb, ab, rb, spb, db = buf.sample(256, device)
                    with torch.no_grad():
                        ap_rl = torch.clamp(actor_t.forward(spb) + torch.clamp(0.2 * torch.randn_like(ab), -0.5, 0.5), -1.0, 1.0)
                        q_rl_n = critic_t.min_q(spb, ap_rl)
                        if uses_ibrl:
                            ap_bc, _, _ = prior.sample_and_stats(spb, argmax=False)
                            q_n = torch.maximum(q_rl_n, critic_t.min_q(spb, ap_bc))
                        elif uses_q2rl:
                            ap_bc, u0p, sigp = prior.sample_and_stats(spb, argmax=False)
                            avp, uep = get_alpha_u(spb, u0p, sigp, steps)
                            pick_p = (v_bc(spb) + avp * uep) >= q_rl_n
                            q_n = torch.where(pick_p, critic_t.min_q(spb, ap_bc), q_rl_n)
                        else:
                            q_n = q_rl_n
                        y = rb + gamma * (1.0 - db) * q_n
                    q1, q2 = critic(sb, ab)
                    lq = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                    opt_q.zero_grad(); lq.backward(); opt_q.step()

                    lp = -critic.min_q(sb, actor.forward(sb)).mean()
                    opt_pi.zero_grad(); lp.backward(); opt_pi.step()

                    with torch.no_grad():
                        for p, pt in zip(critic.parameters(), critic_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)
                        for p, pt in zip(actor.parameters(), actor_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)

                    if use_learned_alpha:
                        if calib_mode == "td":
                            with torch.no_grad():
                                yv = rb + gamma * (1.0 - db) * v_psi_t(spb)
                            lv = F.mse_loss(v_psi(sb), yv)
                            opt_vpsi.zero_grad(); lv.backward(); opt_vpsi.step()
                            with torch.no_grad():
                                for p, pt in zip(v_psi.parameters(), v_psi_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)
                                y_cal = rb + gamma * (1.0 - db) * v_psi_t(spb) - v_psi(sb)
                        else:
                            with torch.no_grad():
                                v_rl = critic.min_q(sb, actor.forward(sb))
                                y_cal = critic.min_q(sb, ab) - v_rl
                        with torch.no_grad():
                            sy = float(torch.std(y_cal).item())
                            if math.isfinite(sy) and sy > 1e-6:
                                sigma_y_ema = 0.99 * sigma_y_ema + 0.01 * sy
                            u0b, sigb = prior.u0_and_sigma(sb, ab)
                            ufb = standardize_u(u0b, sigb, tau_u) if use_std_u else u0b
                        ap, bp = calib_head(sb, max(sigma_y_ema, 1e-4))
                        lc = torch.mean((y_cal.detach() - bp - ap * ufb) ** 2) + lambda_alpha * torch.mean(ap ** 2)
                        opt_calib.zero_grad(); lc.backward(); opt_calib.step()

            if steps >= next_eval:
                eval_curve.append(evaluate(steps, n_per_reg=6 if steps >= total_steps else 4))
                next_eval += eval_every
            if term or trunc:
                break

    if eval_curve[-1]["step"] < total_steps:
        eval_curve.append(evaluate(total_steps, n_per_reg=6))

    fin = eval_curve[-1]
    auc = round(float(np.mean([e["norm_ret_pct"] for e in eval_curve])), 2)
    def sm(x): return round(100.0 * float(np.mean(x)), 2) if x else 0.0
    res = {
        "arm": arm,
        "domain": domain,
        "task": task,
        "seed": seed,
        "reward_scale": reward_scale,
        "final_norm_ret_pct": fin["norm_ret_pct"],
        "final_s_plus_pct": fin["norm_ret_s_plus_pct"],
        "final_s_minus_pct": fin["norm_ret_s_minus_pct"],
        "norm_auc_pct": auc,
        "alpha_ratio": fin["alpha_ratio"],
        "alpha_auroc": fin["alpha_auroc"],
        "late_lockin_total_pct": sm(late_tot),
        "late_lockin_alpha_u0_pct": sm(late_au),
        "late_lockin_vbc_pct": sm(late_vbc),
        "eval_curve": eval_curve,
        "elapsed_sec": round(time.time() - t0, 2),
        "fp32_guard": fp32_info,
    }
    print(
        f"[{domain}-{task}|R={reward_scale}|s{seed}|{arm:26s}] Ret={res['final_norm_ret_pct']:5.1f}% "
        f"(S+={res['final_s_plus_pct']:5.1f}%, S-={res['final_s_minus_pct']:5.1f}%) AUC={auc:5.1f}% | "
        f"Lock={res['late_lockin_total_pct']:4.1f}% [a*u={res['late_lockin_alpha_u0_pct']:4.1f}%, Vbc={res['late_lockin_vbc_pct']:4.1f}%] | "
        f"aRatio={res['alpha_ratio']:5.2f}x AUROC={res['alpha_auroc']:.3f} ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res


def _worker(kw: dict[str, Any]) -> dict[str, Any]:
    return run_single_dmc_arm(**kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=str, default="cheetah")
    ap.add_argument("--task", type=str, default="run")
    ap.add_argument("--reward-scale", type=float, default=0.004)
    ap.add_argument("--seeds", nargs="+", type=int, default=PROBE_SEEDS)
    ap.add_argument("--arms", nargs="+", default=ALL_DMC_ARMS)
    ap.add_argument("--total-steps", type=int, default=80_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    if set(args.seeds) & set(HOLDOUT_SEEDS):
        raise AssertionError("G5 violation: seed overlap")

    t0 = time.time()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 10s hard assertions: bit-identical t=0 across nominal (S_+) vs shifted (S_-) AND 5-key arm parity
    chk = DMControlShiftedEnv(args.domain, args.task, seed=args.seeds[0], reward_scale=args.reward_scale)
    o_nom = chk.reset_regime(0, ep_seed=12345)
    o_shf = chk.reset_regime(1, ep_seed=12345)
    t0_leakage = tier1_harness.assert_zero_t0_leakage({"nominal_S_plus": o_nom, "shifted_S_minus": o_shf}, atol=1e-6)
    arm_parity = tier1_harness.assert_arm_parity({a: chk.parity_config() for a in args.arms})
    print(f"DMC HARD ASSERTS PASSED: {t0_leakage} | {arm_parity}", flush=True)

    prior_bank = {}
    prior_meta = {}
    for s in args.seeds:
        p_state, p_meta = train_nominal_dmc_prior(args.domain, args.task, s, device)
        prior_bank[s] = p_state
        prior_meta[f"s{s}"] = p_meta
        print(f"DMC PRIOR READY [{args.domain}-{args.task}|s{s}]: {p_meta}", flush=True)

    jobs = [
        {
            "arm": arm, "domain": args.domain, "task": args.task, "seed": s,
            "reward_scale": args.reward_scale, "prior_state": prior_bank[s],
            "total_steps": args.total_steps,
        }
        for s in args.seeds for arm in args.arms
    ]

    results: list[dict[str, Any]] = []

    def snap():
        by_arm = {}
        for arm in args.arms:
            sub = [r for r in results if r["arm"] == arm]
            if not sub: continue
            by_arm[arm] = {
                "n_runs": len(sub),
                "mean_norm_ret_pct": round(float(np.mean([r["final_norm_ret_pct"] for r in sub])), 2),
                "std_norm_ret_pct": round(float(np.std([r["final_norm_ret_pct"] for r in sub])), 2),
                "mean_s_plus_pct": round(float(np.mean([r["final_s_plus_pct"] for r in sub])), 2),
                "mean_s_minus_pct": round(float(np.mean([r["final_s_minus_pct"] for r in sub])), 2),
                "mean_norm_auc_pct": round(float(np.mean([r["norm_auc_pct"] for r in sub])), 2),
                "mean_lockin_total_pct": round(float(np.mean([r["late_lockin_total_pct"] for r in sub])), 2),
                "mean_lockin_alpha_u0_pct": round(float(np.mean([r["late_lockin_alpha_u0_pct"] for r in sub])), 2),
                "mean_lockin_vbc_pct": round(float(np.mean([r["late_lockin_vbc_pct"] for r in sub])), 2),
                "mean_alpha_ratio": round(float(np.mean([r["alpha_ratio"] for r in sub])), 4),
                "mean_alpha_auroc": round(float(np.mean([r["alpha_auroc"] for r in sub])), 4),
            }
        payload = {
            "experiment_id": "AR106-01",
            "benchmark": f"dm_control/{args.domain}-{args.task}",
            "reward_scale": args.reward_scale,
            "probe_seeds": args.seeds,
            "holdout_seeds_reserved": HOLDOUT_SEEDS,
            "seed_isolation_verified": True,
            "fp32_guard": fp32_info,
            "t0_leakage_receipt": t0_leakage,
            "arm_parity_receipt": arm_parity,
            "prior_metadata": prior_meta,
            "summary_by_arm": by_arm,
            "completed_runs": len(results),
            "elapsed_sec": round(time.time() - t0, 2),
            "runs": results,
        }
        return tier1_harness.atomic_write_json_no_bom(args.out, payload)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs))), mp_context=ctx) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())
            snap()

    sha = snap()
    with open(args.out, "r", encoding="utf-8") as f:
        fin_p = json.load(f)
    print(f"\n=== DMC SUMMARY ({args.out}, sha256={sha}, {fin_p['elapsed_sec']}s) ===")
    print(json.dumps(fin_p["summary_by_arm"], indent=2), flush=True)


if __name__ == "__main__":
    main()
