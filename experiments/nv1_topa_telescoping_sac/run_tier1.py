#!/usr/bin/env python3
"""
NV1-38: TOPA-SAC — KL-Gated On-Policy Soft-Return Telescoping Anchor
for Suppressing Value Divergence (Q-climb) in Contact-Rich Off-Policy RL.

Empirical motivation (observed directly in microscope_dexterous_sac.py):
- Even WITH LayerNorm and 0.0% dormant neurons on 24-DoF AdroitHandPen-v1,
  standard 1-step SAC exhibits massive Q-climb: Q_mean explodes to +675.1
  (Q_p99 = +2,387.9) while true return is -421.0, driving Critic grad p99 to 40,909.
- Root cause: 1-step Bellman damping on low-frequency constant overestimation bubble B
  is only (1 - gamma) = 0.01 (100x amplification of tiny +2/step bias).
- Solution (TOPA-SAC): keep full off-policy 1-step TD on main Replay Buffer, and add a
  KL-freshness-gated H-step bilateral soft-return telescoping anchor on a tiny fresh
  trajectory ring (M=15 recent episodes, zero extra env steps, zero extra network params):
    y_t^(H) = sum_{k=0}^{H-1} gamma^k r_{t+k}
              - sum_{k=1}^{H-1} gamma^k alpha log pi(a_{t+k} | s_{t+k})
              + gamma^H (min Q_targ(s_{t+H}, a') - alpha log pi(a' | s_{t+H}))
    omega_fresh(t) = exp(-mean_{k=1..H-1} |log pi_curr(a_{t+k}) - log mu(a_{t+k})| / tau_kl)
    L_anchor = mean[ omega_fresh(t) * Huber_delta(Q(s_t, a_t) - y_t^(H)) ]
  Amplifies bubble damping rate from (1-gamma)=0.01 to 0.01 + lam*(1-gamma^H) (~10x-20x)
  while automatically downweighting stale trajectories via KL freshness gating.

Strict compliance:
- Pure online RL (NO VLA, NO BC/demos, NO Diffusion/Flow, NO RoboDojo)
- Strict torch.float32, allow_tf32=False, .sum(dim=-1, keepdim=True) log_prob
- ALL 10 arms include LayerNorm strong backbone (proving orthogonal gain beyond LN!)
- Direct head-to-head rivals required by Red Team:
  B0/B1/B2: 3-LR SAC+LN (1e-4 / 3e-4 / 1e-3)
  B3: Unit-Ball Norm SAC (Hussing et al., RLC 2024 arXiv:2403.05996)
  B4: PiLaR Compound 0.5*G1 + 0.5*G5 (Daley et al., ICML 2024 arXiv:2402.03903)
  B5: LQL One-Sided Lower-Bound n-Step Hinge (Abraham et al., 2026 arXiv:2605.05812)
  B6: Huber 1-Step SAC (Veto-1a)
  B7: Off-Policy Full-Buffer H-Step Anchor (Veto-1b killer ablation: no Fresh Ring / no KL gate!)
  A8: Ours TOPA-SAC (KL-Gated Fresh-Ring Bilateral Soft Telescoping Anchor)
  A9: Ours TOPA + PiLaR (Orthogonal Composition Check)
"""

import json
import math
import os
import random
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 lock (NO TF32, NO AMP/BF16/FP16)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

gym.register_envs(gymnasium_robotics)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "nv1_topa_tier1_results.json"

ENV_NAME = "AdroitHandPen-v1"
TOTAL_STEPS = 140000
WARMUP_STEPS = 2000
BATCH_SIZE = 256
ANCHOR_BATCH = 64
GAMMA = 0.99
TAU = 0.005
H_ANCHOR = 25
FRESH_MAX_EPS = 15
LAMBDA_ANC = 0.30
HUBER_DELTA = 25.0
TAU_KL = 6.0  # per-step |log pi - log mu| scale in 24-DoF action space (~0.25/dim)
EVAL_STEPS = [20000, 40000, 70000, 100000, 140000]
EVAL_EPISODES = 50
EVAL_BASE_SEED = 40000
SEEDS = [0, 1]

ARMS = [
    {"arm": "B0_sac_ln_lr1e4", "mode": "sac_ln", "lr": 1e-4},
    {"arm": "B1_sac_ln_lr3e4", "mode": "sac_ln", "lr": 3e-4},
    {"arm": "B2_sac_ln_lr1e3", "mode": "sac_ln", "lr": 1e-3},
    {"arm": "B3_unitball_sac", "mode": "unitball", "lr": 3e-4},
    {"arm": "B4_pilar_compound", "mode": "pilar", "lr": 3e-4},
    {"arm": "B5_lql_hinge_2026", "mode": "lql", "lr": 3e-4},
    {"arm": "B6_huber_1step_veto1", "mode": "huber_1step", "lr": 3e-4},
    {"arm": "B7_offpol_hstep_veto1", "mode": "offpol_anchor", "lr": 3e-4},
    {"arm": "A8_ours_topa_sac", "mode": "topa", "lr": 3e-4},
    {"arm": "A9_ours_topa_pilar", "mode": "topa_pilar", "lr": 3e-4},
]


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, x: torch.Tensor, deterministic: bool = False):
        mu, log_std = self.forward(x)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        logp = (dist.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return a, logp

    def log_prob_of_action(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Exact squashed Gaussian log_prob of an observed action a in (-1, 1)."""
        mu, log_std = self.forward(x)
        std = log_std.exp()
        a_clamped = torch.clamp(a, -0.9995, 0.9995)
        u = 0.5 * torch.log((1.0 + a_clamped) / (1.0 - a_clamped))
        dist = torch.distributions.Normal(mu, std)
        logp = (dist.log_prob(u) - torch.log(1.0 - a_clamped.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return logp


class TwinQCritic(nn.Module):
    """Strong LayerNorm Twin-Critic (with optional RLC 2024 Unit-Ball penultimate projection)."""
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, unit_ball: bool = False):
        super().__init__()
        self.unit_ball = unit_ball
        self.f1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.h1 = nn.Linear(hidden, 1)
        self.f2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.h2 = nn.Linear(hidden, 1)

    def _proj(self, z: torch.Tensor) -> torch.Tensor:
        if not self.unit_ball:
            return z
        norm = torch.norm(z, dim=-1, keepdim=True)
        return z / torch.clamp(norm, min=1.0)

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        xa = torch.cat([x, a], dim=-1)
        return self.h1(self._proj(self.f1(xa))), self.h2(self._proj(self.f2(xa)))


class TrajectoryBuffer:
    """
    Contiguous transition buffer storing exact episode IDs and behavior log_prob,
    supporting O(1) 1-step, 5-step (PiLaR/LQL), full-buffer H-step (B7 ablation),
    and fresh on-policy ring H-step telescoping sampling (TOPA-SAC).
    """
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.cap = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.beh_logp = np.zeros(capacity, dtype=np.float32)
        self.ep_id = np.full(capacity, -1, dtype=np.int64)
        self.ptr = 0
        self.size = 0
        # Fresh ring stores list of (start_idx, length, ep_id) of recent completed episodes
        self.fresh_eps = deque(maxlen=FRESH_MAX_EPS)

    def add(self, o, a, r, no, term, beh_lp, ep_id):
        i = self.ptr
        self.obs[i] = o
        self.act[i] = a
        self.rew[i] = r
        self.nobs[i] = no
        self.term[i] = 1.0 if term else 0.0
        self.beh_logp[i] = beh_lp
        self.ep_id[i] = ep_id
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)
        return i

    def register_completed_episode(self, start_idx: int, length: int, ep_id: int):
        if length >= 4:
            self.fresh_eps.append((start_idx, length, ep_id))

    def sample_nstep_simple(self, idx: np.ndarray, n_steps: int):
        """Standard n-step discounted return without intermediate entropy (for PiLaR / LQL)."""
        B = len(idx)
        R_n = np.zeros(B, dtype=np.float32)
        eff_n = np.ones(B, dtype=np.int64)
        final_idx = idx.copy()
        ended = np.zeros(B, dtype=bool)
        start_ep = self.ep_id[idx]
        g_pow = np.ones(B, dtype=np.float32)
        for k in range(n_steps):
            cur = (idx + k) % self.cap
            valid = (~ended) & (self.ep_id[cur] == start_ep)
            if k > 0:
                valid = valid & (cur != self.ptr)
            if not np.any(valid):
                break
            R_n[valid] += g_pow[valid] * self.rew[cur[valid]]
            final_idx[valid] = cur[valid]
            eff_n[valid] = k + 1
            ended |= valid & (self.term[cur] > 0.5)
            g_pow *= GAMMA
        boot_s = self.nobs[final_idx]
        boot_mask = (1.0 - self.term[final_idx]).astype(np.float32)
        gamma_n = (GAMMA ** eff_n).astype(np.float32)
        return R_n, boot_s, boot_mask, gamma_n

    def sample_telescoping_segments(self, batch_size: int, H: int, rng: np.random.Generator, fresh_only: bool):
        """
        Samples `batch_size` start indices from either the Fresh On-Policy Ring (TOPA-SAC)
        or the entire Replay Buffer (B7 ablation), returning exact length-H segment arrays
        so we can compute exact soft-entropy integral AND KL freshness weights on GPU!
        """
        if fresh_only:
            if len(self.fresh_eps) == 0:
                return None
            # Flatten valid indices from fresh completed episodes
            cand = []
            for st_i, length, eid in self.fresh_eps:
                # Verify not overwritten in ring buffer
                if self.ep_id[st_i] == eid:
                    cand.append((st_i + np.arange(length)) % self.cap)
            if not cand:
                return None
            pool = np.concatenate(cand)
            idx = rng.choice(pool, size=batch_size, replace=True)
        else:
            max_v = self.size - H if self.size > H + 10 else self.size
            idx = rng.integers(0, max_v, size=batch_size)

        B = len(idx)
        start_ep = self.ep_id[idx]
        # Gather H-step segment tensors: shapes (B, H, ...)
        seg_rew = np.zeros((B, H), dtype=np.float32)
        seg_mask = np.zeros((B, H), dtype=np.float32)  # 1 if step k is valid in episode
        seg_obs = np.zeros((B, H, self.obs.shape[1]), dtype=np.float32)
        seg_act = np.zeros((B, H, self.act.shape[1]), dtype=np.float32)
        seg_beh_lp = np.zeros((B, H), dtype=np.float32)
        eff_n = np.ones(B, dtype=np.int64)
        final_idx = idx.copy()
        ended = np.zeros(B, dtype=bool)

        for k in range(H):
            cur = (idx + k) % self.cap
            valid = (~ended) & (self.ep_id[cur] == start_ep)
            if k > 0:
                valid = valid & (cur != self.ptr)
            if not np.any(valid):
                break
            seg_mask[valid, k] = 1.0
            seg_rew[valid, k] = self.rew[cur[valid]]
            seg_obs[valid, k] = self.obs[cur[valid]]
            seg_act[valid, k] = self.act[cur[valid]]
            seg_beh_lp[valid, k] = self.beh_logp[cur[valid]]
            final_idx[valid] = cur[valid]
            eff_n[valid] = k + 1
            ended |= valid & (self.term[cur] > 0.5)

        return {
            "s0": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=DEVICE),
            "a0": torch.as_tensor(self.act[idx], dtype=torch.float32, device=DEVICE),
            "seg_rew": torch.as_tensor(seg_rew, dtype=torch.float32, device=DEVICE),
            "seg_mask": torch.as_tensor(seg_mask, dtype=torch.float32, device=DEVICE),
            "seg_obs": torch.as_tensor(seg_obs, dtype=torch.float32, device=DEVICE),
            "seg_act": torch.as_tensor(seg_act, dtype=torch.float32, device=DEVICE),
            "seg_beh_lp": torch.as_tensor(seg_beh_lp, dtype=torch.float32, device=DEVICE),
            "boot_s": torch.as_tensor(self.nobs[final_idx], dtype=torch.float32, device=DEVICE),
            "boot_mask": torch.as_tensor((1.0 - self.term[final_idx])[:, None], dtype=torch.float32, device=DEVICE),
            "gamma_n": torch.as_tensor((GAMMA ** eff_n)[:, None], dtype=torch.float32, device=DEVICE),
        }


@torch.no_grad()
def evaluate_policy(actor, eval_env, n_episodes=EVAL_EPISODES):
    succs = []
    rets = []
    init_fps = set()
    for i in range(n_episodes):
        obs, _ = eval_env.reset(seed=EVAL_BASE_SEED + i)
        fp = tuple(np.round(obs[24:39], 4).tolist())
        init_fps.add(fp)
        ep_r = 0.0
        ok = 0.0
        for _ in range(200):
            ot = torch.as_tensor(obs[None, :], dtype=torch.float32, device=DEVICE)
            a, _ = actor.sample(ot, deterministic=True)
            obs, r, term, trunc, info = eval_env.step(a.cpu().numpy()[0])
            ep_r += float(r)
            if info.get("success", False):
                ok = 1.0
            if term or trunc:
                break
        succs.append(ok * 100.0)
        rets.append(ep_r)
    return {
        "sr_pct": round(float(np.mean(succs)), 2),
        "mean_ret": round(float(np.mean(rets)), 2),
        "unique_init_states": len(init_fps),
        "success_bits": [int(x > 50.0) for x in succs],
    }


def verify_determinism(actor, eval_env) -> bool:
    r1 = evaluate_policy(actor, eval_env, n_episodes=4)
    r2 = evaluate_policy(actor, eval_env, n_episodes=4)
    return (r1["success_bits"] == r2["success_bits"]) and (abs(r1["mean_ret"] - r2["mean_ret"]) < 1e-4)


def train_one_arm(arm_cfg: dict, seed: int):
    t0 = time.time()
    set_all_seeds(seed * 167 + 29)
    rng = np.random.default_rng(seed * 167 + 29)

    env = gym.make(ENV_NAME)
    eval_env = gym.make(ENV_NAME)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    mode = arm_cfg["mode"]
    lr = float(arm_cfg["lr"])

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(DEVICE)
    critic = TwinQCritic(obs_dim, act_dim, hidden=256, unit_ball=(mode == "unitball")).to(DEVICE)
    critic_targ = TwinQCritic(obs_dim, act_dim, hidden=256, unit_ball=(mode == "unitball")).to(DEVICE)
    critic_targ.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=DEVICE, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)
    target_entropy = -float(act_dim)

    param_count = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())
    buf = TrajectoryBuffer(TOTAL_STEPS + 1000, obs_dim, act_dim)

    obs, _ = env.reset(seed=seed * 10000 + 1)
    ep_id = 0
    ep_start_idx = 0
    ep_len_cur = 0
    checkpoints = []

    q_mean_hist = []
    q_p99_hist = []
    cg_hist = []
    omega_hist = []
    kl_hist = []

    gamma_pows = torch.tensor([GAMMA ** k for k in range(H_ANCHOR)], dtype=torch.float32, device=DEVICE)[None, :]

    for step in range(1, TOTAL_STEPS + 1):
        if step <= WARMUP_STEPS:
            a_np = env.action_space.sample().astype(np.float32)
            beh_lp = -float(act_dim) * math.log(2.0)
        else:
            with torch.no_grad():
                ot = torch.as_tensor(obs[None, :], dtype=torch.float32, device=DEVICE)
                at, lpt = actor.sample(ot, deterministic=False)
                a_np = at.cpu().numpy()[0].astype(np.float32)
                beh_lp = float(lpt.item())

        nobs, r, term, trunc, _ = env.step(a_np)
        idx_w = buf.add(obs.astype(np.float32), a_np, float(r), nobs.astype(np.float32), bool(term), beh_lp, ep_id)
        if ep_len_cur == 0:
            ep_start_idx = idx_w
        ep_len_cur += 1
        obs = nobs

        if term or trunc:
            buf.register_completed_episode(ep_start_idx, ep_len_cur, ep_id)
            ep_id += 1
            ep_len_cur = 0
            obs, _ = env.reset(seed=seed * 10000 + ep_id + 1)

        # UTD = 0.5 (identical across all 10 arms -> 69,000 updates per 140k steps)
        if step >= WARMUP_STEPS and step % 2 == 0:
            max_v = buf.size - 6 if buf.size > 12 else buf.size
            b_idx = rng.integers(0, max_v, size=BATCH_SIZE)
            sb = torch.as_tensor(buf.obs[b_idx], dtype=torch.float32, device=DEVICE)
            ab = torch.as_tensor(buf.act[b_idx], dtype=torch.float32, device=DEVICE)
            rb = torch.as_tensor(buf.rew[b_idx, None], dtype=torch.float32, device=DEVICE)
            s2b = torch.as_tensor(buf.nobs[b_idx], dtype=torch.float32, device=DEVICE)
            db = torch.as_tensor(buf.term[b_idx, None], dtype=torch.float32, device=DEVICE)
            alpha = log_alpha.exp().detach()

            # 1) Primary Off-Policy Critic Target
            with torch.no_grad():
                na1, lp1 = actor.sample(s2b, deterministic=False)
                q1t1, q2t1 = critic_targ(s2b, na1)
                tq1 = rb + GAMMA * (1.0 - db) * (torch.min(q1t1, q2t1) - alpha * lp1)

                if mode in ("pilar", "topa_pilar"):
                    R5, s5, m5, g5 = buf.sample_nstep_simple(b_idx, n_steps=5)
                    s5_t = torch.as_tensor(s5, dtype=torch.float32, device=DEVICE)
                    na5, lp5 = actor.sample(s5_t, deterministic=False)
                    q1t5, q2t5 = critic_targ(s5_t, na5)
                    tq5 = (
                        torch.as_tensor(R5[:, None], dtype=torch.float32, device=DEVICE)
                        + torch.as_tensor(g5[:, None], dtype=torch.float32, device=DEVICE)
                        * torch.as_tensor(m5[:, None], dtype=torch.float32, device=DEVICE)
                        * (torch.min(q1t5, q2t5) - alpha * lp5)
                    )
                    target_q = 0.5 * tq1 + 0.5 * tq5
                else:
                    target_q = tq1

            q1, q2 = critic(sb, ab)
            if mode == "huber_1step":
                c_loss = F.huber_loss(q1, target_q, delta=HUBER_DELTA) + F.huber_loss(q2, target_q, delta=HUBER_DELTA)
            else:
                c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

            # 2) Optional Multi-Step Constraint / Telescoping Anchor Auxiliary Loss
            if mode == "lql":
                # LQL (Abraham et al., 2026 arXiv:2605.05812): one-sided lower-bound n-step hinge loss
                with torch.no_grad():
                    R5, s5, m5, g5 = buf.sample_nstep_simple(b_idx, n_steps=5)
                    s5_t = torch.as_tensor(s5, dtype=torch.float32, device=DEVICE)
                    na5, lp5 = actor.sample(s5_t, deterministic=False)
                    q1t5, q2t5 = critic_targ(s5_t, na5)
                    y_lb = (
                        torch.as_tensor(R5[:, None], dtype=torch.float32, device=DEVICE)
                        + torch.as_tensor(g5[:, None], dtype=torch.float32, device=DEVICE)
                        * torch.as_tensor(m5[:, None], dtype=torch.float32, device=DEVICE)
                        * (torch.min(q1t5, q2t5) - alpha * lp5)
                    )
                # Penalize only when Q < y_lb (one-sided lower bound!)
                lql_loss = F.relu(y_lb - q1).pow(2).mean() + F.relu(y_lb - q2).pow(2).mean()
                c_loss = c_loss + LAMBDA_ANC * lql_loss

            elif mode in ("topa", "topa_pilar", "offpol_anchor") and step >= WARMUP_STEPS + 400:
                fresh_only = mode in ("topa", "topa_pilar")
                seg = buf.sample_telescoping_segments(ANCHOR_BATCH, H_ANCHOR, rng, fresh_only=fresh_only)
                if seg is not None:
                    with torch.no_grad():
                        # Evaluate current policy log_prob on intermediate steps k=1..H-1 (batched!)
                        B_s = seg["seg_obs"].shape[0]
                        if H_ANCHOR > 1:
                            o_mid = seg["seg_obs"][:, 1:, :].reshape(-1, obs_dim)
                            a_mid = seg["seg_act"][:, 1:, :].reshape(-1, act_dim)
                            lp_curr_mid = actor.log_prob_of_action(o_mid, a_mid).reshape(B_s, H_ANCHOR - 1)
                            m_mid = seg["seg_mask"][:, 1:]
                            # Exact intermediate soft entropy integral: -sum_{k=1}^{H-1} gamma^k alpha log pi(a_{t+k}|s_{t+k})
                            ent_int = -(gamma_pows[:, 1:] * m_mid * alpha * lp_curr_mid).sum(dim=-1, keepdim=True)
                            # KL freshness divergence per valid intermediate step
                            beh_mid = seg["seg_beh_lp"][:, 1:]
                            abs_diff = torch.abs(lp_curr_mid - beh_mid) * m_mid
                            mean_kl = abs_diff.sum(dim=-1, keepdim=True) / torch.clamp(m_mid.sum(dim=-1, keepdim=True), min=1.0)
                        else:
                            ent_int = torch.zeros((B_s, 1), dtype=torch.float32, device=DEVICE)
                            mean_kl = torch.zeros((B_s, 1), dtype=torch.float32, device=DEVICE)

                        rew_int = (gamma_pows * seg["seg_mask"] * seg["seg_rew"]).sum(dim=-1, keepdim=True)
                        # Terminal bootstrap V_targ(s_{t+H}) = min Q_targ(s_{t+H}, a') - alpha log pi(a'|s_{t+H})
                        na_h, lp_h = actor.sample(seg["boot_s"], deterministic=False)
                        q1_h, q2_h = critic_targ(seg["boot_s"], na_h)
                        v_h = torch.min(q1_h, q2_h) - alpha * lp_h
                        y_tele = rew_int + ent_int + seg["gamma_n"] * seg["boot_mask"] * v_h

                        if fresh_only:
                            omega = torch.exp(-mean_kl / TAU_KL)
                            omega_hist.append(float(omega.mean().item()))
                            kl_hist.append(float(mean_kl.mean().item()))
                        else:
                            # B7 ablation: un-gated full off-policy H-step anchor
                            omega = torch.ones((B_s, 1), dtype=torch.float32, device=DEVICE)

                    q1_a, q2_a = critic(seg["s0"], seg["a0"])
                    # Bilateral Huber telescoping anchor loss (suppresses BOTH positive Q-climb and underestimation!)
                    h1 = F.huber_loss(q1_a, y_tele, reduction="none", delta=HUBER_DELTA)
                    h2 = F.huber_loss(q2_a, y_tele, reduction="none", delta=HUBER_DELTA)
                    anc_loss = (omega * (h1 + h2)).mean()
                    c_loss = c_loss + LAMBDA_ANC * anc_loss

            critic_opt.zero_grad()
            c_loss.backward()
            cg_val = torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0).item()
            critic_opt.step()

            if step % 20 == 0:
                q_np = q1.detach().cpu().numpy().ravel()
                q_mean_hist.append(float(np.mean(q_np)))
                q_p99_hist.append(float(np.percentile(q_np, 99)))
                cg_hist.append(float(cg_val))

            # Actor & Alpha update
            pi_a, pi_lp = actor.sample(sb, deterministic=False)
            q1p, q2p = critic(sb, pi_a)
            a_loss = (alpha * pi_lp - torch.min(q1p, q2p)).mean()
            actor_opt.zero_grad()
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            actor_opt.step()

            alpha_loss = -(log_alpha * (pi_lp.detach() + target_entropy)).mean()
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                    pt.data.mul_(1.0 - TAU).add_(TAU * p.data)

        if step in EVAL_STEPS:
            ev = evaluate_policy(actor, eval_env, n_episodes=EVAL_EPISODES)
            qm = round(float(np.mean(q_mean_hist[-100:])), 1) if q_mean_hist else 0.0
            qp = round(float(np.mean(q_p99_hist[-100:])), 1) if q_p99_hist else 0.0
            cg = round(float(np.percentile(cg_hist[-100:], 99)), 1) if cg_hist else 0.0
            om = round(float(np.mean(omega_hist[-200:])), 3) if omega_hist else 1.0
            kl = round(float(np.mean(kl_hist[-200:])), 2) if kl_hist else 0.0
            cp = {
                "step": step,
                "sr_pct": ev["sr_pct"],
                "mean_ret": ev["mean_ret"],
                "unique_init_states": ev["unique_init_states"],
                "q_mean": qm,
                "q_p99": qp,
                "cg_p99": cg,
                "mean_omega_fresh": om,
                "mean_kl_lag": kl,
                "success_bits": ev["success_bits"],
            }
            checkpoints.append(cp)
            print(
                f"  [{arm_cfg['arm']:22s} s={seed}] step={step:6d} ({time.time()-t0:5.1f}s) "
                f"SR={cp['sr_pct']:5.1f}% Ret={cp['mean_ret']:7.1f} | Q={qm:6.1f} Qp99={qp:7.1f} cG99={cg:7.1f} | om={om:.2f} kl={kl:.1f}",
                flush=True,
            )

    det_ok = verify_determinism(actor, eval_env)
    elapsed = round(time.time() - t0, 2)
    env.close()
    eval_env.close()

    sr_list = [c["sr_pct"] for c in checkpoints]
    ret_list = [c["mean_ret"] for c in checkpoints]
    return {
        "arm": arm_cfg["arm"],
        "mode": mode,
        "lr": lr,
        "seed": seed,
        "param_count": param_count,
        "train_elapsed_sec": elapsed,
        "determinism_verified": det_ok,
        "final_sr_pct": sr_list[-1],
        "auc_sr_pct": round(float(np.mean(sr_list)), 2),
        "final_ret": ret_list[-1],
        "auc_ret": round(float(np.mean(ret_list)), 2),
        "final_q_mean": checkpoints[-1]["q_mean"],
        "final_q_p99": checkpoints[-1]["q_p99"],
        "final_cg_p99": checkpoints[-1]["cg_p99"],
        "checkpoints": checkpoints,
    }


def aggregate_runs(runs):
    out = {}
    for cfg in ARMS:
        a = cfg["arm"]
        sub = [r for r in runs if r["arm"] == a]
        if not sub:
            continue
        out[a] = {
            "n_seeds": len(sub),
            "param_count": sub[0]["param_count"],
            "mean_wall_sec": round(float(np.mean([r["train_elapsed_sec"] for r in sub])), 1),
            "final_sr_pct": round(float(np.mean([r["final_sr_pct"] for r in sub])), 2),
            "auc_sr_pct": round(float(np.mean([r["auc_sr_pct"] for r in sub])), 2),
            "final_ret": round(float(np.mean([r["final_ret"] for r in sub])), 2),
            "auc_ret": round(float(np.mean([r["auc_ret"] for r in sub])), 2),
            "final_q_mean": round(float(np.mean([r["final_q_mean"] for r in sub])), 1),
            "final_q_p99": round(float(np.mean([r["final_q_p99"] for r in sub])), 1),
            "final_cg_p99": round(float(np.mean([r["final_cg_p99"] for r in sub])), 1),
        }
    return out


def save_atomic(payload: dict):
    tmp = OUT_JSON.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, OUT_JSON)


def main():
    t0 = time.time()
    print(
        f"=== NV1-38 TOPA-SAC Tier-1 ({ENV_NAME}, 10 Arms x {len(SEEDS)} Seeds, 140k steps) | "
        f"device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | "
        f"tf32={torch.backends.cuda.matmul.allow_tf32} | dtype={torch.get_default_dtype()} ===",
        flush=True,
    )

    payload = {
        "experiment_id": "NV1-38_TOPA_SAC_Tier1_AdroitHandPen",
        "env_name": ENV_NAME,
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "strict_fp32": True,
        "tf32_disabled": not torch.backends.cuda.matmul.allow_tf32,
        "config": {
            "total_steps": TOTAL_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "utd": 0.5,
            "batch_size": BATCH_SIZE,
            "anchor_batch": ANCHOR_BATCH,
            "gamma": GAMMA,
            "h_anchor": H_ANCHOR,
            "fresh_max_eps": FRESH_MAX_EPS,
            "lambda_anc": LAMBDA_ANC,
            "huber_delta": HUBER_DELTA,
            "tau_kl": TAU_KL,
            "eval_steps": EVAL_STEPS,
            "eval_episodes": EVAL_EPISODES,
            "seeds": SEEDS,
        },
        "runs": [],
        "fuse1_early_stopped": False,
        "fuse1_note": "",
        "summary_by_arm": {},
        "total_wall_sec": 0.0,
    }

    for seed in SEEDS:
        for arm_cfg in ARMS:
            print(f"\n--- Running {arm_cfg['arm']} | seed={seed} ---", flush=True)
            res = train_one_arm(arm_cfg, seed)
            payload["runs"].append(res)
            payload["summary_by_arm"] = aggregate_runs(payload["runs"])
            payload["total_wall_sec"] = round(time.time() - t0, 2)
            save_atomic(payload)
            print(
                f"DONE {arm_cfg['arm']} s={seed} ({res['train_elapsed_sec']}s) | "
                f"Final_SR={res['final_sr_pct']:.1f}% | AUC_SR={res['auc_sr_pct']:.1f}% | "
                f"Final_Ret={res['final_ret']:.1f} | Q={res['final_q_mean']:.1f} (p99={res['final_q_p99']:.1f}) cG99={res['final_cg_p99']:.1f}",
                flush=True,
            )

        # Fuse-1 check after Seed 0 completes all 10 arms
        if seed == 0:
            s0 = {r["arm"]: r for r in payload["runs"] if r["seed"] == 0}
            ours_sr = max(s0["A8_ours_topa_sac"]["final_sr_pct"], s0["A9_ours_topa_pilar"]["final_sr_pct"])
            ours_auc = max(s0["A8_ours_topa_sac"]["auc_sr_pct"], s0["A9_ours_topa_pilar"]["auc_sr_pct"])
            base_arms = [
                "B0_sac_ln_lr1e4", "B1_sac_ln_lr3e4", "B2_sac_ln_lr1e3",
                "B3_unitball_sac", "B4_pilar_compound", "B5_lql_hinge_2026",
                "B6_huber_1step_veto1", "B7_offpol_hstep_veto1",
            ]
            best_base_sr = max(s0[k]["final_sr_pct"] for k in base_arms)
            best_base_auc = max(s0[k]["auc_sr_pct"] for k in base_arms)
            print(
                f"\n[FUSE-1 Seed 0 Check] Ours_best_Final={ours_sr:.1f}% (AUC={ours_auc:.1f}%) "
                f"vs BestBase_Final={best_base_sr:.1f}% (AUC={best_base_auc:.1f}%)",
                flush=True,
            )
            if ours_sr < best_base_sr - 6.0 and ours_auc < best_base_auc - 4.0:
                payload["fuse1_early_stopped"] = True
                payload["fuse1_note"] = (
                    f"Fuse-1 triggered after Seed 0: Ours ({ours_sr:.1f}%/{ours_auc:.1f}%) "
                    f"trails BestBase ({best_base_sr:.1f}%/{best_base_auc:.1f}%) on both Final and AUC"
                )
                save_atomic(payload)
                break

    payload["summary_by_arm"] = aggregate_runs(payload["runs"])
    payload["total_wall_sec"] = round(time.time() - t0, 2)
    save_atomic(payload)
    print("\n=== FINAL SUMMARY BY ARM ===", flush=True)
    print(json.dumps(payload["summary_by_arm"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
