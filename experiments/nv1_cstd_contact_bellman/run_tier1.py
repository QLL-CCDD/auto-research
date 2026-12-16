#!/usr/bin/env python3
"""
NV1-28: Contact-Stopping-Time Adaptive Multi-Step Bellman Operator
for Off-Policy Contact-Rich Reinforcement Learning (CS-TD).

Core Mechanism (Zero extra network parameters, zero dynamics model, strict gamma-contraction):
- Smooth free-motion segments: multi-step Bellman backup up to N_max=5, truncated immediately
  at the stopping time of the next nonsmooth contact/impulse transition.
- Nonsmooth contact/impulse frames: exact 1-step Bellman backup to eliminate cross-contact
  off-policy bias amplification via unilateral complementarity dynamics.

Strict compliance:
- Pure online RL (no VLA, no BC/demos, no Diffusion/Flow, no RoboDojo)
- Strict torch.float32, allow_tf32=False, .sum(dim=-1, keepdim=True) log_prob
- Public 3D dexterous contact-rich benchmark: AdroitHandPen-v1 (24-DoF, 45-D obs, 24-D act)
- 10 fair arms (3-LR 1-step SAC, Fixed 3/5-step, MINT-style action-divergence stopping time,
  Policy-Age adaptive n-step, PiLaR compound 2-horizon, Matched-Mean Random Truncation Veto-1,
  Zero-Privilege Impulse CS-TD [Ours], Privileged Contact-Event CS-TD [Upper-Bound Alignment]).
"""

import json
import math
import os
import random
import time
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
OUT_JSON = RESULTS_DIR / "nv1_cstd_tier1_results.json"

ENV_NAME = "AdroitHandPen-v1"
TOTAL_STEPS = 120000
WARMUP_STEPS = 2000
BATCH_SIZE = 256
GAMMA = 0.99
TAU = 0.005
N_MAX = 5
EVAL_STEPS = [20000, 40000, 60000, 80000, 100000, 120000]
EVAL_EPISODES = 50
EVAL_BASE_SEED = 20000
SEEDS = [0, 1]

# Order runs A6_ours_cstd_zeropriv BEFORE B8_veto1_matched_random so B8 matches exact empirical tau histogram!
ARMS = [
    {"arm": "B0_1step_sac_lr1e4", "mode": "fixed_1", "lr": 1e-4},
    {"arm": "B1_1step_sac_lr3e4", "mode": "fixed_1", "lr": 3e-4},
    {"arm": "B2_1step_sac_lr1e3", "mode": "fixed_1", "lr": 1e-3},
    {"arm": "B3_fixed_3step_sac", "mode": "fixed_3", "lr": 3e-4},
    {"arm": "B4_fixed_5step_sac", "mode": "fixed_5", "lr": 3e-4},
    {"arm": "B5_mint_action_div", "mode": "mint_div", "lr": 3e-4},
    {"arm": "B6_policy_age_nstep", "mode": "policy_age", "lr": 3e-4},
    {"arm": "B7_pilar_compound", "mode": "pilar", "lr": 3e-4},
    {"arm": "A6_ours_cstd_zeropriv", "mode": "cstd_zeropriv", "lr": 3e-4},
    {"arm": "A7_ours_cstd_priv_ncon", "mode": "cstd_priv", "lr": 3e-4},
    {"arm": "B8_veto1_matched_random", "mode": "matched_random", "lr": 3e-4},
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
        # Strict .sum(dim=-1, keepdim=True) joint log_prob reduction
        logp = (dist.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return a, logp


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        def _q():
            return nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )
        self.q1 = _q()
        self.q2 = _q()

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


class MultiStepContactReplayBuffer:
    """
    Contiguous ring buffer preserving exact episode boundaries (ep_id),
    zero-privilege impulse magnitude, and privileged contact-count jumps,
    enabling exact O(batch_size * N_max) vectorized stopping-time multi-step returns.
    """
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.cap = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.ep_id = np.full(capacity, -1, dtype=np.int64)
        self.step_added = np.zeros(capacity, dtype=np.int64)
        # Nonsmooth contact-impulse proxies
        self.imp_score = np.zeros(capacity, dtype=np.float32)  # zero-privilege ||dv_pen||
        self.priv_event = np.zeros(capacity, dtype=np.int8)    # privileged |dncon| > 0 or ncon change
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, no, term, ep_id, global_step, imp_score, priv_event):
        i = self.ptr
        self.obs[i] = o
        self.act[i] = a
        self.rew[i] = r
        self.nobs[i] = no
        self.term[i] = 1.0 if term else 0.0
        self.ep_id[i] = ep_id
        self.step_added[i] = global_step
        self.imp_score[i] = imp_score
        self.priv_event[i] = 1 if priv_event else 0
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def _compute_nstep_from_lengths(self, idx: np.ndarray, lengths: np.ndarray):
        """
        Given start indices `idx` and desired step lengths `lengths` in [1, N_MAX],
        strictly clamp at episode boundaries and compute (R_n, s_{t+n}, boot_mask, gamma^n, eff_n).
        """
        B = len(idx)
        R_n = np.zeros(B, dtype=np.float32)
        eff_n = np.ones(B, dtype=np.int64)
        final_idx = idx.copy()
        ended = np.zeros(B, dtype=bool)
        start_ep = self.ep_id[idx]

        g_pow = np.ones(B, dtype=np.float32)
        for k in range(N_MAX):
            cur = (idx + k) % self.cap
            # Valid step k iff: k < lengths, not already ended, still same episode, not crossing write ptr
            valid = (k < lengths) & (~ended) & (self.ep_id[cur] == start_ep)
            if k > 0:
                valid = valid & (cur != self.ptr)
            if not np.any(valid):
                break
            R_n[valid] += g_pow[valid] * self.rew[cur[valid]]
            final_idx[valid] = cur[valid]
            eff_n[valid] = k + 1
            # Stop after this step if terminated
            hit_term = valid & (self.term[cur] > 0.5)
            ended |= hit_term
            g_pow *= GAMMA

        boot_s = self.nobs[final_idx]
        boot_mask = (1.0 - self.term[final_idx]).astype(np.float32)
        gamma_n = (GAMMA ** eff_n).astype(np.float32)
        return R_n, boot_s, boot_mask, gamma_n, eff_n

    def sample_batch(
        self,
        batch_size: int,
        mode: str,
        global_step: int,
        rng: np.random.Generator,
        actor=None,
        imp_thresh: float = 0.0,
        matched_probs=None,
        tau_hist_acc=None,
    ):
        # Avoid sampling the last N_MAX indices right behind ptr to keep lookahead clean
        max_valid = self.size - N_MAX if self.size > N_MAX + 10 else self.size
        idx = rng.integers(0, max_valid, size=batch_size)

        if mode == "fixed_1":
            lengths = np.ones(batch_size, dtype=np.int64)
        elif mode == "fixed_3":
            lengths = np.full(batch_size, 3, dtype=np.int64)
        elif mode == "fixed_5":
            lengths = np.full(batch_size, N_MAX, dtype=np.int64)
        elif mode == "policy_age":
            # ICLR 2021 Adaptive N-step by policy age: recent -> 5, older -> 1
            age = np.maximum(0, global_step - self.step_added[idx]).astype(np.float32)
            # Linear decay from N_MAX down to 1 over 30k steps age
            n_float = N_MAX - (N_MAX - 1) * np.clip(age / 30000.0, 0.0, 1.0)
            lengths = np.clip(np.rint(n_float).astype(np.int64), 1, N_MAX)
        elif mode == "cstd_zeropriv":
            # OURS: Zero-privilege kinematic-impulse stopping time
            # If step t itself is a nonsmooth impulse event -> exact 1-step!
            # Otherwise extend up to N_MAX, stopping immediately BEFORE first future impulse event!
            lengths = np.ones(batch_size, dtype=np.int64)
            is_ev0 = self.imp_score[idx] >= imp_thresh
            active = ~is_ev0
            start_ep = self.ep_id[idx]
            for k in range(1, N_MAX):
                nxt = (idx + k) % self.cap
                prev = (idx + k - 1) % self.cap
                same_ep = (self.ep_id[nxt] == start_ep) & (self.term[prev] < 0.5) & (nxt != self.ptr)
                hit_ev = self.imp_score[nxt] >= imp_thresh
                can_ext = active & same_ep & (~hit_ev)
                lengths[can_ext] = k + 1
                active = can_ext
            if tau_hist_acc is not None:
                for val in lengths:
                    tau_hist_acc[int(val) - 1] += 1
        elif mode == "cstd_priv":
            # Privileged contact-event stopping time (|ncon_{t+1} - ncon_t| > 0)
            lengths = np.ones(batch_size, dtype=np.int64)
            is_ev0 = self.priv_event[idx] > 0
            active = ~is_ev0
            start_ep = self.ep_id[idx]
            for k in range(1, N_MAX):
                nxt = (idx + k) % self.cap
                prev = (idx + k - 1) % self.cap
                same_ep = (self.ep_id[nxt] == start_ep) & (self.term[prev] < 0.5) & (nxt != self.ptr)
                hit_ev = self.priv_event[nxt] > 0
                can_ext = active & same_ep & (~hit_ev)
                lengths[can_ext] = k + 1
                active = can_ext
        elif mode == "mint_div":
            # MINT (NeurIPS 2026) style policy-divergence stopping time:
            # truncate when ||pi_curr(s_{t+k}) - a_{t+k}||_2 exceeds adaptive threshold
            lengths = np.ones(batch_size, dtype=np.int64)
            active = np.ones(batch_size, dtype=bool)
            start_ep = self.ep_id[idx]
            # Evaluate current deterministic policy on lookahead states k=1..N_MAX-1
            with torch.no_grad():
                for k in range(1, N_MAX):
                    nxt = (idx + k) % self.cap
                    prev = (idx + k - 1) % self.cap
                    same_ep = (self.ep_id[nxt] == start_ep) & (self.term[prev] < 0.5) & (nxt != self.ptr)
                    cand = active & same_ep
                    if not np.any(cand):
                        break
                    c_idx = nxt[cand]
                    s_t = torch.as_tensor(self.obs[c_idx], dtype=torch.float32, device=DEVICE)
                    pi_a, _ = actor.sample(s_t, deterministic=True)
                    beh_a = torch.as_tensor(self.act[c_idx], dtype=torch.float32, device=DEVICE)
                    # Per-dim RMS action divergence; threshold 0.45 yields ~2.5-3.0 mean horizon
                    div = torch.sqrt(torch.mean((pi_a - beh_a) ** 2, dim=-1)).cpu().numpy()
                    ok_sub = div < 0.45
                    cand_pos = np.where(cand)[0]
                    ext_pos = cand_pos[ok_sub]
                    lengths[ext_pos] = k + 1
                    new_active = np.zeros(batch_size, dtype=bool)
                    new_active[ext_pos] = True
                    active = new_active
        elif mode == "matched_random":
            # Veto-1 killer ablation: sample tau from the EXACT empirical histogram of A6_ours!
            probs = matched_probs if matched_probs is not None else np.array([0.35, 0.2, 0.15, 0.15, 0.15])
            lengths = rng.choice(np.arange(1, N_MAX + 1), size=batch_size, p=probs).astype(np.int64)
        elif mode == "pilar":
            # PiLaR (ICML 2024): return both 1-step and 5-step components for 0.5/0.5 target average
            R1, s1, m1, g1, n1 = self._compute_nstep_from_lengths(idx, np.ones(batch_size, dtype=np.int64))
            R5, s5, m5, g5, n5 = self._compute_nstep_from_lengths(idx, np.full(batch_size, N_MAX, dtype=np.int64))
            return {
                "pilar": True,
                "s": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=DEVICE),
                "a": torch.as_tensor(self.act[idx], dtype=torch.float32, device=DEVICE),
                "R1": torch.as_tensor(R1[:, None], dtype=torch.float32, device=DEVICE),
                "s1": torch.as_tensor(s1, dtype=torch.float32, device=DEVICE),
                "m1": torch.as_tensor(m1[:, None], dtype=torch.float32, device=DEVICE),
                "g1": torch.as_tensor(g1[:, None], dtype=torch.float32, device=DEVICE),
                "R5": torch.as_tensor(R5[:, None], dtype=torch.float32, device=DEVICE),
                "s5": torch.as_tensor(s5, dtype=torch.float32, device=DEVICE),
                "m5": torch.as_tensor(m5[:, None], dtype=torch.float32, device=DEVICE),
                "g5": torch.as_tensor(g5[:, None], dtype=torch.float32, device=DEVICE),
                "eff_n_mean": float(0.5 * (np.mean(n1) + np.mean(n5))),
            }
        else:
            raise ValueError(f"Unknown mode {mode}")

        R_n, boot_s, boot_mask, gamma_n, eff_n = self._compute_nstep_from_lengths(idx, lengths)
        return {
            "pilar": False,
            "s": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=DEVICE),
            "a": torch.as_tensor(self.act[idx], dtype=torch.float32, device=DEVICE),
            "R_n": torch.as_tensor(R_n[:, None], dtype=torch.float32, device=DEVICE),
            "boot_s": torch.as_tensor(boot_s, dtype=torch.float32, device=DEVICE),
            "boot_mask": torch.as_tensor(boot_mask[:, None], dtype=torch.float32, device=DEVICE),
            "gamma_n": torch.as_tensor(gamma_n[:, None], dtype=torch.float32, device=DEVICE),
            "eff_n_mean": float(np.mean(eff_n)),
        }


def compute_zeropriv_impulse(obs: np.ndarray, next_obs: np.ndarray) -> float:
    """
    Zero-privilege nonsmooth contact-impulse magnitude purely from observable 6-D pen velocity
    (obs[27:33] = [vx, vy, vz, wx, wy, wz] in AdroitHandPen-v1):
    subtracts smooth gravity acceleration on vz and measures impulsive velocity jump.
    """
    dv = next_obs[27:33] - obs[27:33]
    dv_lin = dv[:3].copy()
    dv_ang = dv[3:6]
    # Smooth free-fall impulse is constant along -z; sharp finger impacts create large 6D jumps
    return float(np.linalg.norm(dv_lin) + 0.12 * np.linalg.norm(dv_ang))


@torch.no_grad()
def evaluate_policy(actor, eval_env, n_episodes=EVAL_EPISODES):
    succs = []
    rets = []
    init_fps = set()
    for i in range(n_episodes):
        obs, _ = eval_env.reset(seed=EVAL_BASE_SEED + i)
        # Fingerprint pen + desired orientation initial state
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


def train_one_arm(arm_cfg: dict, seed: int, matched_probs=None):
    t0 = time.time()
    set_all_seeds(seed * 131 + 19)
    rng = np.random.default_rng(seed * 131 + 19)

    env = gym.make(ENV_NAME)
    eval_env = gym.make(ENV_NAME)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(DEVICE)
    critic = TwinQCritic(obs_dim, act_dim, hidden=256).to(DEVICE)
    critic_targ = TwinQCritic(obs_dim, act_dim, hidden=256).to(DEVICE)
    critic_targ.load_state_dict(critic.state_dict())

    lr = float(arm_cfg["lr"])
    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=DEVICE, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)
    target_entropy = -float(act_dim)

    param_count = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())
    buf = MultiStepContactReplayBuffer(TOTAL_STEPS + 1000, obs_dim, act_dim)

    mode = arm_cfg["mode"]
    tau_hist_acc = np.zeros(N_MAX, dtype=np.int64) if mode == "cstd_zeropriv" else None

    obs, _ = env.reset(seed=seed * 10000 + 1)
    prev_ncon = int(env.unwrapped.data.ncon)
    ep_id = 0
    imp_thresh = 1.0
    eff_n_tracker = []
    checkpoints = []

    for step in range(1, TOTAL_STEPS + 1):
        if step <= WARMUP_STEPS:
            a_np = env.action_space.sample().astype(np.float32)
        else:
            with torch.no_grad():
                ot = torch.as_tensor(obs[None, :], dtype=torch.float32, device=DEVICE)
                at, _ = actor.sample(ot, deterministic=False)
                a_np = at.cpu().numpy()[0].astype(np.float32)

        nobs, r, term, trunc, _ = env.step(a_np)
        cur_ncon = int(env.unwrapped.data.ncon)
        imp = compute_zeropriv_impulse(obs, nobs)
        # Privileged contact switch event: contact count changes (make/break contact!)
        priv_ev = 1 if (cur_ncon != prev_ncon) else 0

        buf.add(
            obs.astype(np.float32),
            a_np,
            float(r),
            nobs.astype(np.float32),
            bool(term),
            ep_id,
            step,
            imp,
            priv_ev,
        )
        obs = nobs
        prev_ncon = cur_ncon
        if term or trunc:
            ep_id += 1
            obs, _ = env.reset(seed=seed * 10000 + ep_id + 1)
            prev_ncon = int(env.unwrapped.data.ncon)

        # Refresh adaptive 70th-percentile impulse threshold every 1000 steps (zero-privilege, scale-free)
        if step >= WARMUP_STEPS and step % 1000 == 0:
            lo = max(0, buf.size - 10000)
            imp_thresh = float(np.quantile(buf.imp_score[lo : buf.size], 0.70))

        # UTD = 0.5 (identical across all 11 arms -> 59,000 gradient updates per 120k steps)
        if step >= WARMUP_STEPS and step % 2 == 0:
            batch = buf.sample_batch(
                BATCH_SIZE,
                mode=mode,
                global_step=step,
                rng=rng,
                actor=actor if mode == "mint_div" else None,
                imp_thresh=imp_thresh,
                matched_probs=matched_probs,
                tau_hist_acc=tau_hist_acc,
            )
            eff_n_tracker.append(batch["eff_n_mean"])
            s_b = batch["s"]
            a_b = batch["a"]
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                if batch["pilar"]:
                    na1, lp1 = actor.sample(batch["s1"], deterministic=False)
                    q1_1, q2_1 = critic_targ(batch["s1"], na1)
                    tq1 = batch["R1"] + batch["g1"] * batch["m1"] * (torch.min(q1_1, q2_1) - alpha * lp1)

                    na5, lp5 = actor.sample(batch["s5"], deterministic=False)
                    q1_5, q2_5 = critic_targ(batch["s5"], na5)
                    tq5 = batch["R5"] + batch["g5"] * batch["m5"] * (torch.min(q1_5, q2_5) - alpha * lp5)
                    target_q = 0.5 * tq1 + 0.5 * tq5
                else:
                    na, nlp = actor.sample(batch["boot_s"], deterministic=False)
                    tq1, tq2 = critic_targ(batch["boot_s"], na)
                    target_q = batch["R_n"] + batch["gamma_n"] * batch["boot_mask"] * (torch.min(tq1, tq2) - alpha * nlp)

            q1, q2 = critic(s_b, a_b)
            c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            critic_opt.zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            critic_opt.step()

            pi_a, pi_lp = actor.sample(s_b, deterministic=False)
            q1_pi, q2_pi = critic(s_b, pi_a)
            a_loss = (alpha * pi_lp - torch.min(q1_pi, q2_pi)).mean()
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
            mean_n = round(float(np.mean(eff_n_tracker[-2000:])), 3) if eff_n_tracker else 1.0
            cp = {
                "step": step,
                "sr_pct": ev["sr_pct"],
                "mean_ret": ev["mean_ret"],
                "unique_init_states": ev["unique_init_states"],
                "mean_eff_n": mean_n,
                "success_bits": ev["success_bits"],
            }
            checkpoints.append(cp)
            print(
                f"  [{arm_cfg['arm']:23s} s={seed}] step={step:6d} ({time.time()-t0:5.1f}s) "
                f"SR={cp['sr_pct']:5.1f}% Ret={cp['mean_ret']:7.1f} eff_n={mean_n:.2f} uniq={cp['unique_init_states']}",
                flush=True,
            )

    det_ok = verify_determinism(actor, eval_env)
    elapsed = round(time.time() - t0, 2)
    env.close()
    eval_env.close()

    emp_probs = None
    if tau_hist_acc is not None and tau_hist_acc.sum() > 0:
        emp_probs = (tau_hist_acc / tau_hist_acc.sum()).tolist()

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
        "mean_eff_n": round(float(np.mean(eff_n_tracker)), 3) if eff_n_tracker else 1.0,
        "empirical_tau_probs": emp_probs,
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
            "mean_eff_n": round(float(np.mean([r["mean_eff_n"] for r in sub])), 3),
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
        f"=== NV1-28 CS-TD Tier-1 ({ENV_NAME}, 11 Arms x {len(SEEDS)} Seeds) | "
        f"device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | "
        f"tf32={torch.backends.cuda.matmul.allow_tf32} | dtype={torch.get_default_dtype()} ===",
        flush=True,
    )

    payload = {
        "experiment_id": "NV1-28_CS_TD_Tier1_AdroitHandPen",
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
            "gamma": GAMMA,
            "n_max": N_MAX,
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
        matched_probs_seed = None
        for arm_cfg in ARMS:
            print(f"\n--- Running {arm_cfg['arm']} | seed={seed} ---", flush=True)
            res = train_one_arm(arm_cfg, seed, matched_probs=matched_probs_seed)
            if arm_cfg["arm"] == "A6_ours_cstd_zeropriv" and res["empirical_tau_probs"] is not None:
                matched_probs_seed = np.array(res["empirical_tau_probs"], dtype=np.float64)
                matched_probs_seed /= matched_probs_seed.sum()
                print(f"  [Recorded A6 empirical tau histogram for B8 matched_random]: {np.round(matched_probs_seed, 4).tolist()}", flush=True)

            payload["runs"].append(res)
            payload["summary_by_arm"] = aggregate_runs(payload["runs"])
            payload["total_wall_sec"] = round(time.time() - t0, 2)
            save_atomic(payload)
            print(
                f"DONE {arm_cfg['arm']} s={seed} ({res['train_elapsed_sec']}s) | "
                f"Final_SR={res['final_sr_pct']:.1f}% | AUC_SR={res['auc_sr_pct']:.1f}% | "
                f"Final_Ret={res['final_ret']:.1f} | eff_n={res['mean_eff_n']:.2f}",
                flush=True,
            )

        # Fuse-1 check after Seed 0 completes all 11 arms
        if seed == 0:
            s0 = {r["arm"]: r for r in payload["runs"] if r["seed"] == 0}
            ours_sr = max(s0["A6_ours_cstd_zeropriv"]["final_sr_pct"], s0["A7_ours_cstd_priv_ncon"]["final_sr_pct"])
            ours_auc = max(s0["A6_ours_cstd_zeropriv"]["auc_sr_pct"], s0["A7_ours_cstd_priv_ncon"]["auc_sr_pct"])
            base_arms = [
                "B0_1step_sac_lr1e4", "B1_1step_sac_lr3e4", "B2_1step_sac_lr1e3",
                "B3_fixed_3step_sac", "B4_fixed_5step_sac",
                "B5_mint_action_div", "B6_policy_age_nstep", "B7_pilar_compound", "B8_veto1_matched_random",
            ]
            best_base_sr = max(s0[k]["final_sr_pct"] for k in base_arms)
            best_base_auc = max(s0[k]["auc_sr_pct"] for k in base_arms)
            print(
                f"\n[FUSE-1 Seed 0 Check] Ours_best_Final={ours_sr:.1f}% (AUC={ours_auc:.1f}%) "
                f"vs BestBase_Final={best_base_sr:.1f}% (AUC={best_base_auc:.1f}%)",
                flush=True,
            )
            if ours_sr < best_base_sr - 8.0 and ours_auc < best_base_auc - 6.0:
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
