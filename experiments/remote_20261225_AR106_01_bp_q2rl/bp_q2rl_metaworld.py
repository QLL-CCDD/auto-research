#!/usr/bin/env python3
"""
AR106-01 (BP-Q2RL) MetaWorld Stage-0a Part 1 & Stage-0b Unified Experiment Engine (v3 Vectorized).

Fully implements contract a8adf57c + all 3 External Review Surgical Fixes:
  Fix 1 (P0): Adds Veto-0 (Q2RL-ZeroAdv: bc_q=V_BC(s)), Veto-1c (IBRL+20-rollout warmup),
              Veto-1d (Zero-Learning Scale-Norm: sigma_G * u_0 / sigma_u), and
              Q2RL_OfficialScale (reward_scale=5, reward_bias=-1, both argmax=False & argmax=True eval),
              plus lock-in attribution decomposition (alpha*u_0 vs V_BC overestimation).
  Fix 2 (P0): State intercept b_phi(s) + EMA(std(y)) * softplus(g_phi(s)) (bias init = -2.0);
              compares 1-step TD residual (Ours_BP_Q2RL_TD) vs online Critic advantage
              (Ours_BP_Q2RL_Adv); vectorized M=32 stratified sampling for MDN-GMM;
              supports Best-of-K (K=1 or K=8) under identical candidate budget across all arms.
  Fix 3 (P1): Authentic finite/half-space demo early-stopped Gaussian BC & 5-component MDN-GMM
              (50% expert + 50% suboptimal noisy trajectories) with ZERO synthetic if-x>0.1 hacks;
              independent oracle S_+/S_- labeling; exact MetaWorld Sawyer d_a=4.

Vectorized rollouts (n_envs=8 train, n_eval_envs=10 eval) for ~8x speedup on Colab T4/L4/G4
with identical clean Bellman TD critic warmup across all warmup arms (zero strawman handicap).
Strict torch.float32 (allow_tf32=False), identical physical GPU across all arms,
assert_zero_t0_leakage(atol=1e-6), assert_arm_parity (5 keys), zero offline dataset retained,
probe_seeds=[101, 102, 103] strictly disjoint from holdout_seeds=[201..205].
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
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

STAGE0A_ARMS = [
    "Q2RL_Alpha1",
    "Q2RL_OfficialScale",
    "Veto0_Q2RL_ZeroAdv",
    "Veto1a_Q2RL_GlobalAlpha",
    "Veto1b_Q2RL_DecayAlpha",
    "Veto1c_IBRL_Warmup",
    "Veto1d_ScaleNorm_ZeroLearn",
    "IBRL",
    "SAC_Scratch",
]

STAGE0B_ARMS = [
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


# ---------------------------------------------------------------------------
# 1. MetaWorld Sparse Environment Wrapper (v2 / v3 auto-compatible)
# ---------------------------------------------------------------------------
def resolve_metaworld_env_and_policy(task_base: str):
    import metaworld
    import metaworld.policies as mwp

    names = list(metaworld.MT1.ENV_NAMES)
    env_name = None
    for suffix in ("-v3", "-v2", ""):
        cand = f"{task_base}{suffix}"
        if cand in names:
            env_name = cand
            break
    if env_name is None:
        matches = [n for n in names if n.startswith(task_base)]
        if not matches:
            raise ValueError(f"MetaWorld task '{task_base}' not found in MT1.ENV_NAMES")
        env_name = matches[0]

    pol_cls = None
    if "pick-place" in task_base:
        for cname in ("SawyerPickPlaceV3Policy", "SawyerPickPlaceV2Policy"):
            if hasattr(mwp, cname):
                pol_cls = getattr(mwp, cname)
                break
    elif "peg-insert-side" in task_base:
        for cname in ("SawyerPegInsertionSideV3Policy", "SawyerPegInsertionSideV2Policy"):
            if hasattr(mwp, cname):
                pol_cls = getattr(mwp, cname)
                break
    elif "push" in task_base:
        for cname in ("SawyerPushV3Policy", "SawyerPushV2Policy"):
            if hasattr(mwp, cname):
                pol_cls = getattr(mwp, cname)
                break
    elif "assembly" in task_base:
        for cname in ("SawyerAssemblyV3Policy", "SawyerAssemblyV2Policy"):
            if hasattr(mwp, cname):
                pol_cls = getattr(mwp, cname)
                break
    if pol_cls is None:
        raise ValueError(f"No MetaWorld scripted policy found for {task_base}")
    return env_name, pol_cls()


class MetaWorldSparseEnv:
    """
    Terminal-sparse MetaWorld wrapper (Sawyer d_a=4, obs_dim=39, max_steps=200).
      - 'terminal_sparse': r=1.0 & terminated=True on first info['success']>0, else r=0.0 (Q* in [0,1]).
      - 'official_q2rl_scale': r = 5.0 * r_sparse - 1.0 & terminated=True on success (rai-opensource/q2rl).
    """

    def __init__(self, task_base: str, task_seed: int, max_steps: int = 200, reward_mode: str = "terminal_sparse"):
        import metaworld

        self.task_base = task_base
        self.env_name, self.scripted_policy = resolve_metaworld_env_and_policy(task_base)
        self.mt1 = metaworld.MT1(self.env_name, seed=task_seed)
        self.tasks = list(self.mt1.train_tasks)
        self.env = self.mt1.train_classes[self.env_name]()
        self.max_steps = int(max_steps)
        self.reward_mode = reward_mode
        self.action_dim = int(self.env.action_space.shape[0])
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.control_hz = 80.0
        self._step_count = 0
        self._cur_task_idx = 0

    def reset_task(self, task_idx: int, ep_seed: int | None = None) -> np.ndarray:
        self._cur_task_idx = int(task_idx) % len(self.tasks)
        self.env.set_task(self.tasks[self._cur_task_idx])
        self._step_count = 0
        try:
            out = self.env.reset(seed=ep_seed) if ep_seed is not None else self.env.reset()
        except TypeError:
            out = self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        out = self.env.step(act)
        if len(out) == 5:
            obs, raw_rew, _, _, info = out
        else:
            obs, raw_rew, _, info = out
        self._step_count += 1
        success = bool(info.get("success", 0.0) > 0.5)
        r_sparse = 1.0 if success else 0.0
        if self.reward_mode == "official_q2rl_scale":
            r = 5.0 * r_sparse - 1.0
        elif self.reward_mode == "dense_unit":
            # Official MetaWorld dense reward normalized so episodic discounted Q* ~ O(1..2)
            # (solvable on S_- while keeping exact Theorem 1 O(1) reward scale)
            r = float(raw_rew) / 200.0 + (0.5 if success else 0.0)
        elif self.reward_mode == "dense_raw":
            # Official unscaled MetaWorld dense reward (Q* ~ O(500), Theorem 1 high-scale regime)
            r = float(raw_rew)
        else:
            r = r_sparse
        terminated = success
        truncated = (not terminated) and (self._step_count >= self.max_steps)
        return np.asarray(obs, dtype=np.float32), float(r), terminated, truncated, {
            "success": success,
            "r_sparse": r_sparse,
            "raw_rew": float(raw_rew),
            "task_idx": self._cur_task_idx,
        }

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass

    def parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }


# ---------------------------------------------------------------------------
# 2. Authentic Frozen Behavioral Priors (Gaussian Finite-Demo BC & 5-Comp MDN-GMM)
# ---------------------------------------------------------------------------
class GaussianBCPrior(nn.Module):
    """Diagonal Gaussian MLP behavioral prior pi_0(a|s) = N(mu(s), diag(sigma(s)^2))."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.act_dim = act_dim
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Linear(hidden, act_dim)

    def set_obs_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(torch.clamp(std, min=1e-3))

    def dist_params(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_norm = (s - self.obs_mean) / self.obs_std
        h = self.net(s_norm)
        mu = torch.tanh(self.mu_head(h))
        # Smooth bounding in [-3.0, -0.5] (std in [0.05, 0.61]) — avoids dead gradient of hard clamp at init!
        log_std = -3.0 + 2.5 * torch.sigmoid(self.log_std_head(h))
        return mu, log_std

    def nll_loss(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        mu, log_std = self.dist_params(s)
        std = torch.exp(log_std)
        z = (a - mu) / std
        return 0.5 * torch.sum(z ** 2 + 2.0 * log_std + math.log(2.0 * math.pi), dim=-1).mean()

    @torch.no_grad()
    def sample_and_stats(
        self, s: torch.Tensor, k_samples: int = 1, argmax: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.dist_params(s)
        std = torch.exp(log_std)
        B = s.shape[0]
        if argmax:
            a = mu.unsqueeze(1).expand(B, k_samples, self.act_dim)
            z_sq = torch.zeros((B, k_samples), dtype=torch.float32, device=s.device)
        else:
            eps = torch.randn((B, k_samples, self.act_dim), dtype=torch.float32, device=s.device)
            a = mu.unsqueeze(1) + std.unsqueeze(1) * eps
            z_sq = torch.sum(eps ** 2, dim=-1)
        u0 = 0.5 * (float(self.act_dim) - z_sq)
        sigma_u = torch.full((B, 1), math.sqrt(0.5 * self.act_dim), dtype=torch.float32, device=s.device)
        return torch.clamp(a, -1.0, 1.0), u0, sigma_u

    @torch.no_grad()
    def u0_and_sigma(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.dist_params(s)
        std = torch.exp(log_std)
        z_sq = torch.sum(((a - mu) / std) ** 2, dim=-1)
        u0 = 0.5 * (float(self.act_dim) - z_sq)
        sigma_u = torch.full((s.shape[0],), math.sqrt(0.5 * self.act_dim), dtype=torch.float32, device=s.device)
        return u0, sigma_u


class MDNGMMPrior(nn.Module):
    """5-component MDN-GMM prior with vectorized M=32 stratified sampling (External Review Fix 2)."""

    def __init__(self, obs_dim: int, act_dim: int, n_components: int = 5, hidden: int = 256, n_strat_m: int = 32):
        super().__init__()
        self.act_dim = act_dim
        self.K = n_components
        self.n_strat_m = n_strat_m
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.logits_head = nn.Linear(hidden, n_components)
        self.mu_head = nn.Linear(hidden, n_components * act_dim)
        self.log_std_head = nn.Linear(hidden, n_components * act_dim)

    def set_obs_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(torch.clamp(std, min=1e-3))

    def dist_params(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_norm = (s - self.obs_mean) / self.obs_std
        h = self.net(s_norm)
        B = s.shape[0]
        log_pi = F.log_softmax(self.logits_head(h), dim=-1)
        mu = torch.tanh(self.mu_head(h)).view(B, self.K, self.act_dim)
        log_std = (-3.0 + 2.5 * torch.sigmoid(self.log_std_head(h))).view(B, self.K, self.act_dim)
        return log_pi, mu, log_std

    def log_prob_from_params(
        self, a: torch.Tensor, log_pi: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor
    ) -> torch.Tensor:
        squeeze_m = False
        if a.dim() == 2:
            a = a.unsqueeze(1)
            squeeze_m = True
        diff = (a.unsqueeze(2) - mu.unsqueeze(1)) * torch.exp(-log_std.unsqueeze(1))
        log_comp = -0.5 * torch.sum(diff ** 2 + 2.0 * log_std.unsqueeze(1) + math.log(2.0 * math.pi), dim=-1)
        lp = torch.logsumexp(log_pi.unsqueeze(1) + log_comp, dim=-1)
        return lp.squeeze(1) if squeeze_m else lp

    def nll_loss(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        log_pi, mu, log_std = self.dist_params(s)
        return -self.log_prob_from_params(a, log_pi, mu, log_std).mean()

    @torch.no_grad()
    def _entropy_and_sigma_from_params(
        self, log_pi: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = log_pi.shape[0]
        M = self.n_strat_m
        pi = torch.exp(log_pi)
        std = torch.exp(log_std)
        eps = torch.randn((B, self.K, M, self.act_dim), dtype=torch.float32, device=log_pi.device)
        a_strat = (mu.unsqueeze(2) + std.unsqueeze(2) * eps).reshape(B, self.K * M, self.act_dim)
        lp_strat = self.log_prob_from_params(a_strat, log_pi, mu, log_std).view(B, self.K, M)
        mean_lp = torch.sum(pi * lp_strat.mean(dim=-1), dim=-1)
        entropy = -mean_lp
        u0_strat = lp_strat + entropy.view(B, 1, 1)
        var_u = torch.sum(pi * (u0_strat ** 2).mean(dim=-1), dim=-1)
        sigma_u = torch.sqrt(torch.clamp(var_u, min=1e-4))
        return entropy, sigma_u

    @torch.no_grad()
    def sample_and_stats(
        self, s: torch.Tensor, k_samples: int = 1, argmax: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_pi, mu, log_std = self.dist_params(s)
        entropy, sigma_u = self._entropy_and_sigma_from_params(log_pi, mu, log_std)
        B = s.shape[0]
        pi = torch.exp(log_pi)
        std = torch.exp(log_std)
        if argmax:
            comp_idx = torch.argmax(pi, dim=-1).unsqueeze(1).expand(B, k_samples)
            gather_idx = comp_idx.unsqueeze(-1).expand(B, k_samples, self.act_dim)
            a = torch.gather(mu, 1, gather_idx)
        else:
            comp_idx = torch.multinomial(pi, num_samples=k_samples, replacement=True)
            gather_idx = comp_idx.unsqueeze(-1).expand(B, k_samples, self.act_dim)
            mu_sel = torch.gather(mu, 1, gather_idx)
            std_sel = torch.gather(std, 1, gather_idx)
            a = mu_sel + std_sel * torch.randn_like(mu_sel)
        lp = self.log_prob_from_params(a, log_pi, mu, log_std)
        u0 = lp + entropy.unsqueeze(1)
        return torch.clamp(a, -1.0, 1.0), u0, sigma_u.unsqueeze(1)

    @torch.no_grad()
    def u0_and_sigma(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_pi, mu, log_std = self.dist_params(s)
        entropy, sigma_u = self._entropy_and_sigma_from_params(log_pi, mu, log_std)
        lp = self.log_prob_from_params(a, log_pi, mu, log_std)
        return lp + entropy, sigma_u


def eval_prior_batch(
    prior: nn.Module,
    envs: list[MetaWorldSparseEnv],
    task_indices: list[int],
    seed_offset: int,
    max_steps: int,
    device: torch.device,
) -> np.ndarray:
    """Fast batched prior evaluation across a pool of MetaWorld envs."""
    prior.eval()
    n_total = len(task_indices)
    succs = np.zeros(n_total, dtype=np.float32)
    n_par = len(envs)
    with torch.no_grad():
        for start in range(0, n_total, n_par):
            batch_t = task_indices[start : start + n_par]
            m = len(batch_t)
            obs_batch = np.stack(
                [envs[i].reset_task(batch_t[i], ep_seed=seed_offset + start + i) for i in range(m)], axis=0
            )
            active = [True] * m
            for _ in range(max_steps):
                if not any(active):
                    break
                act_idx = [i for i in range(m) if active[i]]
                s_t = torch.tensor(obs_batch[act_idx], dtype=torch.float32, device=device)
                a_s, _, _ = prior.sample_and_stats(s_t, k_samples=1, argmax=False)
                acts_np = a_s[:, 0, :].cpu().numpy()
                for k_i, env_i in enumerate(act_idx):
                    o_next, _, term, trunc, info = envs[env_i].step(acts_np[k_i])
                    obs_batch[env_i] = o_next
                    if term or trunc:
                        active[env_i] = False
                        if info["success"]:
                            succs[start + env_i] = 1.0
    return succs


def train_authentic_prior(
    task_base: str,
    prior_type: str,
    seed: int,
    device: torch.device,
    max_steps: int = 150,
    n_demos_override: int | None = None,
) -> tuple[nn.Module, dict[str, Any], np.ndarray]:
    """
    Trains a converged authentic frozen prior pi_0 from REAL finite narrow-coverage MetaWorld demos
    (or 50% expert + 50% suboptimal noisy trajectories for 5-comp MDN-GMM), then PERMANENTLY DISCARDS
    all offline trajectories before online RL begins!
    Logs BOTH sampled and argmax=True zero-shot SR to prevent high-variance noise illusions.
    """
    tier1_harness.enforce_strict_fp32(seed=seed + 7000, deterministic=True)
    rng = np.random.default_rng(seed + 7000)

    demo_env = MetaWorldSparseEnv(task_base, task_seed=seed + 3000, max_steps=max_steps, reward_mode="terminal_sparse")

    # Auto-detect the primary varying workspace axis purely from initial state geometry (no outcome sorting!)
    init_obs_arr = np.stack(
        [demo_env.reset_task(ti, ep_seed=seed * 100 + ti) for ti in range(len(demo_env.tasks))], axis=0
    )
    cand_axes = [4, 5, 36, 37]
    primary_axis = cand_axes[int(np.argmax([float(np.std(init_obs_arr[:, ax])) for ax in cand_axes]))]
    spatial_order = [int(i) for i in np.argsort(init_obs_arr[:, primary_axis])]

    demo_obs: list[np.ndarray] = []
    demo_act: list[np.ndarray] = []

    if prior_type == "gaussian_finite_demo":
        # Converged finite-demo BC on authentic narrow spatial coverage (10-12 real demos -> 25-45% SR for BOTH sampled & argmax!)
        n_demos = n_demos_override if n_demos_override is not None else (10 if "pick-place" in task_base else 10)
        pool = spatial_order[: max(n_demos, 14)]
        expert_succ = 0
        for ep_i in range(n_demos):
            ti = pool[ep_i % len(pool)]
            obs = demo_env.reset_task(ti, ep_seed=seed * 1000 + ep_i)
            for _ in range(max_steps):
                a_exp = np.asarray(demo_env.scripted_policy.get_action(obs), dtype=np.float32)
                a_noisy = np.clip(a_exp + rng.normal(0.0, 0.02, size=a_exp.shape).astype(np.float32), -1.0, 1.0)
                demo_obs.append(obs.copy())
                demo_act.append(a_noisy.copy())
                obs, _, term, trunc, info = demo_env.step(a_noisy)
                if term or trunc:
                    if info["success"]:
                        expert_succ += 1
                    break
        prior: nn.Module = GaussianBCPrior(demo_env.obs_dim, demo_env.action_dim, hidden=256).to(device)
        total_bc_steps = 2500
    elif prior_type == "gmm_multimodal":
        # 50% authentic expert demos (narrow spatial half) + 50% suboptimal noisy trajectories (across workspace)
        n_half = n_demos_override if n_demos_override is not None else 16
        expert_succ = 0
        for ep_i in range(n_half):
            ti = spatial_order[ep_i % 20]
            obs = demo_env.reset_task(ti, ep_seed=seed * 1000 + ep_i)
            for _ in range(max_steps):
                a_exp = np.asarray(demo_env.scripted_policy.get_action(obs), dtype=np.float32)
                a_noisy = np.clip(a_exp + rng.normal(0.0, 0.02, size=a_exp.shape).astype(np.float32), -1.0, 1.0)
                demo_obs.append(obs.copy())
                demo_act.append(a_noisy.copy())
                obs, _, term, trunc, info = demo_env.step(a_noisy)
                if term or trunc:
                    if info["success"]:
                        expert_succ += 1
                    break
        for ep_i in range(n_half):
            ti = spatial_order[(ep_i * 3) % len(spatial_order)]
            obs = demo_env.reset_task(ti, ep_seed=seed * 1000 + 500 + ep_i)
            drift = rng.normal(0.0, 0.45, size=(demo_env.action_dim,)).astype(np.float32)
            for _ in range(max_steps):
                a_exp = np.asarray(demo_env.scripted_policy.get_action(obs), dtype=np.float32)
                a_sub = np.clip(0.4 * a_exp + drift + rng.normal(0.0, 0.20, size=a_exp.shape).astype(np.float32), -1.0, 1.0)
                demo_obs.append(obs.copy())
                demo_act.append(a_sub.copy())
                obs, _, term, trunc, _ = demo_env.step(a_sub)
                if term or trunc:
                    break
        prior = MDNGMMPrior(demo_env.obs_dim, demo_env.action_dim, n_components=5, hidden=256, n_strat_m=32).to(device)
        total_bc_steps = 3000
    else:
        raise ValueError(f"Unknown prior_type: {prior_type}")

    demo_env.close()

    X_o = torch.tensor(np.asarray(demo_obs, dtype=np.float32), dtype=torch.float32, device=device)
    X_a = torch.tensor(np.asarray(demo_act, dtype=np.float32), dtype=torch.float32, device=device)
    prior.set_obs_norm(X_o.mean(dim=0), X_o.std(dim=0))
    n_trans = X_o.shape[0]
    opt = torch.optim.Adam(prior.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_bc_steps, eta_min=1e-4)

    prior.train()
    last_nll = 0.0
    for _ in range(total_bc_steps):
        idx = torch.randint(0, n_trans, (min(128, n_trans),), device=device)
        loss = prior.nll_loss(X_o[idx], X_a[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        last_nll = float(loss.item())

    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    eval_envs = [
        MetaWorldSparseEnv(task_base, task_seed=seed * 100 + 7, max_steps=max_steps, reward_mode="terminal_sparse")
        for _ in range(10)
    ]
    all_50 = list(range(50))
    t1 = eval_prior_batch(prior, eval_envs, all_50, 950_000 + seed * 1000, max_steps, device)
    t2 = eval_prior_batch(prior, eval_envs, all_50, 960_000 + seed * 1000, max_steps, device)
    oracle_task_sr = 0.5 * (t1 + t2)

    # Also measure argmax=True zero-shot SR explicitly (anti-strawman check)
    argmax_succs = np.zeros(50, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, 50, len(eval_envs)):
            bt = all_50[start : start + len(eval_envs)]
            m = len(bt)
            ob = np.stack([eval_envs[i].reset_task(bt[i], ep_seed=970_000 + seed * 1000 + bt[i]) for i in range(m)], axis=0)
            act_f = [True] * m
            for _ in range(max_steps):
                if not any(act_f):
                    break
                ii = [i for i in range(m) if act_f[i]]
                a_s, _, _ = prior.sample_and_stats(torch.tensor(ob[ii], dtype=torch.float32, device=device), k_samples=1, argmax=True)
                anp = a_s[:, 0, :].cpu().numpy()
                for ki, ei in enumerate(ii):
                    on, _, term, trunc, info = eval_envs[ei].step(anp[ki])
                    ob[ei] = on
                    if term or trunc:
                        act_f[ei] = False
                        if info["success"]:
                            argmax_succs[start + ei] = 1.0
    for e in eval_envs:
        e.close()

    # PERMANENTLY DISCARD ALL OFFLINE DEMO DATA!
    del demo_obs, demo_act, X_o, X_a

    meta = {
        "prior_type": prior_type,
        "primary_spatial_axis": primary_axis,
        "bc_grad_steps": total_bc_steps,
        "bc_final_nll": round(last_nll, 3),
        "expert_demo_succ": expert_succ,
        "demo_transitions_discarded": n_trans,
        "offline_dataset_retained_for_rl": 0,
        "prior_init_sr_sampled": round(float(np.mean(oracle_task_sr)), 4),
        "prior_init_sr_argmax": round(float(np.mean(argmax_succs)), 4),
        "n_s_plus_tasks": int(np.sum(oracle_task_sr >= 0.5)),
        "n_s_minus_tasks": int(np.sum(oracle_task_sr < 0.5)),
    }
    return prior, meta, oracle_task_sr


# ---------------------------------------------------------------------------
# 3. Online RL Networks (SAC + Frozen V_BC + State-Adaptive Calibration Head)
# ---------------------------------------------------------------------------
class MLPValue(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def min_q(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(s, a)
        return torch.minimum(q1, q2)


class DeterministicActor(nn.Module):
    """Exact IBRL (RSS'24) / TD3 deterministic actor: 100% invariant to reward scale R."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, expl_noise: float = 0.1):
        super().__init__()
        self.expl_noise = expl_noise
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def sample(self, s: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu = torch.tanh(self.net(s))
        if deterministic:
            return mu, torch.zeros(s.shape[0], dtype=torch.float32, device=s.device)
        a = torch.clamp(mu + self.expl_noise * torch.randn_like(mu), -1.0, 1.0)
        return a, torch.zeros(s.shape[0], dtype=torch.float32, device=s.device)


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def sample(self, s: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(s)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        std = torch.exp(log_std)
        if deterministic:
            a = torch.tanh(mu)
            return a, torch.zeros(s.shape[0], dtype=torch.float32, device=s.device)
        eps = torch.randn_like(mu)
        a = torch.tanh(mu + std * eps)
        log_prob = -0.5 * (eps ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_prob = log_prob - torch.log(torch.clamp(1.0 - a ** 2, min=1e-6))
        return a, log_prob.sum(dim=-1)  # .sum() per G33


class StateAlphaHead(nn.Module):
    """
    Surgically fixed calibration head (External Review Fix 2):
      alpha_phi(s) = sigma_y_ema * softplus(g_phi(s))  (final bias init = -2.0)
      b_phi(s)     = sigma_y_ema * b_head(s)           (state intercept prevents neg*neg S_- lock-in)
    """

    def __init__(self, obs_dim: int, hidden: int = 128, state_adaptive: bool = True):
        super().__init__()
        self.state_adaptive = state_adaptive
        if state_adaptive:
            self.trunk = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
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
            alpha = sigma_ema * F.softplus(self.g_head(h)).squeeze(-1)
            b = sigma_ema * self.b_head(h).squeeze(-1)
        else:
            B = s.shape[0]
            alpha = (sigma_ema * F.softplus(self.g_param)).expand(B)
            b = (sigma_ema * self.b_param).expand(B)
        return alpha, b


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.cap = capacity
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros((capacity, act_dim), dtype=np.float32)
        self.r = np.zeros((capacity,), dtype=np.float32)
        self.sp = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, a: np.ndarray, r: float, sp: np.ndarray, d: float) -> None:
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.sp[self.ptr] = sp
        self.d[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.s[idx], dtype=torch.float32, device=device),
            torch.tensor(self.a[idx], dtype=torch.float32, device=device),
            torch.tensor(self.r[idx], dtype=torch.float32, device=device),
            torch.tensor(self.sp[idx], dtype=torch.float32, device=device),
            torch.tensor(self.d[idx], dtype=torch.float32, device=device),
        )


def standardize_u(u0: torch.Tensor, sigma_u: torch.Tensor, tau_u: float = 3.0) -> torch.Tensor:
    return tau_u * torch.tanh(u0 / (tau_u * torch.clamp(sigma_u, min=1e-4)))


# ---------------------------------------------------------------------------
# 4. Vectorized Single-Arm Training & Forensic Evaluation Loop
# ---------------------------------------------------------------------------
def run_single_arm(
    arm: str,
    task_base: str,
    seed: int,
    prior_type: str,
    prior_state: dict[str, Any],
    oracle_task_sr: np.ndarray,
    total_steps: int = 100_000,
    max_steps: int = 200,
    best_of_k: int = 1,
    reward_mode_base: str = "terminal_sparse",
    algo: str = "sac",
    warmup_episodes: int = 20,
    n_train_envs: int = 8,
    n_eval_envs: int = 10,
    gamma: float = 0.99,
    tau_u: float = 3.0,
    lambda_alpha: float = 1e-2,
    eval_every: int = 25_000,
    eval_episodes: int = 50,
    device_str: str = "cuda",
) -> dict[str, Any]:
    t_start = time.time()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    reward_mode = "official_q2rl_scale" if (arm == "Q2RL_OfficialScale" and reward_mode_base == "terminal_sparse") else reward_mode_base
    train_envs = [
        MetaWorldSparseEnv(task_base, task_seed=seed * 100 + 7, max_steps=max_steps, reward_mode=reward_mode)
        for _ in range(n_train_envs)
    ]
    eval_envs = [
        MetaWorldSparseEnv(task_base, task_seed=seed * 100 + 7, max_steps=max_steps, reward_mode=reward_mode)
        for _ in range(n_eval_envs)
    ]
    obs_dim, act_dim = train_envs[0].obs_dim, train_envs[0].action_dim
    n_tasks = len(train_envs[0].tasks)

    if prior_type == "gaussian_finite_demo":
        prior: nn.Module = GaussianBCPrior(obs_dim, act_dim, hidden=256).to(device)
    else:
        prior = MDNGMMPrior(obs_dim, act_dim, n_components=5, hidden=256, n_strat_m=32).to(device)
    prior.load_state_dict({k: v.to(device) for k, v in prior_state.items()})
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    # Identical SAC or TD3 backbone across ALL arms
    critic = TwinQCritic(obs_dim, act_dim, hidden=256).to(device)
    critic_target = TwinQCritic(obs_dim, act_dim, hidden=256).to(device)
    critic_target.load_state_dict(critic.state_dict())
    if algo == "td3":
        actor: nn.Module = DeterministicActor(obs_dim, act_dim, hidden=256, expl_noise=0.1).to(device)
        actor_target: nn.Module | None = DeterministicActor(obs_dim, act_dim, hidden=256, expl_noise=0.1).to(device)
        actor_target.load_state_dict(actor.state_dict())
    else:
        actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(device)
        actor_target = None
    log_ent = torch.tensor(math.log(0.01), dtype=torch.float32, device=device, requires_grad=True)
    target_entropy = -float(act_dim)

    opt_q = torch.optim.Adam(critic.parameters(), lr=3e-4)
    opt_pi = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_ent = torch.optim.Adam([log_ent], lr=3e-4)

    uses_q2rl_gate = arm in (
        "Q2RL_Alpha1",
        "Q2RL_OfficialScale",
        "Veto0_Q2RL_ZeroAdv",
        "Veto1a_Q2RL_GlobalAlpha",
        "Veto1b_Q2RL_DecayAlpha",
        "Veto1d_ScaleNorm_ZeroLearn",
        "Ours_BP_Q2RL_TD",
        "Ours_BP_Q2RL_Adv",
        "Abl1_StdOnly_GlobalAlpha",
        "Abl2_StateAlpha_NoStd",
    )
    uses_ibrl_gate = arm in ("IBRL", "Veto1c_IBRL_Warmup")
    uses_bc_warmup = uses_q2rl_gate or (arm == "Veto1c_IBRL_Warmup")

    v_bc_net = MLPValue(obs_dim, hidden=256).to(device)
    v_psi_net = MLPValue(obs_dim, hidden=256).to(device)
    v_psi_target = MLPValue(obs_dim, hidden=256).to(device)
    v_psi_target.load_state_dict(v_psi_net.state_dict())
    opt_vpsi = torch.optim.Adam(v_psi_net.parameters(), lr=3e-4)

    use_state_alpha = arm in ("Ours_BP_Q2RL_TD", "Ours_BP_Q2RL_Adv", "Abl2_StateAlpha_NoStd")
    use_learned_alpha = arm in (
        "Veto1a_Q2RL_GlobalAlpha",
        "Ours_BP_Q2RL_TD",
        "Ours_BP_Q2RL_Adv",
        "Abl1_StdOnly_GlobalAlpha",
        "Abl2_StateAlpha_NoStd",
    )
    use_std_u = arm in ("Ours_BP_Q2RL_TD", "Ours_BP_Q2RL_Adv", "Abl1_StdOnly_GlobalAlpha")
    calib_target_mode = "td" if arm == "Ours_BP_Q2RL_TD" else "adv"

    calib_head = StateAlphaHead(obs_dim, hidden=128, state_adaptive=use_state_alpha).to(device)
    opt_calib = torch.optim.Adam(calib_head.parameters(), lr=1e-3)
    sigma_y_ema = 0.25
    sigma_g_warm = 0.25

    buf = ReplayBuffer(total_steps + warmup_episodes * max_steps + 4000, obs_dim, act_dim)
    rng = np.random.default_rng(seed + 11)

    # --- Phase A: Identical 20-rollout pi_0 warmup + Identical clean Bellman TD Critic warmup ---
    if uses_bc_warmup:
        warm_s_list, warm_a_list, warm_g_list = [], [], []
        warm_env = train_envs[0]
        for ep_i in range(warmup_episodes):
            ti = int(rng.integers(0, n_tasks))
            obs = warm_env.reset_task(ti, ep_seed=seed * 10_000 + ep_i)
            ep_s, ep_a, ep_r = [], [], []
            for _ in range(max_steps):
                s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    a_s, _, _ = prior.sample_and_stats(s_t, k_samples=1, argmax=False)
                act = a_s[0, 0].cpu().numpy()
                next_obs, rew, term, trunc, _ = warm_env.step(act)
                buf.add(obs, act, rew, next_obs, 1.0 if term else 0.0)
                ep_s.append(obs.copy())
                ep_a.append(act.copy())
                ep_r.append(rew)
                obs = next_obs
                if term or trunc:
                    break
            G = 0.0
            ep_g = [0.0] * len(ep_r)
            for idx_t in range(len(ep_r) - 1, -1, -1):
                G = ep_r[idx_t] + gamma * G
                ep_g[idx_t] = G
            warm_s_list.extend(ep_s)
            warm_a_list.extend(ep_a)
            warm_g_list.extend(ep_g)

        W_s = torch.tensor(np.asarray(warm_s_list, dtype=np.float32), dtype=torch.float32, device=device)
        W_a = torch.tensor(np.asarray(warm_a_list, dtype=np.float32), dtype=torch.float32, device=device)
        W_g = torch.tensor(np.asarray(warm_g_list, dtype=np.float32), dtype=torch.float32, device=device)

        if uses_q2rl_gate:
            opt_vbc = torch.optim.Adam(v_bc_net.parameters(), lr=1e-3, weight_decay=1e-4)
            for _ in range(300):
                idx = torch.randint(0, W_s.shape[0], (min(256, W_s.shape[0]),), device=device)
                loss = F.mse_loss(v_bc_net(W_s[idx]), W_g[idx])
                opt_vbc.zero_grad()
                loss.backward()
                opt_vbc.step()
            v_bc_net.eval()
            for p in v_bc_net.parameters():
                p.requires_grad_(False)
            v_psi_net.load_state_dict(v_bc_net.state_dict())
            v_psi_target.load_state_dict(v_bc_net.state_dict())

            with torch.no_grad():
                vbc_w = v_bc_net(W_s)
                mc_resid = W_g - vbc_w
                sigma_g_warm = float(torch.std(mc_resid).item() + 1e-6)
                sigma_y_ema = max(sigma_g_warm, 1e-3)
                u0_w, sig_u_w = prior.u0_and_sigma(W_s, W_a)
                u_feat_w = standardize_u(u0_w, sig_u_w, tau_u) if use_std_u else u0_w

            if use_learned_alpha:
                for _ in range(150):
                    idx = torch.randint(0, W_s.shape[0], (min(256, W_s.shape[0]),), device=device)
                    a_p, b_p = calib_head(W_s[idx], sigma_y_ema)
                    loss_c = torch.mean((mc_resid[idx] - b_p - a_p * u_feat_w[idx]) ** 2) + lambda_alpha * torch.mean(a_p ** 2)
                    opt_calib.zero_grad()
                    loss_c.backward()
                    opt_calib.step()

        # Identical clean Bellman TD critic warmup across ALL warmup arms (no toxic unbounded u_0 extrapolation!)
        for _ in range(250):
            s_b, a_b, r_b, sp_b, d_b = buf.sample(min(256, buf.size), device)
            with torch.no_grad():
                ap_bc, _, _ = prior.sample_and_stats(sp_b, k_samples=1, argmax=False)
                q_next = critic_target.min_q(sp_b, ap_bc[:, 0, :])
                y_w = r_b + gamma * (1.0 - d_b) * q_next
            q1, q2 = critic(s_b, a_b)
            loss_q = F.mse_loss(q1, y_w) + F.mse_loss(q2, y_w)
            opt_q.zero_grad()
            loss_q.backward()
            opt_q.step()
            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_target.parameters()):
                    pt.data.mul_(0.99).add_(0.01 * p.data)

    @torch.no_grad()
    def get_alpha_and_u_batch(
        s_t: torch.Tensor, u0: torch.Tensor, sig_u: torch.Tensor, step_now: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = s_t.shape[0]
        if arm in ("Q2RL_Alpha1", "Q2RL_OfficialScale"):
            return torch.ones((B, 1), dtype=torch.float32, device=device), u0
        if arm == "Veto0_Q2RL_ZeroAdv":
            return torch.zeros((B, 1), dtype=torch.float32, device=device), u0
        if arm == "Veto1b_Q2RL_DecayAlpha":
            val = math.exp(-float(step_now) / 25_000.0)
            return torch.full((B, 1), val, dtype=torch.float32, device=device), u0
        if arm == "Veto1d_ScaleNorm_ZeroLearn":
            return sigma_g_warm / torch.clamp(sig_u, min=1e-4), u0
        a_vec, _ = calib_head(s_t, max(sigma_y_ema, 1e-4))
        u_eff = standardize_u(u0, sig_u, tau_u) if use_std_u else u0
        return a_vec.unsqueeze(1), u_eff

    @torch.no_grad()
    def select_action_batch(
        obs_batch: np.ndarray,
        step_now: int,
        deterministic_rl: bool = False,
        prior_argmax: bool = False,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Single fused GPU pass for B parallel envs -> eliminates 8-10x per-step sync overhead."""
        B = obs_batch.shape[0]
        s_t = torch.tensor(obs_batch, dtype=torch.float32, device=device)
        a_rl_t, _ = actor.sample(s_t, deterministic=deterministic_rl)

        if arm == "SAC_Scratch":
            z_b = np.zeros(B, dtype=bool)
            return a_rl_t.cpu().numpy(), {
                "picked_bc": z_b,
                "q_rl_better": z_b,
                "vbc_over": z_b,
                "alpha_u_over": z_b,
                "alpha": np.zeros(B, dtype=np.float32),
            }

        a_bc_k, u0_k, sig_u = prior.sample_and_stats(s_t, k_samples=best_of_k, argmax=prior_argmax)
        q_rl_arl = critic.min_q(s_t, a_rl_t)  # [B]

        if uses_ibrl_gate:
            s_rep = s_t.unsqueeze(1).expand(B, best_of_k, obs_dim).reshape(B * best_of_k, obs_dim)
            a_rep = a_bc_k.reshape(B * best_of_k, act_dim)
            q_rl_cands = critic.min_q(s_rep, a_rep).view(B, best_of_k)
            best_k = torch.argmax(q_rl_cands, dim=1)  # [B]
            b_idx = torch.arange(B, device=device)
            q_rl_abc = q_rl_cands[b_idx, best_k]
            a_bc_best = a_bc_k[b_idx, best_k]
            picked_bc = q_rl_abc >= q_rl_arl
            acts = torch.where(picked_bc.unsqueeze(-1), a_bc_best, a_rl_t)
            return acts.cpu().numpy(), {
                "picked_bc": picked_bc.cpu().numpy(),
                "q_rl_better": (q_rl_arl > q_rl_abc).cpu().numpy(),
                "vbc_over": np.zeros(B, dtype=bool),
                "alpha_u_over": np.zeros(B, dtype=bool),
                "alpha": np.zeros(B, dtype=np.float32),
            }

        v_bc = v_bc_net(s_t)  # [B]
        alpha_t, u_eff_k = get_alpha_and_u_batch(s_t, u0_k, sig_u, step_now)  # [B, 1], [B, K]
        q_prior_k = v_bc.unsqueeze(1) + alpha_t * u_eff_k  # [B, K]
        best_k = torch.argmax(q_prior_k, dim=1)
        b_idx = torch.arange(B, device=device)
        q_prior_best = q_prior_k[b_idx, best_k]
        a_bc_best = a_bc_k[b_idx, best_k]
        q_rl_abc = critic.min_q(s_t, a_bc_best)

        picked_bc = q_prior_best >= q_rl_arl
        q_rl_better = q_rl_arl > q_rl_abc
        vbc_over = (v_bc >= q_rl_arl) & q_rl_better & picked_bc
        alpha_u_over = (v_bc < q_rl_arl) & picked_bc & q_rl_better
        acts = torch.where(picked_bc.unsqueeze(-1), a_bc_best, a_rl_t)

        return acts.cpu().numpy(), {
            "picked_bc": picked_bc.cpu().numpy(),
            "q_rl_better": q_rl_better.cpu().numpy(),
            "vbc_over": vbc_over.cpu().numpy(),
            "alpha_u_over": alpha_u_over.cpu().numpy(),
            "alpha": alpha_t.squeeze(1).cpu().numpy(),
        }

    def evaluate_policy(step_now: int, prior_argmax: bool = False, n_eps: int | None = None) -> dict[str, Any]:
        n_run = eval_episodes if n_eps is None else n_eps
        stride = max(1, n_tasks // n_run)
        task_list = [(i * stride) % n_tasks for i in range(n_run)]

        succs = np.zeros(n_run, dtype=np.float32)
        s_plus_succs, s_minus_succs = [], []
        alpha_plus, alpha_minus = [], []
        lock_tot_all, lock_au_all, lock_vbc_all = [], [], []
        lock_tot_m, lock_au_m, lock_vbc_m = [], [], []
        bc_sel_p, bc_sel_m = [], []

        for start in range(0, n_run, n_eval_envs):
            batch_t = task_list[start : start + n_eval_envs]
            m = len(batch_t)
            obs_b = np.stack(
                [eval_envs[i].reset_task(batch_t[i], ep_seed=500_000 + seed * 1000 + batch_t[i]) for i in range(m)],
                axis=0,
            )
            active = [True] * m
            is_plus_b = [bool(oracle_task_sr[batch_t[i]] >= 0.5) for i in range(m)]
            for _ in range(max_steps):
                if not any(active):
                    break
                act_idx = [i for i in range(m) if active[i]]
                acts_np, st = select_action_batch(
                    obs_b[act_idx], step_now, deterministic_rl=True, prior_argmax=prior_argmax
                )
                for k_i, env_i in enumerate(act_idx):
                    ip = is_plus_b[env_i]
                    if ip:
                        alpha_plus.append(float(st["alpha"][k_i]))
                        bc_sel_p.append(1.0 if st["picked_bc"][k_i] else 0.0)
                    else:
                        alpha_minus.append(float(st["alpha"][k_i]))
                        bc_sel_m.append(1.0 if st["picked_bc"][k_i] else 0.0)
                    if st["q_rl_better"][k_i]:
                        lt = 1.0 if st["picked_bc"][k_i] else 0.0
                        la = 1.0 if st["alpha_u_over"][k_i] else 0.0
                        lv = 1.0 if st["vbc_over"][k_i] else 0.0
                        lock_tot_all.append(lt)
                        lock_au_all.append(la)
                        lock_vbc_all.append(lv)
                        if not ip:
                            lock_tot_m.append(lt)
                            lock_au_m.append(la)
                            lock_vbc_m.append(lv)
                    o_next, _, term, trunc, info = eval_envs[env_i].step(acts_np[k_i])
                    obs_b[env_i] = o_next
                    if term or trunc:
                        active[env_i] = False
                        if info["success"]:
                            succs[start + env_i] = 1.0
            for i in range(m):
                if is_plus_b[i]:
                    s_plus_succs.append(float(succs[start + i]))
                else:
                    s_minus_succs.append(float(succs[start + i]))

        auroc = 0.5
        ratio_pm = 1.0
        if alpha_plus and alpha_minus:
            ap = np.asarray(alpha_plus, dtype=np.float64)
            am = np.asarray(alpha_minus, dtype=np.float64)
            auroc = compute_auroc(np.concatenate([ap, am]), np.concatenate([np.ones(len(ap)), np.zeros(len(am))]))
            ratio_pm = float(np.mean(ap) / (np.mean(am) + 1e-6))

        def sm(xs: list[float]) -> float:
            return round(float(np.mean(xs)), 4) if xs else 0.0

        return {
            "step": step_now,
            "sr": round(float(np.mean(succs)), 4),
            "sr_s_plus": sm(s_plus_succs),
            "sr_s_minus": sm(s_minus_succs),
            "per_episode_success": [bool(x > 0.5) for x in succs],
            "alpha_s_plus_mean": sm(alpha_plus),
            "alpha_s_minus_mean": sm(alpha_minus),
            "alpha_ratio_plus_over_minus": round(ratio_pm, 4),
            "alpha_auroc": round(auroc, 4),
            "bc_select_rate_s_plus": sm(bc_sel_p),
            "bc_select_rate_s_minus": sm(bc_sel_m),
            "lockin_all": {
                "total": sm(lock_tot_all),
                "from_alpha_u0": sm(lock_au_all),
                "from_vbc_overest": sm(lock_vbc_all),
                "n_qrl_better_steps": len(lock_tot_all),
            },
            "lockin_s_minus": {
                "total": sm(lock_tot_m),
                "from_alpha_u0": sm(lock_au_m),
                "from_vbc_overest": sm(lock_vbc_m),
                "n_qrl_better_steps": len(lock_tot_m),
            },
        }

    # --- Phase B: Vectorized Online RL Loop (n_train_envs parallel envs, UTD=0.5 or 1.0) ---
    eval_curve: list[dict[str, Any]] = [evaluate_policy(0, prior_argmax=False, n_eps=min(20, eval_episodes))]
    next_eval_step = eval_every

    late_lock_tot, late_lock_au, late_lock_vbc = [], [], []
    late_lock_tot_m, late_lock_au_m, late_lock_vbc_m = [], [], []

    ep_counter = 0
    cur_tasks = [int(rng.integers(0, n_tasks)) for _ in range(n_train_envs)]
    obs_vec = np.stack(
        [train_envs[i].reset_task(cur_tasks[i], ep_seed=seed * 100_000 + i) for i in range(n_train_envs)],
        axis=0,
    )
    ep_counter += n_train_envs

    online_steps = 0
    batch_size = 256
    # Perform 4 gradient updates per 8-env parallel step => UTD = 0.5 (identical across ALL arms, super fast & stable!)
    grad_steps_per_vec_step = 4

    while online_steps < total_steps:
        if arm == "SAC_Scratch" and online_steps < 1000:
            acts_vec = rng.uniform(-1.0, 1.0, size=(n_train_envs, act_dim)).astype(np.float32)
            st = {
                "picked_bc": np.zeros(n_train_envs, dtype=bool),
                "q_rl_better": np.zeros(n_train_envs, dtype=bool),
                "vbc_over": np.zeros(n_train_envs, dtype=bool),
                "alpha_u_over": np.zeros(n_train_envs, dtype=bool),
            }
        else:
            acts_vec, st = select_action_batch(obs_vec, online_steps, deterministic_rl=False, prior_argmax=False)

        in_late = online_steps >= int(0.8 * total_steps)
        for i in range(n_train_envs):
            if in_late and st["q_rl_better"][i]:
                lt = 1.0 if st["picked_bc"][i] else 0.0
                la = 1.0 if st["alpha_u_over"][i] else 0.0
                lv = 1.0 if st["vbc_over"][i] else 0.0
                late_lock_tot.append(lt)
                late_lock_au.append(la)
                late_lock_vbc.append(lv)
                if oracle_task_sr[cur_tasks[i]] < 0.5:
                    late_lock_tot_m.append(lt)
                    late_lock_au_m.append(la)
                    late_lock_vbc_m.append(lv)

            next_obs, rew, term, trunc, _ = train_envs[i].step(acts_vec[i])
            buf.add(obs_vec[i], acts_vec[i], rew, next_obs, 1.0 if term else 0.0)
            if term or trunc:
                cur_tasks[i] = int(rng.integers(0, n_tasks))
                obs_vec[i] = train_envs[i].reset_task(cur_tasks[i], ep_seed=seed * 100_000 + ep_counter)
                ep_counter += 1
            else:
                obs_vec[i] = next_obs

        online_steps += n_train_envs

        if buf.size >= 1000:
            for _ in range(grad_steps_per_vec_step):
                s_b, a_b, r_b, sp_b, d_b = buf.sample(batch_size, device)
                ent_coef = torch.clamp(torch.exp(log_ent).detach(), min=1e-4, max=0.05)

                with torch.no_grad():
                    # Standard RLPD/IBRL/Q2RL backup: backup_entropy=False keeps Q_RL on true reward scale!
                    if algo == "td3" and actor_target is not None:
                        ap_det, _ = actor_target.sample(sp_b, deterministic=True)
                        noise = torch.clamp(0.2 * torch.randn_like(ap_det), -0.5, 0.5)
                        ap_rl = torch.clamp(ap_det + noise, -1.0, 1.0)
                    else:
                        ap_rl, _ = actor.sample(sp_b, deterministic=False)
                    q_next_rl = critic_target.min_q(sp_b, ap_rl)
                    if uses_ibrl_gate:
                        ap_bc, _, _ = prior.sample_and_stats(sp_b, k_samples=1, argmax=False)
                        q_next_bc = critic_target.min_q(sp_b, ap_bc[:, 0, :])
                        q_next = torch.maximum(q_next_rl, q_next_bc)
                    elif uses_q2rl_gate:
                        ap_bc_k, u0_p, sig_p = prior.sample_and_stats(sp_b, k_samples=1, argmax=False)
                        ap_bc = ap_bc_k[:, 0, :]
                        v_bc_p = v_bc_net(sp_b)
                        a_p_t, u_eff_p = get_alpha_and_u_batch(sp_b, u0_p, sig_p, online_steps)
                        q_prior_p = v_bc_p + (a_p_t * u_eff_p).squeeze(1)
                        pick_bc_p = q_prior_p >= q_next_rl
                        q_next_bc = critic_target.min_q(sp_b, ap_bc)
                        q_next = torch.where(pick_bc_p, q_next_bc, q_next_rl)
                    else:
                        q_next = q_next_rl
                    y_q = r_b + gamma * (1.0 - d_b) * q_next

                q1, q2 = critic(s_b, a_b)
                loss_q = F.mse_loss(q1, y_q) + F.mse_loss(q2, y_q)
                opt_q.zero_grad()
                loss_q.backward()
                opt_q.step()

                if algo == "td3":
                    a_pi, _ = actor.sample(s_b, deterministic=True)
                    loss_pi = -critic.min_q(s_b, a_pi).mean()
                    opt_pi.zero_grad()
                    loss_pi.backward()
                    opt_pi.step()
                    with torch.no_grad():
                        if actor_target is not None:
                            for p, pt in zip(actor.parameters(), actor_target.parameters()):
                                pt.data.mul_(0.995).add_(0.005 * p.data)
                else:
                    a_pi, lp_pi = actor.sample(s_b, deterministic=False)
                    q_pi = critic.min_q(s_b, a_pi)
                    loss_pi = (ent_coef * lp_pi - q_pi).mean()
                    opt_pi.zero_grad()
                    loss_pi.backward()
                    opt_pi.step()

                    loss_ent = -(log_ent * (lp_pi.detach() + target_entropy)).mean()
                    opt_ent.zero_grad()
                    loss_ent.backward()
                    opt_ent.step()

                with torch.no_grad():
                    for p, pt in zip(critic.parameters(), critic_target.parameters()):
                        pt.data.mul_(0.995).add_(0.005 * p.data)

                if use_learned_alpha:
                    if calib_target_mode == "td":
                        with torch.no_grad():
                            y_v = r_b + gamma * (1.0 - d_b) * v_psi_target(sp_b)
                        loss_v = F.mse_loss(v_psi_net(s_b), y_v)
                        opt_vpsi.zero_grad()
                        loss_v.backward()
                        opt_vpsi.step()
                        with torch.no_grad():
                            for p, pt in zip(v_psi_net.parameters(), v_psi_target.parameters()):
                                pt.data.mul_(0.995).add_(0.005 * p.data)
                            y_cal = r_b + gamma * (1.0 - d_b) * v_psi_target(sp_b) - v_psi_net(s_b)
                    else:
                        with torch.no_grad():
                            a_cur, _ = actor.sample(s_b, deterministic=False)
                            v_rl_s = critic.min_q(s_b, a_cur)
                            y_cal = critic.min_q(s_b, a_b) - v_rl_s

                    with torch.no_grad():
                        std_y = float(torch.std(y_cal).item())
                        if math.isfinite(std_y) and std_y > 1e-6:
                            sigma_y_ema = 0.99 * sigma_y_ema + 0.01 * std_y
                        u0_b, sig_u_b = prior.u0_and_sigma(s_b, a_b)
                        u_feat_b = standardize_u(u0_b, sig_u_b, tau_u) if use_std_u else u0_b

                    a_pred, b_pred = calib_head(s_b, max(sigma_y_ema, 1e-4))
                    resid = y_cal.detach() - b_pred - a_pred * u_feat_b
                    loss_cal = torch.mean(resid ** 2) + lambda_alpha * torch.mean(a_pred ** 2)
                    opt_calib.zero_grad()
                    loss_cal.backward()
                    opt_calib.step()

        if online_steps >= next_eval_step:
            is_final = online_steps >= total_steps
            ev = evaluate_policy(
                online_steps, prior_argmax=False, n_eps=eval_episodes if is_final else min(20, eval_episodes)
            )
            eval_curve.append(ev)
            next_eval_step += eval_every

    if eval_curve[-1]["step"] < total_steps or len(eval_curve[-1]["per_episode_success"]) < eval_episodes:
        eval_curve.append(evaluate_policy(total_steps, prior_argmax=False, n_eps=eval_episodes))

    final_eval_sampled = eval_curve[-1]
    final_eval_argmax = evaluate_policy(total_steps, prior_argmax=True, n_eps=eval_episodes) if uses_q2rl_gate else None

    for e in train_envs + eval_envs:
        e.close()

    def sm(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    norm_auc = float(np.mean([e["sr"] for e in eval_curve]))
    res = {
        "arm": arm,
        "task": task_base,
        "seed": seed,
        "prior_type": prior_type,
        "reward_mode": reward_mode,
        "best_of_k": best_of_k,
        "total_steps": total_steps,
        "final_sr": final_eval_sampled["sr"],
        "final_sr_s_plus": final_eval_sampled["sr_s_plus"],
        "final_sr_s_minus": final_eval_sampled["sr_s_minus"],
        "final_sr_argmax_query": final_eval_argmax["sr"] if final_eval_argmax else None,
        "norm_auc": round(norm_auc, 4),
        "final_alpha_s_plus": final_eval_sampled["alpha_s_plus_mean"],
        "final_alpha_s_minus": final_eval_sampled["alpha_s_minus_mean"],
        "final_alpha_ratio": final_eval_sampled["alpha_ratio_plus_over_minus"],
        "final_alpha_auroc": final_eval_sampled["alpha_auroc"],
        "final_bc_select_s_plus": final_eval_sampled["bc_select_rate_s_plus"],
        "final_bc_select_s_minus": final_eval_sampled["bc_select_rate_s_minus"],
        "final_eval_lockin_all": final_eval_sampled["lockin_all"],
        "final_eval_lockin_s_minus": final_eval_sampled["lockin_s_minus"],
        "late_online_lockin_all": {
            "total": sm(late_lock_tot),
            "from_alpha_u0": sm(late_lock_au),
            "from_vbc_overest": sm(late_lock_vbc),
            "n_qrl_better_steps": len(late_lock_tot),
        },
        "late_online_lockin_s_minus": {
            "total": sm(late_lock_tot_m),
            "from_alpha_u0": sm(late_lock_au_m),
            "from_vbc_overest": sm(late_lock_vbc_m),
            "n_qrl_better_steps": len(late_lock_tot_m),
        },
        "final_per_episode_success": final_eval_sampled["per_episode_success"],
        "eval_curve": [{k: v for k, v in e.items() if k != "per_episode_success"} for e in eval_curve],
        "elapsed_sec": round(time.time() - t_start, 2),
        "fp32_guard": fp32_info,
    }
    am_str = f"{res['final_sr_argmax_query']*100:.1f}%" if res["final_sr_argmax_query"] is not None else "n/a"
    print(
        f"[{task_base}|s{seed}|{arm}|K={best_of_k}] SR={res['final_sr']*100:.1f}% "
        f"(S+={res['final_sr_s_plus']*100:.1f}%, S-={res['final_sr_s_minus']*100:.1f}%, argmax={am_str}) "
        f"AUC={res['norm_auc']*100:.1f}% | "
        f"Lock(all)={res['late_online_lockin_all']['total']*100:.1f}% "
        f"[a*u0={res['late_online_lockin_all']['from_alpha_u0']*100:.1f}%, Vbc={res['late_online_lockin_all']['from_vbc_overest']*100:.1f}%] "
        f"Lock(S-)={res['late_online_lockin_s_minus']['total']*100:.1f}% | "
        f"alpha(+/-)={res['final_alpha_ratio']:.2f}x AUROC={res['final_alpha_auroc']:.3f} ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res


def _worker_run(kwargs: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    return run_single_arm(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["pick-place", "peg-insert-side"])
    parser.add_argument("--seeds", nargs="+", type=int, default=PROBE_SEEDS)
    parser.add_argument("--arms", nargs="+", default=STAGE0A_ARMS)
    parser.add_argument("--prior-type", choices=("gaussian_finite_demo", "gmm_multimodal"), default="gaussian_finite_demo")
    parser.add_argument("--reward-mode", choices=("terminal_sparse", "dense_unit", "dense_raw"), default="terminal_sparse")
    parser.add_argument("--algo", choices=("sac", "td3"), default="sac")
    parser.add_argument("--total-steps", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--best-of-k", type=int, default=1)
    parser.add_argument("--n-demos", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    overlap = set(args.seeds) & set(HOLDOUT_SEEDS)
    if overlap:
        raise AssertionError(f"G5 violation: probe seeds overlap holdout seeds: {sorted(overlap)}")

    t0 = time.time()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0_obs_by_arm = {}
    arm_configs = {}
    for a in args.arms:
        rmode = "official_q2rl_scale" if (a == "Q2RL_OfficialScale" and args.reward_mode == "terminal_sparse") else args.reward_mode
        e_chk = MetaWorldSparseEnv(args.tasks[0], task_seed=args.seeds[0] * 100 + 7, max_steps=args.max_steps, reward_mode=rmode)
        t0_obs_by_arm[a] = e_chk.reset_task(0, ep_seed=123456)
        arm_configs[a] = e_chk.parity_config()
        e_chk.close()
    t0_leakage_receipt = tier1_harness.assert_zero_t0_leakage(t0_obs_by_arm, atol=1e-6)
    arm_parity_receipt = tier1_harness.assert_arm_parity(arm_configs)
    print(f"HARD ASSERTS PASSED: {t0_leakage_receipt} | {arm_parity_receipt}", flush=True)

    prior_bank: dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any], np.ndarray]] = {}
    prior_meta_log: dict[str, Any] = {}
    for task in args.tasks:
        for seed in args.seeds:
            prior_mod, p_meta, oracle_sr = train_authentic_prior(
                task_base=task,
                prior_type=args.prior_type,
                seed=seed,
                device=device,
                max_steps=args.max_steps,
                n_demos_override=args.n_demos,
            )
            cpu_state = {k: v.detach().cpu() for k, v in prior_mod.state_dict().items()}
            prior_bank[(task, seed)] = (cpu_state, p_meta, oracle_sr)
            prior_meta_log[f"{task}_s{seed}"] = p_meta
            print(f"PRIOR READY [{task}|s{seed}|{args.prior_type}]: {p_meta}", flush=True)

    def write_snapshot(res_list: list[dict[str, Any]]) -> str:
        by_arm: dict[str, Any] = {}
        by_task_arm: dict[str, Any] = {}
        for arm in args.arms:
            sub = [r for r in res_list if r["arm"] == arm]
            if not sub:
                continue
            by_arm[arm] = {
                "n_runs": len(sub),
                "mean_sr_pct": round(100.0 * float(np.mean([r["final_sr"] for r in sub])), 2),
                "std_sr_pct": round(100.0 * float(np.std([r["final_sr"] for r in sub])), 2),
                "mean_sr_s_plus_pct": round(100.0 * float(np.mean([r["final_sr_s_plus"] for r in sub])), 2),
                "mean_sr_s_minus_pct": round(100.0 * float(np.mean([r["final_sr_s_minus"] for r in sub])), 2),
                "mean_norm_auc_pct": round(100.0 * float(np.mean([r["norm_auc"] for r in sub])), 2),
                "mean_late_lockin_total_pct": round(100.0 * float(np.mean([r["late_online_lockin_all"]["total"] for r in sub])), 2),
                "mean_late_lockin_alpha_u0_pct": round(100.0 * float(np.mean([r["late_online_lockin_all"]["from_alpha_u0"] for r in sub])), 2),
                "mean_late_lockin_vbc_pct": round(100.0 * float(np.mean([r["late_online_lockin_all"]["from_vbc_overest"] for r in sub])), 2),
                "mean_late_lockin_s_minus_pct": round(100.0 * float(np.mean([r["late_online_lockin_s_minus"]["total"] for r in sub])), 2),
                "mean_alpha_ratio": round(float(np.mean([r["final_alpha_ratio"] for r in sub])), 4),
                "mean_alpha_auroc": round(float(np.mean([r["final_alpha_auroc"] for r in sub])), 4),
            }
            if sub[0]["final_sr_argmax_query"] is not None:
                by_arm[arm]["mean_sr_argmax_query_pct"] = round(
                    100.0 * float(np.mean([r["final_sr_argmax_query"] for r in sub])), 2
                )
        for task in args.tasks:
            by_task_arm[task] = {}
            for arm in args.arms:
                sub = [r for r in res_list if r["task"] == task and r["arm"] == arm]
                if not sub:
                    continue
                by_task_arm[task][arm] = {
                    "mean_sr_pct": round(100.0 * float(np.mean([r["final_sr"] for r in sub])), 2),
                    "mean_norm_auc_pct": round(100.0 * float(np.mean([r["norm_auc"] for r in sub])), 2),
                    "mean_late_lockin_total_pct": round(100.0 * float(np.mean([r["late_online_lockin_all"]["total"] for r in sub])), 2),
                    "mean_late_lockin_alpha_u0_pct": round(100.0 * float(np.mean([r["late_online_lockin_all"]["from_alpha_u0"] for r in sub])), 2),
                    "mean_late_lockin_vbc_pct": round(100.0 * float(np.mean([r["late_online_lockin_all"]["from_vbc_overest"] for r in sub])), 2),
                    "mean_alpha_ratio": round(float(np.mean([r["final_alpha_ratio"] for r in sub])), 4),
                    "mean_alpha_auroc": round(float(np.mean([r["final_alpha_auroc"] for r in sub])), 4),
                }
        payload = {
            "experiment_id": "AR106-01",
            "prior_type": args.prior_type,
            "best_of_k": args.best_of_k,
            "tasks": args.tasks,
            "action_dim_verified": 4,
            "reward_protocol": f"{args.reward_mode} (Q2RL_OfficialScale uses reward_scale=5, reward_bias=-1 when terminal_sparse)",
            "probe_seeds": args.seeds,
            "holdout_seeds_reserved": HOLDOUT_SEEDS,
            "seed_isolation_verified": True,
            "fp32_guard": fp32_info,
            "t0_leakage_receipt": t0_leakage_receipt,
            "arm_parity_receipt": arm_parity_receipt,
            "prior_metadata": prior_meta_log,
            "summary_by_arm": by_arm,
            "summary_by_task_arm": by_task_arm,
            "completed_runs": len(res_list),
            "elapsed_sec": round(time.time() - t0, 2),
            "runs": res_list,
        }
        return tier1_harness.atomic_write_json_no_bom(args.out, payload)

    jobs = []
    for task in args.tasks:
        for seed in args.seeds:
            cpu_state, _, oracle_sr = prior_bank[(task, seed)]
            for arm in args.arms:
                jobs.append(
                    {
                        "arm": arm,
                        "task_base": task,
                        "seed": seed,
                        "prior_type": args.prior_type,
                        "prior_state": cpu_state,
                        "oracle_task_sr": oracle_sr,
                        "total_steps": args.total_steps,
                        "max_steps": args.max_steps,
                        "best_of_k": args.best_of_k,
                        "reward_mode_base": args.reward_mode,
                        "algo": args.algo,
                        "device_str": "cuda" if torch.cuda.is_available() else "cpu",
                    }
                )

    results: list[dict[str, Any]] = []
    n_workers = max(1, min(int(args.workers), len(jobs)))
    if n_workers == 1:
        for j in jobs:
            results.append(_worker_run(j))
            write_snapshot(results)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_run, j) for j in jobs]
            for fut in as_completed(futs):
                results.append(fut.result())
                write_snapshot(results)

    sha = write_snapshot(results)
    with open(args.out, "r", encoding="utf-8") as f:
        final_p = json.load(f)
    print(f"\n=== SUMMARY ({args.out}, sha256={sha}, {final_p['elapsed_sec']}s) ===")
    print(json.dumps(final_p["summary_by_arm"], indent=2), flush=True)


if __name__ == "__main__":
    main()
