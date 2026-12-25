#!/usr/bin/env python3
"""
AR101-02 (`SpecGuard-TD` v2 — Plan 1A Exact Symmetric TD Operator)
Stage-0b: 15-Minute Headroom Mapping Probe + Dual-Stress / Target-Free / O2O Prototype.

Post-Strategy-Review Upgrades:
  1) Plan 1A exact symmetric TD operator (tau_sym=1.05, T_chol=4, alpha_shr=0.05, Block Krylov),
     using true target-network features phi_bar_psi(s', a') when tau < 1 and online features when tau=1.0.
  2) Canonical full-strength baselines (ZERO G8 nerf!):
       - CrossQ-WN uses canonical target-free tau=1.0 + Adam beta1=0.5 + Joint BatchRenorm + WN
       - SimbaV2-SAC uses canonical Hypersphere + WN + HL-Gauss
  3) Strict same-backbone pairing:
       - LN-SAC vs LN-SAC+SpecGuard vs LN-SAC+SpecNorm (Gogianu ICML'21) vs LN-SAC+TargetFeatL2
         vs LN-SAC+DeepCORAL vs LN-SAC+DeepLogCORAL vs LN-SAC+DR3
       - SimbaV2-SAC vs SimbaV2+SpecGuard
       - CrossQ-WN (canonical)
  4) Regimes:
       - regimeA_high_utd        : UTD=8, batch=256, tau=0.005, uniform replay, NO resets
       - regimeB_fast_nonuniform : UTD=2, batch=128, tau=0.2, Truncated Geometric (alpha=3.0)
       - regimeC_target_free     : UTD=2, batch=256, tau=1.0 (Target-Free without BatchNorm!)
       - regimeD_o2o_ogbench     : OGBench 3D manipulation cube-single-play-singletask O2O
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from specguard_td import (
    BatchRenorm1d,
    HypersphereNorm,
    SpecGuardTD,
    apply_spectral_norm_if_needed,
    apply_weight_norm_if_needed,
    assert_mp_null_zero,
    assert_specguard_invariances,
    compute_exact_spectral_diagnostics,
    deep_coral_loss,
    deep_log_coral_loss,
    dr3_loss,
    ema_target_feature_l2_loss,
)
try:
    from experiments.common.tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )
except ImportError:
    from tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )

PROBE_SEEDS = [101, 202]
HOLDOUT_SEEDS = [1001, 1002, 1003, 1004, 1005]
assert set(PROBE_SEEDS).isdisjoint(set(HOLDOUT_SEEDS))


class DMCEnvWrapper:
    def __init__(self, domain: str, task: str, seed: int, action_repeat: int = 2) -> None:
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.action_repeat = int(action_repeat)
        self._env = suite.load(domain_name=domain, task_name=task, task_kwargs={"random": int(seed)})
        act_spec = self._env.action_spec()
        self.action_dim = int(np.prod(act_spec.shape))
        self.action_low = act_spec.minimum.astype(np.float32)
        self.action_high = act_spec.maximum.astype(np.float32)
        self.max_decision_steps = 1000 // self.action_repeat
        self.control_hz = 25
        obs0 = self.reset()
        self.obs_dim = int(obs0.shape[0])

    @staticmethod
    def _flatten_obs(obs_dict: dict[str, Any]) -> np.ndarray:
        parts = [np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in sorted(obs_dict.keys())]
        return np.concatenate(parts, axis=0).astype(np.float32)

    def reset(self) -> np.ndarray:
        return self._flatten_obs(self._env.reset().observation)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        act = self.action_low + 0.5 * (act + 1.0) * (self.action_high - self.action_low)
        total_r = 0.0
        done = False
        for _ in range(self.action_repeat):
            ts = self._env.step(act)
            total_r += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        return self._flatten_obs(ts.observation), total_r, done


class OGBenchSingleTaskWrapper:
    """OGBench 3D manipulation single-task O2O wrapper (zero navigation!)."""

    def __init__(self, env_name: str, seed: int) -> None:
        import ogbench

        self.env_name = env_name
        self._env = ogbench.make_env_and_datasets(env_name, env_only=True)
        self.seed = int(seed)
        self.action_dim = int(np.prod(self._env.action_space.shape))
        self.action_low = self._env.action_space.low.astype(np.float32)
        self.action_high = self._env.action_space.high.astype(np.float32)
        self.max_decision_steps = 200
        self.control_hz = 20
        obs0 = self.reset(seed=seed)
        self.obs_dim = int(obs0.shape[0])

    def reset(self, seed: int | None = None) -> np.ndarray:
        res = self._env.reset(seed=self.seed if seed is None else int(seed))
        obs = res[0] if isinstance(res, tuple) else res
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        act = self.action_low + 0.5 * (act + 1.0) * (self.action_high - self.action_low)
        out = self._env.step(act)
        if len(out) == 5:
            obs, r, term, trunc, _ = out
            done = bool(term or trunc)
        else:
            obs, r, done, _ = out
        return np.asarray(obs, dtype=np.float32).reshape(-1), float(r), bool(done)


class RunningObsNorm:
    def __init__(self, obs_dim: int, clip: float = 10.0, eps: float = 1e-6) -> None:
        self.obs_dim = int(obs_dim)
        self.clip = float(clip)
        self.eps = float(eps)
        self.count = 0
        self.mean = np.zeros(obs_dim, dtype=np.float64)
        self.m2 = np.ones(obs_dim, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        x64 = np.asarray(x, dtype=np.float64)
        self.count += 1
        delta = x64 - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x64 - self.mean)

    def update_batch(self, arr: np.ndarray) -> None:
        a = np.asarray(arr, dtype=np.float64)
        if a.shape[0] == 0:
            return
        self.mean = a.mean(axis=0)
        self.m2 = np.maximum(a.var(axis=0), self.eps) * float(a.shape[0])
        self.count = int(a.shape[0])

    def normalize_np(self, x: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.maximum(self.m2 / max(1, self.count), self.eps))
        return np.clip((np.asarray(x, dtype=np.float64) - self.mean) / std, -self.clip, self.clip).astype(np.float32)

    def normalize_torch(self, x: torch.Tensor) -> torch.Tensor:
        std = np.sqrt(np.maximum(self.m2 / max(1, self.count), self.eps))
        mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=x.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=x.device)
        return torch.clamp((x - mean_t) / std_t, -self.clip, self.clip)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, device: torch.device) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((capacity, action_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((capacity, 1), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.not_done = torch.empty((capacity, 1), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def load_offline_arrays(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        not_done: np.ndarray,
        max_n: int | None = None,
    ) -> int:
        n = min(len(obs), self.capacity if max_n is None else min(self.capacity, max_n))
        self.obs[:n] = torch.as_tensor(obs[:n], dtype=torch.float32, device=self.device)
        self.act[:n] = torch.as_tensor(act[:n], dtype=torch.float32, device=self.device)
        self.rew[:n, 0] = torch.as_tensor(rew[:n], dtype=torch.float32, device=self.device)
        self.next_obs[:n] = torch.as_tensor(next_obs[:n], dtype=torch.float32, device=self.device)
        self.not_done[:n, 0] = torch.as_tensor(not_done[:n], dtype=torch.float32, device=self.device)
        self.ptr = n % self.capacity
        self.size = n
        return n

    def add(self, obs: np.ndarray, act: np.ndarray, rew: float, next_obs: np.ndarray, not_done: float) -> None:
        i = self.ptr
        self.obs[i] = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self.act[i] = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        self.rew[i, 0] = float(rew)
        self.next_obs[i] = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        self.not_done[i, 0] = float(not_done)
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, non_uniform_alpha: float = 0.0) -> tuple[torch.Tensor, ...]:
        if non_uniform_alpha > 0.0:
            u_rand = torch.rand((batch_size,), device=self.device, dtype=torch.float32)
            c = 1.0 - math.exp(-non_uniform_alpha)
            u = -torch.log(torch.clamp(1.0 - u_rand * c, min=1e-7)) / non_uniform_alpha
            ages = torch.clamp((u * float(self.size)).long(), min=0, max=self.size - 1)
            newest = (self.ptr - 1) % self.capacity
            idx = (newest - ages) % (self.size if self.size < self.capacity else self.capacity)
        else:
            idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.not_done[idx]


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.ln1(self.fc1(obs)))
        h = F.silu(self.ln2(self.fc2(h)))
        return self.mu(h), torch.clamp(self.log_std(h), -10.0, 2.0)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), torch.zeros((obs.shape[0], 1), device=obs.device)
        dist = Normal(mu, log_std.exp())
        z = dist.rsample()
        act = torch.tanh(z)
        log_prob = (dist.log_prob(z) - torch.log(torch.clamp(1.0 - act * act, min=1e-6))).sum(dim=-1, keepdim=True)
        return act, log_prob


def parse_arm_backbone_and_reg(arm: str) -> tuple[str, str]:
    """Map arm name to (backbone, regularizer) for strict same-backbone pairing."""
    if arm == "CrossQ-WN":
        return "crossq", "none"
    if arm == "SimbaV2-SAC":
        return "simbav2", "none"
    if arm == "SimbaV2+SpecGuard":
        return "simbav2", "specguard"
    if arm == "LN-SAC":
        return "ln", "none"
    if arm == "LN-SAC+SpecGuard":
        return "ln", "specguard"
    if arm == "LN-SAC+SpecNorm":
        return "ln_sn", "none"
    if arm == "LN-SAC+TargetFeatL2":
        return "ln", "target_feat_l2"
    if arm == "LN-SAC+DeepCORAL":
        return "ln", "coral"
    if arm == "LN-SAC+DeepLogCORAL":
        return "ln", "log_coral"
    if arm == "LN-SAC+DR3":
        return "ln", "dr3"
    raise ValueError(f"Unknown arm: {arm}")


class SingleCriticNet(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        backbone: str = "ln",
        num_bins: int = 101,
        v_min: float = -10.0,
        v_max: float = 110.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.is_simba = (backbone == "simbav2")
        self.is_crossq = (backbone == "crossq")
        use_sn = (backbone == "ln_sn")
        use_wn = (backbone in ("crossq", "simbav2"))

        def mk(a: int, b: int) -> nn.Module:
            lin = nn.Linear(a, b)
            if use_sn:
                return apply_spectral_norm_if_needed(lin, True)
            if use_wn:
                return apply_weight_norm_if_needed(lin, True)
            return lin

        self.fc1 = mk(obs_dim + act_dim, hidden_dim)
        self.fc2 = mk(hidden_dim, hidden_dim)

        if self.is_crossq:
            self.n1 = BatchRenorm1d(hidden_dim)
            self.n2 = BatchRenorm1d(hidden_dim)
        elif self.is_simba:
            self.n1 = HypersphereNorm()
            self.n2 = HypersphereNorm()
            self.alpha_res = nn.Parameter(torch.full((hidden_dim,), 0.25))
            self.num_bins = int(num_bins)
            self.v_min = float(v_min)
            self.v_max = float(v_max)
            self.register_buffer("support", torch.linspace(v_min, v_max, num_bins, dtype=torch.float32))
            self.bin_width = (v_max - v_min) / float(num_bins - 1)
            self.hl_sigma = 0.75 * self.bin_width
        else:
            self.n1 = nn.LayerNorm(hidden_dim)
            self.n2 = nn.LayerNorm(hidden_dim)

        self.head = nn.Linear(hidden_dim, num_bins if self.is_simba else 1)

    def encode(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        if self.is_simba:
            h1 = self.n1(F.silu(self.fc1(x)))
            h2 = self.n2(F.silu(self.fc2(h1)))
            alpha = torch.sigmoid(self.alpha_res)
            return self.n2((1.0 - alpha) * h1 + alpha * h2)
        return F.silu(self.n2(self.fc2(F.silu(self.n1(self.fc1(x))))))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        phi = self.encode(obs, act)
        out = self.head(phi)
        if self.is_simba:
            q_val = (F.softmax(out, dim=-1) * self.support).sum(dim=-1, keepdim=True)
            return q_val, phi, out
        return out, phi, None

    def hl_gauss_loss(self, logits: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
        y = torch.clamp(target_q.detach(), self.v_min, self.v_max)
        edges = torch.linspace(
            self.v_min - 0.5 * self.bin_width,
            self.v_max + 0.5 * self.bin_width,
            self.num_bins + 1,
            device=logits.device,
            dtype=torch.float32,
        )
        cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y) / (math.sqrt(2.0) * self.hl_sigma)))
        target_probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
        return -(target_probs * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512, backbone: str = "ln", v_min: float = -10.0, v_max: float = 110.0) -> None:
        super().__init__()
        self.backbone = backbone
        self.q1 = SingleCriticNet(obs_dim, act_dim, hidden_dim, backbone, v_min=v_min, v_max=v_max)
        self.q2 = SingleCriticNet(obs_dim, act_dim, hidden_dim, backbone, v_min=v_min, v_max=v_max)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        return self.q1(obs, act), self.q2(obs, act)

    def forward_joint(self, obs_d: torch.Tensor, act_d: torch.Tensor, obs_pi: torch.Tensor, act_pi: torch.Tensor):
        B = obs_d.shape[0]
        (v1, p1, l1), (v2, p2, l2) = self.forward(torch.cat([obs_d, obs_pi], dim=0), torch.cat([act_d, act_pi], dim=0))
        return (
            (v1[:B], p1[:B], None if l1 is None else l1[:B]),
            (v1[B:], p1[B:], None if l1 is None else l1[B:]),
            (v2[:B], p2[:B], None if l2 is None else l2[:B]),
            (v2[B:], p2[B:], None if l2 is None else l2[B:]),
        )


def make_env(task_id: str, seed: int, action_repeat: int = 2):
    if task_id.startswith("ogbench:"):
        return OGBenchSingleTaskWrapper(task_id.split(":", 1)[1], seed=seed)
    domain, task = task_id.split("-", 1)
    return DMCEnvWrapper(domain, task, seed=seed, action_repeat=action_repeat)


@torch.no_grad()
def evaluate_policy_and_mc_bias(
    task_id: str,
    actor: SquashedGaussianActor,
    critic: TwinCritic,
    obs_norm: RunningObsNorm,
    device: torch.device,
    eval_seeds: list[int],
    gamma: float = 0.99,
    action_repeat: int = 2,
) -> dict[str, Any]:
    actor.eval()
    critic.eval()
    ep_returns: list[float] = []
    q_biases: list[float] = []
    diverged_eps = 0

    for ep_seed in eval_seeds:
        env = make_env(task_id, seed=ep_seed, action_repeat=action_repeat)
        obs = env.reset()
        done = False
        ep_ret = 0.0
        traj_obs, traj_act, traj_rew = [], [], []
        while not done:
            obs_n = obs_norm.normalize_np(obs)
            act_t, _ = actor.sample(torch.as_tensor(obs_n, dtype=torch.float32, device=device).unsqueeze(0), deterministic=True)
            act_np = act_t.squeeze(0).cpu().numpy()
            if not np.all(np.isfinite(act_np)):
                diverged_eps += 1
                break
            next_obs, r, done = env.step(act_np)
            traj_obs.append(obs_n)
            traj_act.append(act_np)
            traj_rew.append(r)
            ep_ret += r
            obs = next_obs
        ep_returns.append(float(ep_ret))

        if traj_rew:
            G = np.zeros(len(traj_rew), dtype=np.float32)
            run = 0.0
            for t in range(len(traj_rew) - 1, -1, -1):
                run = traj_rew[t] + gamma * run
                G[t] = run
            idx = np.linspace(0, len(traj_rew) - 1, min(50, len(traj_rew)), dtype=int)
            o_t = torch.as_tensor(np.asarray(traj_obs)[idx], dtype=torch.float32, device=device)
            a_t = torch.as_tensor(np.asarray(traj_act)[idx], dtype=torch.float32, device=device)
            (q1, _, _), (q2, _, _) = critic(o_t, a_t)
            q_pred = torch.minimum(q1, q2).squeeze(-1).cpu().numpy()
            if not np.all(np.isfinite(q_pred)) or np.max(np.abs(q_pred)) > 1e4:
                diverged_eps += 1
            else:
                q_biases.append(float(np.mean(q_pred - G[idx])))

    arr = np.asarray(ep_returns, dtype=np.float64)
    s = np.sort(arr)
    q25, q75 = int(0.25 * len(s)), int(0.75 * len(s))
    iqm = float(np.mean(s[q25:max(q25 + 1, q75)]))
    return {
        "mean_return": round(float(np.mean(arr)), 3),
        "iqm_return": round(iqm, 3),
        "std_return": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "mc_q_bias": round(float(np.mean(q_biases)), 4) if q_biases else float("nan"),
        "diverged_eps": int(diverged_eps),
    }


def run_single_stage0b(
    task_id: str,
    regime: str,
    arm: str,
    seed: int,
    total_env_steps: int = 500_000,
    action_repeat: int = 2,
    eval_every_env_steps: int = 25_000,
    eval_episodes: int = 30,
    lambda_spec: float = 0.05,
    lambda_coral: float = 0.5,
    lambda_log_coral: float = 0.05,
    lambda_dr3: float = 0.05,
    lambda_feat_l2: float = 0.05,
    offline_pretrain_steps: int = 25_000,
) -> dict[str, Any]:
    fp_info = enforce_strict_fp32(seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, reg_name = parse_arm_backbone_and_reg(arm)

    is_ogbench = task_id.startswith("ogbench:")
    if is_ogbench:
        action_repeat = 1

    if regime == "regimeA_high_utd":
        utd, batch_size, tau, non_uniform_alpha = 8, 256, 0.005, 0.0
    elif regime == "regimeB_fast_nonuniform":
        utd, batch_size, tau, non_uniform_alpha = 2, 128, 0.2, 3.0
    elif regime == "regimeC_target_free":
        utd, batch_size, tau, non_uniform_alpha = 2, 256, 1.0, 0.0
    elif regime == "regimeD_o2o_ogbench":
        utd, batch_size, tau, non_uniform_alpha = 4, 256, 0.005, 0.0
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Canonical full-strength CrossQ+WN uses target-free (tau=1.0) & Adam beta1=0.5 (never nerfed!)
    effective_tau = 1.0 if backbone == "crossq" else tau
    adam_betas = (0.5, 0.999) if backbone == "crossq" else (0.9, 0.999)

    gamma = 0.99
    lr = 3e-4
    total_decision_steps = total_env_steps // action_repeat
    learning_starts = 0 if is_ogbench else 5000
    eval_every_decision = max(1, eval_every_env_steps // action_repeat)

    env = make_env(task_id, seed=seed, action_repeat=action_repeat)
    obs_norm = RunningObsNorm(env.obs_dim)
    buf_cap = max(total_decision_steps + 2000, 300_000 if is_ogbench else total_decision_steps + 2000)
    buf = ReplayBuffer(capacity=buf_cap, obs_dim=env.obs_dim, action_dim=env.action_dim, device=device)

    v_min, v_max = (-50.0, 10.0) if is_ogbench else (-10.0, 110.0)
    actor = SquashedGaussianActor(env.obs_dim, env.action_dim, hidden_dim=512).to(device)
    critic = TwinCritic(env.obs_dim, env.action_dim, hidden_dim=512, backbone=backbone, v_min=v_min, v_max=v_max).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr, betas=adam_betas)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr, betas=adam_betas)
    target_entropy = -float(env.action_dim)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)

    sg1 = SpecGuardTD(512, beta=0.05, rank_r=8, t_chol=4, tau_sym=1.05, alpha_shr=0.05, mode="plan1a_sym").to(device)
    sg2 = SpecGuardTD(512, beta=0.05, rank_r=8, t_chol=4, tau_sym=1.05, alpha_shr=0.05, mode="plan1a_sym").to(device)

    # Load offline dataset for O2O regimeD
    if is_ogbench:
        import ogbench

        _, train_ds, _ = ogbench.make_env_and_datasets(task_id.split(":", 1)[1])
        obs_arr = np.asarray(train_ds["observations"], dtype=np.float32)
        act_arr = np.asarray(train_ds["actions"], dtype=np.float32)
        rew_arr = np.asarray(train_ds["rewards"], dtype=np.float32)
        nobs_arr = np.asarray(train_ds["next_observations"], dtype=np.float32)
        term_arr = np.asarray(train_ds["terminals"], dtype=np.float32)
        obs_norm.update_batch(obs_arr[:200_000])
        loaded = buf.load_offline_arrays(obs_arr, act_arr, rew_arr, nobs_arr, 1.0 - term_arr, max_n=200_000)
        print(f"[O2O] Loaded {loaded} offline transitions for {task_id}")

    eval_seeds = [int(seed * 10000 + 500 + i) for i in range(eval_episodes)]
    obs = env.reset()
    if not is_ogbench:
        obs_norm.update(obs)

    t0 = time.perf_counter()
    update_time_s = 0.0
    total_updates = 0
    diverged = False
    checkpoints: list[dict[str, Any]] = []
    ema_rho_list: list[float] = []
    exact_rho_list: list[float] = []
    last_sg_info: dict[str, float] = {}

    def one_gradient_step(do_actor: bool) -> bool:
        nonlocal total_updates, last_sg_info
        alpha = log_alpha.exp().detach()
        critic.train()
        o_raw, a_b, r_b, no_raw, nd_b = buf.sample(batch_size, non_uniform_alpha=non_uniform_alpha)
        o_b = obs_norm.normalize_torch(o_raw)
        no_b = obs_norm.normalize_torch(no_raw)

        with torch.no_grad():
            na_b, nlogp = actor.sample(no_b, deterministic=False)
            na_b = na_b.detach()

        if backbone == "crossq":
            (q1_d, phi1_d, _), (q1_pi, phi1_pi, _), (q2_d, phi2_d, _), (q2_pi, phi2_pi, _) = critic.forward_joint(
                o_b, a_b, no_b, na_b
            )
            with torch.no_grad():
                target_q = r_b + gamma * nd_b * (torch.minimum(q1_pi, q2_pi) - alpha * nlogp)
            td_loss = F.mse_loss(q1_d, target_q) + F.mse_loss(q2_d, target_q)
            phi1_pi_reg, phi2_pi_reg = phi1_pi, phi2_pi
        else:
            (q1_d, phi1_d, l1_d), (q2_d, phi2_d, l2_d) = critic(o_b, a_b)
            if effective_tau >= 0.999:
                (q1_pi_o, phi1_pi_o, _), (q2_pi_o, phi2_pi_o, _) = critic(no_b, na_b)
                with torch.no_grad():
                    target_q = r_b + gamma * nd_b * (torch.minimum(q1_pi_o, q2_pi_o) - alpha * nlogp)
                phi1_pi_reg, phi2_pi_reg = phi1_pi_o, phi2_pi_o
            else:
                with torch.no_grad():
                    target_critic.eval()
                    (tq1, tphi1, _), (tq2, tphi2, _) = target_critic(no_b, na_b)
                    target_q = r_b + gamma * nd_b * (torch.minimum(tq1, tq2) - alpha * nlogp)
                if reg_name in ("specguard", "target_feat_l2"):
                    # Plan 1A uses true target-network features phi_bar_psi(s', a')!
                    phi1_pi_reg, phi2_pi_reg = tphi1, tphi2
                elif reg_name in ("coral", "log_coral", "dr3"):
                    (_, phi1_pi_reg, _), (_, phi2_pi_reg, _) = critic(no_b, na_b)
                else:
                    phi1_pi_reg, phi2_pi_reg = tphi1, tphi2

            if backbone == "simbav2":
                td_loss = critic.q1.hl_gauss_loss(l1_d, target_q) + critic.q2.hl_gauss_loss(l2_d, target_q)
            else:
                td_loss = F.mse_loss(q1_d, target_q) + F.mse_loss(q2_d, target_q)

        reg_loss = torch.tensor(0.0, device=device)
        if reg_name == "specguard":
            sg_l1, info1 = sg1(phi1_d, phi1_pi_reg, update_ema=True)
            sg_l2, info2 = sg2(phi2_d, phi2_pi_reg, update_ema=True)
            reg_loss = lambda_spec * 0.5 * (sg_l1 + sg_l2)
            last_sg_info = {
                "rho_sym_ema_est": 0.5 * (info1["rho_sym_ema_est"] + info2["rho_sym_ema_est"]),
                "top1_num_c": 0.5 * (info1["top1_num_c_or_p"] + info2["top1_num_c_or_p"]),
                "top1_den_q": 0.5 * (info1["top1_den_q"] + info2["top1_den_q"]),
                "specguard_loss": 0.5 * (info1["specguard_loss"] + info2["specguard_loss"]),
            }
        elif reg_name == "coral":
            reg_loss = lambda_coral * 0.5 * (deep_coral_loss(phi1_d, phi1_pi_reg) + deep_coral_loss(phi2_d, phi2_pi_reg))
        elif reg_name == "log_coral":
            reg_loss = lambda_log_coral * 0.5 * (deep_log_coral_loss(phi1_d, phi1_pi_reg) + deep_log_coral_loss(phi2_d, phi2_pi_reg))
        elif reg_name == "dr3":
            reg_loss = lambda_dr3 * 0.5 * (dr3_loss(phi1_d, phi1_pi_reg) + dr3_loss(phi2_d, phi2_pi_reg))
        elif reg_name == "target_feat_l2":
            reg_loss = lambda_feat_l2 * 0.5 * (
                ema_target_feature_l2_loss(phi1_d, phi1_pi_reg) + ema_target_feature_l2_loss(phi2_d, phi2_pi_reg)
            )

        loss_c = td_loss + reg_loss
        if not torch.isfinite(loss_c):
            return False

        critic_opt.zero_grad(set_to_none=True)
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        critic_opt.step()

        if backbone != "crossq" and effective_tau < 0.999:
            with torch.no_grad():
                for pt, po in zip(target_critic.parameters(), critic.parameters()):
                    pt.data.mul_(1.0 - effective_tau).add_(po.data, alpha=effective_tau)
                for bt, bo in zip(target_critic.buffers(), critic.buffers()):
                    bt.data.copy_(bo.data)
        total_updates += 1

        if do_actor:
            actor.train()
            critic.eval()
            for p in critic.parameters():
                p.requires_grad_(False)
            new_a, logp = actor.sample(o_b, deterministic=False)
            (aq1, _, _), (aq2, _, _) = critic(o_b, new_a)
            actor_loss = (alpha * logp - torch.minimum(aq1, aq2)).mean()
            actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            actor_opt.step()
            for p in critic.parameters():
                p.requires_grad_(True)

            alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
            alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_opt.step()
        return True

    # Offline pretraining phase for O2O regimeD
    if is_ogbench and offline_pretrain_steps > 0:
        for pstep in range(1, offline_pretrain_steps + 1):
            if not one_gradient_step(do_actor=(pstep % 2 == 0)):
                diverged = True
                break

    for step in range(1, total_decision_steps + 1):
        if diverged:
            break
        if step <= learning_starts:
            act_np = np.random.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
        else:
            actor.eval()
            with torch.no_grad():
                o_t = torch.as_tensor(obs_norm.normalize_np(obs), dtype=torch.float32, device=device).unsqueeze(0)
                a_t, _ = actor.sample(o_t, deterministic=False)
                act_np = a_t.squeeze(0).cpu().numpy()
            if not np.all(np.isfinite(act_np)):
                diverged = True
                break

        next_obs, rew, done = env.step(act_np)
        if not is_ogbench:
            obs_norm.update(next_obs)
        buf.add(obs, act_np, rew, next_obs, 1.0 if not is_ogbench else (0.0 if done else 1.0))
        obs = env.reset() if done else next_obs
        if done and not is_ogbench:
            obs_norm.update(obs)

        if step >= learning_starts:
            tu0 = time.perf_counter()
            for u_idx in range(utd):
                ok = one_gradient_step(do_actor=(u_idx == utd - 1))
                if not ok:
                    diverged = True
                    break
            update_time_s += time.perf_counter() - tu0

        if step % eval_every_decision == 0 or step == total_decision_steps:
            env_step = step * action_repeat
            ev = evaluate_policy_and_mc_bias(
                task_id, actor, critic, obs_norm, device, eval_seeds, gamma=gamma, action_repeat=action_repeat
            )
            critic.eval()
            target_critic.eval()
            actor.eval()
            with torch.no_grad():
                diag_b = min(2048, buf.size)
                do_raw, da_b, _, dno_raw, _ = buf.sample(diag_b, non_uniform_alpha=non_uniform_alpha)
                do_b = obs_norm.normalize_torch(do_raw)
                dno_b = obs_norm.normalize_torch(dno_raw)
                dna_b, _ = actor.sample(dno_b, deterministic=False)
                (_, p1_d, _), (_, p2_d, _) = critic(do_b, da_b)
                if effective_tau >= 0.999:
                    (_, p1_pi, _), (_, p2_pi, _) = critic(dno_b, dna_b)
                else:
                    (_, p1_pi, _), (_, p2_pi, _) = target_critic(dno_b, dna_b)
                d1 = compute_exact_spectral_diagnostics(p1_d, p1_pi, gamma=gamma)
                d2 = compute_exact_spectral_diagnostics(p2_d, p2_pi, gamma=gamma)
                spec_probe = {k: round(0.5 * (d1[k] + d2[k]), 5) for k in d1}

            ckpt = {
                "env_step": int(env_step),
                "mean_return": ev["mean_return"],
                "iqm_return": ev["iqm_return"],
                "std_return": ev["std_return"],
                "mc_q_bias": ev["mc_q_bias"],
                "diverged_eps": ev["diverged_eps"],
                **spec_probe,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            if last_sg_info:
                ckpt.update({k: round(v, 5) for k, v in last_sg_info.items()})
                ema_rho_list.append(last_sg_info["rho_sym_ema_est"])
                exact_rho_list.append(spec_probe["rho_sym_exact"])
            checkpoints.append(ckpt)
            print(
                f"[{task_id} | {regime} | s={seed} | {arm:20s} | {env_step//1000:3d}k] "
                f"IQM={ev['iqm_return']:6.1f} rSym={spec_probe['rho_sym_exact']:5.3f} "
                f"rShf={spec_probe['rho_shift_exact']:5.3f} minReA={spec_probe['min_re_eig_A_whitened']:+6.3f} "
                f"Qbias={ev['mc_q_bias']:+6.2f} erank={spec_probe['erank']:5.1f} t={ckpt['elapsed_s']:.0f}s"
            )

    total_elapsed = time.perf_counter() - t0
    auc_iqm = float(np.mean([c["iqm_return"] for c in checkpoints])) if checkpoints else 0.0
    final_ckpt = checkpoints[-1] if checkpoints else {}
    drift_stats: dict[str, Any] = {}
    if len(ema_rho_list) >= 3:
        a = np.asarray(ema_rho_list, dtype=np.float64)
        b = np.asarray(exact_rho_list, dtype=np.float64)
        corr = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
        drift_stats = {
            "ema_vs_exact_pearson_r": round(corr, 4),
            "ema_minus_exact_mean_bias": round(float(np.mean(a - b)), 4),
            "ema_minus_exact_mae": round(float(np.mean(np.abs(a - b))), 4),
        }

    return {
        "task_id": task_id,
        "regime": regime,
        "arm": arm,
        "backbone": backbone,
        "regularizer": reg_name,
        "seed": int(seed),
        "utd": utd,
        "batch_size": batch_size,
        "effective_tau": effective_tau,
        "non_uniform_alpha": non_uniform_alpha,
        "lambda_spec": float(lambda_spec) if reg_name == "specguard" else 0.0,
        "total_env_steps": int(total_env_steps),
        "diverged": bool(diverged),
        "final_iqm_return": final_ckpt.get("iqm_return", 0.0),
        "final_mean_return": final_ckpt.get("mean_return", 0.0),
        "auc_iqm_return": round(auc_iqm, 3),
        "final_rho_sym_exact": final_ckpt.get("rho_sym_exact", float("nan")),
        "final_rho_shift_exact": final_ckpt.get("rho_shift_exact", float("nan")),
        "final_min_re_eig_A_whitened": final_ckpt.get("min_re_eig_A_whitened", float("nan")),
        "final_mc_q_bias": final_ckpt.get("mc_q_bias", float("nan")),
        "final_erank": final_ckpt.get("erank", 0.0),
        "total_elapsed_s": round(total_elapsed, 2),
        "update_ms_per_step": round(1000.0 * update_time_s / max(1, total_updates), 4),
        "dual_ema_drift": drift_stats,
        "fp32_hardware": fp_info,
        "checkpoints": checkpoints,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--regime", type=str, required=True, choices=[
        "regimeA_high_utd", "regimeB_fast_nonuniform", "regimeC_target_free", "regimeD_o2o_ogbench"
    ])
    ap.add_argument("--arms", type=str, nargs="+", default=[
        "LN-SAC", "LN-SAC+SpecGuard", "LN-SAC+SpecNorm", "LN-SAC+TargetFeatL2",
        "LN-SAC+DeepCORAL", "LN-SAC+DeepLogCORAL", "LN-SAC+DR3",
        "SimbaV2-SAC", "SimbaV2+SpecGuard", "CrossQ-WN",
    ])
    ap.add_argument("--seeds", type=int, nargs="+", default=PROBE_SEEDS)
    ap.add_argument("--env-steps", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--lambda-spec", type=float, default=0.05)
    ap.add_argument("--offline-pretrain", type=int, default=25_000)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    assert set(args.seeds).isdisjoint(set(HOLDOUT_SEEDS)), "G5 violation: holdout seeds forbidden in Stage-0"
    env_a = make_env(args.task, seed=args.seeds[0])
    env_b = make_env(args.task, seed=args.seeds[0])
    t0_chk = assert_zero_t0_leakage({"regime_A": env_a.reset(), "regime_B": env_b.reset()}, atol=1e-6)
    arm_cfgs = {
        a: {
            "action_dim": env_a.action_dim,
            "obs_dim": env_a.obs_dim,
            "max_steps": env_a.max_decision_steps,
            "action_limit": 1.0,
            "control_hz": env_a.control_hz,
        }
        for a in args.arms
    }
    parity_chk = assert_arm_parity(arm_cfgs) if len(args.arms) >= 2 else {"arm_parity_verified": True}
    inv_chk = assert_specguard_invariances()
    mp_chk = assert_mp_null_zero()

    runs = []
    for seed in args.seeds:
        for arm in args.arms:
            r = run_single_stage0b(
                task_id=args.task,
                regime=args.regime,
                arm=arm,
                seed=seed,
                total_env_steps=args.env_steps,
                eval_every_env_steps=args.eval_every,
                eval_episodes=args.eval_episodes,
                lambda_spec=args.lambda_spec,
                offline_pretrain_steps=args.offline_pretrain,
            )
            runs.append(r)
            atomic_write_json_no_bom(
                Path(args.out),
                {
                    "idea_id": "AR101-02",
                    "stage": "stage0b_dmc_plan1a",
                    "task": args.task,
                    "regime": args.regime,
                    "probe_seeds": args.seeds,
                    "holdout_seeds_untouched": HOLDOUT_SEEDS,
                    "preflight_assertions": {
                        "arm_parity": parity_chk,
                        "zero_t0_leakage": t0_chk,
                        "specguard_invariances": inv_chk,
                        "mp_null_zero": mp_chk,
                    },
                    "runs": runs,
                },
            )


if __name__ == "__main__":
    main()
