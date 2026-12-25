#!/usr/bin/env python3
"""
Core continuous off-policy SAC-LN (UTD=4) + Lightweight Supervised World-Model Verifier
for AR104-02 (CertVeto-RL: Certified Counterfactual Dominance & Anti-Censorship).

Incorporates all strategy-audit P0 patches:
  1. FIFO window W in [25k, 50k] + low-frequency async live re-certification
     (every 200 env steps, H=1 vectorized batch refresh) -> 100x+ cheaper than per-UTD H=5 recert.
  2. N-independent V_floor(s_t) = Q_min^real(s_t, mu_pi(s_t)) in shift-invariant sign-safe bridge.
  3. Per-dim replay z-score normalized sigma_state^2 + uncertainty-discounted intermediate rewards.
  4. Zero-margin upper-bound dominance constraint (m_{t,j} = 0) default to prevent near-convergence gradient spikes.
  5. Explicit MetaWorld native v2 dense reward lock.
  6. Full toxic Veto-1 baselines: VETO+Decaying-BC, VETO+Unconditional Rejected Q-Hinge, VETO+Blind CQL-Random.
  7. Phased microscope telemetry: bar_sigma_pi(t), std_i(J_hat_i), Q-overestimation, and Veto-ON/OFF across 0-20k vs 50k-200k.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent, _THIS_DIR.parent.parent / "common"):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Environment Wrappers (DMControl & MetaWorld Native v2 Dense)
# ---------------------------------------------------------------------------
def _obs_fingerprint(obs: np.ndarray) -> str:
    arr = np.asarray(obs, dtype=np.float32).ravel()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


class DMControlWrapper:
    """DMControl continuous control wrapper with deterministic CRN seeding."""

    def __init__(self, domain: str, task: str, action_repeat: int = 2, max_steps: int = 500):
        from dm_control import suite

        self._suite = suite
        self.suite_name = "dmcontrol"
        self.task_id = f"{domain}-{task}"
        self.domain = domain
        self.task = task
        self.action_repeat = int(action_repeat)
        self.max_steps = int(max_steps)
        self.reward_mode = f"dmcontrol_native_sum_repeat{self.action_repeat}_max1000"
        self._env = suite.load(domain, task, task_kwargs={"random": 0})
        obs_spec = self._env.observation_spec()
        self._obs_keys = sorted(obs_spec.keys())
        self.obs_dim = int(sum(int(np.prod(obs_spec[k].shape)) for k in self._obs_keys))
        act_spec = self._env.action_spec()
        self.action_dim = int(np.prod(act_spec.shape))
        self.action_low = np.asarray(act_spec.minimum, dtype=np.float32).ravel()
        self.action_high = np.asarray(act_spec.maximum, dtype=np.float32).ravel()
        self.action_limit = float(np.max(np.abs(self.action_high)))
        dt = float(self._env.control_timestep()) * self.action_repeat
        self.control_hz = round(1.0 / max(dt, 1e-6), 4)
        self._step_count = 0

    def _flatten_obs(self, obs_dict: Any) -> np.ndarray:
        parts = [np.asarray(obs_dict[k], dtype=np.float32).ravel() for k in self._obs_keys]
        return np.concatenate(parts, axis=0).astype(np.float32)

    def reset(self, seed: int) -> np.ndarray:
        self._env = self._suite.load(self.domain, self.task, task_kwargs={"random": int(seed)})
        ts = self._env.reset()
        self._step_count = 0
        return self._flatten_obs(ts.observation)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        scaled = self.action_low + 0.5 * (act + 1.0) * (self.action_high - self.action_low)
        total_r = 0.0
        done = False
        ts = None
        for _ in range(self.action_repeat):
            ts = self._env.step(scaled)
            total_r += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        self._step_count += 1
        truncated = self._step_count >= self.max_steps
        obs = self._flatten_obs(ts.observation)
        return obs, float(total_r), False, {
            "truncated": bool(truncated or done),
            "episode_done": bool(truncated or done),
            "success": 0.0,
        }

    def parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }


class MetaWorldWrapper:
    """MetaWorld goal-observable wrapper explicitly locked to native v2 dense reward."""

    def __init__(self, task_name: str, action_repeat: int = 2, max_steps: int = 250):
        import metaworld

        self.suite_name = "metaworld"
        self.task_id = task_name
        self.action_repeat = int(action_repeat)
        self.max_steps = int(max_steps)
        # Explicit protocol lock per audit P0 #2: native v2 dense reward (no sparse 0%-floor trap)
        self.reward_mode = f"metaworld_native_v2_dense_sum_repeat{self.action_repeat}"
        self._task_name_resolved = task_name
        self._mt1 = metaworld.MT1

        try:
            mt1 = metaworld.MT1(task_name, seed=0)
        except Exception:
            alt_name = task_name.replace("-v2", "-v3")
            mt1 = metaworld.MT1(alt_name, seed=0)
            self._task_name_resolved = alt_name
            self.reward_mode = f"metaworld_native_v2_dense_api_v3_sum_repeat{self.action_repeat}"

        env_cls = mt1.train_classes[self._task_name_resolved]
        self._env = env_cls()
        self._env.set_task(mt1.train_tasks[0])
        # Fast unique-seed reset without rebuilding MT1 on every episode (46x faster, zero modulo reuse)
        if hasattr(self._env, "_freeze_rand_vec"):
            self._env._freeze_rand_vec = False

        res = self._env.reset()
        obs0 = res[0] if isinstance(res, tuple) else res
        self.obs_dim = int(np.asarray(obs0, dtype=np.float32).ravel().shape[0])
        self.action_dim = int(np.prod(self._env.action_space.shape))
        self.action_low = np.asarray(self._env.action_space.low, dtype=np.float32).ravel()
        self.action_high = np.asarray(self._env.action_space.high, dtype=np.float32).ravel()
        self.action_limit = float(np.max(np.abs(self.action_high)))
        dt = float(getattr(self._env, "dt", 0.0125)) * self.action_repeat
        self.control_hz = round(1.0 / max(dt, 1e-6), 4)
        self._step_count = 0

    def reset(self, seed: int) -> np.ndarray:
        if hasattr(self._env, "_freeze_rand_vec"):
            self._env._freeze_rand_vec = False
        # MetaWorld v2/v3 samples rand_vec from np.random when unfrozen; scope seed locally to avoid side-effects
        rng_state = np.random.get_state()
        np.random.seed(int(seed) % (2**32 - 1))
        try:
            try:
                res = self._env.reset(seed=int(seed))
            except TypeError:
                if hasattr(self._env, "seed"):
                    self._env.seed(int(seed))
                res = self._env.reset()
        finally:
            np.random.set_state(rng_state)
        obs = res[0] if isinstance(res, tuple) else res
        self._step_count = 0
        return np.asarray(obs, dtype=np.float32).ravel()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        scaled = self.action_low + 0.5 * (act + 1.0) * (self.action_high - self.action_low)
        total_r = 0.0
        ep_succ = 0.0
        obs = None
        env_trunc = False
        for _ in range(self.action_repeat):
            out = self._env.step(scaled)
            if len(out) == 5:
                obs, r, _, trunc_flag, info = out
            else:
                obs, r, trunc_flag, info = out
            total_r += float(r)
            if float(info.get("success", 0.0)) > 0.5:
                ep_succ = 1.0
            if bool(trunc_flag):
                env_trunc = True
                break
        self._step_count += 1
        truncated = env_trunc or (self._step_count >= self.max_steps)
        return np.asarray(obs, dtype=np.float32).ravel(), float(total_r), False, {
            "truncated": bool(truncated),
            "episode_done": bool(truncated),
            "success": float(ep_succ),
        }

    def parity_config(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
        }


def make_env(suite: str, task: str, action_repeat: int = 2) -> Any:
    if suite == "dmcontrol":
        domain, tname = task.split("-", 1)
        tname = tname.replace("-", "_")
        return DMControlWrapper(domain, tname, action_repeat=action_repeat, max_steps=1000 // action_repeat)
    elif suite == "metaworld":
        return MetaWorldWrapper(task, action_repeat=action_repeat, max_steps=500 // action_repeat)
    raise ValueError(f"Unknown suite: {suite}")


# ---------------------------------------------------------------------------
# 2. Pure Continuous Single-Step Off-Policy SAC-LN Networks (Strict FP32)
# ---------------------------------------------------------------------------
class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        u = mu + std * eps
        action = torch.tanh(u)
        # Joint log_prob MUST use .sum(dim=-1) (G20)
        normal_lp = -0.5 * (((u - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        squash_corr = torch.log(torch.clamp(1.0 - action.pow(2), min=1e-6))
        log_prob = (normal_lp - squash_corr).sum(dim=-1, keepdim=True)
        mean_action = torch.tanh(mu)
        return action, log_prob, mean_action, std

    def sample_n(self, obs: torch.Tensor, n_candidates: int, include_mean: bool = True) -> tuple[torch.Tensor, float]:
        """obs: [B, obs_dim] -> returns ([B, N, act_dim], mean_std_scalar)."""
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        bar_sigma = float(std.mean().item())
        B, A = mu.shape
        if include_mean and n_candidates > 1:
            eps = torch.randn(B, n_candidates - 1, A, device=obs.device, dtype=obs.dtype)
            u = mu.unsqueeze(1) + std.unsqueeze(1) * eps
            sampled = torch.tanh(u)
            mean_a = torch.tanh(mu).unsqueeze(1)
            return torch.cat([mean_a, sampled], dim=1), bar_sigma
        elif include_mean and n_candidates == 1:
            return torch.tanh(mu).unsqueeze(1), bar_sigma
        else:
            eps = torch.randn(B, n_candidates, A, device=obs.device, dtype=obs.dtype)
            return torch.tanh(mu.unsqueeze(1) + std.unsqueeze(1) * eps), bar_sigma

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Exact squashed-Gaussian joint log_prob with .sum(dim=-1) (G20)."""
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        a_clamped = torch.clamp(action, -1.0 + 1e-5, 1.0 - 1e-5)
        u = 0.5 * torch.log((1.0 + a_clamped) / (1.0 - a_clamped))
        normal_lp = -0.5 * (((u - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        squash_corr = torch.log(torch.clamp(1.0 - a_clamped.pow(2), min=1e-6))
        return (normal_lp - squash_corr).sum(dim=-1, keepdim=True)


class CriticMLP(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q1 = CriticMLP(obs_dim, act_dim, hidden_dim)
        self.q2 = CriticMLP(obs_dim, act_dim, hidden_dim)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(obs, act), self.q2(obs, act)

    def q_min(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, act)
        return torch.minimum(q1, q2)


# ---------------------------------------------------------------------------
# 3. Vectorized Lightweight M=5 Supervised World-Model Ensemble
# ---------------------------------------------------------------------------
class EnsembleLinear(nn.Module):
    def __init__(self, n_members: int, in_features: int, out_features: int):
        super().__init__()
        self.n_members = n_members
        self.weight = nn.Parameter(torch.empty(n_members, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(n_members, 1, out_features))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class WorldModelEnsemble(nn.Module):
    """M-member independent supervised dynamics + reward ensemble (zero Bellman coupling)."""

    def __init__(self, obs_dim: int, act_dim: int, n_members: int = 5, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_members = n_members
        self.fc1 = EnsembleLinear(n_members, obs_dim + act_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.fc2 = EnsembleLinear(n_members, hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.out = EnsembleLinear(n_members, hidden_dim, obs_dim + 1)

        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("delta_std", torch.ones(obs_dim))
        self.register_buffer("rew_scale", torch.ones(1))

    def update_stats(self, obs: torch.Tensor, next_obs: torch.Tensor, rew: torch.Tensor) -> None:
        with torch.no_grad():
            self.obs_mean.copy_(obs.mean(dim=0))
            self.obs_std.copy_(obs.std(dim=0).clamp(min=1e-2))
            delta = next_obs - obs
            self.delta_std.copy_(delta.std(dim=0).clamp(min=1e-2))
            self.rew_scale.copy_(rew.abs().mean().clamp(min=1e-2).view(1))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        obs_norm = (obs - self.obs_mean) / self.obs_std
        x = torch.cat([obs_norm, act], dim=-1)
        h = F.silu(self.ln1(self.fc1(x)))
        h = F.silu(self.ln2(self.fc2(h)))
        y = self.out(h)
        delta_norm = torch.clamp(y[..., : self.obs_dim], -20.0, 20.0)
        next_obs = obs + delta_norm * self.delta_std
        rew_pred = y[..., self.obs_dim] * self.rew_scale
        return next_obs, rew_pred

    def loss_on_batch(
        self, obs: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, next_obs: torch.Tensor
    ) -> torch.Tensor:
        obs_norm = (obs - self.obs_mean) / self.obs_std
        x = torch.cat([obs_norm, act], dim=-1)
        h = F.silu(self.ln1(self.fc1(x)))
        h = F.silu(self.ln2(self.fc2(h)))
        y = self.out(h)
        pred_delta_norm = y[..., : self.obs_dim]
        true_delta_norm = (next_obs - obs) / self.delta_std
        pred_rew_norm = y[..., self.obs_dim]
        true_rew_norm = rew.squeeze(-1) / self.rew_scale
        return F.mse_loss(pred_delta_norm, true_delta_norm) + F.mse_loss(pred_rew_norm, true_rew_norm)


# ---------------------------------------------------------------------------
# 4. Replay Buffer with FIFO Window + Async Live Re-Certification Flags
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 250_000, k_veto: int = 2, device: str = "cuda"):
        self.capacity = int(capacity)
        self.k_veto = int(k_veto)
        self.device = torch.device(device)
        self.ptr = 0
        self.size = 0

        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=self.device)
        self.act = torch.zeros((capacity, act_dim), dtype=torch.float32, device=self.device)
        self.rew = torch.zeros((capacity, 1), dtype=torch.float32, device=self.device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=self.device)
        self.done = torch.zeros((capacity, 1), dtype=torch.float32, device=self.device)
        self.step_added = torch.zeros((capacity,), dtype=torch.long, device=self.device)

        # Free rejected proposals recovered during execution (never used in Bellman targets)
        self.veto_act = torch.zeros((capacity, k_veto, act_dim), dtype=torch.float32, device=self.device)
        self.veto_margin = torch.zeros((capacity, k_veto, 1), dtype=torch.float32, device=self.device)
        self.veto_valid = torch.zeros((capacity, k_veto, 1), dtype=torch.float32, device=self.device)
        self.veto_live_cert = torch.zeros((capacity, k_veto, 1), dtype=torch.float32, device=self.device)

    def add(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: float,
        next_obs: np.ndarray,
        done: float,
        env_step: int,
        veto_acts: np.ndarray | None = None,
        veto_margins: np.ndarray | None = None,
        veto_valids: np.ndarray | None = None,
    ) -> None:
        i = self.ptr
        self.obs[i] = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self.act[i] = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        self.rew[i, 0] = float(rew)
        self.next_obs[i] = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        self.done[i, 0] = float(done)
        self.step_added[i] = int(env_step)
        if veto_acts is not None and veto_margins is not None and veto_valids is not None:
            self.veto_act[i] = torch.as_tensor(veto_acts, dtype=torch.float32, device=self.device)
            self.veto_margin[i, :, 0] = torch.as_tensor(veto_margins, dtype=torch.float32, device=self.device)
            v_t = torch.as_tensor(veto_valids, dtype=torch.float32, device=self.device)
            self.veto_valid[i, :, 0] = v_t
            self.veto_live_cert[i, :, 0] = v_t
        else:
            self.veto_valid[i].zero_()
            self.veto_live_cert[i].zero_()
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "obs": self.obs[idx],
            "act": self.act[idx],
            "rew": self.rew[idx],
            "next_obs": self.next_obs[idx],
            "done": self.done[idx],
            "step_added": self.step_added[idx],
            "veto_act": self.veto_act[idx],
            "veto_margin": self.veto_margin[idx],
            "veto_valid": self.veto_valid[idx],
            "veto_live_cert": self.veto_live_cert[idx],
        }

    def sample_ensemble_batches(self, n_members: int, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (n_members, batch_size), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx]


# ---------------------------------------------------------------------------
# 5. Unified Agent Covering All 10 Arms (SAC-LN UTD=4 + All Veto-1 Baselines + CertVeto-RL)
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    arm: str = "certveto_rl"
    obs_dim: int = 6
    act_dim: int = 1
    hidden_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    lr_wm: float = 3e-4
    batch_size: int = 256
    utd: int = 4  # SAC-LN (UTD=4) per 168b4c92 & audit
    wm_members: int = 5
    wm_horizon: int = 3
    wm_update_freq: int = 2
    wm_warmup_steps: int = 2000
    n_candidates: int = 16
    # CertVeto-RL parameters (all audit P0 patches enabled by default)
    kappa: float = 1.0
    beta_ci: float = 1.0
    delta_cert: float = 0.0
    ood_quantile: float = 0.95
    ood_scale: float = 1.25
    k_veto: int = 2
    lambda_dom: float = 0.25
    margin_mode: str = "zero"  # "zero" (P0 #2 anti-spike) or "scaled"
    fifo_window_steps: int = 30000  # P0 #1: W in [25k, 50k]
    recert_interval: int = 200      # P0 #1: low-freq async H=1 live re-cert every 200 env steps
    recert_batch_cap: int = 2048
    # Veto-1 toxic baseline parameters
    lambda_bc: float = 0.5
    bc_decay_steps: int = 75000
    lambda_cql: float = 0.25
    eps_bypass: float = 0.10
    ucb_beta: float = 1.5
    # Ablation flags
    use_ood_cap: bool = True
    use_dom_hinge: bool = True
    use_rel_gate: bool = True
    device: str = "cuda"


VALID_ARMS = {
    "sac",
    "veto",
    "veto_qmin",
    "veto_bc",
    "veto_decaying_bc",
    "veto_uncond_hinge",
    "veto_cql_random",
    "veto_thompson",
    "veto_ucb",
    "veto_eps_bypass",
    "certveto_rl",
}


class DecoupledVetoAgent:
    def __init__(self, cfg: AgentConfig):
        if cfg.arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm: {cfg.arm}; valid={sorted(VALID_ARMS)}")
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.actor = SquashedGaussianActor(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim).to(self.device)
        self.critic = TwinCritic(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim).to(self.device)
        self.critic_target = TwinCritic(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.critic_params = list(self.critic.parameters())
        self.critic_target_params = list(self.critic_target.parameters())
        self.target_entropy = -float(cfg.act_dim)
        self.log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=self.device, requires_grad=True)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        self.has_wm = cfg.arm != "sac"
        if self.has_wm:
            self.wm = WorldModelEnsemble(
                cfg.obs_dim, cfg.act_dim, n_members=cfg.wm_members, hidden_dim=cfg.hidden_dim
            ).to(self.device)
            self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr_wm)
        else:
            self.wm = None
            self.opt_wm = None

        self.tau_ood = 1e6
        self.tau_ood_q95_raw = 1e6
        self.total_env_steps = 0
        self.last_recert_keep_rate = 1.0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def _rollout_candidates(
        self, obs_t: torch.Tensor, cand_acts: torch.Tensor, horizon_override: int | None = None
    ) -> dict[str, torch.Tensor]:
        """
        Strict Markov 1-step branch + (H-1)-step deterministic mu_pi continuation.
        Implements audit P0 #2:
          - N-independent V_floor(s_t) = Q_min^real(s_t, mu_pi(s_t))
          - Per-dim replay z-score normalized sigma_state^2 at EVERY step k
          - Intermediate hallucinated rewards discounted by w_rel_k
          - Shift-invariant, sign-safe asymmetric terminal gating
        """
        M = self.cfg.wm_members
        N = cand_acts.shape[0]
        H = int(horizon_override if horizon_override is not None else self.cfg.wm_horizon)
        gamma = self.cfg.gamma

        # N-independent baseline V_floor(s_t) = Q_min^real(s_t, mu_pi(s_t))
        mu_0, _ = self.actor(obs_t)
        a_mu0 = torch.tanh(mu_0)
        v_floor = self.critic.q_min(obs_t, a_mu0).squeeze()  # scalar

        s = obs_t.unsqueeze(0).expand(M, N, -1).contiguous()
        a = cand_acts.unsqueeze(0).expand(M, N, -1).contiguous()
        cum_rew_raw = torch.zeros((M, N), dtype=torch.float32, device=self.device)
        cum_rew_disc = torch.zeros((M, N), dtype=torch.float32, device=self.device)
        disc = 1.0
        var_state = torch.zeros((N,), dtype=torch.float32, device=self.device)
        w_rel_last = torch.ones((N,), dtype=torch.float32, device=self.device)

        for step_k in range(H):
            s_next, r_hat = self.wm(s, a)
            # Per-dim replay z-score normalized state variance across M ensemble members
            s_norm = (s_next - self.wm.obs_mean) / self.wm.obs_std
            var_state = s_norm.var(dim=0, unbiased=False).mean(dim=-1)  # [N]
            if self.cfg.use_rel_gate:
                w_rel_k = torch.exp(-self.cfg.kappa * var_state).clamp(min=1e-4, max=1.0)
            else:
                w_rel_k = torch.ones_like(var_state)
            w_rel_last = w_rel_k

            cum_rew_raw = cum_rew_raw + disc * r_hat
            cum_rew_disc = cum_rew_disc + disc * (w_rel_k.unsqueeze(0) * r_hat)
            disc *= gamma
            s = s_next
            if step_k + 1 < H:
                s_flat = s.reshape(M * N, -1)
                mu_next, _ = self.actor(s_flat)
                a = torch.tanh(mu_next).reshape(M, N, -1)

        sigma_state = torch.sqrt(var_state.clamp(min=1e-12))

        # Terminal Q_min^real (detached, strictly outside Bellman TD targets)
        s_flat = s.reshape(M * N, -1)
        mu_term, _ = self.actor(s_flat)
        a_term = torch.tanh(mu_term)
        q_term = self.critic.q_min(s_flat, a_term).reshape(M, N)

        # Shift-invariant, sign-safe asymmetric terminal bridge (zero negative-Q gaming)
        pos_gain = F.relu(q_term - v_floor)
        neg_drop = F.relu(v_floor - q_term)
        v_term = v_floor + w_rel_last.unsqueeze(0) * pos_gain - neg_drop

        j_mrsq = cum_rew_raw + (gamma**H) * q_term
        j_bridge = cum_rew_disc + (gamma**H) * v_term
        return {
            "R_hat": cum_rew_raw,
            "Q_term": q_term,
            "sigma_state": sigma_state,
            "w_rel": w_rel_last,
            "J_mrsq": j_mrsq,
            "J_bridge": j_bridge,
        }

    @torch.no_grad()
    def calibrate_ood_threshold(self, buf: ReplayBuffer, n_samples: int = 512) -> float:
        """Calibrate tau_ood on real replay (s, a) using matched H-step per-dim z-score dispersion."""
        if not self.has_wm or buf.size < max(64, n_samples):
            return self.tau_ood
        M = self.cfg.wm_members
        H = self.cfg.wm_horizon
        idx = torch.randint(0, buf.size, (n_samples,), device=self.device)
        s = buf.obs[idx].unsqueeze(0).expand(M, n_samples, -1).contiguous()
        a = buf.act[idx].unsqueeze(0).expand(M, n_samples, -1).contiguous()
        for step_k in range(H):
            s, _ = self.wm(s, a)
            if step_k + 1 < H:
                s_flat = s.reshape(M * n_samples, -1)
                mu_next, _ = self.actor(s_flat)
                a = torch.tanh(mu_next).reshape(M, n_samples, -1)
        s_norm = (s - self.wm.obs_mean) / self.wm.obs_std
        sigma_real = torch.sqrt(s_norm.var(dim=0, unbiased=False).mean(dim=-1).clamp(min=1e-12))
        q_val = float(torch.quantile(sigma_real, self.cfg.ood_quantile).item())
        self.tau_ood_q95_raw = max(q_val, 1e-4)
        self.tau_ood = self.tau_ood_q95_raw * float(self.cfg.ood_scale)
        return self.tau_ood

    @torch.no_grad()
    def async_recertify_fifo_window(self, buf: ReplayBuffer) -> float:
        """
        Audit P0 #1: Low-frequency (every 200 env steps) vectorized H=1 batch re-certification
        over active rejected pairs inside FIFO window W. Eliminates 100x UTD=4 compute explosion
        while zeroing stale false-negative vetoes as the world model improves.
        """
        if not self.has_wm or self.cfg.arm != "certveto_rl" or buf.size < 256:
            return 1.0
        min_step = max(0, self.total_env_steps - self.cfg.fifo_window_steps)
        valid_any = (buf.veto_valid[: buf.size, :, 0].sum(dim=-1) > 0.5) & (buf.step_added[: buf.size] >= min_step)
        cand_rows = torch.where(valid_any)[0]
        if cand_rows.numel() == 0:
            return 1.0

        # Refresh up to recert_batch_cap active rows per async tick (amortized < 50 WM calls/step)
        if cand_rows.numel() > self.cfg.recert_batch_cap:
            perm = torch.randperm(cand_rows.numel(), device=self.device)[: self.cfg.recert_batch_cap]
            rows = cand_rows[perm]
        else:
            rows = cand_rows

        B = rows.numel()
        K = self.cfg.k_veto
        M = self.cfg.wm_members
        gamma = self.cfg.gamma

        obs_b = buf.obs[rows]        # [B, obs_dim]
        act_star = buf.act[rows]     # [B, act_dim]
        act_veto = buf.veto_act[rows]  # [B, K, act_dim]
        v_valid = buf.veto_valid[rows, :, 0]  # [B, K]

        # N-independent V_floor(s_t) = Q_min(s_t, mu_pi(s_t))
        mu_0, _ = self.actor(obs_b)
        v_floor = self.critic.q_min(obs_b, torch.tanh(mu_0)).squeeze(-1)  # [B]

        # Concatenate [a*, a_veto_0, ..., a_veto_{K-1}] -> [B*(K+1), A] for single H=1 forward
        acts_all = torch.cat([act_star.unsqueeze(1), act_veto], dim=1).reshape(B * (K + 1), -1)
        obs_all = obs_b.unsqueeze(1).expand(B, K + 1, -1).reshape(B * (K + 1), -1)
        v_floor_all = v_floor.unsqueeze(1).expand(B, K + 1).reshape(B * (K + 1))

        s_in = obs_all.unsqueeze(0).expand(M, -1, -1).contiguous()
        a_in = acts_all.unsqueeze(0).expand(M, -1, -1).contiguous()
        s_next, r_hat = self.wm(s_in, a_in)  # [M, B*(K+1), obs_dim], [M, B*(K+1)]
        s_norm = (s_next - self.wm.obs_mean) / self.wm.obs_std
        var_state = s_norm.var(dim=0, unbiased=False).mean(dim=-1)  # [B*(K+1)]
        w_rel = torch.exp(-self.cfg.kappa * var_state).clamp(min=1e-4, max=1.0) if self.cfg.use_rel_gate else torch.ones_like(var_state)

        s_flat = s_next.reshape(M * B * (K + 1), -1)
        mu_next, _ = self.actor(s_flat)
        q_term = self.critic.q_min(s_flat, torch.tanh(mu_next)).reshape(M, B * (K + 1))
        pos_gain = F.relu(q_term - v_floor_all.unsqueeze(0))
        neg_drop = F.relu(v_floor_all.unsqueeze(0) - q_term)
        v_term = v_floor_all.unsqueeze(0) + w_rel.unsqueeze(0) * pos_gain - neg_drop
        j_all = w_rel.unsqueeze(0) * r_hat + gamma * v_term  # [M, B*(K+1)]

        mu_j = j_all.mean(dim=0).reshape(B, K + 1)
        std_j = j_all.std(dim=0, unbiased=False).reshape(B, K + 1)
        lcb_star = mu_j[:, 0:1] - self.cfg.beta_ci * std_j[:, 0:1]  # [B, 1]
        ucb_veto = mu_j[:, 1:] + self.cfg.beta_ci * std_j[:, 1:]    # [B, K]

        still_cert = (ucb_veto < (lcb_star - self.cfg.delta_cert)).float() * v_valid
        buf.veto_live_cert[rows, :, 0] = still_cert

        denom = float(v_valid.sum().item())
        keep_rate = float(still_cert.sum().item()) / max(denom, 1.0)
        self.last_recert_keep_rate = keep_rate
        return keep_rate

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        eval_mode: bool = False,
        veto_on: bool = True,
        n_candidates_override: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        info: dict[str, Any] = {
            "veto_acts": None,
            "veto_margins": None,
            "veto_valids": None,
            "q_overest_frac": None,
            "q_overest_mag": None,
            "veto_applied": False,
            "ood_exec": False,
            "bar_sigma_pi": None,
            "std_j_hat": None,
            "mean_w_rel_safe": None,
            "mean_w_rel_ood": None,
            "n_ood": 0,
            "n_cert_veto": 0,
            "n_surv": 0,
        }

        if (not self.has_wm) or (not veto_on) or (not eval_mode and self.total_env_steps < self.cfg.wm_warmup_steps):
            mu, log_std = self.actor(obs_t)
            info["bar_sigma_pi"] = float(log_std.exp().mean().item())
            if eval_mode:
                act = torch.tanh(mu)[0].cpu().numpy()
            else:
                a_s, _, _, _ = self.actor.sample(obs_t)
                act = a_s[0].cpu().numpy()
            return act.astype(np.float32), info

        N = int(n_candidates_override if n_candidates_override is not None else self.cfg.n_candidates)
        cand_batch, bar_sigma = self.actor.sample_n(obs_t, n_candidates=N, include_mean=True)
        cand = cand_batch[0]  # [N, A]
        info["bar_sigma_pi"] = bar_sigma

        roll = self._rollout_candidates(obs_t, cand)
        sigma_state = roll["sigma_state"]
        ood_mask_q95 = sigma_state > self.tau_ood_q95_raw

        arm = self.cfg.arm
        chosen_idx = 0
        rejected_indices: list[int] = []

        if arm in ("veto", "veto_bc", "veto_decaying_bc", "veto_uncond_hinge", "veto_cql_random"):
            scores = roll["R_hat"].mean(dim=0)
            info["std_j_hat"] = float(scores.std(unbiased=False).item())
            chosen_idx = int(torch.argmax(scores).item())
            rejected_indices = [i for i in range(N) if i != chosen_idx]

            # Toxic 2-line baseline (Audit P0 #3): VETO + Unconditional Rejected Q-Hinge
            # Store worst k=2 VETO candidates unconditionally (no tri-partition, no live re-cert)
            if arm == "veto_uncond_hinge" and not eval_mode:
                k = self.cfg.k_veto
                v_acts = np.zeros((k, self.cfg.act_dim), dtype=np.float32)
                v_margins = np.zeros((k,), dtype=np.float32)
                v_valids = np.zeros((k,), dtype=np.float32)
                order_worst = torch.argsort(scores, descending=False)
                j_out = 0
                for idx_t in order_worst:
                    ci = int(idx_t.item())
                    if ci == chosen_idx:
                        continue
                    v_acts[j_out] = cand[ci].cpu().numpy()
                    v_margins[j_out] = 0.0
                    v_valids[j_out] = 1.0
                    j_out += 1
                    if j_out >= k:
                        break
                info["veto_acts"] = v_acts
                info["veto_margins"] = v_margins
                info["veto_valids"] = v_valids

        elif arm == "veto_qmin":
            scores = roll["J_mrsq"].mean(dim=0)
            info["std_j_hat"] = float(scores.std(unbiased=False).item())
            chosen_idx = int(torch.argmax(scores).item())
            rejected_indices = [i for i in range(N) if i != chosen_idx]

        elif arm == "veto_thompson":
            if eval_mode:
                scores = roll["J_mrsq"].mean(dim=0)
            else:
                m_idx = (
                    int(rng.integers(0, self.cfg.wm_members))
                    if rng is not None
                    else int(torch.randint(0, self.cfg.wm_members, (1,)).item())
                )
                scores = roll["J_mrsq"][m_idx]
            info["std_j_hat"] = float(scores.std(unbiased=False).item())
            chosen_idx = int(torch.argmax(scores).item())
            rejected_indices = [i for i in range(N) if i != chosen_idx]

        elif arm == "veto_ucb":
            mu = roll["J_mrsq"].mean(dim=0)
            std = roll["J_mrsq"].std(dim=0, unbiased=False)
            scores = mu if eval_mode else (mu + self.cfg.ucb_beta * std)
            info["std_j_hat"] = float(scores.std(unbiased=False).item())
            chosen_idx = int(torch.argmax(scores).item())
            rejected_indices = [i for i in range(N) if i != chosen_idx]

        elif arm == "veto_eps_bypass":
            scores = roll["R_hat"].mean(dim=0)
            info["std_j_hat"] = float(scores.std(unbiased=False).item())
            u_rand = float(rng.random()) if rng is not None else float(torch.rand(1).item())
            if (not eval_mode) and (u_rand < self.cfg.eps_bypass):
                chosen_idx = 1 if N > 1 else 0
            else:
                chosen_idx = int(torch.argmax(scores).item())
            rejected_indices = [i for i in range(N) if i != chosen_idx]

        elif arm == "certveto_rl":
            J = roll["J_bridge"]
            mu = J.mean(dim=0)
            std = J.std(dim=0, unbiased=False)
            info["std_j_hat"] = float(mu.std(unbiased=False).item())
            lcb = mu - self.cfg.beta_ci * std
            ucb = mu + self.cfg.beta_ci * std

            if self.cfg.use_ood_cap:
                ood_mask = sigma_state > self.tau_ood
                if bool(ood_mask.all().item()):
                    min_idx = int(torch.argmin(sigma_state).item())
                    ood_mask[min_idx] = False
            else:
                ood_mask = torch.zeros(N, dtype=torch.bool, device=self.device)

            safe_idx = torch.where(~ood_mask)[0]
            l_star = lcb[safe_idx].max()
            cert_veto_mask = (~ood_mask) & (ucb < (l_star - self.cfg.delta_cert))
            surv_mask = (~ood_mask) & (~cert_veto_mask)
            if not bool(surv_mask.any().item()):
                best_safe = safe_idx[int(torch.argmax(lcb[safe_idx]).item())]
                surv_mask[best_safe] = True
                cert_veto_mask[best_safe] = False

            surv_idx = torch.where(surv_mask)[0]
            if eval_mode:
                chosen_idx = int(surv_idx[int(torch.argmax(mu[surv_idx]).item())].item())
            else:
                chosen_idx = int(surv_idx[int(torch.argmax(ucb[surv_idx]).item())].item())

            cert_idx = torch.where(cert_veto_mask)[0]
            info["n_ood"] = int(ood_mask.sum().item())
            info["n_cert_veto"] = int(cert_veto_mask.sum().item())
            info["n_surv"] = int(surv_mask.sum().item())

            if bool((~ood_mask).any().item()):
                info["mean_w_rel_safe"] = float(roll["w_rel"][~ood_mask].mean().item())
            if bool(ood_mask.any().item()):
                info["mean_w_rel_ood"] = float(roll["w_rel"][ood_mask].mean().item())

            k = self.cfg.k_veto
            v_acts = np.zeros((k, self.cfg.act_dim), dtype=np.float32)
            v_margins = np.zeros((k,), dtype=np.float32)
            v_valids = np.zeros((k,), dtype=np.float32)
            if cert_idx.numel() > 0:
                gaps_cert = (l_star - ucb[cert_idx]).clamp(min=0.0)
                order = torch.argsort(gaps_cert, descending=True)
                take = min(k, int(order.numel()))
                for j in range(take):
                    ci = int(cert_idx[int(order[j].item())].item())
                    v_acts[j] = cand[ci].cpu().numpy()
                    # Audit P0 #2: zero margin default prevents near-convergence gradient spikes
                    v_margins[j] = 0.0 if self.cfg.margin_mode == "zero" else float(min(gaps_cert[int(order[j].item())].item(), 2.0))
                    v_valids[j] = 1.0
                rejected_indices = [int(x.item()) for x in cert_idx]
            else:
                rejected_indices = [i for i in range(N) if i != chosen_idx]
            info["veto_acts"] = v_acts
            info["veto_margins"] = v_margins
            info["veto_valids"] = v_valids

        chosen_act = cand[chosen_idx]
        info["veto_applied"] = bool(chosen_idx != 0)
        info["ood_exec"] = bool(ood_mask_q95[chosen_idx].item())

        if rejected_indices:
            obs_rep = obs_t.expand(N, -1)
            q_all = self.critic.q_min(obs_rep, cand).squeeze(-1)
            q_chosen = q_all[chosen_idx]
            rej_t = torch.tensor(rejected_indices, dtype=torch.long, device=self.device)
            q_rej = q_all[rej_t]
            info["q_overest_frac"] = float((q_rej > q_chosen).float().mean().item())
            info["q_overest_mag"] = float(torch.clamp(q_rej - q_chosen, min=0.0).mean().item())

        return chosen_act.cpu().numpy().astype(np.float32), info

    def update(self, buf: ReplayBuffer) -> dict[str, float]:
        stats: dict[str, float] = {}
        if buf.size < self.cfg.batch_size:
            return stats

        # 1. Supervised World-Model update (decoupled, real transitions only)
        if self.has_wm and (self.total_env_steps % self.cfg.wm_update_freq == 0):
            if self.total_env_steps % 500 == 0 or self.total_env_steps == self.cfg.wm_warmup_steps:
                sample_n = min(buf.size, 4096)
                idx_s = torch.randint(0, buf.size, (sample_n,), device=self.device)
                self.wm.update_stats(buf.obs[idx_s], buf.next_obs[idx_s], buf.rew[idx_s])
            obs_e, act_e, rew_e, next_obs_e = buf.sample_ensemble_batches(self.cfg.wm_members, self.cfg.batch_size)
            wm_loss = self.wm.loss_on_batch(obs_e, act_e, rew_e, next_obs_e)
            self.opt_wm.zero_grad(set_to_none=True)
            wm_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 10.0)
            self.opt_wm.step()
            stats["wm_loss"] = float(wm_loss.item())

            if self.total_env_steps >= self.cfg.wm_warmup_steps and (self.total_env_steps % 500 == 0):
                self.calibrate_ood_threshold(buf)

        # Audit P0 #1: Low-frequency async H=1 live re-certification over FIFO window
        if (
            self.cfg.arm == "certveto_rl"
            and self.total_env_steps >= self.cfg.wm_warmup_steps
            and (self.total_env_steps % self.cfg.recert_interval == 0)
        ):
            stats["recert_keep_rate"] = self.async_recertify_fifo_window(buf)

        # 2. Pure Real-Data SAC-LN Critic + Actor updates (UTD steps)
        critic_losses = []
        dom_losses = []
        actor_losses = []
        entropies = []
        sigmas = []
        bc_losses = []

        for u_step in range(self.cfg.utd):
            batch = buf.sample(self.cfg.batch_size)
            obs = batch["obs"]
            act = batch["act"]
            rew = batch["rew"]
            next_obs = batch["next_obs"]
            done = batch["done"]

            # Bellman TD target: 100% real transitions, zero world-model contamination
            with torch.no_grad():
                next_act, next_lp, _, _ = self.actor.sample(next_obs)
                target_q = self.critic_target.q_min(next_obs, next_act) - self.alpha * next_lp
                td_target = rew + (1.0 - done) * self.cfg.gamma * target_q

            q1, q2 = self.critic(obs, act)
            td_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)

            dom_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            extra_weight = 0.0

            if self.cfg.arm == "certveto_rl" and self.cfg.use_dom_hinge and self.cfg.lambda_dom > 0.0:
                extra_weight = self.cfg.lambda_dom
                # FIFO window + async live re-certification mask
                in_fifo = ((self.total_env_steps - batch["step_added"]) <= self.cfg.fifo_window_steps).float().view(-1, 1, 1)
                v_mask = batch["veto_valid"] * batch["veto_live_cert"] * in_fifo
                valid_sum = v_mask.sum()
                if float(valid_sum.item()) > 0.0:
                    v_act = batch["veto_act"]
                    v_margin = batch["veto_margin"]
                    B, K, A = v_act.shape
                    obs_k = obs.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    act_k = v_act.reshape(B * K, A)
                    q1_v, q2_v = self.critic(obs_k, act_k)
                    q1_v = q1_v.reshape(B, K, 1)
                    q2_v = q2_v.reshape(B, K, 1)
                    q1_star_sg = q1.detach().unsqueeze(1)
                    q2_star_sg = q2.detach().unsqueeze(1)
                    h1 = F.relu(q1_v - q1_star_sg + v_margin).pow(2) * v_mask
                    h2 = F.relu(q2_v - q2_star_sg + v_margin).pow(2) * v_mask
                    dom_loss = 0.5 * (h1.sum() + h2.sum()) / valid_sum

            elif self.cfg.arm == "veto_uncond_hinge" and self.cfg.lambda_dom > 0.0:
                # Toxic 2-line baseline: unconditional hinge on worst k=2 VETO candidates (no tri-partition/recert)
                extra_weight = self.cfg.lambda_dom
                v_mask = batch["veto_valid"]
                valid_sum = v_mask.sum()
                if float(valid_sum.item()) > 0.0:
                    v_act = batch["veto_act"]
                    B, K, A = v_act.shape
                    obs_k = obs.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    act_k = v_act.reshape(B * K, A)
                    q1_v, q2_v = self.critic(obs_k, act_k)
                    q1_v = q1_v.reshape(B, K, 1)
                    q2_v = q2_v.reshape(B, K, 1)
                    q1_star_sg = q1.detach().unsqueeze(1)
                    q2_star_sg = q2.detach().unsqueeze(1)
                    h1 = F.relu(q1_v - q1_star_sg).pow(2) * v_mask
                    h2 = F.relu(q2_v - q2_star_sg).pow(2) * v_mask
                    dom_loss = 0.5 * (h1.sum() + h2.sum()) / valid_sum

            elif self.cfg.arm == "veto_cql_random" and self.cfg.lambda_cql > 0.0:
                # Veto-1 #2 (168b4c92): Blind CQL-Random conservative push-down on uncertified random actions
                extra_weight = self.cfg.lambda_cql
                K = self.cfg.k_veto
                B, A = act.shape
                rand_act = torch.empty((B * K, A), dtype=torch.float32, device=self.device).uniform_(-1.0, 1.0)
                obs_k = obs.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                q1_r, q2_r = self.critic(obs_k, rand_act)
                q1_r = q1_r.reshape(B, K, 1)
                q2_r = q2_r.reshape(B, K, 1)
                q1_star_sg = q1.detach().unsqueeze(1)
                q2_star_sg = q2.detach().unsqueeze(1)
                dom_loss = 0.5 * (F.relu(q1_r - q1_star_sg).pow(2).mean() + F.relu(q2_r - q2_star_sg).pow(2).mean())

            total_critic_loss = td_loss + extra_weight * dom_loss
            self.opt_critic.zero_grad(set_to_none=True)
            total_critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 20.0)
            self.opt_critic.step()

            with torch.no_grad():
                torch._foreach_lerp_(self.critic_target_params, self.critic_params, self.cfg.tau)

            critic_losses.append(float(td_loss.item()))
            dom_losses.append(float(dom_loss.item()))

            if u_step == self.cfg.utd - 1:
                new_act, log_prob, _, std_pi = self.actor.sample(obs)
                q_pi = self.critic.q_min(obs, new_act)
                actor_loss = (self.alpha.detach() * log_prob - q_pi).mean()

                bc_loss_val = 0.0
                if self.cfg.arm in ("veto_bc", "veto_decaying_bc") and self.total_env_steps >= self.cfg.wm_warmup_steps:
                    if self.cfg.arm == "veto_bc":
                        lam_bc = float(self.cfg.lambda_bc)
                    else:
                        progress = max(0.0, 1.0 - float(self.total_env_steps) / max(1.0, float(self.cfg.bc_decay_steps)))
                        lam_bc = float(self.cfg.lambda_bc) * progress
                    if lam_bc > 0.0:
                        bc_nll = -self.actor.log_prob(obs, act).mean()
                        actor_loss = actor_loss + lam_bc * bc_nll
                        bc_loss_val = float(bc_nll.item())

                self.opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 20.0)
                self.opt_actor.step()

                alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
                self.opt_alpha.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.opt_alpha.step()

                actor_losses.append(float(actor_loss.item()))
                entropies.append(float((-log_prob.detach()).mean().item()))
                sigmas.append(float(std_pi.detach().mean().item()))
                bc_losses.append(bc_loss_val)

        stats["critic_td_loss"] = float(np.mean(critic_losses))
        stats["dom_hinge_loss"] = float(np.mean(dom_losses))
        if actor_losses:
            stats["actor_loss"] = float(np.mean(actor_losses))
            stats["policy_entropy"] = float(np.mean(entropies))
            stats["bar_sigma_pi"] = float(np.mean(sigmas))
            stats["bc_nll"] = float(np.mean(bc_losses))
        return stats


# ---------------------------------------------------------------------------
# 6. Paired CRN Dual-Mode Evaluator (Veto-ON & Veto-OFF)
# ---------------------------------------------------------------------------
def evaluate_dual_mode(
    env: Any,
    agent: DecoupledVetoAgent,
    ep_specs: list[dict[str, Any]],
    n_candidates: int | None = None,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for mode_name, veto_flag in (("veto_on", True), ("veto_off", False)):
        returns = []
        successes = []
        q_over_fracs = []
        q_over_mags = []
        veto_rates = []
        ood_rates = []
        bar_sigmas = []
        std_j_hats = []
        w_safe_list = []
        w_ood_list = []
        fingerprints = []
        t0 = time.perf_counter()

        for spec in ep_specs:
            ep_seed = int(spec["ep_seed"])
            obs = env.reset(seed=ep_seed)
            fingerprints.append(_obs_fingerprint(obs))
            rng = np.random.default_rng(ep_seed + 999)
            ep_ret = 0.0
            ep_succ = 0.0
            for _ in range(env.max_steps):
                act, ainfo = agent.select_action(
                    obs,
                    eval_mode=True,
                    veto_on=veto_flag,
                    n_candidates_override=n_candidates,
                    rng=rng,
                )
                obs, r, _, einfo = env.step(act)
                ep_ret += float(r)
                if einfo["success"] > 0.5:
                    ep_succ = 1.0
                if ainfo.get("bar_sigma_pi") is not None:
                    bar_sigmas.append(float(ainfo["bar_sigma_pi"]))
                if veto_flag and agent.has_wm:
                    if ainfo["q_overest_frac"] is not None:
                        q_over_fracs.append(ainfo["q_overest_frac"])
                        q_over_mags.append(ainfo["q_overest_mag"])
                    if ainfo.get("std_j_hat") is not None:
                        std_j_hats.append(float(ainfo["std_j_hat"]))
                    veto_rates.append(1.0 if ainfo["veto_applied"] else 0.0)
                    ood_rates.append(1.0 if ainfo["ood_exec"] else 0.0)
                    if ainfo["mean_w_rel_safe"] is not None:
                        w_safe_list.append(ainfo["mean_w_rel_safe"])
                    if ainfo["mean_w_rel_ood"] is not None:
                        w_ood_list.append(ainfo["mean_w_rel_ood"])
                if einfo["episode_done"]:
                    break
            returns.append(float(ep_ret))
            successes.append(bool(ep_succ > 0.5))

        elapsed_s = time.perf_counter() - t0
        results[mode_name] = {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "sr_pct": float(100.0 * np.mean(successes)),
            "returns": returns,
            "successes": successes,
            "n_episodes": len(ep_specs),
            "unique_init_fingerprints": len(set(fingerprints)),
            "rejected_q_overest_rate": float(np.mean(q_over_fracs)) if q_over_fracs else 0.0,
            "rejected_q_overest_mag": float(np.mean(q_over_mags)) if q_over_mags else 0.0,
            "veto_apply_rate": float(np.mean(veto_rates)) if veto_rates else 0.0,
            "ood_exec_rate": float(np.mean(ood_rates)) if ood_rates else 0.0,
            "bar_sigma_pi": float(np.mean(bar_sigmas)) if bar_sigmas else 0.0,
            "std_j_hat": float(np.mean(std_j_hats)) if std_j_hats else 0.0,
            "mean_w_rel_safe": float(np.mean(w_safe_list)) if w_safe_list else None,
            "mean_w_rel_ood": float(np.mean(w_ood_list)) if w_ood_list else None,
            "eval_wall_sec": round(elapsed_s, 3),
        }

    on_ret = results["veto_on"]["mean_return"]
    off_ret = results["veto_off"]["mean_return"]
    on_sr = results["veto_on"]["sr_pct"]
    off_sr = results["veto_off"]["sr_pct"]
    results["zero_veto_gap"] = {
        "return_drop_abs": float(on_ret - off_ret),
        "return_drop_pct": float(100.0 * (on_ret - off_ret) / max(abs(on_ret), 1e-6)),
        "sr_drop_pp": float(on_sr - off_sr),
    }
    return results


def verify_t0_and_parity(suite: str, task: str, arms: list[str], action_repeat: int = 2) -> dict[str, Any]:
    env = make_env(suite, task, action_repeat=action_repeat)
    obs_by_arm: dict[str, np.ndarray] = {}
    arm_cfgs: dict[str, dict[str, Any]] = {}
    for arm in arms:
        obs_by_arm[arm] = env.reset(seed=101001)
        arm_cfgs[arm] = env.parity_config()
    leak_res = tier1_harness.assert_zero_t0_leakage(obs_by_arm, atol=1e-6)
    parity_res = tier1_harness.assert_arm_parity(arm_cfgs)
    return {
        "t0_leakage": leak_res,
        "arm_parity": parity_res,
        "reward_mode": env.reward_mode,
        "parity_config": env.parity_config(),
    }


def verify_seed_disjointness(
    suite: str, task: str, probe_seeds: list[int], holdout_seeds: list[int], action_repeat: int = 2
) -> dict[str, Any]:
    env = make_env(suite, task, action_repeat=action_repeat)
    probe_fps = {_obs_fingerprint(env.reset(seed=s * 1000 + i)) for s in probe_seeds for i in range(3)}
    hold_fps = {_obs_fingerprint(env.reset(seed=s * 1000 + i)) for s in holdout_seeds for i in range(3)}
    overlap = probe_fps & hold_fps
    if overlap:
        raise AssertionError(f"G5 violation: probe/holdout initial-state SHA-256 overlap={overlap}")
    return {
        "probe_seeds": list(probe_seeds),
        "holdout_seeds": list(holdout_seeds),
        "probe_unique_fps": len(probe_fps),
        "holdout_unique_fps": len(hold_fps),
        "overlap_count": 0,
    }


def train_and_eval_arm(
    suite: str,
    task: str,
    arm: str,
    seed: int,
    total_steps: int,
    eval_steps_list: list[int],
    eval_episodes: int = 10,
    action_repeat: int = 2,
    cfg_overrides: dict[str, Any] | None = None,
    n_sweep_eval: list[int] | None = None,
) -> dict[str, Any]:
    """Train a single (task, arm, seed) run with phased evaluation checkpoints (0-20k vs 50k-200k)."""
    fp32_info = tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_env = make_env(suite, task, action_repeat=action_repeat)
    eval_env = make_env(suite, task, action_repeat=action_repeat)

    cfg_dict: dict[str, Any] = {
        "arm": arm,
        "obs_dim": train_env.obs_dim,
        "act_dim": train_env.action_dim,
        "device": device,
        "bc_decay_steps": int(0.75 * total_steps),
    }
    if cfg_overrides:
        cfg_dict.update(cfg_overrides)
    cfg = AgentConfig(**cfg_dict)
    agent = DecoupledVetoAgent(cfg)
    buf = ReplayBuffer(
        train_env.obs_dim,
        train_env.action_dim,
        capacity=max(total_steps + 5000, 100_000),
        k_veto=cfg.k_veto,
        device=device,
    )

    eval_specs = tier1_harness.make_crn_episode_specs([task], [seed], eval_episodes, base_offset=500_000)
    eval_step_set = set(int(x) for x in eval_steps_list) | {int(total_steps)}

    rng = np.random.default_rng(seed)
    ep_idx = 0
    obs = train_env.reset(seed=int(seed * 10_000 + ep_idx))
    ep_ret = 0.0
    ep_succ = 0.0

    history: list[dict[str, Any]] = []
    train_q_over_buf: list[float] = []
    train_veto_rate_buf: list[float] = []
    train_ood_rate_buf: list[float] = []
    train_ent_buf: list[float] = []
    train_sigma_buf: list[float] = []
    train_stdj_buf: list[float] = []

    t_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        agent.total_env_steps = step
        if step <= min(1000, cfg.wm_warmup_steps):
            act = rng.uniform(-1.0, 1.0, size=(train_env.action_dim,)).astype(np.float32)
            ainfo: dict[str, Any] = {
                "veto_acts": None,
                "veto_margins": None,
                "veto_valids": None,
                "q_overest_frac": None,
                "veto_applied": False,
                "ood_exec": False,
                "std_j_hat": None,
            }
        else:
            act, ainfo = agent.select_action(obs, eval_mode=False, veto_on=True, rng=rng)

        next_obs, rew, term, einfo = train_env.step(act)
        buf.add(
            obs,
            act,
            rew,
            next_obs,
            float(term),
            env_step=step,
            veto_acts=ainfo.get("veto_acts"),
            veto_margins=ainfo.get("veto_margins"),
            veto_valids=ainfo.get("veto_valids"),
        )
        obs = next_obs
        ep_ret += float(rew)
        if einfo["success"] > 0.5:
            ep_succ = 1.0

        if ainfo.get("q_overest_frac") is not None:
            train_q_over_buf.append(float(ainfo["q_overest_frac"]))
        if ainfo.get("std_j_hat") is not None:
            train_stdj_buf.append(float(ainfo["std_j_hat"]))
        if agent.has_wm and step > cfg.wm_warmup_steps:
            train_veto_rate_buf.append(1.0 if ainfo.get("veto_applied") else 0.0)
            train_ood_rate_buf.append(1.0 if ainfo.get("ood_exec") else 0.0)

        if step >= 1000:
            ustats = agent.update(buf)
            if "policy_entropy" in ustats:
                train_ent_buf.append(ustats["policy_entropy"])
            if "bar_sigma_pi" in ustats:
                train_sigma_buf.append(ustats["bar_sigma_pi"])

        if einfo["episode_done"]:
            ep_idx += 1
            obs = train_env.reset(seed=int(seed * 10_000 + ep_idx))
            ep_ret = 0.0
            ep_succ = 0.0

        if step in eval_step_set:
            eval_res = evaluate_dual_mode(eval_env, agent, eval_specs)
            phys_step = int(step * action_repeat)
            snap = {
                "decision_step": int(step),
                "physics_step": phys_step,
                "phase": "early_0_20k" if phys_step <= 20_000 else ("mid_20k_50k" if phys_step < 50_000 else "late_50k_200k"),
                "wall_sec": round(time.perf_counter() - t_start, 2),
                "veto_on_return": eval_res["veto_on"]["mean_return"],
                "veto_off_return": eval_res["veto_off"]["mean_return"],
                "veto_on_sr_pct": eval_res["veto_on"]["sr_pct"],
                "veto_off_sr_pct": eval_res["veto_off"]["sr_pct"],
                "zero_veto_gap": eval_res["zero_veto_gap"],
                "eval_rejected_q_overest_rate": eval_res["veto_on"]["rejected_q_overest_rate"],
                "eval_rejected_q_overest_mag": eval_res["veto_on"]["rejected_q_overest_mag"],
                "eval_veto_apply_rate": eval_res["veto_on"]["veto_apply_rate"],
                "eval_ood_exec_rate": eval_res["veto_on"]["ood_exec_rate"],
                "eval_bar_sigma_pi": eval_res["veto_on"]["bar_sigma_pi"],
                "eval_std_j_hat": eval_res["veto_on"]["std_j_hat"],
                "eval_w_rel_safe": eval_res["veto_on"]["mean_w_rel_safe"],
                "eval_w_rel_ood": eval_res["veto_on"]["mean_w_rel_ood"],
                "train_q_overest_rate": float(np.mean(train_q_over_buf[-2000:])) if train_q_over_buf else 0.0,
                "train_veto_apply_rate": float(np.mean(train_veto_rate_buf[-2000:])) if train_veto_rate_buf else 0.0,
                "train_ood_exec_rate": float(np.mean(train_ood_rate_buf[-2000:])) if train_ood_rate_buf else 0.0,
                "train_bar_sigma_pi": float(np.mean(train_sigma_buf[-500:])) if train_sigma_buf else 0.0,
                "train_std_j_hat": float(np.mean(train_stdj_buf[-2000:])) if train_stdj_buf else 0.0,
                "policy_entropy": float(np.mean(train_ent_buf[-500:])) if train_ent_buf else 0.0,
                "recert_keep_rate": float(agent.last_recert_keep_rate),
                "tau_ood": float(agent.tau_ood),
                "tau_ood_q95_raw": float(agent.tau_ood_q95_raw),
            }
            history.append(snap)
            print(
                f"[{task} | {arm:17s} | s={seed} | phys={phys_step:6d}] "
                f"ON={snap['veto_on_return']:7.1f}({snap['veto_on_sr_pct']:5.1f}%) "
                f"OFF={snap['veto_off_return']:7.1f}({snap['veto_off_sr_pct']:5.1f}%) "
                f"Qov={snap['eval_rejected_q_overest_rate']*100:4.1f}% "
                f"sigPi={snap['eval_bar_sigma_pi']:.3f} "
                f"stdJ={snap['eval_std_j_hat']:.3f} "
                f"H={snap['policy_entropy']:5.2f} ({snap['wall_sec']:.0f}s)",
                flush=True,
            )

    n_scaling: dict[str, Any] = {}
    if n_sweep_eval and agent.has_wm:
        for n_cand in n_sweep_eval:
            returns_n = []
            succs_n = []
            ood_n = []
            qov_n = []
            for spec in eval_specs:
                ep_seed = int(spec["ep_seed"])
                obs_e = eval_env.reset(seed=ep_seed)
                rng_e = np.random.default_rng(ep_seed + 777 + n_cand)
                ep_r = 0.0
                ep_s = 0.0
                for _ in range(eval_env.max_steps):
                    act_e, ainfo_e = agent.select_action(
                        obs_e,
                        eval_mode=False,
                        veto_on=True,
                        n_candidates_override=n_cand,
                        rng=rng_e,
                    )
                    obs_e, r_e, _, einfo_e = eval_env.step(act_e)
                    ep_r += float(r_e)
                    if einfo_e["success"] > 0.5:
                        ep_s = 1.0
                    ood_n.append(1.0 if ainfo_e.get("ood_exec") else 0.0)
                    if ainfo_e.get("q_overest_frac") is not None:
                        qov_n.append(float(ainfo_e["q_overest_frac"]))
                    if einfo_e["episode_done"]:
                        break
                returns_n.append(ep_r)
                succs_n.append(ep_s)
            n_scaling[str(n_cand)] = {
                "n_candidates": int(n_cand),
                "mean_return": float(np.mean(returns_n)),
                "sr_pct": float(100.0 * np.mean(succs_n)),
                "ood_exec_rate": float(np.mean(ood_n)) if ood_n else 0.0,
                "rejected_q_overest_rate": float(np.mean(qov_n)) if qov_n else 0.0,
            }

    return {
        "suite": suite,
        "task": task,
        "arm": arm,
        "seed": int(seed),
        "total_decision_steps": int(total_steps),
        "total_physics_steps": int(total_steps * action_repeat),
        "action_repeat": int(action_repeat),
        "reward_mode": train_env.reward_mode,
        "config": asdict(cfg),
        "fp32_info": fp32_info,
        "history": history,
        "final": history[-1] if history else {},
        "n_scaling_probe": n_scaling,
        "wall_sec_total": round(time.perf_counter() - t_start, 2),
    }
