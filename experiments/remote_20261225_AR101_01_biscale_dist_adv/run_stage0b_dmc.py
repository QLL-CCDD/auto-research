"""Stage-0b (v2 Patched): DMControl Hard 10-Arm 2x2 Factorial SAC Runner for AR101-01.

Patched per external review:
- Tasks: humanoid-walk (21D), dog-trot (38D) with running observation normalization & 500k env steps.
- Regimes: standard guardrail (gamma=0.99, action_repeat=2) and physically equivalent
  high-discount ladder (gamma=0.995, action_repeat=1; 0.995^2 ~= 0.99).
- 10 strict FP32 (allow_tf32=False) arms on identical GPU/backbone/obs_norm/return_std:
  1. Plain-MSE-SAC
  2. Global-HLG-2C
  3. Global-HLG-3C-ParamMatched
  4. Veto1a-HLG-B501
  5. Veto1a-TwoHot-B501 (exact sigma=0 two-hot)
  6. DySEL-HLG
  7. Veto1b-Scalar-DAU-MSE (entropy-centered y_A + EMA target A_bar + M=4)
  8. Veto1b-Scalar-DAU-Huber (1-line F.huber_loss steelman)
  9. Ours-BS-DAC-UniformMicro (uniform [-15,15] micro HLG + target A_bar + M=4)
  10. Ours-BS-DAC-Symlog (symlog GH u_max=3.5 + target A_bar + M=4 + tail_grad probe)
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bs_dac_core import (
    DySELHLGaussSupport,
    SymlogGaussHermiteSupport,
    TwoHotSupport,
    UniformHLGaussSupport,
    assert_arm_parity as _core_assert_arm_parity,
    assert_mean_preservation,
    assert_zero_t0_leakage as _core_assert_zero_t0_leakage,
    atomic_write_json,
    build_mlp,
    enforce_strict_fp32,
    soft_update_params,
)

try:
    from experiments.common.tier1_harness import (  # type: ignore
        assert_arm_parity,
        assert_zero_t0_leakage,
    )
except ImportError:
    assert_arm_parity = _core_assert_arm_parity
    assert_zero_t0_leakage = _core_assert_zero_t0_leakage

ALL_ARMS = [
    "Plain-MSE-SAC",
    "Global-HLG-2C",
    "Global-HLG-3C-ParamMatched",
    "Veto1a-HLG-B501",
    "Veto1a-TwoHot-B501",
    "DySEL-HLG",
    "Veto1b-Scalar-DAU-MSE",
    "Veto1b-Scalar-DAU-Huber",
    "Ours-BS-DAC-UniformMicro",
    "Ours-BS-DAC-Symlog",
]

BISCALE_ARMS = {
    "Veto1b-Scalar-DAU-MSE",
    "Veto1b-Scalar-DAU-Huber",
    "Ours-BS-DAC-UniformMicro",
    "Ours-BS-DAC-Symlog",
}


def flatten_dmc_obs(obs_dict: dict[str, Any]) -> np.ndarray:
    parts = [np.asarray(v, dtype=np.float32).reshape(-1) for _, v in obs_dict.items()]
    return np.concatenate(parts, axis=0)


class DMCWrapper:
    def __init__(self, domain: str, task: str, seed: int, action_repeat: int = 2):
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.action_repeat = int(action_repeat)
        self.env = suite.load(domain_name=domain, task_name=task, task_kwargs={"random": int(seed)})
        spec = self.env.action_spec()
        self.action_dim = int(spec.shape[0])
        self.action_low = spec.minimum.astype(np.float32)
        self.action_high = spec.maximum.astype(np.float32)
        self.action_limit = float(np.max(np.abs(self.action_high)))
        ts0 = self.env.reset()
        self.obs_dim = int(flatten_dmc_obs(ts0.observation).shape[0])
        self.control_hz = float(1.0 / (self.env.control_timestep() * self.action_repeat))
        self.max_steps = int(round(1000 / self.action_repeat))
        self._step_count = 0

    def reset(self) -> np.ndarray:
        ts = self.env.reset()
        self._step_count = 0
        return flatten_dmc_obs(ts.observation)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        a_env = np.clip(action, -1.0, 1.0).astype(np.float32)
        a_env = 0.5 * (self.action_high + self.action_low) + 0.5 * (self.action_high - self.action_low) * a_env
        total_r = 0.0
        done = False
        ts = None
        for _ in range(self.action_repeat):
            ts = self.env.step(a_env)
            total_r += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        self._step_count += 1
        if self._step_count >= self.max_steps:
            done = True
        return flatten_dmc_obs(ts.observation), total_r, done


class RunningObsNorm:
    """Welford running observation normalizer (identical across all 10 arms)."""

    def __init__(self, obs_dim: int, device: torch.device, clip_val: float = 10.0):
        self.obs_dim = int(obs_dim)
        self.device = device
        self.clip_val = float(clip_val)
        self.count = 0
        self.mean = np.zeros(obs_dim, dtype=np.float64)
        self.m2 = np.ones(obs_dim, dtype=np.float64)
        self._mean_t = torch.zeros(obs_dim, dtype=torch.float32, device=device)
        self._inv_std_t = torch.ones(obs_dim, dtype=torch.float32, device=device)
        self._dirty = False

    def update(self, obs: np.ndarray) -> None:
        x = obs.astype(np.float64)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        self._dirty = True

    def _sync(self) -> None:
        if self._dirty and self.count > 1:
            var = np.maximum(self.m2 / (self.count - 1), 1e-4)
            inv_std = 1.0 / np.sqrt(var)
            self._mean_t.copy_(torch.from_numpy(self.mean.astype(np.float32)))
            self._inv_std_t.copy_(torch.from_numpy(inv_std.astype(np.float32)))
            self._dirty = False

    def normalize_tensor(self, x: torch.Tensor) -> torch.Tensor:
        self._sync()
        return torch.clamp((x - self._mean_t) * self._inv_std_t, -self.clip_val, self.clip_val)


class RunningReturnScaler:
    """Shared SimbaV2-style running return std scaler (identical across all 10 arms)."""

    def __init__(self, gamma: float, g_max_bound: float = 8.0):
        self.gamma = float(gamma)
        self.g_max_bound = float(g_max_bound)
        self.ret = 0.0
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.max_abs_ret = 0.0

    def update(self, reward: float, done: bool) -> None:
        self.ret = self.ret * self.gamma + float(reward)
        self.count += 1
        delta = self.ret - self.mean
        self.mean += delta / self.count
        delta2 = self.ret - self.mean
        self.m2 += delta * delta2
        self.max_abs_ret = max(self.max_abs_ret, abs(self.ret))
        if done:
            self.ret = 0.0

    @property
    def sigma_G(self) -> float:
        std = math.sqrt(self.m2 / max(self.count - 1, 1)) if self.count > 1 else 1.0
        return float(max(std, self.max_abs_ret / self.g_max_bound, 1.0))


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, a: np.ndarray, r: float, sp: np.ndarray) -> None:
        self.obs[self.ptr] = s
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.next_obs[self.ptr] = sp
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(self.device),
            torch.from_numpy(self.act[idx]).to(self.device),
            torch.from_numpy(self.rew[idx]).to(self.device),
            torch.from_numpy(self.next_obs[idx]).to(self.device),
        )


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (512, 512)):
        super().__init__()
        self.trunk = build_mlp(obs_dim, hidden, 2 * act_dim)
        self.act_dim = act_dim

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.trunk(obs).chunk(2, dim=-1)
        return mean, torch.clamp(log_std, -5.0, 2.0)

    def _tanh_log_det(self, pre_tanh: torch.Tensor) -> torch.Tensor:
        # Numerically stable log(1 - tanh(u)^2) = 2*(log 2 - u - softplus(-2u))
        return 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        pre_tanh = mean + std * torch.randn_like(mean)
        action = torch.tanh(pre_tanh)
        # Joint log-prob strictly summed over action dims (G20)
        lp = -0.5 * (((pre_tanh - mean) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        lp = lp - self._tanh_log_det(pre_tanh)
        return action, lp.sum(dim=-1)

    def sample_multi(self, obs: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Single trunk forward for M fresh policy samples per state -> (B*M, da), (B, M)."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        mean_m = mean.unsqueeze(1).expand(-1, m, -1)
        std_m = std.unsqueeze(1).expand(-1, m, -1)
        log_std_m = log_std.unsqueeze(1).expand(-1, m, -1)
        pre_tanh = mean_m + std_m * torch.randn_like(mean_m)
        action = torch.tanh(pre_tanh)
        # Joint log-prob strictly summed over action dims (G20)
        lp = -0.5 * (((pre_tanh - mean_m) / (std_m + 1e-8)) ** 2 + 2.0 * log_std_m + math.log(2.0 * math.pi))
        lp = lp - self._tanh_log_det(pre_tanh)
        log_prob = lp.sum(dim=-1)  # (B, M)
        return action.reshape(-1, self.act_dim), log_prob

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs)
        return torch.tanh(mean)


def soft_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, op in zip(target.parameters(), online.parameters()):
            tp.mul_(1.0 - tau).add_(op, alpha=tau)


class SACAgent:
    """Unified SAC agent supporting all 10 patched arms with strict parity."""

    def __init__(
        self,
        arm: str,
        obs_dim: int,
        act_dim: int,
        gamma: float,
        lr: float,
        tau: float,
        device: torch.device,
        mc_samples_m: int = 4,
    ):
        self.arm = arm
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = float(gamma)
        self.one_minus_g = 1.0 - self.gamma
        self.tau = float(tau)
        self.device = device
        self.mc_samples_m = int(mc_samples_m)
        hidden = (512, 512)

        self.actor = SquashedGaussianActor(obs_dim, act_dim, hidden=hidden).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr, foreach=True)
        # Normalized-return calibrated initial temperature (shared across all 10 arms)
        self.log_alpha = torch.tensor(math.log(0.01), dtype=torch.float32, device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(act_dim)

        self.is_biscale = arm in BISCALE_ARMS
        self.support_q: nn.Module | None = None
        self.support_v: UniformHLGaussSupport | None = None
        self.support_a: nn.Module | None = None

        if arm == "Plain-MSE-SAC":
            self.critics = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 1) for _ in range(2)]).to(device)
            self.target_critics = copy.deepcopy(self.critics)
        elif arm == "Global-HLG-2C":
            self.support_q = UniformHLGaussSupport(-10.0, 10.0, num_bins=101, sigma_ratio=0.75).to(device)
            self.critics = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 101) for _ in range(2)]).to(device)
            self.target_critics = copy.deepcopy(self.critics)
        elif arm == "Global-HLG-3C-ParamMatched":
            self.support_q = UniformHLGaussSupport(-10.0, 10.0, num_bins=101, sigma_ratio=0.75).to(device)
            self.critics = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 101) for _ in range(3)]).to(device)
            self.target_critics = copy.deepcopy(self.critics)
        elif arm == "Veto1a-HLG-B501":
            self.support_q = UniformHLGaussSupport(-10.0, 10.0, num_bins=501, sigma_ratio=0.75).to(device)
            self.critics = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 501) for _ in range(2)]).to(device)
            self.target_critics = copy.deepcopy(self.critics)
        elif arm == "Veto1a-TwoHot-B501":
            self.support_q = TwoHotSupport(-10.0, 10.0, num_bins=501).to(device)
            self.critics = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 501) for _ in range(2)]).to(device)
            self.target_critics = copy.deepcopy(self.critics)
        elif arm == "DySEL-HLG":
            self.support_q = DySELHLGaussSupport(-10.0, 10.0, num_bins=101, sigma_ratio=0.75).to(device)
            self.critics = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 101) for _ in range(2)]).to(device)
            self.target_critics = copy.deepcopy(self.critics)
        elif arm in ("Veto1b-Scalar-DAU-MSE", "Veto1b-Scalar-DAU-Huber"):
            self.v_net = build_mlp(obs_dim, hidden, 1).to(device)
            self.v_target = copy.deepcopy(self.v_net)
            self.a_nets = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 1) for _ in range(2)]).to(device)
            self.a_targets = copy.deepcopy(self.a_nets)
        elif arm == "Ours-BS-DAC-UniformMicro":
            self.support_v = UniformHLGaussSupport(-10.0, 10.0, num_bins=101, sigma_ratio=0.75).to(device)
            self.support_a = UniformHLGaussSupport(-15.0, 15.0, num_bins=101, sigma_ratio=0.75).to(device)
            self.v_net = build_mlp(obs_dim, hidden, 101).to(device)
            self.v_target = copy.deepcopy(self.v_net)
            self.a_nets = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 101) for _ in range(2)]).to(device)
            self.a_targets = copy.deepcopy(self.a_nets)
        elif arm == "Ours-BS-DAC-Symlog":
            self.support_v = UniformHLGaussSupport(-10.0, 10.0, num_bins=101, sigma_ratio=0.75).to(device)
            self.support_a = SymlogGaussHermiteSupport(num_bins=101, u_max=3.5, tau_a=1.0, sigma_ratio=0.75).to(device)
            self.v_net = build_mlp(obs_dim, hidden, 101).to(device)
            self.v_target = copy.deepcopy(self.v_net)
            self.a_nets = nn.ModuleList([build_mlp(obs_dim + act_dim, hidden, 101) for _ in range(2)]).to(device)
            self.a_targets = copy.deepcopy(self.a_nets)
        else:
            raise ValueError(f"Unknown arm: {arm}")

        if not self.is_biscale:
            self.critic_params = list(self.critics.parameters())
            self.target_critic_params = list(self.target_critics.parameters())
        else:
            self.critic_params = list(self.v_net.parameters()) + list(self.a_nets.parameters())
            self.target_critic_params = list(self.v_target.parameters()) + list(self.a_targets.parameters())
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=lr, foreach=True)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp(min=1e-5, max=1.0)

    def _decode_q(self, net: nn.Module, sa: torch.Tensor) -> torch.Tensor:
        if self.arm == "Plain-MSE-SAC":
            return net(sa).squeeze(-1)
        assert self.support_q is not None
        return self.support_q.decode(net(sa))

    def _decode_a(self, net: nn.Module, sa: torch.Tensor) -> torch.Tensor:
        if self.arm in ("Veto1b-Scalar-DAU-MSE", "Veto1b-Scalar-DAU-Huber"):
            return net(sa).squeeze(-1)
        assert self.support_a is not None
        return self.support_a.decode(net(sa))

    def _decode_v(self, net: nn.Module, s: torch.Tensor) -> torch.Tensor:
        if self.arm in ("Veto1b-Scalar-DAU-MSE", "Veto1b-Scalar-DAU-Huber"):
            return net(s).squeeze(-1)
        assert self.support_v is not None
        return self.support_v.decode(net(s))

    def q_pair(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return twin pure-reward Q^pi estimates in normalized return units (exact parity across all 10 arms)."""
        sa = torch.cat([s, a], dim=-1)
        if not self.is_biscale:
            return self._decode_q(self.critics[0], sa), self._decode_q(self.critics[1], sa)
        v = self._decode_v(self.v_net, s)
        return (
            v + self.one_minus_g * self._decode_a(self.a_nets[0], sa),
            v + self.one_minus_g * self._decode_a(self.a_nets[1], sa),
        )

    def update(self, s: torch.Tensor, a: torch.Tensor, r_raw: torch.Tensor, sp: torch.Tensor, sigma_G: float, rng: np.random.Generator) -> None:
        r_bar = r_raw / float(sigma_G)
        alpha = self.alpha.detach()
        sa = torch.cat([s, a], dim=-1)

        # Pure-reward critic Bellman target (shared identically across all 10 arms; MaxEnt actor retains alpha*log_pi)
        if not self.is_biscale:
            with torch.no_grad():
                ap, _ = self.actor.sample(sp)
                sap = torch.cat([sp, ap], dim=-1)
                if self.arm == "Global-HLG-3C-ParamMatched":
                    idx2 = rng.choice(3, size=2, replace=False)
                    q_next = torch.minimum(
                        self._decode_q(self.target_critics[int(idx2[0])], sap),
                        self._decode_q(self.target_critics[int(idx2[1])], sap),
                    )
                else:
                    q_next = torch.minimum(
                        self._decode_q(self.target_critics[0], sap),
                        self._decode_q(self.target_critics[1], sap),
                    )
                y_q = r_bar + self.gamma * q_next
                if self.arm == "DySEL-HLG":
                    assert isinstance(self.support_q, DySELHLGaussSupport)
                    self.support_q.adapt_bounds(y_q)
            if self.arm == "Plain-MSE-SAC":
                loss_c = sum(F.mse_loss(c(sa).squeeze(-1), y_q) for c in self.critics)
            else:
                assert self.support_q is not None
                probs_q = self.support_q.project(y_q)
                loss_c = sum(self.support_q.loss_from_probs(c(sa), probs_q) for c in self.critics)
            self.critic_opt.zero_grad(set_to_none=True)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(self.critic_params, 10.0)
            self.critic_opt.step()
            soft_update_params(self.target_critic_params, self.critic_params, self.tau)
        else:
            # Pure-reward bi-scale Bellman: E_pi[y_a_hat] = 0 exactly with zero entropy offset/explosion
            with torch.no_grad():
                B = s.shape[0]
                M = self.mc_samples_m
                v_both = self._decode_v(self.v_target, torch.cat([s, sp], dim=0))
                v_s_bar, v_sp_bar = v_both[:B], v_both[B:]
                y_a_hat = (r_bar + self.gamma * v_sp_bar - v_s_bar) / self.one_minus_g

                a_tilde, _ = self.actor.sample_multi(s, M)
                s_rep = s.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)
                sa_tilde = torch.cat([s_rep, a_tilde], dim=-1)
                a_bar_pi = torch.minimum(
                    self._decode_a(self.a_targets[0], sa_tilde),
                    self._decode_a(self.a_targets[1], sa_tilde),
                ).reshape(B, M).mean(dim=1)
                a_bar_beh = torch.minimum(
                    self._decode_a(self.a_targets[0], sa),
                    self._decode_a(self.a_targets[1], sa),
                )
                # Shift-invariant, gamma-contractive off-policy Bellman macro target (DAU exact identity)
                y_v = r_bar + self.gamma * v_sp_bar + self.one_minus_g * (a_bar_pi - a_bar_beh)

            if self.arm == "Veto1b-Scalar-DAU-MSE":
                loss_v = F.mse_loss(self.v_net(s).squeeze(-1), y_v)
                loss_a = F.mse_loss(self.a_nets[0](sa).squeeze(-1), y_a_hat) + F.mse_loss(self.a_nets[1](sa).squeeze(-1), y_a_hat)
            elif self.arm == "Veto1b-Scalar-DAU-Huber":
                loss_v = F.mse_loss(self.v_net(s).squeeze(-1), y_v)
                loss_a = (
                    F.huber_loss(self.a_nets[0](sa).squeeze(-1), y_a_hat, delta=5.0)
                    + F.huber_loss(self.a_nets[1](sa).squeeze(-1), y_a_hat, delta=5.0)
                )
            else:
                assert self.support_v is not None and self.support_a is not None
                loss_v = self.support_v.loss(self.v_net(s), y_v)
                probs_a = self.support_a.project(y_a_hat)
                loss_a = self.support_a.loss_from_probs(self.a_nets[0](sa), probs_a) + self.support_a.loss_from_probs(self.a_nets[1](sa), probs_a)

            loss_c = loss_v + loss_a
            self.critic_opt.zero_grad(set_to_none=True)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(self.critic_params, 10.0)
            self.critic_opt.step()
            soft_update_params(self.target_critic_params, self.critic_params, self.tau)

        # Actor & temperature update
        for p in self.critic_params:
            p.requires_grad_(False)
        a_pi, logp_pi = self.actor.sample(s)
        sa_pi = torch.cat([s, a_pi], dim=-1)
        if not self.is_biscale:
            if self.arm == "Global-HLG-3C-ParamMatched":
                idx2 = rng.choice(3, size=2, replace=False)
                q_pi = torch.minimum(
                    self._decode_q(self.critics[int(idx2[0])], sa_pi),
                    self._decode_q(self.critics[int(idx2[1])], sa_pi),
                )
            else:
                q_pi = torch.minimum(
                    self._decode_q(self.critics[0], sa_pi),
                    self._decode_q(self.critics[1], sa_pi),
                )
            loss_pi = (alpha * logp_pi - q_pi).mean()
        else:
            a_pi_min = torch.minimum(self._decode_a(self.a_nets[0], sa_pi), self._decode_a(self.a_nets[1], sa_pi))
            loss_pi = (alpha * logp_pi - self.one_minus_g * a_pi_min).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()
        for p in self.critic_params:
            p.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp_pi.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()


def evaluate_and_probe(
    agent: SACAgent,
    obs_norm: RunningObsNorm,
    domain: str,
    task: str,
    action_repeat: int,
    gamma: float,
    sigma_G: float,
    eval_episodes: int,
    buf: ReplayBuffer,
    rng: np.random.Generator,
    eval_seed_base: int = 50000,
) -> dict[str, Any]:
    returns: list[float] = []
    mc_q_errs: list[float] = []

    for ep in range(eval_episodes):
        env = DMCWrapper(domain, task, seed=eval_seed_base + ep, action_repeat=action_repeat)
        obs = env.reset()
        ep_ret = 0.0
        mc_disc = 0.0
        g_pow = 1.0
        s0_t = obs_norm.normalize_tensor(torch.from_numpy(obs).unsqueeze(0).to(agent.device))
        with torch.no_grad():
            a0_t = agent.actor.act_deterministic(s0_t)
            q1_0, q2_0 = agent.q_pair(s0_t, a0_t)
            q0_pred = float(0.5 * (q1_0 + q2_0).item()) * sigma_G
        done = False
        while not done:
            s_t = obs_norm.normalize_tensor(torch.from_numpy(obs).unsqueeze(0).to(agent.device))
            a_np = agent.actor.act_deterministic(s_t).squeeze(0).cpu().numpy()
            obs, r, done = env.step(a_np)
            ep_ret += r
            mc_disc += g_pow * r
            g_pow *= gamma
        returns.append(ep_ret)
        mc_q_errs.append(abs(q0_pred - mc_disc))

    n_probe = min(128, buf.size)
    s_raw, _, _, _ = buf.sample(n_probe, rng)
    s_b = obs_norm.normalize_tensor(s_raw)
    with torch.no_grad():
        a_b, _ = agent.actor.sample(s_b)
    a_req = a_b.detach().clone().requires_grad_(True)
    q1, q2 = agent.q_pair(s_b, a_req)
    g1 = torch.autograd.grad(q1.sum(), a_req, retain_graph=True)[0]
    g2 = torch.autograd.grad(q2.sum(), a_req, retain_graph=False)[0]
    cos_12 = F.cosine_similarity(g1, g2, dim=-1).mean().item()
    grad_norm = (0.5 * (g1.norm(dim=-1) + g2.norm(dim=-1)) * sigma_G).mean().item()

    with torch.no_grad():
        s_rep = s_b.unsqueeze(1).expand(n_probe, 8, -1).reshape(n_probe * 8, -1)
        a_rep, _ = agent.actor.sample(s_rep)
        q1_r, q2_r = agent.q_pair(s_rep, a_rep)
        q_mat = (0.5 * (q1_r + q2_r) * sigma_G).reshape(n_probe, 8)
        v_est = q_mat.mean(dim=1)
        a_mat = q_mat - v_est.unsqueeze(1)
        rho_av = float(a_mat.var(dim=1).mean().item() / max(v_est.var().item(), 1e-8))

    extra: dict[str, Any] = {}
    if agent.arm == "Ours-BS-DAC-Symlog" and isinstance(agent.support_a, SymlogGaussHermiteSupport):
        with torch.no_grad():
            sa_p = torch.cat([s_b, a_b], dim=-1)
            extra["tail_probe"] = agent.support_a.tail_gradient_probe(agent.a_nets[0](sa_p), tail_thresh=20.0)
            extra["sigma_v_over_a"] = float(agent.support_v.sigma.item() / max(agent.support_a.core_sigma * agent.one_minus_g, 1e-12))
    elif agent.arm == "Ours-BS-DAC-UniformMicro" and isinstance(agent.support_a, UniformHLGaussSupport):
        extra["sigma_v_over_a"] = float(agent.support_v.sigma.item() / max(agent.support_a.sigma.item() * agent.one_minus_g, 1e-12))

    return {
        "eval_return_mean": float(np.mean(returns)),
        "eval_return_std": float(np.std(returns)),
        "mc_q_grounding_mae": float(np.mean(mc_q_errs)),
        "twin_action_grad_cosine": float(cos_12),
        "action_grad_l2_norm": float(grad_norm),
        "empirical_rho_av": rho_av,
        "sigma_G": float(sigma_G),
        "alpha": float(agent.alpha.item()),
        **extra,
    }


def run_single(
    domain: str,
    task: str,
    action_repeat: int,
    gamma: float,
    seed: int,
    arm: str,
    train_steps: int,
    utd: int,
    eval_every: int,
    eval_episodes: int,
    learning_starts: int,
    batch_size: int,
    lr: float,
    tau: float,
    buffer_cap: int,
    out_path: str,
) -> dict[str, Any]:
    fp32_info = enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    env = DMCWrapper(domain, task, seed=seed, action_repeat=action_repeat)
    agent = SACAgent(arm, env.obs_dim, env.action_dim, gamma, lr, tau, device)
    obs_norm = RunningObsNorm(env.obs_dim, device)
    buf = ReplayBuffer(env.obs_dim, env.action_dim, buffer_cap, device)
    scaler = RunningReturnScaler(gamma=gamma)

    obs = env.reset()
    obs_norm.update(obs)
    t0 = time.perf_counter()
    eval_curve: list[dict[str, Any]] = []

    for step in range(1, train_steps + 1):
        if step <= learning_starts:
            action = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
        else:
            with torch.no_grad():
                s_t = obs_norm.normalize_tensor(torch.from_numpy(obs).unsqueeze(0).to(device))
                a_t, _ = agent.actor.sample(s_t)
                action = a_t.squeeze(0).cpu().numpy()

        next_obs, rew, done = env.step(action)
        buf.add(obs, action, rew, next_obs)
        obs_norm.update(next_obs)
        scaler.update(rew, done)
        if done:
            obs = env.reset()
            obs_norm.update(obs)
        else:
            obs = next_obs

        if step >= learning_starts and buf.size >= batch_size:
            sig = scaler.sigma_G
            for _ in range(utd):
                sb_raw, ab, rb, spb_raw = buf.sample(batch_size, rng)
                sb = obs_norm.normalize_tensor(sb_raw)
                spb = obs_norm.normalize_tensor(spb_raw)
                agent.update(sb, ab, rb, spb, sig, rng)

        if step % eval_every == 0 or step == train_steps:
            elapsed = time.perf_counter() - t0
            metrics = evaluate_and_probe(
                agent, obs_norm, domain, task, action_repeat, gamma, scaler.sigma_G, eval_episodes, buf, rng
            )
            metrics["env_step"] = step
            metrics["wall_sec"] = float(elapsed)
            metrics["steps_per_sec"] = float(step / max(elapsed, 1e-6))
            eval_curve.append(metrics)
            print(
                f"[{domain}-{task} ar={action_repeat} g={gamma} s={seed} {arm:<26s}] step={step:6d} "
                f"ret={metrics['eval_return_mean']:6.1f} cos12={metrics['twin_action_grad_cosine']:.3f} "
                f"mc_mae={metrics['mc_q_grounding_mae']:5.1f} sps={metrics['steps_per_sec']:.0f}",
                flush=True,
            )

    total_wall = float(time.perf_counter() - t0)
    final_ret = float(eval_curve[-1]["eval_return_mean"]) if eval_curve else 0.0
    auc_ret = float(np.mean([e["eval_return_mean"] for e in eval_curve])) if eval_curve else 0.0

    result = {
        "task": f"{domain}-{task}",
        "action_repeat": action_repeat,
        "gamma": gamma,
        "regime": f"g{gamma:.3f}_ar{action_repeat}",
        "seed": seed,
        "arm": arm,
        "precision": fp32_info,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "env_meta": {
            "obs_dim": env.obs_dim,
            "action_dim": env.action_dim,
            "max_steps": env.max_steps,
            "action_limit": env.action_limit,
            "control_hz": env.control_hz,
        },
        "critic_param_count": int(sum(p.numel() for p in agent.critic_params)),
        "final_eval_return": final_ret,
        "auc_eval_return": auc_ret,
        "final_mc_q_grounding_mae": float(eval_curve[-1]["mc_q_grounding_mae"]) if eval_curve else 0.0,
        "final_twin_grad_cosine": float(eval_curve[-1]["twin_action_grad_cosine"]) if eval_curve else 0.0,
        "final_rho_av": float(eval_curve[-1]["empirical_rho_av"]) if eval_curve else 0.0,
        "steps_per_sec": float(train_steps / max(total_wall, 1e-6)),
        "total_wall_sec": total_wall,
        "eval_curve": eval_curve,
    }
    atomic_write_json(out_path, result)
    return result


def run_preflight_and_timing(out_path: str, timing_steps: int = 3000) -> dict[str, Any]:
    fp32_info = enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_rep = assert_mean_preservation(SymlogGaussHermiteSupport(u_max=3.5).to(device), atol=1e-5)

    parity_by_slice: dict[str, Any] = {}
    t0_by_slice: dict[str, Any] = {}
    for domain, task in (("humanoid", "walk"), ("dog", "trot")):
        for ar in (2, 1):
            key = f"{domain}-{task}_ar{ar}"
            cfgs = {}
            t0_obs = {}
            for arm in ALL_ARMS:
                e = DMCWrapper(domain, task, seed=101, action_repeat=ar)
                t0_obs[arm] = e.reset()
                cfgs[arm] = {
                    "action_dim": e.action_dim,
                    "obs_dim": e.obs_dim,
                    "max_steps": e.max_steps,
                    "action_limit": e.action_limit,
                    "control_hz": e.control_hz,
                }
            parity_by_slice[key] = assert_arm_parity(cfgs)
            t0_by_slice[key] = assert_zero_t0_leakage(t0_obs, atol=1e-6)

    timing: dict[str, Any] = {}
    for arm in ALL_ARMS:
        t0 = time.perf_counter()
        rng = np.random.default_rng(101)
        env = DMCWrapper("humanoid", "walk", seed=101, action_repeat=1)
        agent = SACAgent(arm, env.obs_dim, env.action_dim, 0.995, 3e-4, 0.005, device)
        obs_norm = RunningObsNorm(env.obs_dim, device)
        buf = ReplayBuffer(env.obs_dim, env.action_dim, 20000, device)
        scaler = RunningReturnScaler(gamma=0.995)
        obs = env.reset()
        obs_norm.update(obs)
        for step in range(1, timing_steps + 1):
            a = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
            nobs, r, done = env.step(a)
            buf.add(obs, a, r, nobs)
            obs_norm.update(nobs)
            scaler.update(r, done)
            obs = env.reset() if done else nobs
            if step >= 512:
                for _ in range(2):
                    sb_raw, ab, rb, spb_raw = buf.sample(256, rng)
                    agent.update(obs_norm.normalize_tensor(sb_raw), ab, rb, obs_norm.normalize_tensor(spb_raw), scaler.sigma_G, rng)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = float(time.perf_counter() - t0)
        timing[arm] = {
            "wall_sec": dt,
            "steps_per_sec": float(timing_steps / max(dt, 1e-6)),
            "critic_param_count": int(sum(p.numel() for p in agent.critic_params)),
        }

    base_dt = timing["Global-HLG-2C"]["wall_sec"]
    for arm in ALL_ARMS:
        timing[arm]["wall_ratio_vs_global_2c"] = float(timing[arm]["wall_sec"] / max(base_dt, 1e-6))

    payload = {
        "precision": fp32_info,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "mean_preservation": mp_rep,
        "arm_parity": parity_by_slice,
        "zero_t0_leakage": t0_by_slice,
        "isolated_timing_humanoid_walk_ar1": timing,
    }
    atomic_write_json(out_path, payload)
    print(
        f"[Preflight+Timing DONE] Symlog={timing['Ours-BS-DAC-Symlog']['wall_ratio_vs_global_2c']:.3f}x "
        f"Uniform={timing['Ours-BS-DAC-UniformMicro']['wall_ratio_vs_global_2c']:.3f}x",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("preflight", "run"), required=True)
    ap.add_argument("--domain", type=str, default="humanoid")
    ap.add_argument("--task", type=str, default="walk")
    ap.add_argument("--action-repeat", type=int, default=1)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--arm", type=str, default="Ours-BS-DAC-Symlog")
    ap.add_argument("--train-steps", type=int, default=500000)
    ap.add_argument("--utd", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=50000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--learning-starts", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--buffer-cap", type=int, default=500000)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    if args.mode == "preflight":
        run_preflight_and_timing(args.out)
    else:
        run_single(
            domain=args.domain,
            task=args.task,
            action_repeat=args.action_repeat,
            gamma=args.gamma,
            seed=args.seed,
            arm=args.arm,
            train_steps=args.train_steps,
            utd=args.utd,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            lr=args.lr,
            tau=args.tau,
            buffer_cap=args.buffer_cap,
            out_path=args.out,
        )


if __name__ == "__main__":
    main()
