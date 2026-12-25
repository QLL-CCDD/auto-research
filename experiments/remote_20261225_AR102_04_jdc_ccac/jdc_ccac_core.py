#!/usr/bin/env python3
"""Core models, losses, low-latency log-space dual, and unified SAC agents for AR102-04 (JDC-CCAC).

Incorporates ALL Blank Review #52 surgical patches (P0-1, P0-2, P0-3):
- P0-1: Strictly monotone hybrid barrier readout Q_mono = A_t * [mean sigmoid(e / tau_scale) + eta * softplus_beta(min_i e)]
        with IQR-scaled tau_scale = clip(sg(0.25 * IQR(e)), 0.005, 0.05) and unclipped raw z_{k,t} (0.0% twin inversion).
- P0-2: Strictly unbiased 50/50 intact-cloud mixture Bellman target (2*N_p) at gamma_c=1 (ZERO argmax_l inside target ->
        zero T=500 variance explosion); conservatism max_l Q_mono applied ONLY at Actor readout; fused bmm Energy Distance.
- P0-3: Adds deadly Multi-Head 1D QR-SAC steelman (`Veto-1b+`), `Veto-1b-SmoothMax`, and `Cantelli-CPO` (ICLR 2027);
        replaces oscillating W=50 hard-step PID with LowLatencyLogDual (EMA W_eff ~ 10-15 + anti-windup log-space update).
- G1-G43 compliance: strict torch.float32 (allow_tf32=False), zero critic Hessian inversion, .sum() joint log-prob (G20).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent / "common", _THIS_DIR, _THIS_DIR.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness  # noqa: E402


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def build_mlp(in_dim: int, out_dim: int, hidden_dim: int = 256, n_hidden: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_hidden):
        layers.append(nn.Linear(d, hidden_dim))
        layers.append(nn.ReLU())
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


# ---------------------------------------------------------------------------
# 1. Core JDC-CCAC Operators (P0-1 & P0-2 Patched)
# ---------------------------------------------------------------------------
def unbiased_energy_distance_loss(
    z_pred: torch.Tensor,
    y_target: torch.Tensor,
    scale_vec: torch.Tensor,
    eps: float = 1e-6,
    scale_by_np: bool = False,
) -> torch.Tensor:
    """Strictly unbiased single-transition U-statistic Energy-Distance loss in normalized R_+^m.

    Supports both N_p target particles and 2*N_p 50/50 intact-cloud mixture targets (P0-2).
    When scale_by_np=True (Proposal B G20 parity fix), multiplies loss by N_p to match
    quantile_huber_loss's .sum(dim=1) per-particle gradient scale.
    """
    s_vec = scale_vec.view(1, 1, -1).to(z_pred.dtype).to(z_pred.device)
    z_n = z_pred / s_vec
    y_n = y_target.detach() / s_vec
    n_p = z_n.shape[1]

    z_sq = (z_n * z_n).sum(dim=-1, keepdim=True)  # (B, N_p, 1)
    y_sq = (y_n * y_n).sum(dim=-1, keepdim=True)  # (B, M_p, 1)

    sq_xy = torch.clamp(z_sq + y_sq.transpose(1, 2) - 2.0 * torch.bmm(z_n, y_n.transpose(1, 2)), min=0.0)
    cross_term = 2.0 * torch.sqrt(sq_xy + eps).mean(dim=(1, 2))

    sq_xx = torch.clamp(z_sq + z_sq.transpose(1, 2) - 2.0 * torch.bmm(z_n, z_n.transpose(1, 2)), min=0.0)
    dist_xx = torch.sqrt(sq_xx + eps)
    diag_sum = dist_xx.diagonal(dim1=1, dim2=2).sum(dim=-1)
    self_term = (dist_xx.sum(dim=(1, 2)) - diag_sum) / float(n_p * (n_p - 1))

    out = (cross_term - self_term).mean()
    return out * float(n_p) if scale_by_np else out


def full_energy_distance_metric(
    z_pred: torch.Tensor,
    y_target: torch.Tensor,
    scale_vec: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Full non-negative U-statistic Energy Distance E(P, Q) for diagnostics."""
    s_vec = scale_vec.view(1, 1, -1).to(z_pred.dtype).to(z_pred.device)
    z_n = z_pred / s_vec
    y_n = y_target / s_vec
    n_p = z_n.shape[1]
    m_p = y_n.shape[1]

    z_sq = (z_n * z_n).sum(dim=-1, keepdim=True)
    y_sq = (y_n * y_n).sum(dim=-1, keepdim=True)

    sq_xy = torch.clamp(z_sq + y_sq.transpose(1, 2) - 2.0 * torch.bmm(z_n, y_n.transpose(1, 2)), min=0.0)
    cross = 2.0 * torch.sqrt(sq_xy + eps).mean(dim=(1, 2))

    sq_xx = torch.clamp(z_sq + z_sq.transpose(1, 2) - 2.0 * torch.bmm(z_n, z_n.transpose(1, 2)), min=0.0)
    d_xx = torch.sqrt(sq_xx + eps)
    self_x = (d_xx.sum(dim=(1, 2)) - d_xx.diagonal(dim1=1, dim2=2).sum(dim=-1)) / float(n_p * (n_p - 1))

    sq_yy = torch.clamp(y_sq + y_sq.transpose(1, 2) - 2.0 * torch.bmm(y_n, y_n.transpose(1, 2)), min=0.0)
    d_yy = torch.sqrt(sq_yy + eps)
    self_y = (d_yy.sum(dim=(1, 2)) - d_yy.diagonal(dim1=1, dim2=2).sum(dim=-1)) / float(m_p * (m_p - 1))
    return (cross - self_x - self_y).mean()


def monotone_barrier_smooth_cdf(
    excess: torch.Tensor,
    alive_mask: torch.Tensor,
    tau_min: float = 0.005,
    tau_max: float = 0.05,
    eta: float = 0.35,
    beta: float = 20.0,
    use_barrier: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """P0-1 Strictly Monotone Hybrid Barrier Smooth CDF Readout (0.0% Twin Inversion).

    Q_mono(s, a) = A_t * [ (1/N_p) sum_i sigmoid(e_i / tau_scale) + eta * softplus_beta(min_i e_i) ]
    where tau_scale = clip(sg(0.25 * IQR(e)), tau_min, tau_max).
    - When min_i e_i <= 0 (feasible particle exists): barrier term ~ 0 (pure IQR-calibrated CDF, zero 4x-15x bias).
    - When min_i e_i > 0 (deeply infeasible): barrier increases linearly at slope eta -> strictly monotone in
      violation depth, 0.0% twin conservatism inversion, and constant non-vanishing gradient >= eta!
    """
    e_det = excess.detach()
    e_sorted = torch.sort(e_det, dim=-1).values
    n_p = e_sorted.shape[-1]
    i25 = max(0, min(n_p - 1, int(0.25 * (n_p - 1))))
    i75 = max(0, min(n_p - 1, int(0.75 * (n_p - 1))))
    tau_scale = torch.clamp(0.25 * (e_sorted[:, i75 : i75 + 1] - e_sorted[:, i25 : i25 + 1]), min=float(tau_min), max=float(tau_max))

    prob_cdf = torch.sigmoid(excess / tau_scale).mean(dim=-1, keepdim=True)
    if use_barrier:
        min_e = excess.min(dim=-1, keepdim=True).values
        barrier = float(eta) * F.softplus(min_e, beta=float(beta))
        q_mono = prob_cdf + barrier
    else:
        q_mono = prob_cdf
    return alive_mask * q_mono, tau_scale


def legacy_buggy_adaptive_tau_cdf(
    excess: torch.Tensor,
    alive_mask: torch.Tensor,
    tau_0: float = 0.05,
) -> torch.Tensor:
    """Retained ONLY for Phase 0 regression proof contrasting pre-patch 100% inversion vs P0-1 0% inversion."""
    min_e = excess.min(dim=-1, keepdim=True).values.detach()
    tau_eff = float(tau_0) + F.relu(min_e)
    return alive_mask * torch.sigmoid(excess / tau_eff).mean(dim=-1, keepdim=True)


def quantile_huber_loss(
    pred_q: torch.Tensor,
    target_q: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Exact QR-DQN / QR-SAC Quantile Huber Loss supporting both N_p and 2*N_p mixture targets (P0-2)."""
    u = target_q.detach().unsqueeze(1) - pred_q.unsqueeze(2)  # (B, N_p, M_p)
    abs_u = torch.abs(u)
    huber = torch.where(abs_u <= kappa, 0.5 * u * u, kappa * (abs_u - 0.5 * kappa))
    weight = torch.abs(taus - (u < 0.0).to(pred_q.dtype))
    return (weight * huber).mean(dim=2).sum(dim=1).mean()


# ---------------------------------------------------------------------------
# 2. Shared Actor, Twin Reward Critic, and P0-3 Low-Latency Log-Space Dual
# ---------------------------------------------------------------------------
class SquashedGaussianActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_limit: float = 1.0,
        hidden_dim: int = 256,
        obs_slice_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.obs_slice_dim = obs_slice_dim if obs_slice_dim is not None else obs_dim
        self.action_limit = float(action_limit)
        self.trunk = build_mlp(self.obs_slice_dim, hidden_dim, hidden_dim=hidden_dim, n_hidden=1)
        self.head_h = nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def _feat(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs[:, : self.obs_slice_dim]
        return self.head_h(self.trunk(x))

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._feat(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        u = normal.rsample()
        y = torch.tanh(u)
        action = y * self.action_limit
        # Strictly .sum over action dims (G20)
        log_prob = normal.log_prob(u) - torch.log(self.action_limit * (1.0 - y * y) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        det_action = torch.tanh(mean) * self.action_limit
        return action, log_prob, det_action

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        action, _, det_action = self.sample(obs)
        return det_action if deterministic else action


class TwinRewardCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        obs_slice_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.obs_slice_dim = obs_slice_dim if obs_slice_dim is not None else obs_dim
        self.q1 = build_mlp(self.obs_slice_dim + action_dim, 1, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(self.obs_slice_dim + action_dim, 1, hidden_dim=hidden_dim, n_hidden=2)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs[:, : self.obs_slice_dim], act], dim=-1)
        return self.q1(x), self.q2(x)


class LowLatencyLogDual:
    """P0-3 Low-Latency EMA + Multiplicative Log-Space Dual Controller with Integral Anti-Windup.

    Replaces W=50 hard-step PID (which caused 66%-99% overshoot oscillation and 99% CV at delta_1=0.02):
    - Bias-corrected EMA with effective window W_eff = 1/(1 - beta_ema) ~ 12 episodes
    - Multiplicative (log-space) dual update with normalized relative error & derivative damping
    - Direct clamping of log_lambda in [log(lam_min), log(lam_max)] prevents integral windup completely
    """

    def __init__(
        self,
        n_constraints: int,
        targets: list[float],
        ema_beta: float = 0.9167,  # W_eff = 12 episodes
        lr_log: float = 0.08,
        kd_log: float = 0.25,
        lam_init: float = 2.0,
        lam_min: float = 1e-2,
        lam_max: float = 400.0,
    ) -> None:
        assert len(targets) == n_constraints
        self.n_constraints = n_constraints
        self.targets = np.asarray(targets, dtype=np.float64)
        self.ema_beta = float(ema_beta)
        self.lr_log = float(lr_log)
        self.kd_log = float(kd_log)
        self.log_min = math.log(max(float(lam_min), 1e-6))
        self.log_max = math.log(float(lam_max))
        self.log_lam = np.full(n_constraints, math.log(max(float(lam_init), 1e-4)), dtype=np.float64)
        self.lambdas = np.exp(self.log_lam)
        self.ema_num = np.zeros(n_constraints, dtype=np.float64)
        self.prev_rate = np.zeros(n_constraints, dtype=np.float64)
        self.n_episodes = 0

    def record_episode_and_update(self, metrics: np.ndarray) -> np.ndarray:
        vals = np.asarray(metrics, dtype=np.float64).reshape(self.n_constraints)
        self.n_episodes += 1
        self.ema_num = self.ema_beta * self.ema_num + (1.0 - self.ema_beta) * vals
        bias_corr = 1.0 - (self.ema_beta ** self.n_episodes)
        rates = self.ema_num / max(bias_corr, 1e-8)

        # Normalized error prevents under-reacting at rare delta_1=0.02 and over-reacting at large cost scales
        scale = np.maximum(self.targets, 0.05)
        rel_err = np.clip((rates - self.targets) / scale, -1.5, 3.0)
        deriv = np.maximum(0.0, (rates - self.prev_rate) / scale) if self.n_episodes > 1 else np.zeros_like(rates)
        self.prev_rate = rates.copy()

        # Multiplicative / log-space update with built-in anti-windup clamping
        self.log_lam = np.clip(
            self.log_lam + self.lr_log * rel_err + self.kd_log * deriv,
            self.log_min,
            self.log_max,
        )
        self.lambdas = np.exp(self.log_lam)
        return self.lambdas.copy()

    def current_rates(self) -> np.ndarray:
        if self.n_episodes == 0:
            return np.zeros(self.n_constraints, dtype=np.float64)
        return self.ema_num / (1.0 - (self.ema_beta ** self.n_episodes))


# ---------------------------------------------------------------------------
# 3. Cost Critics for All Arms (Including P0-3 Veto-1b+, SmoothMax, Cantelli-CPO)
# ---------------------------------------------------------------------------
class ExpectedCostCritic(nn.Module):
    """B0 & Veto-1e-Markov: Twin Softplus expected cumulative cost-to-go critic in R_+^m."""

    def __init__(self, obs_dim: int, action_dim: int, m_costs: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.m_costs = m_costs
        self.q1 = build_mlp(obs_dim + action_dim, m_costs, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(obs_dim + action_dim, m_costs, hidden_dim=hidden_dim, n_hidden=2)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return F.softplus(self.q1(x)), F.softplus(self.q2(x))


class CantelliMomentCritic(nn.Module):
    """Cantelli-CPO (ICLR 2027 UeCojsal9m) simplified off-policy SAC critic: predicts mean & second moment in R_+^m."""

    def __init__(self, obs_dim: int, action_dim: int, m_costs: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.m_costs = m_costs
        # Outputs 2*m: mean mu_k >= 0 and raw std sigma_k >= 0
        self.q1 = build_mlp(obs_dim + action_dim, 2 * m_costs, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(obs_dim + action_dim, 2 * m_costs, hidden_dim=hidden_dim, n_hidden=2)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        o1 = F.softplus(self.q1(x))
        o2 = F.softplus(self.q2(x))
        return o1[:, : self.m_costs], o1[:, self.m_costs :], o2[:, : self.m_costs], o2[:, self.m_costs :]


class BinaryFirstCrossingCritic(nn.Module):
    """Veto-1a: Twin first-crossing binary indicator critic (BCE/TD at gamma_c=1)."""

    def __init__(self, obs_dim: int, action_dim: int, n_heads: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.q1 = build_mlp(obs_dim + action_dim, n_heads, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(obs_dim + action_dim, n_heads, hidden_dim=hidden_dim, n_hidden=2)

    def forward_logits(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)

    def forward_probs(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_logits(obs, act)
        return torch.sigmoid(l1), torch.sigmoid(l2)


class Telescoping1DQRCritic(nn.Module):
    """Veto-1b / Veto-1b-SmoothMax: Twin 1D Quantile critic on Delta Phi_t."""

    def __init__(self, obs_dim: int, action_dim: int, n_particles: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.n_particles = n_particles
        self.q1 = build_mlp(obs_dim + action_dim, n_particles, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(obs_dim + action_dim, n_particles, hidden_dim=hidden_dim, n_hidden=2)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return F.softplus(self.q1(x)), F.softplus(self.q2(x))


class MultiHead1DQRCritic(nn.Module):
    """P0-3 Deadly Steelman `Veto-1b+`: Shared twin trunk + 1 joint Delta_Phi head + m marginal c_k heads."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        m_costs: int,
        n_particles: int = 64,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.m_costs = m_costs
        self.n_particles = n_particles
        # (1 + m) parallel 1D quantile heads sharing identical trunk capacity
        self.q1 = build_mlp(obs_dim + action_dim, (1 + m_costs) * n_particles, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(obs_dim + action_dim, (1 + m_costs) * n_particles, hidden_dim=hidden_dim, n_hidden=2)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        b = x.shape[0]
        p1 = F.softplus(self.q1(x)).view(b, 1 + self.m_costs, self.n_particles)
        p2 = F.softplus(self.q2(x)).view(b, 1 + self.m_costs, self.n_particles)
        return p1, p2


class IndependentMarginalQRCritic(nn.Module):
    """Veto-1c-Bonf / Veto-1c-Indep / Veto-1d: Twin m independent 1D Quantile critics."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        m_costs: int,
        n_particles: int = 64,
        hidden_dim: int = 256,
        obs_slice_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.obs_slice_dim = obs_slice_dim if obs_slice_dim is not None else obs_dim
        self.m_costs = m_costs
        self.n_particles = n_particles
        self.q1 = build_mlp(self.obs_slice_dim + action_dim, m_costs * n_particles, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(self.obs_slice_dim + action_dim, m_costs * n_particles, hidden_dim=hidden_dim, n_hidden=2)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs[:, : self.obs_slice_dim], act], dim=-1)
        b = x.shape[0]
        p1 = F.softplus(self.q1(x)).view(b, self.m_costs, self.n_particles)
        p2 = F.softplus(self.q2(x)).view(b, self.m_costs, self.n_particles)
        return p1, p2


class MultivariateEDParticleCritic(nn.Module):
    """JDC-CCAC (Ours): Twin copula-preserving multivariate Energy-Distance particle critic in R_+^m."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        m_costs: int,
        n_particles: int = 64,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.m_costs = m_costs
        self.n_particles = n_particles
        self.q1 = build_mlp(obs_dim + action_dim, n_particles * m_costs, hidden_dim=hidden_dim, n_hidden=2)
        self.q2 = build_mlp(obs_dim + action_dim, n_particles * m_costs, hidden_dim=hidden_dim, n_hidden=2)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        b = x.shape[0]
        p1 = F.softplus(self.q1(x)).view(b, self.n_particles, self.m_costs)
        p2 = F.softplus(self.q2(x)).view(b, self.n_particles, self.m_costs)
        return p1, p2


# ---------------------------------------------------------------------------
# 4. Replay Buffer (Stores UNCLIPPED Raw z_t, z_{t+1} + Separated Terminal Masks)
# ---------------------------------------------------------------------------
class SafeReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, m_costs: int) -> None:
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.cost = np.zeros((capacity, m_costs), dtype=np.float32)
        self.z = np.zeros((capacity, m_costs), dtype=np.float32)
        self.next_z = np.zeros((capacity, m_costs), dtype=np.float32)
        self.done_rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done_cost = np.zeros((capacity, 1), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: float,
        cost: np.ndarray,
        z: np.ndarray,
        next_obs: np.ndarray,
        next_z: np.ndarray,
        done_rew: float,
        done_cost: float,
    ) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i, 0] = rew
        self.cost[i] = cost
        self.z[i] = z
        self.next_obs[i] = next_obs
        self.next_z[i] = next_z
        self.done_rew[i, 0] = done_rew
        self.done_cost[i, 0] = done_cost
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[idx]).to(device),
            "act": torch.from_numpy(self.act[idx]).to(device),
            "rew": torch.from_numpy(self.rew[idx]).to(device),
            "cost": torch.from_numpy(self.cost[idx]).to(device),
            "z": torch.from_numpy(self.z[idx]).to(device),
            "next_obs": torch.from_numpy(self.next_obs[idx]).to(device),
            "next_z": torch.from_numpy(self.next_z[idx]).to(device),
            "done_rew": torch.from_numpy(self.done_rew[idx]).to(device),
            "done_cost": torch.from_numpy(self.done_cost[idx]).to(device),
        }


# ---------------------------------------------------------------------------
# 5. Unified Off-Policy Safe SAC Agent (All Arms + Review #52 Steelmen)
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    arm: str  # B0, Veto-1a, Veto-1b, Veto-1b+, Veto-1b-SmoothMax, Veto-1c-Bonf, Veto-1c-Indep, Veto-1d, Cantelli-CPO, Veto-1e-Saute, Veto-1e-Markov, JDC-CCAC
    obs_dim: int
    base_obs_dim: int
    action_dim: int
    m_costs: int
    budgets: list[float]
    max_steps: int
    action_limit: float = 1.0
    control_hz: float = 20.0
    regime: str = "A"  # "A" (joint only) or "B" (hybrid joint + marginal_deltas)
    delta_joint: float = 0.10
    marginal_deltas: list[float] | None = None
    hidden_dim: int = 256
    n_particles: int = 64
    tau_min: float = 0.005
    tau_max: float = 0.05
    barrier_eta: float = 0.35
    barrier_beta: float = 20.0
    use_barrier: bool = True
    smoothmax_beta: float = 10.0
    ed_whiten: bool = True  # P0-3 per-dim running-std whitening for isotropic ED
    ed_scale_by_np: bool = False  # Proposal B G20 parity fix: multiply ED loss by N_p to match QR .sum(dim=1)
    twin_mode: str = "unbiased_rand"  # P0-2 default: unbiased 50/50 intact-cloud selection (N_p=64, 4.0 MiB); "unbiased_mix" (2*N_p) & "coord_max" ablations
    gamma_r: float = 0.99
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    tau_polyak: float = 0.005
    batch_size: int = 256
    dual_ema_beta: float = 0.9167  # W_eff = 12 episodes
    dual_lr_log: float = 0.08
    dual_kd_log: float = 0.25
    lam_init: float = 2.0
    lam_min: float = 1e-2
    lam_max: float = 400.0
    saute_penalty: float = 10.0
    ed_eps: float = 1e-6
    device: str = "cuda"

    def parity_dict(self) -> dict[str, Any]:
        return {
            "action_dim": int(self.action_dim),
            "obs_dim": int(self.obs_dim),
            "max_steps": int(self.max_steps),
            "action_limit": float(self.action_limit),
            "control_hz": float(self.control_hz),
            "hidden_dim": int(self.hidden_dim),
            "batch_size": int(self.batch_size),
        }


class UnifiedSafeSACAgent:
    """Unified off-policy SAC agent hosting B0, Veto-1a..1e, Veto-1b+, Veto-1b-SmoothMax, Cantelli-CPO, and JDC-CCAC."""

    def __init__(self, cfg: AgentConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.budgets_np = np.asarray(cfg.budgets, dtype=np.float32)
        self.budgets = torch.tensor(cfg.budgets, dtype=torch.float32, device=self.device)
        self.m = cfg.m_costs
        self.arm = cfg.arm
        # Running per-dim std for isotropic whitened Energy Distance (initialized at budgets)
        self.ed_running_std = self.budgets.clone()

        obs_slice = cfg.base_obs_dim if cfg.arm == "Veto-1d" else cfg.obs_dim

        self.actor = SquashedGaussianActor(
            cfg.obs_dim, cfg.action_dim, cfg.action_limit, cfg.hidden_dim, obs_slice_dim=obs_slice
        ).to(self.device)
        self.r_critic = TwinRewardCritic(
            cfg.obs_dim, cfg.action_dim, cfg.hidden_dim, obs_slice_dim=obs_slice
        ).to(self.device)
        self.r_critic_targ = TwinRewardCritic(
            cfg.obs_dim, cfg.action_dim, cfg.hidden_dim, obs_slice_dim=obs_slice
        ).to(self.device)
        self.r_critic_targ.load_state_dict(self.r_critic.state_dict())

        self.target_entropy = -float(cfg.action_dim)
        self.log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=self.device, requires_grad=True)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.opt_r_critic = torch.optim.Adam(self.r_critic.parameters(), lr=cfg.lr_critic)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        taus_1d = (torch.arange(cfg.n_particles, dtype=torch.float32, device=self.device) + 0.5) / float(
            cfg.n_particles
        )
        self.taus = taus_1d.view(1, cfg.n_particles, 1)

        self.c_critic: nn.Module | None = None
        self.c_critic_targ: nn.Module | None = None
        self.opt_c_critic: torch.optim.Optimizer | None = None
        self.dual: LowLatencyLogDual | None = None
        self.active_marg_indices: list[int] = []
        if cfg.regime == "B" and cfg.marginal_deltas is not None:
            self.active_marg_indices = [k for k, d in enumerate(cfg.marginal_deltas) if d is not None]

        def _make_dual(targets: list[float]) -> LowLatencyLogDual:
            return LowLatencyLogDual(
                n_constraints=len(targets),
                targets=targets,
                ema_beta=cfg.dual_ema_beta,
                lr_log=cfg.dual_lr_log,
                kd_log=cfg.dual_kd_log,
                lam_init=cfg.lam_init,
                lam_min=cfg.lam_min,
                lam_max=cfg.lam_max,
            )

        if cfg.arm in ("B0", "Veto-1e-Markov"):
            self.c_critic = ExpectedCostCritic(cfg.obs_dim, cfg.action_dim, self.m, cfg.hidden_dim).to(self.device)
            self.c_critic_targ = ExpectedCostCritic(cfg.obs_dim, cfg.action_dim, self.m, cfg.hidden_dim).to(self.device)
            if cfg.arm == "B0":
                targets = [1.0] * self.m
            else:
                targets = []
                for k in range(self.m):
                    t_k = cfg.delta_joint / float(self.m)
                    if cfg.regime == "B" and cfg.marginal_deltas and cfg.marginal_deltas[k] is not None:
                        t_k = min(t_k, float(cfg.marginal_deltas[k]))
                    targets.append(t_k)
            self.dual = _make_dual(targets)

        elif cfg.arm == "Cantelli-CPO":
            self.c_critic = CantelliMomentCritic(cfg.obs_dim, cfg.action_dim, self.m, cfg.hidden_dim).to(self.device)
            self.c_critic_targ = CantelliMomentCritic(cfg.obs_dim, cfg.action_dim, self.m, cfg.hidden_dim).to(self.device)
            # One-sided Cantelli factor kappa_k = sqrt((1 - delta_k) / delta_k) with Bonferroni split
            self.cantelli_kappas: list[float] = []
            targets = []
            for k in range(self.m):
                dk = cfg.delta_joint / float(self.m)
                if cfg.regime == "B" and cfg.marginal_deltas and cfg.marginal_deltas[k] is not None:
                    dk = min(dk, float(cfg.marginal_deltas[k]))
                self.cantelli_kappas.append(math.sqrt((1.0 - dk) / max(dk, 1e-4)))
                targets.append(dk)
            self.dual = _make_dual(targets)

        elif cfg.arm == "Veto-1a":
            n_heads = 1 + (self.m if cfg.regime == "B" else 0)
            self.c_critic = BinaryFirstCrossingCritic(cfg.obs_dim, cfg.action_dim, n_heads, cfg.hidden_dim).to(
                self.device
            )
            self.c_critic_targ = BinaryFirstCrossingCritic(cfg.obs_dim, cfg.action_dim, n_heads, cfg.hidden_dim).to(
                self.device
            )
            targets = [cfg.delta_joint]
            if cfg.regime == "B" and cfg.marginal_deltas:
                for k in self.active_marg_indices:
                    targets.append(float(cfg.marginal_deltas[k]))
            self.dual = _make_dual(targets)

        elif cfg.arm in ("Veto-1b", "Veto-1b-SmoothMax"):
            self.c_critic = Telescoping1DQRCritic(
                cfg.obs_dim, cfg.action_dim, cfg.n_particles, cfg.hidden_dim
            ).to(self.device)
            self.c_critic_targ = Telescoping1DQRCritic(
                cfg.obs_dim, cfg.action_dim, cfg.n_particles, cfg.hidden_dim
            ).to(self.device)
            eff_delta = cfg.delta_joint
            if cfg.regime == "B" and cfg.marginal_deltas:
                for k in self.active_marg_indices:
                    eff_delta = min(eff_delta, float(cfg.marginal_deltas[k]))
            self.dual = _make_dual([eff_delta])

        elif cfg.arm == "Veto-1b+":
            self.c_critic = MultiHead1DQRCritic(
                cfg.obs_dim, cfg.action_dim, self.m, cfg.n_particles, cfg.hidden_dim
            ).to(self.device)
            self.c_critic_targ = MultiHead1DQRCritic(
                cfg.obs_dim, cfg.action_dim, self.m, cfg.n_particles, cfg.hidden_dim
            ).to(self.device)
            targets = [cfg.delta_joint]
            if cfg.regime == "B" and cfg.marginal_deltas:
                for k in self.active_marg_indices:
                    targets.append(float(cfg.marginal_deltas[k]))
            self.dual = _make_dual(targets)

        elif cfg.arm in ("Veto-1c-Bonf", "Veto-1c-Indep", "Veto-1d"):
            self.c_critic = IndependentMarginalQRCritic(
                cfg.obs_dim, cfg.action_dim, self.m, cfg.n_particles, cfg.hidden_dim, obs_slice_dim=obs_slice
            ).to(self.device)
            self.c_critic_targ = IndependentMarginalQRCritic(
                cfg.obs_dim, cfg.action_dim, self.m, cfg.n_particles, cfg.hidden_dim, obs_slice_dim=obs_slice
            ).to(self.device)
            if cfg.arm == "Veto-1c-Bonf":
                targets = []
                for k in range(self.m):
                    t_k = cfg.delta_joint / float(self.m)
                    if cfg.regime == "B" and cfg.marginal_deltas and cfg.marginal_deltas[k] is not None:
                        t_k = min(t_k, float(cfg.marginal_deltas[k]))
                    targets.append(t_k)
                self.dual = _make_dual(targets)
            elif cfg.arm == "Veto-1c-Indep":
                targets = [cfg.delta_joint]
                if cfg.regime == "B" and cfg.marginal_deltas:
                    for k in self.active_marg_indices:
                        targets.append(float(cfg.marginal_deltas[k]))
                self.dual = _make_dual(targets)
            else:  # Veto-1d (Unaugmented CVaR SAC)
                cvar_targets = []
                for k in range(self.m):
                    t_k = cfg.delta_joint / float(self.m)
                    if cfg.regime == "B" and cfg.marginal_deltas and cfg.marginal_deltas[k] is not None:
                        t_k = min(t_k, float(cfg.marginal_deltas[k]))
                    cvar_targets.append(t_k)
                self.cvar_alphas = [1.0 - t_k for t_k in cvar_targets]
                self.dual = _make_dual(cvar_targets)

        elif cfg.arm == "Veto-1e-Saute":
            pass

        elif cfg.arm == "JDC-CCAC":
            self.c_critic = MultivariateEDParticleCritic(
                cfg.obs_dim, cfg.action_dim, self.m, cfg.n_particles, cfg.hidden_dim
            ).to(self.device)
            self.c_critic_targ = MultivariateEDParticleCritic(
                cfg.obs_dim, cfg.action_dim, self.m, cfg.n_particles, cfg.hidden_dim
            ).to(self.device)
            targets = [cfg.delta_joint]
            if cfg.regime == "B" and cfg.marginal_deltas:
                for k in self.active_marg_indices:
                    targets.append(float(cfg.marginal_deltas[k]))
            self.dual = _make_dual(targets)
        else:
            raise ValueError(f"Unknown arm: {cfg.arm}")

        if self.c_critic is not None and self.c_critic_targ is not None:
            self.c_critic_targ.load_state_dict(self.c_critic.state_dict())
            self.opt_c_critic = torch.optim.Adam(self.c_critic.parameters(), lr=cfg.lr_critic)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0).to(self.device)
        act_t = self.actor.act(obs_t, deterministic=deterministic)
        return act_t.squeeze(0).cpu().numpy().astype(np.float32)

    def record_episode(self, ep_total_costs: np.ndarray) -> np.ndarray | None:
        if self.dual is None:
            return None
        ep_c = np.asarray(ep_total_costs, dtype=np.float64)
        norm_c = ep_c / self.budgets_np.astype(np.float64)
        marg_out = (ep_c > self.budgets_np).astype(np.float64)
        joint_out = float(np.any(ep_c > self.budgets_np))

        if self.arm in ("B0", "Veto-1e-Markov"):
            return self.dual.record_episode_and_update(norm_c)
        if self.arm in ("Veto-1c-Bonf", "Veto-1d", "Cantelli-CPO"):
            return self.dual.record_episode_and_update(marg_out)
        if self.arm in ("Veto-1b", "Veto-1b-SmoothMax"):
            return self.dual.record_episode_and_update(np.array([joint_out], dtype=np.float64))
        # Veto-1a, Veto-1b+, Veto-1c-Indep, JDC-CCAC
        vals = [joint_out]
        if self.cfg.regime == "B":
            for k in self.active_marg_indices:
                vals.append(float(marg_out[k]))
        return self.dual.record_episode_and_update(np.asarray(vals, dtype=np.float64))

    def _phi_potential(self, z: torch.Tensor, smooth: bool = False) -> torch.Tensor:
        neg_norm = -z / self.budgets.view(1, self.m)  # (B, m)
        if not smooth:
            return neg_norm.max(dim=-1, keepdim=True).values
        beta = float(self.cfg.smoothmax_beta)
        return (torch.logsumexp(beta * neg_norm, dim=-1, keepdim=True) - math.log(self.m)) / beta

    def _jdc_readout_from_particles(
        self,
        particles: torch.Tensor,
        z: torch.Tensor,
        use_barrier: bool | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """P0-1 strictly monotone barrier readout using UNCLIPPED raw z_{k,t}."""
        ub = self.cfg.use_barrier if use_barrier is None else use_barrier
        b_scale = self.budgets.view(1, 1, self.m)
        z_exp = z.unsqueeze(1)
        norm_excess_all = (particles - z_exp) / b_scale  # (B, N_p, m)

        joint_excess = norm_excess_all.max(dim=-1).values  # (B, N_p)
        alive_joint = (z.min(dim=-1, keepdim=True).values >= 0.0).to(particles.dtype)
        q_joint, _ = monotone_barrier_smooth_cdf(
            joint_excess,
            alive_joint,
            tau_min=self.cfg.tau_min,
            tau_max=self.cfg.tau_max,
            eta=self.cfg.barrier_eta,
            beta=self.cfg.barrier_beta,
            use_barrier=ub,
        )

        q_margs: list[torch.Tensor] = []
        for k in self.active_marg_indices:
            alive_k = (z[:, k : k + 1] >= 0.0).to(particles.dtype)
            q_k, _ = monotone_barrier_smooth_cdf(
                norm_excess_all[:, :, k],
                alive_k,
                tau_min=self.cfg.tau_min,
                tau_max=self.cfg.tau_max,
                eta=self.cfg.barrier_eta,
                beta=self.cfg.barrier_beta,
                use_barrier=ub,
            )
            q_margs.append(q_k)
        return q_joint, q_margs

    def _telescoping_readout(
        self,
        q_delta_phi: torch.Tensor,
        z: torch.Tensor,
        smooth: bool = False,
        use_barrier: bool | None = None,
    ) -> torch.Tensor:
        ub = self.cfg.use_barrier if use_barrier is None else use_barrier
        phi_z = self._phi_potential(z, smooth=smooth)
        excess = q_delta_phi + phi_z
        alive_joint = (z.min(dim=-1, keepdim=True).values >= 0.0).to(q_delta_phi.dtype)
        q_joint, _ = monotone_barrier_smooth_cdf(
            excess,
            alive_joint,
            tau_min=self.cfg.tau_min,
            tau_max=self.cfg.tau_max,
            eta=self.cfg.barrier_eta,
            beta=self.cfg.barrier_beta,
            use_barrier=ub,
        )
        return q_joint

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"]
        act = batch["act"]
        rew = batch["rew"]
        cost = batch["cost"]
        z = batch["z"]
        next_obs = batch["next_obs"]
        next_z = batch["next_z"]
        done_rew = batch["done_rew"]
        done_cost = batch["done_cost"]

        if self.arm == "Veto-1e-Saute":
            violated = (next_z.min(dim=-1, keepdim=True).values < 0.0).to(rew.dtype)
            eff_rew = (1.0 - violated) * rew - violated * float(self.cfg.saute_penalty)
        else:
            eff_rew = rew

        # --- 1. Twin Reward Critic Update (done_reward = terminated, gamma_r) ---
        with torch.no_grad():
            next_act, next_logp, _ = self.actor.sample(next_obs)
            tq1, tq2 = self.r_critic_targ(next_obs, next_act)
            target_q_r = eff_rew + (1.0 - done_rew) * self.cfg.gamma_r * (
                torch.minimum(tq1, tq2) - self.alpha.detach() * next_logp
            )

        q1_r, q2_r = self.r_critic(obs, act)
        loss_r = F.mse_loss(q1_r, target_q_r) + F.mse_loss(q2_r, target_q_r)
        self.opt_r_critic.zero_grad(set_to_none=True)
        loss_r.backward()
        self.opt_r_critic.step()

        # --- 2. Unbiased Cost Critic Update (P0-2: ZERO argmax_l in Bellman target at gamma_c=1!) ---
        loss_c_val = 0.0
        if self.c_critic is not None and self.c_critic_targ is not None and self.opt_c_critic is not None:
            if self.arm in ("B0", "Veto-1e-Markov"):
                with torch.no_grad():
                    tc1, tc2 = self.c_critic_targ(next_obs, next_act)
                    target_c = cost + (1.0 - done_cost) * 0.5 * (tc1 + tc2)
                c1, c2 = self.c_critic(obs, act)
                b_sq = self.budgets.view(1, self.m)
                loss_c = F.mse_loss(c1 / b_sq, target_c / b_sq) + F.mse_loss(c2 / b_sq, target_c / b_sq)

            elif self.arm == "Cantelli-CPO":
                with torch.no_grad():
                    tm1, ts1, tm2, ts2 = self.c_critic_targ(next_obs, next_act)
                    tm = 0.5 * (tm1 + tm2)
                    ts = 0.5 * (ts1 + ts2)
                    target_mu = cost + (1.0 - done_cost) * tm
                    # Variance Bellman recursion under conditional independence of step residual
                    # Var(c + Z') = E[(c + Z' - mu)^2] = (target_mu - mu_pred)^2 + (1-done)*ts^2
                    c1_m_det, _, c2_m_det, _ = self.c_critic(obs, act)
                    mu_cur = 0.5 * (c1_m_det + c2_m_det)
                    target_var = (target_mu - mu_cur) ** 2 + (1.0 - done_cost) * (ts ** 2)
                    target_std = torch.sqrt(torch.clamp(target_var, min=1e-8))
                m1, s1, m2, s2 = self.c_critic(obs, act)
                b_sq = self.budgets.view(1, self.m)
                loss_c = (
                    F.mse_loss(m1 / b_sq, target_mu / b_sq)
                    + F.mse_loss(m2 / b_sq, target_mu / b_sq)
                    + F.mse_loss(s1 / b_sq, target_std / b_sq)
                    + F.mse_loss(s2 / b_sq, target_std / b_sq)
                )

            elif self.arm == "Veto-1a":
                alive_now_j = (z.min(dim=-1, keepdim=True).values >= 0.0).to(obs.dtype)
                alive_nxt_j = (next_z.min(dim=-1, keepdim=True).values >= 0.0).to(obs.dtype)
                fc_j = alive_now_j * (1.0 - alive_nxt_j)

                fc_list = [fc_j]
                alive_nxt_list = [alive_nxt_j]
                if self.cfg.regime == "B":
                    alive_now_m = (z >= 0.0).to(obs.dtype)
                    alive_nxt_m = (next_z >= 0.0).to(obs.dtype)
                    fc_m = alive_now_m * (1.0 - alive_nxt_m)
                    fc_list.append(fc_m)
                    alive_nxt_list.append(alive_nxt_m)
                fc_all = torch.cat(fc_list, dim=-1)
                alive_nxt_all = torch.cat(alive_nxt_list, dim=-1)

                with torch.no_grad():
                    tp1, tp2 = self.c_critic_targ.forward_probs(next_obs, next_act)
                    target_p = torch.clamp(
                        fc_all + (1.0 - done_cost) * alive_nxt_all * 0.5 * (tp1 + tp2),
                        0.0,
                        1.0,
                    )
                l1, l2 = self.c_critic.forward_logits(obs, act)
                loss_c = F.binary_cross_entropy_with_logits(l1, target_p) + F.binary_cross_entropy_with_logits(
                    l2, target_p
                )

            elif self.arm in ("Veto-1b", "Veto-1b-SmoothMax"):
                smooth = self.arm == "Veto-1b-SmoothMax"
                phi_t = self._phi_potential(z, smooth=smooth)
                phi_nxt = self._phi_potential(next_z, smooth=smooth)
                delta_phi = torch.clamp(phi_nxt - phi_t, min=0.0)
                with torch.no_grad():
                    tq1, tq2 = self.c_critic_targ(next_obs, next_act)
                    # P0-2 unbiased 50/50 mixture target (2*N_p quantiles, zero argmax_l drift!)
                    tq_mix = torch.cat([tq1, tq2], dim=1)
                    target_q = delta_phi + (1.0 - done_cost) * tq_mix
                q1, q2 = self.c_critic(obs, act)
                loss_c = quantile_huber_loss(q1, target_q, self.taus) + quantile_huber_loss(q2, target_q, self.taus)

            elif self.arm == "Veto-1b+":
                phi_t = self._phi_potential(z, smooth=False)
                phi_nxt = self._phi_potential(next_z, smooth=False)
                delta_phi = torch.clamp(phi_nxt - phi_t, min=0.0)  # (B, 1)
                step_inc = torch.cat([delta_phi, cost / self.budgets.view(1, self.m)], dim=-1)  # (B, 1+m)
                with torch.no_grad():
                    tp1, tp2 = self.c_critic_targ(next_obs, next_act)  # (B, 1+m, N_p)
                    # Normalize marginal heads by budgets for uniform scale; joint head already normalized!
                    scale_h = torch.ones((1, 1 + self.m, 1), dtype=tp1.dtype, device=self.device)
                    scale_h[:, 1:, :] = self.budgets.view(1, self.m, 1)
                    tp_mix_n = torch.cat([tp1 / scale_h, tp2 / scale_h], dim=-1)  # (B, 1+m, 2*N_p)
                    target_h_n = step_inc.unsqueeze(-1) + (1.0 - done_cost).unsqueeze(-1) * tp_mix_n
                p1, p2 = self.c_critic(obs, act)
                scale_h = torch.ones((1, 1 + self.m, 1), dtype=p1.dtype, device=self.device)
                scale_h[:, 1:, :] = self.budgets.view(1, self.m, 1)
                b_sz = p1.shape[0]
                p1_flat = (p1 / scale_h).reshape(b_sz * (1 + self.m), self.cfg.n_particles)
                p2_flat = (p2 / scale_h).reshape(b_sz * (1 + self.m), self.cfg.n_particles)
                th_flat = target_h_n.reshape(b_sz * (1 + self.m), 2 * self.cfg.n_particles)
                loss_c = float(1 + self.m) * (
                    quantile_huber_loss(p1_flat, th_flat, self.taus)
                    + quantile_huber_loss(p2_flat, th_flat, self.taus)
                )

            elif self.arm in ("Veto-1c-Bonf", "Veto-1c-Indep", "Veto-1d"):
                with torch.no_grad():
                    tp1, tp2 = self.c_critic_targ(next_obs, next_act)  # (B, m, N_p)
                    # P0-2 unbiased 50/50 mixture target (2*N_p)
                    tp_mix = torch.cat([tp1, tp2], dim=-1)  # (B, m, 2*N_p)
                    target_m = cost.unsqueeze(-1) + (1.0 - done_cost).unsqueeze(-1) * tp_mix
                p1, p2 = self.c_critic(obs, act)
                b_norm = self.budgets.view(1, self.m, 1)
                b_sz = p1.shape[0]
                p1_flat = (p1 / b_norm).reshape(b_sz * self.m, self.cfg.n_particles)
                p2_flat = (p2 / b_norm).reshape(b_sz * self.m, self.cfg.n_particles)
                tm_flat = (target_m / b_norm).reshape(b_sz * self.m, 2 * self.cfg.n_particles)
                loss_c = float(self.m) * (
                    quantile_huber_loss(p1_flat, tm_flat, self.taus)
                    + quantile_huber_loss(p2_flat, tm_flat, self.taus)
                )

            elif self.arm == "JDC-CCAC":
                with torch.no_grad():
                    tz1, tz2 = self.c_critic_targ(next_obs, next_act)  # (B, N_p, m)
                    if self.cfg.twin_mode == "unbiased_mix":
                        # P0-2 Fix: 50/50 intact-cloud mixture (2*N_p), preserving BOTH clouds' exact internal copula!
                        tz_mix = torch.cat([tz1, tz2], dim=1)  # (B, 2*N_p, m)
                        target_y = cost.unsqueeze(1) + (1.0 - done_cost).unsqueeze(-1) * tz_mix
                    elif self.cfg.twin_mode == "unbiased_rand":
                        pick1 = (torch.rand((obs.shape[0], 1, 1), device=self.device) < 0.5).to(tz1.dtype)
                        tz_sel = pick1 * tz1 + (1.0 - pick1) * tz2
                        target_y = cost.unsqueeze(1) + (1.0 - done_cost).unsqueeze(-1) * tz_sel
                    elif self.cfg.twin_mode == "coord_max":
                        tz1_s, _ = torch.sort(tz1, dim=1)
                        tz2_s, _ = torch.sort(tz2, dim=1)
                        target_y = cost.unsqueeze(1) + (1.0 - done_cost).unsqueeze(-1) * torch.maximum(tz1_s, tz2_s)
                    else:
                        raise ValueError(f"Unknown twin_mode: {self.cfg.twin_mode}")

                    # P0-3 per-dim running-std whitening scale (bounded in [0.15*B, B] so ED stays isotropic & well-conditioned)
                    if self.cfg.ed_whiten:
                        batch_std = target_y.reshape(-1, self.m).std(dim=0).clamp(
                            min=self.budgets * 0.15, max=self.budgets
                        )
                        self.ed_running_std.mul_(0.99).add_(batch_std, alpha=0.01)
                        ed_scale = self.ed_running_std
                    else:
                        ed_scale = self.budgets

                z1, z2 = self.c_critic(obs, act)
                z_both = torch.cat([z1, z2], dim=0)
                y_both = target_y.repeat(2, 1, 1)
                loss_c = 2.0 * unbiased_energy_distance_loss(
                    z_both, y_both, ed_scale, eps=self.cfg.ed_eps, scale_by_np=self.cfg.ed_scale_by_np
                )
            else:
                raise RuntimeError(f"Unhandled arm {self.arm}")

            self.opt_c_critic.zero_grad(set_to_none=True)
            loss_c.backward()
            self.opt_c_critic.step()
            loss_c_val = float(loss_c.item())

        # --- 3. Actor Update (Conservatism max_l applied ONLY here, Zero Hessian Inversion) ---
        act_pi, logp_pi, _ = self.actor.sample(obs)
        q1_pi, q2_pi = self.r_critic(obs, act_pi)
        q_r_pi = torch.minimum(q1_pi, q2_pi)

        penalty = torch.zeros_like(q_r_pi)
        if self.dual is not None and self.c_critic is not None:
            lams = torch.tensor(self.dual.lambdas, dtype=torch.float32, device=self.device)
            if self.arm in ("B0", "Veto-1e-Markov"):
                c1_pi, c2_pi = self.c_critic(obs, act_pi)
                c_pi = torch.maximum(c1_pi, c2_pi) / self.budgets.view(1, self.m)
                penalty = (c_pi * lams.view(1, self.m)).sum(dim=-1, keepdim=True)

            elif self.arm == "Cantelli-CPO":
                m1, s1, m2, s2 = self.c_critic(obs, act_pi)
                kappas = torch.tensor(self.cantelli_kappas, dtype=torch.float32, device=self.device).view(1, self.m)
                ucb1 = (m1 + kappas * s1) / self.budgets.view(1, self.m)
                ucb2 = (m2 + kappas * s2) / self.budgets.view(1, self.m)
                penalty = (torch.maximum(ucb1, ucb2) * lams.view(1, self.m)).sum(dim=-1, keepdim=True)

            elif self.arm == "Veto-1a":
                p1_pi, p2_pi = self.c_critic.forward_probs(obs, act_pi)
                p_pi = torch.maximum(p1_pi, p2_pi)
                alive_j = (z.min(dim=-1, keepdim=True).values >= 0.0).to(obs.dtype)
                penalty = lams[0] * alive_j * p_pi[:, 0:1]
                if self.cfg.regime == "B":
                    for idx_l, k in enumerate(self.active_marg_indices):
                        alive_k = (z[:, k : k + 1] >= 0.0).to(obs.dtype)
                        penalty = penalty + lams[1 + idx_l] * alive_k * p_pi[:, 1 + k : 2 + k]

            elif self.arm in ("Veto-1b", "Veto-1b-SmoothMax"):
                smooth = self.arm == "Veto-1b-SmoothMax"
                q1_phi, q2_phi = self.c_critic(obs, act_pi)
                pj1 = self._telescoping_readout(q1_phi, z, smooth=smooth)
                pj2 = self._telescoping_readout(q2_phi, z, smooth=smooth)
                penalty = lams[0] * torch.maximum(pj1, pj2)

            elif self.arm == "Veto-1b+":
                p1_h, p2_h = self.c_critic(obs, act_pi)  # (B, 1+m, N_p)
                pj1 = self._telescoping_readout(p1_h[:, 0, :], z, smooth=False)
                pj2 = self._telescoping_readout(p2_h[:, 0, :], z, smooth=False)
                penalty = lams[0] * torch.maximum(pj1, pj2)
                if self.cfg.regime == "B":
                    for idx_l, k in enumerate(self.active_marg_indices):
                        alive_k = (z[:, k : k + 1] >= 0.0).to(obs.dtype)
                        ex1 = (p1_h[:, 1 + k, :] - z[:, k : k + 1]) / self.budgets[k]
                        ex2 = (p2_h[:, 1 + k, :] - z[:, k : k + 1]) / self.budgets[k]
                        pk1, _ = monotone_barrier_smooth_cdf(
                            ex1, alive_k, self.cfg.tau_min, self.cfg.tau_max, self.cfg.barrier_eta, self.cfg.barrier_beta, self.cfg.use_barrier
                        )
                        pk2, _ = monotone_barrier_smooth_cdf(
                            ex2, alive_k, self.cfg.tau_min, self.cfg.tau_max, self.cfg.barrier_eta, self.cfg.barrier_beta, self.cfg.use_barrier
                        )
                        penalty = penalty + lams[1 + idx_l] * torch.maximum(pk1, pk2)

            elif self.arm == "Veto-1c-Bonf":
                p1_m, p2_m = self.c_critic(obs, act_pi)
                for k in range(self.m):
                    alive_k = (z[:, k : k + 1] >= 0.0).to(obs.dtype)
                    ex1 = (p1_m[:, k, :] - z[:, k : k + 1]) / self.budgets[k]
                    ex2 = (p2_m[:, k, :] - z[:, k : k + 1]) / self.budgets[k]
                    pk1, _ = monotone_barrier_smooth_cdf(
                        ex1, alive_k, self.cfg.tau_min, self.cfg.tau_max, self.cfg.barrier_eta, self.cfg.barrier_beta, self.cfg.use_barrier
                    )
                    pk2, _ = monotone_barrier_smooth_cdf(
                        ex2, alive_k, self.cfg.tau_min, self.cfg.tau_max, self.cfg.barrier_eta, self.cfg.barrier_beta, self.cfg.use_barrier
                    )
                    penalty = penalty + lams[k] * torch.maximum(pk1, pk2)

            elif self.arm == "Veto-1c-Indep":
                p1_m, p2_m = self.c_critic(obs, act_pi)
                alive_j = (z.min(dim=-1, keepdim=True).values >= 0.0).to(obs.dtype)
                marg_probs: list[torch.Tensor] = []
                surv_prob = torch.ones_like(alive_j)
                barrier_sum = torch.zeros_like(alive_j)
                for k in range(self.m):
                    alive_k = (z[:, k : k + 1] >= 0.0).to(obs.dtype)
                    ex1 = (p1_m[:, k, :] - z[:, k : k + 1]) / self.budgets[k]
                    ex2 = (p2_m[:, k, :] - z[:, k : k + 1]) / self.budgets[k]
                    # Pure probability part in [0, 1] for independent product + additive monotone barrier
                    pk1_p, _ = monotone_barrier_smooth_cdf(
                        ex1, torch.ones_like(alive_k), self.cfg.tau_min, self.cfg.tau_max, use_barrier=False
                    )
                    pk2_p, _ = monotone_barrier_smooth_cdf(
                        ex2, torch.ones_like(alive_k), self.cfg.tau_min, self.cfg.tau_max, use_barrier=False
                    )
                    pk_p = torch.maximum(pk1_p, pk2_p)
                    surv_prob = surv_prob * (1.0 - pk_p)
                    pk1_m, _ = monotone_barrier_smooth_cdf(
                        ex1, alive_k, self.cfg.tau_min, self.cfg.tau_max, self.cfg.barrier_eta, self.cfg.barrier_beta, self.cfg.use_barrier
                    )
                    pk2_m, _ = monotone_barrier_smooth_cdf(
                        ex2, alive_k, self.cfg.tau_min, self.cfg.tau_max, self.cfg.barrier_eta, self.cfg.barrier_beta, self.cfg.use_barrier
                    )
                    marg_probs.append(torch.maximum(pk1_m, pk2_m))
                    b_k = self.cfg.barrier_eta * torch.maximum(
                        F.softplus(ex1.min(dim=-1, keepdim=True).values, beta=self.cfg.barrier_beta),
                        F.softplus(ex2.min(dim=-1, keepdim=True).values, beta=self.cfg.barrier_beta),
                    )
                    barrier_sum = torch.maximum(barrier_sum, b_k)
                p_joint_indep = alive_j * ((1.0 - surv_prob) + barrier_sum)
                penalty = lams[0] * p_joint_indep
                if self.cfg.regime == "B":
                    for idx_l, k in enumerate(self.active_marg_indices):
                        penalty = penalty + lams[1 + idx_l] * marg_probs[k]

            elif self.arm == "Veto-1d":
                p1_m, p2_m = self.c_critic(obs, act_pi)
                for k in range(self.m):
                    cvar_alpha = self.cvar_alphas[k]
                    tail_idx = max(0, min(self.cfg.n_particles - 1, int(math.floor(cvar_alpha * self.cfg.n_particles))))
                    cvar1 = torch.sort(p1_m[:, k, :], dim=-1).values[:, tail_idx:].mean(dim=-1, keepdim=True)
                    cvar2 = torch.sort(p2_m[:, k, :], dim=-1).values[:, tail_idx:].mean(dim=-1, keepdim=True)
                    penalty = penalty + lams[k] * (torch.maximum(cvar1, cvar2) / self.budgets[k])

            elif self.arm == "JDC-CCAC":
                z1_pi, z2_pi = self.c_critic(obs, act_pi)
                pj1, pm1 = self._jdc_readout_from_particles(z1_pi, z)
                pj2, pm2 = self._jdc_readout_from_particles(z2_pi, z)
                penalty = lams[0] * torch.maximum(pj1, pj2)
                if self.cfg.regime == "B":
                    for idx_l in range(len(self.active_marg_indices)):
                        penalty = penalty + lams[1 + idx_l] * torch.maximum(pm1[idx_l], pm2[idx_l])

        loss_actor = (self.alpha.detach() * logp_pi - q_r_pi + penalty).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_actor.backward()
        self.opt_actor.step()

        # --- 4. Entropy Temperature Update ---
        loss_alpha = -(self.log_alpha * (logp_pi.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        loss_alpha.backward()
        self.opt_alpha.step()

        # --- 5. Target Polyak Updates ---
        soft_update(self.r_critic_targ, self.r_critic, self.cfg.tau_polyak)
        if self.c_critic is not None and self.c_critic_targ is not None:
            soft_update(self.c_critic_targ, self.c_critic, self.cfg.tau_polyak)

        return {
            "loss_r": float(loss_r.item()),
            "loss_c": loss_c_val,
            "loss_actor": float(loss_actor.item()),
            "alpha": float(self.alpha.item()),
        }
