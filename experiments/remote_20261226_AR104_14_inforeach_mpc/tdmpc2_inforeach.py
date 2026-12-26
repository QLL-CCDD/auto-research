#!/usr/bin/env python3
"""Faithful TD-MPC2 / MRS.Q / EfficientTDMPC / InfoReach-MPC latent world model and MPPI planner.

Core design:
- Strict torch.float32 (allow_tf32=False), SimNorm latent space, Two-Hot Symlog reward & J=10 Q-critics.
- Vectorized M=4 dynamics ensemble (matching EfficientTDMPC) and J=10 critic ensemble (matching MRS.Q).
- Exact joint log-prob using .sum(dim=-1) (G20 compliant).
- Unified MPPI planner implementing:
    * mrsq_base (EfficientTDMPC M=4 + MRS.Q min_10 Q, alpha=0)
    * veto1c_additive (Naive Additive Disagreement / SOMBRL / Plan2Explore + MRS.Q)
    * veto1d_singlepass_mi (1-line Single-Pass Coupled-Variance Horizon-Discounted MI + MRS.Q)
    * veto1h_h0_local (1-line h=0 Only 1-Step Local Disagreement + MRS.Q, zero h>=1 extra forward)
    * inforeach_mpc (On-Manifold Medoid 2M-1 Coupled-vs-Local Decomposition + I_SNR + Drift Barrier)
    * inforeach_arithmean (Internal ablation: Arithmetic Mean instead of On-Manifold Medoid)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Symlog & Two-Hot Distributional Utilities (Exact TD-MPC2 / MRS.Q)
# ---------------------------------------------------------------------------
def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class TwoHotBins(nn.Module):
    def __init__(self, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.bin_size = (self.vmax - self.vmin) / (self.num_bins - 1)
        self.register_buffer("bins", torch.linspace(self.vmin, self.vmax, self.num_bins, dtype=torch.float32))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_sym = symlog(x).clamp(self.vmin, self.vmax)
        bin_idx = torch.floor((x_sym - self.vmin) / self.bin_size).long()
        bin_idx = bin_idx.clamp(0, self.num_bins - 2)
        bin_offset = ((x_sym - self.vmin) / self.bin_size - bin_idx.float()).clamp(0.0, 1.0)
        soft = torch.zeros(*x.shape, self.num_bins, device=x.device, dtype=torch.float32)
        soft.scatter_(-1, bin_idx.unsqueeze(-1), (1.0 - bin_offset).unsqueeze(-1))
        soft.scatter_(-1, (bin_idx + 1).unsqueeze(-1), bin_offset.unsqueeze(-1))
        return soft

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        val_sym = torch.sum(probs * self.bins, dim=-1)
        return symexp(val_sym)

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_twohot = self.encode(target)
        log_probs = F.log_softmax(logits, dim=-1)
        return -(target_twohot * log_probs).sum(dim=-1)


# ---------------------------------------------------------------------------
# SimNorm & Vectorized Ensemble Layers
# ---------------------------------------------------------------------------
class SimNorm(nn.Module):
    def __init__(self, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.simnorm_dim = int(simnorm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.simnorm_dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)


def clr_group_center(logits: torch.Tensor, simnorm_dim: int = 8) -> torch.Tensor:
    """P0-3: Pre-SimNorm Centered Log-Ratio (CLR) group-centered logits (strictly shift-invariant)."""
    shp = logits.shape
    g = logits.view(*shp[:-1], -1, simnorm_dim)
    g_centered = g - g.mean(dim=-1, keepdim=True)
    return g_centered.view(*shp)


class VectorizedLinear(nn.Module):
    """Batched parallel linear layer for E independent ensemble members: (E, B, D_in) -> (E, B, D_out)."""

    def __init__(self, num_members: int, in_features: int, out_features: int, zero_init: bool = False) -> None:
        super().__init__()
        self.num_members = int(num_members)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(num_members, in_features, out_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(num_members, 1, out_features, dtype=torch.float32))
        self.reset_parameters(zero_init=zero_init)

    def reset_parameters(self, zero_init: bool = False) -> None:
        if zero_init:
            nn.init.zeros_(self.weight)
            nn.init.zeros_(self.bias)
        else:
            bound = 1.0 / math.sqrt(self.in_features)
            for m in range(self.num_members):
                nn.init.orthogonal_(self.weight[m], gain=math.sqrt(2.0))
                nn.init.uniform_(self.bias[m], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (E, B, D_in)
        return torch.bmm(x, self.weight) + self.bias


class VectorizedLayerNorm(nn.Module):
    """Per-member LayerNorm over last dim for (E, B, D) tensors."""

    def __init__(self, num_members: int, features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_members, 1, features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(num_members, 1, features, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class VectorizedEnsembleDynamics(nn.Module):
    """M-member latent dynamics ensemble sharing vectorized bmm execution."""

    def __init__(self, num_members: int, latent_dim: int, action_dim: int, hidden_dim: int = 256, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.num_members = int(num_members)
        self.simnorm_dim = int(simnorm_dim)
        self.fc1 = VectorizedLinear(num_members, latent_dim + action_dim, hidden_dim)
        self.ln1 = VectorizedLayerNorm(num_members, hidden_dim)
        self.fc2 = VectorizedLinear(num_members, hidden_dim, hidden_dim)
        self.ln2 = VectorizedLayerNorm(num_members, hidden_dim)
        self.fc3 = VectorizedLinear(num_members, hidden_dim, latent_dim)
        self.simnorm = SimNorm(simnorm_dim)

    def forward_logits(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if a.dim() == 2:
            a = a.unsqueeze(0).expand(self.num_members, -1, -1)
        x = torch.cat([z, a], dim=-1)
        x = F.mish(self.ln1(self.fc1(x)))
        x = F.mish(self.ln2(self.fc2(x)))
        return self.fc3(x)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        z: (M, B, D_z)
        a: (M, B, D_a) or (B, D_a)
        returns: (M, B, D_z)
        """
        return self.simnorm(self.forward_logits(z, a))

    def forward_with_clr(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (post-SimNorm z_next, pre-SimNorm CLR group-centered logits)."""
        raw = self.forward_logits(z, a)
        return self.simnorm(raw), clr_group_center(raw, self.simnorm_dim)


class VectorizedEnsembleQ(nn.Module):
    """J=10 Two-Hot Symlog critic ensemble (exact TD-MPC2 / MRS.Q style)."""

    def __init__(
        self,
        num_critics: int,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_bins: int = 101,
        dropout: float = 0.01,
        zero_last_layer: bool = True,
    ) -> None:
        super().__init__()
        self.num_critics = int(num_critics)
        self.dropout_p = float(dropout)
        self.fc1 = VectorizedLinear(num_critics, latent_dim + action_dim, hidden_dim)
        self.ln1 = VectorizedLayerNorm(num_critics, hidden_dim)
        self.fc2 = VectorizedLinear(num_critics, hidden_dim, hidden_dim)
        self.ln2 = VectorizedLayerNorm(num_critics, hidden_dim)
        self.fc3 = VectorizedLinear(num_critics, hidden_dim, num_bins, zero_init=zero_last_layer)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        z: (B, D_z), a: (B, D_a) -> logits: (J, B, num_bins)
        """
        za = torch.cat([z, a], dim=-1).unsqueeze(0).expand(self.num_critics, -1, -1)
        x = self.ln1(self.fc1(za))
        if self.dropout_p > 0.0:
            x = F.dropout(x, p=self.dropout_p, training=self.training)
        x = F.mish(x)
        x = F.mish(self.ln2(self.fc2(x)))
        return self.fc3(x)


class PolicyPrior(nn.Module):
    """Squashed Gaussian policy prior with exact .sum(dim=-1) joint log-prob (G20 compliant)."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 2 * action_dim),
        )
        self.log_std_min = -5.0
        self.log_std_max = 1.0

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(z)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (torch.tanh(log_std) + 1.0)
        std = torch.exp(log_std)
        eps = torch.randn_like(mean)
        pre_tanh = mean + std * eps
        action = torch.tanh(pre_tanh)
        # Exact joint log_prob with .sum(dim=-1) (G20)
        log_prob_gauss = -0.5 * (((pre_tanh - mean) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        squash_corr = torch.log((1.0 - action.pow(2)).clamp(min=1e-6))
        log_prob = (log_prob_gauss - squash_corr).sum(dim=-1)
        return action, torch.tanh(mean), log_prob


@dataclass
class WorldModelConfig:
    obs_dim: int
    action_dim: int
    latent_dim: int = 256
    hidden_dim: int = 256
    simnorm_dim: int = 8
    num_dynamics: int = 4     # M=4 (matching EfficientTDMPC)
    num_critics: int = 10     # J=10 (matching MRS.Q)
    num_bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0
    gamma: float = 0.99
    rho: float = 0.5
    tau: float = 0.01
    lr: float = 3e-4
    q_dropout: float = 0.01
    q_zero_last_layer: bool = True


class LatentWorldModel(nn.Module):
    """TD-MPC2 / MRS.Q / EfficientTDMPC backbone with M=4 dynamics and J=10 two-hot symlog critics."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.two_hot = TwoHotBins(cfg.num_bins, cfg.vmin, cfg.vmax)
        self.encoder = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.Mish(),
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
            nn.LayerNorm(cfg.latent_dim),
            SimNorm(cfg.simnorm_dim),
        )
        self.dynamics = VectorizedEnsembleDynamics(
            cfg.num_dynamics, cfg.latent_dim, cfg.action_dim, cfg.hidden_dim, cfg.simnorm_dim
        )
        self.reward_head = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.action_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.Mish(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.Mish(),
            nn.Linear(cfg.hidden_dim, cfg.num_bins),
        )
        nn.init.zeros_(self.reward_head[-1].weight)
        nn.init.zeros_(self.reward_head[-1].bias)

        self.critics = VectorizedEnsembleQ(
            cfg.num_critics,
            cfg.latent_dim,
            cfg.action_dim,
            cfg.hidden_dim,
            cfg.num_bins,
            dropout=cfg.q_dropout,
            zero_last_layer=cfg.q_zero_last_layer,
        )
        self.target_critics = VectorizedEnsembleQ(
            cfg.num_critics,
            cfg.latent_dim,
            cfg.action_dim,
            cfg.hidden_dim,
            cfg.num_bins,
            dropout=cfg.q_dropout,
            zero_last_layer=cfg.q_zero_last_layer,
        )
        self.target_critics.load_state_dict(self.critics.state_dict())
        for p in self.target_critics.parameters():
            p.requires_grad_(False)

        self.policy = PolicyPrior(cfg.latent_dim, cfg.action_dim, cfg.hidden_dim)
        # Running EMAs for P0-2 (surplus over in-distribution baseline + absolute floor) and P0-3 (CLR space)
        self.register_buffer("ema_1step_mse", torch.tensor(1e-2, dtype=torch.float32))
        self.register_buffer("ema_1step_clr_mse", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ema_base_disag", torch.tensor(1e-3, dtype=torch.float32))
        self.register_buffer("ema_base_clr_disag", torch.tensor(1e-1, dtype=torch.float32))
        self.register_buffer("ema_initialized", torch.tensor(0, dtype=torch.long))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def encode_with_clr(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (post-SimNorm z, pre-SimNorm CLR group-centered logits)."""
        x = obs
        for layer in self.encoder[:-1]:
            x = layer(x)
        return self.encoder[-1](x), clr_group_center(x, self.cfg.simnorm_dim)

    def predict_reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        logits = self.reward_head(torch.cat([z, a], dim=-1))
        return self.two_hot.decode(logits)

    def predict_q_all(self, z: torch.Tensor, a: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        net = self.target_critics if use_target else self.critics
        logits = net(z, a)  # (J, B, num_bins)
        return self.two_hot.decode(logits)  # (J, B)

    def soft_update_target(self) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            for p, pt in zip(self.critics.parameters(), self.target_critics.parameters()):
                pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def update_sigma0_ema(
        self,
        step1_mse_scalar: float,
        step1_clr_mse_scalar: float = 1.0,
        base_disag_scalar: float = 1e-3,
        base_clr_disag_scalar: float = 1e-1,
        decay: float = 0.99,
    ) -> None:
        with torch.no_grad():
            v_mse = float(max(step1_mse_scalar, 1e-8))
            v_clr = float(max(step1_clr_mse_scalar, 1e-8))
            v_bd = float(max(base_disag_scalar, 1e-8))
            v_bcd = float(max(base_clr_disag_scalar, 1e-8))
            if int(self.ema_initialized.item()) == 0:
                self.ema_1step_mse.fill_(v_mse)
                self.ema_1step_clr_mse.fill_(v_clr)
                self.ema_base_disag.fill_(v_bd)
                self.ema_base_clr_disag.fill_(v_bcd)
                self.ema_initialized.fill_(1)
            else:
                self.ema_1step_mse.mul_(decay).add_(v_mse * (1.0 - decay))
                self.ema_1step_clr_mse.mul_(decay).add_(v_clr * (1.0 - decay))
                self.ema_base_disag.mul_(decay).add_(v_bd * (1.0 - decay))
                self.ema_base_clr_disag.mul_(decay).add_(v_bcd * (1.0 - decay))

    def sigma0_sq(self, use_clr: bool = False) -> float:
        return float((self.ema_1step_clr_mse if use_clr else self.ema_1step_mse).item()) + 1e-6

    def sigma_base_sq(self, use_clr: bool = False) -> float:
        return float((self.ema_base_clr_disag if use_clr else self.ema_base_disag).item())

    def train_step(
        self,
        obs_seq: torch.Tensor,      # (B, H+1, D_o)
        act_seq: torch.Tensor,      # (B, H, D_a)
        rew_seq: torch.Tensor,      # (B, H)
        opt_model: torch.optim.Optimizer,
        opt_policy: torch.optim.Optimizer,
        pessimism_mode: str = "mrsq_min10",
        bootstrap_mask: torch.Tensor | None = None,  # (M, B) or None
    ) -> dict[str, float]:
        """One faithful multi-step TD-MPC2 / MRS.Q gradient update."""
        B, H, _ = act_seq.shape
        M = self.cfg.num_dynamics
        J = self.cfg.num_critics

        # Encode all ground-truth observations (both post-SimNorm and pre-SimNorm CLR for P0-3)
        with torch.no_grad():
            z_true_flat, clr_true_flat = self.encode_with_clr(obs_seq.reshape(B * (H + 1), -1))
            z_true_all = z_true_flat.reshape(B, H + 1, -1)
            clr_true_all = clr_true_flat.reshape(B, H + 1, -1)

        z0 = self.encode(obs_seq[:, 0])  # (B, D_z)
        z_roll = z0.unsqueeze(0).expand(M, -1, -1)  # (M, B, D_z)

        consistency_loss = torch.tensor(0.0, device=obs_seq.device)
        reward_loss = torch.tensor(0.0, device=obs_seq.device)
        q_loss = torch.tensor(0.0, device=obs_seq.device)
        step1_mse_val = 0.0
        step1_clr_mse_val = 0.0
        base_disag_val = 0.0
        base_clr_disag_val = 0.0

        zs_for_pi = []
        for h in range(H):
            a_h = act_seq[:, h]  # (B, D_a)
            r_h = rew_seq[:, h]  # (B,)
            w_h = self.cfg.rho ** h

            # Dynamics step for all M members
            if h == 0:
                z_next_m, clr_next_m = self.dynamics.forward_with_clr(z_roll, a_h)
                with torch.no_grad():
                    clr_tgt = clr_true_all[:, 1].unsqueeze(0).expand(M, -1, -1)
                    step1_clr_mse_val = float(((clr_next_m - clr_tgt) ** 2).sum(dim=-1).mean().item())
                    z_bar0 = z_next_m.mean(dim=0, keepdim=True)
                    clr_bar0 = clr_next_m.mean(dim=0, keepdim=True)
                    base_disag_val = float(((z_next_m - z_bar0) ** 2).sum(dim=-1).mean().item())
                    base_clr_disag_val = float(((clr_next_m - clr_bar0) ** 2).sum(dim=-1).mean().item())
            else:
                z_next_m = self.dynamics(z_roll, a_h)  # (M, B, D_z)
            z_tgt = z_true_all[:, h + 1].unsqueeze(0).expand(M, -1, -1)  # (M, B, D_z)
            per_m_mse = ((z_next_m - z_tgt) ** 2).sum(dim=-1)  # (M, B) squared L2 norm
            if h == 0:
                step1_mse_val = float(per_m_mse.mean().detach().item())
            if bootstrap_mask is not None:
                c_loss_h = (per_m_mse * bootstrap_mask).mean()
            else:
                c_loss_h = per_m_mse.mean()
            consistency_loss = consistency_loss + w_h * c_loss_h

            # Mean latent for reward & critic (at h=0, z_cur == z0)
            z_cur = z0 if h == 0 else z_roll.mean(dim=0)
            zs_for_pi.append(z_cur.detach())

            # Reward loss (two-hot symlog)
            r_logits = self.reward_head(torch.cat([z_cur, a_h], dim=-1))
            reward_loss = reward_loss + w_h * self.two_hot.loss(r_logits, r_h).mean()

            # TD target using target critics at real next latent z_true_all[:, h+1]
            with torch.no_grad():
                z_next_real = z_true_all[:, h + 1]
                a_next, _, _ = self.policy(z_next_real)
                q_next_all = self.predict_q_all(z_next_real, a_next, use_target=True)  # (J, B)
                if pessimism_mode == "mrsq_min10":
                    q_next = q_next_all.min(dim=0).values
                elif pessimism_mode == "tdmpc2_min2":
                    idx = torch.randperm(J, device=obs_seq.device)[:2]
                    q_next = q_next_all[idx].min(dim=0).values
                elif pessimism_mode == "mean10":
                    q_next = q_next_all.mean(dim=0)
                else:
                    raise ValueError(f"Unknown pessimism_mode: {pessimism_mode}")
                td_target = r_h + self.cfg.gamma * q_next  # (B,)

            q_logits = self.critics(z_cur, a_h)  # (J, B, num_bins)
            td_tgt_exp = td_target.unsqueeze(0).expand(J, -1)  # (J, B)
            q_loss = q_loss + w_h * self.two_hot.loss(q_logits, td_tgt_exp).mean()

            z_roll = z_next_m

        total_model_loss = 20.0 * consistency_loss + 0.5 * reward_loss + 0.5 * q_loss
        opt_model.zero_grad(set_to_none=True)
        total_model_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.encoder.parameters())
            + list(self.dynamics.parameters())
            + list(self.reward_head.parameters())
            + list(self.critics.parameters()),
            20.0,
        )
        opt_model.step()
        self.update_sigma0_ema(step1_mse_val, step1_clr_mse_val, base_disag_val, base_clr_disag_val)

        # Policy update maximizing pessimistic Q + small entropy bonus
        z_pi = torch.cat(zs_for_pi, dim=0)
        a_pi, _, log_prob = self.policy(z_pi)
        q_pi_all = self.predict_q_all(z_pi, a_pi, use_target=False)
        if pessimism_mode == "mrsq_min10":
            q_pi = q_pi_all.min(dim=0).values
        elif pessimism_mode == "tdmpc2_min2":
            q_pi = q_pi_all[:2].min(dim=0).values
        else:
            q_pi = q_pi_all.mean(dim=0)
        pi_loss = (-q_pi + 1e-4 * log_prob).mean()
        opt_policy.zero_grad(set_to_none=True)
        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 20.0)
        opt_policy.step()

        self.soft_update_target()
        return {
            "consistency_loss": float(consistency_loss.item()),
            "reward_loss": float(reward_loss.item()),
            "q_loss": float(q_loss.item()),
            "pi_loss": float(pi_loss.item()),
            "step1_mse": step1_mse_val,
            "sigma0_sq": self.sigma0_sq(),
        }


# ---------------------------------------------------------------------------
# Unified MPPI Planner (EfficientTDMPC / MRS.Q / Veto-1c / Veto-1d / Veto-1h / InfoReach-MPC)
# ---------------------------------------------------------------------------
@dataclass
class MPPIConfig:
    horizon: int = 5
    num_samples: int = 512
    num_elites: int = 64
    num_pi_trajs: int = 24
    iterations: int = 6
    temperature: float = 0.5
    min_std: float = 0.05
    max_std: float = 2.0
    # P0-2 patched defaults: kappa_prop=0.0, surplus c=1.0, absolute noise floor tau_abs_sq=1e-3
    alpha: float = 0.3
    lambda_prop: float = 3.0
    kappa_prop: float = 0.0
    surplus_c: float = 1.0
    tau_abs_sq: float = 1e-3
    tau_cliff: float = 5.0
    macura_thresh_mult: float = 4.0
    random_noise_std: float = 0.25


class ReturnSpanTracker:
    """P0-4: EMA winsorized P95-P05 vs order-statistic floor with <= 1.2x single-step rise cap."""

    def __init__(self, ema_decay: float = 0.9, max_rise_ratio: float = 1.2) -> None:
        self.ema_decay = float(ema_decay)
        self.max_rise_ratio = float(max_rise_ratio)
        self.ema_span: float | None = None
        self.ema_floor: float | None = None
        self.last_s: float | None = None

    def update(self, span_p95_p05: float, order_floor: float) -> float:
        sp = float(max(span_p95_p05, 0.0))
        fl = float(max(order_floor, 0.0))
        if self.ema_span is None:
            self.ema_span = sp
            self.ema_floor = fl
        else:
            d = self.ema_decay
            self.ema_span = d * self.ema_span + (1.0 - d) * sp
            self.ema_floor = d * self.ema_floor + (1.0 - d) * fl
        raw_s = max(self.ema_span, self.ema_floor, 1e-3)
        if self.last_s is not None:
            raw_s = min(raw_s, self.max_rise_ratio * self.last_s)
        self.last_s = raw_s
        return raw_s


def compute_medoid_indices(z_ens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Find on-manifold ensemble medoid z_h^* in {z_h^(1),...,z_h^(M)} per candidate via fast Gram matrix.

    z_ens: (M, N, D) -> returns (medoid_idx: (N,), z_medoid: (N, D)).
    """
    # (N, M, D)
    z_nmd = z_ens.transpose(0, 1)
    sq = (z_nmd * z_nmd).sum(dim=-1)  # (N, M)
    gram = torch.bmm(z_nmd, z_nmd.transpose(1, 2))  # (N, M, M)
    dist_sq = (sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * gram).clamp(min=0.0)
    sum_dists = torch.sqrt(dist_sq + 1e-12).sum(dim=-1)  # (N, M)
    medoid_idx = sum_dists.argmin(dim=-1)  # (N,)
    batch_idx = torch.arange(z_nmd.shape[0], device=z_ens.device)
    z_medoid = z_nmd[batch_idx, medoid_idx]  # (N, D)
    return medoid_idx, z_medoid


@torch.no_grad()
def evaluate_action_sequences(
    model: LatentWorldModel,
    z0: torch.Tensor,          # (D_z,)
    actions: torch.Tensor,     # (H, N, D_a)
    mode: str,
    cfg: MPPIConfig,
    collect_diagnostics: bool = False,
    span_tracker: ReturnSpanTracker | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Evaluate N candidate H-step action sequences under the selected planner objective.

    Modes (including all P0-2/P0-3/P0-5 patched arms & killer steelmen):
      - 'mrsq_base': EfficientTDMPC M=4 + MRS.Q min_10 Q (alpha=0, 1.00x M=4 reference)
      - 'mrsq_m1': Single-model MRS.Q (M=1 dynamics only, transparent FLOPs/wallclock reference)
      - 'veto1c_additive': Naive additive marginal disagreement (SOMBRL/Plan2Explore + MRS.Q)
      - 'veto1d_singlepass_kp0': 1.0x 1-line Single-Pass Coupled-Variance MI (kappa_prop=0, P0-2 surplus)
      - 'veto1d_singlepass_mi': Alias for veto1d_singlepass_kp0
      - 'veto1e_macura': 1.0x 1-line MACURA hard variance masking + P0-2 surplus MI + MRS.Q
      - 'veto1h_h0_local': 1.0x 1-line h=0 only 1-step local disagreement + MRS.Q
      - 'veto1i_random_noise': 1.0x 1-line Random Exploration Noise + MRS.Q (noise applied in mppi_plan)
      - 'inforeach_kp0_clr': Patched Ours (2M-1 Medoid, P0-3 pre-SimNorm CLR logits, P0-2 fixed I_SNR, kp=0)
      - 'inforeach_kp0_simnorm': Patched Ours in post-SimNorm L2 space (P0-3 ablation, kp=0)
      - 'inforeach_hinged': Patched Ours CLR + hinged barrier (kp=0.25 only when D_prop > tau_cliff * sigma0^2)
      - 'inforeach_kp025_old': Pre-patch InfoReach-MPC (post-SimNorm, c=0, tau_abs=0, kappa_prop=0.25)
      - 'inforeach_mpc': Alias for inforeach_kp0_clr
      - 'inforeach_arithmean': Internal ablation using arithmetic mean instead of medoid (CLR, kp=0)
    """
    H, N, D_a = actions.shape
    M = model.cfg.num_dynamics
    gamma = model.cfg.gamma

    use_clr = mode in ("inforeach_kp0_clr", "inforeach_mpc", "inforeach_hinged", "inforeach_arithmean")
    is_old_unpatched = mode == "inforeach_kp025_old"
    sigma0_sq = model.sigma0_sq(use_clr=use_clr)
    sigma_base_sq = 0.0 if is_old_unpatched else model.sigma_base_sq(use_clr=use_clr)
    surplus_c = 0.0 if is_old_unpatched else cfg.surplus_c
    tau_abs_sq = 0.0 if is_old_unpatched else (cfg.tau_abs_sq * (100.0 if use_clr else 1.0))

    if mode == "mrsq_m1":
        # Single-model M=1 dynamics rollout (only member 0)
        z_m1 = z0.unsqueeze(0).expand(N, -1).contiguous()
        base_return = torch.zeros(N, device=z0.device, dtype=torch.float32)
        w1, b1 = model.dynamics.fc1.weight[0], model.dynamics.fc1.bias[0]
        w2, b2 = model.dynamics.fc2.weight[0], model.dynamics.fc2.bias[0]
        w3, b3 = model.dynamics.fc3.weight[0], model.dynamics.fc3.bias[0]
        ln1_w, ln1_b = model.dynamics.ln1.weight[0], model.dynamics.ln1.bias[0]
        ln2_w, ln2_b = model.dynamics.ln2.weight[0], model.dynamics.ln2.bias[0]
        for h in range(H):
            a_h = actions[h]
            base_return = base_return + (gamma ** h) * model.predict_reward(z_m1, a_h)
            x = torch.cat([z_m1, a_h], dim=-1)
            x = x @ w1 + b1
            x = (x - x.mean(dim=-1, keepdim=True)) * torch.rsqrt(x.var(dim=-1, unbiased=False, keepdim=True) + 1e-5) * ln1_w + ln1_b
            x = F.mish(x)
            x = x @ w2 + b2
            x = (x - x.mean(dim=-1, keepdim=True)) * torch.rsqrt(x.var(dim=-1, unbiased=False, keepdim=True) + 1e-5) * ln2_w + ln2_b
            x = F.mish(x)
            z_m1 = model.dynamics.simnorm(x @ w3 + b3)
        _, a_term, _ = model.policy(z_m1)
        q_term = model.predict_q_all(z_m1, a_term, use_target=False).min(dim=0).values
        base_return = base_return + (gamma ** H) * q_term
        return base_return, {}

    z_hat = z0.view(1, 1, -1).expand(M, N, -1).contiguous()  # (M, N, D_z)
    base_return = torch.zeros(N, device=z0.device, dtype=torch.float32)
    info_sum = torch.zeros(N, device=z0.device, dtype=torch.float32)
    barrier_sum = torch.zeros(N, device=z0.device, dtype=torch.float32)

    diag_sigma_loc = []
    diag_sigma_marg = []
    diag_d_prop = []
    diag_triangle_viol = []
    diag_z_pred = []
    diag_arith_to_ens_dist = []
    diag_medoid_to_ens_dist = []
    prev_coupled_var = torch.zeros(N, device=z0.device, dtype=torch.float32)

    inforeach_modes = (
        "inforeach_kp0_clr",
        "inforeach_kp0_simnorm",
        "inforeach_hinged",
        "inforeach_kp025_old",
        "inforeach_mpc",
        "inforeach_arithmean",
    )

    for h in range(H):
        a_h = actions[h]  # (N, D_a)
        disc = gamma ** h

        if h == 0:
            z_cur_ref = z0.unsqueeze(0).expand(N, -1)
        elif mode in ("inforeach_kp0_clr", "inforeach_kp0_simnorm", "inforeach_hinged", "inforeach_kp025_old", "inforeach_mpc"):
            _, z_cur_ref = compute_medoid_indices(z_hat)
        else:
            z_cur_ref = z_hat.mean(dim=0)

        r_h = model.predict_reward(z_cur_ref, a_h)  # (N,)
        base_return = base_return + disc * r_h

        if mode in ("mrsq_base", "veto1i_random_noise", "veto1c_additive", "veto1d_singlepass_kp0", "veto1d_singlepass_mi", "veto1e_macura", "veto1h_h0_local"):
            z_next = model.dynamics(z_hat, a_h)  # (M, N, D_z)
            z_bar_next = z_next.mean(dim=0)
            sigma_marg_sq = ((z_next - z_bar_next.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)
            surplus_marg = (sigma_marg_sq - surplus_c * sigma_base_sq).clamp(min=0.0)

            if mode == "veto1c_additive":
                info_sum = info_sum + disc * 0.5 * torch.sqrt(sigma_marg_sq / (sigma0_sq + 1e-6) + 1e-8)
            elif mode in ("veto1d_singlepass_kp0", "veto1d_singlepass_mi"):
                denom = sigma0_sq + tau_abs_sq + cfg.lambda_prop * prev_coupled_var
                i_1pass = 0.5 * torch.log1p(surplus_marg / denom)
                info_sum = info_sum + disc * i_1pass
            elif mode == "veto1e_macura":
                # 1.0x MACURA hard variance masking: mask out steps whose disagreement exceeds threshold
                mask = (sigma_marg_sq <= cfg.macura_thresh_mult * (sigma0_sq + tau_abs_sq)).float()
                i_mac = 0.5 * torch.log1p(surplus_marg / (sigma0_sq + tau_abs_sq))
                info_sum = info_sum + disc * mask * i_mac
            elif mode == "veto1h_h0_local":
                if h == 0:
                    i_h0 = 0.5 * torch.log1p(surplus_marg / (sigma0_sq + tau_abs_sq))
                    info_sum = info_sum + i_h0

            if collect_diagnostics:
                diag_sigma_marg.append(sigma_marg_sq)
                diag_z_pred.append(z_bar_next)
                diag_sigma_loc.append(sigma_marg_sq if h == 0 else torch.zeros_like(sigma_marg_sq))
                diag_d_prop.append(torch.zeros_like(sigma_marg_sq) if h == 0 else prev_coupled_var)

            prev_coupled_var = sigma_marg_sq
            z_hat = z_next

        elif mode in inforeach_modes:
            if h == 0:
                if use_clr:
                    z_next, feat_next = model.dynamics.forward_with_clr(z_hat, a_h)
                else:
                    z_next = model.dynamics(z_hat, a_h)
                    feat_next = z_next
                feat_bar = feat_next.mean(dim=0)
                sigma_loc_sq = ((feat_next - feat_bar.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)
                d_prop = torch.zeros(N, device=z0.device, dtype=torch.float32)
                sigma_marg_sq = sigma_loc_sq
            else:
                z_anchor = z_cur_ref if mode != "inforeach_arithmean" else z_hat.mean(dim=0)
                if collect_diagnostics:
                    z_arith = z_hat.mean(dim=0)
                    z_med = z_cur_ref if mode != "inforeach_arithmean" else compute_medoid_indices(z_hat)[1]
                    diag_arith_to_ens_dist.append(torch.norm(z_hat - z_arith.unsqueeze(0), dim=-1).min(dim=0).values)
                    diag_medoid_to_ens_dist.append(torch.norm(z_hat - z_med.unsqueeze(0), dim=-1).min(dim=0).values)

                z_pair = torch.cat([z_hat, z_anchor.unsqueeze(0).expand(M, -1, -1)], dim=1)  # (M, 2N, D_z)
                a_pair = torch.cat([a_h, a_h], dim=0)  # (2N, D_a)
                if use_clr:
                    out_z, out_f = model.dynamics.forward_with_clr(z_pair, a_pair)
                    z_next = out_z[:, :N, :]
                    f_next = out_f[:, :N, :]
                    f_tilde = out_f[:, N:, :]
                else:
                    out_z = model.dynamics(z_pair, a_pair)
                    z_next = out_z[:, :N, :]
                    f_next = z_next
                    f_tilde = out_z[:, N:, :]

                f_tilde_bar = f_tilde.mean(dim=0)
                sigma_loc_sq = ((f_tilde - f_tilde_bar.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)
                d_prop = ((f_next - f_tilde) ** 2).sum(dim=-1).mean(dim=0)
                f_bar = f_next.mean(dim=0)
                sigma_marg_sq = ((f_next - f_bar.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)

                if collect_diagnostics:
                    lhs = torch.sqrt(sigma_marg_sq.clamp(min=0.0))
                    rhs = torch.sqrt(sigma_loc_sq.clamp(min=0.0)) + torch.sqrt(d_prop.clamp(min=0.0))
                    diag_triangle_viol.append((lhs - rhs).clamp(min=0.0))

            surplus_loc = (sigma_loc_sq - surplus_c * sigma_base_sq).clamp(min=0.0)
            i_snr = 0.5 * torch.log1p(surplus_loc / (sigma0_sq + tau_abs_sq + cfg.lambda_prop * d_prop))
            info_sum = info_sum + disc * i_snr

            if is_old_unpatched:
                barrier_sum = barrier_sum + disc * (d_prop / (sigma0_sq + d_prop))
            elif mode == "inforeach_hinged":
                cliff = cfg.tau_cliff * (sigma0_sq + tau_abs_sq)
                excess = (d_prop - cliff).clamp(min=0.0)
                barrier_sum = barrier_sum + disc * (excess / (sigma0_sq + tau_abs_sq + excess))

            if collect_diagnostics:
                diag_sigma_loc.append(sigma_loc_sq)
                diag_sigma_marg.append(sigma_marg_sq)
                diag_d_prop.append(d_prop)
                _, z_med_next = compute_medoid_indices(z_next)
                diag_z_pred.append(z_med_next if mode != "inforeach_arithmean" else z_next.mean(dim=0))

            z_hat = z_next
        else:
            raise ValueError(f"Unknown planner mode: {mode}")

    # Terminal pessimistic value min_10 Q(z_H, pi(z_H))
    if mode in ("inforeach_kp0_clr", "inforeach_kp0_simnorm", "inforeach_hinged", "inforeach_kp025_old", "inforeach_mpc"):
        _, z_term = compute_medoid_indices(z_hat)
    else:
        z_term = z_hat.mean(dim=0)
    _, a_term, _ = model.policy(z_term)
    q_term_all = model.predict_q_all(z_term, a_term, use_target=False)  # (J, N)
    q_term_min = q_term_all.min(dim=0).values
    q_term_std = q_term_all.std(dim=0, unbiased=False)
    base_return = base_return + (gamma ** H) * q_term_min

    # P0-4: Order-statistic-floored winsorized return span with optional EMA rise cap
    phi_j = 1.53875
    q95 = torch.quantile(base_return, 0.95)
    q05 = torch.quantile(base_return, 0.05)
    span_return = float((q95 - q05).clamp(min=0.0).item())
    span_floor = float(((gamma ** H) * phi_j * q_term_std.mean()).item())
    if span_tracker is not None:
        s_q_val = span_tracker.update(span_return, span_floor)
    else:
        s_q_val = max(span_return, span_floor, 1e-3)

    if mode in ("mrsq_base", "veto1i_random_noise"):
        total_score = base_return
    elif is_old_unpatched or mode == "inforeach_hinged":
        kp = 0.25
        total_score = base_return + s_q_val * (cfg.alpha * info_sum - kp * barrier_sum)
    else:
        # P0-2 default kappa_prop = 0.0 for patched InfoReach-MPC and all 1.0x steelmen
        total_score = base_return + s_q_val * (cfg.alpha * info_sum - cfg.kappa_prop * barrier_sum)

    diag: dict[str, Any] = {}
    if collect_diagnostics:
        top_idx = int(total_score.argmax().item())
        diag = {
            "top_idx": top_idx,
            "s_q": float(s_q_val),
            "base_return_top": float(base_return[top_idx].item()),
            "total_score_top": float(total_score[top_idx].item()),
            "info_sum_top": float(info_sum[top_idx].item()),
            "barrier_sum_top": float(barrier_sum[top_idx].item()),
            "info_sum_mean": float(info_sum.mean().item()),
            "barrier_sum_mean": float(barrier_sum.mean().item()),
            "z_pred_top": torch.stack([zp[top_idx] for zp in diag_z_pred], dim=0),
            "sigma_marg_top_per_h": [float(s[top_idx].item()) for s in diag_sigma_marg],
            "sigma_loc_top_per_h": [float(s[top_idx].item()) for s in diag_sigma_loc],
            "d_prop_top_per_h": [float(s[top_idx].item()) for s in diag_d_prop],
            "d_prop_min_all": float(min(s.min().item() for s in diag_d_prop)) if diag_d_prop else 0.0,
            "triangle_max_viol": float(max(v.max().item() for v in diag_triangle_viol)) if diag_triangle_viol else 0.0,
            "arith_to_ens_dist_mean": float(np.mean([d.mean().item() for d in diag_arith_to_ens_dist])) if diag_arith_to_ens_dist else 0.0,
            "medoid_to_ens_dist_mean": float(np.mean([d.mean().item() for d in diag_medoid_to_ens_dist])) if diag_medoid_to_ens_dist else 0.0,
        }
    return total_score, diag


@torch.no_grad()
def mppi_plan(
    model: LatentWorldModel,
    obs: np.ndarray,
    mode: str,
    cfg: MPPIConfig,
    device: torch.device,
    crn_seed: int | None = None,
    collect_diagnostics: bool = False,
    span_tracker: ReturnSpanTracker | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run full I-iteration MPPI planning from real observation `obs`."""
    H = cfg.horizon
    N = cfg.num_samples
    K = min(cfg.num_elites, N)
    N_pi = min(cfg.num_pi_trajs, N - 1)
    D_a = model.cfg.action_dim

    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    z0 = model.encode(obs_t.unsqueeze(0)).squeeze(0)

    gen = torch.Generator(device=device)
    if crn_seed is not None:
        gen.manual_seed(int(crn_seed))
    else:
        gen.seed()

    pi_actions = torch.empty(H, N_pi, D_a, device=device, dtype=torch.float32)
    z_pi = z0.unsqueeze(0).expand(N_pi, -1)
    for h in range(H):
        a_pi, _, _ = model.policy(z_pi)
        pi_actions[h] = a_pi
        z_pi_m = z_pi.unsqueeze(0).expand(model.cfg.num_dynamics, -1, -1)
        z_pi = model.dynamics(z_pi_m, a_pi).mean(dim=0)

    mean = torch.zeros(H, D_a, device=device, dtype=torch.float32)
    std = torch.full((H, D_a), cfg.max_std, device=device, dtype=torch.float32)

    actions = torch.empty(H, N, D_a, device=device, dtype=torch.float32)
    actions[:, :N_pi, :] = pi_actions

    last_diag: dict[str, Any] = {}
    last_scores = None
    for it in range(cfg.iterations):
        noise = torch.randn((H, N - N_pi, D_a), generator=gen, device=device, dtype=torch.float32)
        actions[:, N_pi:, :] = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1.0, 1.0)
        want_diag = collect_diagnostics and (it == cfg.iterations - 1)
        scores, diag = evaluate_action_sequences(
            model, z0, actions, mode=mode, cfg=cfg, collect_diagnostics=want_diag, span_tracker=span_tracker if it == 0 else None
        )
        last_scores = scores
        last_diag = diag

        elite_vals, elite_idx = torch.topk(scores, K, dim=0)
        elite_actions = actions[:, elite_idx, :]
        max_v = elite_vals.max()
        weights = torch.exp(cfg.temperature * (elite_vals - max_v))
        weights = weights / (weights.sum() + 1e-8)
        w = weights.view(1, K, 1)
        mean = (w * elite_actions).sum(dim=1)
        var = (w * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1)
        std = torch.sqrt(var + 1e-6).clamp(cfg.min_std, cfg.max_std)

    assert last_scores is not None
    best_idx = int(last_scores.argmax().item())
    best_seq = actions[:, best_idx, :].detach().cpu().numpy().astype(np.float32)
    first_act = mean[0].clamp(-1.0, 1.0).detach().cpu().numpy().astype(np.float32)

    if mode == "veto1i_random_noise":
        # P0-5 1-line killer steelman: Random exploration noise + MRS.Q
        rng_np = np.random.default_rng((int(crn_seed) if crn_seed is not None else 0) + 99991)
        best_seq = np.clip(best_seq + cfg.random_noise_std * rng_np.standard_normal(best_seq.shape).astype(np.float32), -1.0, 1.0)
        first_act = np.clip(first_act + cfg.random_noise_std * rng_np.standard_normal(first_act.shape).astype(np.float32), -1.0, 1.0)

    return first_act, best_seq, last_diag
