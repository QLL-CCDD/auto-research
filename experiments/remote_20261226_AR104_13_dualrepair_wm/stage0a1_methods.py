#!/usr/bin/env python3
"""AR104-13 Stage-0a1 Methods & Steelmen (P0-1..P0-5 Incorporated, Strict FP32).

Implements:
  1. Pre-SimNorm Grouped-KL Residual Dynamics Ensemble (M=5, P0-4):
       u^(m)(z, a) = u_pre(z, a) + Delta_d_xi^(m)(z, a),  z'^(m) = SimNorm(u^(m))
     Zero-initialized final layers -> exact 0.00% zero-shift non-regression.
     Trained with multi-step grouped KL / cross-entropy over the 64x8 SimNorm simplices
     (eliminates MSE softmax saturation per P0-4) and per-member bootstrap masks for
     calibrated residual epistemic spread sigma_res(z, a).
  2. Normalized Epistemic Uncertainty (P0-1):
       tilde_sigma(z, a) = sigma_res(z, a) / (median_{D_tgt}(sigma_res) + 1e-6)
  3. Stabilized Residual Value Ensemble (M=5, P0-1):
       Q_tgt^(j)(z, a) = Q_src_frozen(z, a) + Delta_Q_omega^(j)(z, a)
     Zero-initialized final layers, LayerNorm + Mish, Polyak EMA targets, Clipped-Double-Q
     in symlog-Huber space, L2-SP anchor mu * ||omega||^2, gradient clipping.
  4. All 8 Stage-0a1 Arms (aligned M=5, N=512, I=6, elites=64, pi=24, frozen h_theta & R_src):
       - B0_frozen_source
       - Veto1a_DomainADEPT_SimDist      (Pre-SimNorm KL dyn ens + frozen Q_src + tethered pi_src)
       - DomainADEPT_Table3_MarginalVal  (Pre-SimNorm KL dyn ens + un-gated/un-anchored marginal Q fine-tune)
       - Veto1c_DropQ_H12                (Pre-SimNorm KL dyn ens + dropped Q_src + H=12)
       - Veto1d_ReDRAW_NaiveDyna_MinQ    (Pre-SimNorm KL dyn ens + MinQ+LN+EMA + naive un-gated Dyna, mu=0)
       - Veto1h_0Dyna_HighUTD_L2SP       (Pre-SimNorm KL dyn ens + MinQ+LN+EMA+L2-SP, 100% real data, 0-Dyna)
       - Veto1i_RLPD5050_L2SP            (Pre-SimNorm KL dyn ens + MinQ+LN+EMA+L2-SP, 50/50 nominal+target replay)
       - DualRepair_WM                   (Pre-SimNorm KL dyn ens + MinQ+LN+EMA+L2-SP + normalized tilde_sigma
                                          hard trust-gated conservative min-all Dyna + Dual-Seeded Conservative MPPI)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tdmpc2_core import (
    RunningScale,
    TDMPC2Config,
    TDMPC2WorldModel,
    gumbel_softmax_sample,
    symlog,
)


def extract_pre_simnorm_logits(base_model: TDMPC2WorldModel, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Compute pre-SimNorm logits u_theta^pre(z, a) = LN(W2 * h1(z, a) + b2) from frozen TD-MPC2 dynamics."""
    x = torch.cat([z, a], dim=-1)
    h0 = base_model._dynamics[0](x)
    h1 = base_model._dynamics[1](h0)
    last = base_model._dynamics[2]  # NormedLinear(..., act=SimNorm)
    pre = F.linear(h1, last.weight, last.bias)
    if last.dropout is not None:
        pre = last.dropout(pre)
    return last.ln(pre)


def simnorm_forward(u: torch.Tensor, simnorm_dim: int = 8) -> torch.Tensor:
    shp = u.shape
    return F.softmax(u.view(*shp[:-1], -1, simnorm_dim), dim=-1).view(*shp)


def grouped_kl_loss(u_pred: torch.Tensor, z_target: torch.Tensor, simnorm_dim: int = 8) -> torch.Tensor:
    """P0-4: Mean grouped KL(z_target || SimNorm(u_pred)) across 64 simplex groups.

    Returns per-sample scalar loss of shape u_pred.shape[:-1].
    """
    shp = u_pred.shape
    u_g = u_pred.view(*shp[:-1], -1, simnorm_dim)
    z_g = z_target.view(*shp[:-1], -1, simnorm_dim).clamp_min(1e-8)
    log_q = F.log_softmax(u_g, dim=-1)
    # KL(p || q) = sum_v p_v (log p_v - log q_v), averaged over the 64 groups
    kl_per_group = (z_g * (z_g.log() - log_q)).sum(dim=-1)
    return kl_per_group.mean(dim=-1)


class PreSimNormResidualDynamicsEnsemble(nn.Module):
    """M-member zero-initialized pre-SimNorm residual dynamics ensemble (vectorized FP32)."""

    def __init__(self, latent_dim: int, action_dim: int, num_members: int = 5, hidden_dim: int = 128, simnorm_dim: int = 8):
        super().__init__()
        self.M = int(num_members)
        self.in_dim = int(latent_dim + action_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.simnorm_dim = int(simnorm_dim)

        # Parameterized as explicit stacked tensors for fast fused batched FP32 execution
        self.w0 = nn.Parameter(torch.empty(self.M, self.hidden_dim, self.in_dim))
        self.b0 = nn.Parameter(torch.zeros(self.M, 1, self.hidden_dim))
        self.ln0_w = nn.Parameter(torch.ones(self.M, 1, self.hidden_dim))
        self.ln0_b = nn.Parameter(torch.zeros(self.M, 1, self.hidden_dim))

        self.w1 = nn.Parameter(torch.empty(self.M, self.hidden_dim, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(self.M, 1, self.hidden_dim))
        self.ln1_w = nn.Parameter(torch.ones(self.M, 1, self.hidden_dim))
        self.ln1_b = nn.Parameter(torch.zeros(self.M, 1, self.hidden_dim))

        # Exact zero-init final layer -> 0.00% zero-shift non-regression
        self.w2 = nn.Parameter(torch.zeros(self.M, self.latent_dim, self.hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(self.M, 1, self.latent_dim))

        for m in range(self.M):
            nn.init.trunc_normal_(self.w0[m], std=0.02)
            nn.init.trunc_normal_(self.w1[m], std=0.02)

    def forward_delta(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Compute delta logits for all M members.

        Supports z, a of shape (B, D) -> returns (M, B, latent_dim),
        or (M, B, D) -> returns (M, B, latent_dim).
        """
        za = torch.cat([z, a], dim=-1)
        if za.ndim == 2:
            h = torch.matmul(za.unsqueeze(0), self.w0.transpose(-1, -2)) + self.b0
        else:
            h = torch.bmm(za, self.w0.transpose(-1, -2)) + self.b0
        h = F.layer_norm(h, (self.hidden_dim,)) * self.ln0_w + self.ln0_b
        h = F.mish(h)

        h = torch.bmm(h, self.w1.transpose(-1, -2)) + self.b1
        h = F.layer_norm(h, (self.hidden_dim,)) * self.ln1_w + self.ln1_b
        h = F.mish(h)

        delta = torch.bmm(h, self.w2.transpose(-1, -2)) + self.b2
        return delta

    def predict_all(self, base_model: TDMPC2WorldModel, z: torch.Tensor, a: torch.Tensor, u_pre: torch.Tensor | None = None):
        """Return (u_all (M, B, D), z_next_all (M, B, D), z_next_mean (B, D), sigma_res (B, 1))."""
        if u_pre is None:
            with torch.no_grad():
                u_pre = extract_pre_simnorm_logits(base_model, z, a)
        delta = self.forward_delta(z, a)  # (M, B, D)
        u_all = u_pre.unsqueeze(0) + delta
        z_all = simnorm_forward(u_all, self.simnorm_dim)
        z_mean = z_all.mean(dim=0)
        # RMS spread across ensemble members in latent simplex space
        sigma = ((z_all - z_mean.unsqueeze(0)).pow(2).sum(dim=-1).mean(dim=0).clamp_min(1e-12)).sqrt().unsqueeze(-1)
        return u_all, z_all, z_mean, sigma


class ResidualValueEnsemble(nn.Module):
    """M-member zero-initialized residual critic ensemble Delta_Q_omega^(j)(z, a)."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        num_q: int = 5,
        hidden_dim: int = 256,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.num_q = int(num_q)
        self.in_dim = int(latent_dim + action_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_layernorm = bool(use_layernorm)

        self.w0 = nn.Parameter(torch.empty(self.num_q, self.hidden_dim, self.in_dim))
        self.b0 = nn.Parameter(torch.zeros(self.num_q, 1, self.hidden_dim))
        self.ln0_w = nn.Parameter(torch.ones(self.num_q, 1, self.hidden_dim))
        self.ln0_b = nn.Parameter(torch.zeros(self.num_q, 1, self.hidden_dim))

        self.w1 = nn.Parameter(torch.empty(self.num_q, self.hidden_dim, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(self.num_q, 1, self.hidden_dim))
        self.ln1_w = nn.Parameter(torch.ones(self.num_q, 1, self.hidden_dim))
        self.ln1_b = nn.Parameter(torch.zeros(self.num_q, 1, self.hidden_dim))

        # Exact zero-init final layer -> Q_tgt == Q_src at init
        self.w2 = nn.Parameter(torch.zeros(self.num_q, 1, self.hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(self.num_q, 1, 1))

        for j in range(self.num_q):
            nn.init.trunc_normal_(self.w0[j], std=0.02)
            nn.init.trunc_normal_(self.w1[j], std=0.02)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Returns delta Q of shape (num_q, B, 1)."""
        za = torch.cat([z, a], dim=-1)
        h = torch.matmul(za.unsqueeze(0), self.w0.transpose(-1, -2)) + self.b0
        if self.use_layernorm:
            h = F.layer_norm(h, (self.hidden_dim,)) * self.ln0_w + self.ln0_b
        h = F.mish(h)

        h = torch.bmm(h, self.w1.transpose(-1, -2)) + self.b1
        if self.use_layernorm:
            h = F.layer_norm(h, (self.hidden_dim,)) * self.ln1_w + self.ln1_b
        h = F.mish(h)

        out = torch.bmm(h, self.w2.transpose(-1, -2)) + self.b2
        return out  # (Q, B, 1)

    def l2_sp_penalty(self) -> torch.Tensor:
        """L2-SP penalty anchoring Delta Q -> 0 (i.e. Q_tgt -> Q_src)."""
        s = torch.zeros((), dtype=self.w0.dtype, device=self.w0.device)
        for p in (self.w0, self.b0, self.w1, self.b1, self.w2, self.b2):
            s = s + p.pow(2).sum()
        return s / float(self.num_q)


class LatentReplayBuffer:
    """Fast GPU/CPU replay buffer caching frozen h_theta(obs), u_pre(z,a), and Q_src(z,a)."""

    def __init__(self, max_steps: int, latent_dim: int, action_dim: int, device: torch.device):
        self.max_steps = int(max_steps)
        self.device = device
        self.z = torch.empty((max_steps, latent_dim), dtype=torch.float32, device=device)
        self.a = torch.empty((max_steps, action_dim), dtype=torch.float32, device=device)
        self.r = torch.empty((max_steps, 1), dtype=torch.float32, device=device)
        self.nz = torch.empty((max_steps, latent_dim), dtype=torch.float32, device=device)
        self.u_pre = torch.empty((max_steps, latent_dim), dtype=torch.float32, device=device)
        self.q_src = torch.empty((max_steps, 1), dtype=torch.float32, device=device)
        self.ep_id = torch.full((max_steps,), -1, dtype=torch.int64, device=device)
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def add_step(
        self,
        base_model: TDMPC2WorldModel,
        obs: np.ndarray,
        act: np.ndarray,
        rew: float,
        nobs: np.ndarray,
        ep_id: int,
    ) -> None:
        o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        no_t = torch.as_tensor(nobs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a_t = torch.as_tensor(act, dtype=torch.float32, device=self.device).unsqueeze(0)
        z_t = base_model.encode(o_t)
        nz_t = base_model.encode(no_t)
        u_pre_t = extract_pre_simnorm_logits(base_model, z_t, a_t)
        q_src_t = base_model.Q(z_t, a_t, return_type="mean_all")

        idx = self.ptr
        self.z[idx] = z_t[0]
        self.a[idx] = a_t[0]
        self.r[idx, 0] = float(rew)
        self.nz[idx] = nz_t[0]
        self.u_pre[idx] = u_pre_t[0]
        self.q_src[idx, 0] = q_src_t[0, 0]
        self.ep_id[idx] = int(ep_id)
        self.ptr = (self.ptr + 1) % self.max_steps
        self.size = min(self.size + 1, self.max_steps)

    def sample_transitions(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.z[idx], self.a[idx], self.r[idx], self.nz[idx], self.u_pre[idx], self.q_src[idx]

    def sample_sequences(self, batch_size: int, horizon: int):
        """Sample contiguous H-step sequences strictly within single episodes (no cross-episode bleed)."""
        assert self.size >= horizon + 1
        max_start = self.size - horizon
        # Valid starts where ep_id[i] == ep_id[i + horizon - 1]
        valid = torch.nonzero(self.ep_id[:max_start] == self.ep_id[horizon - 1 : max_start + horizon - 1], as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            # Fallback to 1-step
            idx = torch.randint(0, self.size, (batch_size,), device=self.device)
            return self.z[idx].unsqueeze(0), self.a[idx].unsqueeze(0), self.nz[idx].unsqueeze(0), self.u_pre[idx].unsqueeze(0)
        pick = valid[torch.randint(0, valid.numel(), (batch_size,), device=self.device)]
        offs = torch.arange(horizon, device=self.device).unsqueeze(1)  # (H, 1)
        idxs = pick.unsqueeze(0) + offs  # (H, B)
        return self.z[idxs], self.a[idxs], self.nz[idxs], self.u_pre[idxs]


@dataclass
class ArmSpec:
    arm_id: str
    adapt_dynamics: bool
    adapt_value: bool
    drop_q: bool = False
    plan_horizon: int = 3
    use_dyna: bool = False
    use_trust_gate: bool = False
    tau_trust: float = 1.5
    warmup_img_steps: int = 200
    imag_horizon: int = 2
    l2_sp_mu: float = 1e-3
    use_layernorm_q: bool = True
    use_symlog_huber_q: bool = True
    use_clipped_min_q: bool = True
    use_min_all_img_q: bool = False
    use_rlpd_5050: bool = False
    use_dual_seed_mppi: bool = False
    beta_plan: float = 0.0
    q_epistemic_beta: float = 0.0
    utd_dyn: int = 2
    utd_q: int = 8
    dyn_lr: float = 1e-3
    q_lr: float = 3e-4
    pi_lr: float = 3e-4
    tau_ema: float = 0.01
    dyn_hidden: int = 128
    q_hidden: int = 256


STAGE0A1_ARMS: list[ArmSpec] = [
    ArmSpec(
        arm_id="B0_frozen_source",
        adapt_dynamics=False,
        adapt_value=False,
    ),
    ArmSpec(
        arm_id="Veto1a_DomainADEPT_SimDist",
        adapt_dynamics=True,
        adapt_value=False,
    ),
    ArmSpec(
        arm_id="DomainADEPT_Table3_MarginalVal",
        adapt_dynamics=True,
        adapt_value=True,
        use_dyna=True,
        use_trust_gate=False,
        warmup_img_steps=0,
        l2_sp_mu=0.0,
        use_layernorm_q=False,
        use_symlog_huber_q=False,
        use_clipped_min_q=False,
        use_min_all_img_q=False,
        utd_q=8,
    ),
    ArmSpec(
        arm_id="Veto1c_DropQ_H12",
        adapt_dynamics=True,
        adapt_value=False,
        drop_q=True,
        plan_horizon=12,
    ),
    ArmSpec(
        arm_id="Veto1d_ReDRAW_NaiveDyna_MinQ",
        adapt_dynamics=True,
        adapt_value=True,
        use_dyna=True,
        use_trust_gate=False,
        warmup_img_steps=200,
        l2_sp_mu=0.0,
        use_layernorm_q=True,
        use_symlog_huber_q=True,
        use_clipped_min_q=True,
        use_min_all_img_q=False,
        utd_q=8,
    ),
    ArmSpec(
        arm_id="Veto1h_0Dyna_HighUTD_L2SP",
        adapt_dynamics=True,
        adapt_value=True,
        use_dyna=False,
        use_trust_gate=False,
        l2_sp_mu=1e-3,
        use_layernorm_q=True,
        use_symlog_huber_q=True,
        use_clipped_min_q=True,
        utd_q=8,
    ),
    ArmSpec(
        arm_id="Veto1i_RLPD5050_L2SP",
        adapt_dynamics=True,
        adapt_value=True,
        use_dyna=False,
        use_trust_gate=False,
        use_rlpd_5050=True,
        l2_sp_mu=1e-3,
        use_layernorm_q=True,
        use_symlog_huber_q=True,
        use_clipped_min_q=True,
        utd_q=8,
    ),
    ArmSpec(
        arm_id="DualRepair_WM",
        adapt_dynamics=True,
        adapt_value=True,
        use_dyna=True,
        use_trust_gate=True,
        tau_trust=1.5,
        warmup_img_steps=200,
        imag_horizon=2,
        l2_sp_mu=1e-3,
        use_layernorm_q=True,
        use_symlog_huber_q=True,
        use_clipped_min_q=True,
        use_min_all_img_q=True,
        use_dual_seed_mppi=True,
        beta_plan=0.25,
        q_epistemic_beta=0.25,
        utd_q=8,
    ),
]


class AdaptedWorldModelAgent:
    """Unified fair execution engine for DualRepair-WM and all 7 Stage-0a1 steelmen."""

    def __init__(
        self,
        base_model: TDMPC2WorldModel,
        cfg: TDMPC2Config,
        arm: ArmSpec,
        device: torch.device,
        source_buffer: LatentReplayBuffer | None = None,
    ):
        self.cfg = cfg
        self.arm = arm
        self.device = device
        self.discount = cfg.discount
        self.source_buffer = source_buffer

        # Deep-copy and strictly freeze ALL base source parameters (encoder, base dynamics, reward, Q_src, pi_src)
        self.base = copy.deepcopy(base_model).to(device).eval()
        for p in self.base.parameters():
            p.requires_grad_(False)

        # Residual dynamics ensemble (M=5)
        self.dyn_ens: PreSimNormResidualDynamicsEnsemble | None = None
        self.dyn_opt: torch.optim.Optimizer | None = None
        if arm.adapt_dynamics:
            self.dyn_ens = PreSimNormResidualDynamicsEnsemble(
                cfg.latent_dim, cfg.action_dim, num_members=5, hidden_dim=arm.dyn_hidden, simnorm_dim=cfg.simnorm_dim
            ).to(device)
            self.dyn_opt = torch.optim.AdamW(self.dyn_ens.parameters(), lr=arm.dyn_lr, weight_decay=1e-4)

        # Residual value ensemble (M=5) + EMA target + adapted policy pi_tgt
        self.delta_q: ResidualValueEnsemble | None = None
        self.delta_q_ema: ResidualValueEnsemble | None = None
        self.q_opt: torch.optim.Optimizer | None = None
        self.pi_tgt: nn.Module | None = None
        self.pi_src_anchor: list[torch.Tensor] | None = None
        self.pi_opt: torch.optim.Optimizer | None = None
        self.pi_scale = RunningScale(tau=0.01, device=device)

        if arm.adapt_value:
            self.delta_q = ResidualValueEnsemble(
                cfg.latent_dim, cfg.action_dim, num_q=5, hidden_dim=arm.q_hidden, use_layernorm=arm.use_layernorm_q
            ).to(device)
            self.delta_q_ema = copy.deepcopy(self.delta_q).eval()
            for p in self.delta_q_ema.parameters():
                p.requires_grad_(False)
            self.q_opt = torch.optim.Adam(self.delta_q.parameters(), lr=arm.q_lr)

            # Initialize adapted policy pi_tgt from pretrained pi_src
            self.pi_tgt = copy.deepcopy(self.base._pi).to(device)
            for p in self.pi_tgt.parameters():
                p.requires_grad_(True)
            self.pi_src_anchor = [p.detach().clone() for p in self.base._pi.parameters()]
            self.pi_opt = torch.optim.Adam(self.pi_tgt.parameters(), lr=arm.pi_lr, eps=1e-5)

        self.median_sigma_real: float = 1.0
        self._prev_mean = torch.zeros(arm.plan_horizon, cfg.action_dim, dtype=torch.float32, device=device)

        # Diagnostics
        self.diag: dict[str, float] = {
            "dyn_kl_loss": 0.0,
            "q_loss": 0.0,
            "q_real_mean": 0.0,
            "q_real_max": 0.0,
            "q_diverged": 0.0,
            "median_sigma_real": 1.0,
            "trust_gate_accept_rate": 0.0,
            "img_updates_used": 0.0,
        }

    def trainable_param_counts(self) -> dict[str, Any]:
        base_n = sum(p.numel() for p in self.base.parameters())
        dyn_n = sum(p.numel() for p in self.dyn_ens.parameters()) if self.dyn_ens is not None else 0
        q_n = sum(p.numel() for p in self.delta_q.parameters()) if self.delta_q is not None else 0
        pi_n = sum(p.numel() for p in self.pi_tgt.parameters()) if self.pi_tgt is not None else 0
        return {
            "base_frozen_params": int(base_n),
            "dyn_residual_params": int(dyn_n),
            "q_residual_params": int(q_n),
            "pi_adapted_params": int(pi_n),
            "dyn_residual_pct_of_base": float(100.0 * dyn_n / base_n),
            "q_residual_pct_of_base": float(100.0 * q_n / base_n),
        }

    def _sample_pi(self, pi_net: nn.Module, z: torch.Tensor, deterministic: bool = False):
        mean, log_std = pi_net(z).chunk(2, dim=-1)
        log_std = self.base.log_std_min + 0.5 * self.base.log_std_dif * (torch.tanh(log_std) + 1.0)
        eps = torch.zeros_like(mean) if deterministic else torch.randn_like(mean)
        residual = -0.5 * eps.pow(2) - log_std
        log_prob = (residual - 0.9189385175704956).sum(-1, keepdim=True)
        scaled_lp = log_prob * float(eps.shape[-1])
        act_raw = mean + eps * log_std.exp()
        mu_sq = torch.tanh(mean)
        act_sq = torch.tanh(act_raw)
        log_prob_sq = log_prob - torch.log(F.relu(1.0 - act_sq.pow(2)) + 1e-6).sum(-1, keepdim=True)
        ent_scale = scaled_lp / (log_prob_sq + 1e-8)
        scaled_ent = -log_prob_sq * ent_scale
        return (mu_sq if deterministic else act_sq), scaled_ent

    def _q_tgt_all(self, z: torch.Tensor, a: torch.Tensor, q_src_cached: torch.Tensor | None = None, target: bool = False) -> torch.Tensor:
        """Returns Q_tgt^(j)(z, a) of shape (5, B, 1)."""
        if q_src_cached is None:
            with torch.no_grad():
                q_src = self.base.Q(z, a, return_type="mean_all")  # (B, 1)
        else:
            q_src = q_src_cached
        if not self.arm.adapt_value:
            return q_src.unsqueeze(0).expand(5, -1, -1)
        dq_net = self.delta_q_ema if target else self.delta_q
        return q_src.unsqueeze(0) + dq_net(z, a)

    @torch.no_grad()
    def _refresh_sigma_median(self, buf: LatentReplayBuffer) -> None:
        if self.dyn_ens is None or buf.size < 32:
            return
        self.dyn_ens.eval()
        n = min(buf.size, 2048)
        idx = torch.randint(0, buf.size, (n,), device=self.device)
        _, _, _, sigma = self.dyn_ens.predict_all(self.base, buf.z[idx], buf.a[idx], u_pre=buf.u_pre[idx])
        med = float(torch.median(sigma).item())
        self.median_sigma_real = max(med, 1e-5)
        self.diag["median_sigma_real"] = self.median_sigma_real

    def _update_dynamics_step(self, buf: LatentReplayBuffer, batch_size: int = 256) -> float:
        assert self.dyn_ens is not None and self.dyn_opt is not None
        self.dyn_ens.train()
        H = 3
        z_seq, a_seq, nz_seq, u_pre_seq = buf.sample_sequences(batch_size, H)
        H_eff = a_seq.shape[0]
        M = self.dyn_ens.M
        B = a_seq.shape[1]

        # Bootstrap masks per member (0.8 inclusion probability) to calibrate ensemble spread
        boot_mask = (torch.rand(M, B, device=self.device) < 0.8).float()
        boot_mask = boot_mask / boot_mask.mean(dim=1, keepdim=True).clamp_min(0.1)

        total_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        z_cur = z_seq[0].unsqueeze(0).expand(M, -1, -1)  # (M, B, D)

        for t in range(H_eff):
            w_t = 0.5 ** t
            a_t = a_seq[t]  # (B, A)
            if t == 0:
                u_pre_t = u_pre_seq[0].unsqueeze(0).expand(M, -1, -1)
            else:
                with torch.no_grad():
                    z_flat = z_cur.reshape(M * B, -1)
                    a_flat = a_t.unsqueeze(0).expand(M, -1, -1).reshape(M * B, -1)
                    u_pre_t = extract_pre_simnorm_logits(self.base, z_flat, a_flat).reshape(M, B, -1)

            delta_t = self.dyn_ens.forward_delta(z_cur, a_t.unsqueeze(0).expand(M, -1, -1))
            u_t = u_pre_t + delta_t
            kl_mb = grouped_kl_loss(u_t, nz_seq[t].unsqueeze(0).expand(M, -1, -1), self.cfg.simnorm_dim)  # (M, B)
            total_loss = total_loss + w_t * (kl_mb * boot_mask).mean()
            z_cur = simnorm_forward(u_t, self.cfg.simnorm_dim)

        loss = total_loss / float(H_eff)
        self.dyn_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.dyn_ens.parameters(), 10.0)
        self.dyn_opt.step()
        self.dyn_ens.eval()
        return float(loss.item())

    @torch.no_grad()
    def _generate_imagined_pool(self, buf: LatentReplayBuffer, pool_roots: int = 1024):
        """Generate a cached pool of counterfactual imagined transitions per chunk (MBPO-style)."""
        assert self.dyn_ens is not None and self.pi_tgt is not None
        self.dyn_ens.eval()
        self.pi_tgt.eval()

        z0, _, _, _, _, _ = buf.sample_transitions(pool_roots)
        z_list, a_list, r_list, nz_list, accept_counts = [], [], [], [], []
        z_cur = z0

        for h in range(self.arm.imag_horizon):
            a_pi, _ = self._sample_pi(self.pi_tgt, z_cur, deterministic=False)
            half = pool_roots // 2
            noise = torch.randn_like(a_pi[half:]) * 0.25
            a_cur = torch.cat([a_pi[:half], (a_pi[half:] + noise).clamp(-1.0, 1.0)], dim=0)

            _, z_all, _, sigma = self.dyn_ens.predict_all(self.base, z_cur, a_cur)
            tilde_sigma = sigma.squeeze(-1) / max(self.median_sigma_real, 1e-5)

            m_idx = torch.randint(0, self.dyn_ens.M, (pool_roots,), device=self.device)
            z_next = z_all[m_idx, torch.arange(pool_roots, device=self.device)]
            r_hat = self.base.reward_scalar(z_cur, a_cur)

            if self.arm.use_trust_gate:
                mask = tilde_sigma <= self.arm.tau_trust
                accept_counts.append(float(mask.float().mean().item()))
                if mask.any():
                    z_list.append(z_cur[mask])
                    a_list.append(a_cur[mask])
                    r_list.append(r_hat[mask])
                    nz_list.append(z_next[mask])
                if not mask.any():
                    break
                z_cur = z_next
            else:
                accept_counts.append(1.0)
                z_list.append(z_cur)
                a_list.append(a_cur)
                r_list.append(r_hat)
                nz_list.append(z_next)
                z_cur = z_next

        accept_rate = float(np.mean(accept_counts)) if accept_counts else 0.0
        if not z_list:
            return None, accept_rate
        z_img = torch.cat(z_list, dim=0)
        a_img = torch.cat(a_list, dim=0)
        r_img = torch.cat(r_list, dim=0)
        nz_img = torch.cat(nz_list, dim=0)
        q_src_img = self.base.Q(z_img, a_img, return_type="mean_all")
        return (z_img, a_img, r_img, nz_img, q_src_img), accept_rate

    def _compute_td_loss(self, z, a, r, nz, q_src, pessimistic_all: bool = False) -> tuple[torch.Tensor, float, float]:
        assert self.delta_q is not None and self.delta_q_ema is not None and self.pi_tgt is not None
        with torch.no_grad():
            na, _ = self._sample_pi(self.pi_tgt, nz, deterministic=False)
            nq_all = self._q_tgt_all(nz, na, target=True)  # (5, B, 1)
            if pessimistic_all:
                nq = nq_all.min(dim=0).values
            elif self.arm.use_clipped_min_q:
                qidx = torch.randperm(5, device=self.device)[:2]
                nq = nq_all[qidx].min(dim=0).values
            else:
                # DomainADEPT Table 3 unstabilized avg target
                nq = nq_all.mean(dim=0)
            td_target = r + self.discount * nq  # (B, 1)

        q_pred_all = self._q_tgt_all(z, a, q_src_cached=q_src, target=False)  # (5, B, 1)
        target_exp = td_target.unsqueeze(0).expand_as(q_pred_all)
        if self.arm.use_symlog_huber_q:
            loss = F.huber_loss(symlog(q_pred_all), symlog(target_exp), delta=1.0)
        else:
            # DomainADEPT Table 3 raw MSE TD loss
            loss = F.mse_loss(q_pred_all, target_exp)
        q_mean = float(q_pred_all.detach().mean().item())
        q_max = float(q_pred_all.detach().abs().max().item())
        return loss, q_mean, q_max

    def _update_value_and_policy_step(
        self,
        buf: LatentReplayBuffer,
        do_pi: bool,
        batch_size: int = 256,
        img_pool: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        assert self.delta_q is not None and self.delta_q_ema is not None and self.q_opt is not None and self.pi_tgt is not None
        self.delta_q.train()

        # 1. Real target data (or RLPD 50/50 nominal + target replay)
        if self.arm.use_rlpd_5050 and self.source_buffer is not None and self.source_buffer.size >= batch_size // 2:
            half = batch_size // 2
            zr, ar, rr, nzr, _, qsr = buf.sample_transitions(half)
            zs, as_, rs, nzs, _, qss = self.source_buffer.sample_transitions(batch_size - half)
            z_b = torch.cat([zr, zs], dim=0)
            a_b = torch.cat([ar, as_], dim=0)
            r_b = torch.cat([rr, rs], dim=0)
            nz_b = torch.cat([nzr, nzs], dim=0)
            qsrc_b = torch.cat([qsr, qss], dim=0)
        else:
            z_b, a_b, r_b, nz_b, _, qsrc_b = buf.sample_transitions(batch_size)

        real_loss, q_mean, q_max = self._compute_td_loss(z_b, a_b, r_b, nz_b, qsrc_b, pessimistic_all=False)
        total_q_loss = real_loss

        # 2. Optional Dyna imagined transitions sampled from freshly generated chunk pool
        if img_pool is not None and img_pool[0].shape[0] >= 16:
            z_p, a_p, r_p, nz_p, q_p = img_pool
            n_img = min(batch_size // 2, z_p.shape[0])
            idx = torch.randint(0, z_p.shape[0], (n_img,), device=self.device)
            img_loss, _, _ = self._compute_td_loss(
                z_p[idx], a_p[idx], r_p[idx], nz_p[idx], q_p[idx],
                pessimistic_all=self.arm.use_min_all_img_q,
            )
            total_q_loss = 0.5 * real_loss + 0.5 * img_loss
            self.diag["img_updates_used"] += 1.0

        # 3. L2-SP anchor toward Q_src (Delta Q -> 0)
        if self.arm.l2_sp_mu > 0.0:
            total_q_loss = total_q_loss + self.arm.l2_sp_mu * self.delta_q.l2_sp_penalty()

        self.q_opt.zero_grad(set_to_none=True)
        total_q_loss.backward()
        if self.arm.use_symlog_huber_q:
            torch.nn.utils.clip_grad_norm_(self.delta_q.parameters(), 10.0)
        self.q_opt.step()

        # Polyak EMA update
        with torch.no_grad():
            for p_t, p in zip(self.delta_q_ema.parameters(), self.delta_q.parameters()):
                p_t.data.lerp_(p.data, self.arm.tau_ema)

        self.diag["q_loss"] = float(total_q_loss.item()) if torch.isfinite(total_q_loss).all() else 1e9
        self.diag["q_real_mean"] = float(q_mean) if np.isfinite(q_mean) else 1e9
        self.diag["q_real_max"] = float(q_max) if np.isfinite(q_max) else 1e9
        if not np.isfinite(q_mean) or not np.isfinite(q_max) or q_max > 1e5:
            self.diag["q_diverged"] = 1.0

        # 4. Adapted policy pi_tgt update
        if do_pi:
            self.delta_q.eval()
            self.pi_tgt.train()
            for p in self.delta_q.parameters():
                p.requires_grad_(False)

            a_pi, scaled_ent = self._sample_pi(self.pi_tgt, z_b, deterministic=False)
            # Differentiate through frozen Q_src(z, a_pi) + Delta Q(z, a_pi) wrt a_pi!
            q_src_pi = self.base.Q(z_b, a_pi, return_type="mean_all")
            q_all_pi = q_src_pi.unsqueeze(0) + self.delta_q(z_b, a_pi)
            if self.arm.use_clipped_min_q:
                q_pi = q_all_pi.mean(dim=0) - 0.25 * q_all_pi.std(dim=0)
            else:
                q_pi = q_all_pi.mean(dim=0)
            self.pi_scale.update(q_pi)
            q_pi_scaled = self.pi_scale(q_pi)
            pi_loss = -(self.cfg.entropy_coef * scaled_ent + q_pi_scaled).mean()
            if self.arm.l2_sp_mu > 0.0 and self.pi_src_anchor is not None:
                pi_reg = sum((p - p0).pow(2).sum() for p, p0 in zip(self.pi_tgt.parameters(), self.pi_src_anchor))
                pi_loss = pi_loss + (self.arm.l2_sp_mu * 0.1) * pi_reg

            self.pi_opt.zero_grad(set_to_none=True)
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pi_tgt.parameters(), 10.0)
            self.pi_opt.step()

            for p in self.delta_q.parameters():
                p.requires_grad_(True)
            self.pi_tgt.eval()
        self.delta_q.eval()

    def online_update_chunk(self, buf: LatentReplayBuffer, env_steps_added: int) -> None:
        """Perform online dynamics + residual value + policy updates after `env_steps_added` new steps."""
        if not self.arm.adapt_dynamics and not self.arm.adapt_value:
            return
        if buf.size < 32:
            return
        if self.arm.adapt_dynamics:
            n_dyn = max(1, env_steps_added * self.arm.utd_dyn)
            last_kl = 0.0
            for _ in range(n_dyn):
                last_kl = self._update_dynamics_step(buf, batch_size=256)
            self.diag["dyn_kl_loss"] = last_kl
            self._refresh_sigma_median(buf)

        if self.arm.adapt_value:
            img_pool = None
            if self.arm.use_dyna and buf.size >= self.arm.warmup_img_steps:
                img_pool, acc_rate = self._generate_imagined_pool(buf, pool_roots=1024)
                self.diag["trust_gate_accept_rate"] = acc_rate
            n_q = max(1, env_steps_added * self.arm.utd_q)
            for step_i in range(n_q):
                self._update_value_and_policy_step(
                    buf, do_pi=(step_i % 4 == 3), batch_size=256, img_pool=img_pool
                )

    @torch.no_grad()
    def _rollout_step(self, z: torch.Tensor, a: torch.Tensor):
        if self.dyn_ens is None:
            return self.base.next(z, a), torch.zeros((z.shape[0], 1), dtype=torch.float32, device=self.device)
        _, _, z_mean, sigma = self.dyn_ens.predict_all(self.base, z, a)
        return z_mean, sigma

    @torch.no_grad()
    def _estimate_value(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        H, N, _ = actions.shape
        z = z0
        G = torch.zeros((N, 1), dtype=torch.float32, device=self.device)
        disc = 1.0
        for t in range(H):
            r = self.base.reward_scalar(z, actions[t])
            z, sigma = self._rollout_step(z, actions[t])
            if self.arm.beta_plan > 0.0 and self.dyn_ens is not None:
                tilde_s = (sigma / max(self.median_sigma_real, 1e-5) - 1.0).clamp_min(0.0)
                r = r - self.arm.beta_plan * tilde_s
            G = G + disc * r
            disc *= self.discount

        if not self.arm.drop_q:
            pol_net = self.pi_tgt if (self.arm.adapt_value and self.pi_tgt is not None) else self.base._pi
            a_term, _ = self._sample_pi(pol_net, z, deterministic=False)
            q_all = self._q_tgt_all(z, a_term, target=False)  # (5, N, 1)
            q_mean = q_all.mean(dim=0)
            if self.arm.q_epistemic_beta > 0.0 and self.arm.adapt_value:
                q_std = q_all.std(dim=0)
                q_term = q_mean - self.arm.q_epistemic_beta * q_std
            else:
                q_term = q_mean
            G = G + disc * q_term
        return G

    @torch.no_grad()
    def act(self, obs: np.ndarray, t0: bool = False, eval_mode: bool = True) -> np.ndarray:
        self.base.eval()
        if self.dyn_ens is not None:
            self.dyn_ens.eval()
        if self.delta_q is not None:
            self.delta_q.eval()
        if self.pi_tgt is not None:
            self.pi_tgt.eval()

        H = self.arm.plan_horizon
        N = self.cfg.num_samples  # 512
        I = self.cfg.iterations  # 6
        E = self.cfg.num_elites  # 64
        num_pi = self.cfg.num_pi_trajs  # 24

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        z0 = self.base.encode(obs_t)

        # Policy proposals (24 trajectories across all arms for exact parity)
        pi_actions = torch.empty((H, num_pi, self.cfg.action_dim), dtype=torch.float32, device=self.device)
        if self.arm.use_dual_seed_mppi and self.pi_tgt is not None:
            # Dual-Seeded MPPI: 12 frozen pi_src + 12 adapted pi_tgt
            n_src = num_pi // 2
            n_tgt = num_pi - n_src
            _zs = z0.repeat(n_src, 1)
            _zt = z0.repeat(n_tgt, 1)
            for t in range(H):
                a_s, _ = self._sample_pi(self.base._pi, _zs, deterministic=False)
                a_t, _ = self._sample_pi(self.pi_tgt, _zt, deterministic=False)
                pi_actions[t, :n_src] = a_s
                pi_actions[t, n_src:] = a_t
                if t < H - 1:
                    _zs, _ = self._rollout_step(_zs, a_s)
                    _zt, _ = self._rollout_step(_zt, a_t)
        else:
            pol_net = self.pi_tgt if (self.arm.adapt_value and self.pi_tgt is not None) else self.base._pi
            _z = z0.repeat(num_pi, 1)
            for t in range(H):
                pi_actions[t], _ = self._sample_pi(pol_net, _z, deterministic=False)
                if t < H - 1:
                    _z, _ = self._rollout_step(_z, pi_actions[t])

        z = z0.repeat(N, 1)
        mean = torch.zeros((H, self.cfg.action_dim), dtype=torch.float32, device=self.device)
        std = torch.full((H, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float32, device=self.device)
        if not t0 and self._prev_mean.shape[0] == H:
            mean[:-1] = self._prev_mean[1:]

        actions = torch.empty((H, N, self.cfg.action_dim), dtype=torch.float32, device=self.device)
        actions[:, :num_pi] = pi_actions

        for _ in range(I):
            r = torch.randn((H, N - num_pi, self.cfg.action_dim), dtype=torch.float32, device=self.device)
            actions[:, num_pi:] = (mean.unsqueeze(1) + std.unsqueeze(1) * r).clamp(-1.0, 1.0)

            value = self._estimate_value(z, actions).nan_to_num(0.0)
            elite_idxs = torch.topk(value.squeeze(1), E, dim=0).indices
            elite_value = value[elite_idxs]
            elite_actions = actions[:, elite_idxs]

            max_val = elite_value.max(dim=0).values
            score = torch.exp(self.cfg.temperature * (elite_value - max_val))
            score = score / (score.sum(dim=0) + 1e-9)
            mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(dim=0) + 1e-9)
            std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)).pow(2)).sum(dim=1) / (score.sum(dim=0) + 1e-9)).sqrt()
            std = std.clamp(self.cfg.min_std, self.cfg.max_std)

        rand_idx = gumbel_softmax_sample(score.squeeze(1))
        chosen = elite_actions[:, rand_idx]
        a = chosen[0]
        if not eval_mode:
            a = a + std[0] * torch.randn(self.cfg.action_dim, dtype=torch.float32, device=self.device)
        self._prev_mean.copy_(mean)
        return a.clamp(-1.0, 1.0).cpu().numpy()
