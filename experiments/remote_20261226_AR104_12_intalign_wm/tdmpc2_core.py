#!/usr/bin/env python3
"""Faithful FP32 TD-MPC2 + IntAlign-WM + Steelmen core for AR104-12.

Implements standard decoder-free TD-MPC2 (Hansen et al., ICLR 2024, arXiv:2310.16828):
  - SimNorm latent representation (V=8 groups => 64 simplices for d=512)
  - Two-hot symlog distributional reward and 5-member vectorized Q ensemble
  - Tanh-squashed Gaussian policy with joint log-prob reduced via .sum(dim=-1) (G20)
  - MPPI planning with policy prior trajectories
  - Strict torch.float32 (allow_tf32=False), zero extra parameters at train/eval,
    zero 2nd-order backprop (create_graph=False), exact 1.00x inference cost.

Supported arms (identical backbone, optimizer, replay buffer, and data):
  - vanilla_tdmpc2    : Standard TD-MPC2 (0th-order factual latent consistency)
  - noisy_latent_0th  : 1-line Gaussian latent noise on rolled-out z_hat in 0th-order loss
  - intalign_wm       : Scale-normalized Action-Response (L_act) + Control-Tangent (L_tan)
                        origin alignment via single-pass box-feasible finite differences
  - intalign_no_relnorm : Unnormalized ablation (tests Theorem 1 shrinkage immunity)
  - intalign_act_only   : L_act only ablation (tests Theorem 2 coupled bound)
  - intalign_tan_only   : L_tan only ablation (tests Theorem 2 coupled bound)
  - iso_alr           : Naive isotropic R^d PDE ALR port (arXiv:2610.21370 steelman)
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# TD-MPC2 primitives: SimNorm, symlog/symexp, two-hot distributional projection
# ---------------------------------------------------------------------------
class SimNorm(nn.Module):
    """Simplicial Normalization (TD-MPC2): groups of V=8 softmax simplices."""

    def __init__(self, simnorm_dim: int = 8):
        super().__init__()
        self.dim = int(simnorm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.clamp(torch.abs(x), max=20.0)) - 1.0)


def two_hot(x: torch.Tensor, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0) -> torch.Tensor:
    """Two-hot encoding in symlog space (exact TD-MPC2 convention)."""
    x = torch.clamp(symlog(x), vmin, vmax)
    bin_size = (vmax - vmin) / (num_bins - 1)
    bin_idx = torch.floor((x - vmin) / bin_size).long()
    bin_offset = ((x - vmin) / bin_size - bin_idx.float()).unsqueeze(-1)
    soft_two_hot = torch.zeros(*x.shape, num_bins, device=x.device, dtype=torch.float32)
    idx_lo = bin_idx.clamp(0, num_bins - 1).unsqueeze(-1)
    idx_hi = (bin_idx + 1).clamp(0, num_bins - 1).unsqueeze(-1)
    soft_two_hot.scatter_(-1, idx_lo, 1.0 - bin_offset)
    soft_two_hot.scatter_add_(-1, idx_hi, bin_offset)
    return soft_two_hot


def two_hot_inv(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Invert two-hot logits back to scalar expectation in original scale."""
    probs = F.softmax(logits, dim=-1)
    val = torch.sum(probs * bins, dim=-1, keepdim=True)
    return symexp(val)


def soft_ce(pred_logits: torch.Tensor, target_scalar: torch.Tensor, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0) -> torch.Tensor:
    log_prob = F.log_softmax(pred_logits, dim=-1)
    target = two_hot(target_scalar.squeeze(-1), num_bins=num_bins, vmin=vmin, vmax=vmax)
    return -(target * log_prob).sum(dim=-1, keepdim=True)


def normed_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, act_out: nn.Module | None = None, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for i, h in enumerate(hidden_dims):
        layers.append(nn.Linear(cur, h))
        layers.append(nn.LayerNorm(h))
        if dropout > 0.0 and i == 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Mish())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    if act_out is not None:
        layers.append(act_out)
    return nn.Sequential(*layers)


class VectorizedQEnsemble(nn.Module):
    """Fast vectorized 5-member Q ensemble (exact TD-MPC2 MLP + LN + Dropout + Mish)."""

    def __init__(self, in_dim: int, mlp_dim: int = 512, num_bins: int = 101, num_q: int = 5, dropout: float = 0.01):
        super().__init__()
        self.num_q = int(num_q)
        self.dropout = float(dropout)
        self.w1 = nn.Parameter(torch.empty(num_q, in_dim, mlp_dim))
        self.b1 = nn.Parameter(torch.zeros(num_q, 1, mlp_dim))
        self.ln1_w = nn.Parameter(torch.ones(num_q, 1, mlp_dim))
        self.ln1_b = nn.Parameter(torch.zeros(num_q, 1, mlp_dim))

        self.w2 = nn.Parameter(torch.empty(num_q, mlp_dim, mlp_dim))
        self.b2 = nn.Parameter(torch.zeros(num_q, 1, mlp_dim))
        self.ln2_w = nn.Parameter(torch.ones(num_q, 1, mlp_dim))
        self.ln2_b = nn.Parameter(torch.zeros(num_q, 1, mlp_dim))

        self.w3 = nn.Parameter(torch.empty(num_q, mlp_dim, num_bins))
        self.b3 = nn.Parameter(torch.zeros(num_q, 1, num_bins))
        self._init_weights()

    def _init_weights(self) -> None:
        for i in range(self.num_q):
            nn.init.trunc_normal_(self.w1[i], std=0.02)
            nn.init.trunc_normal_(self.w2[i], std=0.02)
        nn.init.zeros_(self.w3)
        nn.init.zeros_(self.b3)

    def forward(self, za: torch.Tensor) -> torch.Tensor:
        # za: (..., D) -> returns (num_q, ..., num_bins)
        orig_shape = za.shape[:-1]
        x = za.reshape(-1, za.shape[-1])  # (N, D)
        x = x.unsqueeze(0).expand(self.num_q, -1, -1)  # (Q, N, D)

        h = torch.bmm(x, self.w1) + self.b1
        h = F.layer_norm(h, (h.shape[-1],)) * self.ln1_w + self.ln1_b
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        h = F.mish(h)

        h = torch.bmm(h, self.w2) + self.b2
        h = F.layer_norm(h, (h.shape[-1],)) * self.ln2_w + self.ln2_b
        h = F.mish(h)

        out = torch.bmm(h, self.w3) + self.b3  # (Q, N, num_bins)
        return out.view(self.num_q, *orig_shape, -1)


def _init_tdmpc2_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class TDMPC2WorldModel(nn.Module):
    """Standard decoder-free TD-MPC2 world model with SimNorm latents."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 512,
        enc_dim: int = 256,
        mlp_dim: int = 512,
        simnorm_dim: int = 8,
        num_bins: int = 101,
        vmin: float = -10.0,
        vmax: float = 10.0,
        num_q: int = 5,
    ):
        super().__init__()
        assert latent_dim % simnorm_dim == 0
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.simnorm_dim = int(simnorm_dim)
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.num_q = int(num_q)
        self.register_buffer("bins", torch.linspace(vmin, vmax, num_bins, dtype=torch.float32))

        self.encoder = normed_mlp(obs_dim, [enc_dim], latent_dim, act_out=SimNorm(simnorm_dim))
        self.dynamics = normed_mlp(latent_dim + action_dim, [mlp_dim, mlp_dim], latent_dim, act_out=SimNorm(simnorm_dim))
        self.reward = normed_mlp(latent_dim + action_dim, [mlp_dim, mlp_dim], num_bins)
        self.pi = normed_mlp(latent_dim, [mlp_dim, mlp_dim], 2 * action_dim)
        self.Qs = VectorizedQEnsemble(latent_dim + action_dim, mlp_dim=mlp_dim, num_bins=num_bins, num_q=num_q, dropout=0.01)

        self.apply(_init_tdmpc2_weights)
        # Zero-init reward output layer (official TD-MPC2)
        nn.init.zeros_(self.reward[-1].weight)
        nn.init.zeros_(self.reward[-1].bias)
        self.Qs._init_weights()

        self.target_Qs = copy.deepcopy(self.Qs)
        for p in self.target_Qs.parameters():
            p.requires_grad_(False)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def next_latent(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.dynamics(torch.cat([z, a], dim=-1))

    def reward_logits(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.reward(torch.cat([z, a], dim=-1))

    def predict_reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return two_hot_inv(self.reward_logits(z, a), self.bins)

    def q_logits(self, z: torch.Tensor, a: torch.Tensor, target: bool = False) -> torch.Tensor:
        net = self.target_Qs if target else self.Qs
        return net(torch.cat([z, a], dim=-1))

    def predict_q(self, z: torch.Tensor, a: torch.Tensor, target: bool = False, mode: str = "min2") -> torch.Tensor:
        logits = self.q_logits(z, a, target=target)  # (Q, ..., num_bins)
        qs = two_hot_inv(logits, self.bins)  # (Q, ..., 1)
        if mode == "all":
            return qs
        elif mode == "avg":
            return qs.mean(dim=0)
        else:
            # TD-MPC2 subsample 2 random Qs and take min
            idx = torch.randperm(self.num_q, device=z.device)[:2]
            return qs[idx].min(dim=0).values

    def sample_pi(self, z: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Tanh-squashed Gaussian policy with exact joint log-prob (.sum over action dims, G20)."""
        out = self.pi(z)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = -10.0 + 0.5 * (2.0 - (-10.0)) * (torch.tanh(log_std) + 1.0)
        std = torch.exp(log_std)
        if deterministic:
            action = torch.tanh(mean)
            log_prob = torch.zeros(*z.shape[:-1], 1, device=z.device, dtype=torch.float32)
            return action, log_prob
        eps = torch.randn_like(mean)
        pre_tanh = mean + std * eps
        action = torch.tanh(pre_tanh)
        # Gaussian log-prob summed across action dimensions (NEVER .mean — G20!)
        gauss_lp = -0.5 * (((pre_tanh - mean) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        squash_corr = torch.log(torch.clamp(1.0 - action * action, min=1e-6))
        log_prob = (gauss_lp - squash_corr).sum(dim=-1, keepdim=True)
        return action, log_prob

    @torch.no_grad()
    def soft_update_target_q(self, tau: float = 0.01) -> None:
        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(list(self.target_Qs.parameters()), list(self.Qs.parameters()), tau)
        else:
            for p, tp in zip(self.Qs.parameters(), self.target_Qs.parameters()):
                tp.data.lerp_(p.data, tau)


# ---------------------------------------------------------------------------
# Box-feasible reflected action perturbation (exact ||delta_a||_2 = eps)
# ---------------------------------------------------------------------------
def sample_box_feasible_action_perturbation(
    action: torch.Tensor,
    eps: float = 0.10,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample delta_a with exact L2 norm eps (when eps <= 1) and a + delta_a in [-1, 1]^{d_a}.

    Coordinate-wise reflection preserves |delta_{a,j}| identically at box boundaries.
    """
    v = torch.randn(action.shape, device=action.device, dtype=torch.float32, generator=generator)
    v = v / torch.clamp(v.norm(dim=-1, keepdim=True), min=1e-8)
    delta = float(eps) * v
    out_of_box = ((action + delta) > 1.0) | ((action + delta) < -1.0)
    delta = torch.where(out_of_box, -delta, delta)
    # Final clamp safety guard (only triggers if eps > 1.0)
    a_pert = torch.clamp(action + delta, -1.0, 1.0)
    return a_pert - action


# ---------------------------------------------------------------------------
# Fast contiguous replay buffer for multi-step chunks
# ---------------------------------------------------------------------------
class EpisodeReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int = 200_000):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ep_id = np.full((capacity,), -1, dtype=np.int64)
        self.ptr = 0
        self.size = 0

    def add(self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray, done: bool, ep_id: int) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i, 0] = reward
        self.next_obs[i] = next_obs
        self.done[i, 0] = 1.0 if done else 0.0
        self.ep_id[i] = ep_id
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample_chunks(self, batch_size: int, horizon: int, rng: np.random.Generator, device: torch.device) -> dict[str, torch.Tensor]:
        """Sample valid contiguous horizon-step chunks strictly within single episodes."""
        max_start = self.size - horizon
        if max_start <= 0:
            raise RuntimeError(f"ReplayBuffer too small ({self.size}) for horizon={horizon}")
        # Rejection-free vectorized valid index sampling (fast!)
        # Valid start i satisfies ep_id[i] == ep_id[i + horizon - 1] and doesn't cross ptr
        idxs = []
        need = batch_size
        while need > 0:
            cand = rng.integers(0, max_start, size=need * 2)
            same_ep = (self.ep_id[cand] == self.ep_id[cand + horizon - 1]) & (self.ep_id[cand] >= 0)
            if self.size == self.capacity:
                # Ensure chunk doesn't straddle ring-buffer write pointer
                no_wrap = ~((cand < self.ptr) & (cand + horizon > self.ptr))
                valid = cand[same_ep & no_wrap]
            else:
                valid = cand[same_ep]
            if valid.size > 0:
                take = valid[:need]
                idxs.append(take)
                need -= take.size
        starts = np.concatenate(idxs, axis=0)  # (B,)
        offsets = np.arange(horizon)[None, :]  # (1, H)
        grid = starts[:, None] + offsets  # (B, H)

        # obs_seq: (H+1, B, obs_dim), action_seq: (H, B, act_dim), reward_seq: (H, B, 1)
        obs_h = self.obs[grid]  # (B, H, D)
        obs_last = self.next_obs[starts + horizon - 1][:, None, :]  # (B, 1, D)
        obs_seq = np.concatenate([obs_h, obs_last], axis=1).transpose(1, 0, 2)  # (H+1, B, D)
        act_seq = self.action[grid].transpose(1, 0, 2)  # (H, B, A)
        rew_seq = self.reward[grid].transpose(1, 0, 2)  # (H, B, 1)
        done_seq = self.done[grid].transpose(1, 0, 2)  # (H, B, 1)

        return {
            "obs": torch.as_tensor(np.ascontiguousarray(obs_seq), dtype=torch.float32, device=device),
            "action": torch.as_tensor(np.ascontiguousarray(act_seq), dtype=torch.float32, device=device),
            "reward": torch.as_tensor(np.ascontiguousarray(rew_seq), dtype=torch.float32, device=device),
            "done": torch.as_tensor(np.ascontiguousarray(done_seq), dtype=torch.float32, device=device),
        }


# ---------------------------------------------------------------------------
# TD-MPC2 Agent with IntAlign-WM & Steelmen
# ---------------------------------------------------------------------------
@dataclass
class TDMPC2Config:
    arm: str = "vanilla_tdmpc2"
    latent_dim: int = 512
    enc_dim: int = 256
    mlp_dim: int = 512
    simnorm_dim: int = 8
    horizon: int = 3
    discount: float = 0.99
    rho: float = 0.5
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    value_coef: float = 0.1
    entropy_coef: float = 1e-4
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    grad_clip_norm: float = 20.0
    tau: float = 0.01
    batch_size: int = 256
    # MPPI planning
    plan_horizon: int = 3
    mppi_iterations: int = 6
    mppi_samples: int = 512
    mppi_pi_trajs: int = 24
    mppi_elites: int = 64
    mppi_temperature: float = 0.5
    mppi_min_std: float = 0.05
    mppi_max_std: float = 2.0
    # IntAlign-WM & steelmen hyperparams (P0-1 / P0-2 / P0-3 patched per Review #78)
    intalign_eps: float = 0.10
    lambda_act: float = 0.05
    lambda_tan: float = 0.05
    lambda_krylov: float = 0.05
    decoupled_alpha_g: float = 1.0
    decoupled_huber_delta: float = 0.5
    decoupled_tau: float = 1e-4
    deadzone_ratio: float = 0.05
    warmup_frac: float = 0.05
    denom_floor_scale: float = 0.10
    denom_floor_min: float = 1e-4
    noisy_latent_sigma: float = 0.05
    iso_alr_lambda: float = 0.20
    iso_alr_eps: float = 0.10
    aux_decoder_coef: float = 1.0
    cf_0th_coef: float = 10.0


def simplex_safe_step(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    u: torch.Tensor,
    simnorm_dim: int = 8,
    safety_factor: float = 0.90,
) -> tuple[torch.Tensor, float, float, float]:
    """Compute exact shared positivity-preserving step alpha_max in (0, 1] for SimNorm simplices (P0-2).

    Ensures both (z_a + alpha * u) > 0 and (z_b + alpha * u) > 0 everywhere while preserving
    exact group-wise simplex sums == 1.0 (0.0% negative-coordinate violations).
    """
    raw_neg_frac = float(((z_a + u) < 0.0).any(dim=-1).float().mean().item())
    z_min = torch.minimum(z_a, z_b).clamp_min(1e-7)
    neg_mask = u < -1e-12
    # For coordinates with u < 0, max step to stay strictly positive is safety_factor * z_min / (-u)
    ratios = torch.where(neg_mask, safety_factor * z_min / (-u).clamp_min(1e-12), torch.full_like(z_min, 1e6))
    alpha_max = torch.clamp(ratios.min(dim=-1, keepdim=True).values, min=1e-4, max=1.0)
    z_a_safe = z_a + alpha_max * u
    safe_neg_frac = float((z_a_safe < 0.0).any(dim=-1).float().mean().item())
    g_sum = z_a_safe.view(-1, z_a_safe.shape[-1] // simnorm_dim, simnorm_dim).sum(dim=-1)
    safe_simplex_err = float((g_sum - 1.0).abs().max().item())
    return alpha_max, raw_neg_frac, safe_neg_frac, safe_simplex_err


class TDMPC2Agent:
    def __init__(self, obs_dim: int, action_dim: int, cfg: TDMPC2Config, device: torch.device, total_steps: int):
        self.cfg = cfg
        self.device = device
        self.total_steps = max(int(total_steps), 1)
        self.update_step = 0

        self.model = TDMPC2WorldModel(
            obs_dim=obs_dim,
            action_dim=action_dim,
            latent_dim=cfg.latent_dim,
            enc_dim=cfg.enc_dim,
            mlp_dim=cfg.mlp_dim,
            simnorm_dim=cfg.simnorm_dim,
        ).to(device=device, dtype=torch.float32)

        # Veto-1f 1-line auxiliary state decoder (training-only, 1.00x inference)
        self.aux_decoder: nn.Module | None = None
        wm_param_groups: list[dict[str, Any]] = [
            {"params": self.model.encoder.parameters(), "lr": cfg.lr * cfg.enc_lr_scale},
            {"params": self.model.dynamics.parameters(), "lr": cfg.lr},
            {"params": self.model.reward.parameters(), "lr": cfg.lr},
            {"params": self.model.Qs.parameters(), "lr": cfg.lr},
        ]
        if cfg.arm == "aux_state_decoder":
            self.aux_decoder = normed_mlp(cfg.latent_dim, [cfg.mlp_dim], obs_dim).to(device=device, dtype=torch.float32)
            self.aux_decoder.apply(_init_tdmpc2_weights)
            wm_param_groups.append({"params": self.aux_decoder.parameters(), "lr": cfg.lr})

        use_fused = (device.type == "cuda")
        self.wm_opt = torch.optim.Adam(wm_param_groups, lr=cfg.lr, fused=use_fused)
        self.pi_opt = torch.optim.Adam(self.model.pi.parameters(), lr=cfg.lr, fused=use_fused)

        # Running return scale (TD-MPC2 percentile EMA)
        self.scale_val = 1.0
        self._prev_mean: torch.Tensor | None = None

        # Running EMA median squared norms for P0-1 deadzone mask
        self._ema_med_sq_act: float | None = None
        self._ema_med_sq_tan: float | None = None
        self._ema_med_sq_kry: float | None = None

        # Diagnostics accumulator (Theorem 1 & Theorem 3 stability)
        self.nan_or_inf_count = 0
        self.diag_history: list[dict[str, float]] = []

    def _decoupled_loss(
        self,
        u_hat: torch.Tensor,
        u_star: torch.Tensor,
        rho_k: torch.Tensor,
        ema_attr: str,
    ) -> tuple[torch.Tensor, float]:
        """P0-1 Decoupled Cosine + Huber Log-Gain Loss with EMA deadzone mask (zero shrinkage bias)."""
        tau = float(self.cfg.decoupled_tau)
        norm_hat = u_hat.norm(dim=-1)
        norm_star = u_star.norm(dim=-1)
        sq_star = norm_star ** 2

        with torch.no_grad():
            cur_med_sq = float(torch.median(sq_star).item())
            prev_ema = getattr(self, ema_attr)
            if prev_ema is None:
                new_ema = cur_med_sq
            else:
                new_ema = 0.95 * prev_ema + 0.05 * cur_med_sq
            setattr(self, ema_attr, new_ema)
            mask = (sq_star > float(self.cfg.deadzone_ratio) * max(new_ema, 1e-12)).float()
            active_frac = float(mask.mean().item())

        cos_sim = (u_hat * u_star).sum(dim=-1) / (norm_hat.clamp_min(1e-8) * norm_star.clamp_min(1e-8))
        cos_loss = 1.0 - cos_sim.clamp(-1.0, 1.0)
        log_gain = torch.log((norm_hat + tau) / (norm_star + tau))
        gain_loss = F.huber_loss(
            log_gain,
            torch.zeros_like(log_gain),
            delta=float(self.cfg.decoupled_huber_delta),
            reduction="none",
        )
        per_sample = cos_loss + float(self.cfg.decoupled_alpha_g) * gain_loss
        w = rho_k * mask
        denom = w.sum().clamp_min(1e-6)
        loss = (w * per_sample).sum() / denom
        return loss, active_frac

    def reset_planner(self) -> None:
        self._prev_mean = None

    @torch.inference_mode()
    def plan(self, obs_np: np.ndarray, eval_mode: bool = False, horizon_override: int | None = None) -> np.ndarray:
        """MPPI planning in latent space — identical 1.00x path across all arms."""
        self.model.eval()
        H = int(horizon_override) if horizon_override is not None else int(self.cfg.plan_horizon)
        A = self.model.action_dim
        N = self.cfg.mppi_samples
        N_pi = self.cfg.mppi_pi_trajs
        K = self.cfg.mppi_elites

        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        z0 = self.model.encode(obs)  # (1, D)

        # Policy prior trajectories
        pi_actions = torch.empty(H, N_pi, A, device=self.device, dtype=torch.float32)
        z_pi = z0.expand(N_pi, -1)
        for t in range(H):
            a_t, _ = self.model.sample_pi(z_pi, deterministic=False)
            pi_actions[t] = a_t
            if t < H - 1:
                z_pi = self.model.next_latent(z_pi, a_t)

        # Initialize MPPI mean/std
        mean = torch.zeros(H, A, device=self.device, dtype=torch.float32)
        std = torch.full((H, A), self.cfg.mppi_max_std, device=self.device, dtype=torch.float32)
        if self._prev_mean is not None and self._prev_mean.shape == mean.shape:
            mean[:-1] = self._prev_mean[1:]

        actions = torch.empty(H, N, A, device=self.device, dtype=torch.float32)
        actions[:, :N_pi] = pi_actions

        z_init = z0.expand(N, -1)
        for _ in range(self.cfg.mppi_iterations):
            noise = torch.randn(H, N - N_pi, A, device=self.device, dtype=torch.float32)
            actions[:, N_pi:] = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * noise, -1.0, 1.0)

            # Open-loop rollout over horizon H
            z = z_init
            G = torch.zeros(N, 1, device=self.device, dtype=torch.float32)
            disc = 1.0
            for t in range(H):
                a_t = actions[t]
                r_t = self.model.predict_reward(z, a_t)
                G = G + disc * r_t
                disc *= self.cfg.discount
                z = self.model.next_latent(z, a_t)
            a_last, _ = self.model.sample_pi(z, deterministic=True)
            q_last = self.model.predict_q(z, a_last, target=False, mode="avg")
            G = G + disc * q_last  # (N, 1)

            vals = G.squeeze(-1)
            elite_vals, elite_idxs = torch.topk(vals, k=K, dim=0)
            elite_actions = actions[:, elite_idxs, :]  # (H, K, A)

            max_v = elite_vals.max()
            score = torch.exp(self.cfg.mppi_temperature * (elite_vals - max_v))
            score = score / (score.sum() + 1e-9)  # (K,)
            w = score.view(1, K, 1)
            mean = (w * elite_actions).sum(dim=1)
            var = (w * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1)
            std = torch.clamp(torch.sqrt(var + 1e-6), self.cfg.mppi_min_std, self.cfg.mppi_max_std)

        self._prev_mean = mean.clone()
        # Sample one elite weighted by score
        if eval_mode:
            act = mean[0]
        else:
            idx = torch.multinomial(score, num_samples=1).item()
            act = elite_actions[0, idx] + std[0] * torch.randn(A, device=self.device) * 0.1
            act = torch.clamp(act, -1.0, 1.0)
        return act.cpu().numpy().astype(np.float32)

    def _compute_alignment_loss(
        self,
        obs: torch.Tensor,
        z_true: torch.Tensor,
        z_hats: list[torch.Tensor],
        act_seq: torch.Tensor,
        warmup_scale: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute arm-specific rollout alignment regularization (1st-order only)."""
        arm = self.cfg.arm
        H = act_seq.shape[0]
        B = act_seq.shape[1]
        D = self.model.latent_dim
        A = self.model.action_dim
        device = act_seq.device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        metrics: dict[str, float] = {
            "loss_act": 0.0,
            "loss_tan": 0.0,
            "loss_krylov": 0.0,
            "loss_aux_dec": 0.0,
            "sens_norm_mean": 0.0,
            "sens_norm_median": 0.0,
            "denom_floor": 0.0,
            "deadzone_active_frac": 1.0,
            "raw_neg_coord_frac": 0.0,
            "safe_neg_coord_frac": 0.0,
            "simplex_sum_err": 0.0,
        }

        if arm == "aux_state_decoder" and self.aux_decoder is not None:
            # Veto-1f: 1-line auxiliary state decoder g(z_hat_{0->k}) -> s_{t+k}
            z_roll = torch.stack(z_hats[:H], dim=0)  # (H, B, D)
            pred_s = self.aux_decoder(z_roll)
            # Normalize obs per-batch std to keep MSE well-conditioned across tasks
            with torch.no_grad():
                obs_scale = obs[:H].std(dim=(0, 1), keepdim=True).clamp_min(1.0)
            rho_w = torch.tensor([self.cfg.rho ** t for t in range(H)], device=device, dtype=torch.float32).view(H, 1, 1)
            loss_dec = (rho_w * ((pred_s - obs[:H]) / obs_scale) ** 2).mean()
            metrics["loss_aux_dec"] = float(loss_dec.item())
            return self.cfg.aux_decoder_coef * loss_dec, metrics

        if arm in ("vanilla_tdmpc2", "noisy_latent_0th") or warmup_scale <= 0.0 or H < 2:
            return zero, metrics

        rho_k = torch.tensor(
            [self.cfg.rho ** k for k in range(1, H)],
            device=device,
            dtype=torch.float32,
        ).repeat_interleave(B)  # ((H-1)*B,)

        if arm == "cf_0th_anchor":
            # P0-3 Killer Steelman: 1-Line CF-0th-Anchor
            # ||d_theta(z_hat_{0->k}, a_k + da_k) - sg(d_theta(z_k, a_k + da_k))||_2^2
            delta_a_k = sample_box_feasible_action_perturbation(act_seq[1:H], eps=self.cfg.intalign_eps)
            a_pert_k = (act_seq[1:H] + delta_a_k).reshape((H - 1) * B, A)
            z_true_k = z_true[1:H].reshape((H - 1) * B, D)
            z_hat_k = torch.cat(z_hats[1:H], dim=0)
            with torch.no_grad():
                target_cf = self.model.next_latent(z_true_k, a_pert_k)
            pred_cf = self.model.next_latent(z_hat_k, a_pert_k)
            loss_cf0 = (rho_k * ((pred_cf - target_cf) ** 2).mean(dim=-1)).mean()
            metrics["loss_act"] = float(loss_cf0.item())
            return warmup_scale * self.cfg.cf_0th_coef * loss_cf0, metrics

        if arm == "iso_alr":
            # Naive isotropic R^d PDE ALR (arXiv:2610.21370) steelman
            z_hat_k = torch.cat(z_hats[1:H], dim=0)
            z_true_k = z_true[1:H].reshape(-1, D)
            a_k = act_seq[1:H].reshape(-1, A)
            v_iso = torch.randn_like(z_true_k)
            v_iso = v_iso / torch.clamp(v_iso.norm(dim=-1, keepdim=True), min=1e-8)
            u_iso = float(self.cfg.iso_alr_eps) * v_iso

            with torch.no_grad():
                d_anchor_base = self.model.next_latent(z_true_k, a_k)
                d_anchor_pert = self.model.next_latent(z_true_k + u_iso, a_k)
                delta_anchor = d_anchor_pert - d_anchor_base

            d_hat_base = torch.cat(z_hats[2 : H + 1], dim=0)
            d_hat_pert = self.model.next_latent(z_hat_k + u_iso, a_k)
            delta_hat = d_hat_pert - d_hat_base
            loss_iso = ((delta_hat - delta_anchor) ** 2).sum(dim=-1).mean()
            g_sum = (z_true_k + u_iso).view(-1, D // self.model.simnorm_dim, self.model.simnorm_dim).sum(dim=-1)
            metrics["loss_tan"] = float(loss_iso.item())
            metrics["raw_neg_coord_frac"] = float(((z_true_k + u_iso) < 0.0).any(dim=-1).float().mean().item())
            metrics["simplex_sum_err"] = float((g_sum - 1.0).abs().max().item())
            return warmup_scale * self.cfg.iso_alr_lambda * loss_iso, metrics

        # IntAlign-WM family:
        #   - intalign_orig       : P0-1 control (original relative MSE + raw z+u + e2e)
        #   - intalign_dec_detach : P0-1/P0-2 Decoupled + simplex-safe + 2-step Krylov (z_hat_k.detach())
        #   - intalign_dec_e2e    : P0-1/P0-2 Decoupled + simplex-safe + 2-step Krylov (e2e into h_theta)
        #   - intalign_dec_nokrylov / intalign_act_only / intalign_tan_only / intalign_no_relnorm
        delta_a_all = sample_box_feasible_action_perturbation(act_seq, eps=self.cfg.intalign_eps)  # (H, B, A)
        a_pert_all = act_seq + delta_a_all

        is_orig = (arm == "intalign_orig")
        is_decoupled = arm in ("intalign_dec_detach", "intalign_dec_e2e", "intalign_dec_nokrylov", "intalign_wm")
        detach_origin = arm in ("intalign_dec_detach", "intalign_dec_nokrylov", "intalign_wm")
        use_simplex_safe = not is_orig
        use_krylov = arm in ("intalign_dec_detach", "intalign_dec_e2e", "intalign_wm") and H >= 3

        z_hat_k_raw = torch.cat(z_hats[1:H], dim=0)  # ((H-1)*B, D)
        z_hat_k = z_hat_k_raw.detach() if detach_origin else z_hat_k_raw
        z_true_k = z_true[1:H].reshape((H - 1) * B, D)
        a_k = act_seq[1:H].reshape((H - 1) * B, A)
        a_pert_k = a_pert_all[1:H].reshape((H - 1) * B, A)

        # 2. Stop-gradient depth-0 anchor displacements
        with torch.no_grad():
            z_true_0_Hm1 = z_true[:H].reshape(H * B, D)
            a_0_Hm1 = act_seq.reshape(H * B, A)
            a_pert_0_Hm1 = a_pert_all.reshape(H * B, A)

            z_cat = torch.cat([z_true_0_Hm1, z_true_0_Hm1], dim=0)
            a_cat = torch.cat([a_0_Hm1, a_pert_0_Hm1], dim=0)
            d_true_base, d_true_ap = self.model.next_latent(z_cat, a_cat).chunk(2, dim=0)
            delta_a_true_all = (d_true_ap - d_true_base).view(H, B, D)
            d_true_base_all = d_true_base.view(H, B, D)

            delta_a_star = delta_a_true_all[1:H].reshape((H - 1) * B, D)
            u_tan_raw = delta_a_true_all[: H - 1].reshape((H - 1) * B, D)

            if use_simplex_safe:
                alpha_tan, raw_neg, safe_neg, simplex_err = simplex_safe_step(
                    z_hat_k.detach(), z_true_k, u_tan_raw, simnorm_dim=self.model.simnorm_dim
                )
                u_tan = alpha_tan * u_tan_raw
            else:
                raw_neg = float(((z_true_k + u_tan_raw) < 0.0).any(dim=-1).float().mean().item())
                safe_neg = raw_neg
                g_sum = (z_true_k + u_tan_raw).view(-1, D // self.model.simnorm_dim, self.model.simnorm_dim).sum(dim=-1)
                simplex_err = float((g_sum - 1.0).abs().max().item())
                u_tan = u_tan_raw

            d_true_base_k = d_true_base_all[1:H].reshape((H - 1) * B, D)
            d_true_tan_k = self.model.next_latent(z_true_k + u_tan, a_k)
            delta_z_star = d_true_tan_k - d_true_base_k

            # P0-2: 2-step Krylov control tangent u_k^{(2)} = sg(d(z_{k-1} + u_{k-1}, a_{k-1}) - d(z_{k-1}, a_{k-1})) for k=2..H-1
            u_krylov: torch.Tensor | None = None
            delta_kry_star: torch.Tensor | None = None
            if use_krylov:
                # delta_z_star has entries for k=1..H-1; indices [:(H-2)*B] are k=1..H-2 -> pushed to k=2..H-1!
                u_kry_raw = delta_z_star[: (H - 2) * B]
                z_hat_k2 = z_hat_k.detach()[B:]
                z_true_k2 = z_true_k[B:]
                a_k2 = a_k[B:]
                alpha_kry, _, _, _ = simplex_safe_step(z_hat_k2, z_true_k2, u_kry_raw, simnorm_dim=self.model.simnorm_dim)
                u_krylov = alpha_kry * u_kry_raw
                d_true_kry_k2 = self.model.next_latent(z_true_k2 + u_krylov, a_k2)
                delta_kry_star = d_true_kry_k2 - d_true_base_k[B:]

            norm_a_star = delta_a_star.norm(dim=-1)
            eps_norm_a = self.cfg.denom_floor_scale * torch.median(norm_a_star) + self.cfg.denom_floor_min
            denom_a = (norm_a_star ** 2) + (eps_norm_a ** 2)
            norm_z_star = delta_z_star.norm(dim=-1)
            eps_norm_z = self.cfg.denom_floor_scale * torch.median(norm_z_star) + self.cfg.denom_floor_min
            denom_z = (norm_z_star ** 2) + (eps_norm_z ** 2)

        # 3. Single parallel gradient-carrying dynamics pass
        use_act = arm not in ("intalign_tan_only",)
        use_tan = arm not in ("intalign_act_only",)
        use_relnorm = arm != "intalign_no_relnorm"

        # Batch all needed dynamics queries into ONE forward call
        z_chunks: list[torch.Tensor] = [z_hat_k]
        a_chunks: list[torch.Tensor] = [a_k]
        sizes: list[int] = [z_hat_k.shape[0]]
        idx_map: dict[str, int] = {"base": 0}
        if use_act:
            idx_map["act"] = len(z_chunks)
            z_chunks.append(z_hat_k)
            a_chunks.append(a_pert_k)
            sizes.append(z_hat_k.shape[0])
        if use_tan:
            idx_map["tan"] = len(z_chunks)
            z_chunks.append(z_hat_k + u_tan)
            a_chunks.append(a_k)
            sizes.append(z_hat_k.shape[0])
        if use_krylov and u_krylov is not None:
            idx_map["kry"] = len(z_chunks)
            z_chunks.append(z_hat_k[B:] + u_krylov)
            a_chunks.append(a_k[B:])
            sizes.append((H - 2) * B)

        out_all = self.model.next_latent(torch.cat(z_chunks, dim=0), torch.cat(a_chunks, dim=0))
        outs = torch.split(out_all, sizes, dim=0)
        d_hat_base_k = outs[idx_map["base"]]

        total_align = zero
        act_active = 1.0
        if use_act:
            delta_a_hat = outs[idx_map["act"]] - d_hat_base_k
            if is_decoupled:
                loss_act, act_active = self._decoupled_loss(delta_a_hat, delta_a_star, rho_k, "_ema_med_sq_act")
            else:
                sq_err_a = ((delta_a_hat - delta_a_star) ** 2).sum(dim=-1)
                loss_act = (rho_k * (sq_err_a / denom_a)).mean() if use_relnorm else (rho_k * sq_err_a).mean()
            total_align = total_align + self.cfg.lambda_act * loss_act
            metrics["loss_act"] = float(loss_act.item())

        if use_tan:
            delta_z_hat = outs[idx_map["tan"]] - d_hat_base_k
            if is_decoupled:
                loss_tan, _ = self._decoupled_loss(delta_z_hat, delta_z_star, rho_k, "_ema_med_sq_tan")
            else:
                sq_err_z = ((delta_z_hat - delta_z_star) ** 2).sum(dim=-1)
                loss_tan = (rho_k * (sq_err_z / denom_z)).mean() if use_relnorm else (rho_k * sq_err_z).mean()
            total_align = total_align + self.cfg.lambda_tan * loss_tan
            metrics["loss_tan"] = float(loss_tan.item())

        if use_krylov and delta_kry_star is not None:
            delta_kry_hat = outs[idx_map["kry"]] - d_hat_base_k[B:]
            loss_kry, _ = self._decoupled_loss(delta_kry_hat, delta_kry_star, rho_k[B:], "_ema_med_sq_kry")
            total_align = total_align + self.cfg.lambda_krylov * loss_kry
            metrics["loss_krylov"] = float(loss_kry.item())

        metrics["sens_norm_mean"] = float(norm_a_star.mean().item())
        metrics["sens_norm_median"] = float(torch.median(norm_a_star).item())
        metrics["denom_floor"] = float(eps_norm_a.item())
        metrics["deadzone_active_frac"] = float(act_active)
        metrics["raw_neg_coord_frac"] = float(raw_neg)
        metrics["safe_neg_coord_frac"] = float(safe_neg)
        metrics["simplex_sum_err"] = float(simplex_err)

        return warmup_scale * total_align, metrics

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """One world-model + policy update step (strict FP32, create_graph=False)."""
        self.model.train()
        self.update_step += 1

        obs = batch["obs"]      # (H+1, B, obs_dim)
        act = batch["action"]   # (H, B, act_dim)
        rew = batch["reward"]   # (H, B, 1)
        done = batch["done"]    # (H, B, 1)
        H, B, _ = act.shape

        # Compute target latents & TD targets under no_grad
        with torch.no_grad():
            z_true_all = self.model.encode(obs)  # (H+1, B, D)
            next_z = z_true_all[1:]  # (H, B, D)
            next_a, _ = self.model.sample_pi(next_z, deterministic=False)
            next_q = self.model.predict_q(next_z, next_a, target=True, mode="min2")  # (H, B, 1)
            td_targets = rew + self.cfg.discount * (1.0 - done) * next_q  # (H, B, 1)

        # Open-loop factual rollout from z_0 = encode(obs[0])
        z0 = self.model.encode(obs[0])
        z_hats: list[torch.Tensor] = [z0]
        consistency_loss = torch.zeros((), device=self.device, dtype=torch.float32)

        for t in range(H):
            z_in = z_hats[-1]
            if self.cfg.arm == "noisy_latent_0th" and t >= 1:
                # 1-line Noisy-Latent 0th-order consistency steelman
                z_in = z_in + self.cfg.noisy_latent_sigma * torch.randn_like(z_in)
            z_next = self.model.next_latent(z_in, act[t])
            z_hats.append(z_next)
            rho_t = self.cfg.rho ** t
            consistency_loss = consistency_loss + rho_t * F.mse_loss(z_next, next_z[t])

        # Batched reward & Q losses across rolled-out latents z_hats[0..H-1]
        z_roll = torch.stack(z_hats[:H], dim=0)  # (H, B, D)
        rew_logits = self.model.reward_logits(z_roll, act)  # (H, B, num_bins)
        q_logits = self.model.q_logits(z_roll, act, target=False)  # (Q, H, B, num_bins)

        rho_weights = torch.tensor([self.cfg.rho ** t for t in range(H)], device=self.device, dtype=torch.float32).view(H, 1, 1)
        rew_loss = (rho_weights * soft_ce(rew_logits, rew, self.model.num_bins, self.model.vmin, self.model.vmax)).mean()
        # Vectorized two-hot CE across all Q ensemble members in one op
        td_two_hot = two_hot(td_targets.squeeze(-1), num_bins=self.model.num_bins, vmin=self.model.vmin, vmax=self.model.vmax)  # (H, B, num_bins)
        q_log_probs = F.log_softmax(q_logits, dim=-1)  # (Q, H, B, num_bins)
        q_ce = -(td_two_hot.unsqueeze(0) * q_log_probs).sum(dim=-1, keepdim=True)  # (Q, H, B, 1)
        val_loss = (rho_weights.unsqueeze(0) * q_ce).mean()

        # Warmup schedule (first 5% of steps)
        warmup_steps = max(int(self.cfg.warmup_frac * self.total_steps), 1)
        warmup_scale = min(1.0, float(self.update_step) / float(warmup_steps))

        align_loss, align_metrics = self._compute_alignment_loss(obs, z_true_all, z_hats, act, warmup_scale)

        wm_loss = (
            self.cfg.consistency_coef * consistency_loss
            + self.cfg.reward_coef * rew_loss
            + self.cfg.value_coef * val_loss
            + align_loss
        )

        if not torch.isfinite(wm_loss):
            self.nan_or_inf_count += 1
            return {"wm_loss": float("nan"), "nan_detected": 1.0}

        self.wm_opt.zero_grad(set_to_none=True)
        wm_loss.backward()
        wm_params = list(self.model.parameters())
        if self.aux_decoder is not None:
            wm_params += list(self.aux_decoder.parameters())
        torch.nn.utils.clip_grad_norm_(wm_params, self.cfg.grad_clip_norm)
        self.wm_opt.step()

        # Policy update on detached rolled-out latents (exact TD-MPC2)
        for p in self.model.Qs.parameters():
            p.requires_grad_(False)
        z_pi_in = z_roll.detach()
        pi_a, pi_lp = self.model.sample_pi(z_pi_in, deterministic=False)
        q_pi = self.model.predict_q(z_pi_in, pi_a, target=False, mode="avg")  # (H, B, 1)

        with torch.no_grad():
            q_flat = q_pi.reshape(-1)
            q_lo = torch.quantile(q_flat, 0.05).item()
            q_hi = torch.quantile(q_flat, 0.95).item()
            self.scale_val = 0.99 * self.scale_val + 0.01 * max(q_hi - q_lo, 1.0)

        pi_loss = (rho_weights * (self.cfg.entropy_coef * pi_lp - q_pi / max(self.scale_val, 1.0))).mean()
        self.pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.pi.parameters(), self.cfg.grad_clip_norm)
        self.pi_opt.step()
        for p in self.model.Qs.parameters():
            p.requires_grad_(True)

        self.model.soft_update_target_q(self.cfg.tau)

        out = {
            "wm_loss": float(wm_loss.item()),
            "consistency_loss": float(consistency_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "val_loss": float(val_loss.item()),
            "pi_loss": float(pi_loss.item()),
            "align_loss": float(align_loss.item()),
            **align_metrics,
        }
        if self.update_step % 500 == 0:
            self.diag_history.append({"step": float(self.update_step), **out})
        return out
