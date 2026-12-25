#!/usr/bin/env python3
"""
AR109-01 SyncSphere-WM: Strict-FP32 TD-MPC2 & SyncSphere-WM Core Implementation.

Faithfully mirrors official nicklashansen/tdmpc2 (arXiv:2310.16828):
  - State encoder: 2-layer NormedLinear (LayerNorm + Mish) + SimNorm(V=8) -> latent_dim=512
  - Dynamics: 2x512 NormedLinear + SimNorm(V=8) -> latent_dim=512
  - Reward: 2x512 NormedLinear -> 101-bin symlog two-hot distributional logits (zero-init out)
  - Critics: 5-Q vectorized ensemble (2x512 NormedLinear w/ dropout=0.01 -> 101-bin, zero-init out)
  - Policy prior: 2x512 NormedLinear -> Gaussian (mean, tanh-bounded log_std in [-10, 2]) + squash
  - RunningScale (5-95 percentile EMA), horizon=3, rho=0.5, tau=0.01, lr=3e-4, enc_lr_scale=0.3
  - MPPI planner: 6 iterations, 512 samples, 24 policy trajs, 64 elites, temp=0.5

Modular experimental switches (all strict torch.float32, allow_tf32=False):
  - norm_type: "simnorm" | "simnorm_temp" | "group_l2"
  - ema_enc_mode: "none" (vanilla TD-MPC2) | "cons_only" (TD-MPC v1) | "cosync" (CoSync-EMA)
  - arch_mode: "mlp" (vanilla TD-MPC2) | "spheredyn" (RSNorm + Hyperspherical LERP + Unit-Norm Weights)
  - mppi_q_agg: "avg" (vanilla TD-MPC2) | "min" (MRS.Q pessimism axis)
  - weight_decay: 0.0 (Adam) or >0.0 (AdamW)
  - wm_utd / critic_utd: symmetric (1,4,8) or asymmetric (MAD-TD: wm_utd=1, critic_utd=4/8)
"""

from __future__ import annotations

import copy
import math as pymath
import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Strict FP32 guard
# ---------------------------------------------------------------------------
def enforce_strict_fp32() -> None:
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class TDMPC2Config:
    # Task
    obs_dim: int = 15
    action_dim: int = 4
    episode_length: int = 500
    action_repeat: int = 2
    action_limit: float = 1.0
    control_hz: float = 25.0

    # Architecture (matches official TD-MPC2 5M default)
    latent_dim: int = 512
    enc_dim: int = 256
    num_enc_layers: int = 2
    mlp_dim: int = 512
    num_q: int = 5
    dropout: float = 0.01
    simnorm_dim: int = 8

    # Distributional two-hot
    num_bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0

    # Training
    batch_size: int = 256
    horizon: int = 3
    rho: float = 0.5
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    grad_clip_norm: float = 20.0
    tau: float = 0.01
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    value_coef: float = 0.1
    entropy_coef: float = 1e-4
    log_std_min: float = -10.0
    log_std_max: float = 2.0
    discount_denom: float = 5.0
    discount_min: float = 0.95
    discount_max: float = 0.995
    weight_decay: float = 0.0
    buffer_size: int = 100_000

    # Planning (MPPI)
    mpc: bool = True
    iterations: int = 6
    num_samples: int = 512
    num_elites: int = 64
    num_pi_trajs: int = 24
    min_std: float = 0.05
    max_std: float = 2.0
    temperature: float = 0.5
    mppi_q_agg: str = "avg"  # "avg" (TD-MPC2) | "min" (MRS.Q)

    # AR109-01 Experimental Switches (incl. External Audit #58 P0-1/P0-2/P0-3 patches)
    norm_type: str = "simnorm"       # "simnorm" | "simnorm_temp" | "group_ln_simnorm" | "group_l2"
    simnorm_temp: float = 1.0        # >1 softens simplex softmax
    ema_enc_mode: str = "none"       # "none" | "cons_only" | "qbar_only" | "cosync"
    use_target_pi: bool = False      # P0-2: use EMA target policy pi_bar(h_bar(s')) in _td_target
    tau_init: float = 0.01           # P0-2: cold-start tau warmup (e.g., 0.10 -> tau over tau_warmup_steps)
    tau_warmup_steps: int = 0        # 0 = fixed tau (vanilla TD-MPC2); 5000 for CoSync-EMA warmup
    arch_mode: str = "mlp"           # "mlp" | "spheredyn"
    sphere_alpha_init: float = 0.5   # initial LERP factor for SphereDyn residual blocks
    sphere_c_shift: float = 3.0      # SimBaV2 input shift before L2 projection
    use_rsnorm: bool = False         # automatically True when arch_mode=="spheredyn"

    # UTD schedule
    wm_utd: int = 1
    critic_utd: int = 1

    @property
    def bin_size(self) -> float:
        return (self.vmax - self.vmin) / (self.num_bins - 1)

    @property
    def discount(self) -> float:
        frac = self.episode_length / self.discount_denom
        return min(max((frac - 1.0) / frac, self.discount_min), self.discount_max)


# ---------------------------------------------------------------------------
# Math helpers (verbatim TD-MPC2)
# ---------------------------------------------------------------------------
def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


def two_hot(x: torch.Tensor, num_bins: int, vmin: float, vmax: float, bin_size: float) -> torch.Tensor:
    # Supports arbitrary leading dims (*batch, 1) -> (*batch, num_bins)
    orig_shape = x.shape[:-1]
    x_flat = torch.clamp(symlog(x), vmin, vmax).reshape(-1)
    bin_idx = torch.floor((x_flat - vmin) / bin_size)
    bin_offset = ((x_flat - vmin) / bin_size - bin_idx).unsqueeze(-1)
    soft = torch.zeros(x_flat.shape[0], num_bins, device=x.device, dtype=torch.float32)
    idx = bin_idx.long().unsqueeze(1)
    soft.scatter_(1, idx, 1.0 - bin_offset)
    soft.scatter_(1, (idx + 1) % num_bins, bin_offset)
    return soft.reshape(*orig_shape, num_bins)


def soft_ce(pred: torch.Tensor, target: torch.Tensor, num_bins: int, vmin: float, vmax: float, bin_size: float) -> torch.Tensor:
    # pred: (*batch, num_bins), target: (*batch, 1) -> (*batch, 1)
    log_p = F.log_softmax(pred, dim=-1)
    tgt = two_hot(target, num_bins, vmin, vmax, bin_size)
    return -(tgt * log_p).sum(dim=-1, keepdim=True)


def two_hot_inv(logits: torch.Tensor, dreg_bins: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    val = torch.sum(probs * dreg_bins, dim=-1, keepdim=True)
    return symexp(val)


def log_std_bound(x: torch.Tensor, low: torch.Tensor, dif: torch.Tensor) -> torch.Tensor:
    return low + 0.5 * dif * (torch.tanh(x) + 1.0)


def gaussian_logprob(eps: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    residual = -0.5 * eps.pow(2) - log_std
    log_prob = residual - 0.9189385175704956
    return log_prob.sum(-1, keepdim=True)


def squash(mu: torch.Tensor, pi: torch.Tensor, log_pi: torch.Tensor):
    mu = torch.tanh(mu)
    pi = torch.tanh(pi)
    squashed_pi = torch.log(F.relu(1.0 - pi.pow(2)) + 1e-6)
    log_pi = log_pi - squashed_pi.sum(-1, keepdim=True)
    return mu, pi, log_pi


def gumbel_softmax_sample(p: torch.Tensor, temperature: float = 1.0, dim: int = 0) -> torch.Tensor:
    logits = torch.log(p.clamp(min=1e-12))
    gumbels = -torch.empty_like(logits).exponential_().log()
    y_soft = F.softmax((logits + gumbels) / temperature, dim=dim)
    return y_soft.argmax(dim=dim)


class RunningScale(nn.Module):
    """Official TD-MPC2 running 5-95 percentile scale estimator."""

    def __init__(self, tau: float = 0.01):
        super().__init__()
        self.tau = tau
        self.register_buffer("value", torch.ones(1, dtype=torch.float32))
        self.register_buffer("_percentiles", torch.tensor([5.0, 95.0], dtype=torch.float32))

    def _percentile(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(1, x.ndim - 1)
        n = x_flat.shape[0]
        in_sorted = torch.sort(x_flat, dim=0).values
        pos = self._percentiles * (n - 1) / 100.0
        floored = torch.floor(pos)
        ceiled = torch.clamp(floored + 1.0, max=float(n - 1))
        w_ceil = (pos - floored).unsqueeze(1)
        w_floor = 1.0 - w_ceil
        return in_sorted[floored.long()] * w_floor + in_sorted[ceiled.long()] * w_ceil

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        p = self._percentile(x.detach())
        val = torch.clamp(p[1] - p[0], min=1.0)
        self.value.lerp_(val, self.tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.value


class RunningObsNorm(nn.Module):
    """SimBaV2-style running observation standardization (strictly updated on online env obs)."""

    def __init__(self, dim: int, eps: float = 1e-6, clip: float = 10.0):
        super().__init__()
        self.eps = eps
        self.clip = clip
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, obs: torch.Tensor) -> None:
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        batch_mean = obs.mean(dim=0)
        batch_var = obs.var(dim=0, unbiased=False) if obs.shape[0] > 1 else torch.zeros_like(batch_mean)
        batch_count = float(obs.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.mean) / torch.sqrt(self.var + self.eps), -self.clip, self.clip)


# ---------------------------------------------------------------------------
# Latent Geometry Normalizations: SimNorm vs GroupL2Norm
# ---------------------------------------------------------------------------
class SimNorm(nn.Module):
    def __init__(self, dim: int = 8, temperature: float = 1.0):
        super().__init__()
        self.dim = dim
        self.temperature = float(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x / self.temperature, dim=-1)
        return x.view(*shp)


class GroupLNSimNorm(nn.Module):
    """Audit #58 P0-3 1-line steelman: GroupLayerNorm(V=8, affine=False) + SimNorm(V=8)."""

    def __init__(self, dim: int = 8, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.layer_norm(x, (self.dim,), eps=self.eps)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)


class GroupL2Norm(nn.Module):
    """Group-Hypersphere normalization: G blocks of unit L2 spheres S^{V-1}."""

    def __init__(self, dim: int = 8, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = x / (x.norm(dim=-1, keepdim=True) + self.eps)
        return x.view(*shp)


def make_latent_norm(cfg: TDMPC2Config) -> nn.Module:
    if cfg.norm_type == "simnorm":
        return SimNorm(dim=cfg.simnorm_dim, temperature=1.0)
    elif cfg.norm_type == "simnorm_temp":
        return SimNorm(dim=cfg.simnorm_dim, temperature=cfg.simnorm_temp)
    elif cfg.norm_type == "group_ln_simnorm":
        return GroupLNSimNorm(dim=cfg.simnorm_dim)
    elif cfg.norm_type == "group_l2":
        return GroupL2Norm(dim=cfg.simnorm_dim)
    else:
        raise ValueError(f"Unknown norm_type: {cfg.norm_type}")


# ---------------------------------------------------------------------------
# Standard TD-MPC2 Blocks vs Hyperspherical SphereDyn Blocks
# ---------------------------------------------------------------------------
def l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x, p=2.0, dim=-1, eps=eps)


class NormedLinear(nn.Module):
    """Official TD-MPC2 Linear -> (Dropout) -> LayerNorm -> Activation."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.0, act: nn.Module | None = None):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = act if act is not None else nn.Mish(inplace=False)
        self.dropout = nn.Dropout(dropout, inplace=False) if dropout > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.act(self.ln(x))


class HyperDense(nn.Module):
    """Unit-norm row-projected linear layer (SimBaV2 / nGPT style, bias-free)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        nn.init.orthogonal_(self.weight)
        self.project_weights_()

    @torch.no_grad()
    def project_weights_(self) -> None:
        self.weight.data.copy_(F.normalize(self.weight.data, dim=-1, eps=1e-8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class HyperScaler(nn.Module):
    """nGPT / SimBaV2 learnable per-channel scaler with decoupled init scale."""

    def __init__(self, dim: int, init_val: float = 1.0, scale: float = 1.0):
        super().__init__()
        self.scale = float(scale)
        self.param = nn.Parameter(torch.full((dim,), float(init_val), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.param * (self.scale / max(abs(self.scale), 1e-8)) if self.scale != 1.0 else self.param)


class HyperEmbed(nn.Module):
    """Shift-concat (c_shift=3.0) + L2-normalize input onto unit sphere (zero-cat fused algebra)."""

    def __init__(self, in_dim: int, hidden_dim: int, c_shift: float = 3.0):
        super().__init__()
        self.c_shift = float(c_shift)
        self.c_shift_sq = self.c_shift * self.c_shift
        self.fc = HyperDense(in_dim + 1, hidden_dim)
        self.scaler = nn.Parameter(torch.full((hidden_dim,), 1.0 / pymath.sqrt(hidden_dim), dtype=torch.float32))
        self.scale_mult = pymath.sqrt(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact mathematical identity to l2_normalize(cat([x, c_shift])) @ W^T without allocating cat tensor!
        inv_norm = torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + self.c_shift_sq + 1e-12)
        w_main = self.fc.weight[:, :-1]
        w_shift = self.fc.weight[:, -1]
        h = (F.linear(x, w_main) + self.c_shift * w_shift) * inv_norm
        h = h * (self.scaler * self.scale_mult)
        return F.normalize(h, p=2.0, dim=-1, eps=1e-6)


class HyperResidualBlock(nn.Module):
    """Exact-FLOP-parity hyperspherical LERP residual block on S^{d-1} (1 hidden GEMM matching 2-layer TD-MPC2)."""

    def __init__(self, hidden_dim: int, alpha_init: float = 0.5, dropout: float = 0.0):
        super().__init__()
        self.fc = HyperDense(hidden_dim, hidden_dim)
        self.scaler = nn.Parameter(torch.full((hidden_dim,), 1.0 / pymath.sqrt(hidden_dim), dtype=torch.float32))
        self.scale_mult = pymath.sqrt(hidden_dim)
        self.dropout = nn.Dropout(dropout, inplace=False) if dropout > 0.0 else None
        self.alpha_init = float(alpha_init)
        self.alpha_scale = 1.0 / pymath.sqrt(hidden_dim)
        self.alpha_param = nn.Parameter(torch.full((hidden_dim,), self.alpha_scale, dtype=torch.float32))
        self.alpha_mult = self.alpha_init / self.alpha_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc(x) * (self.scaler * self.scale_mult)
        if self.dropout is not None:
            h = self.dropout(h)
        h = l2_normalize(F.mish(h))
        alpha = torch.clamp(self.alpha_param * self.alpha_mult, 0.01, 0.99)
        return l2_normalize(x + alpha * (h - x))


class StandardMLP(nn.Module):
    """Official TD-MPC2 MLP with hooks for pre-norm logits & hidden activations."""

    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, out_act: nn.Module | None = None, dropout: float = 0.0):
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        prev = in_dim
        for i, hdim in enumerate(hidden_dims):
            self.hidden_layers.append(NormedLinear(prev, hdim, dropout=dropout if i == 0 else 0.0))
            prev = hdim
        if out_act is not None:
            self.out_linear = nn.Linear(prev, out_dim)
            self.out_ln = nn.LayerNorm(out_dim)
            self.out_act = out_act
        else:
            self.out_linear = nn.Linear(prev, out_dim)
            self.out_ln = None
            self.out_act = None

    def forward(self, x: torch.Tensor, return_diag: bool = False):
        h = x
        hiddens = []
        for layer in self.hidden_layers:
            h = layer(h)
            if return_diag:
                hiddens.append(h)
        pre = self.out_linear(h)
        if self.out_ln is not None:
            pre = self.out_ln(pre)
        out = self.out_act(pre) if self.out_act is not None else pre
        if return_diag:
            return out, pre, hiddens
        return out


class SphereMLP(nn.Module):
    """SphereDyn hyperspherical network with unit-norm weights + LERP residual blocks."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_blocks: int,
        out_dim: int,
        out_act: nn.Module | None = None,
        c_shift: float = 3.0,
        alpha_init: float = 0.5,
        dropout: float = 0.0,
        unit_norm_out: bool = False,
    ):
        super().__init__()
        self.embed = HyperEmbed(in_dim, hidden_dim, c_shift=c_shift)
        self.blocks = nn.ModuleList([
            HyperResidualBlock(hidden_dim, alpha_init=alpha_init, dropout=dropout)
            for _ in range(num_blocks)
        ])
        self.hidden_dim = hidden_dim
        self.readout_scale = pymath.sqrt(hidden_dim)
        self.unit_norm_out = unit_norm_out
        if unit_norm_out:
            self.out_linear = HyperDense(hidden_dim, out_dim)
            self.out_scaler = nn.Parameter(torch.full((out_dim,), 1.0 / self.readout_scale, dtype=torch.float32))
            self.out_scale_mult = self.readout_scale
        else:
            self.out_linear = nn.Linear(hidden_dim, out_dim)
            self.out_scaler = None
            self.out_scale_mult = 1.0
        self.out_act = out_act

    def forward(self, x: torch.Tensor, return_diag: bool = False):
        h = self.embed(x)
        hiddens = [h] if return_diag else []
        for blk in self.blocks:
            h = blk(h)
            if return_diag:
                hiddens.append(h)
        if self.unit_norm_out:
            pre = self.out_linear(h) * (self.out_scaler * self.out_scale_mult)
        else:
            # Rescale unit-sphere h (coord RMS 1/sqrt(D)) to RMS 1.0 for unconstrained readout (G33/P0-1)
            pre = self.out_linear(h * self.readout_scale)
        out = self.out_act(pre) if self.out_act is not None else pre
        if return_diag:
            return out, pre, hiddens
        return out


# ---------------------------------------------------------------------------
# Fast Vectorized 5-Q Ensemble (Strict FP32, both Standard MLP & SphereDyn)
# ---------------------------------------------------------------------------
class VectorizedQEnsembleMLP(nn.Module):
    """Vectorized E-member TD-MPC2 Q-network: 2x512 NormedLinear (dropout=0.01 on layer 0) -> num_bins."""

    def __init__(self, num_q: int, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.01):
        super().__init__()
        self.num_q = num_q
        self.dropout_p = dropout
        # Layer 0
        self.w0 = nn.Parameter(torch.empty(num_q, hidden_dim, in_dim, dtype=torch.float32))
        self.b0 = nn.Parameter(torch.zeros(num_q, hidden_dim, dtype=torch.float32))
        self.ln0_w = nn.Parameter(torch.ones(num_q, hidden_dim, dtype=torch.float32))
        self.ln0_b = nn.Parameter(torch.zeros(num_q, hidden_dim, dtype=torch.float32))
        # Layer 1
        self.w1 = nn.Parameter(torch.empty(num_q, hidden_dim, hidden_dim, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros(num_q, hidden_dim, dtype=torch.float32))
        self.ln1_w = nn.Parameter(torch.ones(num_q, hidden_dim, dtype=torch.float32))
        self.ln1_b = nn.Parameter(torch.zeros(num_q, hidden_dim, dtype=torch.float32))
        # Output layer (zero-initialized as in TD-MPC2)
        self.w2 = nn.Parameter(torch.zeros(num_q, out_dim, hidden_dim, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(num_q, out_dim, dtype=torch.float32))

        nn.init.trunc_normal_(self.w0, std=0.02)
        nn.init.trunc_normal_(self.w1, std=0.02)

    @staticmethod
    def _batched_ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        # x: (E, N, D), w/b: (E, D)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + eps)
        return x_norm * w.unsqueeze(1) + b.unsqueeze(1)

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        # x: (*batch, in_dim) -> returns (E, *batch, out_dim)
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])  # (N, in_dim)
        x_exp = x_flat.unsqueeze(0).expand(self.num_q, -1, -1)
        # Layer 0
        h = torch.bmm(x_exp, self.w0.transpose(1, 2)) + self.b0.unsqueeze(1)
        if self.dropout_p > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout_p, training=True)
        h = F.mish(self._batched_ln(h, self.ln0_w, self.ln0_b))
        # Layer 1
        h = torch.bmm(h, self.w1.transpose(1, 2)) + self.b1.unsqueeze(1)
        h = F.mish(self._batched_ln(h, self.ln1_w, self.ln1_b))
        # Out
        out = torch.bmm(h, self.w2.transpose(1, 2)) + self.b2.unsqueeze(1)
        out = out.reshape(self.num_q, *orig_shape, out.shape[-1])
        if return_hidden:
            return out, h
        return out


class VectorizedQEnsembleSphere(nn.Module):
    """Vectorized E-member SphereDyn Q-network (exact 3-GEMM FLOP/param parity with TD-MPC2 MLP Q)."""

    def __init__(self, num_q: int, in_dim: int, hidden_dim: int, out_dim: int, c_shift: float = 3.0, alpha_init: float = 0.5, dropout: float = 0.01):
        super().__init__()
        self.num_q = num_q
        self.c_shift = float(c_shift)
        self.dropout_p = dropout
        self.scale_e = pymath.sqrt(hidden_dim)
        self.alpha_scale = 1.0 / pymath.sqrt(hidden_dim)
        self.alpha_mult = float(alpha_init) / self.alpha_scale

        # Layer 0: Embed onto unit sphere
        self.w_emb = nn.Parameter(torch.empty(num_q, hidden_dim, in_dim + 1, dtype=torch.float32))
        self.s_emb = nn.Parameter(torch.full((num_q, hidden_dim), 1.0 / self.scale_e, dtype=torch.float32))
        # Layer 1: Hyperspherical LERP residual update
        self.w1 = nn.Parameter(torch.empty(num_q, hidden_dim, hidden_dim, dtype=torch.float32))
        self.s1 = nn.Parameter(torch.full((num_q, hidden_dim), 1.0 / self.scale_e, dtype=torch.float32))
        self.a1 = nn.Parameter(torch.full((num_q, hidden_dim), self.alpha_scale, dtype=torch.float32))
        # Output head (zero-init as TD-MPC2)
        self.w_out = nn.Parameter(torch.zeros(num_q, out_dim, hidden_dim, dtype=torch.float32))
        self.b_out = nn.Parameter(torch.zeros(num_q, out_dim, dtype=torch.float32))

        for e in range(num_q):
            nn.init.orthogonal_(self.w_emb[e])
            nn.init.orthogonal_(self.w1[e])
        self.project_weights_()

    @torch.no_grad()
    def project_weights_(self) -> None:
        self.w_emb.data.copy_(F.normalize(self.w_emb.data, dim=-1, eps=1e-8))
        self.w1.data.copy_(F.normalize(self.w1.data, dim=-1, eps=1e-8))

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])
        inv_norm = torch.rsqrt(x_flat.pow(2).sum(dim=-1, keepdim=True) + (self.c_shift * self.c_shift) + 1e-12)
        x_exp = (x_flat * inv_norm).unsqueeze(0).expand(self.num_q, -1, -1)
        # Embed (exact identity to l2_normalize(cat([x, c_shift])) @ w_emb^T, zero cat allocation)
        h0 = (torch.bmm(x_exp, self.w_emb[:, :, :-1].transpose(1, 2)) + (self.c_shift * inv_norm).unsqueeze(0) * self.w_emb[:, :, -1].unsqueeze(1))
        h0 = h0 * (self.s_emb.unsqueeze(1) * self.scale_e)
        if self.dropout_p > 0.0 and self.training:
            h0 = F.dropout(h0, p=self.dropout_p, training=True)
        h0 = F.normalize(h0, p=2.0, dim=-1, eps=1e-6)
        # Residual block
        r = torch.bmm(h0, self.w1.transpose(1, 2)) * (self.s1.unsqueeze(1) * self.scale_e)
        r = F.normalize(F.mish(r), p=2.0, dim=-1, eps=1e-6)
        alpha = torch.clamp(self.a1.unsqueeze(1) * self.alpha_mult, 0.01, 0.99)
        h = F.normalize(h0 + alpha * (r - h0), p=2.0, dim=-1, eps=1e-6)
        # Output logits (rescale unit-sphere h by sqrt(D) to match LayerNorm RMS=1.0, G33/P0-1)
        out = torch.bmm(h * self.scale_e, self.w_out.transpose(1, 2)) + self.b_out.unsqueeze(1)
        out = out.reshape(self.num_q, *orig_shape, out.shape[-1])
        if return_hidden:
            return out, h
        return out


# ---------------------------------------------------------------------------
# Weight Init (verbatim TD-MPC2 for MLP mode)
# ---------------------------------------------------------------------------
def tdmpc2_weight_init(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


# ---------------------------------------------------------------------------
# World Model
# ---------------------------------------------------------------------------
class WorldModel(nn.Module):
    def __init__(self, cfg: TDMPC2Config):
        super().__init__()
        self.cfg = cfg
        self.use_rsnorm = bool(cfg.use_rsnorm or cfg.arch_mode == "spheredyn")
        self.obs_norm = RunningObsNorm(cfg.obs_dim) if self.use_rsnorm else None

        enc_act = make_latent_norm(cfg)
        dyn_act = make_latent_norm(cfg)

        if cfg.arch_mode == "mlp":
            enc_hidden = [cfg.enc_dim] * max(cfg.num_enc_layers - 1, 1)
            self._encoder = StandardMLP(cfg.obs_dim, enc_hidden, cfg.latent_dim, out_act=enc_act)
            self._dynamics = StandardMLP(cfg.latent_dim + cfg.action_dim, [cfg.mlp_dim, cfg.mlp_dim], cfg.latent_dim, out_act=dyn_act)
            self._reward = StandardMLP(cfg.latent_dim + cfg.action_dim, [cfg.mlp_dim, cfg.mlp_dim], cfg.num_bins, out_act=None)
            self._pi = StandardMLP(cfg.latent_dim, [cfg.mlp_dim, cfg.mlp_dim], 2 * cfg.action_dim, out_act=None)
            self._Qs = VectorizedQEnsembleMLP(cfg.num_q, cfg.latent_dim + cfg.action_dim, cfg.mlp_dim, cfg.num_bins, dropout=cfg.dropout)
            self.apply(tdmpc2_weight_init)
            # Zero-init reward & Q final weights (matches official TD-MPC2)
            nn.init.zeros_(self._reward.out_linear.weight)
            nn.init.zeros_(self._Qs.w2)
        elif cfg.arch_mode == "spheredyn":
            self._encoder = SphereMLP(
                cfg.obs_dim, cfg.enc_dim, num_blocks=1, out_dim=cfg.latent_dim,
                out_act=enc_act, c_shift=cfg.sphere_c_shift, alpha_init=cfg.sphere_alpha_init,
                unit_norm_out=True,
            )
            self._dynamics = SphereMLP(
                cfg.latent_dim + cfg.action_dim, cfg.mlp_dim, num_blocks=1, out_dim=cfg.latent_dim,
                out_act=dyn_act, c_shift=cfg.sphere_c_shift, alpha_init=cfg.sphere_alpha_init,
                unit_norm_out=True,
            )
            self._reward = SphereMLP(
                cfg.latent_dim + cfg.action_dim, cfg.mlp_dim, num_blocks=1, out_dim=cfg.num_bins,
                out_act=None, c_shift=cfg.sphere_c_shift, alpha_init=cfg.sphere_alpha_init,
                unit_norm_out=False,
            )
            self._pi = SphereMLP(
                cfg.latent_dim, cfg.mlp_dim, num_blocks=1, out_dim=2 * cfg.action_dim,
                out_act=None, c_shift=cfg.sphere_c_shift, alpha_init=cfg.sphere_alpha_init,
                unit_norm_out=False,
            )
            self._Qs = VectorizedQEnsembleSphere(
                cfg.num_q, cfg.latent_dim + cfg.action_dim, cfg.mlp_dim, cfg.num_bins,
                c_shift=cfg.sphere_c_shift, alpha_init=cfg.sphere_alpha_init, dropout=cfg.dropout,
            )
            nn.init.zeros_(self._reward.out_linear.weight)
            nn.init.zeros_(self._reward.out_linear.bias)
            nn.init.zeros_(self._Qs.w_out)
            nn.init.zeros_(self._Qs.b_out)
        else:
            raise ValueError(f"Unknown arch_mode: {cfg.arch_mode}")

        # Target Q network (Polyak EMA at rate tau)
        self._target_Qs = copy.deepcopy(self._Qs)
        for p in self._target_Qs.parameters():
            p.requires_grad_(False)
        self._target_Qs.eval()

        # Co-tracked EMA encoder & target policy (active when ema_enc_mode in {"cons_only", "qbar_only", "cosync"};
        # passive diagnostic shadow when ema_enc_mode == "none" — NEVER influences vanilla training!)
        self._target_encoder = copy.deepcopy(self._encoder)
        for p in self._target_encoder.parameters():
            p.requires_grad_(False)
        self._target_encoder.eval()

        self._target_pi = copy.deepcopy(self._pi)
        for p in self._target_pi.parameters():
            p.requires_grad_(False)
        self._target_pi.eval()

        self.register_buffer("dreg_bins", torch.linspace(cfg.vmin, cfg.vmax, cfg.num_bins, dtype=torch.float32))
        self.register_buffer("log_std_min", torch.tensor(cfg.log_std_min, dtype=torch.float32))
        self.register_buffer("log_std_dif", torch.tensor(cfg.log_std_max - cfg.log_std_min, dtype=torch.float32))
        self.register_buffer("_tau_tensor", torch.tensor(float(cfg.tau_init if cfg.tau_warmup_steps > 0 else cfg.tau), dtype=torch.float32))

        # Cached parameter lists for fast _foreach_lerp_
        self._q_params = list(self._Qs.parameters())
        self._target_q_params = list(self._target_Qs.parameters())
        self._enc_params = list(self._encoder.parameters())
        self._target_enc_params = list(self._target_encoder.parameters())
        self._pi_params_list = list(self._pi.parameters())
        self._target_pi_params = list(self._target_pi.parameters())
        self._proj_wm_q = [
            m for sub in (self._encoder, self._dynamics, self._reward, self._Qs)
            for m in sub.modules() if isinstance(m, (HyperDense, VectorizedQEnsembleSphere))
        ]
        self._proj_q = [m for m in self._Qs.modules() if isinstance(m, (HyperDense, VectorizedQEnsembleSphere))]
        self._proj_pi = [m for m in self._pi.modules() if isinstance(m, (HyperDense, VectorizedQEnsembleSphere))]

    def train(self, mode: bool = True):
        super().train(mode)
        self._target_Qs.train(False)
        self._target_encoder.train(False)
        self._target_pi.train(False)
        return self

    def _preprocess_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if self.obs_norm is not None:
            return self.obs_norm(obs)
        return obs

    def encode(self, obs: torch.Tensor, target: bool = False, return_diag: bool = False):
        x = self._preprocess_obs(obs)
        enc = self._target_encoder if target else self._encoder
        return enc(x, return_diag=return_diag)

    def next(self, z: torch.Tensor, a: torch.Tensor, return_diag: bool = False):
        return self._dynamics(torch.cat([z, a], dim=-1), return_diag=return_diag)

    def reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self._reward(torch.cat([z, a], dim=-1))

    def pi(self, z: torch.Tensor, target: bool = False):
        net = self._target_pi if target else self._pi
        mean, log_std = net(z).chunk(2, dim=-1)
        log_std = log_std_bound(log_std, self.log_std_min, self.log_std_dif)
        eps = torch.randn_like(mean)
        log_prob = gaussian_logprob(eps, log_std)
        scaled_log_prob = log_prob * eps.shape[-1]
        action = mean + eps * log_std.exp()
        mean, action, log_prob = squash(mean, action, log_prob)
        entropy_scale = scaled_log_prob / (log_prob + 1e-8)
        info = {
            "mean": mean,
            "log_std": log_std,
            "entropy": -log_prob,
            "scaled_entropy": -log_prob * entropy_scale,
        }
        return action, info

    def Q(self, z: torch.Tensor, a: torch.Tensor, return_type: str = "min", target: bool = False):
        za = torch.cat([z, a], dim=-1)
        qnet = self._target_Qs if target else self._Qs
        out = qnet(za)  # (num_q, *batch, num_bins)
        if return_type == "all":
            return out
        qidx = torch.randperm(self.cfg.num_q, device=out.device)[:2]
        vals = two_hot_inv(out[qidx], self.dreg_bins)
        if return_type == "min":
            return vals.min(dim=0).values
        elif return_type == "avg":
            return vals.mean(dim=0)
        else:
            raise ValueError(f"Unknown return_type: {return_type}")

    @torch.no_grad()
    def set_tau(self, tau_val: float) -> None:
        self._tau_tensor.fill_(float(tau_val))

    @torch.no_grad()
    def soft_update_targets(self) -> None:
        # Graph-safe in-place Polyak EMA using dynamic 0D CUDA buffer _tau_tensor
        t = self._tau_tensor
        one_minus_t = 1.0 - t
        for tp, p in zip(self._target_q_params, self._q_params):
            tp.data.mul_(one_minus_t).add_(p.data * t)
        for tp, p in zip(self._target_enc_params, self._enc_params):
            tp.data.mul_(one_minus_t).add_(p.data * t)
        for tp, p in zip(self._target_pi_params, self._pi_params_list):
            tp.data.mul_(one_minus_t).add_(p.data * t)

    @torch.no_grad()
    def project_wm_q_weights_(self) -> None:
        for m in self._proj_wm_q:
            m.project_weights_()

    @torch.no_grad()
    def project_q_weights_(self) -> None:
        for m in self._proj_q:
            m.project_weights_()

    @torch.no_grad()
    def project_pi_weights_(self) -> None:
        for m in self._proj_pi:
            m.project_weights_()


# ---------------------------------------------------------------------------
# GPU-Resident Episode Replay Buffer (Zero CPU-GPU bottleneck at high UTD!)
# ---------------------------------------------------------------------------
class GPUSequenceReplayBuffer:
    """Stores complete episodes on GPU in strict FP32 and samples contiguous horizon+1 chunks."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int, horizon: int, device: torch.device):
        self.capacity = int(capacity)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.device = device

        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.action = torch.zeros((capacity, action_dim), dtype=torch.float32, device=device)
        self.reward = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.ep_id = torch.full((capacity,), -1, dtype=torch.long, device=device)

        self.ptr = 0
        self.size = 0
        self._valid_starts: list[int] = []
        self._cur_ep_id = 0

    def add_episode(
        self,
        obs_seq: np.ndarray,    # (T+1, obs_dim)
        act_seq: np.ndarray,    # (T, action_dim)
        rew_seq: np.ndarray,    # (T,)
    ) -> None:
        T = len(act_seq)
        ep_id = self._cur_ep_id
        self._cur_ep_id += 1

        obs_t = torch.as_tensor(obs_seq[:-1], dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(obs_seq[1:], dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_seq, dtype=torch.float32, device=self.device)
        rew_t = torch.as_tensor(rew_seq, dtype=torch.float32, device=self.device).unsqueeze(-1)

        if self.ptr + T <= self.capacity:
            sl = slice(self.ptr, self.ptr + T)
            self.obs[sl] = obs_t
            self.next_obs[sl] = next_obs_t
            self.action[sl] = act_t
            self.reward[sl] = rew_t
            self.ep_id[sl] = ep_id
            start_idx = self.ptr
            self.ptr = (self.ptr + T) % self.capacity
        else:
            # Wrap cleanly to 0 for contiguous episodes
            self.ptr = 0
            sl = slice(0, T)
            self.obs[sl] = obs_t
            self.next_obs[sl] = next_obs_t
            self.action[sl] = act_t
            self.reward[sl] = rew_t
            self.ep_id[sl] = ep_id
            start_idx = 0
            self.ptr = T % self.capacity

        self.size = min(self.size + T, self.capacity)
        # Recompute valid contiguous start indices where ep_id[i] == ep_id[i + H - 1]
        H = self.horizon
        if self.size >= H:
            valid = (self.ep_id[: self.size - H + 1] == self.ep_id[H - 1 : self.size]) & (self.ep_id[: self.size - H + 1] >= 0)
            self._valid_tensor = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        else:
            self._valid_tensor = torch.empty(0, dtype=torch.long, device=self.device)

    def can_sample(self, batch_size: int) -> bool:
        return hasattr(self, "_valid_tensor") and self._valid_tensor.numel() >= batch_size

    def sample(self, batch_size: int):
        n_valid = self._valid_tensor.numel()
        rand_idx = torch.randint(0, n_valid, (batch_size,), device=self.device)
        starts = self._valid_tensor[rand_idx]  # (B,)
        H = self.horizon
        offsets = torch.arange(H, device=self.device).unsqueeze(1)  # (H, 1)
        idxs = starts.unsqueeze(0) + offsets  # (H, B)

        # obs: (H+1, B, obs_dim) where obs[0..H-1] = obs[starts+t], obs[H] = next_obs[starts+H-1]
        obs_h = self.obs[idxs]  # (H, B, obs_dim)
        obs_last = self.next_obs[starts + H - 1].unsqueeze(0)  # (1, B, obs_dim)
        obs = torch.cat([obs_h, obs_last], dim=0)  # (H+1, B, obs_dim)
        act = self.action[idxs]    # (H, B, action_dim)
        rew = self.reward[idxs]    # (H, B, 1)
        return obs, act, rew


# ---------------------------------------------------------------------------
# TD-MPC2 / SyncSphere-WM Agent
# ---------------------------------------------------------------------------
class TDMPC2Agent:
    def __init__(self, cfg: TDMPC2Config, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.model = WorldModel(cfg).to(device)
        self.scale = RunningScale(tau=cfg.tau).to(device)
        self.discount = float(cfg.discount)
        self._prev_mean = torch.zeros(cfg.horizon, cfg.action_dim, dtype=torch.float32, device=device)

        self._rho_h = torch.pow(cfg.rho, torch.arange(cfg.horizon, dtype=torch.float32, device=device))
        self._rho_hp1 = torch.pow(cfg.rho, torch.arange(cfg.horizon + 1, dtype=torch.float32, device=device))
        self._wm_q_params = (
            list(self.model._encoder.parameters())
            + list(self.model._dynamics.parameters())
            + list(self.model._reward.parameters())
            + list(self.model._Qs.parameters())
        )
        self._q_only_params = list(self.model._Qs.parameters())
        self._pi_params = list(self.model._pi.parameters())

        opt_cls = torch.optim.AdamW if cfg.weight_decay > 0.0 else torch.optim.Adam
        opt_kw: dict[str, Any] = {"foreach": True, "capturable": device.type == "cuda"}
        if cfg.weight_decay > 0.0:
            opt_kw["weight_decay"] = cfg.weight_decay

        # Separate WM/Enc params and Critic params so we support both joint TD-MPC2 and MAD-TD AsymUTD
        self.optim = opt_cls([
            {"params": self.model._encoder.parameters(), "lr": cfg.lr * cfg.enc_lr_scale},
            {"params": self.model._dynamics.parameters(), "lr": cfg.lr},
            {"params": self.model._reward.parameters(), "lr": cfg.lr},
            {"params": self.model._Qs.parameters(), "lr": cfg.lr},
        ], **opt_kw)
        self.critic_only_optim = opt_cls([
            {"params": self.model._Qs.parameters(), "lr": cfg.lr},
        ], **opt_kw)
        self.pi_optim = opt_cls(self.model._pi.parameters(), lr=cfg.lr, eps=1e-5, **opt_kw)
        self.model.eval()
        self.total_updates = 0

        # CUDA Graph caches (strictly bit-exact FP32, eliminates Python kernel-launch bottleneck)
        self._use_cudagraph = (device.type == "cuda")
        self._cg_upd_full: torch.cuda.CUDAGraph | None = None
        self._cg_upd_ca: torch.cuda.CUDAGraph | None = None
        self._cg_plan: torch.cuda.CUDAGraph | None = None
        self._cg_obs: torch.Tensor | None = None
        self._cg_act: torch.Tensor | None = None
        self._cg_rew: torch.Tensor | None = None
        self._cg_plan_obs: torch.Tensor | None = None
        self._cg_plan_t0: torch.Tensor | None = None
        self._cg_plan_eval: torch.Tensor | None = None
        self._cg_plan_out: torch.Tensor | None = None

    @torch.no_grad()
    def _estimate_value(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        G = torch.zeros(z.shape[0], 1, dtype=torch.float32, device=self.device)
        discount = 1.0
        for t in range(self.cfg.horizon):
            rew = two_hot_inv(self.model.reward(z, actions[t]), self.model.dreg_bins)
            z = self.model.next(z, actions[t])
            G = G + discount * rew
            discount *= self.discount
        a_last, _ = self.model.pi(z)
        q_val = self.model.Q(z, a_last, return_type=self.cfg.mppi_q_agg)
        return G + discount * q_val

    @torch.no_grad()
    def _plan_graph_body(self, obs_t: torch.Tensor, t0_flag: torch.Tensor, eval_flag: torch.Tensor) -> torch.Tensor:
        """Graph-capturable official TD-MPC2 MPPI planner (branch-free via tensor masks)."""
        z0 = self.model.encode(obs_t)
        H = self.cfg.horizon
        actions = torch.empty(H, self.cfg.num_samples, self.cfg.action_dim, dtype=torch.float32, device=self.device)
        if self.cfg.num_pi_trajs > 0:
            _z = z0.repeat(self.cfg.num_pi_trajs, 1)
            for t in range(H - 1):
                a_pi, _ = self.model.pi(_z)
                actions[t, : self.cfg.num_pi_trajs] = a_pi
                _z = self.model.next(_z, a_pi)
            a_pi, _ = self.model.pi(_z)
            actions[H - 1, : self.cfg.num_pi_trajs] = a_pi

        z = z0.repeat(self.cfg.num_samples, 1)
        mean = torch.zeros(H, self.cfg.action_dim, dtype=torch.float32, device=self.device)
        mean[:-1] = (1.0 - t0_flag) * self._prev_mean[1:]
        std = torch.full((H, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float32, device=self.device)

        for _ in range(self.cfg.iterations):
            r = torch.randn(H, self.cfg.num_samples - self.cfg.num_pi_trajs, self.cfg.action_dim, dtype=torch.float32, device=self.device)
            actions[:, self.cfg.num_pi_trajs :] = (mean.unsqueeze(1) + std.unsqueeze(1) * r).clamp(-1.0, 1.0)
            value = self._estimate_value(z, actions).nan_to_num(0.0)
            elite_idxs = torch.topk(value.squeeze(1), self.cfg.num_elites, dim=0).indices
            elite_val = value[elite_idxs]
            elite_act = actions[:, elite_idxs]

            max_val = elite_val.max(0).values
            score = torch.exp(self.cfg.temperature * (elite_val - max_val))
            score = score / (score.sum(0) + 1e-9)
            mean = (score.unsqueeze(0) * elite_act).sum(dim=1)
            std = ((score.unsqueeze(0) * (elite_act - mean.unsqueeze(1)).pow(2)).sum(dim=1)).sqrt()
            std = std.clamp(self.cfg.min_std, self.cfg.max_std)

        rand_idx = gumbel_softmax_sample(score.squeeze(1))
        chosen = torch.index_select(elite_act[0], 0, rand_idx.unsqueeze(0)).squeeze(0)
        noise = std[0] * torch.randn(self.cfg.action_dim, dtype=torch.float32, device=self.device)
        chosen = chosen + (1.0 - eval_flag) * noise
        self._prev_mean.copy_(mean)
        return chosen.clamp(-1.0, 1.0)

    @torch.no_grad()
    def act(self, obs: np.ndarray, t0: bool = False, eval_mode: bool = False, use_mpc: bool | None = None) -> np.ndarray:
        self.model.eval()
        mpc_flag = self.cfg.mpc if use_mpc is None else use_mpc
        if not mpc_flag:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            z = self.model.encode(obs_t)
            a, info = self.model.pi(z)
            act = info["mean"] if eval_mode else a
            return act.squeeze(0).clamp(-1.0, 1.0).cpu().numpy()

        if self._use_cudagraph:
            if self._cg_plan is None:
                self._cg_plan_obs = torch.zeros((1, self.cfg.obs_dim), dtype=torch.float32, device=self.device)
                self._cg_plan_t0 = torch.ones((1,), dtype=torch.float32, device=self.device)
                self._cg_plan_eval = torch.zeros((1,), dtype=torch.float32, device=self.device)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = self._plan_graph_body(self._cg_plan_obs, self._cg_plan_t0, self._cg_plan_eval)
                torch.cuda.current_stream().wait_stream(s)
                self._cg_plan = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._cg_plan):
                    self._cg_plan_out = self._plan_graph_body(self._cg_plan_obs, self._cg_plan_t0, self._cg_plan_eval)
            self._cg_plan_obs[0].copy_(torch.as_tensor(obs, dtype=torch.float32))
            self._cg_plan_t0.fill_(1.0 if t0 else 0.0)
            self._cg_plan_eval.fill_(1.0 if eval_mode else 0.0)
            self._cg_plan.replay()
            return self._cg_plan_out.cpu().numpy()

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        t0_t = torch.tensor([1.0 if t0 else 0.0], dtype=torch.float32, device=self.device)
        ev_t = torch.tensor([1.0 if eval_mode else 0.0], dtype=torch.float32, device=self.device)
        return self._plan_graph_body(obs_t, t0_t, ev_t).cpu().numpy()

    @torch.no_grad()
    def predict_q(self, obs: np.ndarray, action: np.ndarray) -> float:
        self.model.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        act_t = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
        z = self.model.encode(obs_t)
        return float(self.model.Q(z, act_t, return_type="avg").item())

    @torch.no_grad()
    def _td_target(self, next_z_for_q: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        # next_z_for_q: (H, B, latent_dim), reward: (H, B, 1)
        action, _ = self.model.pi(next_z_for_q, target=self.cfg.use_target_pi)
        q_next = self.model.Q(next_z_for_q, action, return_type="min", target=True)
        return reward + self.discount * q_next

    def _current_tau(self) -> float:
        if self.cfg.tau_warmup_steps <= 0 or self.total_updates >= self.cfg.tau_warmup_steps:
            return float(self.cfg.tau)
        frac = self.total_updates / float(self.cfg.tau_warmup_steps)
        return float(self.cfg.tau_init + frac * (self.cfg.tau - self.cfg.tau_init))

    def _update_pi(self, zs: torch.Tensor, return_stats: bool = False) -> dict[str, float]:
        # zs: (H+1, B, latent_dim) detached
        action, info = self.model.pi(zs)
        for p in self._q_only_params:
            p.requires_grad_(False)
        qs = self.model.Q(zs, action, return_type="avg")
        for p in self._q_only_params:
            p.requires_grad_(True)

        self.scale.update(qs[0].detach())
        qs_scaled = self.scale(qs)
        pi_loss = (-(self.cfg.entropy_coef * info["scaled_entropy"] + qs_scaled).mean(dim=(1, 2)) * self._rho_hp1).mean()

        self.pi_optim.zero_grad(set_to_none=True)
        pi_loss.backward()
        pi_gn = torch.nn.utils.clip_grad_norm_(self._pi_params, self.cfg.grad_clip_norm, foreach=True)
        self.pi_optim.step()
        self.model.project_pi_weights_()
        if not return_stats:
            return {}
        return {"pi_loss": float(pi_loss.item()), "pi_grad_norm": float(pi_gn.item()), "pi_scale": float(self.scale.value.item())}

    def _update_full_eager(self, obs: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, return_stats: bool = False) -> dict[str, float]:
        self.model.train()
        H = action.shape[0]

        with torch.no_grad():
            if self.cfg.ema_enc_mode == "none":
                next_z_dyn = self.model.encode(obs[1:], target=False)
                next_z_q = next_z_dyn
            elif self.cfg.ema_enc_mode == "cons_only":
                next_z_dyn = self.model.encode(obs[1:], target=True)
                next_z_q = self.model.encode(obs[1:], target=False)
            elif self.cfg.ema_enc_mode == "qbar_only":
                # Audit #58 P0-2 ablation: EMA encoder ONLY in target Q; online sg(h_theta) for dynamics
                next_z_dyn = self.model.encode(obs[1:], target=False)
                next_z_q = self.model.encode(obs[1:], target=True)
            elif self.cfg.ema_enc_mode == "cosync":
                next_z_dyn = self.model.encode(obs[1:], target=True)
                next_z_q = next_z_dyn
            else:
                raise ValueError(f"Unknown ema_enc_mode: {self.cfg.ema_enc_mode}")
            td_targets = self._td_target(next_z_q, reward)

        zs = [self.model.encode(obs[0], target=False)]
        z = zs[0]
        for t in range(H):
            z = self.model.next(z, action[t])
            zs.append(z)
        zs_t = torch.stack(zs, dim=0)
        _zs = zs_t[:-1]

        mse_per_t = F.mse_loss(zs_t[1:], next_z_dyn, reduction="none").mean(dim=(1, 2))
        consistency_loss = (mse_per_t * self._rho_h).mean()

        qs = self.model.Q(_zs, action, return_type="all")
        rew_preds = self.model.reward(_zs, action)

        nb, vn, vx, bs = self.cfg.num_bins, self.cfg.vmin, self.cfg.vmax, self.cfg.bin_size
        rew_ce = soft_ce(rew_preds, reward, nb, vn, vx, bs).mean(dim=(1, 2))
        reward_loss = (rew_ce * self._rho_h).mean()

        td_tgt_twohot = two_hot(td_targets, nb, vn, vx, bs)
        q_logp = F.log_softmax(qs, dim=-1)
        q_ce = -(td_tgt_twohot.unsqueeze(0) * q_logp).sum(dim=-1).mean(dim=(0, 2))
        value_loss = (q_ce * self._rho_h).mean()

        total_loss = (
            self.cfg.consistency_coef * consistency_loss
            + self.cfg.reward_coef * reward_loss
            + self.cfg.value_coef * value_loss
        )

        self.optim.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self._wm_q_params, self.cfg.grad_clip_norm, foreach=True)
        self.optim.step()
        self.model.project_wm_q_weights_()

        pi_info = self._update_pi(zs_t.detach(), return_stats=return_stats)
        self.model.soft_update_targets()
        self.model.eval()
        if not return_stats:
            return {}
        return {
            "consistency_loss": float(consistency_loss.item()),
            "reward_loss": float(reward_loss.item()),
            "value_loss": float(value_loss.item()),
            "total_loss": float(total_loss.item()),
            "grad_norm": float(grad_norm.item()),
            **pi_info,
        }

    def update_full(self, obs: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, return_stats: bool = False) -> dict[str, float]:
        """Full TD-MPC2 update (CUDA-Graphed when return_stats=False for ~9x faster strict-FP32 UTD)."""
        self.model.set_tau(self._current_tau())
        if return_stats or not self._use_cudagraph:
            res = self._update_full_eager(obs, action, reward, return_stats=return_stats)
            self.total_updates += 1
            return res

        if self._cg_upd_full is None:
            self._cg_obs = obs.clone()
            self._cg_act = action.clone()
            self._cg_rew = reward.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._update_full_eager(self._cg_obs, self._cg_act, self._cg_rew, return_stats=False)
            torch.cuda.current_stream().wait_stream(s)
            self._cg_upd_full = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._cg_upd_full):
                self._update_full_eager(self._cg_obs, self._cg_act, self._cg_rew, return_stats=False)
            self.total_updates += 3  # warmup executed 3 real steps on first batch

        self._cg_obs.copy_(obs)
        self._cg_act.copy_(action)
        self._cg_rew.copy_(reward)
        self._cg_upd_full.replay()
        self.total_updates += 1
        return {}

    def _update_critic_actor_eager(self, obs: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, return_stats: bool = False) -> dict[str, float]:
        self.model.train()
        H = action.shape[0]
        with torch.no_grad():
            next_z_q = self.model.encode(obs[1:], target=(self.cfg.ema_enc_mode in ("cosync", "qbar_only")))
            td_targets = self._td_target(next_z_q, reward)
            zs = [self.model.encode(obs[0], target=False)]
            z = zs[0]
            for t in range(H):
                z = self.model.next(z, action[t])
                zs.append(z)
            zs_t = torch.stack(zs, dim=0)
        _zs = zs_t[:-1]
        qs = self.model.Q(_zs, action, return_type="all")
        nb, vn, vx, bs = self.cfg.num_bins, self.cfg.vmin, self.cfg.vmax, self.cfg.bin_size
        td_tgt_twohot = two_hot(td_targets, nb, vn, vx, bs)
        q_logp = F.log_softmax(qs, dim=-1)
        q_ce = -(td_tgt_twohot.unsqueeze(0) * q_logp).sum(dim=-1).mean(dim=(0, 2))
        value_loss = (q_ce * self._rho_h).mean()
        loss = self.cfg.value_coef * value_loss

        self.critic_only_optim.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self._q_only_params, self.cfg.grad_clip_norm, foreach=True)
        self.critic_only_optim.step()
        self.model.project_q_weights_()

        pi_info = self._update_pi(zs_t.detach(), return_stats=return_stats)
        self.model.soft_update_targets()
        self.model.eval()
        if not return_stats:
            return {}
        return {"value_loss": float(value_loss.item()), "grad_norm": float(grad_norm.item()), **pi_info}

    def update_critic_actor_only(self, obs: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, return_stats: bool = False) -> dict[str, float]:
        """MAD-TD Asymmetric UTD step (CUDA-Graphed when return_stats=False)."""
        self.model.set_tau(self._current_tau())
        if return_stats or not self._use_cudagraph:
            res = self._update_critic_actor_eager(obs, action, reward, return_stats=return_stats)
            self.total_updates += 1
            return res

        if self._cg_upd_ca is None:
            if self._cg_obs is None:
                self._cg_obs = obs.clone()
                self._cg_act = action.clone()
                self._cg_rew = reward.clone()
            else:
                self._cg_obs.copy_(obs)
                self._cg_act.copy_(action)
                self._cg_rew.copy_(reward)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._update_critic_actor_eager(self._cg_obs, self._cg_act, self._cg_rew, return_stats=False)
            torch.cuda.current_stream().wait_stream(s)
            self._cg_upd_ca = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._cg_upd_ca):
                self._update_critic_actor_eager(self._cg_obs, self._cg_act, self._cg_rew, return_stats=False)
            self.total_updates += 3

        self._cg_obs.copy_(obs)
        self._cg_act.copy_(action)
        self._cg_rew.copy_(reward)
        self._cg_upd_ca.replay()
        self.total_updates += 1
        return {}

    # -----------------------------------------------------------------------
    # Diagnostic Microscope Measurements
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def compute_diagnostics(self, buffer: GPUSequenceReplayBuffer, n_samples: int = 512) -> dict[str, float]:
        self.model.eval()
        B = min(n_samples, buffer._valid_tensor.numel())
        obs, act, rew = buffer.sample(B)
        obs0, obs1, a0 = obs[0], obs[1], act[0]

        # 1. Pathology 1: Coordinate Phase Lag (Delta_sync) using deterministic policy mean (zero sampling noise)
        z1_online, pre_enc, enc_hiddens = self.model.encode(obs1, target=False, return_diag=True)
        z1_ema = self.model.encode(obs1, target=True)
        _, pi_info_online = self.model.pi(z1_online)
        _, pi_info_ema = self.model.pi(z1_ema)
        a1_online = pi_info_online["mean"]
        a1_ema = pi_info_ema["mean"]

        # Evaluate target Q deterministically over ALL 5 heads (mean of all 5 target Qs, zero subsample noise!)
        q_bar_online = two_hot_inv(self.model.Q(z1_online, a1_online, return_type="all", target=True), self.model.dreg_bins).mean(dim=0)
        q_bar_ema = two_hot_inv(self.model.Q(z1_ema, a1_ema, return_type="all", target=True), self.model.dreg_bins).mean(dim=0)

        passive_delta_sync_q = float((q_bar_online - q_bar_ema).abs().mean().item())
        q_bar_std = float(q_bar_ema.std().item())
        passive_delta_sync_q_rel = passive_delta_sync_q / (q_bar_std + 1e-6)
        # Actual effective Delta_sync used inside TD target (0.0 when CoSync-EMA / Qbar-EMA is active!)
        effective_delta_sync_q = 0.0 if self.cfg.ema_enc_mode in ("cosync", "qbar_only") else passive_delta_sync_q
        delta_sync_z_l2 = float((z1_online - z1_ema).norm(dim=-1).mean().item())
        delta_sync_z_cos = float(F.cosine_similarity(z1_online, z1_ema, dim=-1).mean().item())

        # 2. Pathology 2: Pre-norm magnitude, SimNorm saturation / Jacobian floor, eRank, Dormant units
        z0 = self.model.encode(obs0, target=False)
        z_dyn, pre_dyn, dyn_hiddens = self.model.next(z0, a0, return_diag=True)
        V = self.cfg.simnorm_dim

        pre_enc_blk = pre_enc.view(B, -1, V)
        pre_dyn_blk = pre_dyn.view(B, -1, V)
        enc_pre_l2 = float(pre_enc_blk.norm(dim=-1).mean().item())
        dyn_pre_l2 = float(pre_dyn_blk.norm(dim=-1).mean().item())

        if self.cfg.norm_type in ("simnorm", "simnorm_temp", "group_ln_simnorm"):
            temp = self.cfg.simnorm_temp if self.cfg.norm_type == "simnorm_temp" else 1.0
            p_enc = z1_online.view(B, -1, V)
            p_dyn = z_dyn.view(B, -1, V)
            ent_enc = -(p_enc * torch.log(p_enc.clamp(min=1e-12))).sum(dim=-1) / pymath.log(V)
            ent_dyn = -(p_dyn * torch.log(p_dyn.clamp(min=1e-12))).sum(dim=-1) / pymath.log(V)
            simnorm_ent_enc = float(ent_enc.mean().item())
            simnorm_ent_dyn = float(ent_dyn.mean().item())
            sat90_enc = float((p_enc.max(dim=-1).values > 0.90).float().mean().item())
            sat90_dyn = float((p_dyn.max(dim=-1).values > 0.90).float().mean().item())
            sat99_dyn = float((p_dyn.max(dim=-1).values > 0.99).float().mean().item())
            p_sub = p_dyn.reshape(-1, V)[:256]
            J = (torch.diag_embed(p_sub) - p_sub.unsqueeze(-1) * p_sub.unsqueeze(-2)) / temp
            svals = torch.linalg.svdvals(J)
            jac_smax = float(svals[:, 0].mean().item())
            jac_smean_nz = float(svals[:, : V - 1].mean().item())
            jac_smin_nz = float(svals[:, V - 2].mean().item())
        else:
            simnorm_ent_enc = float("nan")
            simnorm_ent_dyn = float("nan")
            sat90_enc = 0.0
            sat90_dyn = 0.0
            sat99_dyn = 0.0
            # Exact analytical Jacobian of GroupL2Norm: (1 / ||u_g||_2) * (I_V - z_g z_g^T)
            # All (V-1) non-zero singular values equal 1 / (||u_g||_2 + eps) identically!
            inv_norms = 1.0 / (pre_dyn_blk.norm(dim=-1) + 1e-6)
            jac_smax = float(inv_norms.mean().item())
            jac_smean_nz = jac_smax
            jac_smin_nz = jac_smax

        # Roy-Vetterli eRank (strictly using singular values s_i, NOT s_i^2, per G11!)
        def roy_vetterli_erank(mat: torch.Tensor) -> float:
            centered = mat - mat.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(centered.float())
            sv = sv[sv > 1e-12]
            if sv.numel() == 0:
                return 0.0
            p = sv / sv.sum()
            return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())

        erank_enc = roy_vetterli_erank(z1_online)
        erank_dyn = roy_vetterli_erank(z_dyn)

        # Dormant unit ratio (< 0.025 * layer mean |act|) in dynamics & Q
        def dormant_ratio(acts: list[torch.Tensor]) -> float:
            ratios = []
            for h in acts:
                score = h.abs().mean(dim=tuple(range(h.ndim - 1)))
                mean_s = score.mean().clamp(min=1e-12)
                ratios.append(float((score < 0.025 * mean_s).float().mean().item()))
            return float(np.mean(ratios)) if ratios else 0.0

        dormant_dyn = dormant_ratio(dyn_hiddens)
        _, q_hidden = self.model._Qs(torch.cat([z0, a0], dim=-1), return_hidden=True)
        dormant_q = dormant_ratio([q_hidden])

        # Mean weight row L2 norm across dynamics hidden weights
        dyn_row_norms = []
        for name, p in self.model._dynamics.named_parameters():
            if "weight" in name and p.ndim == 2:
                dyn_row_norms.append(float(p.data.norm(dim=-1).mean().item()))
        dyn_weight_row_norm = float(np.mean(dyn_row_norms)) if dyn_row_norms else 0.0

        # 1-step dynamics MSE on batch
        dyn_1step_mse = float(F.mse_loss(z_dyn, z1_online).item())
        dyn_1step_cos = float(F.cosine_similarity(z_dyn, z1_online, dim=-1).mean().item())

        return {
            "effective_delta_sync_q": effective_delta_sync_q,
            "passive_delta_sync_q": passive_delta_sync_q,
            "passive_delta_sync_q_rel": passive_delta_sync_q_rel,
            "delta_sync_z_l2": delta_sync_z_l2,
            "delta_sync_z_cos": delta_sync_z_cos,
            "enc_pre_l2": enc_pre_l2,
            "dyn_pre_l2": dyn_pre_l2,
            "simnorm_ent_enc": simnorm_ent_enc,
            "simnorm_ent_dyn": simnorm_ent_dyn,
            "simnorm_sat90_enc": sat90_enc,
            "simnorm_sat90_dyn": sat90_dyn,
            "simnorm_sat99_dyn": sat99_dyn,
            "jac_smax": jac_smax,
            "jac_smean_nz": jac_smean_nz,
            "jac_smin_nz": jac_smin_nz,
            "erank_enc": erank_enc,
            "erank_dyn": erank_dyn,
            "dormant_dyn": dormant_dyn,
            "dormant_q": dormant_q,
            "dyn_weight_row_norm": dyn_weight_row_norm,
            "dyn_1step_mse": dyn_1step_mse,
            "dyn_1step_cos": dyn_1step_cos,
        }
